import itertools
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
T0 = time.time()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

n_train = len(train)
y_full = np.log1p(train["SalePrice"].values)
gr_train_raw = train["GrLivArea"].values.copy()

feats_train = train.drop(columns=["Id", "SalePrice"])
feats_test = test.drop(columns=["Id"])
df = pd.concat([feats_train, feats_test], axis=0, ignore_index=True)

# Structural "none" categoricals
none_cols = ["Alley", "MasVnrType", "BsmtQual", "BsmtCond", "BsmtExposure",
             "BsmtFinType1", "BsmtFinType2", "FireplaceQu", "GarageType",
             "GarageFinish", "GarageQual", "GarageCond", "PoolQC", "Fence",
             "MiscFeature"]
for c in none_cols:
    df[c] = df[c].fillna("None")

# Remaining categoricals: mode fill
obj_cols = df.select_dtypes(include="object").columns.tolist()
for c in obj_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode().iloc[0])

# Numeric structural / median fills
df["MasVnrArea"] = df["MasVnrArea"].fillna(0)
df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)
df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
    lambda s: s.fillna(s.median()))
df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

num_cols = df.select_dtypes(include="number").columns
for c in num_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

# Ordinal quality mapping
qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
for c in qual_cols:
    df[c] = df[c].map(qual_map).fillna(0).astype(float)

# Feature engineering (raw values, before log1p and one-hot)
df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                   + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
                      + df["ScreenPorch"] + df["WoodDeckSF"])
df["HasPool"] = (df["PoolArea"] > 0).astype(int)
df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
df["Remodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
df["OverallQual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]

# Log1p skewed numerics
skew_cols = ["LotArea", "GrLivArea", "TotalBsmtSF", "1stFlrSF", "GarageArea",
             "MasVnrArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
             "3SsnPorch", "ScreenPorch", "MiscVal",
             "TotalSF", "TotalPorchSF", "OverallQual_x_GrLivArea"]
for c in skew_cols:
    df[c] = np.log1p(df[c].clip(lower=0))

# One-hot nominal categoricals
df = pd.get_dummies(df, drop_first=False)
X_all = df.astype(float).values

scaler = StandardScaler()
X_all = scaler.fit_transform(X_all)

# Drop outlier training rows (GrLivArea > 4000), train only
keep = gr_train_raw <= 4000
X_tr = X_all[:n_train][keep]
y_tr = y_full[keep]
X_test = X_all[n_train:]
print(f"Kept {keep.sum()} of {n_train} training rows after GrLivArea outlier drop")

alphas = np.logspace(-2, 3, 50)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
splits = list(kf.split(X_tr))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------- (1) Ridge OOF ----------
oof_ridge = np.zeros(len(y_tr))
for tr_idx, va_idx in splits:
    m = RidgeCV(alphas=alphas)
    m.fit(X_tr[tr_idx], y_tr[tr_idx])
    oof_ridge[va_idx] = m.predict(X_tr[va_idx])
ridge_rmse = rmse(oof_ridge, y_tr)
print(f"RIDGE_CV: {ridge_rmse:.6f}")

# ---------- (2) HGB: small RandomizedSearchCV, then OOF with best config ----------
search = RandomizedSearchCV(
    HistGradientBoostingRegressor(early_stopping=True, random_state=42),
    param_distributions={
        "learning_rate": loguniform(0.01, 0.1),
        "max_leaf_nodes": randint(7, 32),
        "min_samples_leaf": randint(5, 41),
        "l2_regularization": uniform(0, 5),
        "max_iter": randint(300, 1001),
    },
    n_iter=20,
    cv=3,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_tr, y_tr)
best_hgb_params = search.best_params_
print(f"HGB_SEARCH_BEST: {best_hgb_params}  SEARCH_RMSE: {-search.best_score_:.6f}")
print(f"HGB_SEARCH_TIME: {time.time() - T0:.1f}s")


def make_hgb():
    p = dict(best_hgb_params)
    p["max_iter"] = int(p["max_iter"])
    p["max_leaf_nodes"] = int(p["max_leaf_nodes"])
    p["min_samples_leaf"] = int(p["min_samples_leaf"])
    return HistGradientBoostingRegressor(early_stopping=True, random_state=42, **p)


oof_hgb = np.zeros(len(y_tr))
for tr_idx, va_idx in splits:
    m = make_hgb()
    m.fit(X_tr[tr_idx], y_tr[tr_idx])
    oof_hgb[va_idx] = m.predict(X_tr[va_idx])
hgb_rmse = rmse(oof_hgb, y_tr)
print(f"HGB_CV: {hgb_rmse:.6f}")

# ---------- (3) ExtraTrees OOF ----------
def make_et():
    return ExtraTreesRegressor(n_estimators=500, max_features=0.5,
                               min_samples_leaf=2, n_jobs=-1, random_state=42)


oof_et = np.zeros(len(y_tr))
for tr_idx, va_idx in splits:
    m = make_et()
    m.fit(X_tr[tr_idx], y_tr[tr_idx])
    oof_et[va_idx] = m.predict(X_tr[va_idx])
et_rmse = rmse(oof_et, y_tr)
print(f"ET_CV: {et_rmse:.6f}")

# ---------- (4) ElasticNetCV OOF (second linear model) ----------
def make_enet():
    return ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9],
                        alphas=np.logspace(-4, 0, 30),
                        cv=3, max_iter=5000, n_jobs=-1, random_state=42)


oof_enet = np.zeros(len(y_tr))
for tr_idx, va_idx in splits:
    m = make_enet()
    m.fit(X_tr[tr_idx], y_tr[tr_idx])
    oof_enet[va_idx] = m.predict(X_tr[va_idx])
enet_rmse = rmse(oof_enet, y_tr)
print(f"ENET_CV: {enet_rmse:.6f}")

# ---------- Blend search: 4 models, weights sum to 1, step 0.05 ----------
model_names = ["ridge", "hgb", "et", "enet"]
oof_mat = np.column_stack([oof_ridge, oof_hgb, oof_et, oof_enet])

best_w = np.array([1.0, 0.0, 0.0, 0.0])
best_blend_rmse = ridge_rmse
for a, b, c in itertools.product(range(21), repeat=3):
    if a + b + c > 20:
        continue
    d = 20 - a - b - c
    w = np.array([a, b, c, d]) / 20.0
    r = rmse(oof_mat @ w, y_tr)
    if r < best_blend_rmse:
        best_blend_rmse, best_w = r, w

print("BEST_BLEND_WEIGHTS: " + ", ".join(
    f"{n}={w:.2f}" for n, w in zip(model_names, best_w)))
print(f"BLEND_CV: {best_blend_rmse:.6f}")

# Keep blend only if it beats ridge alone by more than 0.002
use_blend = (ridge_rmse - best_blend_rmse) > 0.002
if use_blend:
    final_w = best_w
    chosen_cv = best_blend_rmse
    print("DECISION: blend")
else:
    final_w = np.array([1.0, 0.0, 0.0, 0.0])
    chosen_cv = ridge_rmse
    print("DECISION: ridge alone")

print(f"VAL_SCORE: {chosen_cv:.6f}")

# ---------- Final fits on all filtered training data ----------
test_preds = {}
if final_w[0] > 0:
    m = RidgeCV(alphas=alphas)
    m.fit(X_tr, y_tr)
    test_preds["ridge"] = m.predict(X_test)
if final_w[1] > 0:
    m = make_hgb()
    m.fit(X_tr, y_tr)
    test_preds["hgb"] = m.predict(X_test)
if final_w[2] > 0:
    m = make_et()
    m.fit(X_tr, y_tr)
    test_preds["et"] = m.predict(X_test)
if final_w[3] > 0:
    m = make_enet()
    m.fit(X_tr, y_tr)
    test_preds["enet"] = m.predict(X_test)
if not test_preds:
    m = RidgeCV(alphas=alphas)
    m.fit(X_tr, y_tr)
    test_preds["ridge"] = m.predict(X_test)
    final_w = np.array([1.0, 0.0, 0.0, 0.0])

pred_log = np.zeros(len(X_test))
for name, w in zip(model_names, final_w):
    if w > 0:
        pred_log += w * test_preds[name]

pred = np.clip(np.expm1(pred_log), 1.0, None)

sub = pd.DataFrame({"Id": test["Id"].values, "SalePrice": pred})
sub = sub.set_index("Id").loc[sample["Id"].values].reset_index()
sub[["Id", "SalePrice"]].to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(sub), "rows")
print(f"TOTAL_TIME: {time.time() - T0:.1f}s")
