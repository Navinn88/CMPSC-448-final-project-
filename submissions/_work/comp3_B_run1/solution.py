import numpy as np
import pandas as pd
from itertools import product
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target_col = "SalePrice"
id_col = "Id"

y = np.log1p(train[target_col].values)
n_train = len(train)

full = pd.concat([train.drop(columns=[target_col]), test], axis=0, ignore_index=True)
full = full.drop(columns=[id_col])

# Feature engineering
full["TotalSF"] = full["TotalBsmtSF"] + full["1stFlrSF"] + full["2ndFlrSF"]
full["TotalBath"] = (full["FullBath"] + 0.5 * full["HalfBath"]
                     + full["BsmtFullBath"] + 0.5 * full["BsmtHalfBath"])
full["TotalPorchSF"] = (full["OpenPorchSF"] + full["EnclosedPorch"]
                        + full["3SsnPorch"] + full["ScreenPorch"] + full["WoodDeckSF"])
full["HouseAge"] = full["YrSold"] - full["YearBuilt"]
full["RemodAge"] = full["YrSold"] - full["YearRemodAdd"]
full["QualSF"] = full["OverallQual"] * full["GrLivArea"]

# Categorical handling
cat_cols = full.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in full.columns if c not in cat_cols]

# Missing indicators for numerics with NaN
na_num = [c for c in num_cols if full[c].isna().any()]
for c in na_num:
    full[c + "_na"] = full[c].isna().astype(int)

full[cat_cols] = full[cat_cols].fillna("None")
for c in num_cols:
    if full[c].isna().any():
        full[c] = full[c].fillna(full[c].median())

# Log-transform skewed positive numerics
num_cols = [c for c in full.columns if c not in cat_cols]
for c in num_cols:
    if full[c].min() >= 0 and full[c].skew() > 0.75:
        full[c] = np.log1p(full[c])

# One-hot encoding (unsupervised, on combined train+test)
X_all = pd.get_dummies(full, columns=cat_cols, dummy_na=False).astype(float)
X_train = X_all.iloc[:n_train].values
X_test = X_all.iloc[n_train:].values

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(X_train))

# Tune Ridge alpha by CV (grid extended past the previous upper edge)
best_alpha, best_ridge_score, best_oof_r = None, np.inf, None
for alpha in [10.0, 30.0, 100.0, 300.0]:
    oof = np.zeros(n_train)
    for tr, va in folds:
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X_train[tr], y[tr])
        oof[va] = m.predict(X_train[va])
    s = rmse(y, oof)
    print(f"Ridge alpha={alpha}: CV RMSLE {s:.5f}")
    if s < best_ridge_score:
        best_alpha, best_ridge_score, best_oof_r = alpha, s, oof

def make_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))

def make_hgb():
    return HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=900, max_leaf_nodes=15,
        min_samples_leaf=15, l2_regularization=1.0, random_state=42)

def make_et():
    return ExtraTreesRegressor(
        n_estimators=500, max_features=0.3, min_samples_leaf=2,
        n_jobs=-1, random_state=42)

# OOF predictions for HGB and ExtraTrees
oof_h = np.zeros(n_train)
oof_e = np.zeros(n_train)
for tr, va in folds:
    oof_h[va] = make_hgb().fit(X_train[tr], y[tr]).predict(X_train[va])
    oof_e[va] = make_et().fit(X_train[tr], y[tr]).predict(X_train[va])

print(f"Ridge CV RMSLE: {rmse(y, best_oof_r):.5f} (alpha={best_alpha})")
print(f"HGB CV RMSLE:   {rmse(y, oof_h):.5f}")
print(f"ET CV RMSLE:    {rmse(y, oof_e):.5f}")

# Blend weights on a coarse simplex grid, chosen on OOF predictions
oofs = [best_oof_r, oof_h, oof_e]
grid = np.arange(0.0, 1.0001, 0.1)
best_w, best_blend = None, np.inf
for w1, w2 in product(grid, grid):
    w3 = 1.0 - w1 - w2
    if w3 < -1e-9:
        continue
    w = np.array([w1, w2, max(w3, 0.0)])
    blend = sum(wi * oi for wi, oi in zip(w, oofs))
    s = rmse(y, blend)
    if s < best_blend:
        best_blend, best_w = s, w
print(f"Blend weights (ridge, hgb, et): {np.round(best_w, 2)}")
print(f"Blend CV RMSLE: {best_blend:.5f}")
print(f"VAL_SCORE: {best_blend:.6f}")

# Final fit on all training data
m1 = make_ridge().fit(X_train, y)
m2 = make_hgb().fit(X_train, y)
m3 = make_et().fit(X_train, y)
pred_log = (best_w[0] * m1.predict(X_test)
            + best_w[1] * m2.predict(X_test)
            + best_w[2] * m3.predict(X_test))
pred = np.expm1(pred_log)

test_ids = test[id_col].values
sub = pd.DataFrame({id_col: test_ids, target_col: pred})
sub = sample[[id_col]].merge(sub, on=id_col, how="left")
sub[target_col] = sub[target_col].fillna(sub[target_col].median())
sub.to_csv("submission.csv", index=False)
print("submission.csv written with shape", sub.shape)
