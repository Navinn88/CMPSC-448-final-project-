import time
import itertools
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

t0 = time.time()
HGB_BUDGET = 120.0   # seconds after start: no new HGB config begins past this
HGB_CFG_EST = 35.0   # rough upper bound on seconds per HGB config (5 folds)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

NONE_COLS = [
    "Alley", "PoolQC", "Fence", "MiscFeature", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]
DROP_RARE = ["Utilities", "Street", "Condition2", "RoofMatl", "Heating"]
ORD_COLS = ["ExterQual", "KitchenQual", "BsmtQual", "BsmtCond", "HeatingQC",
            "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
ORD_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
SKEW_COLS = ["LotArea", "GrLivArea", "TotalBsmtSF", "1stFlrSF", "MasVnrArea",
             "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
PORCH_COLS = ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
ENG_LOG_COLS = ["TotalSF", "TotalPorchSF", "QualSF"]
DROP_IDS = ["Id", "SalePrice"]


def drop_ids(df):
    # test.csv has no SalePrice; drop only the columns that exist
    return df.drop(columns=[c for c in DROP_IDS if c in df.columns])


def fit_stats(tr):
    """Statistics learned from the training fold only."""
    return {
        "lf_nb": tr.groupby("Neighborhood")["LotFrontage"].median(),
        "lf_glob": tr["LotFrontage"].median(),
        "gr_nb": tr.groupby("Neighborhood")["GrLivArea"].median(),
        "gr_glob": tr["GrLivArea"].median(),
    }


def engineer(df_in, stats):
    df = df_in.copy()

    df["LotFrontage_na"] = df["LotFrontage"].isna().astype(int)
    df["MasVnrArea_na"] = df["MasVnrArea"].isna().astype(int)
    df["GarageYrBlt_na"] = df["GarageYrBlt"].isna().astype(int)

    df = df.drop(columns=[c for c in DROP_RARE if c in df.columns])

    df["LotFrontage"] = (df["LotFrontage"]
                         .fillna(df["Neighborhood"].map(stats["lf_nb"]))
                         .fillna(stats["lf_glob"]))
    df["NbhdGrLivMed"] = (df["Neighborhood"].map(stats["gr_nb"])
                          .fillna(stats["gr_glob"]))

    for c in NONE_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("None")

    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)

    for c in ORD_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("None").map(ORD_MAP).fillna(0).astype(float)

    df["MSSubClass"] = df["MSSubClass"].astype(str)

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["WasRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["TotalPorchSF"] = df[PORCH_COLS].sum(axis=1)
    df["QualSF"] = df["OverallQual"] * df["GrLivArea"]

    for c in SKEW_COLS + ENG_LOG_COLS + ["NbhdGrLivMed"]:
        df["log_" + c] = np.log1p(df[c].clip(lower=0))
        df = df.drop(columns=[c])

    return df


def make_pre(X, scale):
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = (make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
                if scale else SimpleImputer(strategy="median"))
    cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])


def ridge_model(X, alpha):
    return make_pipeline(make_pre(X, scale=True), Ridge(alpha=alpha))


def hgb_model(X, lr, leaf, msl, l2):
    return make_pipeline(make_pre(X, scale=False), HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=lr,
        max_iter=500,
        max_leaf_nodes=leaf,
        min_samples_leaf=msl,
        l2_regularization=l2,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    ))


def et_model(X):
    return make_pipeline(make_pre(X, scale=False), ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=0.5,
        random_state=42, n_jobs=1))


def build(train_part, apply_part):
    stats = fit_stats(train_part)
    Xtr = engineer(drop_ids(train_part), stats)
    Xap = engineer(drop_ids(apply_part), stats)
    return Xtr, Xap, stats


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


# ---------- 5-fold CV on train only: build fold features once ----------
y_all = np.log1p(train["SalePrice"].values)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

folds = []
for tr_idx, va_idx in kf.split(train):
    tr = train.iloc[tr_idx]
    tr = tr[tr["GrLivArea"] <= 4000]  # outlier removal: training fold only
    va = train.iloc[va_idx]
    Xtr, Xva, _ = build(tr, va)
    ytr = np.log1p(tr["SalePrice"].values)
    folds.append((Xtr, ytr, Xva, va_idx))


def oof_for(builder):
    oof = np.zeros(len(train))
    for Xtr, ytr, Xva, va_idx in folds:
        m = builder(Xtr)
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    return oof


# ---------- (1) Ridge alpha selection ----------
ridge_scores, ridge_oofs = {}, {}
for a in [10.0, 30.0, 100.0]:
    ridge_oofs[a] = oof_for(lambda X, a=a: ridge_model(X, a))
    ridge_scores[a] = rmse(y_all, ridge_oofs[a])
best_ridge_alpha = min(ridge_scores, key=ridge_scores.get)
oof_ridge = ridge_oofs[best_ridge_alpha]
print(f"Ridge best alpha={best_ridge_alpha}: RMSLE={ridge_scores[best_ridge_alpha]:.6f}")

# ---------- (2) ExtraTrees (diverse model) ----------
oof_et = oof_for(et_model)
print(f"ExtraTrees: RMSLE={rmse(y_all, oof_et):.6f}")

# ---------- (3) HGB grid search with time guard ----------
HGB_GRID = list(itertools.product([0.02, 0.05], [15, 31], [10, 20], [0.0, 1.0]))
best_hgb = None
cfg_times = []
for (lr, leaf, msl, l2) in HGB_GRID:
    elapsed = time.time() - t0
    est = max(cfg_times) if cfg_times else HGB_CFG_EST
    if elapsed + est > HGB_BUDGET:
        print("Time budget reached; stopping HGB search.")
        break
    t_cfg = time.time()
    oof = oof_for(lambda X, lr=lr, leaf=leaf, msl=msl, l2=l2: hgb_model(X, lr, leaf, msl, l2))
    cfg_times.append(time.time() - t_cfg)
    s = rmse(y_all, oof)
    print(f"HGB lr={lr} leaf={leaf} msl={msl} l2={l2}: RMSLE={s:.6f}")
    if best_hgb is None or s < best_hgb[1]:
        best_hgb = ((lr, leaf, msl, l2), s, oof)

hgb_cfg, hgb_score, oof_hgb = best_hgb
print(f"Best HGB cfg={hgb_cfg}: RMSLE={hgb_score:.6f}")

# ---------- (4) Blend search over weights (hgb, et, ridge) on OOF ----------
steps = np.round(np.arange(0.0, 1.0 + 1e-9, 0.1), 1)
candidates = []
for wh in steps:
    for we in steps:
        wr = round(1.0 - wh - we, 1)
        if wr < -1e-9:
            continue
        wr = max(wr, 0.0)
        blend = wh * oof_hgb + we * oof_et + wr * oof_ridge
        candidates.append(((float(wh), float(we), float(wr)), rmse(y_all, blend)))

# PM rule: HGB alone only if it beats Ridge by more than 0.002
ridge_only_score = ridge_scores[best_ridge_alpha]
filtered = []
for (w, s) in candidates:
    if w[0] == 1.0 and w[1] == 0.0 and not (s < ridge_only_score - 0.002):
        continue
    filtered.append((w, s))
best_w, best_blend_score = min(filtered, key=lambda t: t[1])
print(f"Best blend weights (hgb, et, ridge)={best_w}: RMSLE={best_blend_score:.6f}")
print(f"VAL_SCORE: {best_blend_score:.6f}")

# ---------- Final refit on all training rows (outliers removed from training only) ----------
train_f = train[train["GrLivArea"] <= 4000]
Xf, X_test, _ = build(train_f, test)
yf = np.log1p(train_f["SalePrice"].values)

wh, we, wr = best_w
pred_log = np.zeros(len(X_test))
if wh > 0:
    m = hgb_model(Xf, *hgb_cfg)
    m.fit(Xf, yf)
    pred_log += wh * m.predict(X_test)
if we > 0:
    m = et_model(Xf)
    m.fit(Xf, yf)
    pred_log += we * m.predict(X_test)
if wr > 0:
    m = ridge_model(Xf, best_ridge_alpha)
    m.fit(Xf, yf)
    pred_log += wr * m.predict(X_test)

pred = np.clip(np.expm1(pred_log), 1.0, None)

sub = pd.DataFrame({"Id": test["Id"].values, "SalePrice": pred})
sub = sub[sample.columns.tolist()]
sub.to_csv("submission.csv", index=False)

print(f"Rows written: {len(sub)}; elapsed {time.time() - t0:.1f}s")
