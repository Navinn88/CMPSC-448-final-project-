import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

T0 = time.time()


def stamp(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

ID = "Id"
TARGET = "SalePrice"

NONE_CAT = [
    "Alley", "PoolQC", "Fence", "MiscFeature", "FireplaceQu", "MasVnrType",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
]
QUAL_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
QMAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
SKEW_COLS = ["LotArea", "GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
             "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "MiscVal", "LotFrontage",
             "MasVnrArea", "OpenPorchSF", "WoodDeckSF", "EnclosedPorch",
             "ScreenPorch", "3SsnPorch", "PoolArea", "LowQualFinSF"]
FE_CONT = ["TotalSF", "TotalPorchSF", "Qual_x_Area"]

# Single HGB config (speed-constrained)
HGB_CFG = dict(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=20)


def fit_stats(fit_df):
    st = {}
    st["nb_med"] = fit_df.groupby("Neighborhood")["LotFrontage"].median()
    st["lf_global"] = fit_df["LotFrontage"].median()
    st["num_med"] = fit_df.select_dtypes(include=[np.number]).median()
    st["obj_cols"] = [c for c in fit_df.columns if fit_df[c].dtype == object]
    st["obj_mode"] = {}
    for c in st["obj_cols"]:
        s = fit_df[c].fillna("None") if c in NONE_CAT else fit_df[c]
        m = s.mode()
        st["obj_mode"][c] = m.iloc[0] if len(m) else "None"
    return st


def clean(df, st):
    df = df.copy()
    df["LotFrontage_na"] = df["LotFrontage"].isna().astype(float)
    df["GarageYrBlt_na"] = df["GarageYrBlt"].isna().astype(float)
    for c in NONE_CAT:
        if c in df.columns:
            df[c] = df[c].fillna("None")
    df["LotFrontage"] = (df["LotFrontage"]
                         .fillna(df["Neighborhood"].map(st["nb_med"]))
                         .fillna(st["lf_global"]))
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)
    for c in st["obj_cols"]:
        if c in df.columns:
            df[c] = df[c].fillna(st["obj_mode"][c])
    for c in df.columns:
        if df[c].dtype != object and df[c].isna().any():
            fill = st["num_med"].get(c, 0.0)
            if pd.isna(fill):
                fill = 0.0
            df[c] = df[c].fillna(fill)
    for c in QUAL_COLS:
        if c in df.columns:
            df[c] = df[c].map(QMAP).fillna(0).astype(float)
    return df


def add_fe(df):
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
                          + df["ScreenPorch"] + df["WoodDeckSF"])
    df["HasPool"] = (df["PoolArea"] > 0).astype(float)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(float)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(float)
    df["Qual_x_Area"] = df["OverallQual"] * df["GrLivArea"]
    return df


def build(fit_df, apply_df):
    """All preprocessing fit on fit_df only; returns unscaled numeric matrices."""
    fit_df = fit_df.drop(columns=[ID, TARGET], errors="ignore")
    apply_df = apply_df.drop(columns=[ID, TARGET], errors="ignore")
    st = fit_stats(fit_df)
    fit_c = add_fe(clean(fit_df, st))
    app_c = add_fe(clean(apply_df, st))
    for c in SKEW_COLS + FE_CONT:
        if c in fit_c.columns:
            fit_c[c] = np.log1p(fit_c[c].clip(lower=0))
            app_c[c] = np.log1p(app_c[c].clip(lower=0))
    cat_cols = [c for c in fit_c.columns if fit_c[c].dtype == object]
    num_cols = [c for c in fit_c.columns if c not in cat_cols]
    fit_dum = pd.get_dummies(fit_c[cat_cols], dtype=float)
    app_dum = pd.get_dummies(app_c[cat_cols], dtype=float).reindex(
        columns=fit_dum.columns, fill_value=0.0)
    Xf = np.hstack([fit_c[num_cols].astype(float).values, fit_dum.values])
    Xa = np.hstack([app_c[num_cols].astype(float).values, app_dum.values])
    return Xf, Xa


def drop_outliers(df):
    return df[df["GrLivArea"] <= 4000]


def make_enet():
    # Reduced grid: 8 alphas x 2 l1_ratios, 5-fold inner CV
    return ElasticNetCV(alphas=np.logspace(-3.5, -1, 8),
                        l1_ratio=[0.5, 0.9],
                        max_iter=3000, cv=5, n_jobs=-1, random_state=42)


def make_hgb():
    return HistGradientBoostingRegressor(
        l2_regularization=1.0, early_stopping=False, random_state=42, **HGB_CFG)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_both(fit_df, apply_df):
    Xf, Xa = build(fit_df, apply_df)
    yf = np.log1p(fit_df[TARGET].values)
    sc = StandardScaler().fit(Xf)
    p_enet = make_enet().fit(sc.transform(Xf), yf).predict(sc.transform(Xa))
    p_hgb = make_hgb().fit(Xf, yf).predict(Xa)
    return p_enet, p_hgb


# ---- 5-fold OOF ----
y_all = np.log1p(train[TARGET].values)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_enet = np.zeros(len(train))
oof_hgb = np.zeros(len(train))

stamp("Starting 5-fold OOF")
for i, (tr_idx, va_idx) in enumerate(kf.split(train), 1):
    t_f = time.time()
    fit_df = drop_outliers(train.iloc[tr_idx])
    p_e, p_h = fit_both(fit_df, train.iloc[va_idx])
    oof_enet[va_idx] = p_e
    oof_hgb[va_idx] = p_h
    stamp(f"fold {i}/5 done in {time.time() - t_f:.1f}s")

print(f"ElasticNet OOF RMSE: {rmse(oof_enet, y_all):.6f}")
print(f"HGB OOF RMSE: {rmse(oof_hgb, y_all):.6f}")

# ---- Blend weight chosen on OOF only ----
grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
best_w, best_score = 0.0, np.inf
for w in grid:
    s = rmse(w * oof_enet + (1 - w) * oof_hgb, y_all)
    if s < best_score:
        best_w, best_score = float(w), s
print(f"Blend weight (ElasticNet): {best_w:.2f}, blend OOF RMSE: {best_score:.6f}")
print(f"VAL_SCORE: {best_score:.6f}")

# ---- Final refit on all training rows (outliers dropped) ----
stamp("Starting final refit")
t_f = time.time()
full_fit = drop_outliers(train)
p_enet_test, p_hgb_test = fit_both(full_fit, test)
stamp(f"final refit done in {time.time() - t_f:.1f}s")

blend_log = best_w * p_enet_test + (1 - best_w) * p_hgb_test
preds = np.maximum(np.expm1(blend_log), 1.0)

submission = pd.DataFrame({ID: test[ID].values, TARGET: preds})

assert list(submission.columns) == list(sample.columns), "column mismatch"
assert len(submission) == len(test), "row count mismatch"
assert submission[TARGET].isna().sum() == 0, "NaN predictions"
assert (submission[TARGET] > 0).all(), "non-positive predictions"
assert (submission[ID].values == test[ID].values).all(), "Id mismatch"

submission.to_csv("submission.csv", index=False)
stamp(f"Saved submission.csv with {len(submission)} rows")
