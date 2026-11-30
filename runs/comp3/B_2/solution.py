import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

TARGET = "SalePrice"
y = np.log1p(train[TARGET].values)
test_ids = test["Id"].values

full = pd.concat([train.drop(columns=[TARGET, "Id"]),
                  test.drop(columns=["Id"])], axis=0, ignore_index=True)
n_train = len(train)

# ---- Missing-value handling ----
none_cols_num = ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
                 "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]
for c in full.columns:
    if full[c].dtype == object:
        full[c] = full[c].fillna("None")
full["LotFrontage_missing"] = full["LotFrontage"].isna().astype(int)
full["LotFrontage"] = full.groupby("Neighborhood")["LotFrontage"].transform(
    lambda s: s.fillna(s.median()))
full["LotFrontage"] = full["LotFrontage"].fillna(full["LotFrontage"].median())
for c in none_cols_num:
    full[c] = full[c].fillna(0)
full["Electrical"] = full["Electrical"].fillna("SBrkr")
for c in full.columns:
    if full[c].dtype != object and full[c].isna().any():
        full[c] = full[c].fillna(full[c].median())

# ---- Feature engineering ----
full["TotalSF"] = full["TotalBsmtSF"] + full["1stFlrSF"] + full["2ndFlrSF"]
full["TotalBath"] = (full["FullBath"] + 0.5 * full["HalfBath"]
                     + full["BsmtFullBath"] + 0.5 * full["BsmtHalfBath"])
full["TotalPorchSF"] = (full["OpenPorchSF"] + full["EnclosedPorch"] + full["3SsnPorch"]
                        + full["ScreenPorch"] + full["WoodDeckSF"])
full["Age"] = full["YrSold"] - full["YearBuilt"]
full["RemodAge"] = full["YrSold"] - full["YearRemodAdd"]
full["IsRemod"] = (full["YearRemodAdd"] != full["YearBuilt"]).astype(int)
full["QualSF"] = full["OverallQual"] * full["GrLivArea"]
full["HasPool"] = (full["PoolArea"] > 0).astype(int)
full["HasGarage"] = (full["GarageArea"] > 0).astype(int)
full["HasBsmt"] = (full["TotalBsmtSF"] > 0).astype(int)
full["HasFireplace"] = (full["Fireplaces"] > 0).astype(int)
full["HasSecondFloor"] = (full["2ndFlrSF"] > 0).astype(int)
full["MoSold_sin"] = np.sin(2 * np.pi * full["MoSold"] / 12)
full["MoSold_cos"] = np.cos(2 * np.pi * full["MoSold"] / 12)

# ---- Log-transform skewed numeric features ----
num_cols = full.select_dtypes(include=[np.number]).columns
skew = full[num_cols].apply(lambda s: s.skew())
skewed = skew[skew.abs() > 0.75].index
for c in skewed:
    if (full[c] >= 0).all():
        full[c] = np.log1p(full[c])

# ---- Encode categoricals (unsupervised one-hot on combined data) ----
X_all = pd.get_dummies(full, drop_first=False, dtype=float).fillna(0)
X_tr = X_all.iloc[:n_train].values
X_te = X_all.iloc[n_train:].values


def fit_base(Xa, ya, Xb):
    """Return (lasso, hgb) predictions on Xb, log scale."""
    sc = StandardScaler().fit(Xa)
    Xa_s, Xb_s = sc.transform(Xa), sc.transform(Xb)
    p_l = LassoCV(alphas=np.logspace(-4, -1, 30), cv=5, max_iter=10000,
                  random_state=0).fit(Xa_s, ya).predict(Xb_s)
    p_h = HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=800, max_leaf_nodes=15, min_samples_leaf=15,
        l2_regularization=1.0, random_state=0).fit(Xa, ya).predict(Xb)
    return p_l, p_h


# ---- 5-fold CV on train: out-of-fold predictions for each base model ----
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((n_train, 2))
for tr_idx, va_idx in kf.split(X_tr):
    oof[va_idx] = np.column_stack(fit_base(X_tr[tr_idx], y[tr_idx], X_tr[va_idx]))

print(f"Lasso-only CV RMSLE: {np.sqrt(mean_squared_error(y, oof[:, 0])):.5f}")
print(f"HGB-only CV RMSLE: {np.sqrt(mean_squared_error(y, oof[:, 1])):.5f}")

# ---- Blend weight on the 2-simplex, chosen on OOF predictions ----
weights = np.linspace(0.0, 1.0, 21)
scores = [np.sqrt(mean_squared_error(y, w * oof[:, 0] + (1 - w) * oof[:, 1])) for w in weights]
best_w = float(weights[int(np.argmin(scores))])
rmse = scores[int(np.argmin(scores))]
print(f"Best blend weights (Lasso, HGB): [{best_w:.2f}, {1 - best_w:.2f}]")
print(f"VAL_SCORE: {rmse:.6f}")

# ---- Final fit on all train, predict test ----
p_l_te, p_h_te = fit_base(X_tr, y, X_te)
pred_log = best_w * p_l_te + (1 - best_w) * p_h_te
pred = np.clip(np.expm1(pred_log), 1000, None)

sub = pd.DataFrame({"Id": test_ids, "SalePrice": pred})
sub = sample[["Id"]].merge(sub, on="Id", how="left")
sub["SalePrice"] = sub["SalePrice"].fillna(sub["SalePrice"].median())
sub.to_csv("submission.csv", index=False)
print("submission.csv written with", len(sub), "rows")
