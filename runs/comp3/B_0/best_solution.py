import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

start = time.time()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target = "SalePrice"
y = np.log1p(train[target].values)
n_train = len(train)

full = pd.concat([train.drop(columns=[target]), test], axis=0, ignore_index=True)
full = full.drop(columns=["Id"])

# Ordinal encoding of quality/condition columns (NaN -> 0 meaning "no feature")
qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
for c in qual_cols:
    full[c + "_ord"] = full[c].map(qual_map).fillna(0).astype(float)

# Feature engineering (no target used)
full["TotalSF"] = full["TotalBsmtSF"] + full["1stFlrSF"] + full["2ndFlrSF"]
full["TotalBath"] = full["FullBath"] + 0.5 * full["HalfBath"] + full["BsmtFullBath"] + 0.5 * full["BsmtHalfBath"]
full["TotalPorchSF"] = (full["OpenPorchSF"] + full["EnclosedPorch"] + full["3SsnPorch"]
                        + full["ScreenPorch"] + full["WoodDeckSF"])
full["Age"] = full["YrSold"] - full["YearBuilt"]
full["RemodAge"] = full["YrSold"] - full["YearRemodAdd"]
full["HasPool"] = (full["PoolArea"] > 0).astype(int)
full["HasGarage"] = (full["GarageArea"] > 0).astype(int)
full["HasBsmt"] = (full["TotalBsmtSF"] > 0).astype(int)
full["HasFireplace"] = (full["Fireplaces"] > 0).astype(int)
full["QualSF"] = full["OverallQual"] * full["TotalSF"]
full["QualLiv"] = full["OverallQual"] * full["GrLivArea"]
full["ExtQualSum"] = full["ExterQual_ord"] + full["KitchenQual_ord"] + full["BsmtQual_ord"]

# Missing handling
cat_cols = full.select_dtypes(include=["object"]).columns.tolist()
num_cols = full.select_dtypes(exclude=["object"]).columns.tolist()
full[cat_cols] = full[cat_cols].fillna("None")
for c in num_cols:
    if full[c].isna().any():
        full[c + "_missing"] = full[c].isna().astype(int)
        full[c] = full[c].fillna(full[c].median())

# Log-transform skewed numerics
skew = full[num_cols].skew()
skew_cols = skew[skew > 0.75].index.tolist()
for c in skew_cols:
    if (full[c] >= 0).all():
        full[c] = np.log1p(full[c])

full = pd.get_dummies(full, columns=cat_cols, dummy_na=False)
full = full.astype(float)

X_all = full.iloc[:n_train].values
X_test = full.iloc[n_train:].values

def make_hgb():
    return HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=800, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1.0, random_state=42)

def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for tr_idx, va_idx in kf.split(X_all):
    hgb = make_hgb().fit(X_all[tr_idx], y[tr_idx])
    rdg = make_ridge().fit(X_all[tr_idx], y[tr_idx])
    pred = 0.5 * hgb.predict(X_all[va_idx]) + 0.5 * rdg.predict(X_all[va_idx])
    scores.append(np.sqrt(np.mean((pred - y[va_idx]) ** 2)))

val_score = float(np.mean(scores))
print(f"Fold RMSLE: {np.round(scores, 5)}")
print(f"VAL_SCORE: {val_score:.6f}")

# Final fit on all train data
hgb_final = make_hgb().fit(X_all, y)
rdg_final = make_ridge().fit(X_all, y)
test_pred_log = 0.5 * hgb_final.predict(X_test) + 0.5 * rdg_final.predict(X_test)
test_pred = np.expm1(test_pred_log)

test_ids = test["Id"].values
pred_df = pd.DataFrame({"Id": test_ids, target: test_pred})
submission = sample[["Id"]].merge(pred_df, on="Id", how="left")
submission[target] = submission[target].fillna(np.median(test_pred))
submission.to_csv("submission.csv", index=False)

print(f"Wrote submission.csv with {len(submission)} rows in {time.time() - start:.1f}s")
