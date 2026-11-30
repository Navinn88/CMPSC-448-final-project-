import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

TARGET = "SalePrice"
ID = "Id"

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

y = np.log1p(train[TARGET].values)
n_train = len(train)

# Combine for consistent feature engineering / encoding
full = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)

# Feature engineering
full["TotalSF"] = full["TotalBsmtSF"] + full["1stFlrSF"] + full["2ndFlrSF"]
full["TotalBath"] = (full["FullBath"] + 0.5 * full["HalfBath"]
                     + full["BsmtFullBath"] + 0.5 * full["BsmtHalfBath"])
full["TotalPorchSF"] = (full["OpenPorchSF"] + full["EnclosedPorch"]
                        + full["3SsnPorch"] + full["ScreenPorch"] + full["WoodDeckSF"])
full["HouseAge"] = full["YrSold"] - full["YearBuilt"]
full["RemodAge"] = full["YrSold"] - full["YearRemodAdd"]
full["IsRemodeled"] = (full["YearRemodAdd"] != full["YearBuilt"]).astype(int)
full["HasPool"] = (full["PoolArea"] > 0).astype(int)
full["HasGarage"] = (full["GarageArea"] > 0).astype(int)
full["HasBsmt"] = (full["TotalBsmtSF"] > 0).astype(int)
full["QualSF"] = full["OverallQual"] * full["GrLivArea"]

# Missing values
cat_cols = full.select_dtypes(include="object").columns
num_cols = full.select_dtypes(exclude="object").columns
full[cat_cols] = full[cat_cols].fillna("None")
full[num_cols] = full[num_cols].fillna(full[num_cols].median())

# Ordinal-like quality mapping for some features
qual_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
for c in qual_cols:
    if c in full.columns:
        full[c + "_ord"] = full[c].map(qual_map).fillna(0)

# One-hot encode
X_all = pd.get_dummies(full, drop_first=False)
X_all = X_all.drop(columns=[ID])
X_all = X_all.astype(float)

X = X_all.iloc[:n_train].values
X_test = X_all.iloc[n_train:].values
test_ids = test[ID].values


def make_models():
    gbr = GradientBoostingRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=4,
        min_samples_leaf=10, subsample=0.8, max_features=0.5,
        loss="huber", random_state=42)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    return gbr, ridge


def rmsle_from_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


# Hold-out validation using only train.csv
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
gbr, ridge = make_models()
gbr.fit(X_tr, y_tr)
ridge.fit(X_tr, y_tr)
p_gbr = gbr.predict(X_va)
p_ridge = ridge.predict(X_va)
p_ens = 0.7 * p_gbr + 0.3 * p_ridge
val_score = rmsle_from_log(p_ens, y_va)
print(f"GBR holdout RMSLE: {rmsle_from_log(p_gbr, y_va):.5f}")
print(f"Ridge holdout RMSLE: {rmsle_from_log(p_ridge, y_va):.5f}")
print(f"Ensemble holdout RMSLE: {val_score:.5f}")
print(f"VAL_SCORE: {val_score:.5f}")

# Final fit on ALL of train.csv
gbr, ridge = make_models()
gbr.fit(X, y)
ridge.fit(X, y)
pred_log = 0.7 * gbr.predict(X_test) + 0.3 * ridge.predict(X_test)
pred = np.expm1(pred_log)
pred = np.clip(pred, 1000, None)

sub = pd.DataFrame({ID: test_ids, TARGET: pred})
# Match sample_submission ordering and columns exactly
sub = sample[[ID]].merge(sub, on=ID, how="left")
sub = sub[[ID, TARGET]]
sub.to_csv("submission.csv", index=False)
print("submission.csv written with", len(sub), "rows")
