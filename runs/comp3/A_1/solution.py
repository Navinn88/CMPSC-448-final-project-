import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

SEED = 42
np.random.seed(SEED)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target = "SalePrice"
id_col = "Id"

y = np.log1p(train[target].values)
n_train = len(train)

# Combine for consistent encoding
all_df = pd.concat(
    [train.drop(columns=[id_col, target]), test.drop(columns=[id_col])],
    axis=0, ignore_index=True
)

# Feature engineering
all_df["TotalSF"] = all_df["TotalBsmtSF"] + all_df["1stFlrSF"] + all_df["2ndFlrSF"]
all_df["TotalBath"] = (all_df["FullBath"] + 0.5 * all_df["HalfBath"]
                       + all_df["BsmtFullBath"] + 0.5 * all_df["BsmtHalfBath"])
all_df["HouseAge"] = all_df["YrSold"] - all_df["YearBuilt"]
all_df["RemodAge"] = all_df["YrSold"] - all_df["YearRemodAdd"]
all_df["TotalPorchSF"] = (all_df["OpenPorchSF"] + all_df["EnclosedPorch"]
                          + all_df["3SsnPorch"] + all_df["ScreenPorch"] + all_df["WoodDeckSF"])

# MSSubClass is categorical
all_df["MSSubClass"] = all_df["MSSubClass"].astype(str)

# Missing values
cat_cols = all_df.select_dtypes(include="object").columns.tolist() + ["MSSubClass"]
num_cols = [c for c in all_df.columns if c not in cat_cols]
for c in cat_cols:
    all_df[c] = all_df[c].fillna("None")
for c in num_cols:
    all_df[c] = all_df[c].fillna(all_df[c].median())

# Log-transform skewed numeric features
skewed = []
for c in num_cols:
    v = all_df[c]
    if v.min() >= 0 and v.skew() > 0.75:
        all_df[c] = np.log1p(v)
        skewed.append(c)

# One-hot encode
all_enc = pd.get_dummies(all_df, columns=cat_cols, dtype=float)
X = all_enc.iloc[:n_train].values
X_test = all_enc.iloc[n_train:].values

def make_models():
    ridge = make_pipeline(StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 30)))
    hgb = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.03, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1.0,
        random_state=SEED)
    return ridge, hgb

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

# 5-fold CV on train only
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_r = np.zeros(n_train)
oof_h = np.zeros(n_train)
for tr_idx, va_idx in kf.split(X):
    ridge, hgb = make_models()
    ridge.fit(X[tr_idx], y[tr_idx])
    hgb.fit(X[tr_idx], y[tr_idx])
    oof_r[va_idx] = ridge.predict(X[va_idx])
    oof_h[va_idx] = hgb.predict(X[va_idx])

blend_oof = 0.5 * oof_r + 0.5 * oof_h
print(f"Ridge CV RMSLE: {rmse(y, oof_r):.5f}")
print(f"HGB CV RMSLE:   {rmse(y, oof_h):.5f}")
val_score = rmse(y, blend_oof)
print(f"VAL_SCORE: {val_score:.6f}")

# Fit final models on all training data
ridge, hgb = make_models()
ridge.fit(X, y)
hgb.fit(X, y)
pred_log = 0.5 * ridge.predict(X_test) + 0.5 * hgb.predict(X_test)
pred = np.expm1(pred_log)
pred = np.clip(pred, 1000, None)

# Write submission in sample_submission order
pred_map = pd.Series(pred, index=test[id_col].values)
submission = sample.copy()
submission[target] = submission[id_col].map(pred_map).values
submission.to_csv("submission.csv", index=False)
print("submission.csv written with", len(submission), "rows")
