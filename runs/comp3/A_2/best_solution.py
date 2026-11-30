import pandas as pd
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

ID = 'Id'
TARGET = 'SalePrice'
n_tr = len(train)

y = np.log1p(train[TARGET].values)

# Combine for consistent preprocessing
full = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
ids_test = test[ID].values
full = full.drop(columns=[ID])

# Ordinal quality columns (NA -> 0)
qual_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1}
qual_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
             'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']
for c in qual_cols:
    full[c] = full[c].map(qual_map).fillna(0)

# Missing-value handling
full['LotFrontage'] = full.groupby('Neighborhood')['LotFrontage'].transform(
    lambda s: s.fillna(s.median()))
full['LotFrontage'] = full['LotFrontage'].fillna(full['LotFrontage'].median())
full['MasVnrArea'] = full['MasVnrArea'].fillna(0)
full['GarageYrBlt'] = full['GarageYrBlt'].fillna(full['YearBuilt'])

cat_cols = full.select_dtypes(include='object').columns
full[cat_cols] = full[cat_cols].fillna('None')
num_cols = full.select_dtypes(exclude='object').columns
full[num_cols] = full[num_cols].fillna(0)

# Feature engineering
full['TotalSF'] = full['TotalBsmtSF'] + full['1stFlrSF'] + full['2ndFlrSF']
full['TotalBath'] = (full['FullBath'] + 0.5 * full['HalfBath']
                     + full['BsmtFullBath'] + 0.5 * full['BsmtHalfBath'])
full['HouseAge'] = full['YrSold'] - full['YearBuilt']
full['RemodAge'] = full['YrSold'] - full['YearRemodAdd']
full['IsRemod'] = (full['YearRemodAdd'] != full['YearBuilt']).astype(int)
full['PorchSF'] = (full['OpenPorchSF'] + full['EnclosedPorch']
                   + full['3SsnPorch'] + full['ScreenPorch'])
full['QualSF'] = full['OverallQual'] * full['TotalSF']
full['HasGarage'] = (full['GarageArea'] > 0).astype(int)
full['HasBsmt'] = (full['TotalBsmtSF'] > 0).astype(int)

# One-hot encoding
X_all = pd.get_dummies(full, drop_first=False).astype(float)
X = X_all.iloc[:n_tr].values
X_test = X_all.iloc[n_tr:].values

def build_models():
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30))
    hgb = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.03, max_leaf_nodes=15,
        min_samples_leaf=10, l2_regularization=1.0, random_state=42)
    return ridge, hgb

def fit_predict(Xtr, ytr, Xte):
    scaler = StandardScaler().fit(Xtr)
    ridge, hgb = build_models()
    ridge.fit(scaler.transform(Xtr), ytr)
    hgb.fit(Xtr, ytr)
    p_ridge = ridge.predict(scaler.transform(Xte))
    p_hgb = hgb.predict(Xte)
    return 0.5 * p_ridge + 0.5 * p_hgb

# Hold-out validation on train.csv only
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=0)
va_pred = fit_predict(X_tr, y_tr, X_va)
val_rmsle = np.sqrt(mean_squared_error(y_va, va_pred))
print(f"VAL_SCORE: {val_rmsle:.6f}")

# Final fit on all training data
test_log_pred = fit_predict(X, y, X_test)
test_pred = np.expm1(test_log_pred)
test_pred = np.clip(test_pred, 1000, None)

# Write submission in sample_submission format/order
id_col_s, target_col_s = sample.columns[0], sample.columns[1]
sub = pd.DataFrame({id_col_s: ids_test, target_col_s: test_pred})
sub = sample[[id_col_s]].merge(sub, on=id_col_s, how='left')
sub.to_csv('submission.csv', index=False)
print("submission.csv written with", len(sub), "rows")
