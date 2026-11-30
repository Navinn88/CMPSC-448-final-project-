import re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

train["_is_train"] = 1
test["_is_train"] = 0
test["Transported"] = np.nan
df = pd.concat([train, test], ignore_index=True)

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Group features
df["Group"] = df["PassengerId"].str.split("_").str[0]
df["PassNum"] = df["PassengerId"].str.split("_").str[1].astype(int)
df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("count")

# Cabin features
cab = df["Cabin"].str.split("/", expand=True)
df["Deck"] = cab[0]
df["CabinNum"] = pd.to_numeric(cab[1], errors="coerce")
df["Side"] = cab[2]
df["CabinCount"] = df.groupby("Cabin")["PassengerId"].transform("count")

# Name features
df["LastName"] = df["Name"].str.split().str[-1]
df["FamilySize"] = df.groupby("LastName")["PassengerId"].transform("count")
df["NameMissing"] = df["Name"].isna().astype(int)

# Spending features
for c in SPEND:
    df[c] = df[c].fillna(0.0)
df["TotalSpend"] = df[SPEND].sum(axis=1)
df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
df["LogTotalSpend"] = np.log1p(df["TotalSpend"])

# CryoSleep: cryo passengers cannot spend; spending implies not cryo
cryo = df["CryoSleep"].map({True: 1, False: 0, "True": 1, "False": 0})
cryo = cryo.where(~cryo.isna(), np.nan)
cryo = cryo.where(~((df["TotalSpend"] > 0) & cryo.isna()), 0)
cryo = cryo.where(~((cryo == 1) & (df["TotalSpend"] > 0)), 0)
df["CryoSleep"] = cryo
df["VIP"] = df["VIP"].map({True: 1, False: 0, "True": 1, "False": 0})

# Categorical encoding
cat_cols = ["HomePlanet", "Destination", "Deck", "Side"]
df[cat_cols] = df[cat_cols].fillna("Missing")
X_all = pd.get_dummies(df[cat_cols], dummy_na=False, dtype=float)

num_cols = ["Age", "VIP", "CryoSleep", "PassNum", "GroupSize", "CabinNum",
            "CabinCount", "FamilySize", "NameMissing", "TotalSpend",
            "NoSpend", "LogTotalSpend"] + SPEND
X_all = pd.concat([df[num_cols].astype(float), X_all], axis=1)

is_train = df["_is_train"].values == 1
X = X_all[is_train].values
y = df.loc[is_train, "Transported"].astype(bool).values
X_test = X_all[~is_train].values
test_ids = df.loc[~is_train, "PassengerId"].values

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "hgb": make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                        max_leaf_nodes=31, random_state=42)),
    "rf": make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42)),
}

best_name, best_score, best_model = None, -1.0, None
for name, model in candidates.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    print(f"{name} CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    if scores.mean() > best_score:
        best_name, best_score, best_model = name, scores.mean(), model

print(f"Best model: {best_name}")
print(f"VAL_SCORE: {best_score:.6f}")

best_model.fit(X, y)
preds = best_model.predict(X_test).astype(bool)

sub = pd.DataFrame({"PassengerId": test_ids, "Transported": preds})
sub = sample[["PassengerId"]].merge(sub, on="PassengerId", how="left")
sub["Transported"] = sub["Transported"].fillna(False).astype(bool)
sub.to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(sub), "rows")
