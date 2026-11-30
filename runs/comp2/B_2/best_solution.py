import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

TARGET = "Transported"
SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

y = train[TARGET].map(lambda v: 1 if str(v).strip().lower() == "true" else 0).astype(int).values
n_train = len(train)
test_ids = test["PassengerId"].values

df = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)

# Group features from PassengerId
df["GroupId"] = df["PassengerId"].str.split("_").str[0]
df["PassNum"] = df["PassengerId"].str.split("_").str[1].astype(int)
df["GroupSize"] = df.groupby("GroupId")["PassengerId"].transform("count")

# Cabin parts
cab = df["Cabin"].fillna("")
df["Deck"] = cab.str.split("/").str[0].replace("", np.nan)
df["CabNum"] = pd.to_numeric(cab.str.split("/").str[1], errors="coerce")
df["Side"] = cab.str.split("/").str[2].replace("", np.nan)

# Surname
df["Surname"] = df["Name"].fillna("").str.split().str[-1].replace("", np.nan)
df["SurnameCount"] = df.groupby("Surname")["PassengerId"].transform("count")

# Booleans
for c in ["CryoSleep", "VIP"]:
    df[c] = df[c].map({True: 1, False: 0, "True": 1, "False": 0})

# CryoSleep passengers have zero spending
for c in SPEND:
    df.loc[(df["CryoSleep"] == 1) & df[c].isna(), c] = 0.0

# Missing indicators
for c in ["HomePlanet", "CryoSleep", "Destination", "Age", "VIP"] + SPEND:
    df[c + "_na"] = df[c].isna().astype(int)

# Imputation of base numerics before deriving spending features
for c in ["Age"] + SPEND + ["CabNum"]:
    df[c] = df[c].fillna(df[c].median())
for c in ["HomePlanet", "Destination", "Deck", "Side"]:
    df[c] = df[c].fillna("Unknown")
df["CryoSleep"] = df["CryoSleep"].fillna(0)
df["VIP"] = df["VIP"].fillna(0)

# Spending aggregates (computed after imputation, so no NaNs)
df["SpendTotal"] = df[SPEND].sum(axis=1)
df["NoSpend"] = (df["SpendTotal"] == 0).astype(float)
df["SpendLog"] = np.log1p(df["SpendTotal"])
df["SpendPerPerson"] = df["SpendTotal"] / df["GroupSize"]
df["GroupSpendMean"] = df.groupby("GroupId")["SpendTotal"].transform("mean")
df["GroupSpendMax"] = df.groupby("GroupId")["SpendTotal"].transform("max")
df["GroupCryoMean"] = df.groupby("GroupId")["CryoSleep"].transform("mean")

# Encode categoricals
cat_cols = ["HomePlanet", "Destination", "Deck", "Side"]
df = pd.get_dummies(df, columns=cat_cols, dtype=int)

drop = ["PassengerId", "GroupId", "Cabin", "Name", "Surname"]
feat_cols = [c for c in df.columns if c not in drop]
X_all = df[feat_cols].astype(float)
X_all = X_all.fillna(X_all.median()).fillna(0.0).values

X = X_all[:n_train]
X_test = X_all[n_train:]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Small randomized search over HistGradientBoosting hyperparameters (train CV only)
hgb_base = HistGradientBoostingClassifier(random_state=0)
param_dist = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "max_iter": [150, 250, 400],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 1.0, 3.0, 10.0],
    "max_features": [0.5, 0.8, 1.0],
}
search = RandomizedSearchCV(
    hgb_base,
    param_distributions=param_dist,
    n_iter=12,
    scoring="accuracy",
    cv=cv,
    random_state=0,
    n_jobs=-1,
    refit=False,
)
search.fit(X, y)
best_params = search.best_params_
print("Best HGB params:", best_params)

hgb = HistGradientBoostingClassifier(random_state=0, **best_params)
et = ExtraTreesClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    max_features=0.5,
    n_jobs=-1,
    random_state=0,
)
lr = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(C=0.5, max_iter=2000),
)

model = VotingClassifier(
    estimators=[("hgb", hgb), ("et", et), ("lr", lr)],
    voting="soft",
    weights=[1.0, 1.0, 0.5],
)

scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
print("CV accuracy per fold:", np.round(scores, 4))
print(f"VAL_SCORE: {scores.mean():.6f}")

model.fit(X, y)
pred = model.predict(X_test).astype(bool)

pred_df = pd.DataFrame({"PassengerId": test_ids, TARGET: pred})
sub = sample[["PassengerId"]].merge(pred_df, on="PassengerId", how="left")
sub[TARGET] = sub[TARGET].fillna(False).astype(bool)
sub.to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(sub), "rows")
