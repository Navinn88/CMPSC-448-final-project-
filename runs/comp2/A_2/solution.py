import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

train["_is_train"] = 1
test["_is_train"] = 0
df = pd.concat([train, test], ignore_index=True)

# Group features
df["Group"] = df["PassengerId"].str.split("_").str[0]
df["PassNum"] = df["PassengerId"].str.split("_").str[1].astype(int)
df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("count")

# Surname features
df["Surname"] = df["Name"].fillna("Unknown Unknown").str.split().str[-1]
df["SurnameCount"] = df.groupby("Surname")["PassengerId"].transform("count")

# Cabin features
cab = df["Cabin"].fillna("Unknown/-1/Unknown").str.split("/", expand=True)
df["Deck"] = cab[0]
df["CabNum"] = pd.to_numeric(cab[1], errors="coerce").fillna(-1)
df["Side"] = cab[2]

# Spending features
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
for c in spend_cols:
    df[c + "_na"] = df[c].isna().astype(int)
df["CryoSleep"] = df["CryoSleep"].map({True: 1, False: 0, "True": 1, "False": 0})
df["VIP"] = df["VIP"].map({True: 1, False: 0, "True": 1, "False": 0})

# If cryosleep is True, spending is known to be 0
cryo_mask = df["CryoSleep"] == 1
for c in spend_cols:
    df.loc[cryo_mask & df[c].isna(), c] = 0
df[spend_cols] = df[spend_cols].fillna(0)
df["TotalSpend"] = df[spend_cols].sum(axis=1)
df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Categorical encoding
for c in ["HomePlanet", "Destination", "Deck", "Side"]:
    df[c] = df[c].fillna("Unknown")
df = pd.get_dummies(df, columns=["HomePlanet", "Destination", "Deck", "Side"], dtype=int)

feature_cols = [c for c in df.columns if c not in [
    "PassengerId", "Transported", "_is_train", "Group", "Name", "Surname", "Cabin"
]]
feature_cols = [c for c in feature_cols if df[c].dtype != object]

tr = df[df["_is_train"] == 1].copy()
te = df[df["_is_train"] == 0].copy()

X = tr[feature_cols].astype(float).values
y = tr["Transported"].astype(bool).astype(int).values

model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
    min_samples_leaf=20, l2_regularization=1.0, random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
print(f"CV fold accuracies: {np.round(scores, 4)}")
print(f"VAL_SCORE: {scores.mean():.6f}")

# Final fit on all training data
model.fit(X, y)
preds = model.predict(te[feature_cols].astype(float).values).astype(bool)

pred_df = pd.DataFrame({"PassengerId": te["PassengerId"].values, "Transported": preds})
submission = sample[["PassengerId"]].merge(pred_df, on="PassengerId", how="left")
submission["Transported"] = submission["Transported"].fillna(False).astype(bool)
submission.to_csv("submission.csv", index=False)
print("submission.csv written with", len(submission), "rows")
