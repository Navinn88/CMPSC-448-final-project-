import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target = "Survived"
n_train = len(train)
full = pd.concat([train.drop(columns=[target]), test], axis=0, ignore_index=True)
y = train[target].values

# Title extraction
full["Title"] = full["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown")
rare_map = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare", "Countess": "Rare",
            "Capt": "Rare", "Col": "Rare", "Don": "Rare", "Dr": "Rare", "Major": "Rare",
            "Rev": "Rare", "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare"}
full["Title"] = full["Title"].replace(rare_map)

# Family features
full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

# Cabin
full["HasCabin"] = full["Cabin"].notna().astype(int)
full["Deck"] = full["Cabin"].str[0].fillna("U")

# Ticket prefix
full["TicketPrefix"] = (full["Ticket"].str.replace(r"[\./]", "", regex=True)
                        .str.extract(r"^([A-Za-z]+)", expand=False).fillna("NONE"))

# Fare / Embarked
full["Fare"] = full["Fare"].fillna(full["Fare"].median())
full["LogFare"] = np.log1p(full["Fare"])
full["Embarked"] = full["Embarked"].fillna(full["Embarked"].mode()[0])

# Age: impute median by Title & Pclass
full["AgeMissing"] = full["Age"].isna().astype(int)
full["Age"] = full["Age"].fillna(full.groupby(["Title", "Pclass"])["Age"].transform("median"))
full["Age"] = full["Age"].fillna(full["Age"].median())
full["IsChild"] = (full["Age"] < 12).astype(int)

full["Sex"] = (full["Sex"] == "male").astype(int)

# Frequency encoding of ticket
full["TicketFreq"] = full.groupby("Ticket")["Ticket"].transform("count")

cat_cols = ["Title", "Deck", "TicketPrefix", "Embarked"]
X_full = pd.get_dummies(full, columns=cat_cols, dtype=int)
drop_cols = ["PassengerId", "Name", "Ticket", "Cabin", "Fare"]
X_full = X_full.drop(columns=drop_cols)

X = X_full.iloc[:n_train].values.astype(float)
X_test = X_full.iloc[n_train:].values.astype(float)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Small grid search over RandomForest hyperparameters (5-fold stratified CV)
grid = []
for max_depth in [4, 6, 8, None]:
    for min_leaf in [1, 2, 4]:
        for max_feat in ["sqrt", 0.5]:
            grid.append((max_depth, min_leaf, max_feat))

best_score, best_cfg = -1.0, None
for max_depth, min_leaf, max_feat in grid:
    model = RandomForestClassifier(n_estimators=300, max_depth=max_depth,
                                   min_samples_leaf=min_leaf, max_features=max_feat,
                                   random_state=42, n_jobs=-1)
    s = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1).mean()
    if s > best_score:
        best_score, best_cfg = s, (max_depth, min_leaf, max_feat)

print(f"Best config (depth, min_leaf, max_features): {best_cfg}")
print(f"VAL_SCORE: {best_score:.6f}")

max_depth, min_leaf, max_feat = best_cfg
model = RandomForestClassifier(n_estimators=500, max_depth=max_depth,
                               min_samples_leaf=min_leaf, max_features=max_feat,
                               random_state=42, n_jobs=-1)
model.fit(X, y)
preds = model.predict(X_test).astype(int)

test_ids = test["PassengerId"].values
pred_df = pd.DataFrame({"PassengerId": test_ids, "Survived": preds})
submission = sample[["PassengerId"]].merge(pred_df, on="PassengerId", how="left")
submission["Survived"] = submission["Survived"].fillna(0).astype(int)
submission = submission[sample.columns.tolist()]
submission.to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(submission), "rows")
