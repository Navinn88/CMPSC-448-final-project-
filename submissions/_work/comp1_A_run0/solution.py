import os
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

target = "Survived"
y = train[target].values

# Combine for consistent feature engineering (no target used here)
train["_is_train"] = 1
test["_is_train"] = 0
test[target] = -1
df = pd.concat([train, test], axis=0, ignore_index=True)

# Title from name
df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
title_map = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare", "Countess": "Rare",
    "Dona": "Rare", "Sir": "Rare", "Don": "Rare", "Jonkheer": "Rare", "Capt": "Rare",
    "Col": "Rare", "Major": "Rare", "Dr": "Rare", "Rev": "Rare",
}
df["Title"] = df["Title"].replace(title_map)
df["Title"] = df["Title"].fillna("Mr")

# Family features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Ticket group size and ticket prefix
df["TicketCount"] = df.groupby("Ticket")["Ticket"].transform("count")
df["TicketPrefix"] = df["Ticket"].str.replace(r"[\./ ]", "", regex=True).str.extract(r"([A-Za-z]+)", expand=False).fillna("NONE")

# Cabin deck
df["Deck"] = df["Cabin"].str[0].fillna("U")
df["HasCabin"] = df["Cabin"].notna().astype(int)

# Fare: fill and per-person fare
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["FarePerPerson"] = df["Fare"] / df["TicketCount"].clip(lower=1)

# Embarked
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Age: impute by Title + Pclass median
df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
df["Age"] = df["Age"].fillna(df["Age"].median())
df["IsChild"] = (df["Age"] < 12).astype(int)
df["AgeBin"] = pd.cut(df["Age"], bins=[0, 12, 18, 30, 45, 60, 100], labels=False).astype(int)

df["Sex"] = (df["Sex"] == "female").astype(int)
df["Pclass"] = df["Pclass"].astype(int)

cat_cols = ["Title", "Embarked", "Deck", "TicketPrefix"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)

drop_cols = ["PassengerId", "Name", "Ticket", "Cabin", target, "_is_train"]
feature_cols = [c for c in df.columns if c not in drop_cols]

X_all = df[feature_cols].astype(float)
X_train = X_all[df["_is_train"] == 1].values
X_test = X_all[df["_is_train"] == 0].values
test_ids = df.loc[df["_is_train"] == 0, "PassengerId"].values

# Models
models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
    "rf": RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2,
                                 random_state=RANDOM_STATE, n_jobs=-1),
    "et": ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2,
                               random_state=RANDOM_STATE, n_jobs=-1),
    "gb": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                     subsample=0.8, random_state=RANDOM_STATE),
}
models["ensemble"] = VotingClassifier(
    estimators=[(k, models[k]) for k in ["logreg", "rf", "et", "gb"]],
    voting="soft",
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
best_name, best_score = None, -np.inf
for name, model in models.items():
    scores = cross_val_score(model, X_train, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"{name}: CV accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")
    if scores.mean() > best_score:
        best_name, best_score = name, scores.mean()

print(f"Best model: {best_name}")
print(f"VAL_SCORE: {best_score:.6f}")

# Fit best model on all training data
final_model = models[best_name]
final_model.fit(X_train, y)
preds = final_model.predict(X_test).astype(int)

# Build submission in sample_submission's ID order
id_col = sample_sub.columns[0]
pred_map = dict(zip(test_ids, preds))
submission = pd.DataFrame({
    id_col: sample_sub[id_col].values,
    sample_sub.columns[1]: [int(pred_map[i]) for i in sample_sub[id_col].values],
})
submission.to_csv("submission.csv", index=False)
print("submission.csv written with", len(submission), "rows")
