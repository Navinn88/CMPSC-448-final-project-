import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# ---------- Load ----------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

train["is_train"] = 1
test["is_train"] = 0
test["Survived"] = np.nan
df = pd.concat([train, test], ignore_index=True)

# ---------- Feature engineering (no labels used) ----------
df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Rare")
df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
df.loc[~df["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Title"] = "Rare"

# Age: impute by Title x Pclass median, fallback to global median
df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Child"] = (df["Age"] < 12).astype(int)

# Fare / Embarked
df["Fare"] = df.groupby("Pclass")["Fare"].transform(lambda s: s.fillna(s.median()))
df["Embarked"] = df["Embarked"].fillna("S")

# Family and ticket features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["TicketCount"] = df.groupby("Ticket")["Ticket"].transform("size")
df["FarePerPerson"] = df["Fare"] / df["TicketCount"]

# Cabin deck
df["Deck"] = df["Cabin"].fillna("U").str[0]

# Sex encoding
df["Sex"] = (df["Sex"] == "female").astype(int)

feature_df = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "FamilySize",
                 "IsAlone", "TicketCount", "FarePerPerson", "Child",
                 "Embarked", "Title", "Deck"]].copy()
X_all = pd.get_dummies(feature_df, columns=["Pclass", "Embarked", "Title", "Deck"]).astype(float)

train_mask = df["is_train"].values == 1
X = X_all[train_mask].values
y = df.loc[train_mask, "Survived"].astype(int).values
X_test = X_all[~train_mask].values
test_ids = df.loc[~train_mask, "PassengerId"].values

# ---------- Model ----------
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                            random_state=RANDOM_STATE, n_jobs=-1)
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                subsample=0.8, random_state=RANDOM_STATE)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))

ensemble = VotingClassifier(
    estimators=[("rf", rf), ("gb", gb), ("lr", lr)],
    voting="soft"
)

# ---------- Validation on train.csv only ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(ensemble, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
val_score = float(cv_scores.mean())
print(f"CV accuracy per fold: {np.round(cv_scores, 4).tolist()}")
print(f"VAL_SCORE: {val_score:.6f}")

# ---------- Final fit on all train.csv and predict test ----------
ensemble.fit(X, y)
preds = ensemble.predict(X_test)
pred_map = dict(zip(test_ids, preds.astype(int)))

submission = sample_sub.copy()
submission["Survived"] = submission["PassengerId"].map(pred_map).fillna(0).astype(int)
submission.to_csv("submission.csv", index=False)
print("submission.csv written with", len(submission), "rows")
