import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

y = train["Survived"].astype(int).values
n_train = len(train)

# Combine for consistent feature engineering (no target used here)
full = pd.concat([train.drop(columns=["Survived"]), test], axis=0, ignore_index=True)

# Title from name
full["Title"] = full["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False).fillna("Rare")
full["Title"] = full["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
full.loc[~full["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Title"] = "Rare"

# Missing indicators and imputation
full["Age_missing"] = full["Age"].isna().astype(int)
full["Age"] = full["Age"].fillna(full.groupby(["Title", "Pclass"])["Age"].transform("median"))
full["Age"] = full["Age"].fillna(full["Age"].median())
full["Fare"] = full["Fare"].fillna(full["Fare"].median())
full["Embarked"] = full["Embarked"].fillna("S")

# Family features
full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

# Cabin deck
full["Deck"] = full["Cabin"].astype(str).str[0].where(full["Cabin"].notna(), "U")

# Ticket group size and fare per person
full["TicketFreq"] = full.groupby("Ticket")["Ticket"].transform("count")
full["FarePerPerson"] = full["Fare"] / full["TicketFreq"]
full["LogFare"] = np.log1p(full["FarePerPerson"])

# Sex
full["Sex"] = (full["Sex"] == "male").astype(int)

# One-hot encode categoricals
full["Pclass"] = full["Pclass"].astype(str)
cat_cols = ["Pclass", "Title", "Embarked", "Deck"]
X_all = pd.get_dummies(full[["Sex", "Age", "SibSp", "Parch", "FamilySize", "IsAlone",
                             "TicketFreq", "LogFare", "Age_missing"] + cat_cols],
                       columns=cat_cols, dtype=int)

X = X_all.iloc[:n_train].values.astype(float)
X_test = X_all.iloc[n_train:].values.astype(float)

# Models
rf = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2,
                            random_state=SEED, n_jobs=1)
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                subsample=0.8, random_state=SEED)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
ens = VotingClassifier(estimators=[("rf", rf), ("gb", gb), ("lr", lr)], voting="soft")

models = {"random_forest": rf, "gradient_boosting": gb, "logistic": lr, "ensemble": ens}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = {}
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    scores[name] = s.mean()
    print(f"{name}: CV accuracy = {s.mean():.4f} (+/- {s.std():.4f})")

best_name = max(scores, key=scores.get)
best_model = models[best_name]
print(f"Best model: {best_name}")
print(f"VAL_SCORE: {scores[best_name]:.6f}")

# Fit best model on ALL training data
best_model.fit(X, y)
preds = best_model.predict(X_test).astype(int)

test_ids = test["PassengerId"].values
pred_map = dict(zip(test_ids, preds))

submission = sample.copy()
submission["Survived"] = submission["PassengerId"].map(pred_map).fillna(0).astype(int)
submission.to_csv("submission.csv", index=False)
print("submission.csv written with", len(submission), "rows")
