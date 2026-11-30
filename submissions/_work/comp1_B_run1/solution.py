import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

TARGET = "Survived"
ID = "PassengerId"


def extract_title(name):
    m = re.search(r",\s*([^\.]+)\.", str(name))
    if not m:
        return "Unknown"
    t = m.group(1).strip()
    rare_map = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare", "Countess": "Rare",
                "Dona": "Rare", "Sir": "Rare", "Don": "Rare", "Jonkheer": "Rare", "Capt": "Rare",
                "Col": "Rare", "Major": "Rare", "Dr": "Rare", "Rev": "Rare"}
    return rare_map.get(t, t)


def build_features(df):
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    df["Surname"] = df["Name"].str.split(",").str[0].str.strip()
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["CabinDeck"] = df["Cabin"].fillna("U").str[0]
    df["TicketPrefix"] = (df["Ticket"].astype(str)
                          .str.replace(r"[\d\./ ]", "", regex=True).replace("", "NONE"))
    df["TicketFreq"] = df.groupby("Ticket")["Ticket"].transform("count")
    df["GroupKey"] = df["Surname"] + "|" + df["Ticket"].astype(str)
    df["GroupSize"] = df.groupby("GroupKey")["GroupKey"].transform("count")
    df["Embarked"] = df["Embarked"].fillna("S")
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["LogFare"] = np.log1p(df["Fare"])
    df["FarePerPerson"] = df["Fare"] / df["TicketFreq"].clip(lower=1)
    df["Sex"] = (df["Sex"] == "male").astype(int)
    df["Age_missing"] = df["Age"].isna().astype(int)
    title_med = df.groupby("Title")["Age"].median()
    global_med = df["Age"].median()
    df["Age"] = df.apply(
        lambda r: r["Age"] if pd.notna(r["Age"])
        else title_med.get(r["Title"], global_med), axis=1).astype(float)
    df["IsChild"] = (df["Age"] < 12).astype(int)
    df["Pclass_Sex"] = df["Pclass"].astype(str) + "_" + df["Sex"].astype(str)
    feats = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "FamilySize", "IsAlone",
                "LogFare", "FarePerPerson", "TicketFreq", "GroupSize", "HasCabin", "CabinDeck",
                "Embarked", "Title", "TicketPrefix", "Age_missing", "IsChild", "Pclass_Sex"]]
    feats = pd.get_dummies(feats, columns=["CabinDeck", "Embarked", "Title", "TicketPrefix",
                                           "Pclass_Sex"], dtype=int)
    return feats


combined = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)
X_all = build_features(combined)
n_train = len(train)
X = X_all.iloc[:n_train].reset_index(drop=True)
X_test = X_all.iloc[n_train:].reset_index(drop=True)
y = train[TARGET].values

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Small randomized search for HistGradientBoosting
hgb_param = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [2, 3, 4, 5, None],
    "max_iter": [100, 150, 200, 300, 400],
    "min_samples_leaf": [10, 15, 20, 30, 40],
    "l2_regularization": [0.0, 0.5, 1.0, 2.0, 5.0],
}
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    hgb_param, n_iter=20, cv=cv, scoring="accuracy",
    random_state=RANDOM_STATE, n_jobs=-1)
search.fit(X, y)
hgb_best = search.best_estimator_
print(f"hgb tuned params: {search.best_params_}")
print(f"hgb tuned CV accuracy: {search.best_score_:.4f}")

rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                            random_state=RANDOM_STATE, n_jobs=-1)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
ens = VotingClassifier(estimators=[("hgb", hgb_best), ("rf", rf), ("lr", lr)],
                       voting="soft", n_jobs=1)

candidates = {"lr": lr, "rf": rf, "ensemble": ens}

scores_table = {"hgb_tuned": (float(search.best_score_), hgb_best)}
for name, model in candidates.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    mean = float(scores.mean())
    print(f"{name} CV accuracy: {mean:.4f} (+/- {scores.std():.4f})")
    scores_table[name] = (mean, model)

best_name = max(scores_table, key=lambda k: scores_table[k][0])
best_score, best_model = scores_table[best_name]
print(f"Best model: {best_name}")
print(f"VAL_SCORE: {best_score:.6f}")

best_model.fit(X, y)
preds = best_model.predict(X_test).astype(int)

sub = pd.DataFrame({ID: test[ID].values, TARGET: preds})
sub = sub.set_index(ID).loc[sample[ID].values].reset_index()
sub = sub[sample.columns.tolist()]
sub.to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(sub), "rows")
