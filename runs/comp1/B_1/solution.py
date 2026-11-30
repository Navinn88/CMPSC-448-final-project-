import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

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

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + 1)

hgb_param = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [2, 3, 4, 5, None],
    "max_iter": [100, 150, 200, 300, 400],
    "min_samples_leaf": [10, 15, 20, 30, 40],
    "l2_regularization": [0.0, 0.5, 1.0, 2.0, 5.0],
}


def make_search():
    return RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        hgb_param, n_iter=20, cv=inner_cv, scoring="accuracy",
        random_state=RANDOM_STATE, n_jobs=-1)


def make_rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                  random_state=RANDOM_STATE, n_jobs=-1)


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))


def make_ensemble(hgb_model):
    return VotingClassifier(
        estimators=[("hgb", clone(hgb_model)), ("rf", make_rf()), ("lr", make_lr())],
        voting="soft", n_jobs=1)


# Nested CV: inner search tunes HGB inside each outer fold; tuned HGB alone and the
# soft-voting ensemble (HGB + RF + LR) are scored on the same outer validation fold.
hgb_outer, ens_outer = [], []
for fold, (tr_idx, va_idx) in enumerate(outer_cv.split(X, y)):
    Xtr, ytr = X.iloc[tr_idx], y[tr_idx]
    Xva, yva = X.iloc[va_idx], y[va_idx]
    search = make_search()
    search.fit(Xtr, ytr)
    hgb_model = search.best_estimator_
    a_hgb = float((hgb_model.predict(Xva) == yva).mean())
    ens = make_ensemble(hgb_model)
    ens.fit(Xtr, ytr)
    a_ens = float((ens.predict(Xva) == yva).mean())
    hgb_outer.append(a_hgb)
    ens_outer.append(a_ens)
    print(f"outer fold {fold}: hgb={a_hgb:.4f} ensemble={a_ens:.4f} params={search.best_params_}")

hgb_mean = float(np.mean(hgb_outer))
ens_mean = float(np.mean(ens_outer))
print(f"nested tuned HGB accuracy: {hgb_mean:.4f} (+/- {np.std(hgb_outer):.4f})")
print(f"nested ensemble accuracy:  {ens_mean:.4f} (+/- {np.std(ens_outer):.4f})")

# Final fit on all of train.csv
final_search = make_search()
final_search.fit(X, y)
final_hgb = final_search.best_estimator_
print(f"final tuned params: {final_search.best_params_}")

if ens_mean > hgb_mean:
    final_model = make_ensemble(final_hgb)
    chosen, chosen_score = "ensemble", ens_mean
else:
    final_model = final_hgb
    chosen, chosen_score = "hgb", hgb_mean

final_model.fit(X, y)
print(f"chosen model: {chosen}")
print(f"VAL_SCORE: {chosen_score:.6f}")

preds = final_model.predict(X_test).astype(int)

sub = pd.DataFrame({ID: test[ID].values, TARGET: preds})
sub = sub.set_index(ID).loc[sample[ID].values].reset_index()
sub = sub[sample.columns.tolist()]
sub.to_csv("submission.csv", index=False)
print("Wrote submission.csv with", len(sub), "rows")
