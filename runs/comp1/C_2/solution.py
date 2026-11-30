import re
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)

warnings.filterwarnings("ignore")
SEED = 42
T0 = time.time()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

# Unsupervised ticket frequency over train+test combined (no target used)
ticket_freq = pd.concat([train["Ticket"], test["Ticket"]]).value_counts().to_dict()

RARE_OK = {"Mr", "Mrs", "Miss", "Master"}


def title_of(name):
    m = re.search(r",\s*([^.]*)\.", name)
    t = m.group(1).strip() if m else "Other"
    return t if t in RARE_OK else "Other"


def build_features(df):
    """Target-free feature engineering. PassengerId and Name are excluded from the
    model matrix. Ticket is kept only so the out-of-fold ticket encoder can key on it."""
    d = pd.DataFrame(index=df.index)
    d["Ticket"] = df["Ticket"].astype(str)
    d["Sex"] = df["Sex"]
    d["Pclass"] = df["Pclass"].astype(str)
    d["Title"] = df["Name"].map(title_of)
    d["Age"] = df["Age"].astype(float)
    d["SibSp"] = df["SibSp"].astype(float)
    d["Parch"] = df["Parch"].astype(float)
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FamilySizeBin"] = pd.cut(d["FamilySize"], [0, 1, 4, 100],
                                labels=["1", "2-4", "5+"]).astype(str)
    d["HasCabin"] = df["Cabin"].notna().astype(int)
    d["CabinDeck"] = df["Cabin"].fillna("U").str[0]
    d["TicketFreq"] = df["Ticket"].map(ticket_freq).astype(float)
    fare = df["Fare"].astype(float)
    d["Fare"] = np.log1p(fare)
    d["FarePerPerson"] = np.log1p(fare / d["TicketFreq"])
    d["Embarked"] = df["Embarked"].fillna("S")
    return d


class AgeImputer(BaseEstimator, TransformerMixin):
    """Median Age per (Title, Pclass), falling back to Title median then global median.
    Statistics are learned in fit(), so inside CV they see training folds only."""

    def fit(self, X, y=None):
        self.gm_ = X["Age"].median()
        self.tm_ = X.groupby("Title")["Age"].median().dropna().to_dict()
        self.tpm_ = X.groupby(["Title", "Pclass"])["Age"].median().dropna().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        miss = X["Age"].isna().astype(int).values
        filled = []
        for t, p, a in zip(X["Title"], X["Pclass"], X["Age"]):
            if pd.isna(a):
                a = self.tpm_.get((t, p), self.tm_.get(t, self.gm_))
            filled.append(a)
        X["AgeMissing"] = miss
        X["Age"] = np.array(filled, dtype=float)
        X["AgeBin"] = np.select([X["Age"] < 13, X["Age"] >= 60],
                                ["child", "senior"], default="adult")
        return X


class TicketSurvivalEncoder(BaseEstimator, TransformerMixin):
    """Smoothed survival rate of other training passengers sharing the same Ticket.
    rate = (sum_others + m*prior) / (count_others + m).
    fit_transform: training rows encoded out-of-fold via an inner 5-fold split.
    transform: uses statistics from all training rows."""

    def __init__(self, m=2.0, n_splits=5, seed=SEED):
        self.m = m
        self.n_splits = n_splits
        self.seed = seed

    @staticmethod
    def _stats(tickets, y):
        sums, counts = {}, {}
        for t, v in zip(tickets, y):
            sums[t] = sums.get(t, 0.0) + v
            counts[t] = counts.get(t, 0) + 1
        return sums, counts

    def _encode(self, tickets, sums, counts, prior):
        s = np.array([sums.get(t, 0.0) for t in tickets], dtype=float)
        c = np.array([counts.get(t, 0) for t in tickets], dtype=float)
        rate = (s + self.m * prior) / (c + self.m)
        return np.column_stack([rate, np.log1p(c)])

    def fit(self, X, y):
        tickets = np.asarray(X["Ticket"]).astype(str)
        y = np.asarray(y).astype(float)
        self.prior_ = y.mean()
        self.sums_, self.counts_ = self._stats(tickets, y)
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        tickets = np.asarray(X["Ticket"]).astype(str)
        y = np.asarray(y).astype(float)
        out = np.zeros((len(y), 2))
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                              random_state=self.seed)
        for tr, va in skf.split(tickets, y):
            sums, counts = self._stats(tickets[tr], y[tr])
            prior = y[tr].mean()
            out[va] = self._encode(tickets[va], sums, counts, prior)
        return out

    def transform(self, X):
        tickets = np.asarray(X["Ticket"]).astype(str)
        return self._encode(tickets, self.sums_, self.counts_, self.prior_)


NUM_COLS = ["Age", "AgeMissing", "SibSp", "Parch", "FamilySize", "IsAlone",
            "HasCabin", "TicketFreq", "Fare", "FarePerPerson"]
CAT_COLS = ["Sex", "Pclass", "Embarked", "Title", "CabinDeck", "AgeBin", "FamilySizeBin"]


def make_ohe_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("tkt", Pipeline([("enc", TicketSurvivalEncoder()),
                          ("sc", StandardScaler())]), ["Ticket"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def make_ord_pre():
    return ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("tkt", TicketSurvivalEncoder(), ["Ticket"]),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CAT_COLS),
    ])


def make_logreg():
    return Pipeline([("age", AgeImputer()), ("pre", make_ohe_pre()),
                     ("clf", LogisticRegression(C=1.0, max_iter=2000))])


def make_hgb(**params):
    base = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=20, random_state=SEED)
    base.update(params)
    return Pipeline([("age", AgeImputer()), ("pre", make_ord_pre()),
                     ("clf", HistGradientBoostingClassifier(**base))])


def make_rf():
    return Pipeline([("age", AgeImputer()), ("pre", make_ohe_pre()),
                     ("clf", RandomForestClassifier(
                         n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                         random_state=SEED, n_jobs=-1))])


def make_ensemble(hgb_model):
    return VotingClassifier(
        [("lr", make_logreg()), ("hgb", hgb_model), ("rf", make_rf())],
        voting="soft")


X = build_features(train)
y = train["Survived"].astype(int).values
X_test = build_features(test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

PARAM_DIST = {
    "clf__learning_rate": [0.02, 0.05, 0.1],
    "clf__max_leaf_nodes": [7, 15, 31],
    "clf__max_depth": [None, 3, 4],
    "clf__min_samples_leaf": [10, 20, 30],
    "clf__l2_regularization": [0.0, 0.1, 1.0],
}

# Roadmap step 5: light tuning of HGB (20 iterations, same folds, fixed seed).
search = RandomizedSearchCV(make_hgb(), PARAM_DIST, n_iter=20, cv=cv,
                            scoring="accuracy", random_state=SEED, n_jobs=-1)
search.fit(X, y)
best_hgb_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
print(f"Tuned HGB params: {best_hgb_params} (search CV acc {search.best_score_:.4f})")

# Honesty check: nested CV of the HGB tuning procedure. Outer folds never see the
# tuning split, so this estimates the tuned-HGB accuracy without selection bias.
# Skipped if the time budget is nearly used.
if time.time() - T0 < 120:
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    nested_scores = []
    for tr, va in outer.split(X, y):
        s = RandomizedSearchCV(make_hgb(), PARAM_DIST, n_iter=20, cv=inner,
                               scoring="accuracy", random_state=SEED, n_jobs=-1)
        s.fit(X.iloc[tr], y[tr])
        nested_scores.append(s.score(X.iloc[va], y[va]))
    print(f"NESTED_HGB_CHECK: {np.mean(nested_scores):.4f} "
          f"(+/- {np.std(nested_scores):.4f})")
else:
    print("Skipping nested check: time budget")

candidates = {
    "LogReg+TicketEnc": make_logreg(),
    "HGB(default)+TicketEnc": make_hgb(),
    "HGB(tuned)+TicketEnc": make_hgb(**best_hgb_params),
    "SoftVote(LR+HGB_default+RF)+TicketEnc": make_ensemble(make_hgb()),
    "SoftVote(LR+HGB_tuned+RF)+TicketEnc": make_ensemble(make_hgb(**best_hgb_params)),
}

results = {}
for name, model in candidates.items():
    if time.time() - T0 > 210:
        print(f"Skipping {name}: time budget")
        continue
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    results[name] = scores.mean()
    print(f"{name} 5-fold CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

best = max(results, key=results.get)
print(f"SELECTED: {best}")
print(f"VAL_SCORE: {results[best]:.4f}")

final = candidates[best]
final.fit(X, y)
preds = final.predict(X_test).astype(int)

out = pd.DataFrame({"PassengerId": test["PassengerId"].values, "Survived": preds})
assert set(out["PassengerId"]) == set(sample["PassengerId"]), "ID mismatch with sample"
out = out.set_index("PassengerId").loc[sample["PassengerId"]].reset_index()
out["Survived"] = out["Survived"].astype(int)
out[["PassengerId", "Survived"]].to_csv("submission.csv", index=False)

assert len(out) == len(sample) == 179, "row count mismatch"
assert out["Survived"].notna().all(), "NaNs in predictions"
print(f"Wrote submission.csv with {len(out)} rows in {time.time() - T0:.1f}s")
