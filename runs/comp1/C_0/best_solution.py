import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
BASELINE_LR = 0.8287
ADOPT_MARGIN = 0.005

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Ticket counts use only the ticket column (no target), computed over train+test.
ticket_counts = pd.concat([train["Ticket"], test["Ticket"]]).value_counts().to_dict()


def title_of(name):
    m = re.search(r",\s*([^\.]+)\.", str(name))
    t = m.group(1).strip() if m else "Other"
    if t in ("Mr", "Mrs", "Miss", "Master"):
        return t
    if t in ("Mlle", "Ms"):
        return "Miss"
    if t in ("Mme", "Lady", "Countess", "Dona"):
        return "Mrs"
    return "Other"


def base_features(df):
    """Stateless feature construction (no target, no fitted statistics)."""
    d = pd.DataFrame(index=df.index)
    d["Pclass"] = df["Pclass"].astype(int).astype(str)
    d["Sex"] = df["Sex"].astype(str)
    d["Embarked"] = df["Embarked"].fillna("S").astype(str)
    d["Title"] = df["Name"].map(title_of)
    cab = df["Cabin"].fillna("")
    d["HasCabin"] = (cab != "").astype(int)
    d["Deck"] = cab.str[0].where(cab != "", "U")
    fam = df["SibSp"] + df["Parch"] + 1
    d["FamilySize"] = fam
    d["IsAlone"] = (fam == 1).astype(int)
    d["TicketCount"] = df["Ticket"].map(ticket_counts).fillna(1).astype(int)
    d["Age"] = df["Age"].astype(float)
    d["AgeMissing"] = df["Age"].isna().astype(int)
    d["Fare"] = df["Fare"].astype(float).clip(lower=0)
    return d


class FoldImputer(BaseEstimator, TransformerMixin):
    """Learns Age (Title x Pclass median) and Fare (Pclass median) on training rows only."""

    def fit(self, X, y=None):
        known = X.dropna(subset=["Age"])
        self.age_tp_ = known.groupby(["Title", "Pclass"])["Age"].median().to_dict()
        self.age_t_ = known.groupby("Title")["Age"].median().to_dict()
        self.age_p_ = known.groupby("Pclass")["Age"].median().to_dict()
        self.age_g_ = float(known["Age"].median())
        fare_known = X.dropna(subset=["Fare"])
        self.fare_p_ = fare_known.groupby("Pclass")["Fare"].median().to_dict()
        self.fare_g_ = float(fare_known["Fare"].median())
        return self

    def transform(self, X):
        ages = []
        for t, p, a in zip(X["Title"], X["Pclass"], X["Age"]):
            if pd.notna(a):
                ages.append(float(a))
            else:
                v = self.age_tp_.get((t, p))
                if v is None:
                    v = self.age_t_.get(t, self.age_p_.get(p, self.age_g_))
                ages.append(float(v))
        fares = []
        for p, f in zip(X["Pclass"], X["Fare"]):
            if pd.notna(f):
                fares.append(float(f))
            else:
                fares.append(float(self.fare_p_.get(p, self.fare_g_)))
        age_arr = np.array(ages)
        out = pd.DataFrame({
            "Pclass": X["Pclass"].values,
            "Sex": X["Sex"].values,
            "Embarked": X["Embarked"].values,
            "Title": X["Title"].values,
            "Deck": X["Deck"].values,
            "Age": age_arr,
            "AgeMissing": X["AgeMissing"].values,
            "AgeXPclass": age_arr * X["Pclass"].astype(int).values,
            "FareLog": np.log1p(np.array(fares)),
            "FamilySize": X["FamilySize"].values,
            "IsAlone": X["IsAlone"].values,
            "HasCabin": X["HasCabin"].values,
            "TicketCount": X["TicketCount"].values,
        }, index=X.index)
        return out


def make_pipeline(clf):
    ct = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             ["Pclass", "Sex", "Embarked", "Title", "Deck"]),
            ("num", StandardScaler(),
             ["Age", "AgeMissing", "AgeXPclass", "FareLog",
              "FamilySize", "IsAlone", "HasCabin", "TicketCount"]),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("fold", FoldImputer()), ("ct", ct), ("clf", clf)])


X = base_features(train)
y = train["Survived"].astype(int).values
X_test = base_features(test)

# ---------- Component specs ----------
LR_GRID = [
    {"clf__C": [0.03, 0.1, 0.3, 1, 3], "clf__penalty": ["l2"], "clf__solver": ["lbfgs"]},
    {"clf__C": [0.03, 0.1, 0.3, 1, 3], "clf__penalty": ["l1"], "clf__solver": ["liblinear"]},
]
HGB_DIST = {
    "clf__learning_rate": uniform(0.02, 0.08),   # 0.02 - 0.10
    "clf__max_depth": randint(2, 5),             # 2 - 4
    "clf__min_samples_leaf": randint(10, 41),    # 10 - 40
    "clf__l2_regularization": uniform(0.0, 2.0),
}


def build_models(inner_cv):
    lr = GridSearchCV(make_pipeline(LogisticRegression(max_iter=2000)),
                      LR_GRID, cv=inner_cv, scoring="accuracy", n_jobs=1)
    hgb = RandomizedSearchCV(
        make_pipeline(HistGradientBoostingClassifier(
            max_iter=200, random_state=SEED)),
        HGB_DIST, n_iter=20, cv=inner_cv, scoring="accuracy",
        random_state=SEED, n_jobs=1)
    rf = make_pipeline(RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, max_features="sqrt",
        random_state=SEED, n_jobs=1))
    et = make_pipeline(ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=2, max_features="sqrt",
        random_state=SEED, n_jobs=1))
    return {"LR": lr, "HGB": hgb, "RF": rf, "ET": et}


def fit_and_predict_proba(Xtr, ytr, Xte, inner_cv):
    models = build_models(inner_cv)
    probs = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        probs[name] = m.predict_proba(Xte)[:, 1]
    probs["ENS"] = np.mean([probs["LR"], probs["HGB"], probs["RF"], probs["ET"]], axis=0)
    return probs, models


# ---------- Nested evaluation with the same seed-42 outer folds ----------
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

fold_acc = {k: [] for k in ["LR", "HGB", "RF", "ET", "ENS"]}
for fold_i, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), 1):
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    probs, _ = fit_and_predict_proba(Xtr, ytr, Xte, inner_cv)
    for k in fold_acc:
        fold_acc[k].append(((probs[k] >= 0.5).astype(int) == yte).mean())
    print(f"fold {fold_i}: " + "  ".join(f"{k}={fold_acc[k][-1]:.4f}" for k in fold_acc))

means = {k: float(np.mean(v)) for k, v in fold_acc.items()}
for k in ["LR", "HGB", "RF", "ET", "ENS"]:
    print(f"[{k}] nested CV fold accuracies: {np.round(fold_acc[k], 4).tolist()}")
    print(f"[{k}] nested CV mean: {means[k]:.4f}")

ens_adopted = means["ENS"] > BASELINE_LR + ADOPT_MARGIN
if ens_adopted:
    reported = means["ENS"]
    chosen = "ENS"
    print(f"Ensemble beats LR baseline {BASELINE_LR} by more than {ADOPT_MARGIN}: adopting ENS.")
else:
    reported = means["LR"]
    chosen = "LR"
    print(f"Ensemble does not beat LR baseline {BASELINE_LR} by more than {ADOPT_MARGIN}: keeping LR.")
print(f"VAL_SCORE: {reported:.4f}")

# ---------- Final refit on all 712 training rows ----------
final_probs, final_models = fit_and_predict_proba(X, y, X_test, inner_cv)
print(f"Selected LR params: {final_models['LR'].best_params_}")
print(f"Selected HGB params: {final_models['HGB'].best_params_}")

if chosen == "ENS":
    final_score = final_probs["ENS"]
else:
    final_score = final_probs["LR"]
preds = (final_score >= 0.5).astype(int)

submission = pd.DataFrame({
    "PassengerId": test["PassengerId"].values,
    "Survived": preds,
})
assert len(submission) == len(test) == 179, "row count mismatch"
submission.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv with {len(submission)} rows (test.csv has {len(test)} rows)")
