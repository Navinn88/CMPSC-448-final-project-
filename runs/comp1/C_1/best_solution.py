import time
import warnings
warnings.filterwarnings("ignore")
t0 = time.time()

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, ParameterSampler, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

n_tr = len(train)
n_all = n_tr + len(test)
y = train["Survived"].astype(int).values
yfull = np.concatenate([y, np.full(len(test), -1)])

full = pd.concat([train, test], ignore_index=True)

# ---- Stateless cleaning / features (no target information) ----
full["Fare"] = full["Fare"].astype(float)
full["Fare"] = full["Fare"].fillna(full["Fare"].median())
full["Embarked"] = full["Embarked"].fillna("S").astype(str)
full["Sex_bin"] = (full["Sex"].astype(str).str.lower() == "male").astype(float)

full["Title"] = full["Name"].str.extract(r", ([^\.]*)\.", expand=False).str.strip()
full["Title"] = full["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
tc = full["Title"].value_counts()
full.loc[full["Title"].isin(tc[tc < 10].index), "Title"] = "Rare"

full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
full["IsAlone"] = (full["FamilySize"] == 1).astype(float)
full["FamSizeBin"] = pd.cut(full["FamilySize"], bins=[0, 1, 4, np.inf],
                            labels=["1", "2-4", "5+"]).astype(str)

full["Deck"] = full["Cabin"].fillna("U").astype(str).str[0]
full["HasCabin"] = full["Cabin"].notna().astype(float)

full["TicketFreq"] = full.groupby("Ticket")["Ticket"].transform("count").astype(float)
full["FarePerPerson"] = full["Fare"] / full["TicketFreq"]
full["LogFPP"] = np.log1p(full["FarePerPerson"].clip(lower=0))
full["LogFare"] = np.log1p(full["Fare"].clip(lower=0))
full["AgeMissing"] = full["Age"].isna().astype(float)

# Travelling group: surname + shared ticket (group size is unsupervised, train+test)
full["Surname"] = full["Name"].str.split(",").str[0].str.strip()
full["GroupKey"] = full["Surname"] + "|" + full["Ticket"].astype(str)
full["GroupSize"] = full.groupby("GroupKey")["GroupKey"].transform("count").astype(float)

dummies = pd.get_dummies(
    full[["Title", "Deck", "FamSizeBin", "Embarked"]].astype(str), dtype=float
)

M_SMOOTH = 3.0
GROUP_KEYS = full["GroupKey"].values


def impute_age(fit_idx):
    """Median Age by Title x Pclass, using only fit_idx rows with known Age."""
    src = full.iloc[fit_idx]
    src = src[src["Age"].notna()]
    med_tp = src.groupby(["Title", "Pclass"])["Age"].median()
    med_p = src.groupby("Pclass")["Age"].median()
    gm = src["Age"].median()
    keys = pd.MultiIndex.from_arrays([full["Title"], full["Pclass"]])
    tp = med_tp.reindex(keys).values
    p = med_p.reindex(full["Pclass"]).values
    fill = np.where(np.isnan(tp), p, tp)
    fill = np.where(np.isnan(fill), gm, fill)
    return np.where(full["Age"].notna(), full["Age"].values, fill)


def group_rate(fit_idx, apply_idx):
    """Smoothed survival rate of each apply row's group, from fit_idx rows only."""
    yf = yfull[fit_idx]
    g = yf.mean()
    stats = pd.DataFrame({"k": GROUP_KEYS[fit_idx], "y": yf}) \
        .groupby("k")["y"].agg(["sum", "count"])
    k_apply = GROUP_KEYS[apply_idx]
    s = stats["sum"].reindex(k_apply).fillna(0).values
    c = stats["count"].reindex(k_apply).fillna(0).values
    return (s + M_SMOOTH * g) / (c + M_SMOOTH)


def encode_group(fit_idx, apply_idx):
    """Fit rows get out-of-fold group rates (inner CV); apply rows use all of fit_idx."""
    out = np.zeros(n_all)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for a, b in inner.split(np.zeros(len(fit_idx)), yfull[fit_idx]):
        out[fit_idx[b]] = group_rate(fit_idx[a], fit_idx[b])
    out[apply_idx] = group_rate(fit_idx, apply_idx)
    return out


def build(fit_idx, apply_idx):
    age = impute_age(fit_idx)
    grp = encode_group(fit_idx, apply_idx)
    X = pd.DataFrame({
        "Pclass": full["Pclass"].astype(float),
        "Sex_bin": full["Sex_bin"],
        "Age": age,
        "AgeMissing": full["AgeMissing"],
        "Child": (age < 12).astype(float),
        "SibSp": full["SibSp"].astype(float),
        "Parch": full["Parch"].astype(float),
        "LogFare": full["LogFare"],
        "LogFPP": full["LogFPP"],
        "HasCabin": full["HasCabin"],
        "FamilySize": full["FamilySize"].astype(float),
        "IsAlone": full["IsAlone"],
        "TicketFreq": full["TicketFreq"],
        "GroupSize": full["GroupSize"],
        "GroupRate": grp,
    })
    return pd.concat([X, dummies], axis=1).values.astype(float)


def folds_for_seed(seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(tr, va, build(tr, va)) for tr, va in skf.split(np.zeros(n_tr), y)]


# Seed 0 folds: used ONLY for hyperparameter search.
# Seed 1 folds: used ONLY for the final held-out comparison (less selection bias).
search_folds = folds_for_seed(0)
eval_folds = folds_for_seed(1)
print(f"Feature build done at {time.time() - t0:.1f}s")


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def make_hgb(params):
    return HistGradientBoostingClassifier(
        max_iter=200, min_samples_leaf=20, random_state=42, **params)


def make_rf(params, n_est):
    return RandomForestClassifier(
        n_estimators=n_est, max_features="sqrt", random_state=42,
        n_jobs=-1, **params)


def cv_acc(make_fn, folds):
    accs = []
    for tr, va, X in folds:
        m = make_fn()
        m.fit(X[tr], y[tr])
        accs.append(((m.predict_proba(X[va])[:, 1] >= 0.5) == y[va]).mean())
    return float(np.mean(accs))


# ---- Roadmap (e): light tuning on search folds only ----
hgb_space = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, None],
    "max_leaf_nodes": [7, 15, 31],
    "l2_regularization": [0.0, 1.0, 5.0],
}
best_hgb, best_hgb_score = None, -1.0
for p in ParameterSampler(hgb_space, n_iter=20, random_state=42):
    if time.time() - t0 > 90:
        break
    s = cv_acc(lambda p=p: make_hgb(p), search_folds)
    if s > best_hgb_score:
        best_hgb, best_hgb_score = p, s
print(f"HGB best params: {best_hgb}  search_cv={best_hgb_score:.6f}")

rf_grid = {"min_samples_leaf": [1, 2, 3, 5], "max_depth": [4, 6, 8, None]}
best_rf, best_rf_score = None, -1.0
for p in ParameterGrid(rf_grid):
    if time.time() - t0 > 130:
        break
    s = cv_acc(lambda p=p: make_rf(p, 300), search_folds)
    if s > best_rf_score:
        best_rf, best_rf_score = p, s
print(f"RF best params: {best_rf}  search_cv={best_rf_score:.6f}")

# ---- Held-out comparison on seed-1 folds ----
model_makers = {
    "logreg": make_logreg,
    "hgb": lambda: make_hgb(best_hgb),
    "rf": lambda: make_rf(best_rf, 500),
}
fold_acc = {k: [] for k in list(model_makers) + ["ens"]}
for tr, va, X in eval_folds:
    probs = {}
    for name, mk in model_makers.items():
        m = mk()
        m.fit(X[tr], y[tr])
        probs[name] = m.predict_proba(X[va])[:, 1]
        fold_acc[name].append(((probs[name] >= 0.5) == y[va]).mean())
    ens_p = np.mean([probs[n] for n in model_makers], axis=0)
    fold_acc["ens"].append(((ens_p >= 0.5) == y[va]).mean())

means = {k: float(np.mean(v)) for k, v in fold_acc.items()}
for k in fold_acc:
    print(f"{k} held-out CV accuracy: {means[k]:.6f}")

best_single = max(model_makers, key=lambda k: means[k])
# Keep the ensemble only if it beats the best single model by at least 0.5pp
use_ensemble = means["ens"] >= means[best_single] + 0.005
choice = "ens" if use_ensemble else best_single
val_score = means[choice]
print(f"Best single model: {best_single} ({means[best_single]:.6f})")
print(f"Chosen final pipeline: {choice}")
print(f"VAL_SCORE: {val_score:.6f}")

# ---- Final fit on all train, predict test ----
X_all = build(np.arange(n_tr), np.arange(n_tr, n_all))
X_train_full, X_test_full = X_all[:n_tr], X_all[n_tr:]

final_probs = {}
for name, mk in model_makers.items():
    m = mk()
    m.fit(X_train_full, y)
    final_probs[name] = m.predict_proba(X_test_full)[:, 1]

if use_ensemble:
    p_test = np.mean([final_probs[n] for n in model_makers], axis=0)
else:
    p_test = final_probs[best_single]

preds = (p_test >= 0.5).astype(int)
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"].values,
    "Survived": preds,
})
submission = submission[list(sample.columns)]
submission.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv with {len(submission)} rows")
print(f"Total runtime: {time.time() - t0:.1f}s")
