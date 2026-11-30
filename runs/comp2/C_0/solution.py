import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
RS = 42
SEARCH_BUDGET_S = 150
N_CONFIGS = 20
t0 = time.time()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

TARGET = "Transported"
SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
n_tr = len(train)
full = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
y = train[TARGET].astype(int).values


def to_bool(s):
    return s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})


# ---------- Feature engineering (no target used) ----------
df = pd.DataFrame(index=full.index)

df["group"] = full["PassengerId"].str[:4]
df["pos"] = full["PassengerId"].str[5:].astype(int)
df["group_size"] = df.groupby("group")["group"].transform("count").astype(float)

cab = full["Cabin"].str.split("/", expand=True)
df["Deck"] = cab[0].fillna("Unknown")
df["CabinNum"] = pd.to_numeric(cab[1], errors="coerce")
df["Side"] = cab[2].fillna("Unknown")

sur = full["Name"].str.split().str[-1].fillna("Unknown")
df["Surname_freq"] = sur.map(sur.value_counts()).astype(float)

for c in ["Age", "CryoSleep", "VIP", "HomePlanet", "Destination", "Cabin"]:
    df["miss_" + c] = full[c].isna().astype(float)
df["miss_spend"] = full[SPEND].isna().any(axis=1).astype(float)

# CryoSleep / spend rules
cryo = to_bool(full["CryoSleep"])
spend = full[SPEND].astype(float).copy()
tot_obs = spend.sum(axis=1, min_count=1)
cryo = cryo.mask(cryo.isna() & (tot_obs > 0), 0.0)
m_cryo = (cryo == 1.0).values
spend.loc[m_cryo] = spend.loc[m_cryo].fillna(0.0)

df["CryoSleep"] = cryo
df["VIP"] = to_bool(full["VIP"])
df["Age"] = full["Age"].astype(float)
for c in SPEND:
    df[c] = spend[c]
    df["log_" + c] = np.log1p(spend[c])
df["TotalSpend"] = spend.sum(axis=1, min_count=1)
all_zero = (spend.fillna(0).sum(axis=1) == 0).astype(float)
df["NoSpend"] = all_zero.where(df["TotalSpend"].notna(), np.nan)

df["HomePlanet"] = full["HomePlanet"].fillna("Unknown")
df["Destination"] = full["Destination"].fillna("Unknown")

BASE_NUM = ["Age", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck", "CryoSleep", "VIP"]
BASE_CAT = ["HomePlanet", "Destination", "Deck", "Side"]
MISS = [c for c in df.columns if c.startswith("miss_")]
ENG_NUM = (BASE_NUM + ["TotalSpend", "NoSpend"] + ["log_" + c for c in SPEND]
           + ["group_size", "pos", "CabinNum", "Surname_freq"] + MISS)
ENG_CAT = BASE_CAT

X_all = df.drop(columns=["group"])
X_tr = X_all.iloc[:n_tr]
X_te = X_all.iloc[n_tr:]
COLS = ENG_NUM + ENG_CAT


# ---------- Model (imputers/encoders fit inside each CV fold via Pipeline) ----------
def make_hgb(params=None):
    p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
             l2_regularization=1.0, min_samples_leaf=20)
    if params:
        p.update(params)
    return Pipeline([
        ("pre", ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), ENG_NUM),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ENG_CAT),
        ])),
        ("clf", HistGradientBoostingClassifier(
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            random_state=RS, **p)),
    ])


def write_submission(model, path="submission.csv"):
    model.fit(X_tr[COLS], y)
    preds = model.predict(X_te[COLS]).astype(bool)
    sub = pd.DataFrame({"PassengerId": test["PassengerId"].values, "Transported": preds})
    sub = sample[["PassengerId"]].merge(sub, on="PassengerId", how="left")
    sub["Transported"] = sub["Transported"].astype(bool)
    assert len(sub) == 1739, f"row count {len(sub)}"
    assert list(sub.columns) == ["PassengerId", "Transported"], list(sub.columns)
    assert (sub["PassengerId"].values == test["PassengerId"].values).all(), "ID order mismatch"
    sub.to_csv(path, index=False)
    print(f"Wrote {path} with {len(sub)} rows")


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

# ---------- Step 1: baseline HGB (attempt-2 config) ----------
base_model = make_hgb()
base_scores = cross_val_score(base_model, X_tr[COLS], y, cv=cv, scoring="accuracy")
base_cv = float(base_scores.mean())
print(f"hgb_base: fold accuracies {np.round(base_scores, 4)} mean={base_cv:.4f}")

# ---------- Write submission before any search ----------
write_submission(make_hgb())
print(f"Baseline submission written at {time.time() - t0:.1f}s")

# ---------- Step 2: time-guarded randomized search ----------
# Warm start: the best config found in earlier runs is evaluated first so it
# is never skipped by the time guard.
KNOWN_BEST = {"min_samples_leaf": 28, "max_leaf_nodes": 15,
              "learning_rate": 0.07, "l2_regularization": 5.0}

param_dist = {
    "learning_rate": list(np.linspace(0.02, 0.10, 9)),
    "max_leaf_nodes": list(range(15, 64, 4)),
    "min_samples_leaf": list(range(10, 41, 2)),
    "l2_regularization": list(np.linspace(0.0, 5.0, 11)),
}
sampled = list(ParameterSampler(param_dist, n_iter=N_CONFIGS, random_state=RS))
configs = [KNOWN_BEST] + sampled

best_cv = base_cv
best_params = None
configs_run = 0
for i, params in enumerate(configs):
    if time.time() - t0 > SEARCH_BUDGET_S:
        print(f"Time budget reached after {configs_run} configs; stopping search.")
        break
    params = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
              for k, v in params.items()}
    model = make_hgb(params)
    scores = cross_val_score(model, X_tr[COLS], y, cv=cv, scoring="accuracy")
    configs_run += 1
    cv_acc = float(scores.mean())
    print(f"config {i:02d} {params} CV={cv_acc:.4f}")
    if cv_acc > best_cv:
        best_cv = cv_acc
        best_params = params

print(f"Search ran {configs_run} configs in {time.time() - t0:.1f}s")
print(f"Best CV: {best_cv:.4f} (baseline {base_cv:.4f})")

# ---------- Refit best and overwrite submission only if it beat baseline ----------
if best_params is not None:
    print(f"Refitting best config: {best_params}")
    write_submission(make_hgb(best_params))
else:
    print("No tuned config beat baseline; keeping baseline submission.")

print(f"VAL_SCORE: {best_cv:.4f}")
print(f"Total runtime {time.time() - t0:.1f}s")
