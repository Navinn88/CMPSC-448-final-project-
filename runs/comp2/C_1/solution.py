import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier

warnings.filterwarnings("ignore")
start = time.time()
SEED = 42
SMOOTH_M = 5.0
INNER_K = 5
OUTER_K = 5
N_SEARCH = 16
rng = np.random.RandomState(SEED)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

RAW_COLS = ["HomePlanet", "CryoSleep", "Cabin", "Destination", "Age", "VIP",
            "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CAT = ["HomePlanet", "CryoSleep", "Destination", "VIP", "deck", "side"]
CAT_CODE = [c + "_code" for c in CAT]

BASE_NUM = ["Age"] + ["log_" + c for c in SPEND] + ["miss_" + c for c in RAW_COLS]
ENG_EXTRA = ["log_total", "no_spend", "cryo_spend_conflict",
             "group_size", "is_alone", "family_size"]
TE_COLS = ["te_group", "te_cabin"]
ENG_NUM = BASE_NUM + ENG_EXTRA + TE_COLS
HGB_FEATS = ENG_NUM + CAT_CODE
HGB_CAT_IDX = list(range(len(ENG_NUM), len(HGB_FEATS)))

# ---------- structural features on train+test combined (no labels used) ----------
n_train = len(train)
y = train["Transported"].astype(int).values
d = pd.concat([train.drop(columns="Transported"), test], ignore_index=True)

for c in RAW_COLS:
    d["miss_" + c] = d[c].isna().astype(int)
d["deck"] = d["Cabin"].str.split("/").str[0]
d["side"] = d["Cabin"].str.split("/").str[2]
for c in SPEND:
    d["log_" + c] = np.log1p(d[c])
d["group"] = d["PassengerId"].str.split("_").str[0]
d["surname"] = d["Name"].str.split().str[-1]
d["total_spend"] = d[SPEND].sum(axis=1, min_count=1)
d["log_total"] = np.log1p(d["total_spend"])
d["no_spend"] = (d["total_spend"] == 0).astype(int)
d["cryo_spend_conflict"] = (
    d["CryoSleep"].astype(str).str.lower().eq("true") & (d["total_spend"] > 0)
).astype(int)
d["group_size"] = d.groupby("group")["group"].transform("count")
d["is_alone"] = (d["group_size"] == 1).astype(int)
d["family_size"] = d.groupby("surname")["surname"].transform("count")
d["family_size"] = d["family_size"].fillna(1).clip(lower=1)
d["cabin_key"] = d["Cabin"].fillna("MISSING").astype(str)
for c in CAT:
    d[c + "_code"] = pd.Categorical(d[c].fillna("Missing")).codes

tr_all = d.iloc[:n_train].reset_index(drop=True)
te_all = d.iloc[n_train:].reset_index(drop=True)


# ---------- target encoding (fit only on the training portion) ----------
def te_map(keys_fit, y_fit, keys_apply, prior, m):
    stats = pd.DataFrame({"k": keys_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    k = pd.Series(keys_apply)
    s = k.map(stats["sum"]).fillna(0).values
    n = k.map(stats["count"]).fillna(0).values
    return (s + m * prior) / (n + m)


def oof_te(keys, y_fit, prior, m, k, seed):
    out = np.zeros(len(keys))
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    for a, b in kf.split(keys):
        out[b] = te_map(keys[a], y_fit[a], keys[b], prior, m)
    return out


def build_features(tr_df, y_tr, ap_df):
    prior = float(np.mean(y_tr))
    tr_out = tr_df.copy()
    ap_out = ap_df.copy()
    for src, dst in [("group", "te_group"), ("cabin_key", "te_cabin")]:
        tr_out[dst] = oof_te(tr_df[src].values, y_tr, prior, SMOOTH_M, INNER_K, SEED)
        ap_out[dst] = te_map(tr_df[src].values, y_tr, ap_df[src].values, prior, SMOOTH_M)
    return tr_out, ap_out


# ---------- models ----------
def make_lr(num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=1.0))])


def hgb_matrix(frame):
    return frame[HGB_FEATS].values.astype(float)


def fit_hgb(trf, ytr, params):
    m = HistGradientBoostingClassifier(
        max_iter=300, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=SEED,
        categorical_features=HGB_CAT_IDX, **params)
    return m.fit(hgb_matrix(trf), ytr)


def run_models(trf, ytr, apf, hgb_params):
    out = {}
    m = make_lr(BASE_NUM, CAT).fit(trf[BASE_NUM + CAT], ytr)
    out["base_lr"] = m.predict_proba(apf[BASE_NUM + CAT])[:, 1]

    out["hgb"] = fit_hgb(trf, ytr, hgb_params).predict_proba(hgb_matrix(apf))[:, 1]

    imp = SimpleImputer(strategy="median").fit(hgb_matrix(trf))
    et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2,
                              random_state=SEED, n_jobs=-1)
    et.fit(imp.transform(hgb_matrix(trf)), ytr)
    out["et"] = et.predict_proba(imp.transform(hgb_matrix(apf)))[:, 1]

    out["blend"] = (out["base_lr"] + out["hgb"] + out["et"]) / 3.0
    return out


# ---------- precompute outer folds (features are fold-specific, reused across configs) ----------
skf = StratifiedKFold(n_splits=OUTER_K, shuffle=True, random_state=SEED)
folds = []
for tr_i, va_i in skf.split(tr_all, y):
    trf, apf = build_features(tr_all.iloc[tr_i].reset_index(drop=True), y[tr_i],
                              tr_all.iloc[va_i].reset_index(drop=True))
    folds.append((trf, y[tr_i], apf, va_i))
print(f"Folds prepared ({time.time() - start:.1f}s)")

# ---------- light randomized search over HGB (outer-CV OOF accuracy) ----------
default_cfg = {"learning_rate": 0.05, "max_leaf_nodes": 31,
               "min_samples_leaf": 20, "l2_regularization": 0.0}
grid = {"learning_rate": [0.03, 0.05, 0.08],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 1.0, 5.0]}
configs = [default_cfg]
for _ in range(N_SEARCH):
    configs.append({k: v[rng.randint(len(v))] for k, v in grid.items()})

best_cfg, best_search = default_cfg, -1.0
for cfg in configs:
    if time.time() - start > 120:  # time guard
        break
    oof_h = np.zeros(n_train)
    for trf, ytr, apf, va_i in folds:
        oof_h[va_i] = fit_hgb(trf, ytr, cfg).predict_proba(hgb_matrix(apf))[:, 1]
    acc = float(((oof_h >= 0.5).astype(int) == y).mean())
    if acc > best_search:
        best_search, best_cfg = acc, cfg
print(f"Best HGB config: {best_cfg} (search OOF acc {best_search:.6f}) "
      f"({time.time() - start:.1f}s)")

# ---------- full outer CV with chosen HGB config ----------
names = ["base_lr", "hgb", "et", "blend"]
oof = {k: np.zeros(n_train) for k in names}
for trf, ytr, apf, va_i in folds:
    preds = run_models(trf, ytr, apf, best_cfg)
    for k in names:
        oof[k][va_i] = preds[k]

acc = {k: float(((oof[k] >= 0.5).astype(int) == y).mean()) for k in names}
for k in names:
    print(f"CV accuracy {k}: {acc[k]:.6f}")

best = max(names, key=lambda k: acc[k])
print(f"Chosen model: {best}")
print(f"VAL_SCORE: {acc[best]:.6f}")

# ---------- final fit on all of train, predict test ----------
trf_full, apf_full = build_features(tr_all, y, te_all)
test_preds = run_models(trf_full, y, apf_full, best_cfg)
pred = test_preds[best] >= 0.5

pred_df = pd.DataFrame({"PassengerId": te_all["PassengerId"].values,
                        "Transported": pred})
sub = sample[["PassengerId"]].merge(pred_df, on="PassengerId", how="left")
assert len(sub) == len(sample) == 1739, "row count mismatch"
assert sub["Transported"].notna().all(), "ID alignment failed"
sub["Transported"] = np.where(sub["Transported"].astype(bool), "True", "False")
sub.to_csv("submission.csv", index=False)

print(f"Rows written: {len(sub)}; elapsed {time.time() - start:.1f}s")
