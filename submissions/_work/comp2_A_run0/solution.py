import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

start = time.time()

# ---------- Load (only the three allowed files) ----------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

train["_is_train"] = 1
test["_is_train"] = 0
test["Transported"] = np.nan
df = pd.concat([train, test], ignore_index=True)

# ---------- Feature engineering ----------
df["group"] = df["PassengerId"].str[:4].astype(int)
df["group_size"] = df.groupby("group")["PassengerId"].transform("count")
df["pnum"] = df["PassengerId"].str[5:].astype(int)

cabin = df["Cabin"].fillna("Missing/-1/Missing").str.split("/", expand=True)
df["deck"] = cabin[0]
df["cabin_num"] = pd.to_numeric(cabin[1], errors="coerce").fillna(-1)
df["side"] = cabin[2]

last = df["Name"].fillna("Unknown Unknown").str.split().str[-1]
df["family_size"] = last.map(last.value_counts())

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
for c in spend_cols:
    df[c] = df[c].fillna(0.0)
df["spend_total"] = df[spend_cols].sum(axis=1)
df["spend_zero"] = (df["spend_total"] == 0).astype(int)

# CryoSleep passengers cannot spend money; infer where missing
df["CryoSleep"] = df["CryoSleep"].map({True: 1, False: 0, "True": 1, "False": 0})
df.loc[df["CryoSleep"].isna() & (df["spend_total"] > 0), "CryoSleep"] = 0
df.loc[df["CryoSleep"].isna() & (df["spend_total"] == 0), "CryoSleep"] = 1

df["VIP"] = df["VIP"].map({True: 1, False: 0, "True": 1, "False": 0})
df["VIP"] = df["VIP"].fillna(0)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Group-level context: how many in group are in cryosleep on average
df["group_cryo_mean"] = df.groupby("group")["CryoSleep"].transform("mean")

cat_cols = ["HomePlanet", "Destination", "deck", "side"]
for c in cat_cols:
    df[c] = df[c].fillna("Missing")
X_all = pd.get_dummies(df[cat_cols], dtype=float)

num_cols = ["CryoSleep", "VIP", "Age", "group_size", "pnum", "cabin_num",
            "family_size", "spend_total", "spend_zero", "group_cryo_mean"] + spend_cols
X_all = pd.concat([df[num_cols].astype(float), X_all], axis=1)

X_train = X_all[df["_is_train"] == 1].values
y_train = df.loc[df["_is_train"] == 1, "Transported"].astype(int).values
X_test = X_all[df["_is_train"] == 0].values

# ---------- Models ----------
def make_models():
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=42)
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=3,
        n_jobs=-1, random_state=42)
    return hgb, rf

# ---------- 5-fold CV on train.csv only ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_hgb, scores_rf, scores_ens = [], [], []
for tr_idx, va_idx in skf.split(X_train, y_train):
    hgb, rf = make_models()
    hgb.fit(X_train[tr_idx], y_train[tr_idx])
    rf.fit(X_train[tr_idx], y_train[tr_idx])
    p_hgb = hgb.predict_proba(X_train[va_idx])[:, 1]
    p_rf = rf.predict_proba(X_train[va_idx])[:, 1]
    yv = y_train[va_idx]
    scores_hgb.append(((p_hgb > 0.5) == yv).mean())
    scores_rf.append(((p_rf > 0.5) == yv).mean())
    p_ens = 0.5 * p_hgb + 0.5 * p_rf
    scores_ens.append(((p_ens > 0.5) == yv).mean())

print(f"CV accuracy HGB: {np.mean(scores_hgb):.4f}")
print(f"CV accuracy RF : {np.mean(scores_rf):.4f}")
print(f"CV accuracy ENS: {np.mean(scores_ens):.4f}")

# Choose the best approach by CV
cv_results = {"hgb": np.mean(scores_hgb), "rf": np.mean(scores_rf), "ens": np.mean(scores_ens)}
best = max(cv_results, key=cv_results.get)
val_score = cv_results[best]
print(f"Selected: {best}")
print(f"VAL_SCORE: {val_score:.6f}")

# ---------- Final fit on ALL of train.csv ----------
hgb, rf = make_models()
hgb.fit(X_train, y_train)
rf.fit(X_train, y_train)
p_hgb_t = hgb.predict_proba(X_test)[:, 1]
p_rf_t = rf.predict_proba(X_test)[:, 1]
if best == "hgb":
    p_test = p_hgb_t
elif best == "rf":
    p_test = p_rf_t
else:
    p_test = 0.5 * p_hgb_t + 0.5 * p_rf_t

test_out = pd.DataFrame({
    "PassengerId": df.loc[df["_is_train"] == 0, "PassengerId"].values,
    "Transported": p_test > 0.5,
})

# Align to sample_submission order and columns
submission = sub[["PassengerId"]].merge(test_out, on="PassengerId", how="left")
submission["Transported"] = submission["Transported"].fillna(False).astype(bool)
submission.to_csv("submission.csv", index=False)

print(f"Wrote submission.csv with {len(submission)} rows in {time.time() - start:.1f}s")
