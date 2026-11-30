import pandas as pd
import numpy as np
import time
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

start = time.time()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target = "Transported"
y = train[target].astype(int).values

full = pd.concat([train.drop(columns=[target]), test], axis=0, ignore_index=True)

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

for c in ["CryoSleep", "VIP"]:
    full[c] = full[c].map({"True": 1.0, "False": 0.0, True: 1.0, False: 0.0})

full["Group"] = full["PassengerId"].str.split("_").str[0].astype(int)
full["PassNum"] = full["PassengerId"].str.split("_").str[1].astype(int)
full["GroupSize"] = full.groupby("Group")["PassengerId"].transform("count")

cab = full["Cabin"].fillna("Unk/-1/Unk").str.split("/", expand=True)
full["Deck"] = cab[0]
full["CabNum"] = pd.to_numeric(cab[1], errors="coerce").fillna(-1)
full["Side"] = cab[2]
full["CabinCount"] = full.groupby("Cabin")["PassengerId"].transform("count").fillna(0)

last = full["Name"].fillna("Unknown Unknown").str.split().str[-1]
full["LastNameCount"] = last.map(last.value_counts())
full["NameMissing"] = full["Name"].isna().astype(int)

for c in ["HomePlanet", "CryoSleep", "Cabin", "Destination", "Age", "VIP"] + spend_cols:
    full[c + "_na"] = full[c].isna().astype(int)

full[spend_cols] = full[spend_cols].fillna(0)
full["SpendTotal"] = full[spend_cols].sum(axis=1)
full["NoSpend"] = (full["SpendTotal"] == 0).astype(int)
for c in spend_cols + ["SpendTotal"]:
    full["log_" + c] = np.log1p(full[c])

cryo_missing = full["CryoSleep"].isna()
full.loc[cryo_missing & (full["SpendTotal"] > 0), "CryoSleep"] = 0.0
full.loc[cryo_missing & (full["SpendTotal"] == 0), "CryoSleep"] = 1.0
full["CryoSleep"] = full["CryoSleep"].fillna(0.0)
full["VIP"] = full["VIP"].fillna(0.0)

full["Age"] = full["Age"].fillna(full["Age"].median())
full["IsChild"] = (full["Age"] < 13).astype(int)

grp = full.groupby("Group")
full["GrpSpendMean"] = grp["SpendTotal"].transform("mean")
full["GrpSpendSum"] = grp["SpendTotal"].transform("sum")
full["GrpCryoMean"] = grp["CryoSleep"].transform("mean")
full["GrpAgeMean"] = grp["Age"].transform("mean")
full["GrpVIPMean"] = grp["VIP"].transform("mean")
full["SpendPerPerson"] = full["SpendTotal"] / full["GroupSize"]

full["HomePlanet"] = full["HomePlanet"].fillna("Unk")
full["Destination"] = full["Destination"].fillna("Unk")
full["Deck"] = full["Deck"].fillna("Unk")
full["Side"] = full["Side"].fillna("Unk")
full = pd.get_dummies(full, columns=["HomePlanet", "Destination", "Deck", "Side"], dtype=float)

drop_cols = ["PassengerId", "Cabin", "Name", "Group"]
feat = full.drop(columns=drop_cols).astype(float)

X_train = feat.iloc[: len(train)].values
X_test = feat.iloc[len(train):].values


def make_models():
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=2.0, random_state=0,
    )
    rf = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, max_features=0.4,
        n_jobs=-1, random_state=0,
    )
    return hgb, rf


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_scores = []
for tr_idx, va_idx in cv.split(X_train, y):
    hgb, rf = make_models()
    hgb.fit(X_train[tr_idx], y[tr_idx])
    rf.fit(X_train[tr_idx], y[tr_idx])
    p = 0.5 * hgb.predict_proba(X_train[va_idx])[:, 1] + 0.5 * rf.predict_proba(X_train[va_idx])[:, 1]
    fold_scores.append(((p >= 0.5).astype(int) == y[va_idx]).mean())

fold_scores = np.array(fold_scores)
print(f"CV accuracy per fold: {np.round(fold_scores, 4)}")
print(f"VAL_SCORE: {fold_scores.mean():.5f}")

hgb, rf = make_models()
hgb.fit(X_train, y)
rf.fit(X_train, y)
proba = 0.5 * hgb.predict_proba(X_test)[:, 1] + 0.5 * rf.predict_proba(X_test)[:, 1]
preds = proba >= 0.5

sub = pd.DataFrame({"PassengerId": test["PassengerId"].values, "Transported": preds})
sub = sample[["PassengerId"]].merge(sub, on="PassengerId", how="left")
sub["Transported"] = sub["Transported"].fillna(False).astype(bool)
sub.to_csv("submission.csv", index=False)

print(f"Wrote submission.csv with {len(sub)} rows in {time.time() - start:.1f}s")
