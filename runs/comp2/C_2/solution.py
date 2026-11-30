import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

np.random.seed(42)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

TARGET = "Transported"
ID = "PassengerId"
SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Target-free counts computed over train+test combined
combined = pd.concat([train, test], ignore_index=True)
combined["_group"] = combined[ID].str.split("_").str[0]
combined["_surname"] = combined["Name"].astype(str).str.split().str[-1]
combined.loc[combined["Name"].isna(), "_surname"] = "__missing__"
group_size_map = combined["_group"].value_counts()
surname_freq_map = combined["_surname"].value_counts()


def basic_prep(df):
    """Stateless, row-wise feature construction (no fitting on labels)."""
    df = df.copy()
    df["group"] = df[ID].str.split("_").str[0]
    df["pax_num"] = df[ID].str.split("_").str[1].astype(int)
    df["group_size"] = df["group"].map(group_size_map).astype(float)

    surname = df["Name"].astype(str).str.split().str[-1]
    surname = surname.where(df["Name"].notna(), "__missing__")
    df["Surname_freq"] = surname.map(surname_freq_map).astype(float)

    parts = df["Cabin"].astype(str).str.split("/", expand=True)
    has_cabin = df["Cabin"].notna()
    df["Deck"] = parts[0].where(has_cabin, np.nan)
    df["CabinNum"] = pd.to_numeric(parts[1], errors="coerce").where(has_cabin, np.nan)
    df["Side"] = parts[2].where(has_cabin, np.nan)

    for c in ["CryoSleep", "VIP"]:
        df[c] = df[c].map({True: "True", False: "False", "True": "True", "False": "False"})

    df["TotalSpend"] = df[SPEND].sum(axis=1, min_count=1)
    for c in SPEND:
        df["log1p_" + c] = np.log1p(df[c])
    df["log1p_TotalSpend"] = np.log1p(df["TotalSpend"])
    df["NoSpendFlag"] = (df["TotalSpend"] == 0).astype(int)
    df["CryoSpendInconsistent"] = (
        (df["CryoSleep"] == "True") & (df["TotalSpend"] > 0)
    ).astype(int)

    for c in ["Age", "CryoSleep", "VIP", "HomePlanet", "Destination", "Cabin"]:
        df[c + "_isna"] = df[c].isna().astype(int)

    return df


class GroupTE(BaseEstimator, TransformerMixin):
    """Smoothed group target mean and labelled-count.

    fit() stores statistics from the labels it receives (training fold only).
    fit_transform() on training rows uses inner out-of-fold encoding, so a row
    never sees its own label. transform() on validation/test rows uses the full
    training-fold statistics.
    Output columns: [smoothed_mean, n_labelled_others, has_group_label].
    """

    def __init__(self, m=5, inner_folds=5, random_state=42):
        self.m = m
        self.inner_folds = inner_folds
        self.random_state = random_state

    @staticmethod
    def _keys(X):
        return np.asarray(X, dtype=object).ravel().astype(str)

    def _compute(self, keys_fit, y_fit, keys_apply):
        gm = y_fit.mean()
        g = pd.DataFrame({"k": keys_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
        s = g["sum"].reindex(keys_apply).fillna(0.0).to_numpy()
        c = g["count"].reindex(keys_apply).fillna(0.0).to_numpy()
        te = (s + self.m * gm) / (c + self.m)
        return np.column_stack([te, c, (c > 0).astype(float)])

    def fit(self, X, y=None):
        self.keys_ = self._keys(X)
        self.y_ = np.asarray(y, dtype=float)
        self.global_mean_ = self.y_.mean()
        return self

    def transform(self, X):
        return self._compute(self.keys_, self.y_, self._keys(X))

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        keys = self.keys_
        y_arr = self.y_
        out = np.zeros((len(keys), 3))
        kf = KFold(n_splits=self.inner_folds, shuffle=True, random_state=self.random_state)
        for tr, va in kf.split(keys):
            out[va] = self._compute(keys[tr], y_arr[tr], keys[va])
        return out


train = basic_prep(train)
test = basic_prep(test)

CAT_COLS = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
NUM_COLS = (
    ["Age"] + SPEND + ["log1p_" + c for c in SPEND]
    + ["TotalSpend", "log1p_TotalSpend", "NoSpendFlag", "CryoSpendInconsistent",
       "group_size", "pax_num", "Surname_freq", "CabinNum"]
    + [c + "_isna" for c in ["Age", "CryoSleep", "VIP", "HomePlanet", "Destination", "Cabin"]]
)

X = train[CAT_COLS + NUM_COLS + ["group"]]
y = train[TARGET].astype(int).to_numpy()
X_test = test[CAT_COLS + NUM_COLS + ["group"]]


def build_pipeline(clf):
    preprocess = ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUM_COLS),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_COLS),
        ("gte", GroupTE(m=5), ["group"]),
    ])
    return Pipeline([("prep", preprocess), ("clf", clf)])


def make_hgb(**overrides):
    params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42,
    )
    params.update(overrides)
    return build_pipeline(HistGradientBoostingClassifier(**params))


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Baseline: attempt-5 configuration (HGB + in-fold group target encoding)
base_scores = cross_val_score(make_hgb(), X, y, cv=cv, scoring="accuracy", n_jobs=-1)
base_acc = float(base_scores.mean())
print(f"STEP5 baseline fold accuracies: {np.round(base_scores, 4).tolist()}")
print(f"STEP5 baseline CV accuracy: {base_acc:.6f}")

# Light randomized search over HGB parameters, same folds
rng = np.random.RandomState(42)
best_acc, best_params = base_acc, {}
for i in range(20):
    params = dict(
        learning_rate=round(float(rng.uniform(0.02, 0.1)), 4),
        max_leaf_nodes=int(rng.randint(15, 64)),
        min_samples_leaf=int(rng.randint(10, 41)),
        l2_regularization=round(float(rng.uniform(0.0, 5.0)), 4),
    )
    scores = cross_val_score(make_hgb(**params), X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    acc = float(scores.mean())
    print(f"SEARCH {i:02d} CV accuracy: {acc:.6f} params: {params}")
    if acc > best_acc:
        best_acc, best_params = acc, params

# Adopt new settings only if gain exceeds 0.5 percentage points
if best_params and (best_acc - base_acc) > 0.005:
    chosen_params, chosen_acc, chosen_name = best_params, best_acc, "HGB_tuned"
else:
    chosen_params, chosen_acc, chosen_name = {}, base_acc, "HGB_baseline"

print(f"Chosen model: {chosen_name} {chosen_params}")
print(f"VAL_SCORE: {chosen_acc:.6f}")

final_model = make_hgb(**chosen_params).fit(X, y)
pred = final_model.predict_proba(X_test)[:, 1] >= 0.5

submission = pd.DataFrame({ID: test[ID].values, TARGET: pred})
submission = sample_sub[[ID]].merge(submission, on=ID, how="left")
submission[TARGET] = submission[TARGET].astype(bool)
submission.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv with {len(submission)} rows")
