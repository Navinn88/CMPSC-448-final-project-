import re
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample = pd.read_csv("sample_submission.csv")

target = "Survived"
id_col = "PassengerId"

full = pd.concat(
    [train.drop(columns=[target]), test], axis=0, ignore_index=True
)
n_train = len(train)
y = train[target].values


def extract_title(name):
    m = re.search(r",\s*([^\.]+)\.", str(name))
    if not m:
        return "Unknown"
    t = m.group(1).strip()
    rare_map = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare",
                "Countess": "Rare", "Capt": "Rare", "Col": "Rare", "Don": "Rare",
                "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
                "Jonkheer": "Rare", "Dona": "Rare"}
    return rare_map.get(t, t)


full["Title"] = full["Name"].apply(extract_title)
full["Surname"] = full["Name"].apply(lambda s: str(s).split(",")[0].strip())
full["TicketPrefix"] = full["Ticket"].apply(
    lambda s: re.sub(r"[\d\./ ]", "", str(s)).upper() or "NONE")
full["TicketNum"] = full["Ticket"].apply(
    lambda s: 1 if re.fullmatch(r"\d+", str(s).strip()) else 0)
full["Deck"] = full["Cabin"].apply(lambda s: str(s)[0] if pd.notna(s) else "U")
full["HasCabin"] = full["Cabin"].notna().astype(int)
full["Embarked"] = full["Embarked"].fillna(full["Embarked"].mode()[0])

full["Fare"] = full.groupby("Pclass")["Fare"].transform(
    lambda s: s.fillna(s.median()))
full["LogFare"] = np.log1p(full["Fare"])

full["AgeMissing"] = full["Age"].isna().astype(int)
full["Age"] = full.groupby(["Title", "Pclass"])["Age"].transform(
    lambda s: s.fillna(s.median()))
full["Age"] = full["Age"].fillna(full["Age"].median())
full["IsChild"] = (full["Age"] < 12).astype(int)

full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

full["TicketFreq"] = full.groupby("Ticket")["Ticket"].transform("count")
full["SurnameFreq"] = full.groupby("Surname")["Surname"].transform("count")
full["Sex_bin"] = (full["Sex"] == "female").astype(int)
full["Age_x_Class"] = full["Age"] * full["Pclass"]

cat_cols = ["Title", "Deck", "Embarked", "TicketPrefix"]
full_enc = pd.get_dummies(full, columns=cat_cols, drop_first=False, dtype=int)

drop_cols = ["Name", "Sex", "Ticket", "Cabin", "Surname", "Fare", id_col]
feat = full_enc.drop(columns=[c for c in drop_cols if c in full_enc.columns])
feat = feat.astype(float)

X_train = feat.iloc[:n_train].values
X_test = feat.iloc[n_train:].values
test_ids = full[id_col].iloc[n_train:].values


class HGBSeedBag(BaseEstimator, ClassifierMixin):
    """Averages probabilities from several HGB models with different seeds/depths."""

    def __init__(self, seeds=(0, 1, 2, 3, 4)):
        self.seeds = seeds

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = []
        for i, seed in enumerate(self.seeds):
            depth = 3 if i % 2 == 0 else 4
            m = HistGradientBoostingClassifier(
                learning_rate=0.05, max_depth=depth, max_iter=200,
                l2_regularization=1.0, random_state=seed)
            self.models_.append(m.fit(X, y))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

bag = HGBSeedBag()
val_score = cross_val_score(bag, X_train, y, cv=cv, scoring="accuracy").mean()
print(f"HGB seed bag CV acc: {val_score:.4f}")
print(f"VAL_SCORE: {val_score:.6f}")

final_model = HGBSeedBag()
final_model.fit(X_train, y)
preds = final_model.predict(X_test).astype(int)

sub = pd.DataFrame({id_col: test_ids, target: preds})
sub = sample[[id_col]].merge(sub, on=id_col, how="left")
sub[target] = sub[target].fillna(0).astype(int)
sub.to_csv("submission.csv", index=False)
print("Submission written:", sub.shape, list(sub.columns))
