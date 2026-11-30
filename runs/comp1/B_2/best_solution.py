import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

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

# Fare: fill missing with median by Pclass
full["Fare"] = full.groupby("Pclass")["Fare"].transform(
    lambda s: s.fillna(s.median()))
full["LogFare"] = np.log1p(full["Fare"])

# Age: impute with median by Title x Pclass
full["AgeMissing"] = full["Age"].isna().astype(int)
full["Age"] = full.groupby(["Title", "Pclass"])["Age"].transform(
    lambda s: s.fillna(s.median()))
full["Age"] = full["Age"].fillna(full["Age"].median())
full["IsChild"] = (full["Age"] < 12).astype(int)

full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

# Group size by shared ticket and surname frequency (no target used)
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

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "rf": RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=2,
        max_features="sqrt", random_state=42, n_jobs=-1),
    "hgb": HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=3, max_iter=200,
        l2_regularization=1.0, random_state=42),
}

scores = {}
for name, model in models.items():
    s = cross_val_score(model, X_train, y, cv=skf, scoring="accuracy", n_jobs=1)
    scores[name] = s.mean()
    print(f"{name} CV accuracy: {s.mean():.4f} (+/- {s.std():.4f})")

best_name = max(scores, key=scores.get)
best_score = scores[best_name]
print(f"Best model: {best_name}")
print(f"VAL_SCORE: {best_score:.6f}")

final_model = models[best_name]
final_model.fit(X_train, y)
preds = final_model.predict(X_test).astype(int)

sub = pd.DataFrame({id_col: test_ids, target: preds})
sub = sample[[id_col]].merge(sub, on=id_col, how="left")
sub[target] = sub[target].fillna(0).astype(int)
sub.to_csv("submission.csv", index=False)
print("Submission written:", sub.shape, list(sub.columns))
