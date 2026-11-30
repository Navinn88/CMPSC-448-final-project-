import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

train['_is_train'] = 1
test['_is_train'] = 0
full = pd.concat([train, test], ignore_index=True)

def build_features(df):
    d = pd.DataFrame(index=df.index)
    grp = df['PassengerId'].str.split('_').str[0]
    d['group_id'] = pd.to_numeric(grp, errors='coerce')
    d['group_size'] = grp.map(grp.value_counts())
    pnum = pd.to_numeric(df['PassengerId'].str.split('_').str[1], errors='coerce')
    d['pass_num'] = pnum

    d['HomePlanet'] = df['HomePlanet'].map({'Earth': 0, 'Europa': 1, 'Mars': 2})
    d['Destination'] = df['Destination'].map({'TRAPPIST-1e': 0, 'PSO J318.5-22': 1, '55 Cancri e': 2})
    d['VIP'] = df['VIP'].map({False: 0, True: 1, 'False': 0, 'True': 1})

    spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    spend = df[spend_cols].copy()
    total = spend.fillna(0).sum(axis=1)
    d['total_spend'] = total
    d['n_zero_spend'] = (spend.fillna(0) == 0).sum(axis=1)
    d['log_total_spend'] = np.log1p(total)
    for c in spend_cols:
        d[c] = spend[c]

    cryo = df['CryoSleep'].map({False: 0, True: 1, 'False': 0, 'True': 1})
    cryo = cryo.where(cryo.notna(), np.where(total > 0, 0, 1))
    d['CryoSleep'] = cryo

    d['Age'] = df['Age']
    d['age_missing'] = df['Age'].isna().astype(int)

    cabin = df['Cabin'].str.split('/', expand=True)
    deck_levels = sorted(full['Cabin'].dropna().str.split('/').str[0].unique())
    d['deck'] = cabin[0].map({c: i for i, c in enumerate(deck_levels)})
    d['cabin_num'] = pd.to_numeric(cabin[1], errors='coerce')
    d['side'] = cabin[2].map({'P': 0, 'S': 1})

    surname = df['Name'].str.split().str[-1]
    d['surname_count'] = surname.map(surname.value_counts())
    d['name_missing'] = df['Name'].isna().astype(int)

    d['cabin_count'] = df['Cabin'].map(df['Cabin'].value_counts())
    return d

X_all = build_features(full)
mask = (full['_is_train'] == 1).values
X = X_all[mask].reset_index(drop=True)
y = full.loc[mask, 'Transported'].astype(int).reset_index(drop=True).values
X_test = X_all[~mask].reset_index(drop=True)

# small search: the previous best plus nearby, more regularised settings
configs = [
    dict(learning_rate=0.03, max_iter=400, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0),
    dict(learning_rate=0.03, max_iter=400, max_leaf_nodes=7, min_samples_leaf=30, l2_regularization=1.0),
    dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=2.0),
    dict(learning_rate=0.02, max_iter=600, max_leaf_nodes=10, min_samples_leaf=40, l2_regularization=1.5),
    dict(learning_rate=0.03, max_iter=250, max_leaf_nodes=12, min_samples_leaf=30, l2_regularization=1.0),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_score, best_cfg = -1.0, None
for cfg in configs:
    model = HistGradientBoostingClassifier(random_state=42, **cfg)
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print('config', cfg, 'CV mean:', round(scores.mean(), 5), np.round(scores, 4))
    if scores.mean() > best_score:
        best_score, best_cfg = scores.mean(), cfg

print('Best config:', best_cfg)
print(f'VAL_SCORE: {best_score:.5f}')

final = HistGradientBoostingClassifier(random_state=42, **best_cfg)
final.fit(X, y)
preds = final.predict(X_test).astype(bool)

test_part = full.loc[~mask, 'PassengerId'].values
pred_map = dict(zip(test_part, preds))
out = pd.DataFrame({
    'PassengerId': sample['PassengerId'],
    'Transported': [bool(pred_map[pid]) for pid in sample['PassengerId']],
})
out.to_csv('submission.csv', index=False)
print('Wrote submission.csv with', len(out), 'rows')
