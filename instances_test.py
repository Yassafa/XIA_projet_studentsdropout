import pandas as pd
import numpy as np

import xgboost as xgb

classes = ["Dropout", "Enrolled", "Graduate"]
dropout_id = 0
rng = np.random.RandomState(42)

ds_train = pd.read_csv('train_data.csv', sep=',')
ds_test = pd.read_csv('test_data.csv', sep=',')

X_train = np.array(ds_train.drop(columns=['Target']))
y_train = ds_train['Target']

X_test = np.array(ds_test.drop(columns=['Target']))
y_test = ds_test['Target']

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42,
    eval_metric='mlogloss',
)

xgb_model.fit(X_train, y_train)

# Prédictions et probabilités sur le test
proba = xgb_model.predict_proba(X_test)
y_pred = xgb_model.predict(X_test)
p_max = proba.max(axis=1)

eval_df = pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred,
    "p(Dropout)": proba[:, 0].round(3),
    "p(Enrolled)": proba[:, 1].round(3),
    "p(Graduate)": proba[:, 2].round(3),
    "p_max": p_max.round(3),
    "Correcte": y_test == y_pred,
})
eval_df["Classe réelle"] = [classes[i] for i in eval_df.y_true]
eval_df["Classe prédite"] = [classes[i] for i in eval_df.y_pred]

# Pools de candidats
errors       = eval_df[~eval_df.Correcte]
false_neg_dr = errors[errors.y_true == dropout_id]
other_errors = errors[errors.y_true != dropout_id]
uncertain    = eval_df[eval_df.p_max < 0.6]
borderline   = eval_df[eval_df.Correcte & (eval_df.p_max >= 0.55) & (eval_df.p_max < 0.70)]
typical      = eval_df[eval_df.Correcte & (eval_df.p_max >= 0.90)]

def pick(pool, n, exclude, state=rng):
    cand = pool.loc[~pool.index.isin(exclude)]
    n = min(n, len(cand))
    return list(state.choice(cand.index, size=n, replace=False))

selected = []

# 2 erreurs dont au moins 1 faux négatif Dropout si possible
for i in pick(false_neg_dr, 1, selected): selected.append(i)
for i in pick(other_errors, 2 - len([i for i in selected if i in false_neg_dr.index]), selected):
    selected.append(i)

# 2 prédictions incertaines (p_max < 0.6)
for i in pick(uncertain, 2, selected):
    selected.append(i)

# 2 cas limites corrects (0.55 <= p_max < 0.70)
for i in pick(borderline, 2, selected):
    selected.append(i)

# 9 cas typiques à haute confiance, 3 par classe
for c_id, c_name in enumerate(classes):
    pool_c = typical[typical.y_true == c_id]
    for i in pick(pool_c, 3, selected):
        selected.append(i)

# Compléter à 15 en cas de pool trop petit
while len(selected) < 15:
    for i in pick(eval_df, 15 - len(selected), selected):
        selected.append(i)

# Récupérer les données brutes
result_cols = ['Classe réelle', 'Classe prédite', 'p(Dropout)', 'p(Enrolled)', 'p(Graduate)', 'p_max', 'Correcte']
cols = result_cols.copy()
sample = eval_df.loc[selected, cols].copy()

ds = pd.read_csv('data.csv', sep=';')
selected_indices = sample.index
original_features = ds.loc[selected_indices].drop(columns=['Target'])

readable_sample = pd.concat([sample, original_features], axis=1)

cols = cols + list(original_features.columns)
readable_sample = readable_sample[cols]

# Conserver 3 instances supplémentaires, toutes distinctes des 15 sélectionnées
reserved = pick(eval_df, 3, selected, np.random.RandomState(50))
reserved_instances = eval_df.loc[reserved].copy()
assert len(reserved) == 3
assert set(reserved).isdisjoint(selected)

selected_indices = reserved_instances.index
original_features = ds.loc[selected_indices].drop(columns=['Target'])

readable_reserved = pd.concat([reserved_instances, original_features], axis=1)
readable_reserved = readable_reserved[cols]

# Sauvegarder dans un fichier CSV
readable_sample.to_csv('Instances_test/instances_test.csv', index=False)

readable_reserved.to_csv('Instances_test/reserved_instances.csv', index=False)
