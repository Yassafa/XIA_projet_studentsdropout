import pandas as pd
import numpy as np
import dice_ml
import json
import re
from xml.sax.saxutils import escape

import xgboost as xgb
import shap
from anchor import anchor_tabular

classes = ["Dropout", "Enrolled", "Graduate"]
dropout_id = 0
rng = np.random.RandomState(42)

ds_train = pd.read_csv('train_data.csv', sep=',')
ds_test = pd.read_csv('test_data.csv', sep=',')
ds_train.columns = ds_train.columns.str.strip()
ds_test.columns = ds_test.columns.str.strip()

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

# Explication SHAP multiclasse
feature_names = list(ds_test.drop(columns=['Target']).columns)
X_test_df = pd.DataFrame(X_test, columns=feature_names)
shap_explanation = shap.TreeExplainer(xgb_model).shap_values(X_test_df)
if isinstance(shap_explanation, list):
    shap_values = np.transpose(np.asarray(shap_explanation), (1, 2, 0))
else:
    shap_values = np.asarray(shap_explanation)

if shap_values.ndim == 2:
    shap_values_by_class = shap_values[:, :, np.newaxis]
else:
    shap_values_by_class = shap_values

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
ds.columns = ds.columns.str.strip()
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

# Fonctions utilitaires pour l'affichage des explications SHAP et Anchors
def to_number(value, decimals=3):
    return f"{value:.{decimals}f}".replace("-", "\u2212").replace(".", ",")


def signed_number(value, decimals=3):
    sign = "+" if value >= 0 else "\u2212"
    return f"{sign}{abs(value):.{decimals}f}".replace(".", ",")


def normalized_feature_name(feature_name):
    name = re.sub(r"[^0-9A-Za-z]+", "_", str(feature_name).strip())
    return name.strip("_")


def serializable_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def serialize_text_block(tag, attributes, lines):
    attribute_text = "".join(
        f' {name}="{escape(str(value), {chr(34): "&quot;"})}"'
        for name, value in attributes.items()
    )
    body = "\n".join(str(line) for line in lines)
    return f"<{tag}{attribute_text}>\n{body}\n</{tag}>"


shap_serialized = []
anchor_serialized = []
counterfactual_serialized = []


def print_shap_for_instance(instance_id):
    predicted_class_id = int(y_pred[instance_id])
    predicted_class_name = classes[predicted_class_id]

    instance_shap = shap_values_by_class[instance_id, :, predicted_class_id]
    instance_feature_values = X_test_df.iloc[instance_id]

    important = np.argsort(np.abs(instance_shap))[::-1][:7]
    top_indices = set(important.tolist())
    other_contribution = sum(
        instance_shap[index]
        for index in range(len(feature_names))
        if index not in top_indices
    )

    lines = []
    shap_items = []
    for index in important:
        contribution = float(instance_shap[index])
        feature_name = feature_names[index]
        feature_value = serializable_value(instance_feature_values.iloc[index])
        normalized_name = normalized_feature_name(feature_name)
        effect = (
            f"augmente le risque de {predicted_class_name}"
            if contribution >= 0
            else f"diminue le risque de {predicted_class_name}"
        )
        sign = "+" if contribution >= 0 else "-"
        lines.append(
            f"{sign}{abs(contribution):.2f} {normalized_name} = "
            f"{feature_value} ({effect})"
        )
        shap_items.append({
            "feature": feature_name,
            "feature_normalisee": normalized_name,
            "value": feature_value,
            "contribution": contribution,
            "effect": effect,
        })
    lines.append(
        f"autres variables : contribution totale "
        f"{'+' if other_contribution >= 0 else '-'}"
        f"{abs(float(other_contribution)):.2f}"
    )
    block = serialize_text_block(
        "explication_xai",
        {"methode": "SHAP", "classe": predicted_class_name, "instance": instance_id},
        lines,
    )
    shap_serialized.append({
        "instance": instance_id,
        "methode": "SHAP",
        "classe": predicted_class_name,
        "features": shap_items,
        "autres_variables_contribution": float(other_contribution),
        "bloc": block,
    })

    print(
        f"Instance {instance_id} - explication SHAP en multiclasse "
        f"(classe prédite : {predicted_class_name})"
    )
    for index in important:
        contribution = float(instance_shap[index])
        print(
            f"- {feature_names[index]} : valeur = {to_number(feature_value, 3)}, "
            f"contribution = {signed_number(contribution)}"
        )
    print(
        f"- autres variables : contribution totale de "
        f"{signed_number(float(other_contribution))}"
    )
    print(block)


print("\nExplications SHAP des 15 instances")
for instance_id in selected:
    print_shap_for_instance(instance_id)


# Règles Anchors pour les 15 instances principales.
# threshold=0.95 exige une précision locale d'au moins 95 % : cela produit des
# explications plus fiables, au prix généralement d'une règle plus longue et
# d'une couverture plus faible.
ANCHOR_THRESHOLD = 0.95

anchor_explainer = anchor_tabular.AnchorTabularExplainer(
    class_names=classes,
    feature_names=feature_names,
    train_data=X_train,
)

anchor_results = []
print(
    f"\nRègles Anchors (threshold={ANCHOR_THRESHOLD:.2f}) : "
    "threshold élevé choisi pour privilégier la fiabilité : une règle est "
    "acceptée seulement si elle préserve en moyenne au moins 95 % de la "
    "prédiction de cette classe sous perturbation. Cet exigence peut rendre "
    "la règle plus longue et réduire sa couverture."
)

for instance_id in selected:
    anchor_explanation = anchor_explainer.explain_instance(
        X_test[instance_id],
        xgb_model.predict,
        threshold=ANCHOR_THRESHOLD,
        delta=0.05,
        beam_size=3,
    )

    rule = " ET ".join(anchor_explanation.names())
    precision = float(anchor_explanation.precision())
    coverage = float(anchor_explanation.coverage())
    predicted_class = classes[int(y_pred[instance_id])]

    anchor_results.append({
        "Instance": instance_id,
        "Classe prédite": predicted_class,
        "Règle Anchor": rule,
        "Précision": precision,
        "Couverture": coverage,
    })
    anchor_block = serialize_text_block(
        "explication_xai",
        {
            "methode": "Anchors",
            "classe": predicted_class,
            "instance": instance_id,
            "precision": f"{precision:.3f}",
            "couverture": f"{coverage:.3f}",
        },
        [
            f"SI {rule} ALORS {predicted_class}",
        ],
    )
    anchor_serialized.append({
        "instance": instance_id,
        "methode": "Anchors",
        "classe": predicted_class,
        "precision": precision,
        "couverture": coverage,
        "regle": rule,
        "bloc": anchor_block,
    })

    print(
        f"Instance {instance_id} - classe prédite : {predicted_class}\n"
        f"- Règle : SI {rule} ALORS {predicted_class}\n"
        f"- Précision : {precision:.3f}\n"
        f"- Couverture : {coverage:.3f}"
    )
    print(anchor_block)

anchor_df = pd.DataFrame(anchor_results)
anchor_df.to_csv("Instances_test/anchor_rules.csv", index=False)

# Contrefactuels
# Pour une instance mal orientee vers Graduate, la cible est Graduate.
# Sinon, on recherche une modification menant a une classe alternative.
actionnables = [
    "Daytime/evening attendance",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]

dice_data = dice_ml.Data(
    dataframe=ds_train,
    continuous_features=feature_names,
    outcome_name="Target",
)
dice_model = dice_ml.Model(model=xgb_model, backend="sklearn")
dice = dice_ml.Dice(dice_data, dice_model, method="random")

counterfactual_rows = []
print("\nContrefactuels pour les 15 instances")

for instance_id in selected:
    predicted_class_id = int(y_pred[instance_id])
    desired_class_id = 2 if predicted_class_id != 2 else 0

    instance = ds_test.iloc[[instance_id]].drop(columns=["Target"]).copy()
    try:
        explanation = dice.generate_counterfactuals(
            instance,
            total_CFs=1,
            desired_class=desired_class_id,
            features_to_vary=actionnables,
            random_seed=42,
        )
        cf_df = explanation.cf_examples_list[0].final_cfs_df
        cf_df = cf_df.drop(columns=["Target"], errors="ignore")

        if len(cf_df) == 0:
            raise RuntimeError("aucun contrefactuel trouve")

        cf_row = cf_df.iloc[0]
        changed = {}
        for feature in actionnables:
            original = float(instance.iloc[0][feature])
            candidate = float(cf_row[feature])
            if not np.isclose(original, candidate):
                changed[feature] = (original, candidate)

        row = {
            "Instance": instance_id,
            "Classe predite": classes[predicted_class_id],
            "Classe visee": classes[desired_class_id],
            "Modifications": "; ".join(
                f"{name}: {old:.3f} -> {new:.3f}"
                for name, (old, new) in changed.items()
            ),
        }
        counterfactual_rows.append(row)
        cf_lines = [
            f"{normalized_feature_name(name)} : "
            f"{old:.3f} -> {new:.3f}"
            for name, (old, new) in changed.items()
        ]
        cf_block = serialize_text_block(
            "explication_xai",
            {
                "methode": "Contrefactuel",
                "classe_origine": classes[predicted_class_id],
                "classe_visee": classes[desired_class_id],
                "instance": instance_id,
            },
            cf_lines or ["aucune variable actionnable modifiee"],
        )
        counterfactual_serialized.append({
            "instance": instance_id,
            "methode": "Contrefactuel",
            "classe_origine": classes[predicted_class_id],
            "classe_visee": classes[desired_class_id],
            "modifications": {
                normalized_feature_name(name): {
                    "origine": float(old),
                    "contrefactuel": float(new),
                }
                for name, (old, new) in changed.items()
            },
            "bloc": cf_block,
        })
        print(
            f"Instance {instance_id} : {classes[predicted_class_id]} -> "
            f"{classes[desired_class_id]}"
        )
        print(row["Modifications"] or "- aucune variable actionnable modifiee")
        print(cf_block)
    except Exception as error:
        row = {
            "Instance": instance_id,
            "Classe predite": classes[predicted_class_id],
            "Classe visee": classes[desired_class_id],
            "Modifications": f"Echec: {error}",
        }
        counterfactual_rows.append(row)
        cf_block = serialize_text_block(
            "explication_xai",
            {
                "methode": "Contrefactuel",
                "classe_origine": classes[predicted_class_id],
                "classe_visee": classes[desired_class_id],
                "instance": instance_id,
                "statut": "echec",
            },
            [f"Echec: {error}"],
        )
        counterfactual_serialized.append({
            "instance": instance_id,
            "methode": "Contrefactuel",
            "classe_origine": classes[predicted_class_id],
            "classe_visee": classes[desired_class_id],
            "statut": "echec",
            "erreur": str(error),
            "bloc": cf_block,
        })
        print(
            f"Instance {instance_id} : echec du contrefactuel - {error}"
        )
        print(cf_block)

counterfactual_df = pd.DataFrame(counterfactual_rows)
counterfactual_df.to_csv(
    "Instances_test/counterfactuals.csv",
    index=False,
)

# Sérialisation
serialized_explanations = {
    "SHAP": shap_serialized,
    "Anchors": anchor_serialized,
    "Contrefactuels": counterfactual_serialized,
}


with open("Instances_test/explanations.txt", "w", encoding="utf-8") as output:
    blocks = []
    for methode in ("SHAP", "Anchors", "Contrefactuels"):
        for explanation in serialized_explanations[methode]:
            blocks.append(explanation["bloc"])
    output.write("\n\n".join(blocks))
