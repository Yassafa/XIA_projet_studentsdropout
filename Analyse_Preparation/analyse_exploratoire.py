from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "resultats_exploratoires"
TARGET_COLUMN = "Target"
NUMERIC_COLUMNS = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]
EXPECTED_TARGETS = ("Dropout", "Enrolled", "Graduate")
IMBALANCE_RATIO_THRESHOLD = 1.5


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()

    target_counts = data[TARGET_COLUMN].value_counts()
    target_order = list(EXPECTED_TARGETS) + sorted(
        set(target_counts.index) - set(EXPECTED_TARGETS)
    )
    target_counts = target_counts.reindex(target_order, fill_value=0)
    target_distribution = pd.DataFrame(
        {
            "Effectif": target_counts,
            "Pourcentage": target_counts / len(data) * 100,
        }
    )

    numeric_data = data[NUMERIC_COLUMNS]
    descriptive_stats = numeric_data.describe().T.round(2)
    correlation_matrix = numeric_data.corr().round(2)

    nonzero_counts = target_counts[target_counts > 0]
    if nonzero_counts.empty:
        imbalance_ratio = float("inf")
        status = "impossible à déterminer : aucune classe présente"
    else:
        imbalance_ratio = nonzero_counts.max() / nonzero_counts.min()
        missing_classes = target_counts[target_counts == 0].index.tolist()
        if missing_classes:
            status = f"déséquilibre : classe(s) absente(s) {', '.join(missing_classes)}"
        elif imbalance_ratio >= IMBALANCE_RATIO_THRESHOLD:
            status = "déséquilibre marqué"
        else:
            status = "pas de déséquilibre marqué"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target_distribution.to_csv(OUTPUT_DIR / "distribution_cible.csv", index_label=TARGET_COLUMN)
    descriptive_stats.to_csv(OUTPUT_DIR / "statistiques_descriptives.csv", index_label="Variable")
    correlation_matrix.to_csv(OUTPUT_DIR / "matrice_correlation.csv", index_label="Variable")

    print("Distribution de la cible (Target)")
    print(target_distribution.to_string(float_format=lambda value: f"{value:.2f}"))

    print("\nStatistiques descriptives des variables numériques")
    print(descriptive_stats.to_string(float_format=lambda value: f"{value:.2f}"))

    print("\nMatrice de corrélation des variables numériques")
    print(correlation_matrix.to_string(float_format=lambda value: f"{value:.2f}"))

    print("\nDéséquilibre des classes")
    print(f"Diagnostic : {status}")
    print(f"Ratio majorité/minorité (classes présentes) : {imbalance_ratio:.2f}")
    print(f"Seuil indicatif utilisé : {IMBALANCE_RATIO_THRESHOLD:.2f}")
    print(f"\nRésultats enregistrés dans : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()