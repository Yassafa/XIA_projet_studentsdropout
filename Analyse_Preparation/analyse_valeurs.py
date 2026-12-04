from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).with_name("data.csv")

def format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return str(value)


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()

    rows = []
    for column in data.columns:

        values = data[column].dropna()
        if values.empty:
            value_range = "Aucune valeur"
        else:
            value_range = (
                f"{format_value(values.min())} à {format_value(values.max())}"
            )

        rows.append(
            {
                "Variable": column,
                "Plage de valeurs": value_range
            }
        )

    summary = pd.DataFrame(rows)
    print(f"Variables explicatives : {len(summary)}")
    print(summary.to_string(index=False, max_colwidth=None))


if __name__ == "__main__":
    main()
