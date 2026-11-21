
import pandas as pd
from pathlib import Path
from itertools import combinations


def load_datasets(folder="data/processed"):
    """Load all cleaned CSV datasets from the specified folder."""
    folder = Path(folder)
    datasets = {}

    if not folder.exists():
        return datasets

    for file in folder.glob("*.csv"):
        try:
            df = pd.read_csv(file)

            if not df.empty:
                datasets[file.stem] = df

        except Exception as e:
            print(f"Could not load {file.name}: {e}")

    return datasets


def detect_relationships(datasets):
    """Detect potential relationships between datasets."""
    relationships = []

    for (name1, df1), (name2, df2) in combinations(
        datasets.items(), 2
    ):
        for col1 in df1.columns:
            for col2 in df2.columns:

                # Normalize column names for comparison
                normalized1 = str(col1).strip().lower()
                normalized2 = str(col2).strip().lower()

                if normalized1 != normalized2:
                    continue

                # Compare non-null values using strings
                values1 = set(
                    df1[col1].dropna().astype(str).str.strip()
                )
                values2 = set(
                    df2[col2].dropna().astype(str).str.strip()
                )

                if not values1 or not values2:
                    continue

                common = values1 & values2

                # Measure overlap relative to the smaller dataset
                overlap = len(common) / min(
                    len(values1), len(values2)
                )

                if overlap >= 0.5:
                    relationships.append({
                        "Dataset 1": name1,
                        "Column 1": col1,
                        "Dataset 2": name2,
                        "Column 2": col2,
                        "Common Values": len(common),
                        "Overlap (%)": round(overlap * 100, 2),
                        "Suggested Relationship": (
                            "Potential One-to-Many"
                            if df1[col1].is_unique
                            or df2[col2].is_unique
                            else "Potential Many-to-Many"
                        )
                    })

    return relationships


def main():
    datasets = load_datasets()

    if not datasets:
        print("No CSV datasets found in data/processed.")
        return

    print(f"\nLoaded {len(datasets)} datasets:")
    for name, df in datasets.items():
        print(f"  {name}: {df.shape[0]} rows, {df.shape[1]} columns")

    relationships = detect_relationships(datasets)

    print("\nDetected Relationships:")

    if relationships:
        print(pd.DataFrame(relationships).to_string(index=False))
    else:
        print("No potential relationships detected.")


if __name__ == "__main__":
    main()
