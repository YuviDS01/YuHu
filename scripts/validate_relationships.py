import pandas as pd
from pathlib import Path
from itertools import combinations
import re

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets():
    """Load processed CSV datasets, excluding quality reports."""
    datasets = {}

    for file in DATA_DIR.glob("*.csv"):
        if "data_quality_report" in file.stem.lower():
            continue

        try:
            df = pd.read_csv(file)
            if not df.empty:
                datasets[file.stem] = df
        except Exception as e:
            print(f"Could not load {file.name}: {e}")

    return datasets


def normalize_key(series):
    """Normalize key values for comparison."""
    return series.astype("string").str.strip().replace("", pd.NA)


def is_identifier(column):
    """Identify columns that look like possible join keys."""
    name = re.sub(r"[^a-z0-9]", "", column.lower())

    return (
        name.endswith("id")
        or name.endswith("key")
        or name.endswith("code")
    )


def validate_relationships(datasets):
    results = []

    for (name1, df1), (name2, df2) in combinations(datasets.items(), 2):
        common_columns = set(df1.columns) & set(df2.columns)

        for column in sorted(common_columns):
            left = normalize_key(df1[column]).dropna()
            right = normalize_key(df2[column]).dropna()

            if left.empty or right.empty:
                continue

            left_unique = left.nunique()
            right_unique = right.nunique()

            common_values = set(left.unique()) & set(right.unique())

            left_match_rows = left.isin(common_values).sum()
            right_match_rows = right.isin(common_values).sum()

            left_coverage = left_match_rows / len(left) * 100
            right_coverage = right_match_rows / len(right) * 100

            left_duplicates = int(left.duplicated().sum())
            right_duplicates = int(right.duplicated().sum())

            if left_unique == len(left) and right_unique == len(right):
                cardinality = "One-to-One"
            elif left_unique == len(left):
                cardinality = "One-to-Many"
            elif right_unique == len(right):
                cardinality = "Many-to-One"
            else:
                cardinality = "Many-to-Many"

            identifier = is_identifier(column)
            min_coverage = min(left_coverage, right_coverage)

            if identifier and min_coverage >= 80:
                confidence = "High"
            elif identifier and min_coverage >= 50:
                confidence = "Medium"
            elif min_coverage >= 80:
                confidence = "Medium"
            else:
                confidence = "Low"

            if cardinality == "Many-to-Many":
                join_safety = "Risk: join may multiply rows"
            elif cardinality == "Many-to-One":
                join_safety = "Generally safer; validate left-side keys"
            elif cardinality == "One-to-Many":
                join_safety = "May expand rows from Dataset 1"
            else:
                join_safety = "Potentially safe; verify key meaning"

            results.append({
                "Dataset 1": name1,
                "Dataset 2": name2,
                "Common Column": column,
                "Relationship": cardinality,
                "Common Unique Values": len(common_values),
                "Dataset 1 Match (%)": round(left_coverage, 2),
                "Dataset 2 Match (%)": round(right_coverage, 2),
                "Dataset 1 Duplicate Rows": left_duplicates,
                "Dataset 2 Duplicate Rows": right_duplicates,
                "Dataset 1 Null Keys": int(df1[column].isna().sum()),
                "Dataset 2 Null Keys": int(df2[column].isna().sum()),
                "Key Type": (
                    "Possible Identifier"
                    if identifier
                    else "Shared Attribute"
                ),
                "Confidence": confidence,
                "Join Safety": join_safety
            })

    return pd.DataFrame(results)


def main():
    datasets = load_datasets()

    if len(datasets) < 2:
        print("At least two processed CSV datasets are required.")
        return

    print(f"\nLoaded {len(datasets)} datasets:")
    for name, df in datasets.items():
        print(f"  {name}: {df.shape[0]} rows, {df.shape[1]} columns")

    report = validate_relationships(datasets)

    if report.empty:
        print("\nNo common columns suitable for comparison were found.")
        return

    report = report.sort_values(
        by=["Confidence", "Common Unique Values"],
        ascending=[True, False]
    )

    output_file = OUTPUT_DIR / "relationship_validation_report.csv"
    report.to_csv(output_file, index=False)

    print("\nRELATIONSHIP VALIDATION REPORT")
    print("=" * 90)
    print(report.to_string(index=False))
    print(f"\nReport saved to: {output_file}")


if __name__ == "__main__":
    main()