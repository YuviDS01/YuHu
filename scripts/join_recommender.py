import pandas as pd
from pathlib import Path
from itertools import combinations
import re

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets():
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


def normalize_values(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def is_identifier(column):
    name = re.sub(r"[^a-z0-9]", "", str(column).lower())

    return (
        name.endswith("id")
        or name.endswith("key")
        or name.endswith("code")
    )


def recommend_joins(datasets):
    recommendations = []

    for (name1, df1), (name2, df2) in combinations(
        datasets.items(), 2
    ):
        columns1 = {
            str(col).strip().lower(): col for col in df1.columns
        }
        columns2 = {
            str(col).strip().lower(): col for col in df2.columns
        }

        for normalized in sorted(columns1.keys() & columns2.keys()):
            col1 = columns1[normalized]
            col2 = columns2[normalized]

            left = normalize_values(df1[col1]).dropna()
            right = normalize_values(df2[col2]).dropna()

            if left.empty or right.empty:
                continue

            values1 = set(left)
            values2 = set(right)
            common = values1 & values2

            if not common:
                continue

            match1 = left.isin(common).mean() * 100
            match2 = right.isin(common).mean() * 100

            unique1 = left.is_unique
            unique2 = right.is_unique

            if unique1 and unique2:
                relationship = "One-to-One"
            elif unique1:
                relationship = "One-to-Many"
            elif unique2:
                relationship = "Many-to-One"
            else:
                relationship = "Many-to-Many"

            identifier = is_identifier(col1)

            if not identifier:
                recommendation = "Review manually"
                safety = "Not recommended as an automatic join key"
            elif relationship == "Many-to-Many":
                recommendation = "Avoid automatic join"
                safety = "High risk of row multiplication"
            elif relationship == "One-to-One":
                recommendation = "Candidate for validated join"
                safety = "Check business meaning and row coverage"
            elif relationship == "Many-to-One":
                recommendation = "Candidate: many-to-one"
                safety = "Check unmatched keys and expected row count"
            else:
                recommendation = "Candidate: one-to-many"
                safety = "Join direction matters; rows may increase"

            if min(match1, match2) < 50:
                recommendation = "Review manually"
                safety = "Low match coverage; investigate before joining"

            recommendations.append({
                "Dataset 1": name1,
                "Dataset 2": name2,
                "Join Column": col1,
                "Relationship": relationship,
                "Dataset 1 Match (%)": round(match1, 2),
                "Dataset 2 Match (%)": round(match2, 2),
                "Dataset 1 Unique Key": unique1,
                "Dataset 2 Unique Key": unique2,
                "Join Recommendation": recommendation,
                "Join Safety": safety
            })

    return pd.DataFrame(recommendations)


def main():
    datasets = load_datasets()

    if len(datasets) < 2:
        print("At least two processed datasets are required.")
        return

    print(f"\nLoaded {len(datasets)} datasets.")

    report = recommend_joins(datasets)

    if report.empty:
        print("No shared columns with matching values were found.")
        return

    report = report.sort_values(
        by=["Join Recommendation", "Dataset 1 Match (%)"],
        ascending=[True, False]
    )

    output = REPORT_DIR / "join_recommendation_report.csv"
    report.to_csv(output, index=False)

    print("\nJOIN RECOMMENDATION REPORT")
    print("=" * 90)
    print(report.to_string(index=False))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()