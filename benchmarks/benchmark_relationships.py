import sys
from pathlib import Path
from time import perf_counter
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.upload_integrator import inspect_relationship

cases = []

def add(name, left, right, expected_key, expected_safe):
    cases.append((
        name,
        pd.DataFrame(left),
        pd.DataFrame(right),
        expected_key,
        expected_safe
    ))

# Valid relationships

add("Many-to-one",
    {"customer_id": [1, 1, 2, 3]},
    {"customer_id": [1, 2, 3]},
    True, True)

add("One-to-one",
    {"product_id": [1, 2, 3]},
    {"product_id": [1, 2, 3]},
    True, True)

add("Partial matching keys",
    {"customer_id": [1, 2, 3, 4]},
    {"customer_id": [1, 2, 3]},
    True, True)

add("Valid subset",
    {"product_id": list(range(1, 21))},
    {"product_id": [1, 2, 3]},
    True, True)

add("Different capitalization",
    {"Customer_ID": [1, 2, 3]},
    {"customer_id": [1, 2, 3]},
    True, True)

add("Different separators",
    {"customer_id": [1, 2, 3]},
    {"CustomerID": [1, 2, 3]},
    True, True)

add("Numeric and string keys",
    {"customer_id": [1, 2, 3]},
    {"customer_id": ["1", "2", "3"]},
    True, True)

add("Whitespace in keys",
    {"customer_id": [" A ", "B", "C"]},
    {"customer_id": ["A", "B", "C"]},
    True, True)

add("Null foreign keys",
    {"customer_id": ["1", None, "2", "3"]},
    {"customer_id": ["1", "2", "3"]},
    True, True)

add("Different key names",
    {"customer_id": [1, 2, 3]},
    {"client_id": [1, 2, 3]},
    True, True)

# Real relationships with unsafe joins

add("Many-to-many",
    {"customer_id": [1, 1, 2, 2]},
    {"customer_id": [1, 1, 2, 2]},
    True, False)

add("One-to-many",
    {"product_id": [1, 2, 3]},
    {"product_id": [1, 1, 2, 3]},
    True, False)

add("Duplicate dimension keys",
    {"customer_id": [1, 1, 2, 3]},
    {"customer_id": [1, 2, 2, 3]},
    True, False)

add("Insufficient key coverage",
    {"customer_id": [1, 2, 3, 4, 5]},
    {"customer_id": [1, 8, 9, 10, 11]},
    True, False)

# Unrelated datasets and misleading attributes

add("No shared columns",
    {"customer_id": [1, 2, 3]},
    {"product_id": [1, 2, 3]},
    False, False)

add("Unrelated identifier domains",
    {"id": [1, 2, 3]},
    {"id": [10, 20, 30]},
    False, False)

add("Shared descriptive attribute",
    {"region": ["North", "South", "East"]},
    {"region": ["North", "South", "East"]},
    False, False)

add("Shared quantity values",
    {"quantity": [1, 2, 3]},
    {"quantity": [1, 2, 3]},
    False, False)

add("Coincidental identifier overlap",
    {"id": [1, 2, 3]},
    {"id": [1, 2, 3]},
    False, False)

add("All-null keys",
    {"customer_id": [None, None]},
    {"customer_id": [None, None]},
    False, False)

results = []

start = perf_counter()

for name, left, right, expected_key, expected_safe in cases:

    try:
        candidates = inspect_relationship(
            left, right, "Left", "Right"
        )

        detected = any(
            c["Match Coverage (%)"] > 0
            for c in candidates
        )

        safe = any(
            c["_safe"] for c in candidates
        )

        passed = (
            detected == expected_key
            and safe == expected_safe
        )

        results.append({
            "Scenario": name,
            "Expected Relationship": expected_key,
            "Detected Relationship": detected,
            "Expected Safe Join": expected_safe,
            "Predicted Safe Join": safe,
            "Result": "PASS" if passed else "FAIL"
        })

    except Exception as error:
        print(f"ERROR in {name}: {error}")
        raise

elapsed = perf_counter() - start

df = pd.DataFrame(results)

def evaluate(expected, predicted, title):

    tp = int((expected & predicted).sum())
    tn = int((~expected & ~predicted).sum())
    fp = int((~expected & predicted).sum())
    fn = int((expected & ~predicted).sum())

    accuracy = (tp + tn) / len(expected)

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n--- {title} ---")
    print(f"True positives: {tp}")
    print(f"True negatives: {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1-score: {f1:.4f}")

print("=" * 100)
print("YUHU - RELATIONSHIP DETECTION BENCHMARK")
print("=" * 100)

print(df.to_string(index=False))

evaluate(
    df["Expected Relationship"],
    df["Detected Relationship"],
    "RELATIONSHIP DETECTION"
)

evaluate(
    df["Expected Safe Join"],
    df["Predicted Safe Join"],
    "JOIN SAFETY CLASSIFICATION"
)

passed = int((df["Result"] == "PASS").sum())

print("\n--- OVERALL RESULTS ---")
print(f"Total scenarios: {len(df)}")
print(f"Passed: {passed}")
print(f"Failed: {len(df) - passed}")
print(f"Pass rate: {passed / len(df) * 100:.2f}%")
print(f"Execution time: {elapsed:.6f} seconds")

print("\n--- FAILED SCENARIOS ---")
print(df[df["Result"] == "FAIL"].to_string(index=False))

df.to_csv(
    "benchmarks/relationship_results.csv",
    index=False
)

print("\nBENCHMARK COMPLETED")
