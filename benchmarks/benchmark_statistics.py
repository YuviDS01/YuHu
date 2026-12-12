import ast
import math
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

source = Path("app.py").read_text(encoding="utf-8-sig")
tree = ast.parse(source)

required = {
    "detect_column_types",
    "metric_format",
    "choose_measure_column",
    "build_automatic_insights"
}

functions = []

for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in required:
        node.decorator_list = []
        functions.append(node)

assert len(functions) == len(required)

namespace = {"pd": pd, "np": np}

exec(
    compile(
        ast.Module(body=functions, type_ignores=[]),
        "app.py",
        "exec"
    ),
    namespace
)

detect = namespace["detect_column_types"]
insights = namespace["build_automatic_insights"]
choose = namespace["choose_measure_column"]
format_metric = namespace["metric_format"]

results = []

def generate(df):
    numeric, categorical, dates = detect(df)
    return "\n".join(
        insights(df, numeric, categorical, dates)
    )

def run(name, function):
    start = perf_counter()

    try:
        function()
        status = "PASS"
        details = "Expected result verified"

    except Exception as error:
        status = "FAIL"
        details = str(error)

    elapsed = perf_counter() - start

    results.append({
        "Test": name,
        "Result": status,
        "Time_ms": elapsed * 1000,
        "Details": details
    })

    print(f"{status}: {name}")

    if status == "FAIL":
        print(f"  Reason: {details}")

def expect(text, *patterns):
    for pattern in patterns:
        assert pattern in text, (
            f"Expected {pattern!r}; output: {text}"
        )

def test_dimensions():
    df = pd.DataFrame({
        "a": [1,2,3,4],
        "b": ["A","B","C","D"]
    })
    expect(generate(df), "4 records", "2 columns")

def test_missing():
    df = pd.DataFrame({
        "revenue": [100,None,300,None],
        "quantity": [1,2,None,4]
    })
    expect(
        generate(df),
        "3 missing cells",
        "`revenue` has the most missing values (2)"
    )

def test_no_missing():
    df = pd.DataFrame({"revenue": [10,20,30]})
    expect(generate(df), "No missing cells")

def test_duplicates():
    df = pd.DataFrame({
        "revenue": [100,100,200,200],
        "category": ["A","A","B","B"]
    })
    expect(generate(df), "2 duplicate rows")

def test_no_duplicates():
    df = pd.DataFrame({"revenue": [10,20,30]})
    expect(generate(df), "No fully duplicated rows")

def test_mean_median():
    df = pd.DataFrame({
        "revenue": [10,20,30,40,100]
    })
    expect(
        generate(df),
        "mean of **40.00**",
        "median of **30.00**"
    )

def test_negative_values():
    df = pd.DataFrame({
        "profit": [-100,-50,50,100]
    })
    expect(
        generate(df),
        "mean of **0.00**",
        "median of **0.00**"
    )

def test_missing_numeric():
    df = pd.DataFrame({
        "revenue": [10,None,30,50]
    })
    expect(
        generate(df),
        "mean of **30.00**",
        "median of **30.00**"
    )

def test_outliers():
    df = pd.DataFrame({
        "revenue": [10,11,12,13,14,15,1000]
    })
    expect(generate(df), "1 potential outliers")

def test_two_outliers():
    df = pd.DataFrame({
        "revenue": [-1000,10,11,12,13,14,1000]
    })
    expect(generate(df), "2 potential outliers")

def test_positive_correlation():
    df = pd.DataFrame({
        "quantity": [1,2,3,4,5],
        "revenue": [10,20,30,40,50]
    })
    expect(
        generate(df),
        "r = **1.00**",
        "strong"
    )

def test_negative_correlation():
    df = pd.DataFrame({
        "quantity": [1,2,3,4,5],
        "profit": [50,40,30,20,10]
    })
    expect(
        generate(df),
        "r = **-1.00**",
        "strong"
    )

def test_zero_correlation():
    df = pd.DataFrame({
        "quantity": [-2,-1,0,1,2],
        "revenue": [4,1,0,1,4]
    })
    expect(
        generate(df),
        "r = **0.00**",
        "weak"
    )

def test_strongest_pair():
    df = pd.DataFrame({
        "quantity": [-2,-1,0,1,2],
        "revenue": [-20,-10,0,10,20],
        "cost": [4,1,0,1,4]
    })
    expect(
        generate(df),
        "between `quantity` and `revenue`",
        "r = **1.00**"
    )

def test_category():
    df = pd.DataFrame({
        "category": ["A","B","A","C","A"]
    })
    expect(
        generate(df),
        "**A** is the most frequent category",
        "(3 records)"
    )

def test_date_range():
    df = pd.DataFrame({
        "order_date": pd.to_datetime([
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ])
    })
    expect(
        generate(df),
        "2026-01-01",
        "2026-03-01"
    )

def test_string_date():
    df = pd.DataFrame({
        "order_date": pd.Series([
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ], dtype="string")
    })
    expect(
        generate(df),
        "2026-01-01",
        "2026-03-01"
    )

def test_measure_selection():
    assert choose(
        ["customer_id","revenue","quantity"]
    ) == "revenue"

def test_measure_priority():
    assert choose(
        ["sales_id","revenue","quantity"]
    ) == "revenue", "Identifier selected over revenue"

def test_no_numeric():
    assert choose([]) is None

def test_constant():
    df = pd.DataFrame({
        "revenue": [100,100,100,100]
    })
    text = generate(df)
    expect(
        text,
        "mean of **100.00**",
        "median of **100.00**"
    )
    assert "potential outliers" not in text

def test_empty():
    df = pd.DataFrame({
        "revenue": pd.Series([], dtype="float64")
    })
    expect(generate(df), "0 records")

def test_metric_million():
    assert format_metric(1250000) == "1.25M"

def test_metric_billion():
    assert format_metric(2500000000) == "2.50B"

def test_metric_negative():
    assert format_metric(-1250000) == "-1.25M"

def test_metric_missing():
    assert format_metric(np.nan) == "N/A"

tests = [
    ("Dataset dimensions", test_dimensions),
    ("Missing value count", test_missing),
    ("No missing values", test_no_missing),
    ("Duplicate detection", test_duplicates),
    ("No duplicate rows", test_no_duplicates),
    ("Mean and median", test_mean_median),
    ("Negative financial values", test_negative_values),
    ("Missing numeric values", test_missing_numeric),
    ("Single IQR outlier", test_outliers),
    ("Two IQR outliers", test_two_outliers),
    ("Positive Pearson correlation", test_positive_correlation),
    ("Negative Pearson correlation", test_negative_correlation),
    ("Zero Pearson correlation", test_zero_correlation),
    ("Strongest correlation pair", test_strongest_pair),
    ("Most frequent category", test_category),
    ("Native date range", test_date_range),
    ("String date range", test_string_date),
    ("Business measure selection", test_measure_selection),
    ("Identifier exclusion", test_measure_priority),
    ("No numeric columns", test_no_numeric),
    ("Constant values", test_constant),
    ("Empty dataset", test_empty),
    ("Million value formatting", test_metric_million),
    ("Billion value formatting", test_metric_billion),
    ("Negative value formatting", test_metric_negative),
    ("Missing value formatting", test_metric_missing)
]

print("=" * 70)
print("YUHU - STATISTICAL INSIGHTS BENCHMARK")
print("=" * 70)

for name, function in tests:
    run(name, function)

df = pd.DataFrame(results)

passed = int(df["Result"].eq("PASS").sum())

print("\n--- STATISTICAL VALIDATION SUMMARY ---")
print(f"Total tests: {len(df)}")
print(f"Passed: {passed}")
print(f"Failed: {len(df)-passed}")
print(f"Pass rate: {passed/len(df)*100:.2f}%")

print("\n--- FAILED TESTS ---")
print(
    df[df["Result"] == "FAIL"].to_string(index=False)
)

df.to_csv(
    "benchmarks/statistical_results.csv",
    index=False
)

print("\nBENCHMARK COMPLETED")
