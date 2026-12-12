import ast
import math
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

source = Path("app.py").read_text(encoding="utf-8-sig")

def extract(start, end):
    return source.split(start, 1)[1].split(end, 1)[0]

calculation_code = extract(
    "# Convert business measure columns to numeric.",
    "# -------------------- INTERACTIVE FILTERS"
)

kpi_code = extract(
    "# -------------------- DYNAMIC BUSINESS KPIs",
    "# -------------------- SALES ANALYSIS"
)

# Remove the remaining separator from section headings.
kpi_code = kpi_code.split("\n", 1)[1]

inventory_code = extract(
    "# -------------------- INVENTORY ANALYSIS",
    "# -------------------- AUTOMATIC BUSINESS INSIGHTS"
)

inventory_code = inventory_code.split("\n", 1)[1]

insight_code = extract(
    "# 1. Top-performing product",
    "# Display insights"
)

tree = ast.parse(source)

metric_function = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "metric_format"
)

metric_function.decorator_list = []

# Mock only the Streamlit display layer.
class MockStreamlit:

    def __init__(self):
        self.metrics = {}

    def metric(self, label, value, *args, **kwargs):
        self.metrics[label] = value

    def columns(self, count):
        return [self] * count

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def evaluate(data, include_inventory=True):

    st = MockStreamlit()

    env = {
        "pd": pd,
        "np": np,
        "st": st,
        "analytics_df": data.copy(),
        "insights": []
    }

    exec(
        compile(
            ast.Module(
                body=[metric_function],
                type_ignores=[]
            ),
            "app.py",
            "exec"
        ),
        env
    )

    exec(calculation_code, env)
    exec(kpi_code, env)

    if include_inventory:
        exec(inventory_code, env)

    exec(insight_code, env)

    env["displayed_metrics"] = st.metrics

    return env


base = pd.DataFrame({
    "sale_id": [101,102,103,104,104],
    "product_id": [1,2,1,3,2],
    "product_name": [
        "Laptop","Mouse","Laptop","Keyboard","Mouse"
    ],
    "quantity": [2,5,1,3,2],
    "unit_price": [1000,100,1000,200,100],
    "unit_cost": [700,60,700,120,60],
    "sales_channel": [
        "Online","Retail","Online","Retail","Online"
    ],
    "category": [
        "Computers","Accessories","Computers",
        "Accessories","Accessories"
    ],
    "stock_quantity": [10,50,10,5,50],
    "reorder_level": [15,20,15,10,20]
})

results = []

def run(name, test):
    start = perf_counter()

    try:
        test()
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


def equal(actual, expected):
    assert math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-9,
        abs_tol=1e-9
    ), f"Expected {expected}, obtained {actual}"


def contains(env, text):
    output = "\n".join(env["insights"])
    assert text in output, (
        f"Expected {text!r}; obtained {output}"
    )


print("=" * 75)
print("YUHU - FINANCIAL KPI BENCHMARK")
print("=" * 75)

baseline = evaluate(base)

print("\n--- BASELINE DISPLAYED KPIs ---")

for label, value in baseline["displayed_metrics"].items():
    print(f"{label}: {value}")

print("\n--- BASELINE BUSINESS INSIGHTS ---")

for insight in baseline["insights"]:
    print(insight.encode("ascii", errors="replace").decode())

print("\n--- PRIMARY KPI TESTS ---")

expected_kpis = {
    "total_records": 5,
    "total_orders": 4,
    "total_units": 13,
    "total_revenue": 4300,
    "total_profit": 1420,
    "profit_margin": 1420/4300*100,
    "average_order_value": 1075
}

for key, expected in expected_kpis.items():
    run(
        key,
        lambda k=key, e=expected:
        equal(baseline[k], e)
    )


def test_row_revenue():
    assert baseline["analytics_df"][
        "Total Revenue"
    ].tolist() == [2000,500,1000,600,200]


def test_row_profit():
    assert baseline["analytics_df"][
        "Gross Profit"
    ].tolist() == [600,200,300,240,80]


def test_displayed_margin():
    assert baseline["displayed_metrics"][
        "Profit Margin"
    ] == "33.02%"


run("Row-level revenue", test_row_revenue)
run("Row-level gross profit", test_row_profit)
run("Displayed profit margin", test_displayed_margin)

print("\n--- BUSINESS INSIGHT TESTS ---")

run(
    "Top product identification",
    lambda: contains(
        baseline,
        "Laptop generated 3,000.00"
    )
)

run(
    "Best sales channel",
    lambda: contains(
        baseline,
        "Online generated the highest revenue"
    )
)

run(
    "Top product category",
    lambda: contains(
        baseline,
        "Computers is the highest-revenue"
    )
)

run(
    "Profitability insight",
    lambda: contains(
        baseline,
        "33.02%"
    )
)

run(
    "Unique low-stock product insight",
    lambda: contains(
        baseline,
        "2 unique products"
    )
)

print("\n--- INVENTORY VALIDATION ---")

def test_unique_stock():
    actual = baseline["displayed_metrics"][
        "Total Stock Available"
    ].replace(",", "")

    # Laptop 10 + Mouse 50 + Keyboard 5.
    equal(actual, 65)


def test_low_stock_records():
    actual = baseline["displayed_metrics"][
        "Low Stock Records"
    ].replace(",", "")

    # Laptop appears twice and Keyboard once.
    equal(actual, 3)


run(
    "Total stock without double counting",
    test_unique_stock
)

run(
    "Low stock transaction record count",
    test_low_stock_records
)

print("\n--- BUSINESS EDGE CASES ---")

def test_numeric_strings():
    df = base.copy()

    for col in ["quantity","unit_price","unit_cost"]:
        df[col] = df[col].astype(str)

    out = evaluate(df)

    equal(out["total_revenue"], 4300)
    equal(out["total_profit"], 1420)


def test_zero_revenue():
    df = base.copy()
    df["unit_price"] = 0

    out = evaluate(df)

    equal(out["total_revenue"], 0)
    equal(out["profit_margin"], 0)
    equal(out["average_order_value"], 0)


def test_negative_profit():
    df = base.copy()
    df["unit_cost"] = df["unit_price"] + 10

    out = evaluate(df)

    equal(out["total_profit"], -130)
    equal(out["profit_margin"], -130/4300*100)


def test_returns():
    df = base.iloc[[0]].copy()
    df["quantity"] = -2

    out = evaluate(df)

    equal(out["total_units"], -2)
    equal(out["total_revenue"], -2000)
    equal(out["total_profit"], -600)


def test_no_sale_id():
    df = base.drop(columns=["sale_id"])

    out = evaluate(df)

    equal(out["total_orders"], 5)
    equal(out["average_order_value"], 860)


def test_missing_cost():
    df = base.drop(columns=["unit_cost"])

    out = evaluate(df)

    # Revenue should remain available.
    equal(out["total_revenue"], 4300)

    # Missing cost must not imply known zero profit.
    actual = out["displayed_metrics"]["Gross Profit"]

    assert actual == "N/A", (
        f"Unknown profit displayed as {actual}"
    )


def test_missing_price():
    df = base.drop(columns=["unit_price"])

    out = evaluate(df)

    actual = out["displayed_metrics"]["Total Revenue"]

    assert actual == "N/A", (
        f"Unknown revenue displayed as {actual}"
    )


def test_missing_cost_values():
    df = base.copy()
    df.loc[0, "unit_cost"] = np.nan

    out = evaluate(df)

    # Total profit is incomplete when a cost is missing.
    actual = out["displayed_metrics"]["Gross Profit"]

    assert actual == "N/A", (
        f"Incomplete profit displayed as {actual}"
    )


def test_filtered_subset():
    df = base[base["sales_channel"] == "Online"]

    out = evaluate(df)

    equal(out["total_records"], 3)
    equal(out["total_orders"], 3)
    equal(out["total_revenue"], 3200)
    equal(out["total_profit"], 980)
    equal(out["average_order_value"], 3200/3)


def test_single_transaction():
    out = evaluate(base.iloc[[0]])

    equal(out["total_orders"], 1)
    equal(out["total_revenue"], 2000)
    equal(out["total_profit"], 600)
    equal(out["profit_margin"], 30)


edge_tests = [
    ("Numeric strings", test_numeric_strings),
    ("Zero revenue handling", test_zero_revenue),
    ("Negative profitability", test_negative_profit),
    ("Returned transactions", test_returns),
    ("Missing order identifier fallback", test_no_sale_id),
    ("Missing cost column", test_missing_cost),
    ("Missing price column", test_missing_price),
    ("Missing individual cost values", test_missing_cost_values),
    ("Filtered dataset KPI recalculation", test_filtered_subset),
    ("Single transaction", test_single_transaction)
]

for name, test in edge_tests:
    run(name, test)

df = pd.DataFrame(results)

passed = int(df["Result"].eq("PASS").sum())

print("\n--- FINANCIAL VALIDATION SUMMARY ---")
print(f"Total tests: {len(df)}")
print(f"Passed: {passed}")
print(f"Failed: {len(df)-passed}")
print(f"Pass rate: {passed/len(df)*100:.2f}%")

print("\n--- FAILED TESTS ---")
print(
    df[df["Result"] == "FAIL"].to_string(index=False)
)

df.to_csv(
    "benchmarks/financial_results.csv",
    index=False
)

print("\nBENCHMARK COMPLETED")
