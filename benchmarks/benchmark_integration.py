import sys
from pathlib import Path
from time import perf_counter
from statistics import median, mean

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.auto_integrate import integrate_datasets

DATA = Path("data/processed")

customers = pd.read_csv(DATA / "customers_clean.csv")
sales = pd.read_csv(DATA / "sales_clean.csv")
products = pd.read_csv(DATA / "products_clean.csv")

print("=" * 75)
print("YUHU - INTEGRATION BENCHMARK")
print("=" * 75)

print("\n--- INPUT DATASETS ---")
print(f"Customers: {len(customers):,}")
print(f"Sales: {len(sales):,}")
print(f"Products: {len(products):,}")

integrated, report = integrate_datasets(
    customers, sales, products
)

print("\n--- INTEGRATION REPORT ---")
print(report.T.to_string(header=False))

result = report.iloc[0]

print("\n--- QUALITY METRICS ---")

preservation = len(integrated) / len(sales) * 100

customer_match = (
    result["Matched Customer Rows"] / len(sales) * 100
)

product_match = (
    result["Matched Product Rows"] / len(sales) * 100
)

completeness = (
    1 - integrated.isna().sum().sum() / integrated.size
) * 100

print(f"Row preservation: {preservation:.4f}%")
print(f"Customer match rate: {customer_match:.4f}%")
print(f"Product match rate: {product_match:.4f}%")
print(f"Data completeness: {completeness:.4f}%")
print(f"Duplicate rows: {integrated.duplicated().sum()}")
print(f"Integrated columns: {integrated.shape[1]}")

print("\n--- REVENUE RECONCILIATION ---")

before = (sales["quantity"] * sales["unit_price"]).sum()

after = (
    integrated["quantity"] * integrated["unit_price"]
).sum()

difference = abs(before - after)

print(f"Original revenue: {before:,.2f}")
print(f"Integrated revenue: {after:,.2f}")
print(f"Absolute difference: {difference:.6f}")
print(f"Revenue preserved: {np.isclose(before, after)}")

print("\n--- TRANSACTION INTEGRITY ---")

pd.testing.assert_frame_equal(
    sales.reset_index(drop=True),
    integrated[sales.columns].reset_index(drop=True),
    check_dtype=False
)

print("All original transaction fields preserved: PASS")

print("\n--- PERFORMANCE: 10 RUNS ---")

times = []

for _ in range(10):
    start = perf_counter()

    integrate_datasets(customers, sales, products)

    times.append(perf_counter() - start)

print(f"Mean latency: {mean(times):.6f} seconds")
print(f"Median latency: {median(times):.6f} seconds")
print(f"Minimum latency: {min(times):.6f} seconds")
print(f"Maximum latency: {max(times):.6f} seconds")

print(
    f"Median throughput: "
    f"{len(sales) / median(times):,.0f} rows/sec"
)

print("\n--- SCALABILITY BENCHMARK ---")

for size in [1000, 10000, 100000, 1000000]:

    try:
        sample = sales.sample(
            n=size,
            replace=size > len(sales),
            random_state=42
        ).reset_index(drop=True)

        sample["sale_id"] = np.arange(1, size + 1)

        start = perf_counter()

        output, _ = integrate_datasets(
            customers, sample, products
        )

        elapsed = perf_counter() - start

        pd.testing.assert_frame_equal(
            sample.reset_index(drop=True),
            output[sample.columns].reset_index(drop=True),
            check_dtype=False
        )

        print(f"\nInput rows: {size:,}")
        print(f"Output rows: {len(output):,}")
        print(f"Processing time: {elapsed:.6f} seconds")
        print(f"Throughput: {size / elapsed:,.0f} rows/sec")
        print(f"Row preservation: {len(output)/size*100:.4f}%")
        print(
            f"Output memory: "
            f"{output.memory_usage(deep=True).sum()/1024**2:.2f} MB"
        )
        print("Transaction integrity: PASS")

        del sample, output

    except Exception as error:
        print(f"FAILED at {size:,} rows: {error}")

print("\nBENCHMARK COMPLETED")
