import gc
import sys
import platform
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from scripts.auto_integrate import integrate_datasets
from scripts.upload_integrator import integrate_uploaded_datasets

TRIALS = 10
WARMUPS = 2
SIZES = [1000, 10000, 100000, 1000000]

rng = np.random.default_rng(42)

customers = pd.DataFrame({
    "customer_id": np.arange(1, 501),
    "customer_segment": [
        f"Segment_{i % 5}" for i in range(500)
    ]
})

products = pd.DataFrame({
    "product_id": np.arange(1, 101),
    "selling_price": np.arange(1, 101) * 10
})

results = []
summary = []

print("=" * 75)
print("YUHU - REPRODUCIBLE PERFORMANCE BENCHMARK")
print("=" * 75)

print(f"Python: {platform.python_version()}")
print(f"Pandas: {pd.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Measured trials: {TRIALS}")
print(f"Warm-up runs: {WARMUPS}")


def validate(output, sales):

    assert len(output) == len(sales), (
        "Row preservation failed"
    )

    pd.testing.assert_frame_equal(
        output[sales.columns].reset_index(drop=True),
        sales.reset_index(drop=True),
        check_dtype=False
    )

    expected_price = sales["product_id"] * 10

    expected_segment = (
        (sales["customer_id"] - 1) % 5
    ).map(lambda x: f"Segment_{x}")

    price_accuracy = (
        output["selling_price"].to_numpy()
        == expected_price.to_numpy()
    ).mean() * 100

    segment_accuracy = (
        output["customer_segment"].to_numpy()
        == expected_segment.to_numpy()
    ).mean() * 100

    original_revenue = (
        sales["quantity"] * sales["unit_price"]
    ).sum()

    integrated_revenue = (
        output["quantity"] * output["unit_price"]
    ).sum()

    revenue_difference = abs(
        original_revenue - integrated_revenue
    )

    assert price_accuracy == 100
    assert segment_accuracy == 100
    assert revenue_difference == 0

    return {
        "Row_Preservation": 100.0,
        "Price_Accuracy": price_accuracy,
        "Segment_Accuracy": segment_accuracy,
        "Revenue_Difference": revenue_difference
    }


for size in SIZES:

    sales = pd.DataFrame({
        "sale_id": np.arange(1, size + 1),
        "customer_id": rng.integers(1, 501, size),
        "product_id": rng.integers(1, 101, size),
        "quantity": rng.integers(1, 20, size),
        "unit_price": rng.integers(100, 10000, size)
    })

    engines = {
        "Fixed": lambda: integrate_datasets(
            customers, sales, products
        )[0],

        "Dynamic": lambda: integrate_uploaded_datasets({
            "sales": sales,
            "customers": customers,
            "products": products
        })[0]
    }

    for engine, execute in engines.items():

        print(f"\n--- {engine}: {size:,} rows ---")

        for _ in range(WARMUPS):
            output = execute()
            validate(output, sales)
            del output

        timings = []

        for trial in range(1, TRIALS + 1):

            gc.collect()

            start = perf_counter()
            output = execute()
            elapsed = perf_counter() - start

            quality = validate(output, sales)

            timings.append(elapsed)

            results.append({
                "Engine": engine,
                "Rows": size,
                "Trial": trial,
                "Latency_seconds": elapsed,
                "Throughput": size / elapsed,
                **quality
            })

            print(
                f"Trial {trial:02d}: "
                f"{elapsed:.6f} sec | "
                f"{size/elapsed:,.0f} rows/sec | PASS"
            )

            del output

        median = float(np.median(timings))
        p95 = float(np.percentile(timings, 95))

        record = {
            "Engine": engine,
            "Rows": size,
            "Trials": TRIALS,
            "Mean_seconds": float(np.mean(timings)),
            "Median_seconds": median,
            "P95_seconds": p95,
            "Min_seconds": min(timings),
            "Max_seconds": max(timings),
            "StdDev_seconds": float(
                np.std(timings, ddof=1)
            ),
            "Median_throughput": size / median,
            "Correctness": "PASS"
        }

        summary.append(record)

        print(f"Mean latency: {record['Mean_seconds']:.6f} sec")
        print(f"Median latency: {median:.6f} sec")
        print(f"P95 latency: {p95:.6f} sec")
        print(f"Minimum: {min(timings):.6f} sec")
        print(f"Maximum: {max(timings):.6f} sec")
        print(f"Standard deviation: {record['StdDev_seconds']:.6f}")
        print(f"Median throughput: {size/median:,.0f} rows/sec")

    del sales
    gc.collect()


raw = pd.DataFrame(results)
report = pd.DataFrame(summary)

raw.to_csv(
    "benchmarks/repeated_performance_trials.csv",
    index=False
)

report.to_csv(
    "benchmarks/repeated_performance_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL PERFORMANCE SUMMARY")
print("=" * 75)

print(report.to_string(index=False))

print("\n--- CORRECTNESS SUMMARY ---")
print(f"Measured trials: {len(raw)}")
print(f"Total transaction rows processed: {raw['Rows'].sum():,}")
print(f"Row preservation: {raw['Row_Preservation'].min():.4f}%")
print(f"Price mapping accuracy: {raw['Price_Accuracy'].min():.4f}%")
print(f"Segment mapping accuracy: {raw['Segment_Accuracy'].min():.4f}%")
print(f"Maximum revenue discrepancy: {raw['Revenue_Difference'].max()}")

print("\nBENCHMARK COMPLETED")
