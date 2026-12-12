import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.upload_integrator import integrate_uploaded_datasets

results = []

def frame(**columns):
    return pd.DataFrame(columns)

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def run_test(name, test):
    start = perf_counter()

    try:
        test()
        status = "PASS"
        details = "All assertions satisfied"

    except Exception as error:
        status = "FAIL"
        details = str(error)

    elapsed = perf_counter() - start

    results.append({
        "Test": name,
        "Result": status,
        "Time_ms": round(elapsed * 1000, 3),
        "Details": details
    })

    print(f"{status}: {name} ({elapsed*1000:.2f} ms)")

    if status == "FAIL":
        print(f"  Reason: {details}")


def verify_base(base, output):
    check(
        len(base) == len(output),
        "Base row count changed"
    )

    pd.testing.assert_frame_equal(
        base.reset_index(drop=True),
        output[base.columns].reset_index(drop=True),
        check_dtype=False
    )


def test_01():
    sales = frame(
        sale_id=[1,2,3,4],
        customer_id=[1,1,2,3]
    )

    customers = frame(
        customer_id=[1,2,3],
        customer_name=["A","B","C"]
    )

    out, report, rel = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["customer_name"].tolist() == ["A","A","B","C"],
        "Incorrect customer mapping"
    )


def test_02():
    sales = frame(
        sale_id=[1,2,3,4],
        customer_id=[1,1,2,3],
        product_id=[10,20,10,20]
    )

    customers = frame(
        customer_id=[1,2,3],
        customer_name=["A","B","C"]
    )

    products = frame(
        product_id=[10,20],
        price=[100,200]
    )

    out, report, rel = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers,
        "products": products
    })

    verify_base(sales, out)

    check(
        out["customer_name"].tolist() == ["A","A","B","C"],
        "Incorrect customer mapping"
    )

    check(
        out["price"].tolist() == [100,200,100,200],
        "Incorrect product mapping"
    )


def test_03():
    sales = frame(
        customer_id=[1,1,2,3]
    )

    customers = frame(
        customer_id=["1","2","3"],
        segment=["Retail","Corporate","Retail"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["segment"].tolist() ==
        ["Retail","Retail","Corporate","Retail"],
        "Data type normalization failed"
    )


def test_04():
    sales = frame(
        customer_id=[1,1,2,3]
    )

    customers = frame(
        CustomerID=[1,2,3],
        name=["A","B","C"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["name"].tolist() == ["A","A","B","C"],
        "Column normalization failed"
    )


def test_05():
    sales = frame(
        customer_id=[" A ","A"," B ","C"]
    )

    customers = frame(
        customer_id=["A","B","C"],
        name=["Alpha","Beta","Gamma"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["name"].tolist() ==
        ["Alpha","Alpha","Beta","Gamma"],
        "Whitespace normalization failed"
    )


def test_06():
    sales = frame(
        customer_id=[1,1,2,3,4]
    )

    customers = frame(
        customer_id=[1,2,2,3],
        name=["A","B","C","D"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        "name" not in out.columns,
        "Unsafe duplicate-key join accepted"
    )


def test_07():
    sales = frame(
        sale_id=[1,2,3,4]
    )

    products = frame(
        product_id=[1,2,3],
        price=[100,200,300]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "products": products
    })

    verify_base(sales, out)

    check(
        "price" not in out.columns,
        "Unrelated dataset integrated"
    )


def test_08():
    sales = frame(
        customer_id=[1,2,3,4,5]
    )

    customers = frame(
        customer_id=[1,2,3],
        name=["A","B","C"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["name"].iloc[:3].tolist() == ["A","B","C"],
        "Incorrect matched values"
    )

    check(
        out["name"].isna().sum() == 2,
        "Incorrect unmatched row handling"
    )


def test_09():
    sales = frame(
        customer_id=["1",None,"2","3"]
    )

    customers = frame(
        customer_id=["1","2",None],
        name=["A","B","INVALID"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        pd.isna(out.loc[1,"name"]),
        "Null key incorrectly matched"
    )

    check(
        out.loc[0,"name"] == "A" and
        out.loc[2,"name"] == "B",
        "Valid keys incorrectly mapped"
    )


def test_10():
    sales = frame(
        customer_id=[1,1,2,3],
        region=["N","N","S","E"]
    )

    customers = frame(
        customer_id=[1,2,3],
        region=["N","S","E"],
        name=["A","B","C"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        "name" in out.columns,
        "Customer dataset not integrated"
    )

    check(
        not any(
            str(c).startswith("region_")
            for c in out.columns
        ),
        "Redundant region column retained"
    )


def test_11():
    sales = frame(
        customer_id=[1,1,2,3],
        region=["N","N","S","E"]
    )

    customers = frame(
        customer_id=[1,2,3],
        region=["W","S","E"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    conflicts = [
        c for c in out.columns
        if str(c).startswith("region_")
    ]

    check(
        len(conflicts) == 1,
        "Conflicting attribute not preserved"
    )

    check(
        out[conflicts[0]].tolist() == ["W","W","S","E"],
        "Conflicting values incorrectly mapped"
    )


def test_12():
    sales = frame(
        sale_id=[1,2,3,4,5],
        customer_id=[1,1,2,3,3]
    )

    customers = frame(
        customer_id=[1,2,3],
        region_id=[10,20,10]
    )

    regions = frame(
        region_id=[10,20],
        region_name=["North","South"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers,
        "regions": regions
    })

    verify_base(sales, out)

    check(
        out["region_name"].tolist() ==
        ["North","North","South","North","North"],
        "Chained integration failed"
    )


def test_13():
    sales = frame(
        sale_id=[1,2,3,4],
        quantity=[1,2,3,4]
    )

    unrelated = frame(
        quantity=[1,2,3],
        unrelated_value=["X","Y","Z"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "unrelated": unrelated
    })

    verify_base(sales, out)

    check(
        "unrelated_value" not in out.columns,
        "Measure column incorrectly used as join key"
    )


def test_14():
    sales = frame(
        customer_id=["1",None,None,"2","3"]
    )

    customers = frame(
        customer_id=["1","2","3"],
        name=["A","B","C"]
    )

    out, _, _ = integrate_uploaded_datasets({
        "sales": sales,
        "customers": customers
    })

    verify_base(sales, out)

    check(
        out["name"].isna().sum() == 2,
        "Multiple null foreign keys handled incorrectly"
    )

    check(
        out["name"].dropna().tolist() == ["A","B","C"],
        "Valid records incorrectly mapped"
    )


def test_15():
    try:
        integrate_uploaded_datasets({})
    except ValueError:
        return

    raise AssertionError("Empty input was not rejected")


print("=" * 80)
print("YUHU - DYNAMIC INTEGRATION BENCHMARK")
print("=" * 80)

tests = [
    ("T01 Standard join", test_01),
    ("T02 Three-table integration", test_02),
    ("T03 Mixed key data types", test_03),
    ("T04 Column name normalization", test_04),
    ("T05 Whitespace normalization", test_05),
    ("T06 Duplicate dimension keys", test_06),
    ("T07 Unrelated datasets", test_07),
    ("T08 Partial key coverage", test_08),
    ("T09 Null foreign keys", test_09),
    ("T10 Redundant attributes", test_10),
    ("T11 Conflicting attributes", test_11),
    ("T12 Chained relationships", test_12),
    ("T13 Misleading shared attributes", test_13),
    ("T14 Multiple null foreign keys", test_14),
    ("T15 Empty input", test_15)
]

for name, test in tests:
    run_test(name, test)

df = pd.DataFrame(results)

passed = int((df["Result"] == "PASS").sum())

print("\n--- FUNCTIONAL TEST SUMMARY ---")
print(f"Total tests: {len(df)}")
print(f"Passed: {passed}")
print(f"Failed: {len(df)-passed}")
print(f"Pass rate: {passed/len(df)*100:.2f}%")

print("\n--- FAILED TESTS ---")
print(
    df[df["Result"] == "FAIL"].to_string(index=False)
)

df.to_csv(
    "benchmarks/dynamic_functional_results.csv",
    index=False
)

print("\n--- DYNAMIC INTEGRATION SCALABILITY ---")

performance = []

for size in [1000,10000,100000,1000000]:

    try:
        rng = np.random.default_rng(42)

        customers = frame(
            customer_id=np.arange(1,501),
            customer_segment=[
                f"Segment_{i%5}" for i in range(500)
            ]
        )

        products = frame(
            product_id=np.arange(1,101),
            unit_price=np.arange(1,101)*10
        )

        sales = frame(
            sale_id=np.arange(1,size+1),
            customer_id=rng.integers(1,501,size=size),
            product_id=rng.integers(1,101,size=size),
            quantity=rng.integers(1,10,size=size)
        )

        start = perf_counter()

        out, report, rel = integrate_uploaded_datasets({
            "sales": sales,
            "customers": customers,
            "products": products
        })

        elapsed = perf_counter()-start

        verify_base(sales, out)

        expected_price = sales["product_id"] * 10

        expected_segment = (
            (sales["customer_id"]-1)%5
        ).map(lambda x: f"Segment_{x}")

        price_correct = (
            out["unit_price"].eq(expected_price).fillna(False)
        ).mean()*100

        segment_correct = (
            out["customer_segment"]
            .eq(expected_segment)
            .fillna(False)
        ).mean()*100

        accuracy = (
            price_correct + segment_correct
        )/2

        completeness = (
            1-out.isna().sum().sum()/out.size
        )*100

        print(f"\nInput rows: {size:,}")
        print(f"Output rows: {len(out):,}")
        print(f"Processing time: {elapsed:.6f} sec")
        print(f"Throughput: {size/elapsed:,.0f} rows/sec")
        print(f"Row preservation: {len(out)/size*100:.2f}%")
        print(f"Price mapping accuracy: {price_correct:.4f}%")
        print(f"Segment mapping accuracy: {segment_correct:.4f}%")
        print(f"Attribute mapping accuracy: {accuracy:.4f}%")
        print(f"Data completeness: {completeness:.4f}%")
        print(f"Duplicate rows: {out.duplicated().sum()}")
        print("Transaction integrity: PASS")

        performance.append({
            "Input_rows": size,
            "Output_rows": len(out),
            "Time_seconds": elapsed,
            "Throughput": size/elapsed,
            "Mapping_accuracy": accuracy,
            "Completeness": completeness,
            "Status": "PASS" if accuracy == 100 else "FAIL"
        })

        del sales, out

    except Exception as error:
        print(f"FAILED at {size:,} rows: {error}")

        performance.append({
            "Input_rows": size,
            "Status": "FAIL",
            "Error": str(error)
        })

pd.DataFrame(performance).to_csv(
    "benchmarks/dynamic_performance_results.csv",
    index=False
)

print("\nBENCHMARK COMPLETED")
