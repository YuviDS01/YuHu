import ast
import io
import json
import warnings
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import xlwt

warnings.filterwarnings("ignore", category=UserWarning)

# Extract original application functions without launching Streamlit.

source = Path("app.py").read_text(encoding="utf-8-sig")
tree = ast.parse(source)

required = {
    "load_dataset",
    "detect_column_types"
}

functions = []

for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in required:
        node.decorator_list = []
        functions.append(node)

assert len(functions) == len(required)

module = ast.Module(body=functions, type_ignores=[])

namespace = {
    "pd": pd,
    "np": np,
    "io": io,
    "json": json
}

exec(
    compile(module, "app.py", "exec"),
    namespace
)

load_dataset = namespace["load_dataset"]
detect_column_types = namespace["detect_column_types"]

print("=" * 80)
print("YUHU - INGESTION AND SCHEMA BENCHMARK")
print("=" * 80)

print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")

base = pd.DataFrame({
    "sale_id": [1, 2, 3, 4, 5],
    "revenue": [100.5, 200.0, 300.5, 400.0, 500.0],
    "category": ["A", "B", "A", "C", "B"]
})

results = []

def run_ingestion(name, payload, filename, expected):

    start = perf_counter()

    loaded = False

    try:
        output = load_dataset(payload, filename)
        loaded = True

        pd.testing.assert_frame_equal(
            output.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False
        )

        status = "PASS"
        details = "All source values preserved"

    except Exception as error:
        status = "FAIL"
        details = str(error)

    elapsed = perf_counter() - start

    results.append({
        "Test": name,
        "Loaded": loaded,
        "Result": status,
        "Time_ms": elapsed * 1000,
        "Details": details
    })

    print(f"{status}: {name} ({elapsed*1000:.2f} ms)")

    if status == "FAIL":
        print(f"  Reason: {details}")


print("\n--- FILE INGESTION TESTS ---")

run_ingestion(
    "Standard CSV",
    base.to_csv(index=False).encode(),
    "sales.csv",
    base
)

run_ingestion(
    "Semicolon CSV",
    base.to_csv(index=False, sep=";").encode(),
    "sales.csv",
    base
)

run_ingestion(
    "Tab-separated CSV",
    base.to_csv(index=False, sep="\t").encode(),
    "sales.csv",
    base
)

run_ingestion(
    "Uppercase extension",
    base.to_csv(index=False).encode(),
    "sales.CSV",
    base
)

run_ingestion(
    "UTF-8 BOM CSV",
    base.to_csv(index=False).encode("utf-8-sig"),
    "sales.csv",
    base
)

xlsx_buffer = io.BytesIO()

base.to_excel(
    xlsx_buffer,
    index=False,
    engine="openpyxl"
)

run_ingestion(
    "Modern Excel XLSX",
    xlsx_buffer.getvalue(),
    "sales.xlsx",
    base
)

workbook = xlwt.Workbook()
sheet = workbook.add_sheet("Sales")

for j, col in enumerate(base.columns):
    sheet.write(0, j, col)

for i, row in enumerate(
    base.itertuples(index=False, name=None),
    start=1
):
    for j, value in enumerate(row):
        sheet.write(i, j, value)

xls_buffer = io.BytesIO()
workbook.save(xls_buffer)

run_ingestion(
    "Legacy Excel XLS",
    xls_buffer.getvalue(),
    "sales.xls",
    base
)

run_ingestion(
    "JSON records",
    base.to_json(orient="records").encode(),
    "sales.json",
    base
)

run_ingestion(
    "JSON dictionary of arrays",
    json.dumps(base.to_dict(orient="list")).encode(),
    "sales.json",
    base
)

run_ingestion(
    "JSON single record",
    json.dumps(
        base.iloc[0].to_dict()
    ).encode(),
    "sales.json",
    base.iloc[[0]]
)

nested = [
    {"id": 1, "customer": {"name": "Alice"}},
    {"id": 2, "customer": {"name": "Bob"}}
]

run_ingestion(
    "Nested JSON normalization",
    json.dumps(nested).encode(),
    "customers.json",
    pd.DataFrame({
        "id": [1, 2],
        "customer.name": ["Alice", "Bob"]
    })
)

missing = pd.DataFrame({
    "revenue": [100.0, np.nan, 300.0],
    "category": ["A", "B", "C"]
})

run_ingestion(
    "CSV missing value preservation",
    missing.to_csv(index=False).encode(),
    "missing.csv",
    missing
)

ingestion = pd.DataFrame(results)

loaded_count = int(ingestion["Loaded"].sum())
passed = int((ingestion["Result"] == "PASS").sum())

print("\n--- INGESTION SUMMARY ---")
print(f"Total valid file tests: {len(ingestion)}")
print(f"Files loaded without exception: {loaded_count}")
print(f"Load success rate: {loaded_count/len(ingestion)*100:.2f}%")
print(f"Fidelity tests passed: {passed}")
print(f"Fidelity pass rate: {passed/len(ingestion)*100:.2f}%")

ingestion.to_csv(
    "benchmarks/ingestion_results.csv",
    index=False
)

# -------------------------------------------------
# SCHEMA CLASSIFICATION
# -------------------------------------------------

print("\n--- SCHEMA CLASSIFICATION TESTS ---")

schema_cases = []

def add(name, values, expected, dtype=None):
    schema_cases.append(
        (name, pd.Series(values, dtype=dtype), expected)
    )

# Numerical columns

add("integer_id", [1,2,3,4], "numeric")
add("quantity", [10,20,30,40], "numeric")
add("revenue", [10.5,20.5,30.5,40.5], "numeric")
add("negative_profit", [-10,20,-30,40], "numeric")
add("zero_values", [0,0,0,0], "numeric")
add("numeric_missing", [1,None,3,4], "numeric")
add("percentage", [0.1,0.2,0.3,0.4], "numeric")
add("large_numbers", [10**9,20**9,30**9,40**9], "numeric")
add("nullable_integer", [1,None,3,4], "numeric", "Int64")
add("nullable_float", [1.5,None,3.5,4.5], "numeric", "Float64")

# Categorical columns

add("customer_name", ["A","B","C","D"], "categorical")
add("city", ["Delhi","Pune","Mumbai","Kolkata"], "categorical")
add("category", ["A","B","A","C"], "categorical")
add("boolean", [True,False,True,False], "categorical")
add("status", ["Paid","Pending","Paid","Failed"], "categorical")
add("product_code", ["P01","P02","P03","P04"], "categorical")
add("category_missing", ["A",None,"B","C"], "categorical")
add("native_category", ["A","B","A","C"], "categorical", "category")
add("invalid_dates", ["2026-99-99","abc","unknown","invalid"], "categorical")
add("postal_code", ["00123","00456","00789","00001"], "categorical")

# Native and text dates

dates = ["2026-01-01","2026-02-01","2026-03-01","2026-04-01"]

add("native_datetime", pd.to_datetime(dates), "date")
add("object_date", dates, "date", "object")
add("string_date", dates, "date", "string")
add("inferred_string_date", dates, "date")

add(
    "date_missing",
    ["2026-01-01",None,"2026-03-01","2026-04-01"],
    "date", "object"
)

add(
    "date_80_percent",
    ["2026-01-01","2026-02-01","2026-03-01","2026-04-01","bad"],
    "date", "object"
)

add(
    "date_below_threshold",
    ["2026-01-01","bad","unknown","invalid"],
    "categorical", "object"
)

add(
    "timestamp",
    pd.date_range("2026-01-01", periods=4, freq="h"),
    "date"
)

add(
    "timezone_datetime",
    pd.date_range("2026-01-01", periods=4, tz="UTC"),
    "date"
)

add(
    "text_timestamp",
    ["2026-01-01 10:00:00","2026-01-02 11:00:00",
     "2026-01-03 12:00:00","2026-01-04 13:00:00"],
    "date", "object"
)

# Semantic numeric inference

add("numeric_text", ["100","200","300","400"], "numeric")
add("decimal_text", ["1.5","2.5","3.5","4.5"], "numeric")
add("negative_numeric_text", ["-10","20","-30","40"], "numeric")
add("numeric_text_missing", ["10",None,"30","40"], "numeric")
add("numeric_object", ["10","20","30","40"], "numeric", "object")

# Additional business attributes

add("sales_channel", ["Online","Retail","Online","Retail"], "categorical")
add("payment_method", ["UPI","Cash","Card","UPI"], "categorical")
add("email", ["a@test.com","b@test.com","c@test.com","d@test.com"], "categorical")
add("order_value", [100,200,300,400], "numeric")
add("stock_level", [10,0,50,20], "numeric")

schema_results = []

for name, series, expected in schema_cases:

    df = series.to_frame(name)

    try:
        numeric, categorical, dates = detect_column_types(df)

        labels = []

        if name in numeric:
            labels.append("numeric")

        if name in categorical:
            labels.append("categorical")

        if name in dates:
            labels.append("date")

        predicted = (
            labels[0] if len(labels) == 1
            else "+".join(labels) if labels
            else "unclassified"
        )

    except Exception as error:
        predicted = f"ERROR: {error}"

    status = "PASS" if predicted == expected else "FAIL"

    schema_results.append({
        "Column": name,
        "Dtype": str(series.dtype),
        "Expected": expected,
        "Predicted": predicted,
        "Result": status
    })

schema = pd.DataFrame(schema_results)

print(schema.to_string(index=False))

correct = int((schema["Result"] == "PASS").sum())

print("\n--- SCHEMA SUMMARY ---")
print(f"Columns tested: {len(schema)}")
print(f"Correct: {correct}")
print(f"Incorrect: {len(schema)-correct}")
print(f"Overall accuracy: {correct/len(schema)*100:.2f}%")

for label in ["numeric","categorical","date"]:

    actual = schema["Expected"].eq(label)
    predicted = schema["Predicted"].eq(label)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())

    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0

    f1 = (
        2*precision*recall/(precision+recall)
        if precision+recall else 0
    )

    print(f"\n{label.upper()}")
    print(f"True positives: {tp}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall: {recall*100:.2f}%")
    print(f"F1-score: {f1:.4f}")

native = schema[
    ~schema["Column"].isin([
        "numeric_text",
        "decimal_text",
        "negative_numeric_text",
        "numeric_text_missing",
        "numeric_object"
    ])
]

print(
    "\nAccuracy excluding semantic numeric inference: "
    f"{native['Result'].eq('PASS').mean()*100:.2f}%"
)

schema.to_csv(
    "benchmarks/schema_results.csv",
    index=False
)

# -------------------------------------------------
# INVALID FILE HANDLING
# -------------------------------------------------

print("\n--- INVALID FILE HANDLING ---")

invalid_cases = [
    ("Empty CSV", b"", "empty.csv"),
    ("Malformed JSON", b"{invalid", "bad.json"),
    ("Scalar JSON", b"123", "scalar.json"),
    ("Corrupted Excel", b"not an excel file", "bad.xlsx"),
    ("Unsupported extension", b"hello", "file.txt")
]

rejected = 0

for name, payload, filename in invalid_cases:

    try:
        load_dataset(payload, filename)
        print(f"FAIL: {name} was accepted")

    except Exception as error:
        rejected += 1
        print(f"PASS: {name} rejected ({type(error).__name__})")

print(f"Invalid files rejected: {rejected}/{len(invalid_cases)}")
print(f"Rejection rate: {rejected/len(invalid_cases)*100:.2f}%")

# -------------------------------------------------
# PERFORMANCE
# -------------------------------------------------

print("\n--- FILE INGESTION PERFORMANCE ---")

performance = []

for size in [1000,10000,100000,1000000]:

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "sale_id": np.arange(1,size+1),
        "quantity": rng.integers(1,100,size),
        "revenue": rng.integers(100,100000,size),
        "category": rng.choice(["A","B","C","D"],size)
    })

    for fmt in ["csv","json"]:

        if fmt == "csv":
            payload = df.to_csv(index=False).encode()
        else:
            payload = df.to_json(orient="records").encode()

        try:
            start = perf_counter()

            output = load_dataset(
                payload,
                f"benchmark.{fmt}"
            )

            elapsed = perf_counter()-start

            pd.testing.assert_frame_equal(
                df,
                output,
                check_dtype=False
            )

            print(f"\nFormat: {fmt.upper()}")
            print(f"Input records: {size:,}")
            print(f"Output records: {len(output):,}")
            print(f"File size: {len(payload)/1024**2:.2f} MiB")
            print(f"Loading time: {elapsed:.6f} seconds")
            print(f"Throughput: {size/elapsed:,.0f} rows/sec")
            print("Data fidelity: PASS")

            performance.append({
                "Format": fmt,
                "Rows": size,
                "File_MiB": len(payload)/1024**2,
                "Time_seconds": elapsed,
                "Throughput": size/elapsed,
                "Status": "PASS"
            })

            del output

        except Exception as error:
            print(f"FAIL: {fmt} at {size:,} rows: {error}")

            performance.append({
                "Format": fmt,
                "Rows": size,
                "Status": "FAIL",
                "Error": str(error)
            })

        del payload

    del df

pd.DataFrame(performance).to_csv(
    "benchmarks/ingestion_performance.csv",
    index=False
)

print("\nBENCHMARK COMPLETED")


