from pathlib import Path
import pandas as pd

print("=" * 100)
print("YUHU - DATASET PROFILING REPORT")
print("=" * 100)

for folder in ["raw", "processed", "integrated"]:
    print(f"\n--- {folder.upper()} DATASETS ---")

    total_rows = 0
    total_files = 0

    for path in sorted(Path(f"data/{folder}").rglob("*")):

        if not path.is_file():
            continue

        try:
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path)

            elif path.suffix.lower() == ".xlsx":
                df = pd.read_excel(path)

            elif path.suffix.lower() == ".json":
                df = pd.read_json(path)

            else:
                continue

            rows, cols = df.shape
            missing = int(df.isna().sum().sum())
            duplicates = int(df.duplicated().sum())
            cells = rows * cols

            completeness = (
                (1 - missing / cells) * 100
                if cells else 0
            )

            total_rows += rows
            total_files += 1

            print(f"\nFile: {path.name}")
            print(f"Records: {rows:,}")
            print(f"Columns: {cols}")
            print(f"Missing cells: {missing:,}")
            print(f"Duplicate rows: {duplicates:,}")
            print(f"Completeness: {completeness:.4f}%")
            print(f"Columns: {list(df.columns)}")

        except Exception as e:
            print(f"ERROR: {path.name}: {e}")

    print(f"\nTotal files successfully read: {total_files}")
    print(f"Total rows across files: {total_rows:,}")

print("\n" + "=" * 100)
print("PROFILING COMPLETED")
print("=" * 100)
