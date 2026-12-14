<div align="center">

<img src="assets/yuhu_logo.png" alt="YuHu logo" width="140">

# YuHu — Smart Business Intelligence

**Upload your business datasets. YuHu finds how they connect, joins them safely, and turns the result into an interactive analytics dashboard.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20engine-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white)

</div>

---

## Overview

Business data rarely lives in one place. Customers sit in a CRM export, sales in an ERP file, product costs in a spreadsheet, and web orders in JSON. Analysts spend much of their time working out which files relate to which, and then joining them without silently duplicating or losing rows.

**YuHu** automates that step. You drop in CSV, Excel, or JSON files; YuHu inspects every pair of datasets, scores candidate join keys, decides which joins are safe, merges the safe ones, and builds a business dashboard on top of the integrated table. It also works on a single file, where it profiles the data and generates insights without needing a predefined schema.

## Features

**Data ingestion**
- Upload multiple `.csv`, `.xlsx`, `.xls`, and `.json` files at once, and add more at any time from the sidebar.
- Delimiter fallback for CSVs, JSON normalisation for nested records, and caching so reloads stay fast.

**Automatic data integration**
- Detects candidate join keys between every pair of uploaded datasets, matching column names regardless of case, spaces, or punctuation (`Customer ID` and `customer_id` are treated as the same key).
- Classifies each relationship as one-to-one, one-to-many, many-to-one, or many-to-many, and reports match coverage, key uniqueness, and a confidence score.
- Flags each candidate as a *safe candidate* or *review required*, with the reason.
- Builds the integrated table by starting from the largest dataset and left-joining the best safe match at each step. Many-to-many joins are skipped, and pandas' `validate=` check guards against row multiplication.
- Produces an integration report showing what was joined, on which key, and what was skipped.

**Business analytics**
- Revenue and gross profit are calculated when `quantity`, `unit_price`, and `unit_cost` are available.
- Interactive filters (date range and categorical filters) that recalculate every KPI.
- KPI cards, revenue by sales channel, revenue share by product category, and revenue over time.
- Inventory view that lists low-stock products (stock at or below reorder level).
- Plain-language business insights: top product, best sales channel, strongest category, overall profit position, and inventory alerts.

**Single-dataset exploration (schema-free)**
- Automatic column-type detection (numeric, categorical, date), including dates stored as text.
- Statistical summary, missing values, duplicate rows, and IQR-based outlier candidates.
- Automatic charts, a correlation view, and a custom chart builder (bar, line, scatter, histogram, box plot).
- Searchable data explorer.

**Exports**
- Download the integrated dataset and the integration report as CSV.

## How it works

```mermaid
flowchart LR
    A[Upload CSV / Excel / JSON] --> B[Load & type detection]
    B --> C[Pairwise relationship detection]
    C --> D{Safe join?}
    D -- yes --> E[Left join on best key]
    D -- no --> F[Skip and report for review]
    E --> G[Integrated dataset + integration report]
    F --> G
    G --> H[KPIs, charts, inventory, insights]
    G --> I[CSV export]
```

The join-safety rules live in [`scripts/upload_integrator.py`](scripts/upload_integrator.py):

| Condition | Outcome |
|---|---|
| Right-side key is not unique | Not safe. The join could multiply rows. |
| At least 50% of the left keys match | Safe. |
| Right dataset is a ≥95% match subset of the left | Safe. |
| Otherwise | Review required. |

Confidence is `0.60 × best coverage + 0.20 × left uniqueness + 0.20 × right uniqueness`.

## Tech stack

| Layer | Tools |
|---|---|
| App / UI | Streamlit with custom CSS theme |
| Data processing | pandas, NumPy |
| Visualisation | Plotly (Express and Graph Objects) |
| Excel support | openpyxl |
| Database (optional) | MySQL via SQLAlchemy and PyMySQL, config via python-dotenv |

## Project structure

```
YuHu/
├── app.py                      # Streamlit application
├── app_backup.py               # Earlier version of the app
├── requirements.txt
├── assets/
│   └── yuhu_logo.png
├── scripts/
│   ├── upload_integrator.py    # Relationship detection + integration used by the app
│   ├── generate_datasets.py    # Builds reproducible sample ERP / CRM / spreadsheet / web data
│   ├── clean_integrate.py      # Cleans raw sources, writes data/processed + quality report
│   ├── auto_relationships.py   # Relationship detection across processed CSVs
│   ├── join_recommender.py     # Join recommendation report
│   ├── validate_relationships.py  # Relationship validation report
│   ├── auto_integrate.py       # Fixed-schema integration of processed data
│   └── load_to_mysql.py        # Loads processed data into MySQL
├── data/
│   ├── raw/                    # Sample sources: crm, erp, online_sales, spreadsheets
│   ├── processed/              # Cleaned datasets + data_quality_report.csv
│   └── integrated/             # integrated_sales.csv
├── reports/                    # Integration, join-recommendation, validation reports
└── benchmarks/                 # Correctness and performance benchmarks + results
```

## Getting started

### Prerequisites
- Python 3.13 (the version used for the included benchmark runs; other recent 3.x versions will likely work)
- MySQL is only needed for the optional database loader

### Installation

```bash
git clone https://github.com/YuviDS01/YuHu.git
cd YuHu

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (by default at `http://localhost:8501`). Upload two or more related files, for example the ones in `data/processed/`, then click **Run Automatic Integration** to build the dashboard.

> **Try it with the bundled sample data:** upload `customers_clean.csv`, `sales_clean.csv`, and `products_clean.csv` from `data/processed/`. YuHu detects `customer_id` and `product_id` as safe joins and produces a 4,999-row integrated table with 15 columns. Add `inventory_clean.csv` to enable the inventory view.

### What your data needs for the full dashboard

Single-file exploration works on any table. The business dashboard looks for these columns (case-sensitive names) and shows the sections it can support:

| Dashboard feature | Columns used |
|---|---|
| Revenue | `quantity`, `unit_price` |
| Gross profit | `quantity`, `unit_price`, `unit_cost` |
| Date filter and trend | `order_date` |
| Channel analysis | `sales_channel` |
| Category analysis | `category` |
| Inventory alerts | `stock_quantity`, `reorder_level` (and `product_name` for the list) |

## Batch pipeline (optional)

The `scripts/` folder also contains a command-line pipeline that works on the sample data. Run each step from the repository root, since the scripts use relative paths.

```bash
python scripts/generate_datasets.py      # 1. create sample raw data in data/raw/
python scripts/clean_integrate.py        # 2. clean it into data/processed/ (+ quality report)
python scripts/auto_relationships.py     # 3. detect relationships
python scripts/join_recommender.py       #    recommend joins   -> reports/
python scripts/validate_relationships.py #    validate joins    -> reports/
python scripts/auto_integrate.py         # 4. integrate          -> data/integrated/
python scripts/load_to_mysql.py          # 5. (optional) load into MySQL
```

The sample data is deliberately imperfect (a duplicate customer row, a missing email, a duplicate sale ID, a missing quantity) so the cleaning step and its quality report have something to find.

### MySQL loader

`load_to_mysql.py` reads credentials from a `.env` file in the project root:

```env
DB_USER=root
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=3306
```

It connects to a database named `business_intelligence` and loads `customers`, `products`, `sales`, `inventory`, and `sales_targets` in dependency order. The tables must already exist, as the script does not create them. `.env` is git-ignored.

## Benchmarks

The `benchmarks/` folder holds the test scripts and saved results used to check YuHu's behaviour. Run any of them from the repository root, for example:

```bash
python benchmarks/benchmark_relationships.py
python benchmarks/benchmark_performance.py
```

Results from the included runs (Python 3.13.5, pandas 3.1.0, NumPy 2.5.4):

| Benchmark | What it checks | Result |
|---|---|---|
| Relationship detection | 20 scenarios: join types, subsets, partial keys, whitespace, null keys, and look-alike columns | 16 / 20 passed (80%), F1 = 0.82 |
| Statistical insights | 26 tests: dimensions, missing values, duplicates, outliers, correlation, number formatting | 24 / 26 passed (92.3%) |
| Financial KPIs | 27 tests: revenue, profit, margin, filtering, stock | 23 / 27 passed (85.2%) |
| Dynamic integration | 15 scenarios: standard and three-table joins, mixed key types, name and whitespace normalisation, duplicate keys, chained relationships, empty input | 13 / 15 passed (misleading shared attributes and multiple null foreign keys failed) |
| Reproducible performance | 10 measured trials (after 2 warm-up runs) at 10K, 100K, and 1M rows, 80 trials in total | 100% row preservation, 100% price and segment mapping accuracy |

Integration time at 1,000,000 rows (mean of 10 trials): about **1.04 s** for the dynamic integrator used by the app (~0.96M rows/s) and about **0.28 s** for the fixed-schema pipeline.

## Known limitations

These come from YuHu's own benchmark results, and they are the first things to improve:

- **Key names must match.** Relationships are found by normalised column name, so `cust_id` ↔ `customer_id` is not detected.
- **Look-alike columns can be false positives.** Shared descriptive attributes, shared quantity values, and coincidental ID overlaps can be reported as relationships. They appear in the relationship table so they can be reviewed before trusting the integration.
- **Missing cost or price columns show as 0.00** in the KPI cards instead of "unknown".
- **Stock can be overstated** when inventory is joined onto a table with many rows per product, because each product's stock is repeated per sale row.
- **Multiple null foreign keys** in one table failed the dynamic integration benchmark.
- **Semicolon-delimited CSVs** failed the ingestion benchmark.
- The file-based pipeline in `scripts/` targets the bundled sample schema. The Streamlit app is the schema-flexible path.

## Roadmap

- Match join keys by value overlap, not only by column name
- Show "N/A" rather than zero for KPIs that cannot be computed
- Deduplicate inventory before aggregating stock
- Add a SQL schema file for the MySQL loader
- Automated test suite and CI

## Author

**Yuvraj Singh** — [@YuviDS01](https://github.com/YuviDS01)
