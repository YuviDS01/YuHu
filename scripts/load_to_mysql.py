from pathlib import Path
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy import create_engine, URL

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

load_dotenv(ROOT / ".env")

user = os.getenv("DB_USER", "root")
password = os.getenv("DB_PASSWORD")
host = os.getenv("DB_HOST", "localhost")
port = os.getenv("DB_PORT", "3306")
database = "business_intelligence"

if not password:
    raise ValueError("Set DB_PASSWORD in your .env file.")

connection_url = URL.create(
    drivername="mysql+pymysql",
    username=user,
    password=password,
    host=host,
    port=int(port),
    database=database
)

engine = create_engine(connection_url)

# Load parent tables before dependent tables
files = {
    "customers": "customers_clean.csv",
    "products": "products_clean.csv",
    "sales": "sales_clean.csv",
    "inventory": "inventory_clean.csv",
    "sales_targets": "sales_targets_clean.csv"
}

with engine.begin() as connection:
    # Replace existing data in dependency order.
    # Clear child tables before parent tables.
    for table in ["inventory", "sales", "sales_targets",
                  "customers", "products"]:
        connection.execute(text(f"DELETE FROM `{table}`"))

    # Load customers and products before sales and inventory.
    for table in ["customers", "products", "sales",
                  "inventory", "sales_targets"]:
        path = DATA / files[table]
        df = pd.read_csv(path)

        if table == "sales":
            df["order_date"] = pd.to_datetime(
                df["order_date"], errors="raise"
            ).dt.date

        if table == "sales_targets":
            df["target_month"] = pd.to_datetime(
                df["target_month"], errors="raise"
            ).dt.date

        df.to_sql(
            table,
            con=connection,
            if_exists="append",
            index=False,
            chunksize=500
        )

print("DATA LOADED SUCCESSFULLY")

with engine.connect() as connection:
    for table in files:
        count = connection.execute(
            text(f"SELECT COUNT(*) FROM `{table}`")
        ).scalar_one()
        print(f"{table}: {count} records")