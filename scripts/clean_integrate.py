from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

quality = []

def record_quality(source, metric, count):
    quality.append({
        "source": source,
        "metric": metric,
        "count": int(count)
    })

# 1. Clean CRM customers
customers = pd.read_csv(RAW / "crm" / "crm_customers.csv")
record_quality("customers", "duplicate rows", customers.duplicated().sum())
customers = customers.drop_duplicates(subset="customer_id")
customers["region"] = customers["region"].str.strip().str.title()
record_quality("customers", "missing emails", customers["email"].isna().sum())
customers.to_csv(OUT / "customers_clean.csv", index=False)

# 2. Clean product catalog
products = pd.read_excel(RAW / "spreadsheets" / "products.xlsx")
products = products.drop_duplicates(subset="product_id")
products["category"] = products["category"].str.strip().str.title()
products.to_csv(OUT / "products_clean.csv", index=False)

# 3. Clean ERP sales
sales = pd.read_csv(RAW / "erp" / "erp_sales.csv")
record_quality("sales", "duplicate sale IDs",
               sales.duplicated(subset="sale_id").sum())
sales = sales.drop_duplicates(subset="sale_id")

record_quality("sales", "missing quantities", sales["quantity"].isna().sum())
sales = sales.dropna(subset=["quantity", "order_date", "customer_id", "product_id"])

sales["order_date"] = pd.to_datetime(
    sales["order_date"], errors="coerce"
)
sales = sales.dropna(subset=["order_date"])

sales["quantity"] = sales["quantity"].astype(int)
sales["customer_id"] = sales["customer_id"].astype(int)
sales["product_id"] = sales["product_id"].astype(int)
sales["sales_channel"] = sales["sales_channel"].str.strip().str.title()

# Validate customer and product references
sales = sales[
    sales["customer_id"].isin(customers["customer_id"])
    & sales["product_id"].isin(products["product_id"])
]

sales["order_date"] = sales["order_date"].dt.strftime("%Y-%m-%d")
sales.to_csv(OUT / "sales_clean.csv", index=False)

# 4. Clean inventory
inventory = pd.read_csv(RAW / "erp" / "inventory.csv")
inventory = inventory.drop_duplicates(subset="product_id")
inventory = inventory[inventory["product_id"].isin(products["product_id"])]
inventory.to_csv(OUT / "inventory_clean.csv", index=False)

# 5. Clean monthly targets
targets = pd.read_excel(RAW / "spreadsheets" / "sales_targets.xlsx")
targets["region"] = targets["region"].str.strip().str.title()
targets["target_month"] = pd.to_datetime(
    targets["target_month"], errors="coerce"
)
targets = targets.dropna(subset=["target_month", "target_amount", "region"])
targets.to_csv(OUT / "sales_targets_clean.csv", index=False)

# 6. Read semi-structured online orders
with open(RAW / "online_sales" / "online_orders.json",
          encoding="utf-8") as file:
    orders = json.load(file)

online = pd.json_normalize(orders, sep="_")
online = online.drop_duplicates(subset="order_id")
online = online.rename(columns={
    "order_id": "sale_id",
    "platform_details_platform": "platform",
    "platform_details_payment_status": "payment_status"
})

# Keep only online order IDs that exist in cleaned ERP sales
online = online[online["sale_id"].isin(sales["sale_id"])]
online.to_csv(OUT / "online_orders_clean.csv", index=False)

# 7. Produce data-quality report
pd.DataFrame(quality).to_csv(
    OUT / "data_quality_report.csv", index=False
)

print("DATA CLEANING AND INTEGRATION COMPLETE")
print("-" * 45)

for file in sorted(OUT.glob("*.csv")):
    print(f"{file.name}: {len(pd.read_csv(file))} records")

print("\nQuality report saved to data/processed/data_quality_report.csv")