
from pathlib import Path
import json
import numpy as np
import pandas as pd

# Reproducible sample data
rng = np.random.default_rng(42)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

for folder in ["erp", "crm", "spreadsheets", "online_sales"]:
    (RAW / folder).mkdir(parents=True, exist_ok=True)

# 1. CRM: Customer information
n_customers = 500

customers = pd.DataFrame({
    "customer_id": range(1001, 1001 + n_customers),
    "customer_name": [
        f"Customer {i}" for i in range(1, n_customers + 1)
    ],
    "email": [
        f"customer{i}@example.com"
        for i in range(1, n_customers + 1)
    ],
    "region": rng.choice(
        ["North", "South", "East", "West"], n_customers
    ),
    "customer_segment": rng.choice(
        ["Consumer", "Corporate", "Small Business"],
        n_customers
    )
})

# Introduce data-quality issues
customers.loc[5, "email"] = None
customers.loc[10, "region"] = "north"
customers = pd.concat(
    [customers, customers.iloc[[0]]],
    ignore_index=True
)

customers.to_csv(
    RAW / "crm" / "crm_customers.csv", index=False
)

# 2. Spreadsheet: Product catalog
n_products = 100

products = pd.DataFrame({
    "product_id": range(2001, 2001 + n_products),
    "product_name": [
        f"Product {i}" for i in range(1, n_products + 1)
    ],
    "category": rng.choice(
        ["Electronics", "Furniture", "Office Supplies"],
        n_products
    ),
    "unit_cost": rng.integers(100, 5000, n_products),
    "selling_price": rng.integers(200, 7000, n_products)
})

products.to_excel(
    RAW / "spreadsheets" / "products.xlsx", index=False
)

# 3. ERP: Sales transactions
n_sales = 5000

sales = pd.DataFrame({
    "sale_id": range(50001, 50001 + n_sales),
    "order_date": pd.to_datetime(
        rng.choice(
            pd.date_range("2025-01-01", "2026-10-31"),
            n_sales
        )
    ),
    "customer_id": rng.integers(
        1001, 1001 + n_customers, n_sales
    ),
    "product_id": rng.integers(
        2001, 2001 + n_products, n_sales
    ),
    "quantity": rng.integers(1, 11, n_sales),
    "sales_channel": rng.choice(
        ["Retail Store", "Online", "Distributor"],
        n_sales
    )
})

# Calculate price using the product catalog
price_lookup = products.set_index("product_id")["selling_price"]
sales["unit_price"] = sales["product_id"].map(price_lookup)

sales["order_date"] = sales["order_date"].dt.strftime("%Y-%m-%d")

# Introduce selected data-quality issues
sales.loc[3, "quantity"] = None
sales.loc[8, "sales_channel"] = "online"

sales = pd.concat(
    [sales, sales.iloc[[0]]],
    ignore_index=True
)

sales.to_csv(
    RAW / "erp" / "erp_sales.csv", index=False
)

# 4. Online platform: Semi-structured JSON orders
online_sales = sales[
    sales["sales_channel"].str.lower() == "online"
].head(300).copy()

online_orders = []

for row in online_sales.to_dict(orient="records"):
    online_orders.append({
        "order_id": int(row["sale_id"]),
        "order_date": row["order_date"],
        "customer_id": int(row["customer_id"]),
        "product_id": int(row["product_id"]),
        "quantity": (
            None if pd.isna(row["quantity"])
            else int(row["quantity"])
        ),
        "unit_price": float(row["unit_price"]),
        "channel": "Online",
        "platform_details": {
            "platform": str(rng.choice(["Website", "Mobile App"])),
            "payment_status": str(
                rng.choice(["Paid", "Paid", "Pending"])
            )
        }
    })

with open(
    RAW / "online_sales" / "online_orders.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(online_orders, file, indent=2)

# 5. ERP: Inventory
inventory = pd.DataFrame({
    "product_id": products["product_id"],
    "stock_quantity": rng.integers(0, 201, n_products),
    "reorder_level": rng.integers(10, 51, n_products)
})

inventory.to_csv(
    RAW / "erp" / "inventory.csv", index=False
)

# 6. Spreadsheet: Monthly sales targets
months = pd.date_range(
    "2025-01-01", "2026-10-01", freq="MS"
)

targets = pd.DataFrame([
    {
        "target_month": month,
        "region": region,
        "target_amount": int(rng.integers(100000, 300001))
    }
    for month in months
    for region in ["North", "South", "East", "West"]
])

targets.to_excel(
    RAW / "spreadsheets" / "sales_targets.xlsx",
    index=False
)

print("\nDATASET GENERATION COMPLETE")
print("-" * 40)

for path in sorted(RAW.rglob("*")):
    if path.is_file():
        print(f"{path.relative_to(ROOT)}")

print("\nGenerated record counts:")
print(f"Customers: {len(customers)}")
print(f"Products: {len(products)}")
print(f"ERP sales: {len(sales)}")
print(f"Online JSON orders: {len(online_orders)}")
print(f"Inventory: {len(inventory)}")
print(f"Sales targets: {len(targets)}")
