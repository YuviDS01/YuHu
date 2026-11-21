import pandas as pd
from pathlib import Path

# Project paths
DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/integrated")
REPORT_DIR = Path("reports")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(name):
    """Load a processed CSV dataset."""
    file_path = DATA_DIR / f"{name}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path)


def validate_primary_key(df, column, dataset_name):
    """Ensure a dimension-table key exists and is unique."""
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' is missing from {dataset_name}."
        )

    if df[column].isna().any():
        raise ValueError(
            f"{dataset_name}.{column} contains null values."
        )

    if df[column].duplicated().any():
        raise ValueError(
            f"{dataset_name}.{column} contains duplicate values."
        )


def integrate_datasets(customers, sales, products):
    """
    Integrate sales with customer and product information.

    Returns:
        integrated: Integrated DataFrame
        report: Integration summary DataFrame
    """

    customers = customers.copy()
    sales = sales.copy()
    products = products.copy()

    # Validate dimension-table keys
    validate_primary_key(
        customers, "customer_id", "customers"
    )
    validate_primary_key(
        products, "product_id", "products"
    )

    # Validate required transaction columns
    for column in ["customer_id", "product_id"]:
        if column not in sales.columns:
            raise ValueError(
                f"Required column '{column}' is missing from sales."
            )

    original_rows = len(sales)

    # Check matching keys before integration
    customer_keys = set(
        customers["customer_id"].dropna().astype(str).str.strip()
    )
    product_keys = set(
        products["product_id"].dropna().astype(str).str.strip()
    )

    sales_customer_keys = (
        sales["customer_id"].astype("string").str.strip()
    )
    sales_product_keys = (
        sales["product_id"].astype("string").str.strip()
    )

    unmatched_customers = int(
        (
            sales_customer_keys.notna()
            & ~sales_customer_keys.isin(customer_keys)
        ).sum()
    )

    unmatched_products = int(
        (
            sales_product_keys.notna()
            & ~sales_product_keys.isin(product_keys)
        ).sum()
    )

    # Rename overlapping descriptive columns
    customers = customers.rename(
        columns={
            col: f"customer_{col}"
            for col in customers.columns
            if col != "customer_id" and col in sales.columns
        }
    )

    products = products.rename(
        columns={
            col: f"product_{col}"
            for col in products.columns
            if col != "product_id" and col in sales.columns
        }
    )

    # Join customer details to sales
    integrated = sales.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator="_customer_merge"
    )

    customer_matched_rows = int(
        (integrated["_customer_merge"] == "both").sum()
    )

    integrated = integrated.drop(columns="_customer_merge")

    # Join product details to sales
    integrated = integrated.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one",
        indicator="_product_merge"
    )

    product_matched_rows = int(
        (integrated["_product_merge"] == "both").sum()
    )

    integrated = integrated.drop(columns="_product_merge")

    # Verify row count
    if len(integrated) != original_rows:
        raise ValueError(
            "Integration changed the sales row count. "
            "Check the join keys before proceeding."
        )

    # Generate report
    report = pd.DataFrame([{
        "Customers Rows": len(customers),
        "Sales Rows": original_rows,
        "Products Rows": len(products),
        "Integrated Rows": len(integrated),
        "Integrated Columns": len(integrated.columns),
        "Matched Customer Rows": customer_matched_rows,
        "Unmatched Customer Rows": unmatched_customers,
        "Matched Product Rows": product_matched_rows,
        "Unmatched Product Rows": unmatched_products,
        "Row Count Preserved": len(integrated) == original_rows
    }])

    return integrated, report


def main():
    """Run integration using the project's processed datasets."""
    try:
        print("Loading datasets...")

        customers = load_dataset("customers_clean")
        sales = load_dataset("sales_clean")
        products = load_dataset("products_clean")

        print(f"Customers: {len(customers)} rows")
        print(f"Sales: {len(sales)} rows")
        print(f"Products: {len(products)} rows")

        integrated, report = integrate_datasets(
            customers, sales, products
        )

        # Save integrated dataset
        output_file = OUTPUT_DIR / "integrated_sales.csv"
        integrated.to_csv(output_file, index=False)

        # Save integration report
        report_file = REPORT_DIR / "integration_report.csv"
        report.to_csv(report_file, index=False)

        print("\nINTEGRATION COMPLETED")
        print("=" * 50)
        print(report.to_string(index=False))

        print(f"\nIntegrated dataset: {output_file}")
        print(f"Integration report: {report_file}")

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"\nIntegration failed: {error}")


if __name__ == "__main__":
    main()