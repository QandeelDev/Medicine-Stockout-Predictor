
import pandas as pd
from pathlib import Path

# Project data paths
SALES_PATH = Path("data/raw/sales_data.csv")
DELIVERY_PATH = Path("data/raw/delivery_data.csv")


def audit_dataset(df, name):
    print(f"\n{'=' * 55}")
    print(f"{name} DATASET AUDIT")
    print("=" * 55)

    print("\nDataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())


def main():
    # Check whether files exist
    if not SALES_PATH.exists() or not DELIVERY_PATH.exists():
        print("ERROR: Dataset files not found.")
        print("Check that both CSV files are inside data/raw/")
        return

    # Load datasets
    sales = pd.read_csv(SALES_PATH)
    deliveries = pd.read_csv(DELIVERY_PATH)

    # Audit both datasets
    audit_dataset(sales, "SALES")
    audit_dataset(deliveries, "DELIVERY")

    # Convert date columns
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    deliveries["delivery_date"] = pd.to_datetime(
        deliveries["delivery_date"], errors="coerce"
    )

    print("\n" + "=" * 55)
    print("DATE AND MEDICINE ANALYSIS")
    print("=" * 55)

    print("\nSales date range:")
    print(sales["date"].min(), "to", sales["date"].max())

    print("\nDelivery date range:")
    print(
        deliveries["delivery_date"].min(),
        "to",
        deliveries["delivery_date"].max()
    )

    print("\nUnique medicines in sales:", sales["medicine_id"].nunique())
    print("Unique medicines in deliveries:", deliveries["medicine_id"].nunique())

    sales_ids = set(sales["medicine_id"].dropna().unique())
    delivery_ids = set(deliveries["medicine_id"].dropna().unique())

    print("\nMedicine IDs only in sales:", sorted(sales_ids - delivery_ids))
    print("Medicine IDs only in deliveries:", sorted(delivery_ids - sales_ids))

    print("\nSales records per medicine:")
    print(sales.groupby("medicine_id").size().to_string())

    print("\nDelivery records per medicine:")
    print(deliveries.groupby("medicine_id").size().to_string())

    # Check missing calendar dates per medicine
    print("\nMissing calendar dates per medicine:")
    for medicine_id, group in sales.groupby("medicine_id"):
        dates = group["date"].dropna()
        if dates.empty:
            continue

        expected_days = pd.date_range(dates.min(), dates.max(), freq="D")
        missing_days = len(expected_days.difference(dates))

        print(f"{medicine_id}: {missing_days} missing dates")

    print("\nAudit completed. Original CSV files were not modified.")


if __name__ == "__main__":
    main()
