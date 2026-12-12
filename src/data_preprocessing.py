
import pandas as pd
import numpy as np
from pathlib import Path

# File locations
SALES_PATH = Path("data/raw/sales_data.csv")
DELIVERY_PATH = Path("data/raw/delivery_data.csv")
OUTPUT_PATH = Path("data/processed/demand_features.csv")


def load_data():
    """Load sales and delivery datasets."""

    if not SALES_PATH.exists() or not DELIVERY_PATH.exists():
        raise FileNotFoundError("Required CSV files were not found.")

    sales = pd.read_csv(SALES_PATH)
    deliveries = pd.read_csv(DELIVERY_PATH)

    sales["date"] = pd.to_datetime(sales["date"])
    deliveries["delivery_date"] = pd.to_datetime(
        deliveries["delivery_date"]
    )

    return sales, deliveries


def create_features(sales, deliveries):
    """Create historical sales and delivery features."""

    sales = sales.sort_values(
        ["medicine_id", "date"]
    ).copy()

    # Calendar features
    sales["day_of_week"] = sales["date"].dt.dayofweek
    sales["month"] = sales["date"].dt.month
    sales["day_of_month"] = sales["date"].dt.day

    # Previous sales features
    grouped = sales.groupby("medicine_id")["quantity_sold"]

    sales["lag_1"] = grouped.shift(1)
    sales["lag_7"] = grouped.shift(7)
    sales["lag_14"] = grouped.shift(14)
    sales["lag_30"] = grouped.shift(30)

    # Rolling averages using only previous days
    sales["rolling_mean_7"] = (
        sales.groupby("medicine_id")["quantity_sold"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    sales["rolling_mean_30"] = (
        sales.groupby("medicine_id")["quantity_sold"]
        .transform(lambda x: x.shift(1).rolling(30).mean())
    )

    # Add most recent delivery information available
    delivery_features = []

    for medicine_id, medicine_sales in sales.groupby("medicine_id"):
        medicine_deliveries = deliveries[
            deliveries["medicine_id"] == medicine_id
        ].sort_values("delivery_date")

        medicine_sales = medicine_sales.sort_values("date")

        merged = pd.merge_asof(
            medicine_sales,
            medicine_deliveries[
                [
                    "delivery_date",
                    "quantity_received",
                    "lead_time_days"
                ]
            ],
            left_on="date",
            right_on="delivery_date",
            direction="backward"
        )

        merged["days_since_last_delivery"] = (
            merged["date"] - merged["delivery_date"]
        ).dt.days

        delivery_features.append(merged)

    result = pd.concat(delivery_features, ignore_index=True)

    # Remove rows without enough historical sales information
    result = result.dropna(
        subset=[
            "lag_1",
            "lag_7",
            "lag_14",
            "lag_30",
            "rolling_mean_7",
            "rolling_mean_30"
        ]
    ).copy()

    result = result.drop(columns=["delivery_date"])

    return result


def main():
    print("Loading datasets...")

    sales, deliveries = load_data()

    print("Sales records:", len(sales))
    print("Delivery records:", len(deliveries))

    print("\nCreating machine learning features...")

    processed = create_features(sales, deliveries)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    processed.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed successfully!")
    print("Processed dataset shape:", processed.shape)
    print("Saved to:", OUTPUT_PATH)

    print("\nFinal columns:")
    print(processed.columns.tolist())

    print("\nFirst five rows:")
    print(processed.head().to_string(index=False))

    print("\nMissing values:")
    print(processed.isnull().sum().to_string())


if __name__ == "__main__":
    main()
