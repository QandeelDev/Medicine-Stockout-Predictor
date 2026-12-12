
from pathlib import Path
import sqlite3
import math

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_demand_model.joblib"
DATABASE_PATH = BASE_DIR / "database" / "pharmacy.db"
OUTPUT_PATH = BASE_DIR / "outputs" / "next_day_predictions.csv"


def get_database_data():
    """Read live sales, deliveries and medicine details from SQLite."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError("Pharmacy database not found.")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        sales = pd.read_sql_query("""
            SELECT
                s.medicine_id,
                m.medicine_name,
                m.category,
                s.sale_date AS date,
                s.quantity_sold,
                s.unit_price
            FROM sales s
            JOIN medicines m
                ON s.medicine_id = m.medicine_id
            ORDER BY s.sale_date
        """, connection)

        deliveries = pd.read_sql_query("""
            SELECT
                medicine_id,
                delivery_date,
                quantity_received,
                lead_time_days,
                supplier_name
            FROM deliveries
            ORDER BY delivery_date
        """, connection)

        medicines = pd.read_sql_query("""
            SELECT
                medicine_id,
                medicine_name,
                category,
                unit_price,
                current_stock,
                stock_source
            FROM medicines
        """, connection)

    finally:
        connection.close()

    if sales.empty:
        raise ValueError("No sales records found in the database.")

    sales["date"] = pd.to_datetime(sales["date"])
    deliveries["delivery_date"] = pd.to_datetime(
        deliveries["delivery_date"]
    )

    return sales, deliveries, medicines


def prepare_next_day_features(sales, deliveries):
    """Prepare prediction features using live database records."""

    prediction_rows = []

    for medicine_id, group in sales.groupby("medicine_id"):

        group = group.sort_values("date").copy()

        # Combine multiple sales on the same date.
        daily_sales = (
            group.groupby("date")["quantity_sold"]
            .sum()
            .sort_index()
        )

        latest = group.iloc[-1]

        last_date = daily_sales.index.max()
        forecast_date = last_date + pd.Timedelta(days=1)

        # Create a continuous daily series.
        # Missing sales dates are treated as zero sales.
        history = daily_sales.asfreq("D", fill_value=0)

        def previous_sales(days):
            previous_date = forecast_date - pd.Timedelta(days=days)

            if previous_date in history.index:
                return history.loc[previous_date]

            return np.nan

        last_7 = history.tail(7)
        last_30 = history.tail(30)

        medicine_deliveries = deliveries[
            deliveries["medicine_id"] == medicine_id
        ]

        available_deliveries = medicine_deliveries[
            medicine_deliveries["delivery_date"] <= last_date
        ].sort_values("delivery_date")

        if available_deliveries.empty:
            quantity_received = np.nan
            lead_time_days = np.nan
            days_since_delivery = np.nan

        else:
            latest_delivery = available_deliveries.iloc[-1]

            quantity_received = latest_delivery["quantity_received"]
            lead_time_days = latest_delivery["lead_time_days"]

            days_since_delivery = (
                last_date - latest_delivery["delivery_date"]
            ).days

        prediction_rows.append({
            "medicine_id": medicine_id,
            "category": latest["category"],
            "unit_price": latest["unit_price"],
            "day_of_week": forecast_date.day_of_week,
            "month": forecast_date.month,
            "day_of_month": forecast_date.day,
            "lag_1": previous_sales(1),
            "lag_7": previous_sales(7),
            "lag_14": previous_sales(14),
            "lag_30": previous_sales(30),
            "rolling_mean_7": last_7.mean(),
            "rolling_mean_30": last_30.mean(),
            "quantity_received": quantity_received,
            "lead_time_days": lead_time_days,
            "days_since_last_delivery": days_since_delivery
        })

    return pd.DataFrame(prediction_rows)


def predict_next_day():
    """Generate next-day demand predictions using live SQLite data."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run src/train_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    sales, deliveries, medicines = get_database_data()

    features = prepare_next_day_features(sales, deliveries)

    predictions = np.maximum(
        model.predict(features),
        0
    )

    results = features[["medicine_id"]].copy()

    results["predicted_demand"] = np.ceil(
        predictions
    ).astype(int)

    results = results.merge(
        medicines[
            ["medicine_id", "medicine_name", "current_stock"]
        ],
        on="medicine_id",
        how="left"
    )

    latest_dates = (
        sales.groupby("medicine_id")["date"]
        .max()
        .reset_index(name="last_sales_date")
    )

    results = results.merge(
        latest_dates,
        on="medicine_id",
        how="left"
    )

    results["forecast_date"] = (
        results["last_sales_date"] + pd.Timedelta(days=1)
    )

    results["data_through"] = results["last_sales_date"]

    results = results[
        [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "predicted_demand",
            "current_stock"
        ]
    ]

    return results


if __name__ == "__main__":

    print("Loading trained model and live database data...")

    results = predict_next_day()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nLIVE DEMAND PREDICTIONS")
    print("=" * 65)
    print(results.to_string(index=False))

    print("\nTotal medicines predicted:", len(results))
    print("Predictions saved to:", OUTPUT_PATH)
