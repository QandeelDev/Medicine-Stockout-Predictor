
from pathlib import Path
import sqlite3

import pandas as pd


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_PATH = BASE_DIR / "database" / "pharmacy.db"
PREDICTION_FILE = BASE_DIR / "outputs" / "next_day_predictions.csv"
REPORT_FILE = BASE_DIR / "outputs" / "stockout_risk_report.csv"


# ==================================================
# DATABASE FUNCTIONS
# ==================================================

def get_live_inventory_data():
    """Load current inventory and latest delivery data from SQLite."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError("Pharmacy database not found.")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        inventory = pd.read_sql_query("""
            SELECT
                medicine_id,
                medicine_name,
                current_stock,
                stock_source
            FROM medicines
        """, connection)

        deliveries = pd.read_sql_query("""
            SELECT
                medicine_id,
                delivery_date,
                supplier_name,
                lead_time_days
            FROM deliveries
            ORDER BY delivery_date DESC, delivery_id DESC
        """, connection)

    finally:
        connection.close()

    if inventory.empty:
        raise ValueError("No medicine inventory found in database.")

    if deliveries.empty:
        raise ValueError("No delivery records found in database.")

    deliveries["delivery_date"] = pd.to_datetime(
        deliveries["delivery_date"]
    )

    # Select the most recent delivery for each medicine.
    latest_deliveries = (
        deliveries
        .drop_duplicates(
            subset=["medicine_id"],
            keep="first"
        )
        .copy()
    )

    return inventory, latest_deliveries


# ==================================================
# STOCK-OUT RISK CALCULATION
# ==================================================

def generate_stockout_report():
    """Generate stock-out risk report using live database inventory."""

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            "Prediction file not found. "
            "Run python src/prediction.py first."
        )

    predictions = pd.read_csv(PREDICTION_FILE)

    if predictions.empty:
        raise ValueError("No predictions available.")

    inventory, deliveries = get_live_inventory_data()

    # Remove stock from prediction CSV.
    # SQLite is the authoritative source of current stock.
    predictions = predictions.drop(
        columns=["current_stock"],
        errors="ignore"
    )

    # Combine predictions with live inventory.
    report = predictions.merge(
        inventory,
        on=["medicine_id", "medicine_name"],
        how="left"
    )

    # Add latest delivery information.
    report = report.merge(
        deliveries[
            [
                "medicine_id",
                "delivery_date",
                "supplier_name",
                "lead_time_days"
            ]
        ],
        on="medicine_id",
        how="left"
    )

    # Validate required information.
    if report["current_stock"].isna().any():
        missing = report.loc[
            report["current_stock"].isna(),
            "medicine_name"
        ].tolist()

        raise ValueError(
            f"Missing inventory for: {missing}"
        )

    if report["lead_time_days"].isna().any():
        missing = report.loc[
            report["lead_time_days"].isna(),
            "medicine_name"
        ].tolist()

        raise ValueError(
            f"Missing delivery information for: {missing}"
        )

    # Convert numerical columns.
    report["current_stock"] = report["current_stock"].astype(int)
    report["predicted_demand"] = report["predicted_demand"].astype(int)
    report["lead_time_days"] = report["lead_time_days"].astype(int)

    if (report["current_stock"] < 0).any():
        raise ValueError("Negative inventory stock found.")

    if (report["lead_time_days"] < 1).any():
        raise ValueError("Invalid supplier lead time found.")

    # ==================================================
    # DEMAND AND REORDER CALCULATIONS
    # ==================================================

    # Estimated demand during supplier lead time.
    report["expected_lead_time_demand"] = (
        report["predicted_demand"] * report["lead_time_days"]
    )

    # Two additional days of demand as safety stock.
    report["safety_stock"] = (
        report["predicted_demand"] * 2
    )

    # Total stock required.
    report["required_stock"] = (
        report["expected_lead_time_demand"]
        + report["safety_stock"]
    )

    # Estimated shortage.
    report["shortage_quantity"] = (
        report["required_stock"] - report["current_stock"]
    ).clip(lower=0)

    report["reorder_quantity"] = (
        report["shortage_quantity"]
    )

    # ==================================================
    # RISK CLASSIFICATION
    # ==================================================

    def classify_risk(row):

        if row["current_stock"] <= row["expected_lead_time_demand"]:
            return "HIGH RISK"

        elif row["current_stock"] <= row["required_stock"]:
            return "MEDIUM RISK"

        else:
            return "LOW RISK"

    report["stockout_risk"] = report.apply(
        classify_risk,
        axis=1
    )

    # ==================================================
    # DATA SOURCE INFORMATION
    # ==================================================

    stock_source_notes = {
        "SIMULATED_INITIAL_STOCK":
            "Simulated opening stock; live updates applied",

        "USER_UPDATED":
            "Manually updated inventory",

        "SALES_UPDATED":
            "Updated after recorded sales",

        "DELIVERY_UPDATED":
            "Updated after recorded delivery"
    }

    report["inventory_note"] = (
        report["stock_source"]
        .map(stock_source_notes)
        .fillna("Inventory source recorded in database")
    )

    report["forecast_freshness"] = (
        "Sales data through "
        + report["data_through"].astype(str)
    )

    # ==================================================
    # FINAL REPORT
    # ==================================================

    report = report[
        [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "forecast_freshness",
            "predicted_demand",
            "supplier_name",
            "lead_time_days",
            "current_stock",
            "expected_lead_time_demand",
            "safety_stock",
            "required_stock",
            "shortage_quantity",
            "reorder_quantity",
            "stockout_risk",
            "inventory_note"
        ]
    ]

    # Save CSV report.
    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    # ==================================================
    # SAVE PREDICTIONS IN SQLITE
    # ==================================================

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.executemany("""
            INSERT INTO predictions (
                medicine_id,
                forecast_date,
                predicted_demand,
                stockout_risk,
                reorder_quantity
            )
            VALUES (?, ?, ?, ?, ?)
        """, report[
            [
                "medicine_id",
                "forecast_date",
                "predicted_demand",
                "stockout_risk",
                "reorder_quantity"
            ]
        ].itertuples(index=False, name=None))

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    print("\nMEDICINE STOCK-OUT RISK REPORT")
    print("=" * 75)

    print(report.to_string(index=False))

    print("\nRISK SUMMARY")
    print("-" * 40)

    print(
        report["stockout_risk"].value_counts()
    )

    print("\nTOTAL MEDICINES:", len(report))

    print("\nREPORT SAVED:", REPORT_FILE)

    print("Prediction records saved in SQLite.")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("Generating live stock-out risk report...")

    generate_stockout_report()
