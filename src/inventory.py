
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
        raise ValueError("No medicine inventory found.")

    if deliveries.empty:
        raise ValueError("No delivery records found.")

    deliveries["delivery_date"] = pd.to_datetime(
        deliveries["delivery_date"],
        errors="coerce"
    )

    deliveries = deliveries.dropna(subset=["delivery_date"])

    latest_deliveries = (
        deliveries
        .drop_duplicates(subset=["medicine_id"], keep="first")
        .copy()
    )

    if latest_deliveries.empty:
        raise ValueError("No valid delivery dates found.")

    return inventory, latest_deliveries


# ==================================================
# FRESHNESS CLASSIFICATION
# ==================================================

def classify_freshness(data_through, reference_date):
    """Classify sales data freshness against the current date."""

    data_date = pd.to_datetime(data_through, errors="coerce")

    if pd.isna(data_date):
        return "INVALID DATE"

    age_days = (
        reference_date - data_date.normalize()
    ).days

    if age_days < 0:
        return "INVALID DATE"

    if age_days <= 3:
        return "FRESH"

    if age_days <= 7:
        return "AGING"

    return "STALE"


# ==================================================
# STOCK-OUT RISK REPORT
# ==================================================

def generate_stockout_report():
    """Generate a freshness-aware stock-out risk report."""

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            "Prediction file not found. "
            "Run python src/prediction.py first."
        )

    predictions = pd.read_csv(PREDICTION_FILE)

    if predictions.empty:
        raise ValueError("No predictions available.")

    required_columns = {
        "medicine_id",
        "medicine_name",
        "forecast_date",
        "data_through",
        "predicted_demand"
    }

    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"Prediction file is missing columns: {sorted(missing_columns)}"
        )

    if predictions["medicine_id"].duplicated().any():
        raise ValueError(
            "Multiple forecasts found for the same medicine. "
            "Check the prediction file before continuing."
        )

    inventory, deliveries = get_live_inventory_data()

    predictions = predictions.drop(
        columns=["current_stock"],
        errors="ignore"
    )

    # ==================================================
    # MERGE INVENTORY AND DELIVERY DATA
    # ==================================================

    report = predictions.merge(
        inventory,
        on=["medicine_id", "medicine_name"],
        how="left",
        validate="one_to_one"
    )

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
        how="left",
        validate="one_to_one"
    )

    if report["current_stock"].isna().any():
        missing = report.loc[
            report["current_stock"].isna(),
            "medicine_name"
        ].tolist()

        raise ValueError(f"Missing inventory for: {missing}")

    if report["lead_time_days"].isna().any():
        missing = report.loc[
            report["lead_time_days"].isna(),
            "medicine_name"
        ].tolist()

        raise ValueError(f"Missing delivery information for: {missing}")

    # ==================================================
    # NUMERICAL VALIDATION
    # ==================================================

    numeric_columns = [
        "current_stock",
        "predicted_demand",
        "lead_time_days"
    ]

    for column in numeric_columns:
        report[column] = pd.to_numeric(
            report[column],
            errors="coerce"
        )

    if report[numeric_columns].isna().any().any():
        raise ValueError("Missing or invalid numerical values found.")

    if (report["current_stock"] < 0).any():
        raise ValueError("Negative inventory stock found.")

    if (report["predicted_demand"] < 0).any():
        raise ValueError("Negative predicted demand found.")

    if (report["lead_time_days"] < 1).any():
        raise ValueError("Invalid supplier lead time found.")

    report["current_stock"] = report["current_stock"].astype(int)
    report["predicted_demand"] = report["predicted_demand"].astype(int)
    report["lead_time_days"] = report["lead_time_days"].astype(int)

    # ==================================================
    # DATA FRESHNESS
    # ==================================================

    report["data_through"] = pd.to_datetime(
        report["data_through"],
        errors="coerce"
    )

    if report["data_through"].isna().any():
        raise ValueError("Invalid sales data dates found.")

    # Use the actual current system date.
    reference_date = pd.Timestamp.now().normalize()

    report["data_age_days"] = (
        reference_date - report["data_through"].dt.normalize()
    ).dt.days

    # Use one function for all freshness classifications.
    report["forecast_freshness"] = report["data_through"].apply(
        lambda data_date: classify_freshness(
            data_date,
            reference_date
        )
    )

    # ==================================================
    # DEMAND AND REORDER CALCULATIONS
    # ==================================================

    report["expected_lead_time_demand"] = (
        report["predicted_demand"] * report["lead_time_days"]
    )

    # Heuristic: two additional days of predicted demand.
    report["safety_stock"] = (
        report["predicted_demand"] * 2
    )

    report["required_stock"] = (
        report["expected_lead_time_demand"]
        + report["safety_stock"]
    )

    report["shortage_quantity"] = (
        report["required_stock"] - report["current_stock"]
    ).clip(lower=0)

    report["reorder_quantity"] = report["shortage_quantity"]

    # ==================================================
    # RISK CLASSIFICATION
    # ==================================================

    def classify_risk(row):

        freshness = row["forecast_freshness"]

        # Do not present stale or invalid forecasts as
        # reliable current stock-out risk estimates.
        if freshness in ["STALE", "INVALID DATE"]:
            return "STALE DATA"

        if row["current_stock"] <= row["expected_lead_time_demand"]:
            return "HIGH RISK"

        if row["current_stock"] <= row["required_stock"]:
            return "MEDIUM RISK"

        return "LOW RISK"

    report["stockout_risk"] = report.apply(
        classify_risk,
        axis=1
    )

    # ==================================================
    # INVENTORY SOURCE INFORMATION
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

    # ==================================================
    # FINAL REPORT
    # ==================================================

    report["forecast_freshness"] = (
        report["forecast_freshness"]
        + " ("
        + report["data_age_days"].astype(str)
        + " days old)"
    )

    report = report[
        [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "data_age_days",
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

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    # ==================================================
    # SAVE PREDICTIONS SAFELY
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

            ON CONFLICT(medicine_id, forecast_date)
            DO UPDATE SET
                predicted_demand = excluded.predicted_demand,
                stockout_risk = excluded.stockout_risk,
                reorder_quantity = excluded.reorder_quantity,
                prediction_created_at = CURRENT_TIMESTAMP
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

    print("\nFRESHNESS SUMMARY")
    print("-" * 40)

    print(
        report["forecast_freshness"]
        .str.extract(r"^(FRESH|AGING|STALE|INVALID DATE)")[0]
        .value_counts()
    )

    print("\nRISK SUMMARY")
    print("-" * 40)

    print(report["stockout_risk"].value_counts())

    print("\nTOTAL MEDICINES:", len(report))
    print("\nREPORT SAVED:", REPORT_FILE)
    print("Prediction history updated safely in SQLite.")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("Generating live stock-out risk report...")

    generate_stockout_report()
