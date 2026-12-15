
from pathlib import Path
import sqlite3
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = BASE_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "pharmacy.db"

SALES_FILE = BASE_DIR / "data" / "raw" / "sales_data.csv"
DELIVERY_FILE = BASE_DIR / "data" / "raw" / "delivery_data.csv"
INVENTORY_FILE = BASE_DIR / "data" / "processed" / "inventory.csv"


def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_FILE)
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS medicines (
                medicine_id TEXT PRIMARY KEY,
                medicine_name TEXT NOT NULL,
                category TEXT,
                unit_price REAL DEFAULT 0,
                current_stock INTEGER DEFAULT 0,
                stock_source TEXT DEFAULT 'UNKNOWN'
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sales (
                sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_id TEXT NOT NULL,
                sale_date TEXT NOT NULL,
                quantity_sold INTEGER NOT NULL,
                unit_price REAL DEFAULT 0,
                FOREIGN KEY (medicine_id)
                    REFERENCES medicines(medicine_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS deliveries (
                delivery_id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_id TEXT NOT NULL,
                delivery_date TEXT NOT NULL,
                quantity_received INTEGER NOT NULL,
                supplier_name TEXT,
                lead_time_days INTEGER,
                FOREIGN KEY (medicine_id)
                    REFERENCES medicines(medicine_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_id TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                predicted_demand INTEGER NOT NULL,
                stockout_risk TEXT,
                reorder_quantity INTEGER DEFAULT 0,
                prediction_created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (medicine_id)
                    REFERENCES medicines(medicine_id)
            )
        """)

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory_adjustments (
                adjustment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_id TEXT NOT NULL,
                previous_stock INTEGER NOT NULL,
                new_stock INTEGER NOT NULL,
                adjustment_type TEXT NOT NULL,
                quantity_changed INTEGER NOT NULL,
                adjustment_reason TEXT NOT NULL,
                adjustment_timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (medicine_id)
                    REFERENCES medicines(medicine_id)
            )
            """
        )
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def import_project_data():
    """
    Import project CSV records without overwriting existing live inventory.
    Existing sales and deliveries are imported only when their tables are empty.
    """

    if not SALES_FILE.exists():
        raise FileNotFoundError(f"Sales file not found: {SALES_FILE}")

    if not DELIVERY_FILE.exists():
        raise FileNotFoundError(f"Delivery file not found: {DELIVERY_FILE}")

    if not INVENTORY_FILE.exists():
        raise FileNotFoundError(f"Inventory file not found: {INVENTORY_FILE}")

    sales = pd.read_csv(SALES_FILE)
    deliveries = pd.read_csv(DELIVERY_FILE)
    inventory = pd.read_csv(INVENTORY_FILE)

    medicines = sales[
        ["medicine_id", "medicine_name", "category", "unit_price"]
    ].drop_duplicates(subset=["medicine_id"]).copy()

    medicines = medicines.merge(
        inventory[["medicine_id", "current_stock", "stock_source"]],
        on="medicine_id",
        how="left"
    )

    if medicines["current_stock"].isna().any():
        raise ValueError("Some medicines have no inventory records.")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # New medicines receive their initial CSV stock.
        # Existing medicines retain their current live stock and stock source.
        cursor.executemany("""
            INSERT INTO medicines (
                medicine_id,
                medicine_name,
                category,
                unit_price,
                current_stock,
                stock_source
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(medicine_id) DO UPDATE SET
                medicine_name = excluded.medicine_name,
                category = excluded.category,
                unit_price = excluded.unit_price
        """, medicines[
            [
                "medicine_id",
                "medicine_name",
                "category",
                "unit_price",
                "current_stock",
                "stock_source"
            ]
        ].itertuples(index=False, name=None))

        # Import sales only when the table is empty.
        cursor.execute("SELECT COUNT(*) FROM sales")

        if cursor.fetchone()[0] == 0:
            cursor.executemany("""
                INSERT INTO sales (
                    medicine_id,
                    sale_date,
                    quantity_sold,
                    unit_price
                )
                VALUES (?, ?, ?, ?)
            """, sales[
                [
                    "medicine_id",
                    "date",
                    "quantity_sold",
                    "unit_price"
                ]
            ].itertuples(index=False, name=None))

        # Import deliveries only when the table is empty.
        cursor.execute("SELECT COUNT(*) FROM deliveries")

        if cursor.fetchone()[0] == 0:
            cursor.executemany("""
                INSERT INTO deliveries (
                    medicine_id,
                    delivery_date,
                    quantity_received,
                    supplier_name,
                    lead_time_days
                )
                VALUES (?, ?, ?, ?, ?)
            """, deliveries[
                [
                    "medicine_id",
                    "delivery_date",
                    "quantity_received",
                    "supplier_name",
                    "lead_time_days"
                ]
            ].itertuples(index=False, name=None))

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    print("\nPROJECT DATA IMPORT COMPLETED")
    print("-" * 40)
    print(f"Medicines imported: {len(medicines)}")
    print(f"Sales records available: {len(sales)}")
    print(f"Delivery records available: {len(deliveries)}")
    print("Inventory records available:", len(inventory))


def verify_database():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        print("\nDATABASE VERIFICATION")
        print("-" * 40)

        for table in [
            "medicines",
            "sales",
            "deliveries",
            "predictions",
            "inventory_adjustments"
        ]:
            cursor.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?",
                (table,)
            )

            if cursor.fetchone()[0]:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                print(f"{table}: {cursor.fetchone()[0]} records")

    finally:
        connection.close()


if __name__ == "__main__":
    initialize_database()
    import_project_data()
    verify_database()
