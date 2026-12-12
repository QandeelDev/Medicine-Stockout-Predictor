
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible results
np.random.seed(42)

# Output folder
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Medicine information
medicines = [
    ("M001", "Paracetamol", "Pain Relief", 25),
    ("M002", "Ibuprofen", "Pain Relief", 35),
    ("M003", "Amoxicillin", "Antibiotic", 80),
    ("M004", "Azithromycin", "Antibiotic", 120),
    ("M005", "Cetirizine", "Allergy", 20),
    ("M006", "Loratadine", "Allergy", 30),
    ("M007", "Omeprazole", "Gastric", 45),
    ("M008", "Pantoprazole", "Gastric", 55),
    ("M009", "Metformin", "Diabetes", 40),
    ("M010", "Glimepiride", "Diabetes", 50),
    ("M011", "Amlodipine", "Blood Pressure", 35),
    ("M012", "Losartan", "Blood Pressure", 60),
    ("M013", "Vitamin C", "Vitamins", 15),
    ("M014", "Vitamin D", "Vitamins", 70),
    ("M015", "Calcium", "Vitamins", 40),
    ("M016", "Cough Syrup", "Cold and Flu", 100),
    ("M017", "Antacid", "Gastric", 25),
    ("M018", "ORS", "Hydration", 20),
    ("M019", "Salbutamol", "Respiratory", 65),
    ("M020", "Multivitamin", "Vitamins", 90),
    ("M021", "Eye Drops", "Eye Care", 75),
]

suppliers = [
    "HealthCare Distributors",
    "MedSupply Pakistan",
    "National Pharma",
    "Prime Medical Suppliers",
    "City Pharma Wholesale",
]

# Generate daily sales
dates = pd.date_range("2024-12-01", "2026-11-30", freq="D")

sales_records = []

for medicine_id, name, category, price in medicines:
    base_demand = np.random.randint(5, 25)

    for date in dates:
        weekday_factor = 1.15 if date.weekday() < 5 else 0.80
        seasonal_factor = 1 + 0.15 * np.sin(
            2 * np.pi * date.dayofyear / 365.25
        )
        noise = np.random.normal(1, 0.18)

        quantity = max(
            0,
            int(round(base_demand * weekday_factor *
                      seasonal_factor * noise))
        )

        sales_records.append({
            "date": date,
            "medicine_id": medicine_id,
            "medicine_name": name,
            "category": category,
            "quantity_sold": quantity,
            "unit_price": price
        })

sales_df = pd.DataFrame(sales_records)

# Generate supplier delivery records
delivery_records = []

for medicine_id, name, category, price in medicines:
    delivery_dates = pd.date_range(
        "2024-12-14", "2026-11-30", freq="30D"
    )

    for delivery_date in delivery_dates:
        delivery_records.append({
            "delivery_date": delivery_date,
            "medicine_id": medicine_id,
            "medicine_name": name,
            "quantity_received": np.random.randint(300, 1000),
            "supplier_name": np.random.choice(suppliers),
            "lead_time_days": np.random.randint(2, 11)
        })

delivery_df = pd.DataFrame(delivery_records)

# Save CSV files
sales_df.to_csv(OUTPUT_DIR / "sales_data.csv", index=False)
delivery_df.to_csv(OUTPUT_DIR / "delivery_data.csv", index=False)

print("Dataset generation completed!")
print("Sales dataset shape:", sales_df.shape)
print("Delivery dataset shape:", delivery_df.shape)
print("\nFiles saved in:", OUTPUT_DIR)
