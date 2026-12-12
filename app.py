
from pathlib import Path
import sqlite3
import sys
import subprocess
from datetime import date

import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Medicine Stock-out Predictor",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "pharmacy.db"
OUTPUT_DIR = BASE_DIR / "outputs"

PREDICTION_FILE = OUTPUT_DIR / "next_day_predictions.csv"
RISK_FILE = OUTPUT_DIR / "stockout_risk_report.csv"
MODEL_FILE = OUTPUT_DIR / "model_comparison.csv"


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    [data-testid="stSidebar"] {
        background-color: #10243a;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #15324b;
        margin-bottom: 5px;
    }

    .sub-title {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5eaf0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .metric-label {
        color: #64748b;
        font-size: 14px;
    }

    .metric-value {
        color: #15324b;
        font-size: 27px;
        font-weight: 700;
        margin-top: 5px;
    }

    .section-heading {
        color: #15324b;
        font-size: 21px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 12px;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border: 1px solid #e5eaf0;
        border-radius: 10px;
    }

    .notice {
        background: #eef5fb;
        padding: 13px;
        border-radius: 8px;
        color: #24445f;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE FUNCTIONS
# =========================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def get_data(table):
    if not DB_PATH.exists():
        return pd.DataFrame()

    queries = {
        "medicines": """
            SELECT medicine_id, medicine_name, category,
                   unit_price, current_stock, stock_source
            FROM medicines
            ORDER BY medicine_name
        """,

        "sales": """
            SELECT s.sale_id, s.medicine_id, m.medicine_name,
                   s.sale_date, s.quantity_sold, s.unit_price
            FROM sales s
            LEFT JOIN medicines m
            ON s.medicine_id = m.medicine_id
            ORDER BY s.sale_date DESC, s.sale_id DESC
        """,

        "deliveries": """
            SELECT d.delivery_id, d.medicine_id, m.medicine_name,
                   d.delivery_date, d.quantity_received,
                   d.supplier_name, d.lead_time_days
            FROM deliveries d
            LEFT JOIN medicines m
            ON d.medicine_id = m.medicine_id
            ORDER BY d.delivery_date DESC, d.delivery_id DESC
        """,

        "predictions": """
            SELECT p.prediction_id, p.medicine_id, m.medicine_name,
                   p.forecast_date, p.predicted_demand,
                   p.stockout_risk, p.reorder_quantity,
                   p.prediction_created_at
            FROM predictions p
            LEFT JOIN medicines m
            ON p.medicine_id = m.medicine_id
            ORDER BY p.prediction_id DESC
        """
    }

    if table not in queries:
        return pd.DataFrame()

    try:
        with get_connection() as conn:
            return pd.read_sql_query(queries[table], conn)
    except Exception as error:
        st.error(f"Database error: {error}")
        return pd.DataFrame()


def update_medicine_stock(medicine_id, quantity, operation):
    try:
        with get_connection() as conn:
            current = conn.execute(
                "SELECT current_stock FROM medicines WHERE medicine_id = ?",
                (medicine_id,)
            ).fetchone()

            if current is None:
                return False, "Medicine not found."

            current_stock = int(current[0])

            if operation == "Add":
                new_stock = current_stock + quantity
            elif operation == "Remove":
                if quantity > current_stock:
                    return False, "Cannot remove more units than available stock."
                new_stock = current_stock - quantity
            else:
                new_stock = quantity

            conn.execute(
                """
                UPDATE medicines
                SET current_stock = ?, stock_source = 'MANUALLY UPDATED'
                WHERE medicine_id = ?
                """,
                (new_stock, medicine_id)
            )

        return True, f"Stock updated successfully. New stock: {new_stock}"

    except Exception as error:
        return False, str(error)


def record_sale(medicine_id, sale_date, quantity, unit_price):
    try:
        with get_connection() as conn:
            medicine = conn.execute(
                """
                SELECT current_stock
                FROM medicines
                WHERE medicine_id = ?
                """,
                (medicine_id,)
            ).fetchone()

            if medicine is None:
                return False, "Medicine not found."

            current_stock = int(medicine[0])

            if quantity <= 0:
                return False, "Quantity must be greater than zero."

            if quantity > current_stock:
                return False, f"Insufficient stock. Available: {current_stock}"

            conn.execute(
                """
                INSERT INTO sales
                (medicine_id, sale_date, quantity_sold, unit_price)
                VALUES (?, ?, ?, ?)
                """,
                (medicine_id, str(sale_date), quantity, unit_price)
            )

            conn.execute(
                """
                UPDATE medicines
                SET current_stock = current_stock - ?
                WHERE medicine_id = ?
                """,
                (quantity, medicine_id)
            )

        return True, "Sale recorded and stock deducted successfully."

    except Exception as error:
        return False, str(error)


def record_delivery(
    medicine_id,
    delivery_date,
    quantity,
    supplier_name,
    lead_time
):
    try:
        if quantity <= 0:
            return False, "Delivery quantity must be greater than zero."

        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO deliveries
                (medicine_id, delivery_date, quantity_received,
                 supplier_name, lead_time_days)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    medicine_id,
                    str(delivery_date),
                    quantity,
                    supplier_name,
                    lead_time
                )
            )

            conn.execute(
                """
                UPDATE medicines
                SET current_stock = current_stock + ?
                WHERE medicine_id = ?
                """,
                (quantity, medicine_id)
            )

        return True, "Delivery recorded and stock increased successfully."

    except Exception as error:
        return False, str(error)


def load_csv(file_path):
    try:
        if file_path.exists():
            return pd.read_csv(file_path)
    except Exception as error:
        st.warning(f"Could not read {file_path.name}: {error}")

    return pd.DataFrame()


# =========================================================
# DISPLAY HELPERS
# =========================================================

def page_heading(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="sub-title">{description}</div>',
        unsafe_allow_html=True
    )


def section_title(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
    """, unsafe_allow_html=True)


def add_freshness_column(data):
    """Compare each medicine's data date with the latest date in the report."""
    data = data.copy()

    if "data_through" not in data.columns or data.empty:
        return data

    data["data_through"] = pd.to_datetime(
        data["data_through"], errors="coerce"
    )

    latest_date = data["data_through"].max()

    if pd.isna(latest_date):
        data["data_status"] = "Unknown"
    else:
        data["data_status"] = data["data_through"].apply(
            lambda value: (
                "Latest available"
                if pd.notna(value) and value == latest_date
                else "Older data"
            )
        )

    return data


def get_risk_column(data):
    if "stockout_risk" in data.columns:
        return "stockout_risk"
    if "risk_level" in data.columns:
        return "risk_level"
    return None


# =========================================================
# LOAD APPLICATION DATA
# =========================================================

medicines = get_data("medicines")
sales = get_data("sales")
deliveries = get_data("deliveries")
predictions = get_data("predictions")

prediction_report = load_csv(PREDICTION_FILE)
risk_report = load_csv(RISK_FILE)
model_metrics = load_csv(MODEL_FILE)

prediction_report = add_freshness_column(prediction_report)
risk_report = add_freshness_column(risk_report)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("💊 Medicine Predictor")
st.sidebar.caption("Medicine Stock-out Prediction System")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Medicine Inventory",
        "Sales Management",
        "Supplier & Deliveries",
        "Demand Prediction",
        "Stock-out Risk Analysis",
        "Reports & Model Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("AI-based Medicine Demand & Inventory Management")


# =========================================================
# DASHBOARD
# =========================================================

if menu == "Dashboard":

    page_heading(
        "Dashboard",
        "Overview of medicine inventory, sales and stock-out risk."
    )

    if medicines.empty:
        st.warning("No medicine records found in the database.")
        st.stop()

    total_medicines = len(medicines)
    total_stock = int(medicines["current_stock"].fillna(0).sum())
    total_sales = len(sales)
    total_deliveries = len(deliveries)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("Total Medicines", total_medicines)

    with col2:
        metric_card("Available Stock", f"{total_stock:,} units")

    with col3:
        metric_card("Sales Records", f"{total_sales:,}")

    with col4:
        metric_card("Delivery Records", f"{total_deliveries:,}")

    st.markdown("")

    # Risk distribution
    section_title("Stock-out Risk Overview")

    risk_column = get_risk_column(risk_report)

    if not risk_report.empty and risk_column:
        risk_counts = (
            risk_report[risk_column]
            .astype(str)
            .str.upper()
            .value_counts()
        )

        high_risk = int(risk_counts.get("HIGH RISK", 0))
        medium_risk = int(risk_counts.get("MEDIUM RISK", 0))
        low_risk = int(risk_counts.get("LOW RISK", 0))

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("High Risk", high_risk)

        with c2:
            st.metric("Medium Risk", medium_risk)

        with c3:
            st.metric("Low Risk", low_risk)

        st.bar_chart(risk_counts)

    else:
        st.info(
            "Risk report is not available yet. Run the prediction "
            "and inventory analysis scripts first."
        )

    # Monthly sales
    section_title("Monthly Sales Trend")

    if not sales.empty:
        sales["sale_date"] = pd.to_datetime(
            sales["sale_date"], errors="coerce"
        )

        monthly_sales = (
            sales.dropna(subset=["sale_date"])
            .set_index("sale_date")
            .resample("ME")["quantity_sold"]
            .sum()
        )

        if not monthly_sales.empty:
            st.line_chart(monthly_sales)
        else:
            st.info("No monthly sales data available.")
    else:
        st.info("No sales records available.")

    # Medicine categories
    section_title("Medicine Categories")

    if "category" in medicines.columns:
        category_counts = medicines["category"].value_counts()
        st.bar_chart(category_counts)

    # High-risk alerts
    section_title("High-Risk Medicine Alerts")

    if not risk_report.empty and risk_column:
        high_alerts = risk_report[
            risk_report[risk_column].astype(str).str.upper() == "HIGH RISK"
        ]

        if not high_alerts.empty:
            display_columns = [
                column for column in [
                    "medicine_id",
                    "medicine_name",
                    "current_stock",
                    "predicted_demand",
                    "expected_lead_time_demand",
                    "shortage_quantity",
                    "reorder_quantity",
                    "data_through"
                ]
                if column in high_alerts.columns
            ]

            st.dataframe(
                high_alerts[display_columns],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("No high-risk medicines in the current risk report.")
    else:
        st.info("Risk report is not available.")


# =========================================================
# MEDICINE INVENTORY
# =========================================================

elif menu == "Medicine Inventory":

    page_heading(
        "Medicine Inventory",
        "View and manage available medicine stock."
    )

    if medicines.empty:
        st.warning("No medicine records found.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        search = st.text_input("Search medicine")

    with col2:
        categories = ["All"] + sorted(
            medicines["category"].dropna().astype(str).unique().tolist()
        )
        selected_category = st.selectbox("Filter by category", categories)

    filtered = medicines.copy()

    if search:
        filtered = filtered[
            filtered["medicine_name"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    if selected_category != "All":
        filtered = filtered[
            filtered["category"] == selected_category
        ]

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    section_title("Update Medicine Stock")

    medicine_options = medicines["medicine_id"].tolist()

    with st.form("stock_update_form"):
        selected_id = st.selectbox(
            "Select medicine",
            medicine_options,
            format_func=lambda x: (
                f"{x} - "
                f"{medicines.loc[medicines['medicine_id'] == x, 'medicine_name'].iloc[0]}"
            )
        )

        operation = st.selectbox(
            "Stock operation",
            ["Add", "Remove", "Set"]
        )

        quantity = st.number_input(
            "Quantity",
            min_value=0,
            step=1
        )

        submitted = st.form_submit_button("Update Stock")

        if submitted:
            if quantity < 0:
                st.error("Quantity cannot be negative.")
            else:
                success, message = update_medicine_stock(
                    selected_id,
                    int(quantity),
                    operation
                )

                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)


# =========================================================
# SALES MANAGEMENT
# =========================================================

elif menu == "Sales Management":

    page_heading(
        "Sales Management",
        "Record medicine sales and automatically deduct stock."
    )

    if medicines.empty:
        st.warning("No medicines available.")
        st.stop()

    section_title("Record a New Sale")

    with st.form("sale_form"):
        selected_id = st.selectbox(
            "Select medicine",
            medicines["medicine_id"].tolist(),
            format_func=lambda x: (
                f"{x} - "
                f"{medicines.loc[medicines['medicine_id'] == x, 'medicine_name'].iloc[0]}"
            )
        )

        selected_medicine = medicines[
            medicines["medicine_id"] == selected_id
        ].iloc[0]

        st.caption(
            f"Available stock: {int(selected_medicine['current_stock'])} units"
        )

        sale_date = st.date_input("Sale date", value=date.today())

        quantity = st.number_input(
            "Quantity sold",
            min_value=1,
            step=1
        )

        unit_price = st.number_input(
            "Unit price (Rs.)",
            min_value=0.0,
            value=float(selected_medicine["unit_price"]),
            step=1.0
        )

        submitted = st.form_submit_button("Record Sale")

        if submitted:
            success, message = record_sale(
                selected_id,
                sale_date,
                int(quantity),
                float(unit_price)
            )

            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    section_title("Sales Summary")

    if not sales.empty:
        total_quantity = int(sales["quantity_sold"].sum())
        total_amount = (
            sales["quantity_sold"] * sales["unit_price"]
        ).sum()

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Total Units Sold", f"{total_quantity:,}")

        with c2:
            st.metric("Total Sales Amount", f"Rs. {total_amount:,.2f}")

        section_title("Sales History")

        st.dataframe(
            sales,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Sales CSV",
            data=sales.to_csv(index=False).encode("utf-8"),
            file_name="sales_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No sales records available.")


# =========================================================
# SUPPLIER & DELIVERIES
# =========================================================

elif menu == "Supplier & Deliveries":

    page_heading(
        "Supplier & Deliveries",
        "Record supplier deliveries and automatically increase stock."
    )

    if medicines.empty:
        st.warning("No medicines available.")
        st.stop()

    section_title("Record a New Delivery")

    with st.form("delivery_form"):
        selected_id = st.selectbox(
            "Select medicine",
            medicines["medicine_id"].tolist(),
            format_func=lambda x: (
                f"{x} - "
                f"{medicines.loc[medicines['medicine_id'] == x, 'medicine_name'].iloc[0]}"
            )
        )

        delivery_date = st.date_input(
            "Delivery date",
            value=date.today()
        )

        quantity = st.number_input(
            "Quantity received",
            min_value=1,
            step=1
        )

        supplier_name = st.text_input("Supplier name")

        lead_time = st.number_input(
            "Supplier lead time (days)",
            min_value=1,
            value=5,
            step=1
        )

        submitted = st.form_submit_button("Record Delivery")

        if submitted:
            if not supplier_name.strip():
                st.error("Please enter the supplier name.")
            else:
                success, message = record_delivery(
                    selected_id,
                    delivery_date,
                    int(quantity),
                    supplier_name.strip(),
                    int(lead_time)
                )

                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

    section_title("Delivery History")

    if not deliveries.empty:
        st.dataframe(
            deliveries,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Delivery CSV",
            data=deliveries.to_csv(index=False).encode("utf-8"),
            file_name="delivery_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No delivery records available.")


# =========================================================
# DEMAND PREDICTION
# =========================================================

elif menu == "Demand Prediction":

    page_heading(
        "Demand Prediction",
        "View the model's next-day medicine demand forecasts."
    )

    if prediction_report.empty:
        st.warning(
            "Prediction report not found. Run src/prediction.py first."
        )
        st.stop()

    total_predictions = len(prediction_report)

    if "data_status" in prediction_report.columns:
        latest_count = int(
            (prediction_report["data_status"] == "Latest available").sum()
        )
        older_count = total_predictions - latest_count
    else:
        latest_count = 0
        older_count = 0

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Forecasts", total_predictions)

    with c2:
        st.metric("Latest Available Data", latest_count)

    with c3:
        st.metric("Older Data Records", older_count)

    st.markdown("""
    <div class="notice">
        Forecast freshness matters. Each medicine's prediction uses its
        own latest available sales history. A forecast based on older data
        should not be treated as a current forecast.
    </div>
    """, unsafe_allow_html=True)

    section_title("Medicine Demand Forecasts")

    display_columns = [
        column for column in [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "data_status",
            "predicted_demand",
            "current_stock"
        ]
        if column in prediction_report.columns
    ]

    st.dataframe(
        prediction_report[display_columns],
        use_container_width=True,
        hide_index=True
    )

    if "predicted_demand" in prediction_report.columns:
        section_title("Predicted Demand by Medicine")

        chart_data = prediction_report[
            ["medicine_name", "predicted_demand"]
        ].set_index("medicine_name")

        st.bar_chart(chart_data)

    st.download_button(
        "Download Demand Prediction CSV",
        data=prediction_report.to_csv(index=False).encode("utf-8"),
        file_name="demand_predictions.csv",
        mime="text/csv"
    )


# =========================================================
# STOCK-OUT RISK ANALYSIS
# =========================================================

elif menu == "Stock-out Risk Analysis":

    page_heading(
        "Stock-out Risk Analysis",
        "Analyze estimated inventory risk and reorder requirements."
    )

    if risk_report.empty:
        st.warning(
            "Risk report not found. Run src/inventory.py first."
        )
        st.stop()

    risk_column = get_risk_column(risk_report)

    if not risk_column:
        st.error(
            "The risk report does not contain a recognized risk column."
        )
        st.stop()

    risk_values = risk_report[risk_column].astype(str).str.upper()

    high_count = int((risk_values == "HIGH RISK").sum())
    medium_count = int((risk_values == "MEDIUM RISK").sum())
    low_count = int((risk_values == "LOW RISK").sum())

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("High Risk", high_count)

    with c2:
        st.metric("Medium Risk", medium_count)

    with c3:
        st.metric("Low Risk", low_count)

    st.markdown("""
    <div class="notice">
        Risk levels are model-based estimates, not confirmed stock-outs.
        The current calculation assumes daily demand remains constant
        throughout the supplier lead time.
    </div>
    """, unsafe_allow_html=True)

    section_title("Stock-out Risk Report")

    display_columns = [
        column for column in [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "data_status",
            "predicted_demand",
            "supplier_name",
            "lead_time_days",
            "current_stock",
            "expected_lead_time_demand",
            "safety_stock",
            "required_stock",
            "shortage_quantity",
            "reorder_quantity",
            risk_column,
            "inventory_note"
        ]
        if column in risk_report.columns
    ]

    st.dataframe(
        risk_report[display_columns],
        use_container_width=True,
        hide_index=True
    )

    section_title("High-Risk Medicines")

    high_risk_data = risk_report[
        risk_values == "HIGH RISK"
    ]

    if not high_risk_data.empty:
        st.dataframe(
            high_risk_data[display_columns],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("No high-risk medicines in this report.")

    st.download_button(
        "Download Stock-out Risk Report",
        data=risk_report.to_csv(index=False).encode("utf-8"),
        file_name="stockout_risk_report.csv",
        mime="text/csv"
    )


# =========================================================
# REPORTS & MODEL EVALUATION
# =========================================================

elif menu == "Reports & Model Evaluation":

    page_heading(
        "Reports & Model Evaluation",
        "Review model performance and download project reports."
    )

    section_title("Model Comparison")

    if not model_metrics.empty:
        st.dataframe(
            model_metrics,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Model Comparison",
            data=model_metrics.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv"
        )
    else:
        st.warning("Model comparison file not found.")

    section_title("Understanding Evaluation Metrics")

    with st.expander("Mean Absolute Error (MAE)"):
        st.write(
            "MAE measures the average absolute difference between "
            "actual demand and predicted demand. Lower MAE is better."
        )

    with st.expander("Root Mean Squared Error (RMSE)"):
        st.write(
            "RMSE measures prediction error while giving larger errors "
            "more influence. Lower RMSE is better."
        )

    with st.expander("R-squared (R²)"):
        st.write(
            "R² indicates how much variation in the target is explained "
            "by the model. A value closer to 1 generally indicates a "
            "better fit."
        )

    section_title("Project Reports")

    reports = [
        ("Demand Predictions", PREDICTION_FILE),
        ("Stock-out Risk Report", RISK_FILE),
        ("Model Comparison", MODEL_FILE)
    ]

    for report_name, report_path in reports:
        if report_path.exists():
            st.success(f"{report_name}: Available")
        else:
            st.warning(f"{report_name}: Not generated yet")

    st.markdown("---")

    st.markdown("""
    **Important project limitation**

    The model was trained using a synthetic dataset created for this
    project. Its evaluation metrics describe performance on that
    synthetic dataset and do not establish real-world pharmacy accuracy.

    New sales entered through this application are stored in SQLite.
    They can be used as prediction inputs, but the trained model is
    not automatically retrained when new records are entered.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Medicine Stock-out Predictor | AI-based Demand Forecasting "
    "& Inventory Risk Analysis"
)
