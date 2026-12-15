
from pathlib import Path
import sqlite3
from datetime import date

import pandas as pd
import streamlit as st

from src.database import initialize_database, import_project_data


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
CSS_FILE = BASE_DIR / "assets" / "style.css"


# =========================================================
# PROFESSIONAL DESIGN THEME
# =========================================================

def load_css():
    if CSS_FILE.exists():
        with open(CSS_FILE, "r", encoding="utf-8") as file:
            css = file.read()

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("Professional CSS theme file was not found.")


load_css()


@st.cache_resource
def setup_application_database():
    initialize_database()
    import_project_data()
    return True


setup_application_database()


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


def update_medicine_stock(
    medicine_id,
    quantity,
    operation,
    adjustment_reason
):
    try:
        if operation not in ("Add", "Remove", "Set"):
            return False, "Invalid stock operation."

        quantity = int(quantity)

        if quantity < 0:
            return False, "Quantity cannot be negative."

        if operation in ("Add", "Remove") and quantity == 0:
            return False, "Quantity must be greater than zero."

        adjustment_reason = str(adjustment_reason).strip()
        normalized_reason = " ".join(adjustment_reason.lower().split())

        invalid_reasons = {
            "no reason", "none", "nothing", "n/a", "na",
            "test", "testing", "abc", "xyz", "no idea", "not sure"
        }

        if (
            normalized_reason in invalid_reasons
            or len(adjustment_reason) < 10
            or len(adjustment_reason.split()) < 2
        ):
            return False, (
                "Please provide a meaningful reason with at least "
                "two words and 10 characters."
            )

        with get_connection() as conn:
            current = conn.execute(
                """
                SELECT current_stock
                FROM medicines
                WHERE medicine_id = ?
                """,
                (medicine_id,)
            ).fetchone()

            if current is None:
                return False, "Medicine not found."

            previous_stock = int(current[0])

            if previous_stock < 0:
                return False, "Invalid existing stock value."

            if operation == "Add":
                new_stock = previous_stock + quantity

            elif operation == "Remove":
                if quantity > previous_stock:
                    return False, (
                        f"Cannot remove {quantity} units. "
                        f"Available stock: {previous_stock}"
                    )

                new_stock = previous_stock - quantity

            else:
                new_stock = quantity

            if new_stock == previous_stock:
                return False, "No stock change detected."

            quantity_changed = abs(new_stock - previous_stock)

            conn.execute(
                """
                UPDATE medicines
                SET current_stock = ?,
                    stock_source = 'MANUALLY UPDATED'
                WHERE medicine_id = ?
                """,
                (new_stock, medicine_id)
            )

            conn.execute(
                """
                INSERT INTO inventory_adjustments (
                    medicine_id,
                    previous_stock,
                    new_stock,
                    adjustment_type,
                    quantity_changed,
                    adjustment_reason
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    medicine_id,
                    previous_stock,
                    new_stock,
                    operation,
                    quantity_changed,
                    adjustment_reason
                )
            )

        return True, (
            f"Stock updated successfully: "
            f"{previous_stock} -> {new_stock} units."
        )

    except Exception as error:
        return False, f"Stock update failed: {error}"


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
                return False, (
                    f"Insufficient stock. Available: {current_stock}"
                )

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

        if lead_time < 0:
            return False, "Lead time cannot be negative."

        with get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")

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
                SET current_stock = current_stock + ?,
                    stock_source = 'DELIVERY_UPDATED'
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
        f"""
        <div class="page-heading">
            <div class="page-heading-title">{title}</div>
            <div class="page-heading-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, icon="📊", detail=""):
    st.markdown(
        f"""
        <div class="custom-metric-card">
            <div class="metric-top">
                <span class="metric-label">{label}</span>
                <span class="metric-icon">{icon}</span>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def notice_box(message, warning=False):
    css_class = "warning-notice" if warning else "notice"

    st.markdown(
        f'<div class="{css_class}">{message}</div>',
        unsafe_allow_html=True
    )


def show_table(data):
    if data.empty:
        st.info("No records available.")
    else:
        st.dataframe(
            data,
            width="stretch",
            hide_index=True
        )


# =========================================================
# DATA FRESHNESS CLASSIFICATION
# =========================================================

def classify_data_age(age):
    if pd.isna(age):
        return "UNKNOWN"

    age = int(age)

    if age <= 3:
        return "FRESH"

    elif age <= 7:
        return "AGING"

    return "STALE"


def add_freshness_column(data):
    """
    FRESH: 0-3 days old
    AGING: 4-7 days old
    STALE: More than 7 days old
    """

    data = data.copy()

    if data.empty or "data_through" not in data.columns:
        return data

    data["data_through"] = pd.to_datetime(
        data["data_through"],
        errors="coerce"
    )

    today = pd.Timestamp(date.today())

    if "data_age_days" in data.columns:
        data["data_age_days"] = pd.to_numeric(
            data["data_age_days"],
            errors="coerce"
        )
    else:
        data["data_age_days"] = (
            today - data["data_through"].dt.normalize()
        ).dt.days

    data["data_status"] = data["data_age_days"].apply(
        classify_data_age
    )

    data["forecast_freshness"] = data.apply(
        lambda row: (
            f"{row['data_status']} "
            f"({int(row['data_age_days'])} days old)"
            if pd.notna(row["data_age_days"])
            else "UNKNOWN"
        ),
        axis=1
    )

    return data


def get_risk_column(data):
    if "stockout_risk" in data.columns:
        return "stockout_risk"

    if "risk_level" in data.columns:
        return "risk_level"

    return None


def get_risk_counts(data, risk_column):
    if data.empty or not risk_column:
        return {
            "HIGH RISK": 0,
            "MEDIUM RISK": 0,
            "LOW RISK": 0,
            "STALE DATA": 0
        }

    values = data[risk_column].astype(str).str.upper()

    return {
        "HIGH RISK": int((values == "HIGH RISK").sum()),
        "MEDIUM RISK": int((values == "MEDIUM RISK").sum()),
        "LOW RISK": int((values == "LOW RISK").sum()),
        "STALE DATA": int((values == "STALE DATA").sum())
    }


def get_freshness_counts(data):
    if data.empty or "data_status" not in data.columns:
        return {
            "FRESH": 0,
            "AGING": 0,
            "STALE": 0,
            "UNKNOWN": 0
        }

    values = data["data_status"].astype(str).str.upper()

    return {
        "FRESH": int((values == "FRESH").sum()),
        "AGING": int((values == "AGING").sum()),
        "STALE": int((values == "STALE").sum()),
        "UNKNOWN": int((values == "UNKNOWN").sum())
    }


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

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="sidebar-logo">💊</div>
        <div class="sidebar-brand-title">Medicine Predictor</div>
        <div class="sidebar-brand-subtitle">AI Inventory Intelligence</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    '<div class="sidebar-menu-label">MAIN MENU</div>',
    unsafe_allow_html=True
)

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
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div class="sidebar-footer">
        <div>Healthcare Analytics</div>
        <small>Demand Forecasting & Inventory Management</small>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# DASHBOARD
# =========================================================

if menu == "Dashboard":

    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div class="hero-content">
                <div class="hero-eyebrow">HEALTHCARE INVENTORY INTELLIGENCE</div>
                <div class="hero-title">Medicine Stock-out Predictor</div>
                <div class="hero-description">
                    Monitor inventory, understand medicine demand
                    and identify potential stock-out risks.
                </div>
            </div>
            <div class="hero-icon">💊</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if medicines.empty:
        st.warning("No medicine records found in the database.")
        st.stop()

    total_medicines = len(medicines)
    total_stock = int(medicines["current_stock"].fillna(0).sum())
    total_sales = len(sales)
    total_deliveries = len(deliveries)

    section_title("Inventory Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Medicines",
            f"{total_medicines:,}",
            "💊",
            "Registered medicines"
        )

    with col2:
        metric_card(
            "Available Stock",
            f"{total_stock:,}",
            "📦",
            "Total units in inventory"
        )

    with col3:
        metric_card(
            "Sales Records",
            f"{total_sales:,}",
            "🧾",
            "Recorded transactions"
        )

    with col4:
        metric_card(
            "Delivery Records",
            f"{total_deliveries:,}",
            "🚚",
            "Supplier transactions"
        )

    st.markdown("")

    # RISK OVERVIEW

    section_title("Stock-out Risk Overview")

    risk_column = get_risk_column(risk_report)

    if not risk_report.empty and risk_column:

        risk_counts = get_risk_counts(risk_report, risk_column)

        r1, r2, r3, r4 = st.columns(4)

        with r1:
            metric_card(
                "High Risk",
                risk_counts["HIGH RISK"],
                "🔴",
                "Requires attention"
            )

        with r2:
            metric_card(
                "Medium Risk",
                risk_counts["MEDIUM RISK"],
                "🟠",
                "Monitor inventory"
            )

        with r3:
            metric_card(
                "Low Risk",
                risk_counts["LOW RISK"],
                "🟢",
                "Lower estimated risk"
            )

        with r4:
            metric_card(
                "Stale Data",
                risk_counts["STALE DATA"],
                "⏳",
                "Requires data updates"
            )

        chart_col, freshness_col = st.columns(2)

        with chart_col:
            section_title("Risk Distribution")

            risk_chart = pd.DataFrame(
                {
                    "Medicines": [
                        risk_counts["HIGH RISK"],
                        risk_counts["MEDIUM RISK"],
                        risk_counts["LOW RISK"],
                        risk_counts["STALE DATA"]
                    ]
                },
                index=[
                    "High Risk",
                    "Medium Risk",
                    "Low Risk",
                    "Stale Data"
                ]
            )

            st.bar_chart(
                risk_chart,
                horizontal=True
            )

        with freshness_col:
            section_title("Data Freshness")

            freshness_counts = get_freshness_counts(risk_report)

            freshness_chart = pd.DataFrame(
                {
                    "Medicines": [
                        freshness_counts["FRESH"],
                        freshness_counts["AGING"],
                        freshness_counts["STALE"],
                        freshness_counts["UNKNOWN"]
                    ]
                },
                index=["Fresh", "Aging", "Stale", "Unknown"]
            )

            st.bar_chart(
                freshness_chart,
                horizontal=True
            )

        if risk_counts["STALE DATA"] > 0:
            notice_box(
                f"{risk_counts['STALE DATA']} medicine forecasts use "
                "stale sales data. Update their sales history and "
                "regenerate predictions before relying on their risk "
                "assessments.",
                warning=True
            )

    else:
        st.info(
            "Risk report is not available yet. Run the prediction "
            "and inventory analysis scripts first."
        )

    # SALES AND CATEGORY ANALYTICS

    section_title("Business Analytics")

    chart1, chart2 = st.columns(2)

    with chart1:
        section_title("Monthly Sales Trend")

        if not sales.empty:

            sales_chart_data = sales.copy()

            sales_chart_data["sale_date"] = pd.to_datetime(
                sales_chart_data["sale_date"],
                errors="coerce"
            )

            monthly_sales = (
                sales_chart_data.dropna(subset=["sale_date"])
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

    with chart2:
        section_title("Medicine Categories")

        if "category" in medicines.columns:
            category_counts = medicines["category"].value_counts()

            if not category_counts.empty:
                st.bar_chart(
                    category_counts,
                    horizontal=True
                )
            else:
                st.info("No category information available.")

        else:
            st.info("Medicine categories are not available.")

    # HIGH RISK ALERTS

    section_title("High-Risk Medicine Alerts")

    if not risk_report.empty and risk_column:

        high_alerts = risk_report[
            risk_report[risk_column].astype(str).str.upper()
            == "HIGH RISK"
        ]

        if not high_alerts.empty:

            notice_box(
                f"{len(high_alerts)} medicine records are currently "
                "classified as high risk by the model.",
                warning=True
            )

            display_columns = [
                column for column in [
                    "medicine_id",
                    "medicine_name",
                    "current_stock",
                    "predicted_demand",
                    "expected_lead_time_demand",
                    "shortage_quantity",
                    "reorder_quantity",
                    "data_through",
                    "forecast_freshness"
                ]
                if column in high_alerts.columns
            ]

            show_table(high_alerts[display_columns])

        else:
            st.success(
                "No high-risk medicines in the current risk report."
            )

    else:
        st.info("Risk report is not available.")

    st.markdown(
        """
        <div class="dashboard-footer">
            Medicine Stock-out Predictor
            <span>AI-based Demand Forecasting & Inventory Analysis</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# MEDICINE INVENTORY
# =========================================================

elif menu == "Medicine Inventory":

    page_heading(
        "Medicine Inventory",
        "View, search and manage available medicine stock."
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

        selected_category = st.selectbox(
            "Filter by category",
            categories
        )

    filtered = medicines.copy()

    if search:
        filtered = filtered[
            filtered["medicine_name"].astype(str).str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if selected_category != "All":
        filtered = filtered[
            filtered["category"] == selected_category
        ]

    section_title("Medicine Records")

    show_table(filtered)

    section_title("Update Medicine Stock")

    medicine_options = medicines["medicine_id"].tolist()

    if "stock_confirmation_version" not in st.session_state:
        st.session_state["stock_confirmation_version"] = 0

    def reset_stock_confirmation():
        st.session_state["stock_confirmation_version"] += 1

    selected_id = st.selectbox(
        "Select medicine",
        medicine_options,
        format_func=lambda x: (
            f"{x} - "
            f"{medicines.loc[medicines['medicine_id'] == x, 'medicine_name'].iloc[0]}"
        ),
        key="stock_medicine_select",
        on_change=reset_stock_confirmation
    )

    selected_medicine = medicines[
        medicines["medicine_id"] == selected_id
    ].iloc[0]

    current_stock = int(selected_medicine["current_stock"])

    st.metric(
        "Current Available Stock",
        f"{current_stock} units"
    )

    operation = st.selectbox(
        "Stock operation",
        ["Add", "Remove", "Set"],
        key="stock_operation_select",
        on_change=reset_stock_confirmation
    )

    quantity = st.number_input(
        "Quantity",
        min_value=0,
        step=1,
        key="stock_quantity_input",
        on_change=reset_stock_confirmation
    )

    reason_options = [
        "Physical stock count correction",
        "Damaged stock removed",
        "Expired stock removed",
        "New inventory received",
        "Data entry correction",
        "Other"
    ]

    selected_reason = st.selectbox(
        "Reason for stock adjustment",
        reason_options,
        key="stock_adjustment_reason_type",
        on_change=reset_stock_confirmation
    )

    if selected_reason == "Other":
        adjustment_reason = st.text_area(
            "Explain the reason",
            placeholder="Describe why this stock adjustment is necessary.",
            key="stock_adjustment_reason_other",
            on_change=reset_stock_confirmation
        )
    else:
        adjustment_reason = selected_reason

    if operation == "Set" and quantity == 0:
        st.warning(
            "You are preparing to set this medicine's stock to ZERO. "
            "Only continue if this matches a verified physical stock count."
        )

    version = st.session_state["stock_confirmation_version"]

    confirm_stock = st.checkbox(
        "I have checked the medicine and quantity and confirm this adjustment.",
        key=f"confirm_stock_update_{version}"
    )

    confirm_zero = True

    if operation == "Set" and quantity == 0:
        confirm_zero = st.checkbox(
            "I explicitly confirm setting this medicine's stock to ZERO.",
            key=f"confirm_zero_stock_{version}"
        )

    if st.button(
        "Confirm Stock Adjustment",
        key="confirm_stock_adjustment_button",
        type="primary"
    ):

        if (
            selected_reason == "Other"
            and (
                len(adjustment_reason.strip()) < 10
                or len(adjustment_reason.strip().split()) < 2
                or " ".join(adjustment_reason.lower().split()) in {
                    "no reason", "none", "nothing", "n/a", "na",
                    "test", "testing", "abc", "xyz", "no idea", "not sure"
                }
            )
        ):
            st.error(
                "Please provide a meaningful explanation with at least "
                "two words and 10 characters."
            )

        elif not confirm_stock:
            st.error("Please confirm the stock adjustment first.")

        elif not confirm_zero:
            st.error("Explicit zero-stock confirmation is required.")

        else:
            success, message = update_medicine_stock(
                selected_id,
                int(quantity),
                operation,
                adjustment_reason
            )

            if success:
                st.session_state["stock_update_notice"] = message
                st.session_state["stock_confirmation_version"] += 1
                st.rerun()
            else:
                st.error(message)

    if "stock_update_notice" in st.session_state:
        st.success(st.session_state.pop("stock_update_notice"))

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
            f"Available stock: "
            f"{int(selected_medicine['current_stock'])} units"
        )

        sale_date = st.date_input(
            "Sale date",
            value=date.today()
        )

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
            metric_card(
                "Total Units Sold",
                f"{total_quantity:,}",
                "📦",
                "Across recorded transactions"
            )

        with c2:
            metric_card(
                "Total Sales Amount",
                f"Rs. {total_amount:,.2f}",
                "💰",
                "Calculated from recorded sales"
            )

        section_title("Sales History")

        show_table(sales)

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

        show_table(deliveries)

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

    freshness_counts = get_freshness_counts(prediction_report)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Forecasts",
            total_predictions,
            "🔮",
            "Available prediction records"
        )

    with c2:
        metric_card(
            "Fresh Data",
            freshness_counts["FRESH"],
            "🟢",
            "0–3 days old"
        )

    with c3:
        metric_card(
            "Aging Data",
            freshness_counts["AGING"],
            "🟠",
            "4–7 days old"
        )

    with c4:
        metric_card(
            "Stale Data",
            freshness_counts["STALE"],
            "🔴",
            "More than 7 days old"
        )

    notice_box(
        "Forecast freshness matters. Each medicine's prediction uses "
        "its own latest available sales history. A forecast based on "
        "old data should not be treated as a current forecast."
    )

    if freshness_counts["STALE"] > 0:
        st.warning(
            f"{freshness_counts['STALE']} forecasts are based on stale "
            "data. Refresh their sales history before relying on them."
        )

    section_title("Medicine Demand Forecasts")

    display_columns = [
        column for column in [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "data_age_days",
            "data_status",
            "forecast_freshness",
            "predicted_demand",
            "current_stock"
        ]
        if column in prediction_report.columns
    ]

    show_table(prediction_report[display_columns])

    if "predicted_demand" in prediction_report.columns:

        section_title("Predicted Demand by Medicine")

        chart_data = prediction_report[
            ["medicine_name", "predicted_demand"]
        ].set_index("medicine_name")

        st.bar_chart(
            chart_data,
            horizontal=True
        )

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

    risk_counts = get_risk_counts(risk_report, risk_column)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "High Risk",
            risk_counts["HIGH RISK"],
            "🔴",
            "Requires attention"
        )

    with c2:
        metric_card(
            "Medium Risk",
            risk_counts["MEDIUM RISK"],
            "🟠",
            "Monitor inventory"
        )

    with c3:
        metric_card(
            "Low Risk",
            risk_counts["LOW RISK"],
            "🟢",
            "Lower estimated risk"
        )

    with c4:
        metric_card(
            "Stale Data",
            risk_counts["STALE DATA"],
            "⏳",
            "Requires data updates"
        )

    notice_box(
        "Risk levels are model-based estimates, not confirmed stock-outs. "
        "The current calculation assumes daily demand remains constant "
        "throughout the supplier lead time."
    )

    if risk_counts["STALE DATA"] > 0:
        notice_box(
            "Some forecasts use stale sales data. Their risk assessments "
            "are not current and should not be treated as reliable "
            "inventory recommendations until updated.",
            warning=True
        )

    section_title("Stock-out Risk Report")

    display_columns = [
        column for column in [
            "medicine_id",
            "medicine_name",
            "forecast_date",
            "data_through",
            "data_age_days",
            "data_status",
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
            risk_column,
            "inventory_note"
        ]
        if column in risk_report.columns
    ]

    show_table(risk_report[display_columns])

    section_title("High-Risk Medicines")

    risk_values = risk_report[risk_column].astype(str).str.upper()

    high_risk_data = risk_report[
        risk_values == "HIGH RISK"
    ]

    if not high_risk_data.empty:
        show_table(high_risk_data[display_columns])
    else:
        st.success("No high-risk medicines in this report.")

    section_title("Medicines Requiring Data Updates")

    stale_data = risk_report[
        risk_values == "STALE DATA"
    ]

    if not stale_data.empty:

        stale_columns = [
            column for column in [
                "medicine_id",
                "medicine_name",
                "data_through",
                "data_age_days",
                "forecast_freshness",
                "forecast_date"
            ]
            if column in stale_data.columns
        ]

        show_table(stale_data[stale_columns])

        st.warning(
            "Update the sales records for these medicines and regenerate "
            "the demand and inventory reports."
        )

    else:
        st.success("No stale-data records found.")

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

        show_table(model_metrics)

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

    report_downloads = [
        ("Demand Predictions", PREDICTION_FILE, "demand_predictions.csv"),
        ("Stock-out Risk Report", RISK_FILE, "stockout_risk_report.csv"),
        ("Model Comparison", MODEL_FILE, "model_comparison.csv")
    ]

    for report_name, report_path, download_name in report_downloads:

        if report_path.exists():
            st.success(f"{report_name}: Available")

            try:
                report_data = report_path.read_bytes()

                st.download_button(
                    f"Download {report_name} (CSV)",
                    data=report_data,
                    file_name=download_name,
                    mime="text/csv",
                    key=f"download_{download_name}"
                )

            except OSError as error:
                st.error(f"Could not read {report_name}: {error}")

        else:
            st.warning(f"{report_name}: Not generated yet")

    st.markdown("---")

    st.markdown("""
    **Important project limitations**

    The model was trained using a synthetic dataset created for this
    project. Its evaluation metrics describe performance on that
    synthetic dataset and do not establish real-world pharmacy accuracy.

    New sales entered through this application are stored in SQLite.
    They can be used as prediction inputs, but the trained model is
    not automatically retrained when new records are entered.

    Inventory risk calculations assume daily demand remains constant
    throughout the supplier lead time. Safety stock is based on a
    heuristic and has not been validated using real pharmacy data.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="app-footer">
        <strong>Medicine Stock-out Predictor</strong>
        <span>AI-based Demand Forecasting & Inventory Risk Analysis</span>
    </div>
    """,
    unsafe_allow_html=True
)
