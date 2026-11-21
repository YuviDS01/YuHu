import io
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from scripts.upload_integrator import (
    detect_all_relationships,
    integrate_uploaded_datasets,
)

# -------------------- PAGE CONFIGURATION --------------------
st.set_page_config(
    page_title="YuHu | Smart Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)
BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "yuhu_logo.png"
# -------------------- YUHU CUSTOM THEME --------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 650 !important;
}

/* Paragraphs and labels */
p, label, span {
    color: inherit;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background-color: #1E293B;
    border-radius: 8px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
    overflow: hidden;
}

/* Section separators */
hr {
    border-color: #334155;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

/* Links */
a {
    color: #60A5FA !important;
}

.yuhu-brand {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 12px;
}

.yuhu-logo {
    font-size: 48px;
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 8px 12px;
}

.yuhu-name {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #60A5FA;
}

.yuhu-tagline {
    font-size: 11px;
    letter-spacing: 2px;
    color: #94A3B8;
}
/* YuHu welcome heading */
.welcome-heading {
    text-align: center;
    margin: 10px auto 35px auto;
    max-width: 850px;
}

.welcome-heading h1 {
    font-size: 38px !important;
    font-weight: 750 !important;
    letter-spacing: -1px;
    background: linear-gradient(90deg, #60A5FA, #A78BFA, #22D3EE);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.welcome-heading p {
    color: #94A3B8;
    font-size: 16px;
    margin-top: 10px;
}
/* YuHu welcome screen */

.welcome-heading {
    text-align: center;
    margin: 15px auto 40px auto;
    max-width: 850px;
}

.welcome-heading h1 {
    font-size: 38px !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
    background: linear-gradient(
        90deg, #60A5FA, #A78BFA, #22D3EE
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.welcome-heading p {
    color: #94A3B8;
    font-size: 16px;
}

.feature-card {
    background: linear-gradient(145deg, #1E293B, #17243C);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px 16px;
    text-align: center;
    min-height: 155px;
    margin-bottom: 25px;
}

.feature-icon {
    font-size: 30px;
    margin-bottom: 8px;
}

.feature-card h3 {
    font-size: 17px !important;
    margin-bottom: 8px;
}

.feature-card p {
    color: #94A3B8;
    font-size: 13px;
}

.upload-heading {
    text-align: center;
    margin: 25px auto 15px auto;
}

.upload-heading p {
    color: #94A3B8;
}
</style>
""", unsafe_allow_html=True)

# -------------------- FILE READER --------------------
@st.cache_data(show_spinner=False)
def load_dataset(file_bytes, filename):
    """Load a supported file from its bytes so Streamlit can cache the result."""
    name = filename.lower()
    file_bytes = io.BytesIO(file_bytes)

    if name.endswith(".csv"):
        # Try normal CSV parsing first; fall back to delimiter inference.
        try:
            return pd.read_csv(file_bytes)
        except Exception:
            file_bytes.seek(0)
            return pd.read_csv(file_bytes, sep=None, engine="python")

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_bytes)

    if name.endswith(".json"):
        data = json.load(file_bytes)
        if isinstance(data, list):
            return pd.json_normalize(data)
        if isinstance(data, dict):
            # JSON may be a single record or a dict of equally sized arrays.
            try:
                return pd.json_normalize(data)
            except Exception:
                return pd.DataFrame(data)
        raise ValueError("Unsupported JSON structure. Expected an object or a list.")

    raise ValueError("Please upload a CSV, Excel, or JSON file.")


def detect_column_types(data):
    """Identify numeric, categorical, and date-like columns."""
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    categorical = data.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    dates = [
        col for col in data.columns
        if pd.api.types.is_datetime64_any_dtype(data[col])
    ]

    # Detect dates stored as text only when most non-empty values parse as dates.
    for col in data.columns:
        if col in dates or col in numeric or data[col].dtype != "object":
            continue
        sample = data[col].dropna()
        if sample.empty:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() >= 0.80:
                dates.append(col)
        except (ValueError, TypeError):
            pass

    categorical = [c for c in categorical if c not in dates]
    return numeric, categorical, dates


def metric_format(value):
    """Readable formatting for automatically generated metric cards."""
    if pd.isna(value):
        return "N/A"
    value = float(value)
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f}B"
    if absolute >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    if absolute >= 100_000:
        return f"{value / 1_000:,.1f}K"
    if absolute >= 1_000:
        return f"{value:,.2f}"
    return f"{value:,.2f}"


def choose_measure_column(numeric_columns):
    """Prefer columns that are likely to represent meaningful business measures."""
    if not numeric_columns:
        return None

    keywords = (
        "revenue", "sales", "profit", "amount", "total", "value",
        "price", "cost", "expense", "income", "quantity", "units",
        "salary", "balance", "orders", "score", "rate",
    )
    for col in numeric_columns:
        if any(word in str(col).lower() for word in keywords):
            return col
    return numeric_columns[0]


def build_automatic_insights(data, numeric_columns, categorical_columns, date_columns):
    """Generate simple, explainable insights without requiring a predefined schema."""
    insights = []
    rows, cols = data.shape

    insights.append(f"The dataset contains **{rows:,} records** and **{cols:,} columns**.")

    missing_total = int(data.isna().sum().sum())
    if missing_total:
        worst_col = data.isna().sum().idxmax()
        worst_count = int(data[worst_col].isna().sum())
        insights.append(
            f"**{missing_total:,} missing cells** were found. "
            f"`{worst_col}` has the most missing values ({worst_count:,})."
        )
    else:
        insights.append("No missing cells were detected in the uploaded dataset.")

    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        insights.append(f"**{duplicate_count:,} duplicate rows** were detected.")
    else:
        insights.append("No fully duplicated rows were detected.")

    if numeric_columns:
        measure = choose_measure_column(numeric_columns)
        values = pd.to_numeric(data[measure], errors="coerce").dropna()
        if not values.empty:
            insights.append(
                f"`{measure}` has a mean of **{metric_format(values.mean())}** "
                f"and a median of **{metric_format(values.median())}**."
            )
            if len(values) >= 4 and values.nunique() > 1:
                q1, q3 = values.quantile([0.25, 0.75])
                iqr = q3 - q1
                outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
                if outliers:
                    insights.append(
                        f"`{measure}` has **{outliers:,} potential outliers** "
                        "using the 1.5×IQR rule. These are candidates for review, not necessarily errors."
                    )

        if len(numeric_columns) >= 2:
            corr = data[numeric_columns].corr(numeric_only=True)
            pairs = []
            for i, first in enumerate(numeric_columns):
                for second in numeric_columns[i + 1:]:
                    value = corr.loc[first, second]
                    if pd.notna(value):
                        pairs.append((abs(float(value)), float(value), first, second))
            if pairs:
                _, value, first, second = max(pairs, key=lambda item: item[0])
                strength = "strong" if abs(value) >= 0.7 else "moderate" if abs(value) >= 0.4 else "weak"
                insights.append(
                    f"The strongest numeric correlation is between `{first}` and `{second}` "
                    f"(r = **{value:.2f}**, {strength}). Correlation does not imply causation."
                )

    for col in categorical_columns:
        distinct = data[col].nunique(dropna=True)
        if 2 <= distinct <= 30:
            counts = data[col].fillna("Missing").astype(str).value_counts()
            if not counts.empty:
                insights.append(
                    f"In `{col}`, **{counts.index[0]}** is the most frequent category "
                    f"({counts.iloc[0]:,} records)."
                )
                break

    if date_columns:
        date_col = date_columns[0]
        parsed = pd.to_datetime(data[date_col], errors="coerce").dropna()
        if not parsed.empty:
            insights.append(
                f"`{date_col}` spans **{parsed.min().date()}** to **{parsed.max().date()}**."
            )

    return insights


# -------------------- SIDEBAR --------------------
# -------------------- YUHU WELCOME SCREEN --------------------

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if not st.session_state.uploaded_files:

    # Centered YuHu logo
    logo_left, logo_center, logo_right = st.columns([1, 2, 1])

    with logo_center:
        st.image(
            str(LOGO_PATH),
            use_container_width=True
        )

    # Main introduction
    st.markdown("""
    <div class="welcome-heading">
        <h1>Make Better Decisions with Your Data.</h1>
        <p>
            One intelligent platform to integrate, analyse,
            and understand your business data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    col1, col2, col3 = st.columns(3)

    features = [
        ("🔗", "Data Integration",
         "Connect and combine multiple datasets."),
        ("📊", "Smart Analytics",
         "Discover patterns and business performance."),
        ("🧠", "Business Insights",
         "Generate meaningful insights automatically.")
    ]

    for col, (icon, title, description) in zip(
        [col1, col2, col3], features
    ):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    # Upload area
    st.markdown("""
    <div class="upload-heading">
        <h2>Get Started with YuHu</h2>
        <p>Upload your business datasets to begin your analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    new_files = st.file_uploader(
        "Choose your datasets",
        type=["csv", "xlsx", "xls", "json"],
        accept_multiple_files=True,
        help="Upload multiple CSV, Excel, or JSON files."
    )

    if new_files:
        st.session_state.uploaded_files = new_files
        st.rerun()

    st.stop()

else:
    uploaded_files = st.session_state.uploaded_files

    st.sidebar.header("Dataset Settings")

    new_files = st.sidebar.file_uploader(
        "Upload additional datasets",
        type=["csv", "xlsx", "xls", "json"],
        accept_multiple_files=True
    )

    if new_files:
        existing_names = {file.name for file in uploaded_files}

        for file in new_files:
            if file.name not in existing_names:
                uploaded_files.append(file)

        st.session_state.uploaded_files = uploaded_files
        st.rerun()

# -------------------- YUHU SIDEBAR NAVIGATION --------------------

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="padding: 8px 0;">
    <div style="
        color: #60A5FA;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;">
        YUHU NAVIGATION
    </div>
</div>
""", unsafe_allow_html=True)

navigation = {
    "🏠 Overview": "#overview",
    "📁 Data Management": "#data-management",
    "🔗 Data Integration": "#data-integration",
    "📊 Business Analytics": "#business-analytics",
    "📦 Inventory": "#inventory",
    "🧠 Business Insights": "#business-insights",
    "📥 Reports": "#reports",
}

for label, anchor in navigation.items():
    st.sidebar.markdown(
        f'<a href="{anchor}" target="_self" style="'
        'display:block; padding:10px 12px; margin:5px 0; '
        'background:#1E293B; color:#E2E8F0; '
        'text-decoration:none; border-radius:8px; '
        'font-size:14px;">'
        f'{label}</a>',
        unsafe_allow_html=True
    )

st.sidebar.markdown("---")



# -------------------- ALL DATASETS OVERVIEW --------------------
st.markdown(
    '<div id="overview"></div>'
    '<div id="data-management"></div>',
    unsafe_allow_html=True
)

st.subheader("📁 Uploaded Datasets Overview")

dataset_summary = []

for file in uploaded_files:
    try:
        temp_df = load_dataset(file.getvalue(), file.name)

        numeric_cols, categorical_cols, date_cols = detect_column_types(
            temp_df
        )

        dataset_summary.append({
            "Dataset": file.name,
            "Rows": len(temp_df),
            "Columns": len(temp_df.columns),
            "Numeric Columns": len(numeric_cols),
            "Categorical Columns": len(categorical_cols),
            "Date Columns": len(date_cols),
            "Missing Cells": int(temp_df.isna().sum().sum()),
            "Duplicate Rows": int(temp_df.duplicated().sum()),
            "Status": "Loaded" if not temp_df.empty else "Empty"
        })

    except Exception as error:
        dataset_summary.append({
            "Dataset": file.name,
            "Rows": 0,
            "Columns": 0,
            "Numeric Columns": 0,
            "Categorical Columns": 0,
            "Date Columns": 0,
            "Missing Cells": 0,
            "Duplicate Rows": 0,
            "Status": f"Error: {error}"
        })

summary_df = pd.DataFrame(dataset_summary)

st.dataframe(
    summary_df,
    use_container_width=True,
    hide_index=True
)

total_rows = int(summary_df["Rows"].sum())
total_files = len(uploaded_files)

col1, col2, col3 = st.columns(3)

col1.metric("Total Datasets", total_files)
col2.metric("Combined Record Count", f"{total_rows:,}")
col3.metric(
    "Total Columns Across Datasets",
    f"{int(summary_df['Columns'].sum()):,}"
)


st.divider()

# -------------------- AUTOMATIC DATA INTEGRATION --------------------
st.markdown('<div id="data-integration"></div>', unsafe_allow_html=True)
st.header("🔗 Automatic Data Integration")
st.caption(
    "Detect relationships between uploaded datasets and automatically "
    "combine compatible tables."
)

uploaded_datasets = {}

for file in uploaded_files:
    try:
        data = load_dataset(file.getvalue(), file.name)

        if not data.empty:
            dataset_name = file.name
            uploaded_datasets[dataset_name] = data

    except Exception as error:
        st.warning(f"Could not load {file.name}: {error}")

if len(uploaded_datasets) < 2:
    st.info("Upload at least two valid datasets to detect relationships.")

else:
    relationships = detect_all_relationships(uploaded_datasets)

    if relationships:
        relationship_view = pd.DataFrame([
            {
                key: value
                for key, value in item.items()
                if not key.startswith("_")
            }
            for item in relationships
        ])

        st.subheader("Detected Dataset Relationships")
        st.dataframe(
            relationship_view,
            use_container_width=True,
            hide_index=True
        )

        safe_count = sum(
            item["_safe"] for item in relationships
        )
        risky_count = len(relationships) - safe_count

        r1, r2 = st.columns(2)
        r1.metric("Safe Join Candidates", safe_count)
        r2.metric("Relationships Requiring Review", risky_count)

    else:
        st.warning(
            "No common columns were found between the uploaded datasets."
        )

    st.info(
        "The system will integrate validated one-to-one, one-to-many, "
        "and many-to-one relationships. Many-to-many joins are skipped."
    )

    if st.button(
        "⚙️ Run Automatic Integration",
        type="primary",
        key="run_auto_integration"
    ):
        try:
            integrated_df, integration_report, relationship_report = (
                integrate_uploaded_datasets(uploaded_datasets)
            )

            st.session_state["integrated_df"] = integrated_df
            st.session_state["integration_report"] = integration_report
            st.session_state["relationship_report"] = relationship_report

            st.success("Automatic integration completed.")

        except Exception as error:
            st.error(f"Integration failed: {error}")

    if "integrated_df" in st.session_state:
        integrated_df = st.session_state["integrated_df"]
        integration_report = st.session_state["integration_report"]

        st.subheader("Integration Results")

        a, b, c = st.columns(3)
        a.metric("Integrated Records", f"{len(integrated_df):,}")
        b.metric("Integrated Columns", f"{len(integrated_df.columns):,}")
        c.metric(
            "Datasets Integrated",
            int((integration_report["Status"] == "Integrated").sum()) + 1
        )

        st.subheader("Integration Report")
        st.dataframe(
            integration_report,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Integrated Dataset Preview")
        st.dataframe(
            integrated_df.head(100),
            use_container_width=True,
            hide_index=True
        )
        # -------------------- INTEGRATED DATASET ANALYTICS --------------------

st.divider()
st.markdown('<div id="business-analytics"></div>', unsafe_allow_html=True)
st.header("📊 Integrated Business Analytics")

integrated_df = st.session_state.get("integrated_df")

if integrated_df is None:
    st.warning("Please run Automatic Integration first.")
    st.stop()

analytics_df = integrated_df.copy()

# Convert business measure columns to numeric.
for col in ["quantity", "unit_price", "unit_cost", "stock_quantity",
            "reorder_level"]:
    if col in analytics_df.columns:
        analytics_df[col] = pd.to_numeric(
            analytics_df[col], errors="coerce"
        )

# Calculate revenue and profit when the required columns exist.
if {"quantity", "unit_price"}.issubset(analytics_df.columns):
    analytics_df["Total Revenue"] = (
        analytics_df["quantity"] * analytics_df["unit_price"]
    )

if {"quantity", "unit_price", "unit_cost"}.issubset(analytics_df.columns):
    analytics_df["Gross Profit"] = (
        analytics_df["quantity"]
        * (analytics_df["unit_price"] - analytics_df["unit_cost"])
    )

# -------------------- INTERACTIVE FILTERS --------------------

st.divider()
st.subheader("🎛️ Interactive Dashboard Filters")

filter_cols = st.columns(4)

# Date range filter
if "order_date" in analytics_df.columns:
    analytics_df["order_date"] = pd.to_datetime(
        analytics_df["order_date"], errors="coerce"
    )

    valid_dates = analytics_df["order_date"].dropna()

    if not valid_dates.empty:
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        with filter_cols[0]:
            selected_dates = st.date_input(
                "Order Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="analytics_date_filter"
            )

        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
            start_date, end_date = selected_dates

            analytics_df = analytics_df[
                analytics_df["order_date"].dt.date.between(
                    start_date, end_date
                )
            ]

# Categorical filters
filter_config = [
    ("sales_channel", "Sales Channel", filter_cols[1]),
    ("category", "Product Category", filter_cols[2]),
    ("payment_status", "Payment Status", filter_cols[3]),
]

for column, label, container in filter_config:
    if column in analytics_df.columns:

        missing_label = "Not available"

        display_values = (
            analytics_df[column]
            .astype("string")
            .fillna(missing_label)
        )

        options = sorted(display_values.unique().tolist())

        with container:
            selected_values = st.multiselect(
                label,
                options=options,
                default=options,
                key=f"analytics_filter_{column}"
            )

        analytics_df = analytics_df[
            display_values.isin(selected_values)
        ]

st.caption(
    f"Showing {len(analytics_df):,} records after applying filters."
)

if analytics_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# -------------------- DYNAMIC BUSINESS KPIs --------------------

st.subheader("Key Business Performance Indicators")

total_records = len(analytics_df)

total_units = (
    analytics_df["quantity"].sum()
    if "quantity" in analytics_df.columns else 0
)

total_revenue = (
    analytics_df["Total Revenue"].sum()
    if "Total Revenue" in analytics_df.columns else 0
)

total_profit = (
    analytics_df["Gross Profit"].sum()
    if "Gross Profit" in analytics_df.columns else 0
)

if "sale_id" in analytics_df.columns:
    total_orders = analytics_df["sale_id"].nunique()
else:
    total_orders = total_records

average_order_value = (
    total_revenue / total_orders if total_orders else 0
)

profit_margin = (
    (total_profit / total_revenue) * 100
    if total_revenue else 0
)

k1, k2, k3 = st.columns(3)
k4, k5, k6 = st.columns(3)

k1.metric("Sales Records", f"{total_records:,}")
k2.metric("Total Orders", f"{total_orders:,}")
k3.metric("Units Sold", f"{total_units:,.0f}")

k4.metric("Total Revenue", metric_format(total_revenue))
k5.metric("Gross Profit", metric_format(total_profit))
k6.metric("Profit Margin", f"{profit_margin:.2f}%")

st.metric(
    "Average Order Value",
    metric_format(average_order_value)
)

# -------------------- SALES ANALYSIS --------------------

st.divider()
st.subheader("Sales Performance Analysis")

if {"sales_channel", "Total Revenue"}.issubset(analytics_df.columns):

    channel_data = (
        analytics_df.groupby("sales_channel", dropna=False)
        ["Total Revenue"]
        .sum()
        .reset_index()
        .sort_values("Total Revenue", ascending=False)
    )

    fig = px.bar(
        channel_data,
        x="sales_channel",
        y="Total Revenue",
        title="Revenue by Sales Channel",
        text_auto=".2s"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------- CATEGORY ANALYSIS --------------------

if {"category", "Total Revenue"}.issubset(analytics_df.columns):

    category_data = (
        analytics_df.groupby("category", dropna=False)
        ["Total Revenue"]
        .sum()
        .reset_index()
        .sort_values("Total Revenue", ascending=False)
    )

    fig = px.pie(
        category_data,
        names="category",
        values="Total Revenue",
        title="Revenue Distribution by Product Category",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------- MONTHLY SALES TREND --------------------

if {"order_date", "Total Revenue"}.issubset(analytics_df.columns):

    trend_data = analytics_df.copy()

    trend_data["order_date"] = pd.to_datetime(
        trend_data["order_date"], errors="coerce"
    )

    trend_data = trend_data.dropna(subset=["order_date"])

    if not trend_data.empty:

        trend_data["Month"] = (
            trend_data["order_date"].dt.to_period("M").astype(str)
        )

        monthly_sales = (
            trend_data.groupby("Month")["Total Revenue"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly_sales,
            x="Month",
            y="Total Revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )

        st.plotly_chart(fig, use_container_width=True)

# -------------------- INVENTORY ANALYSIS --------------------

if {"stock_quantity", "reorder_level"}.issubset(analytics_df.columns):

    st.divider()
    st.markdown('<div id="inventory"></div>', unsafe_allow_html=True)
    st.subheader("Inventory Analysis")

    low_stock = analytics_df[
        analytics_df["stock_quantity"] <= analytics_df["reorder_level"]
    ]

    inventory_col1, inventory_col2 = st.columns(2)

    inventory_col1.metric(
        "Low Stock Records",
        f"{len(low_stock):,}"
    )

    inventory_col2.metric(
        "Total Stock Available",
        f"{analytics_df['stock_quantity'].sum():,.0f}"
    )

    if "product_name" in analytics_df.columns and not low_stock.empty:
        st.warning("Products requiring stock replenishment")

        st.dataframe(
            low_stock[
                ["product_name", "stock_quantity", "reorder_level"]
            ].drop_duplicates(),
            use_container_width=True,
            hide_index=True
        )
       # -------------------- AUTOMATIC BUSINESS INSIGHTS --------------------

st.divider()
st.markdown('<div id="business-insights"></div>', unsafe_allow_html=True)
st.header("🧠 Automatic Business Insights")

insights = []

# 1. Top-performing product
if {"product_name", "Total Revenue"}.issubset(analytics_df.columns):

    product_performance = (
        analytics_df.groupby("product_name")["Total Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    if not product_performance.empty:
        top_product = product_performance.index[0]
        top_revenue = product_performance.iloc[0]

        insights.append(
            f"🏆 **Top Product:** {top_product} generated "
            f"{metric_format(top_revenue)} in revenue."
        )

# 2. Best sales channel
if {"sales_channel", "Total Revenue"}.issubset(analytics_df.columns):

    channel_performance = (
        analytics_df.groupby("sales_channel")["Total Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    if not channel_performance.empty:
        best_channel = channel_performance.index[0]

        insights.append(
            f"🏪 **Best Sales Channel:** {best_channel} "
            f"generated the highest revenue."
        )

# 3. Highest-performing category
if {"category", "Total Revenue"}.issubset(analytics_df.columns):

    category_performance = (
        analytics_df.groupby("category")["Total Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    if not category_performance.empty:
        best_category = category_performance.index[0]

        insights.append(
            f"📊 **Top Category:** {best_category} "
            f"is the highest-revenue product category."
        )

# 4. Overall profit performance
if {"Total Revenue", "Gross Profit"}.issubset(analytics_df.columns):

    revenue = analytics_df["Total Revenue"].sum()
    profit = analytics_df["Gross Profit"].sum()

    if revenue > 0:
        margin = (profit / revenue) * 100

        insights.append(
            f"💰 **Profitability:** The gross profit margin "
            f"is {margin:.2f}%."
        )

# 5. Inventory alerts
if {"stock_quantity", "reorder_level"}.issubset(analytics_df.columns):

    product_key = (
        "product_id"
        if "product_id" in analytics_df.columns
        else "product_name"
    )

    inventory_data = analytics_df.drop_duplicates(
        subset=[product_key]
    )

    low_stock_count = int(
        (
            inventory_data["stock_quantity"]
            <= inventory_data["reorder_level"]
        ).sum()
    )

    insights.append(
        f"⚠️ **Inventory Alert:** {low_stock_count} unique products "
        "are at or below their reorder levels."
    )

# Display insights
if insights:
    for insight in insights:
        st.info(insight)
else:
    st.warning("Not enough information to generate business insights.")

# REPORTS SECTION
st.markdown('<div id="reports"></div>', unsafe_allow_html=True)
st.subheader("📥 Reports")

st.download_button(
    "⬇️ Download Integrated Dataset",
    data=integrated_df.to_csv(index=False).encode("utf-8"),
    file_name="integrated_dataset.csv",
    mime="text/csv",
    key="download_integrated_dataset"
)

st.download_button(
    "⬇️ Download Integration Report",
    data=integration_report.to_csv(index=False).encode("utf-8"),
    file_name="integration_report.csv",
    mime="text/csv",
    key="download_integration_report"
)

st.divider()

# Allow users to switch between uploaded datasets.
dataset_options = [
    f"{i + 1}. {file.name}"
    for i, file in enumerate(uploaded_files)
]

selected_dataset = st.sidebar.selectbox(
    "Select dataset to analyze",
    dataset_options
)

selected_index = dataset_options.index(selected_dataset)
uploaded_file = uploaded_files[selected_index]

st.sidebar.success(f"Selected: {uploaded_file.name}")
st.sidebar.caption(
    f"{len(uploaded_files)} dataset(s) uploaded"
)


# -------------------- LOAD AND PREPARE DATA --------------------
try:
    df = load_dataset(uploaded_file.getvalue(), uploaded_file.name)
    if df.empty:
        st.warning("The uploaded dataset contains no records.")
        st.stop()

    # Give duplicate column names unique labels to prevent ambiguous chart behaviour.
    if df.columns.duplicated().any():
        new_columns = []
        seen = {}
        for column in df.columns:
            label = str(column)
            seen[label] = seen.get(label, 0) + 1
            new_columns.append(label if seen[label] == 1 else f"{label}_{seen[label]}")
        df.columns = new_columns

    numeric_columns, categorical_columns, date_columns = detect_column_types(df)

    # Convert date-like columns for charts while preserving the uploaded data in the view.
    chart_df = df.copy()
    for col in date_columns:
        chart_df[col] = pd.to_datetime(chart_df[col], errors="coerce")

    st.sidebar.success(f"Loaded: {uploaded_file.name}")
    st.sidebar.caption(f"{len(df):,} rows × {len(df.columns):,} columns")

    # -------------------- TOP-LEVEL KPIs --------------------
    st.subheader("Dataset Overview")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Records", f"{len(df):,}")
    kpi2.metric("Total Columns", f"{len(df.columns):,}")
    kpi3.metric("Numeric Columns", f"{len(numeric_columns):,}")
    kpi4.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")

    # -------------------- DYNAMIC BUSINESS METRICS --------------------
    st.subheader("Automatically Generated Key Metrics")
    measure_col = choose_measure_column(numeric_columns)

    if measure_col:
        metric_values = pd.to_numeric(df[measure_col], errors="coerce").dropna()
        if not metric_values.empty:
            sum_metric = any(
                word in str(measure_col).lower()
                for word in ("revenue", "sales", "profit", "amount", "cost",
                             "expense", "income", "quantity", "units", "orders")
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"{'Total' if sum_metric else 'Sum of'} {measure_col}", metric_format(metric_values.sum()))
            m2.metric(f"Average {measure_col}", metric_format(metric_values.mean()))
            m3.metric(f"Median {measure_col}", metric_format(metric_values.median()))
            m4.metric(f"Maximum {measure_col}", metric_format(metric_values.max()))
            st.caption(
                f"These metrics were selected automatically using `{measure_col}`. "
                "They are generic statistical indicators; interpret them according to your dataset's meaning."
            )
    else:
        st.info("No numeric columns were detected, so numeric KPI cards cannot be generated for this dataset.")

    # -------------------- TABS --------------------
    overview, quality, visualization, data_view = st.tabs(
        ["📈 Overview", "🧹 Data Quality", "📊 Visualizations", "📋 Explore Data"]
    )

    # -------------------- OVERVIEW --------------------
    with overview:
        st.subheader("Automatic Statistical Summary")
        if numeric_columns:
            st.dataframe(
                df[numeric_columns].describe().T,
                use_container_width=True,
            )
        else:
            st.info("No numeric columns were detected.")

        st.subheader("Column Information")
        column_info = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Missing Values": df.isna().sum().values,
            "Missing Percentage": (df.isna().mean().values * 100).round(2),
            "Unique Values": df.nunique(dropna=True).values,
        })
        st.dataframe(column_info, use_container_width=True, hide_index=True)

        st.subheader("Automatic Insights")
        for insight in build_automatic_insights(
            chart_df, numeric_columns, categorical_columns, date_columns
        ):
            st.markdown(f"- {insight}")

    # -------------------- DATA QUALITY --------------------
    with quality:
        st.subheader("Data Quality Report")
        missing = df.isna().sum()
        duplicate_count = int(df.duplicated().sum())

        q1, q2, q3 = st.columns(3)
        q1.metric("Missing Cells", f"{int(missing.sum()):,}")
        q2.metric("Duplicate Rows", f"{duplicate_count:,}")
        q3.metric("Complete Cells", f"{int(df.notna().sum().sum()):,}")

        missing_report = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Missing Values": missing.values,
            "Missing Percentage": (missing.values / len(df) * 100).round(2),
        }).sort_values("Missing Values", ascending=False)
        st.dataframe(missing_report, use_container_width=True, hide_index=True)

        st.subheader("Potential Numeric Outliers")
        if numeric_columns:
            outlier_rows = []
            for col in numeric_columns:
                series = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(series) < 4 or series.nunique() < 2:
                    continue
                q1v, q3v = series.quantile([0.25, 0.75])
                iqr = q3v - q1v
                count = int(((series < q1v - 1.5 * iqr) | (series > q3v + 1.5 * iqr)).sum())
                outlier_rows.append({"Column": col, "Potential Outliers": count})
            if outlier_rows:
                st.dataframe(
                    pd.DataFrame(outlier_rows).sort_values("Potential Outliers", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("There is not enough variation in the numeric columns to calculate outliers.")
        else:
            st.info("No numeric columns were detected.")

        if st.button("Remove Duplicate Rows", key="remove_duplicates"):
            cleaned_df = df.drop_duplicates()
            st.session_state["cleaned_df"] = cleaned_df
            st.success(
                f"Removed {len(df) - len(cleaned_df):,} duplicate rows. "
                "The cleaned dataset is available in Explore Data."
            )

    # Use cleaned data if the user has chosen to remove duplicates.
    active_df = st.session_state.get("cleaned_df", df)
    active_numeric, active_categorical, active_dates = detect_column_types(active_df)
    active_chart_df = active_df.copy()
    for col in active_dates:
        active_chart_df[col] = pd.to_datetime(active_chart_df[col], errors="coerce")

    # -------------------- VISUALIZATIONS --------------------
    with visualization:
        st.subheader("Automatic Visualizations")
        st.caption("The charts below are selected from the columns detected in your dataset.")

        # Chart 1: automatic categorical distribution, otherwise numeric distribution.
        if active_categorical:
            category_col = active_categorical[0]
            counts = (
                active_df[category_col].fillna("Missing").astype(str)
                .value_counts().head(20)
                .rename_axis(category_col).reset_index(name="Count")
            )
            fig = px.bar(
                counts, x=category_col, y="Count",
                title=f"Most Common Values in {category_col}",
            )
            st.plotly_chart(fig, use_container_width=True)
        elif active_numeric:
            first_num = active_numeric[0]
            fig = px.histogram(
                active_df, x=first_num, marginal="box",
                title=f"Distribution of {first_num}",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Chart 2: numeric measure by category.
        if active_categorical and active_numeric:
            category_col = active_categorical[0]
            measure = choose_measure_column(active_numeric)
            grouped = (
                active_df.groupby(category_col, dropna=False)[measure]
                .mean().reset_index()
                .sort_values(measure, ascending=False).head(20)
            )
            grouped[category_col] = grouped[category_col].astype(str)
            fig = px.bar(
                grouped, x=category_col, y=measure,
                title=f"Average {measure} by {category_col}",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Chart 3: trend over time.
        if active_dates and active_numeric:
            date_col = active_dates[0]
            measure = choose_measure_column(active_numeric)
            trend_data = active_chart_df[[date_col, measure]].dropna().copy()
            if not trend_data.empty:
                trend_data = (
                    trend_data.groupby(date_col, as_index=False)[measure]
                    .sum().sort_values(date_col)
                )
                fig = px.line(
                    trend_data, x=date_col, y=measure, markers=True,
                    title=f"{measure} Over Time",
                )
                st.plotly_chart(fig, use_container_width=True)

        # Chart 4: correlation heatmap.
        if len(active_numeric) >= 2:
            st.subheader("Relationships Between Numeric Variables")
            corr = active_df[active_numeric].corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="Numeric Correlation Heatmap",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Custom interactive chart builder.
        st.divider()
        st.subheader("Build a Custom Chart")
        chart_types = ["Bar chart", "Line chart", "Scatter plot", "Histogram", "Box plot"]
        chosen_chart = st.selectbox("Chart type", chart_types)

        x_options = list(active_df.columns)
        x_default = 0
        x_col = st.selectbox("X-axis / column", x_options, index=x_default, key="custom_x")

        y_col = None
        if chosen_chart in ["Bar chart", "Line chart", "Scatter plot", "Box plot"]:
            y_options = active_numeric or x_options
            y_col = st.selectbox("Y-axis / value", y_options, key="custom_y")

        if st.button("Generate Custom Chart"):
            if chosen_chart == "Bar chart":
                if y_col in active_numeric:
                    custom_data = active_df.groupby(x_col, dropna=False)[y_col].mean().reset_index()
                    custom_fig = px.bar(custom_data, x=x_col, y=y_col)
                else:
                    custom_data = active_df[x_col].fillna("Missing").astype(str).value_counts().head(30)
                    custom_fig = px.bar(x=custom_data.index, y=custom_data.values, labels={"x": x_col, "y": "Count"})
            elif chosen_chart == "Line chart":
                custom_fig = px.line(active_df, x=x_col, y=y_col)
            elif chosen_chart == "Scatter plot":
                custom_fig = px.scatter(active_df, x=x_col, y=y_col)
            elif chosen_chart == "Histogram":
                custom_fig = px.histogram(active_df, x=x_col, marginal="box")
            else:
                custom_fig = px.box(active_df, x=x_col, y=y_col)
            st.plotly_chart(custom_fig, use_container_width=True)

    # -------------------- DATA EXPLORER --------------------
    with data_view:
        st.subheader("Explore Dataset")
        search = st.text_input("Search across all columns")
        view_df = active_df.copy()

        if search:
            mask = view_df.astype(str).apply(
                lambda column: column.str.contains(
                    search, case=False, na=False, regex=False
                )
            ).any(axis=1)
            view_df = view_df[mask]

        st.caption(f"Showing {len(view_df):,} of {len(active_df):,} rows")
        st.dataframe(view_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Dataset as CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="analyzed_dataset.csv",
            mime="text/csv",
        )

        report = (
            f"Dataset: {uploaded_file.name}\n"
            f"Rows: {len(active_df)}\n"
            f"Columns: {len(active_df.columns)}\n"
            f"Missing cells: {int(active_df.isna().sum().sum())}\n"
            f"Duplicate rows: {int(active_df.duplicated().sum())}\n"
            f"Numeric columns: {', '.join(active_numeric) if active_numeric else 'None'}\n"
            f"Categorical columns: {', '.join(active_categorical) if active_categorical else 'None'}\n"
            f"Date columns: {', '.join(active_dates) if active_dates else 'None'}\n"
        )
        st.download_button(
            "Download Analysis Summary",
            data=report.encode("utf-8"),
            file_name="dataset_analysis_summary.txt",
            mime="text/plain",
        )

except Exception as error:
    st.error(f"Unable to process this dataset: {error}")
    st.info(
        "Check that the file is valid and that the required packages are installed. "
        "For Excel files, pandas may require openpyxl."
    )