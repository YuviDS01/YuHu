import io
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -------------------- PAGE CONFIGURATION --------------------
st.set_page_config(
    page_title="Smart BI Platform",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Smart Business Intelligence Platform")
st.caption(
    "Upload a dataset to automatically discover statistics, data quality issues, "
    "key metrics, patterns, and interactive visualizations."
)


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
st.sidebar.header("Dataset Settings")
uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls", "json"],
    help="Supported formats: CSV, Excel, and JSON.",
)

if uploaded_file is None:
    st.info("Upload a CSV, Excel, or JSON file from the sidebar to begin.")
    st.markdown("### What this platform does")
    st.markdown(
        """
        - Automatically detects column types and dataset structure.
        - Generates general-purpose KPI cards and statistical summaries.
        - Identifies missing values, duplicates, correlations, and potential outliers.
        - Recommends useful charts based on the available data.
        - Supports filtering, searching, and downloading the analyzed dataset.
        """
    )
    st.stop()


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
