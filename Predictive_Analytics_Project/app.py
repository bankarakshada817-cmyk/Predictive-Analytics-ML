import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Predictive Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

    /* Main Background */
    .stApp {
        background: #0f172a;
    }

    /* Main content */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    /* Hero */
    .hero-box {
        background: linear-gradient(
            135deg,
            #1d4ed8,
            #4f46e5,
            #7c3aed
        );
        padding: 42px;
        border-radius: 24px;
        margin-bottom: 30px;
        box-shadow: 0px 15px 40px rgba(0,0,0,0.30);
    }

    .hero-title {
        color: white;
        font-size: 42px;
        font-weight: 800;
        margin: 0;
    }

    .hero-subtitle {
        color: #e0e7ff;
        font-size: 18px;
        margin-top: 10px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.15);
        color: white;
        padding: 8px 16px;
        border-radius: 30px;
        font-size: 14px;
        margin-bottom: 18px;
    }

    /* Section title */
    .section-title {
        color: #f8fafc;
        font-size: 27px;
        font-weight: 750;
        margin-top: 25px;
        margin-bottom: 18px;
    }

    /* Cards */
    div[data-testid="stMetric"] {
        background: #1e293b;
        border: 1px solid #334155;
        padding: 22px;
        border-radius: 18px;
        box-shadow: 0px 8px 25px rgba(0,0,0,0.18);
    }

    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 28px;
    }

    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #34d399 !important;
    }

    /* Normal text */
    p, label {
        color: #cbd5e1;
    }

    /* Headings */
    h1, h2, h3 {
        color: #f8fafc !important;
    }

    /* Prediction card */
    .prediction-card {
        background: linear-gradient(
            135deg,
            #059669,
            #10b981
        );
        padding: 35px;
        border-radius: 22px;
        text-align: center;
        box-shadow: 0px 15px 35px rgba(16,185,129,0.20);
        margin-top: 25px;
    }

    .prediction-label {
        color: #d1fae5;
        font-size: 18px;
    }

    .prediction-value {
        color: white;
        font-size: 45px;
        font-weight: 800;
        margin-top: 8px;
    }

    /* Info box */
    .info-box {
        background: #1e293b;
        border: 1px solid #334155;
        padding: 22px;
        border-radius: 18px;
        margin-top: 20px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #64748b;
        padding: 30px 0 10px 0;
    }

    /* Button */
    .stButton > button {
        width: 100%;
        border-radius: 12px;
        border: none;
        padding: 12px;
        font-weight: 700;
    }

    /* Download button */
    .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 700;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/Superstore.csv",
        encoding="latin1"
    )

    df["Order Date"] = pd.to_datetime(
        df["Order Date"]
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"]
    )

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month Name"] = df["Order Date"].dt.month_name()
    df["Quarter"] = df["Order Date"].dt.quarter

    return df


df = load_data()


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    with open(
        "models/sales_model.pkl",
        "rb"
    ) as file:

        model_data = pickle.load(file)

    return model_data["model"], model_data["features"]


model, features = load_model()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📈 Predictive Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "📈 Sales Trends",
        "🔮 Prediction",
        "📊 Business Analysis",
        "📋 Dataset"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "This application analyzes historical "
    "Superstore sales data and predicts "
    "future sales using Machine Learning."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built with Python • Pandas • Scikit-learn • Streamlit"
)


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">
            🚀 MACHINE LEARNING PROJECT
        </div>
        <div class="hero-title">
            Predictive Analytics Dashboard
        </div>
        <div class="hero-subtitle">
            Historical Sales Analysis & Future Trend Prediction
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">📊 Business Overview</div>',
        unsafe_allow_html=True
    )

    total_sales = df["Sales"].sum()

    total_profit = df["Profit"].sum()

    total_orders = df["Order ID"].nunique()

    total_customers = df["Customer ID"].nunique()

    total_products = df["Product ID"].nunique()

    avg_order_value = (
        total_sales / total_orders
    )


    # KPI ROW 1

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "💰 Total Sales",
            f"${total_sales:,.0f}"
        )

    with col2:

        st.metric(
            "💵 Total Profit",
            f"${total_profit:,.0f}"
        )

    with col3:

        st.metric(
            "🛒 Total Orders",
            f"{total_orders:,}"
        )

    with col4:

        st.metric(
            "👥 Customers",
            f"{total_customers:,}"
        )


    st.markdown("")


    # KPI ROW 2

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "📦 Products",
            f"{total_products:,}"
        )

    with col2:

        st.metric(
            "🧾 Average Order Value",
            f"${avg_order_value:,.2f}"
        )

    with col3:

        st.metric(
            "📅 Data Years",
            f"{df['Year'].nunique()}"
        )


    # ========================================================
    # MONTHLY SALES
    # ========================================================

    st.markdown(
        '<div class="section-title">📈 Sales Performance</div>',
        unsafe_allow_html=True
    )

    monthly_sales = (
        df.groupby(
            df["Order Date"].dt.to_period("M")
        )["Sales"]
        .sum()
        .reset_index()
    )

    monthly_sales["Order Date"] = (
        monthly_sales["Order Date"]
        .dt.to_timestamp()
    )

    fig = px.line(
        monthly_sales,
        x="Order Date",
        y="Sales",
        title="Monthly Sales Trend",
        markers=True
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font_color="#e5e7eb",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # ========================================================
    # CATEGORY + REGION
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🛍️ Sales by Category")

        category_sales = (
            df.groupby("Category")["Sales"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            category_sales,
            x="Category",
            y="Sales",
            title="Category Performance"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1e293b",
            plot_bgcolor="#1e293b"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with col2:

        st.subheader("🌎 Sales by Region")

        region_sales = (
            df.groupby("Region")["Sales"]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            region_sales,
            names="Region",
            values="Sales",
            title="Regional Sales Distribution",
            hole=0.45
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1e293b",
            font_color="#e5e7eb"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# SALES TRENDS
# ============================================================

elif page == "📈 Sales Trends":

    st.markdown(
        '<div class="section-title">📈 Historical Sales Trends</div>',
        unsafe_allow_html=True
    )

    # YEARLY SALES

    yearly_sales = (
        df.groupby("Year")["Sales"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        yearly_sales,
        x="Year",
        y="Sales",
        text_auto=".2s",
        title="Year-wise Sales"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # MONTHLY SALES

    monthly = (
        df.groupby(
            df["Order Date"].dt.to_period("M")
        )["Sales"]
        .sum()
        .reset_index()
    )

    monthly["Order Date"] = (
        monthly["Order Date"]
        .dt.to_timestamp()
    )

    fig = px.line(
        monthly,
        x="Order Date",
        y="Sales",
        markers=True,
        title="Monthly Sales Trend"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # PROFIT TREND

    monthly_profit = (
        df.groupby(
            df["Order Date"].dt.to_period("M")
        )["Profit"]
        .sum()
        .reset_index()
    )

    monthly_profit["Order Date"] = (
        monthly_profit["Order Date"]
        .dt.to_timestamp()
    )

    fig = px.line(
        monthly_profit,
        x="Order Date",
        y="Profit",
        markers=True,
        title="Monthly Profit Trend"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# PREDICTION
# ============================================================

elif page == "🔮 Prediction":

    st.markdown(
        '<div class="section-title">🔮 Future Sales Prediction</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Select a future date and the Machine Learning model "
        "will estimate the expected sales."
    )

    selected_date = st.date_input(
        "📅 Select Future Date"
    )

    st.write("")

    predict_button = st.button(
        "🚀 Predict Future Sales"
    )

    if predict_button:

        date = pd.Timestamp(
            selected_date
        )

        year = date.year

        month = date.month

        day = date.day

        quarter = date.quarter

        day_of_week = date.dayofweek

        last_date = df["Order Date"].max()

        days_difference = (
            date - last_date
        ).days

        time_index = (
            len(df)
            + max(0, days_difference)
        )

        input_data = pd.DataFrame(
            [[
                year,
                month,
                day,
                quarter,
                day_of_week,
                time_index
            ]],
            columns=features
        )

        prediction = model.predict(
            input_data
        )[0]

        if prediction < 0:

            prediction = 0


        st.markdown(
            f"""
            <div class="prediction-card">

                <div class="prediction-label">
                    Estimated Sales
                </div>

                <div class="prediction-value">
                    ${prediction:,.2f}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        st.success(
            f"Forecast generated for "
            f"{date.strftime('%d %B %Y')}"
        )


    # Historical reference

    st.markdown("---")

    st.subheader("📊 Historical Sales Reference")

    avg_sales = df["Sales"].mean()

    max_sales = df["Sales"].max()

    min_sales = df["Sales"].min()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Average Sale",
            f"${avg_sales:,.2f}"
        )

    with col2:

        st.metric(
            "Highest Sale",
            f"${max_sales:,.2f}"
        )

    with col3:

        st.metric(
            "Lowest Sale",
            f"${min_sales:,.2f}"
        )


# ============================================================
# BUSINESS ANALYSIS
# ============================================================

elif page == "📊 Business Analysis":

    st.markdown(
        '<div class="section-title">📊 Business Intelligence</div>',
        unsafe_allow_html=True
    )


    # CATEGORY ANALYSIS

    category_analysis = (
        df.groupby("Category")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Quantity=("Quantity", "sum")
        )
        .reset_index()
    )

    category_analysis = category_analysis.sort_values(
        "Sales",
        ascending=False
    )


    st.subheader("🛍️ Category Performance")

    st.dataframe(
        category_analysis,
        use_container_width=True,
        hide_index=True
    )


    # SUB CATEGORY

    st.subheader("🏆 Top 10 Sub-Categories")

    subcategory = (
        df.groupby("Sub-Category")["Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        subcategory,
        x="Sales",
        y="Sub-Category",
        orientation="h",
        title="Top 10 Sub-Categories by Sales"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # REGION ANALYSIS

    st.subheader("🌎 Regional Performance")

    region_analysis = (
        df.groupby("Region")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Quantity=("Quantity", "sum")
        )
        .reset_index()
    )

    st.dataframe(
        region_analysis,
        use_container_width=True,
        hide_index=True
    )


    # SEGMENT

    st.subheader("👥 Customer Segment")

    segment_sales = (
        df.groupby("Segment")["Sales"]
        .sum()
        .reset_index()
    )

    fig = px.pie(
        segment_sales,
        names="Segment",
        values="Sales",
        title="Sales by Customer Segment",
        hole=0.45
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1e293b"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# DATASET
# ============================================================

elif page == "📋 Dataset":

    st.markdown(
        '<div class="section-title">📋 Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Rows",
            f"{df.shape[0]:,}"
        )

    with col2:

        st.metric(
            "Columns",
            df.shape[1]
        )

    with col3:

        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )


    st.subheader("🔎 Search Dataset")

    search = st.text_input(
        "Search by Customer, City, Product or Category"
    )

    if search:

        filtered_df = df[
            df.astype(str)
            .apply(
                lambda row:
                row.str.contains(
                    search,
                    case=False,
                    na=False
                ).any(),
                axis=1
            )
        ]

    else:

        filtered_df = df


    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=500,
        hide_index=True
    )


    # STATISTICS

    st.subheader("📊 Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


    # DOWNLOAD

    csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Dataset",
        data=csv,
        file_name="superstore_analysis.csv",
        mime="text/csv"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <b>Predictive Analytics Using Historical Data</b>
        <br>
        Sales Forecasting • Machine Learning • Data Visualization
        <br><br>
        Python | Pandas | Scikit-learn | Plotly | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)