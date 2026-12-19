import sqlite3
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Hotel Booking Analytics", layout="wide")
st.title("Hotel Booking Cancellation Predictor & Guest Segmentation")


OUTPUT_DIR = Path("output")
DB_PATH = OUTPUT_DIR / "hotel_data.db"


@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT h.hotel_name, b.is_canceled, b.lead_time, b.total_nights,
               b.total_guests, b.adr, b.market_segment, b.deposit_type,
               b.customer_type, b.total_of_special_requests,
               w.temp_max, w.precipitation
        FROM bookings b
        JOIN hotels h ON b.hotel_id = h.hotel_id
        LEFT JOIN weather w ON b.hotel_id = w.hotel_id AND b.arrival_date = w.date;
    """, conn)
    conn.close()
    return df


@st.cache_resource
def load_models():
    clf = joblib.load(OUTPUT_DIR / "cancellation_model.joblib")
    cluster_summary = pd.read_csv(OUTPUT_DIR / "cluster_summary.csv")
    return clf, cluster_summary


df = load_data()
clf, cluster_summary = load_models()

tab1, tab2, tab3 = st.tabs(["Overview & Weather", "Guest Clusters", "Cancellation Predictor"])

with tab1:
    st.subheader("Data Exploration & Weather Impact")

    # 1. KPI Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Bookings", f"{len(df):,}")
    col2.metric("Overall Cancellation Rate", f"{df['is_canceled'].mean() * 100:.1f}%")
    col3.metric("Avg. Daily Rate (ADR)", f"€{df['adr'].mean():.2f}")

    st.divider()

    # 2. Row 1: Hotel Comparison & Weather Impact
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Cancellation Rate by Hotel**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(data=df, x="hotel_name", y="is_canceled", ax=ax, palette="Set2", errorbar=None)
        ax.set_ylabel("Cancellation Rate")
        ax.set_xlabel("")
        ax.set_ylim(0, 0.5)
        st.pyplot(fig)

    with c2:
        st.markdown("**Rainy (>1mm) vs. Dry Day Cancellations**")
        df["is_rainy"] = df["precipitation"].apply(lambda x: "Rainy (>1mm)" if x > 1 else "Dry (≤1mm)")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(data=df, x="is_rainy", y="is_canceled", ax=ax, palette="Blues", errorbar=None)
        ax.set_ylabel("Cancellation Rate")
        ax.set_xlabel("")
        ax.set_ylim(0, 0.5)
        st.pyplot(fig)

    # 3. Row 2: Lead Time Distribution & Market Segment
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Lead Time Distribution (Canceled vs. Not Canceled)**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.histplot(
            data=df,
            x="lead_time",
            hue="is_canceled",
            bins=30,
            element="step",
            stat="density",
            common_norm=False,
            palette={0: "#4CAF50", 1: "#F44336"},
            ax=ax,
        )
        ax.set_xlabel("Lead Time (days)")
        ax.set_ylabel("Density")
        ax.legend(title="Status", labels=["Canceled", "Not Canceled"])
        st.pyplot(fig)

    with c4:
        st.markdown("**Cancellation Rate by Market Segment**")
        seg_order = df.groupby("market_segment")["is_canceled"].mean().sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(
            data=df,
            x="is_canceled",
            y="market_segment",
            order=seg_order,
            palette="viridis",
            errorbar=None,
            ax=ax,
        )
        ax.set_xlabel("Cancellation Rate")
        ax.set_ylabel("")
        st.pyplot(fig)

    # 4. Row 3: Price (ADR) Distribution
    st.markdown("**Average Daily Rate (ADR) Distribution (Capped at €400 for Readability)**")
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.boxplot(
        data=df[df["adr"] <= 400],
        x="hotel_name",
        y="adr",
        hue="is_canceled",
        palette={0: "#4CAF50", 1: "#F44336"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("ADR (€)")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, title="Status", labels=["Not Canceled", "Canceled"])
    st.pyplot(fig)

with tab2:
    st.subheader("K-Means Guest Profiles (k = 3)")
    st.dataframe(cluster_summary, use_container_width=True)
    st.info(
        "Each row shows the average booking behavior and cancellation rate for one guest cluster. "
        "Use these numbers to label your groups (e.g., Early-Bird Planners vs. Last-Minute Travelers)."
    )

with tab3:
    st.subheader("Predict Cancellation Risk for a New Booking")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        hotel_name = c1.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        lead_time = c1.slider("Lead Time (days before arrival)", 0, 365, 45)
        total_nights = c1.slider("Total Nights", 1, 14, 3)
        total_guests = c1.slider("Total Guests", 1, 6, 2)

        adr = c2.slider("Average Daily Rate (€)", 0, 400, 100)
        special_req = c2.slider("Special Requests", 0, 5, 1)
        prev_cancel = c2.slider("Previous Cancellations", 0, 5, 0)
        market_segment = c2.selectbox("Market Segment", sorted(df["market_segment"].unique()))

        deposit_type = c3.selectbox("Deposit Type", sorted(df["deposit_type"].unique()))
        customer_type = c3.selectbox("Customer Type", sorted(df["customer_type"].unique()))
        temp_max = c3.slider("Forecast Max Temp (°C)", 5, 42, 22)
        precipitation = c3.slider("Forecast Rain (mm)", 0.0, 30.0, 0.0)
        wind_max = c3.slider("Forecast Max Wind (km/h)", 0, 60, 15)

        submitted = st.form_submit_button("Predict Cancellation Risk")

    if submitted:
        input_df = pd.DataFrame([{
            "hotel_name": hotel_name,
            "lead_time": lead_time,
            "total_nights": total_nights,
            "total_guests": total_guests,
            "adr": adr,
            "total_of_special_requests": special_req,
            "previous_cancellations": prev_cancel,
            "market_segment": market_segment,
            "deposit_type": deposit_type,
            "customer_type": customer_type,
            "temp_max": temp_max,
            "precipitation": precipitation,
            "wind_max": wind_max,
        }])
        prob = clf.predict_proba(input_df)[0][1]
        pred = clf.predict(input_df)[0]
        if pred == 1:
            st.error(f"High Risk of Cancellation — Probability: **{prob * 100:.1f}%**")
        else:
            st.success(f"Likely to Keep Booking — Cancellation Probability: **{prob * 100:.1f}%**")