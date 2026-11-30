import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from sklearn.cluster import KMeans

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LA Crime Analysis Dashboard",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load model & data ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = pickle.load(open("model/model.pkl", "rb"))
    encoder = pickle.load(open("model/encoder.pkl", "rb"))
    kmeans  = pickle.load(open("model/kmeans.pkl", "rb")) if os.path.exists("model/kmeans.pkl") else None
    return model, encoder, kmeans

@st.cache_data
def load_data():
    df = pd.read_csv("data/crime_data.csv")
    
    # Filter out missing or (0, 0) dummy coordinates so the map centers properly
    df = df[(df["Latitude"] > 33.0) & (df["Latitude"] < 35.0) & 
            (df["Longitude"] > -119.5) & (df["Longitude"] < -117.0)].copy()

    df["Date_Reported"] = pd.to_datetime(df["Date_Reported"])
    df["month"] = df["Date_Reported"].dt.month
    df["hour"]  = df["Date_Reported"].dt.hour
    df["day"]   = df["Date_Reported"].dt.dayofweek

    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    df["Zone"] = kmeans.fit_predict(df[["Latitude", "Longitude"]])
    return df

model, encoder, kmeans_model = load_model()
df = load_data()

# ── Crime category colours ────────────────────────────────────────────────────
CRIME_COLOURS = {
    "Property Crimes":               "#3498db",
    "Violent Crimes":                "#e74c3c",
    "Crimes against Public Order":   "#f39c12",
    "Fraud and White-Collar Crimes": "#9b59b6",
}

def crime_badge(label: str) -> str:
    colour = CRIME_COLOURS.get(label, "#2ecc71")
    return f"""
    <div style="
        background-color:{colour}22;
        border-left: 6px solid {colour};
        border-radius: 8px;
        padding: 16px 20px;
        font-size: 22px;
        font-weight: 700;
        color: {colour};
        margin-top: 10px;
    ">
        🔎 &nbsp; {label}
    </div>"""

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/LAPD_badge.svg/180px-LAPD_badge.svg.png", width=80)
    st.title("🚔 LA Crime Dashboard")
    st.markdown("**Los Angeles Police Department**  \nCrime data explorer & predictor")
    st.divider()

    st.subheader("📌 Navigation")
    page = st.radio(
        "Go to section",
        ["📊 Overview", "🗺️ Crime Maps", "🤖 Predict Crime"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption(f"📂 Dataset: {len(df):,} crime records")
    st.caption("📍 Area: Los Angeles, CA")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 Crime Overview — Los Angeles")
    st.markdown("High-level statistics and trends across all recorded crimes.")
    st.divider()

    # ── KPI cards ────────────────────────────────────────────────────────────
    total      = len(df)
    categories = df["Crime_Category"].nunique()
    top_crime  = df["Crime_Category"].value_counts().idxmax()
    top_zone   = df["Zone"].value_counts().idxmax()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Crimes",      f"{total:,}")
    k2.metric("Crime Categories",  categories)
    k3.metric("Most Common Crime", top_crime.split()[0] + "…")
    k4.metric("Busiest Zone",      f"Zone {top_zone}")

    st.divider()

    # ── Two charts side by side ───────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📅 Monthly Crime Trend")
        trend = df.groupby("month").size().reset_index(name="Count")
        trend["Month Name"] = trend["month"].map({
            1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
            7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"
        })
        fig_trend = px.line(
            trend, x="Month Name", y="Count",
            markers=True,
            color_discrete_sequence=["#3498db"]
        )
        fig_trend.update_layout(
            xaxis_title="Month", yaxis_title="Number of Crimes",
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="white", height=320
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader("🏷️ Crime by Category")
        cat_counts = df["Crime_Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_pie = px.pie(
            cat_counts, names="Category", values="Count",
            color="Category",
            color_discrete_map=CRIME_COLOURS,
            hole=0.4
        )
        fig_pie.update_layout(
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="white", height=320,
            legend=dict(orientation="v", x=1, y=0.5)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # ── Crime by Zone bar chart ───────────────────────────────────────────────
    st.subheader("🗂️ Crime Count by Zone")
    zone_counts = df.groupby(["Zone", "Crime_Category"]).size().reset_index(name="Count")
    fig_zone = px.bar(
        zone_counts, x="Zone", y="Count", color="Crime_Category",
        color_discrete_map=CRIME_COLOURS,
        barmode="stack",
        labels={"Zone": "Zone (0–5)", "Count": "Number of Crimes"},
    )
    fig_zone.update_layout(
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        font_color="white", height=350,
        xaxis=dict(tickmode="linear")
    )
    st.plotly_chart(fig_zone, use_container_width=True)

    st.divider()

    # ── Zone data table ───────────────────────────────────────────────────────
    st.subheader("🔍 Browse Crimes by Zone")
    selected_zone = st.selectbox(
        "Select a Zone to view its crime records:",
        sorted(df["Zone"].unique()),
        format_func=lambda z: f"Zone {z}"
    )
    zone_df = df[df["Zone"] == selected_zone][[
        "Date_Reported", "Crime_Category", "Latitude", "Longitude",
        "Area_Name", "Premise_Description", "Victim_Age", "Victim_Sex", "Zone"
    ]].reset_index(drop=True)

    st.markdown(f"**{len(zone_df):,} crimes in Zone {selected_zone}**")
    st.dataframe(zone_df, use_container_width=True, height=300)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CRIME MAPS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Crime Maps":
    st.title("🗺️ Crime Maps — Los Angeles")
    st.markdown("Visualise where crimes are concentrated across the city.")
    st.divider()

    tab_dot, tab_heat = st.tabs(["📍 Crime Dot Map", "🔥 Heat Map"])

    with tab_dot:
        st.subheader("📍 Crime Location Map")
        st.markdown("Every dot = one crime incident in Los Angeles, color-coded by category.")

        filter_dot_cat = st.multiselect(
            "Filter Dot Map by Category (leave empty = show all)",
            options=df["Crime_Category"].unique().tolist(),
            default=[],
            key="dot_map_filter"
        )
        dot_df = df if not filter_dot_cat else df[df["Crime_Category"].isin(filter_dot_cat)]

        map_df = dot_df.rename(columns={"Latitude": "lat", "Longitude": "lon"}).copy()
        map_df["color"] = map_df["Crime_Category"].map(CRIME_COLOURS).fillna("#3498db")

        # Color legend
        legend_cols = st.columns(4)
        for i, (cname, ccode) in enumerate(CRIME_COLOURS.items()):
            legend_cols[i].markdown(f"<span style='color:{ccode}; font-size:16px;'>●</span> **{cname}**", unsafe_allow_html=True)

        st.map(
            map_df[["lat", "lon", "color"]],
            latitude="lat",
            longitude="lon",
            color="color",
            size=15,
            zoom=10
        )

    with tab_heat:
        st.subheader("🔥 Crime Density Heat Map")
        st.markdown("""
        **Color Scale:** 
        🔵 **Low** &nbsp;→&nbsp; 🟢 **Moderate** &nbsp;→&nbsp; 🟠 **High** &nbsp;→&nbsp; 🔴 **Critical Hotspot**
        """)

        filter_cat = st.multiselect(
            "Filter by Crime Category (leave empty = show all)",
            options=df["Crime_Category"].unique().tolist(),
            default=[]
        )
        heat_df = df if not filter_cat else df[df["Crime_Category"].isin(filter_cat)]
        heat_data = heat_df[["Latitude", "Longitude"]].dropna().values.tolist()

        m = folium.Map(location=[34.05, -118.25], zoom_start=11, tiles="OpenStreetMap")
        HeatMap(
            heat_data,
            radius=18,
            blur=12,
            min_opacity=0.35,
            max_zoom=14,
            gradient={
                0.2: "#0000ff",  # Blue (low density)
                0.4: "#00ffff",  # Cyan
                0.6: "#00ff00",  # Green
                0.8: "#ffaa00",  # Orange (medium-high)
                1.0: "#ff0000"   # Red (hotspots / highest crime)
            }
        ).add_to(m)
        st_folium(m, width="100%", height=560)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT CRIME
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Predict Crime":
    st.title("🤖 Crime Type Predictor")
    st.markdown(
        "Enter a **location and time** in Los Angeles. "
        "The AI model will predict what type of crime is most likely to occur there."
    )
    st.divider()

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.subheader("📋 Enter Details")

        st.markdown("**📍 Location** *(LA coordinates)*")
        st.caption("LA Latitude range: 33.7 → 34.3  |  Longitude range: -118.7 → -118.1")
        lat = st.number_input("Latitude",  min_value=33.7, max_value=34.3,  value=34.05, step=0.001, format="%.4f")
        lon = st.number_input("Longitude", min_value=-118.7, max_value=-118.1, value=-118.25, step=0.001, format="%.4f")

        st.divider()
        st.markdown("**🕐 Time Details**")

        hour = st.slider(
            "Hour of Day",
            min_value=0, max_value=23, value=12,
            help="0 = Midnight, 6 = Early morning, 12 = Noon, 18 = Evening, 23 = Late night"
        )
        hour_label = {
            range(0,6):"🌙 Late Night", range(6,12):"🌅 Morning",
            range(12,18):"☀️ Afternoon", range(18,24):"🌆 Evening"
        }
        for r, label in hour_label.items():
            if hour in r:
                st.caption(f"Selected: **{label}** ({hour:02d}:00)")
                break

        day = st.select_slider(
            "Day of Week",
            options=list(range(7)),
            value=0,
            format_func=lambda d: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][d]
        )

        month = st.select_slider(
            "Month",
            options=list(range(1,13)),
            value=1,
            format_func=lambda m: ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][m-1]
        )

        st.divider()
        predict_btn = st.button("🔍 Predict Crime Type", use_container_width=True, type="primary")

    with col_result:
        st.subheader("🎯 Prediction Result")

        # Persist result in session state so it doesn't disappear
        if "last_prediction" not in st.session_state:
            st.session_state.last_prediction = None
        if "last_inputs" not in st.session_state:
            st.session_state.last_inputs = None

        if predict_btn:
            zone = int(kmeans_model.predict([[lat, lon]])[0]) if kmeans_model is not None else 0
            pred = model.predict([[lat, lon, hour, day, month, zone]])
            crime_name = encoder.inverse_transform(pred)[0]
            st.session_state.last_prediction = crime_name
            st.session_state.last_inputs = {
                "lat": lat, "lon": lon,
                "hour": hour, "day": day, "month": month
            }

        if st.session_state.last_prediction:
            inp = st.session_state.last_inputs
            day_names   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            crime = st.session_state.last_prediction

            st.markdown("**Input Summary**")
            st.markdown(f"""
| Parameter | Value |
|---|---|
| 📍 Location | `{inp['lat']:.4f}, {inp['lon']:.4f}` |
| 🕐 Hour | `{inp['hour']:02d}:00` |
| 📅 Day | `{day_names[inp['day']]}` |
| 🗓️ Month | `{month_names[inp['month']-1]}` |
""")
            st.divider()
            st.markdown("**Predicted Crime Type**")
            st.markdown(crime_badge(crime), unsafe_allow_html=True)

            st.divider()
            colour = CRIME_COLOURS.get(crime, "#2ecc71")
            cat_total = len(df[df["Crime_Category"] == crime])
            pct = round(cat_total / len(df) * 100, 1)
            st.markdown(f"**About this crime type:**")
            st.markdown(f"- Accounts for **{pct}%** of all LA crimes ({cat_total:,} records)")

            tips = {
                "Property Crimes":               "🔒 Secure your vehicle and valuables. Avoid leaving items visible in parked cars.",
                "Violent Crimes":                "⚠️ Stay in well-lit, populated areas. Be aware of your surroundings.",
                "Crimes against Public Order":   "👮 This area may have public disturbance activity. Stay calm and report suspicious behaviour.",
                "Fraud and White-Collar Crimes": "💳 Be cautious of scams and unsolicited offers. Verify identities before sharing information.",
            }
            st.info(tips.get(crime, "Stay alert and report suspicious activity."))

        else:
            st.markdown(
                """
                <div style="
                    border: 2px dashed #444;
                    border-radius:12px;
                    padding:40px;
                    text-align:center;
                    color:#888;
                    margin-top:20px;
                ">
                    <div style="font-size:48px">🤖</div>
                    <div style="font-size:18px; margin-top:10px">
                        Fill in the details on the left<br>and click <b>Predict Crime Type</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
