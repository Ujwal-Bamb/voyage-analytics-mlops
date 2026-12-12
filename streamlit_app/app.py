
"""Voyage Analytics — Premium Travel Intelligence Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from streamlit_app.recommender import (
    get_non_identifying_user_options,
    get_recommendations_for_ui,
    load_recommender_and_datasets,
)

st.set_page_config(
    page_title="Voyage Analytics | Travel Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# DESIGN SYSTEM
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Use more of the available screen width */
div[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D35 0%, #172D4D 100%);
    min-width: 260px;
}

section[data-testid="stSidebar"] * {
    color: #EAF1FA !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.045);
    border-radius: 9px;
    padding: 10px 12px;
    margin-bottom: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.13);
}

/* Typography */
h1 {
    color: #132743 !important;
    font-weight: 800 !important;
    letter-spacing: -1.2px;
}

h2, h3 {
    color: #172D4D !important;
    font-weight: 700 !important;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #12243F 0%, #1C4770 65%, #247D91 100%);
    padding: 34px 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 26px;
    box-shadow: 0 12px 30px rgba(20, 50, 85, 0.13);
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    margin: 0 0 10px 0;
}

.hero p {
    color: #D8E7F5;
    font-size: 15px;
    margin: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    color: #EAF8FF;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    margin-bottom: 14px;
}

/* KPI cards */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E7EDF5;
    border-radius: 15px;
    padding: 19px 20px;
    box-shadow: 0 4px 14px rgba(20, 50, 85, 0.045);
}

div[data-testid="stMetricLabel"] {
    color: #718096;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #172D4D;
    font-weight: 800;
}

/* Content cards */
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 14px;
}

.section-label {
    color: #25839A;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.info-card {
    background: white;
    border: 1px solid #E7EDF5;
    border-radius: 15px;
    padding: 20px;
    min-height: 130px;
}

.info-card h3 {
    font-size: 17px;
    margin-bottom: 8px;
}

.info-card p {
    color: #718096;
    font-size: 13px;
    line-height: 1.6;
}

div.stButton > button {
    background: #167D91;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #126779;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------

@st.cache_resource(show_spinner="Preparing your travel intelligence dashboard...")
def load_app_state():
    return load_recommender_and_datasets()


# ---------------------------------------------------------
# REUSABLE COMPONENTS
# ---------------------------------------------------------

def hero(title, subtitle, tag="VOYAGE ANALYTICS"):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">{tag}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def section_heading(eyebrow, title):
    st.markdown(
        f'<div class="section-label">{eyebrow}</div>',
        unsafe_allow_html=True,
    )
    st.subheader(title)


def style_chart(fig):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="DM Sans", color="#33445C"),
        title_font=dict(size=16, color="#172D4D"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=15, r=15, t=55, b=20),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EDF1F6")
    fig.update_yaxes(showgrid=False)
    return fig


def footer():
    st.markdown("---")
    st.caption(
        "VOYAGE ANALYTICS  •  Productionization of ML Systems  •  "
        "Travel Intelligence & Explainable Recommendations"
    )


# ---------------------------------------------------------
# HOME
# ---------------------------------------------------------

def render_home(hotels_df, flights_df, recommender):
    hero(
        "Travel intelligence, simplified.",
        "Explore travel patterns, discover hotel recommendations "
        "and understand flight and hotel booking trends.",
        "✈  YOUR TRAVEL ANALYTICS PLATFORM",
    )

    section_heading("PLATFORM OVERVIEW", "Your data at a glance")

    cols = st.columns(4)
    metrics = [
        ("✈️", "Flight Records", f"{len(flights_df):,}"),
        ("🏨", "Hotel Bookings", f"{len(hotels_df):,}"),
        ("📍", "Distinct Hotels", f"{len(recommender.catalog):,}"),
        ("🌍", "Destinations", f"{hotels_df['place'].nunique():,}"),
    ]

    for col, (icon, label, value) in zip(cols, metrics):
        with col:
            st.metric(f"{icon} {label}", value)

    st.markdown("")
    section_heading("WHAT YOU CAN EXPLORE", "One platform. Multiple insights.")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>🏨 Hotel Discovery</h3>
            <p>Discover personalized hotel recommendations using
            traveler preferences, destination affinity and historical
            booking popularity.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Travel Analytics</h3>
            <p>Explore routes, flight prices, hotel booking volumes,
            destinations and stay-duration patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
            <h3>🤖 Machine Learning</h3>
            <p>Explore the flight price regression API and the
            recommendation pipeline built for this capstone project.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    section_heading("PROJECT CAPABILITIES", "Machine learning in action")

    x, y = st.columns(2)

    with x:
        st.info(
            "**Flight Price Prediction**\n\n"
            "A trained regression pipeline served through a Flask REST API."
        )

    with y:
        st.info(
            "**Hotel Recommendation Engine**\n\n"
            "Personalized ranking with popularity-based cold-start fallback."
        )

    footer()


# ---------------------------------------------------------
# HOTEL RECOMMENDATIONS
# ---------------------------------------------------------

def render_recommendations(hotels_df, recommender):
    hero(
        "Find your next stay.",
        "Explore hotel suggestions based on historical booking patterns "
        "and your selected travel preferences.",
        "🏨 HOTEL RECOMMENDATION ENGINE",
    )

    user_options = get_non_identifying_user_options(hotels_df)
    places = ["Any"] + sorted(recommender.catalog["place"].unique().tolist())

    min_p = float(recommender.catalog["nightly_price"].min())
    max_p = float(recommender.catalog["nightly_price"].max())

    section_heading("PERSONALIZE YOUR SEARCH", "Your travel preferences")

    with st.container(border=True):
        c1, c2 = st.columns(2)

        with c1:
            selected_label = st.selectbox(
                "Traveler Profile",
                list(user_options.keys()),
            )
            preferred_place = st.selectbox(
                "Destination",
                places,
            )

        with c2:
            strategy = st.selectbox(
                "Recommendation Strategy",
                [
                    "Personalized + Cold-Start Fallback",
                    "Popularity Baseline Only",
                ],
            )

            max_price = st.slider(
                "Maximum Nightly Price",
                min_value=float(round(min_p, 0)),
                max_value=float(round(max_p + 10, 0)),
                value=float(round(max_p + 10, 0)),
                step=10.0,
            )

        c3, c4 = st.columns(2)

        with c3:
            target_days = st.selectbox(
                "Preferred Stay Duration",
                [None, 1, 2, 3, 4],
                format_func=lambda x: (
                    "Any duration" if x is None else f"{x} day(s)"
                ),
            )

        with c4:
            top_k = st.slider(
                "Number of Recommendations",
                min_value=1,
                max_value=9,
                value=5,
            )

    user_code = user_options[selected_label]

    recs_df = get_recommendations_for_ui(
        recommender=recommender,
        user_code=user_code,
        top_k=top_k,
        preferred_place=preferred_place,
        max_price=max_price,
        target_days=target_days,
        use_popularity_only=(strategy == "Popularity Baseline Only"),
    )

    st.markdown("")
    section_heading("YOUR RESULTS", "Recommended hotels")

    if recs_df.empty:
        st.warning(
            "No hotels match these preferences. "
            "Try a higher budget or select Any destination."
        )
        return

    st.success(f"{len(recs_df)} hotel recommendation(s) found.")

    # Give numeric columns less width and the explanation column
    # substantially more width.
    column_config = {
        "Rank": st.column_config.NumberColumn(
            "Rank",
            width="small",
            format="%d",
        ),
        "Hotel": st.column_config.TextColumn(
            "Hotel",
            width="medium",
        ),
        "Destination": st.column_config.TextColumn(
            "Destination",
            width="medium",
        ),
        "Nightly Price": st.column_config.NumberColumn(
            "Nightly Price",
            width="small",
            format="%.2f",
        ),
        "Avg Stay (Days)": st.column_config.NumberColumn(
            "Avg Stay (Days)",
            width="small",
            format="%.2f",
        ),
        "Historical Bookings": st.column_config.NumberColumn(
            "Historical Bookings",
            width="small",
            format="%d",
        ),
        "Score": st.column_config.NumberColumn(
            "Score",
            width="small",
            format="%.4f",
        ),
        "Why Recommended": st.column_config.TextColumn(
            "Why Recommended",
            width="large",
        ),
    }

    # Apply configuration only to columns that exist in the results.
    available_config = {
        name: config
        for name, config in column_config.items()
        if name in recs_df.columns
    }

    st.dataframe(
        recs_df,
        column_config=available_config,
        use_container_width=True,
        hide_index=True,
        height=min(450, 100 + len(recs_df) * 40),
    )

    st.caption(
        "Recommendations use historical booking data. "
        "No synthetic hotel ratings or reviews are generated."
    )

    footer()


# ---------------------------------------------------------
# HOTEL INSIGHTS
# ---------------------------------------------------------

def render_hotel_insights(hotels_df, recommender):
    hero(
        "Hotel & destination insights.",
        "Understand booking patterns, destination popularity "
        "and nightly hotel pricing.",
        "📍 HOTEL INTELLIGENCE",
    )

    section_heading("DESTINATION ANALYSIS", "Where travelers stay")

    c1, c2 = st.columns(2)

    dest_counts = hotels_df["place"].value_counts().reset_index()
    dest_counts.columns = ["Destination", "Bookings"]

    fig1 = px.bar(
        dest_counts,
        x="Bookings",
        y="Destination",
        orientation="h",
        title="Hotel Booking Volume by Destination",
    )
    c1.plotly_chart(style_chart(fig1), use_container_width=True)

    fig2 = px.bar(
        recommender.catalog.sort_values("nightly_price"),
        x="nightly_price",
        y="name",
        color="place",
        orientation="h",
        title="Nightly Price by Hotel",
    )
    c2.plotly_chart(style_chart(fig2), use_container_width=True)

    section_heading("BOOKING BEHAVIOUR", "Understand stay patterns")

    c3, c4 = st.columns(2)

    stay_counts = (
        hotels_df["days"].value_counts().sort_index().reset_index()
    )
    stay_counts.columns = ["Days", "Bookings"]

    fig3 = px.bar(
        stay_counts,
        x="Days",
        y="Bookings",
        title="Stay Duration Distribution",
    )
    c3.plotly_chart(style_chart(fig3), use_container_width=True)

    fig4 = px.histogram(
        hotels_df,
        x="total",
        nbins=30,
        title="Total Booking Cost Distribution",
    )
    c4.plotly_chart(style_chart(fig4), use_container_width=True)

    footer()


# ---------------------------------------------------------
# USER EXPLORATION
# ---------------------------------------------------------

def render_user_exploration(hotels_df):
    hero(
        "Traveler behaviour insights.",
        "Explore aggregated travel preferences and booking patterns "
        "across anonymized traveler cohorts.",
        "👥 TRAVELER ANALYTICS",
    )

    user_agg = hotels_df.groupby("userCode", as_index=False).agg(
        bookings=("travelCode", "count"),
        avg_nightly_price=("price", "mean"),
        avg_stay_days=("days", "mean"),
        total_spend=("total", "sum"),
    )

    section_heading("TRAVELER OVERVIEW", "Aggregated booking metrics")

    c1, c2, c3 = st.columns(3)

    c1.metric("Active Hotel Travelers", f"{len(user_agg):,}")
    c2.metric(
        "Median Bookings / Traveler",
        f"{user_agg['bookings'].median():.0f}",
    )
    c3.metric(
        "Median Total Spend / Traveler",
        f"{user_agg['total_spend'].median():,.2f}",
    )

    section_heading("BEHAVIOUR ANALYSIS", "How travelers book")

    a, b = st.columns(2)

    fig_a = px.histogram(
        user_agg,
        x="bookings",
        nbins=25,
        title="Hotel Bookings per Traveler",
    )
    a.plotly_chart(style_chart(fig_a), use_container_width=True)

    fig_b = px.scatter(
        user_agg,
        x="bookings",
        y="total_spend",
        color="avg_nightly_price",
        title="Booking Frequency vs Total Spend",
        color_continuous_scale="Teal",
    )
    b.plotly_chart(style_chart(fig_b), use_container_width=True)

    st.caption(
        "All metrics are aggregated. Individual traveler names "
        "and identifiers are not displayed."
    )

    footer()


# ---------------------------------------------------------
# TRAVEL DASHBOARD
# ---------------------------------------------------------

def render_travel_dashboard(hotels_df, flights_df):
    hero(
        "The bigger travel picture.",
        "Explore flight routes, cabin-class pricing and airline "
        "agency distribution alongside hotel insights.",
        "✈ FLIGHT & TRAVEL ANALYTICS",
    )

    section_heading("FLIGHT OVERVIEW", "Explore flight patterns")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Flights", f"{len(flights_df):,}")
    c2.metric("Flight Agencies", f"{flights_df['agency'].nunique():,}")
    c3.metric(
        "Flight Routes",
        f"{(flights_df['from'] + flights_df['to']).nunique():,}",
    )

    flights_sample = flights_df.sample(
        n=min(len(flights_df), 15000),
        random_state=42,
    )

    section_heading("ROUTE & PRICE ANALYSIS", "Flight market insights")

    a, b = st.columns(2)

    route_counts = (
        flights_df.assign(
            route=flights_df["from"] + " → " + flights_df["to"]
        )["route"]
        .value_counts()
        .head(10)
        .reset_index()
    )
    route_counts.columns = ["Route", "Flights"]

    fig1 = px.bar(
        route_counts,
        x="Flights",
        y="Route",
        orientation="h",
        title="Top 10 Flight Routes",
    )
    a.plotly_chart(style_chart(fig1), use_container_width=True)

    fig2 = px.box(
        flights_sample,
        x="flightType",
        y="price",
        color="flightType",
        title="Flight Price by Cabin Class",
    )
    b.plotly_chart(style_chart(fig2), use_container_width=True)

    agency_counts = flights_df["agency"].value_counts().reset_index()
    agency_counts.columns = ["Agency", "Flights"]

    fig3 = px.pie(
        agency_counts,
        names="Agency",
        values="Flights",
        hole=0.48,
        title="Flight Share by Agency",
    )
    st.plotly_chart(style_chart(fig3), use_container_width=True)

    footer()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    with st.sidebar:
        st.markdown("""
        <div style="padding: 12px 4px 25px 4px;">
            <div style="font-size:32px;font-weight:800;color:white;">
                ✈ VOYAGE
            </div>
            <div style="font-size:11px;letter-spacing:3px;color:#9EBBD8;">
                TRAVEL INTELLIGENCE
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Workspace")

        page = st.radio(
            "Navigation",
            [
                "Home / Project Overview",
                "Hotel Recommendations",
                "Hotel & Destination Insights",
                "User Preference Exploration",
                "Travel Analytics Dashboard",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption("MACHINE LEARNING CAPSTONE")
        st.caption("Productionization of ML Systems")
        st.caption("Version 1.0")

    try:
        state = load_app_state()
    except FileNotFoundError as exc:
        st.error(f"Dataset not found: {exc}")
        return
    except Exception as exc:
        st.error(f"Application initialization failed: {exc}")
        return

    hotels_df = state["hotels_df"]
    flights_df = state["flights_df"]
    recommender = state["recommender"]

    if page == "Home / Project Overview":
        render_home(hotels_df, flights_df, recommender)

    elif page == "Hotel Recommendations":
        render_recommendations(hotels_df, recommender)

    elif page == "Hotel & Destination Insights":
        render_hotel_insights(hotels_df, recommender)

    elif page == "User Preference Exploration":
        render_user_exploration(hotels_df)

    else:
        render_travel_dashboard(hotels_df, flights_df)


if __name__ == "__main__":
    main()
