"""Streamlit Travel Analytics & Hotel Recommendation Application.

Run from repository root:
    streamlit run streamlit_app/app.py
"""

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
    page_title="Voyage Analytics — Travel & Hotel Intelligence",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading travel datasets and recommender...")
def load_app_state():
    return load_recommender_and_datasets()


def render_home(hotels_df, flights_df, recommender) -> None:
    st.title("Voyage Analytics: Travel & Hotel Recommendation Platform")
    st.markdown(
        "Capstone demonstration for **Productionization of ML Systems**. "
        "Explore aggregated corporate travel patterns and interactive, explainable "
        "hotel recommendations powered by `src/recommendation.py`."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Flight Records", f"{len(flights_df):,}")
    col2.metric("Hotel Bookings", f"{len(hotels_df):,}")
    col3.metric("Distinct Hotels", f"{len(recommender.catalog)}")
    col4.metric("Cities Covered", f"{hotels_df['place'].nunique()}")

    st.subheader("ML Objectives & Application Features")
    st.markdown(
        """
        - **Flight Price Prediction (Regression):** Served via the Flask REST API (`api/app.py`) using `api/artifacts/flight_price_pipeline.pkl`.
        - **Hotel Recommendation System:** Interactive ranking combining destination affinity, nightly price alignment, stay duration, and booking popularity with cold-start fallback.
        - **Travel & Hotel Insights:** Aggregated route, pricing, and stay-duration analytics without exposing personal user identifiers.
        """
    )


def render_recommendations(hotels_df, recommender) -> None:
    st.header("Hotel Recommendations")
    st.caption(
        "Recommendations are based strictly on historical booking patterns and travel constraints. "
        "No synthetic ratings or reviews are used."
    )

    user_options = get_non_identifying_user_options(hotels_df)
    places = ["Any"] + sorted(recommender.catalog["place"].unique().tolist())
    min_p = float(recommender.catalog["nightly_price"].min())
    max_p = float(recommender.catalog["nightly_price"].max())

    with st.sidebar:
        st.subheader("Recommendation Preferences")
        selected_label = st.selectbox("Traveler Profile", list(user_options.keys()))
        user_code = user_options[selected_label]
        strategy = st.radio(
            "Strategy",
            ["Personalized + Cold-Start Fallback", "Popularity Baseline Only"],
        )
        preferred_place = st.selectbox("Preferred Destination", places)
        max_price = st.slider(
            "Maximum Nightly Price",
            min_value=float(round(min_p, 0)),
            max_value=float(round(max_p + 10, 0)),
            value=float(round(max_p + 10, 0)),
            step=10.0,
        )
        target_days = st.selectbox("Preferred Stay Duration (Days)", [None, 1, 2, 3, 4], format_func=lambda x: "Any" if x is None else f"{x} day(s)")
        top_k = st.slider("Top-K Recommendations", min_value=1, max_value=9, value=5)

    recs_df = get_recommendations_for_ui(
        recommender=recommender,
        user_code=user_code,
        top_k=top_k,
        preferred_place=preferred_place,
        max_price=max_price,
        target_days=target_days,
        use_popularity_only=(strategy == "Popularity Baseline Only"),
    )

    if recs_df.empty:
        st.warning("No hotels match the selected destination and budget filters. Try increasing Maximum Nightly Price or choosing 'Any' destination.")
        return

    st.dataframe(recs_df, use_container_width=True, hide_index=True)


def render_hotel_insights(hotels_df, recommender) -> None:
    st.header("Hotel & Destination Insights")
    c1, c2 = st.columns(2)

    dest_counts = hotels_df["place"].value_counts().reset_index()
    dest_counts.columns = ["Destination", "Bookings"]
    fig1 = px.bar(dest_counts, x="Bookings", y="Destination", orientation="h", title="Hotel Booking Volume by Destination")
    c1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.bar(
        recommender.catalog.sort_values("nightly_price"),
        x="nightly_price",
        y="name",
        color="place",
        orientation="h",
        title="Nightly Price by Hotel",
    )
    c2.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    stay_counts = hotels_df["days"].value_counts().sort_index().reset_index()
    stay_counts.columns = ["Days", "Bookings"]
    fig3 = px.bar(stay_counts, x="Days", y="Bookings", title="Stay Duration Distribution")
    c3.plotly_chart(fig3, use_container_width=True)

    fig4 = px.histogram(hotels_df, x="total", nbins=30, title="Total Booking Cost Distribution")
    c4.plotly_chart(fig4, use_container_width=True)


def render_user_exploration(hotels_df) -> None:
    st.header("Aggregated User Preference Patterns")
    st.caption("All metrics are aggregated across anonymized traveler cohorts; names and IDs are never displayed.")

    user_agg = hotels_df.groupby("userCode", as_index=False).agg(
        bookings=("travelCode", "count"),
        avg_nightly_price=("price", "mean"),
        avg_stay_days=("days", "mean"),
        total_spend=("total", "sum"),
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Active Hotel Travelers", f"{len(user_agg):,}")
    c2.metric("Median Bookings / Traveler", f"{user_agg['bookings'].median():.0f}")
    c3.metric("Median Total Spend / Traveler", f"{user_agg['total_spend'].median():,.2f}")

    col_a, col_b = st.columns(2)
    fig_a = px.histogram(user_agg, x="bookings", nbins=25, title="Hotel Bookings per Traveler")
    col_a.plotly_chart(fig_a, use_container_width=True)

    fig_b = px.scatter(
        user_agg,
        x="bookings",
        y="total_spend",
        color="avg_nightly_price",
        title="Traveler Booking Frequency vs. Total Spend",
    )
    col_b.plotly_chart(fig_b, use_container_width=True)


def render_travel_dashboard(hotels_df, flights_df) -> None:
    st.header("Travel Analytics Dashboard (Flights & Hotels)")

    flights_sample = flights_df.sample(n=min(len(flights_df), 15000), random_state=42)
    c1, c2 = st.columns(2)

    route_counts = (
        flights_df.assign(route=flights_df["from"] + " -> " + flights_df["to"])["route"]
        .value_counts()
        .head(10)
        .reset_index()
    )
    route_counts.columns = ["Route", "Flights"]
    fig1 = px.bar(route_counts, x="Flights", y="Route", orientation="h", title="Top 10 Flight Routes")
    c1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(flights_sample, x="flightType", y="price", color="flightType", title="Flight Price Distribution by Cabin Class (Sample)")
    c2.plotly_chart(fig2, use_container_width=True)

    agency_counts = flights_df["agency"].value_counts().reset_index()
    agency_counts.columns = ["Agency", "Flights"]
    fig3 = px.pie(agency_counts, names="Agency", values="Flights", title="Flight Share by Agency")
    st.plotly_chart(fig3, use_container_width=True)


def main() -> None:
    try:
        state = load_app_state()
    except FileNotFoundError as exc:
        st.error(
            f"Required dataset could not be located: {exc}. "
            "Set VOYAGE_DATA_DIR, HOTELS_CSV_PATH, and FLIGHTS_CSV_PATH or place CSV files in the parent workspace."
        )
        return
    except Exception as exc:
        st.error(f"Failed to initialize application: {exc}")
        return

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home / Project Overview",
            "Hotel Recommendations",
            "Hotel & Destination Insights",
            "User Preference Exploration",
            "Travel Analytics Dashboard",
        ],
    )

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
