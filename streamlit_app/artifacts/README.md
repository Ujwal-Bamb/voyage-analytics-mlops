# Streamlit Application Artifacts & Data Sources

## Required Data Files
- `hotels.csv` (resolved from `data/hotels.csv`, `HOTELS_CSV_PATH`, `VOYAGE_DATA_DIR`, or downloaded automatically from GitHub `https://raw.githubusercontent.com/Ujwal-Bamb/voyage-analytics-mlops/main/data/hotels.csv`)
- `flights.csv` (resolved from `data/flights.csv`, `FLIGHTS_CSV_PATH`, `VOYAGE_DATA_DIR`, or downloaded automatically from GitHub `https://raw.githubusercontent.com/Ujwal-Bamb/voyage-analytics-mlops/main/data/flights.csv`)

## Source Recommendation Module
- `streamlit_app/recommender.py` is a thin adapter that imports `HotelRecommender`, `load_clean_hotels`, and `load_flight_destinations` directly from `src/recommendation.py`.
- No recommendation logic is duplicated in the Streamlit layer.

## Cached Artifacts
- `load_app_state()` uses `@st.cache_resource` to load datasets and construct `HotelRecommender` once per Streamlit server process.
- No separate `.pkl` artifact is required for the hotel recommender; it builds its catalog directly from the validated datasets.
