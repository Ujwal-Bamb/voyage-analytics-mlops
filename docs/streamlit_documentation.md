# Streamlit Application Documentation

## 1. Purpose
`streamlit_app/app.py` provides an interactive travel analytics and hotel recommendation interface backed by `src/recommendation.py` via the thin adapter `streamlit_app/recommender.py`.

## 2. Application Screens
1. **Home / Project Overview:** Summary metrics (`271,888` flights, `40,552` hotel bookings, `9` hotels, `9` cities) and ML objectives.
2. **Hotel Recommendations:** Sidebar controls for non-identifying traveler profile (`Traveler Profile #01` or `New / Unseen Traveler (Cold Start)`), strategy (`Personalized + Cold-Start Fallback` vs. `Popularity Baseline Only`), destination, max nightly price, stay duration, and Top-K. Displays ranked hotels with transparent `Why Recommended` explanations.
3. **Hotel & Destination Insights:** Interactive Plotly charts for booking volume by destination, nightly price by hotel, stay duration distribution, and total booking cost distribution.
4. **User Preference Exploration:** Cohort-level booking frequency and spend scatter plots with zero names or PII exposed.
5. **Travel Analytics Dashboard:** Top 10 flight routes, flight price boxplots by cabin class, and agency market share.

## 3. Data Privacy & Execution
- Personal names (`users.name`) and raw user IDs are never displayed in the UI.
- Run from repository root: `streamlit run streamlit_app/app.py`.


---

## Visual Evidence & Screenshots

### Home / Project Overview
![Streamlit Home](screenshots/streamlit-home.png)
*Figure 1: Home / Project Overview displaying dataset KPIs and navigation.*

### Hotel Recommendations
![Streamlit Hotel Recommendations](screenshots/streamlit-hotel-recommendations.png)
*Figure 2: Interactive Hotel Recommendations page powered by `src/recommendation.py`.*

### Hotel & Destination Insights
![Hotel & Destination Insights](screenshots/hotel-destination-insights.png)
*Figure 3: Destination-level booking volume and nightly hotel rate comparisons.*

### User Preference Exploration
![User Preference Exploration](screenshots/user-preference-exploration.png)
*Figure 4: Non-identifying traveller preference exploration (PII excluded).*

### Travel Analytics Dashboard
![Travel Analytics Dashboard](screenshots/travel-analytics-dashboard.png)
*Figure 5: Combined flight and hotel travel analytics dashboard.*
