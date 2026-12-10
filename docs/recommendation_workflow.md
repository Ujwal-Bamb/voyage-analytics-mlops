# Hotel Recommendation Workflow

## 1. Problem & Available Data
Recommend hotels using `hotels.csv` (40,552 bookings across **9 unique hotels**, each mapped 1-to-1 to a city `place` and nightly `price`) and flight arrival history from `flights.csv` (271,888 legs).
- **Important Data Constraint:** No star ratings, reviews, amenities, or customer satisfaction labels exist. Booking frequency reflects travel patterns, not user sentiment.

## 2. Recommendation Strategies (`src/recommendation.py`)
1. **Popularity Baseline (`recommend_popular`):** Ranks hotels by normalized historical booking count with optional `place` and `max_price` filters.
2. **Personalized Multi-Signal Ranking (`recommend_for_user`):** Combines four transparent signals:
   - Destination affinity (`0.40`): `0.65 * hotel_place_weight + 0.35 * flight_dest_weight`
   - Nightly price alignment (`0.25`): proximity to user's historical median nightly spend
   - Stay-duration alignment (`0.15`): proximity to `target_days` or user's historical mean stay
   - Global popularity (`0.20`): normalized booking count
3. **Cold-Start Handling:** Users with no prior hotel or flight history (`is_cold_start=True`, e.g., 30 users in `users.csv` or unseen IDs) automatically fall back to popularity ranking + active filters, with an explicit explanation in the `reason` column.

## 3. Evaluation (`evaluate_temporal_holdout`)
- Holds out each eligible user's **most recent** booking (sorted by `parsed_date`) and checks if it appears in top-K recommendations generated from earlier history.
- **Observed Results (300 users):**
  - `K = 3`: **Hit Rate@3 = `0.3733`**, **Precision@3 = `0.1244`**
  - `K = 5`: **Hit Rate@5 = `0.5600`**, **Precision@5 = `0.1120`**

## 4. Limitations
- Small catalog (9 city-bound hotels), cold-start sparsity, popularity bias, and absence of explicit user ratings or real-time room availability.
