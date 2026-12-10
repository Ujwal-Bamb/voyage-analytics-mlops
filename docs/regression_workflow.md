# Flight Price Regression Workflow

## 1. Problem Statement & Target
Predict flight leg ticket prices (`price`) from historical booking attributes in `flights.csv` (271,888 rows × 10 columns, 0 missing values, 0 duplicates).

## 2. Feature Selection & Leakage Prevention
- **Raw Input Schema (`RAW_FEATURE_COLUMNS`):** `["from", "to", "flightType", "time", "distance", "agency", "date"]`.
- **Excluded Identifiers:** `travelCode` and `userCode` are excluded to prevent ID memorization; `price` is never included as an input feature.
- **Engineered Date Features (`DateFeatureExtractor`):** `travel_year`, `travel_month`, `travel_dayofweek`, `travel_quarter`, and `is_weekend` are computed inside the Scikit-learn `Pipeline` so training and API inference execute identical logic without double-preprocessing.

## 3. Preprocessing & Leakage-Safe Splitting
- **Why Group-Based Splitting:** Each `travelCode` in `flights.csv` has exactly 2 legs (outbound and return). A naive random row-level 80/20 split leaked `88.88%` of test `travelCode`s (`43,496 / 48,937`) into the training set.
- **Train/Test Split:** 80/20 `GroupShuffleSplit` grouped by `travelCode` (`217,510` train / `54,378` test, `random_state=42`, **0 overlapping `travelCode`s**).
- **Numeric Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

## 4. Model Comparison, GroupKFold Tuning & Actual Results
Implemented in `src/train_regression.py` and `notebooks/01_flight_price_regression.ipynb` (model selection & tuning performed strictly on `GroupKFold(n_splits=3)` over training groups; test set evaluated once):

| Model | Test MAE | Test MSE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| `LinearRegression` | 80.6254 | 10,424.4416 | 102.1002 | 0.9209 |
| `GradientBoostingRegressor` | 32.1725 | 1,620.2719 | 40.2526 | 0.9877 |
| `DecisionTreeRegressor` | 5.0820 | 194.0609 | 13.9306 | 0.9985 |
| `RandomForestRegressor` | 1.3673 | 27.0142 | 5.1975 | 0.9998 |
| **`RandomForestRegressor_Tuned` (Selected)** | **0.0120** | **0.0499** | **0.2235** | **1.0000** |

- **GroupKFold Cross-Validation (40,000-row training group sample):** Untuned `RandomForestRegressor` baseline achieved `1.69 ± 0.22` RMSE; tuned `RandomForestRegressor` (`n_estimators=30, max_depth=20, min_samples_leaf=5`) achieved **`0.58`** CV RMSE.
- **Why Original CV (`6.69`) Differed from Original Test (`0.2794`):** The original CV score (`6.69`) measured the *untuned* `max_depth=14, min_samples_leaf=10` baseline on a 40k row slice, whereas `0.2794` measured the *tuned* `max_depth=None, min_samples_leaf=2` model fit on 217,510 rows (with `88.88%` `travelCode` overlap). Under leakage-safe `GroupShuffleSplit` + `GroupKFold`, the tuned model's CV RMSE (`0.58`) and untouched test RMSE (`0.2235`) are consistent.

## 5. Serialization & API Compatibility
- Saved as a single complete `Pipeline` at `api/artifacts/flight_price_pipeline.pkl` (`4,725,379` bytes) via `joblib.dump`.
- Reloaded via `joblib.load()` and verified on unseen records (`1434.38`).
