# Voyage Analytics — Dataset Inspection & Findings

Source datasets are stored in `data/` (`users.csv`, `flights.csv`, `hotels.csv`) and hosted in the GitHub repository (`https://raw.githubusercontent.com/Ujwal-Bamb/voyage-analytics-mlops/main/data/`). Dataset paths are configurable via environment variables (`VOYAGE_DATA_DIR`, `USERS_CSV_PATH`, `FLIGHTS_CSV_PATH`, `HOTELS_CSV_PATH`, `GITHUB_RAW_DATA_BASE`).

---

## 1. Dataset Summaries

### 1.1 `users.csv`
- **Shape:** 1,340 rows × 5 columns
- **Exact Duplicate Rows:** 0
- **Primary Key:** `code` (`int64`, 1,340 unique values, range `0` to `1339`, strictly unique)

| Column | Dtype | Null Count | Null % | Unique Values | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `code` | `int64` | 0 | 0.00% | 1,340 | Unique user identifier (PK) |
| `company` | `object` | 0 | 0.00% | 5 | `4You` (453), `Acme Factory` (261), `Wonka Company` (237), `Monsters CYA` (195), `Umbrella LTDA` (194) |
| `name` | `object` | 0 | 0.00% | 1,338 | 2 duplicate names (`Charlotte Johnson`, `David Robinson` appear twice each) |
| `gender` | `object` | 0 | 0.00% | 3 | `male` (452 / 33.73%), `female` (448 / 33.43%), `none` (440 / 32.84%) |
| `age` | `int64` | 0 | 0.00% | 45 | Min `21`, Max `65`, Mean `42.74`, Std `12.87`, 0 IQR outliers |

**Data-quality notes:**
- `gender` contains `'none'` as a literal string category (440 rows, 32.84%), rather than null.
- `name` is a personal identifier and is not unique across all users.

---

### 1.2 `flights.csv`
- **Shape:** 271,888 rows × 10 columns
- **Exact Duplicate Rows:** 0
- **Primary Key:** No single-column primary key (`travelCode` has 135,944 unique values; each `travelCode` appears exactly 2 times, representing outbound and return legs).

| Column | Dtype | Null Count | Null % | Unique Values | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `travelCode` | `int64` | 0 | 0.00% | 135,944 | Trip identifier; exactly 2 rows per `travelCode` |
| `userCode` | `int64` | 0 | 0.00% | 1,335 | Foreign key to `users.code` |
| `from` | `object` | 0 | 0.00% | 9 | 9 Brazilian cities (most frequent: `Florianopolis (SC)` with 57,317) |
| `to` | `object` | 0 | 0.00% | 9 | Same 9 Brazilian cities (note: `Salvador (BH)` uses `BH` in the source data) |
| `flightType` | `object` | 0 | 0.00% | 3 | `firstClass` (116,418), `premium` (78,004), `economic` (77,466) |
| `price` | `float64` | 0 | 0.00% | 490 | Min `301.51`, Max `1754.17`, Mean `957.38`, Std `362.31`, 0 IQR outliers |
| `time` | `float64` | 0 | 0.00% | 33 | Min `0.44`, Max `2.44`, Mean `1.42`, Std `0.54`, 0 IQR outliers |
| `distance` | `float64` | 0 | 0.00% | 35 | Min `168.22`, Max `937.77`, Mean `546.96`, Std `208.85`, 0 IQR outliers |
| `agency` | `object` | 0 | 0.00% | 3 | `Rainbow` (116,752), `CloudFy` (116,378), `FlyingDrops` (38,758) |
| `date` | `object` | 0 | 0.00% | 999 | All 271,888 parseable (`MM/DD/YYYY`), range `2019-09-26` to `2023-07-24` |

**Data-quality notes:**
- No missing values, no negative or zero prices/times/distances, and no IQR outliers.
- `travelCode` and `userCode` are identifiers; `travelCode` must not be used as a raw predictive feature for price.

---

### 1.3 `hotels.csv`
- **Shape:** 40,552 rows × 8 columns
- **Exact Duplicate Rows:** 0
- **Primary Key:** `travelCode` (`int64`, 40,552 unique values, strictly unique)

| Column | Dtype | Null Count | Null % | Unique Values | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `travelCode` | `int64` | 0 | 0.00% | 40,552 | Unique trip identifier (PK in `hotels.csv`) |
| `userCode` | `int64` | 0 | 0.00% | 1,310 | Foreign key to `users.code` |
| `name` | `object` | 0 | 0.00% | 9 | `Hotel K` (5,094), `Hotel CB` (5,029), `Hotel BD` (4,829), `Hotel AF` (4,828), `Hotel AU` (4,467), `Hotel BP` (4,437), `Hotel BW` (4,333), `Hotel Z` (4,205), `Hotel A` (3,330) |
| `place` | `object` | 0 | 0.00% | 9 | 1-to-1 correspondence with `name` (9 cities) |
| `days` | `int64` | 0 | 0.00% | 4 | Values `1`, `2`, `3`, `4` (Mean `2.50`, Std `1.12`) |
| `price` | `float64` | 0 | 0.00% | 9 | Per-night price; 1-to-1 with `name` (`60.39` to `313.02`, Mean `214.44`) |
| `total` | `float64` | 0 | 0.00% | 36 | Exact `price * days` for all 40,552 rows (max diff `0.0000`) |
| `date` | `object` | 0 | 0.00% | 199 | All 40,552 parseable (`MM/DD/YYYY`), range `2019-09-26` to `2023-07-13` |

**Data-quality notes:**
- There are only 9 distinct hotels, each uniquely tied to one city (`place`) and one fixed nightly rate (`price`).
- `total` is an exact deterministic product `price * days`.
- No explicit ratings, reviews, or user feedback exist in the dataset.

---

## 2. Dataset Relationships

| Relationship | Cardinality | Matching Keys | Unmatched Keys |
| --- | --- | --- | --- |
| `users.code` ↔ `flights.userCode` | **One-to-Many** | 1,335 users match | 5 users have 0 flights; 0 orphan `userCode`s in `flights.csv` (2–400 flights/user, mean 203.66) |
| `users.code` ↔ `hotels.userCode` | **One-to-Many** | 1,310 users match | 30 users have 0 hotels; 0 orphan `userCode`s in `hotels.csv` (1–76 hotels/user, mean 30.96) |
| `flights.travelCode` ↔ `hotels.travelCode` | **Many-to-One** (2 flights per `travelCode` → 0 or 1 hotel per `travelCode`) | 40,552 `travelCode`s match | 95,392 flight `travelCode`s have no hotel; 0 orphan `travelCode`s in `hotels.csv` |
