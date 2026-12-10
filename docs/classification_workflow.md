# Gender Classification Workflow (Educational Only)

## 1. Objective & Target
Build an educational multi-class classification pipeline on `users.csv` (1,340 rows × 5 columns) predicting `gender` (`male`: 452 / 33.73%, `female`: 448 / 33.43%, `none`: 440 / 32.84%).

## 2. Feature Selection & Privacy Guardrails
- **Included Features:** `["age", "company"]`.
- **Excluded Identifiers:** `code` (unique user ID) and `name` (personal identifier) are strictly excluded from all charts, training, and evaluation.

## 3. Preprocessing & Splitting
- **Split:** Stratified 80/20 split (`1,072` train / `268` test, `random_state=42`).
- **Pipeline:** `StandardScaler` + median imputation on `age`; `OneHotEncoder(handle_unknown="ignore")` + most-frequent imputation on `company`.

## 4. Statistical Tests & Model Results
Implemented in `src/train_classification.py` and `notebooks/02_gender_classification.ipynb`:
- **Hypothesis Tests:** Chi-Square (`company` vs `gender`: $\chi^2 = 8.6243, p = 0.3750$), Kruskal-Wallis (`age` by `gender`: $H = 0.9688, p = 0.6161$; `age` by `company`: $H = 2.5314, p = 0.6390$) — none statistically significant.

| Model | 5-Fold CV Acc | Test Accuracy | Precision (W) | Recall (W) | F1 (Weighted) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`LogisticRegression`** | 0.3237 | **0.3806** | 0.3831 | 0.3806 | **0.3488** |
| `RandomForestClassifier` | 0.3452 | 0.3358 | 0.3331 | 0.3358 | 0.3312 |
| `DecisionTreeClassifier` | 0.3219 | 0.3284 | 0.3191 | 0.3284 | 0.3143 |

## 5. Limitations, Fairness & Privacy Considerations
- Accuracy (~33–38%) is barely above the ~33.3% uniform random baseline, confirming `age` and `company` are weak, non-causal proxies.
- **Educational-Only Boundary:** Gender is a sensitive personal attribute. This model **must not** be deployed for consequential real-world decisions or exposed in any public API or Streamlit screen.
