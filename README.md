# House_price_prediction
A machine learning-based house price prediction system for Pakistan that compares Linear Regression, Decision Tree Regression, and Random Forest Regression. Features data preprocessing, model evaluation, data visualization, and an interactive Streamlit dashboard for estimating property prices in PKR.
# House Price Prediction in Pakistan Using Machine Learning: A Comparative Study of Regression Models

**Course:** AI-211 — Artificial Intelligence and Machine Learning  
**Institution:** Ghulam Ishaq Khan Institute (GIKI)  
**Group Members:**
- Sheheryar Ahmed — 2025785
- Saim Khan — 2025760

---

## 1. Project Introduction

This project predicts historical **advertised** house prices in Pakistan (in Pakistani Rupees, PKR) using Zameen.com listings (`Property_with_Feature_Engineering.csv`). It compares three foundational Scikit-learn regression models (**Multiple Linear Regression**, **Decision Tree Regression**, and **Random Forest Regression**) using leak-free preprocessing, group-based train/validation/test splits, validation-based configuration selection, and an interactive Streamlit dashboard.

> **Important Note:** Prices in this dataset are historical **advertised asking prices** (August 2018 – August 2019), not confirmed transaction prices and not current Pakistani market valuations.

## 2. Dataset Audit & Verification

| Check | Result |
|---|---|
| Original file | `Property_with_Feature_Engineering.csv` (`191,393` rows × `24` columns, kept unmodified) |
| Listing period (`date_added`) | August 2018 – August 2019 |
| Houses for sale (`House` + `For Sale`) | `93,809` |
| Area consistency (`area_sqft / area_marla`) | Median `272.2510` (min `272.25`, max `272.30`); `0` mismatches against text `area` |
| Shared locality names across cities | `63` raw names appear in multiple cities (`1,381` raw → `1,456` city-specific `city \| location` keys) |
| Missing values in raw CSV | `agency`: `47,379`, `agent`: `47,380` (none in the 5 model inputs or `price`) |

## 3. Selected Features (5 Original Inputs)

| Feature | Type | Description |
|---|---|---|
| `area_marla` | Numerical | House area in marlas (1 Kanal = 20 Marlas) |
| `bedrooms` | Numerical | Number of bedrooms (`0` treated as potentially unreported → `NaN`) |
| `baths` | Numerical | Number of bathrooms (`0` treated as potentially unreported → `NaN`) |
| `city` | Categorical | City name (`Lahore`, `Karachi`, `Islamabad`, `Rawalpindi`, `Faisalabad`) |
| `location` | Categorical | Locality within the city (encoded internally as `city \| location`) |

**Target:** `price` — advertised house price in PKR.  
**Excluded:** `price_bin` (derived from target — would cause **data leakage**), `property_id`, `page_url`, `agency`, `agent`, coordinates, and redundant columns. Identifying columns are used only for cleaning and grouping.

## 4. Data Cleaning & Duplicate-Handling Strategy

| Step | Rule | Rows |
|---|---|---|
| Start | Original CSV | 191,393 |
| Filter type & purpose | `property_type == "House"` and `purpose == "For Sale"` | 93,809 |
| Remove invalid values | Keep `price >= 500,000` PKR, `1 <= area_marla <= 200`, `0 <= bedrooms <= 12`, `0 <= baths <= 12` | −158 |
| Remove exact duplicates | Exact all-column rows, duplicate `property_id`, duplicate `page_url` | −0 |
| Remove likely same-agent repeats | Identical `(city, location, area_marla, bedrooms, baths, price, latitude, longitude, agency, agent)` when both `agency` & `agent` are known | −17,548 |
| **Final usable houses** | — | **76,103** |

- **Uncertain repeated listings kept & grouped:** `7,475` multi-row groups (`21,987` rows) sharing identical `(city, location, area_marla, bedrooms, baths, price, latitude, longitude)` across different or missing agents are **retained** and kept together inside the same split via `GroupShuffleSplit`. Physical property identity **cannot be 100% confirmed** because street addresses / house numbers are absent.
- **Area cap (`200` marlas / 10 Kanal):** Pragmatic threshold that excludes extreme entry errors (`124,444`, `90,000`, `45,000`, `1,250` marlas) while only removing `54` rows. Note that a few excluded listings above 200 marlas (e.g., 13-Kanal Gulberg and 19.2-Kanal Mall Road estates) appear to be real luxury properties rather than errors.
- **Room counts:** Limits of `12` exclude `19` bedroom outliers (up to `27`) and `4` bathroom outliers (including `403`). Zero entries (`7,705` bedrooms, `16,689` baths) are treated as **potentially unreported**, converted to `NaN`, and filled using the training median inside the `Pipeline`.

**Final usable houses per city:** Lahore `34,574` | Karachi `17,721` | Islamabad `10,827` | Rawalpindi `9,427` | Faisalabad `3,554`.

## 5. Methodology: Group Splits, Preprocessing & Validation

- **Group-based splits (`GroupShuffleSplit`, `random_state=42`):**
  - Development set: **`61,019` rows (`80.2%`)** → split into **Train `48,773` (`64.1%`)** and **Validation `12,246` (`16.1%`)**
  - Untouched final test set: **`15,084` rows (`19.8%`)**
  - Group overlap: **Train/Val = `0`**, **Dev/Test = `0`**
- **Preprocessing (`ColumnTransformer` + `Pipeline`):**
  - `ColumnTransformer` applies different transformations to different columns (it does not necessarily execute them in parallel).
  - Numerical (`area_marla`, `bedrooms`, `baths`): `SimpleImputer(strategy="median")`
  - Categorical (`city`, `location_key`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=True)`
  - All learned operations are fit **only on the training split** (during selection) or **only on the development split** (during final refit).

## 6. Validation Configuration Selection (Test Set Untouched)

| Model | Candidate Config | Train R² | Val R² | Val RMSE (PKR) | Gap (Train − Val) |
|---|---|---|---|---|---|
| Linear Regression | `default` *(selected)* | 0.7073 | 0.7298 | 24,108,107.33 | −0.0225 |
| Decision Tree | `max_depth=5` | 0.7452 | 0.7663 | 22,418,861.42 | −0.0211 |
| Decision Tree | `max_depth=10` | 0.8622 | 0.7898 | 21,262,859.26 | 0.0725 |
| Decision Tree | **`max_depth=15`** *(selected)* | 0.9024 | 0.7970 | **20,892,730.80** | 0.1053 |
| Random Forest | `max_depth=None, min_samples_leaf=1` | 0.9352 | 0.8481 | 18,072,960.38 | 0.0871 |
| Random Forest | `max_depth=20, min_samples_leaf=1` | 0.9239 | 0.8462 | 18,187,223.16 | 0.0777 |
| Random Forest | **`max_depth=None, min_samples_leaf=2`** *(selected)* | 0.9036 | **0.8519** | **17,844,638.24** | **0.0516** |
| Random Forest | `max_depth=20, min_samples_leaf=2` | 0.8974 | 0.8505 | 17,929,727.65 | 0.0469 |
| Random Forest | `max_depth=None, min_samples_leaf=5` | 0.8502 | 0.8473 | 18,123,713.46 | 0.0029 |

- **Recommended model (selected on validation RMSE before touching the test set):** **Random Forest Regression (`max_depth=None, min_samples_leaf=2`)**. Compared to unrestricted trees (`leaf=1`), `min_samples_leaf=2` achieved lower validation RMSE (`1.78 Cr` vs `1.81 Cr`) and reduced the Train–Val gap from `0.0871` to `0.0516`.

## 7. Final Evaluation Results (Untouched Test Set, `15,084` Houses)

Each selected configuration was refitted on the complete 80% development set (`61,019` rows) and evaluated once on the untouched test set:

| Model | Selected Config | Train R² (Dev) | Val R² (Selection) | Test R² (Final) | MAE (PKR) | MSE | RMSE (PKR) | Train Time (s) |
|---|---|---|---|---|---|---|---|---|
| **Random Forest Regression** | `max_depth=None, min_samples_leaf=2` | 0.9058 | 0.8519 | **0.8216** | **6,265,551.64** | 3.293e+14 | **18,146,511.20** | 20.64 |
| Decision Tree Regression | `max_depth=15` | 0.8943 | 0.7970 | 0.8036 | 7,272,510.87 | 3.626e+14 | 19,041,165.99 | 0.36 |
| Linear Regression | `default` | 0.7134 | 0.7298 | 0.7080 | 8,634,851.67 | 5.392e+14 | 23,219,896.38 | 0.16 |

- **Algorithm Notes:**
  - **Random Forest (`n_estimators=100`, default `max_features=1.0`):** Trains 100 trees on **bootstrap samples** of training rows and averages their predictions. With `max_features=1.0`, **all encoded features** are available at each split (random feature subsets are *not* used).
  - **R² Meaning:** `1.0` = perfect predictions; `0.0` = same as predicting the target mean; negative values are possible. R² is **not** classification accuracy — `Test R² = 0.8216` means ~82.2% of price variation in the test set is explained.

## 8. Error Analysis (`Random Forest Regression` on Final Test Set)

| Group | Category | Count | MAE (Lakh PKR) | RMSE (Crore PKR) |
|---|---|---:|---:|---:|
| **Price Band** | `< 1 Cr` | 4,171 | 20.5 | 0.76 |
| | `1–3 Cr` | 6,849 | 31.2 | 0.65 |
| | `3–10 Cr` | 3,322 | 106.0 | 2.01 |
| | `> 10 Cr` | 742 | **395.5** | **6.46** |
| **City** | Rawalpindi | 1,916 | 34.6 | 0.83 |
| | Lahore | 6,897 | 55.4 | 1.79 |
| | Faisalabad | 702 | 49.8 | 1.86 |
| | Karachi | 3,417 | 88.2 | 2.02 |
| | Islamabad | 2,152 | 74.5 | 2.14 |
| **Rooms** | Reported | 11,737 | 60.4 | 1.75 |
| | Unreported (`0 → NaN`) | 3,347 | 70.7 | 2.01 |
| **Location Freq.** | Common (`>=10` dev rows) | 14,211 | 62.6 | 1.81 |
| | Rare (`<10` dev rows) | 873 | 63.2 | 1.84 |

**Key takeaway:** Rare ultra-luxury houses (`> 10 Crore PKR`, under 5% of test listings) dominate the overall RMSE (`6.46 Cr` vs `0.65 Cr` for `1–3 Cr` houses), and listings with unreported room counts have noticeably higher error (`2.01 Cr` vs `1.75 Cr`).

## 9. Installation & Execution

```powershell
pip install -r requirements.txt

# 1. Clean data, run validation selection, refit final models, save 10 plots, results.csv & models.pkl
python main.py

# 2. Launch the Streamlit dashboard
streamlit run app.py
```

## 10. Limitations

- Historical **advertised asking prices** (Aug 2018–Aug 2019), not actual sale transaction prices or current market valuations.
- Only 5 input features are used; construction age, condition, corner/park facing, basement, and street width are unavailable.
- Physical property identity cannot be completely confirmed without street addresses, so some duplicate or distinct-but-identical listings may remain uncertain.
- Substantial errors remain on ultra-luxury properties (`> 10 Cr`), so this system is an **educational project**, not a commercial valuation tool.
- Single group-based dev/val/test split (no k-fold cross-validation) to keep the undergraduate project simple.
- Linear Regression can predict negative prices for extreme inputs; tree models cannot extrapolate beyond training price extremes.

## Final revision notes

- Coordinates can represent locality centroids; same-agent deduplication can remove distinct houses. Changed-price repeat advertisements may cross partitions. Zero overlap applies only to the defined signatures.
- Dashboard ranges and locality counts use development data only; fewer than ten listings triggers a warning.
- Plots include zoomed views; zooming does not remove observations from training or evaluation.
- Use Python 3.13 and the pinned requirements in a fresh environment. Run main.py to regenerate the model bundle, metrics and plots together. The original reported tables above may vary with library versions; results.csv and the dashboard are authoritative for a new run.
