# House Price Prediction in Pakistan: A Comparative Study of Regression Models
# AI-211 (GIKI) | Sheheryar Ahmed (2025785), Saim Khan (2025760)

# 1. Imports and Settings
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "Property_with_Feature_Engineering.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_FILE = os.path.join(BASE_DIR, "models.pkl")
RESULTS_FILE = os.path.join(BASE_DIR, "results.csv")
os.makedirs(PLOTS_DIR, exist_ok=True)
ORIGINAL_FEATURES = ["area_marla", "bedrooms", "baths", "city", "location"]
NUM_FEATURES = ["area_marla", "bedrooms", "baths"]
MODEL_CAT_FEATURES = ["city", "location_key"]  # location_key = "city | location"
TARGET = "price"
RANDOM_STATE = 42
CRORE = 10_000_000
LAKH = 100_000

# 2. Helper Functions
def make_city_location(df_input):
    """Creates city-specific location keys so shared names (e.g., DHA Defence) stay distinct."""
    out = df_input.copy()
    out["location_key"] = out["city"].astype(str) + " | " + out["location"].astype(str)
    return out
def make_preprocessor():
    """Applies median imputation to numeric columns and mode + sparse OHE to categorical columns."""
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", cat_pipe, MODEL_CAT_FEATURES),
    ])
def summarize_errors(frame, label_col, group_label):
    """Builds a small error summary table (count, MAE, RMSE in Lakh/Crore PKR)."""
    rows = []
    for key, sub in frame.groupby(label_col, observed=False):
        err = sub["actual"] - sub["pred"]
        rows.append({
            group_label: str(key),
            "Count": int(len(sub)),
            "MAE (Lakh)": round(float(err.abs().mean() / LAKH), 1),
            "RMSE (Crore)": round(float(np.sqrt((err ** 2).mean()) / CRORE), 2),
        })
    return pd.DataFrame(rows)

# 3. Load, Verify Area Consistency, and Clean Dataset
df = pd.read_csv(DATA_FILE)
original_count = len(df)
dates = pd.to_datetime(df["date_added"], errors="coerce")
date_range_text = f"{dates.min().strftime('%B %Y')} – {dates.max().strftime('%B %Y')}"

# Keep only houses listed for sale
houses = df[(df["property_type"] == "House") & (df["purpose"] == "For Sale")].copy()
houses_for_sale_count = len(houses)

# Verify area_marla matches area_sqft (1 marla = 272.25 sq ft)
pos_area = houses[(houses["area_marla"] > 0) & (houses["area_sqft"] > 0)]
sqft_ratio = pos_area["area_sqft"] / pos_area["area_marla"]

# Remove clearly invalid values while keeping legitimate luxury homes up to 10 Kanal (200 marla)
valid_mask = (
    (houses[TARGET] >= 5 * LAKH)
    & (houses["area_marla"].between(1, 200))
    & (houses["bedrooms"].between(0, 12))
    & (houses["baths"].between(0, 12))
)
invalid_removed = int((~valid_mask).sum())
houses = houses[valid_mask].copy()

# Exact duplicates (all columns, property_id, page_url)
before_exact = len(houses)
houses = houses.drop_duplicates().drop_duplicates(subset=["property_id"]).drop_duplicates(subset=["page_url"])
exact_dups_removed = before_exact - len(houses)

# Likely repeated ads by the SAME known agency & agent at identical coordinates, features, and price
has_agent = houses["agency"].notna() & houses["agent"].notna()
same_agent_cols = ["city", "location", "area_marla", "bedrooms", "baths", "price", "latitude", "longitude", "agency", "agent"]
is_same_agent_repeat = pd.Series(False, index=houses.index)
is_same_agent_repeat.loc[has_agent] = houses.loc[has_agent].duplicated(subset=same_agent_cols)
same_agent_removed = int(is_same_agent_repeat.sum())
houses = houses.loc[~is_same_agent_repeat].copy()

# Group remaining uncertain repeats (same features, price, coords) so they never split across train/val/test
group_cols = ["city", "location", "area_marla", "bedrooms", "baths", "price", "latitude", "longitude"]
groups = houses.groupby(group_cols, dropna=False).ngroup()
grp_sizes = groups.value_counts()
multi_groups_count = int((grp_sizes >= 2).sum())
multi_group_rows = int(grp_sizes[grp_sizes >= 2].sum())

# Track potentially unreported 0 bedroom/bathroom entries before converting to NaN
unreported_mask = (houses["bedrooms"] == 0) | (houses["baths"] == 0)
unreported_beds = int((houses["bedrooms"] == 0).sum())
unreported_baths = int((houses["baths"] == 0).sum())
houses["bedrooms"] = houses["bedrooms"].replace(0, np.nan)
houses["baths"] = houses["baths"].replace(0, np.nan)

# Create city-specific location_key internally (original city & location kept for UI)
houses = make_city_location(houses)
raw_loc_count = int(houses["location"].nunique())
city_loc_count = int(houses["location_key"].nunique())
city_counts = houses["city"].value_counts().to_dict()
print("=== DATASET AUDIT & CLEANING SUMMARY ===")
print(f"Original listings                  : {original_count:,} ({df.shape[1]} columns)")
print(f"Listing period                     : {date_range_text}")
print(f"Houses for sale                    : {houses_for_sale_count:,}")
print(f"area_sqft / area_marla median      : {sqft_ratio.median():.4f} (min={sqft_ratio.min():.2f}, max={sqft_ratio.max():.2f})")
print(f"Invalid records removed            : {invalid_removed:,}")
print(f"Exact duplicates removed           : {exact_dups_removed:,}")
print(f"Same-agent repeated ads removed    : {same_agent_removed:,}")
print(f"Final usable houses                : {len(houses):,}")
print(f"Uncertain repeats kept & grouped   : {multi_groups_count:,} groups ({multi_group_rows:,} rows)")
print(f"Potentially unreported (0 -> NaN)  : bedrooms={unreported_beds:,}, baths={unreported_baths:,}")
print(f"Unique locations (raw -> city-key) : {raw_loc_count:,} -> {city_loc_count:,}")
print(f"Houses per city                    : {city_counts}")

# 4. Exploratory Data Analysis (4 Plots in plots/)
price_crore = houses[TARGET] / CRORE
plt.figure(figsize=(8, 5))
plt.scatter(houses["area_marla"], price_crore, alpha=0.2, s=8, color="#2E86AB")
plt.xlim(0, 40)
plt.ylim(0, 10)
plt.title("House Area vs Price (zoom: 0–40 marla, 0–10 Cr)")
plt.xlabel("Area (Marlas)")
plt.ylabel("Price (Crore PKR)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "area_vs_price.png"), dpi=150)
plt.close()
city_order = list(city_counts.keys())
plt.figure(figsize=(8, 5))
plt.boxplot([houses.loc[houses["city"] == c, TARGET] / CRORE for c in city_order], tick_labels=city_order)
plt.yscale("log")
plt.title("House Prices by City (Log Scale)")
plt.ylabel("Price (Crore PKR, log scale)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "price_by_city.png"), dpi=150)
plt.close()
plt.figure(figsize=(8, 5))
plt.hist(price_crore, bins=50, range=(0, 20), color="#4C9F70", edgecolor="white")
plt.axvline(price_crore.mean(), color="#D1495B", linestyle="--", label=f"All listings mean: {price_crore.mean():.2f} Cr")
plt.axvline(price_crore.median(), color="#1D3557", linestyle="-", label=f"All listings median: {price_crore.median():.2f} Cr")
plt.title(f"House Prices up to 20 Cr ({(price_crore > 20).sum():,} above range)")
plt.xlabel("Price (Crore PKR)")
plt.ylabel("Number of Houses")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "price_distribution.png"), dpi=150)
plt.close()
corr_cols = NUM_FEATURES + [TARGET]
corr = houses[corr_cols].corr()
plt.figure(figsize=(7, 5))
im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im, label="Correlation")
plt.xticks(range(len(corr_cols)), corr_cols, rotation=20, ha="right")
plt.yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        val = corr.iloc[i, j]
        plt.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.6 else "black")
plt.title("Correlation Heatmap (Numerical Features & Price)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()

# 5. Group-Based Development / Final Test Split and Train / Validation Split
# price_bin, property_id, page_url, and coordinates are NEVER model inputs.
X = houses[NUM_FEATURES + MODEL_CAT_FEATURES]
y = houses[TARGET]
gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
dev_idx, test_idx = next(gss_test.split(X, y, groups))
X_dev, y_dev, g_dev = X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
tr_idx, val_idx = next(gss_val.split(X_dev, y_dev, g_dev))
X_train, y_train = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]
print(f"\nSplit sizes: Train={len(X_train):,} ({len(X_train)/len(X)*100:.1f}%), Val={len(X_val):,} ({len(X_val)/len(X)*100:.1f}%), Test={len(X_test):,} ({len(X_test)/len(X)*100:.1f}%)")
print(f"Group overlap: Train/Val={len(set(g_dev.iloc[tr_idx]) & set(g_dev.iloc[val_idx]))}, Dev/Test={len(set(g_dev) & set(groups.iloc[test_idx]))}")

# 6. Validation Stage — Compare Small Set of Candidate Configurations
candidates = [
    ("Linear Regression", "default", LinearRegression()),
    ("Decision Tree Regression", "max_depth=5", DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE)),
    ("Decision Tree Regression", "max_depth=10", DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE)),
    ("Decision Tree Regression", "max_depth=15", DecisionTreeRegressor(max_depth=15, random_state=RANDOM_STATE)),
    ("Random Forest Regression", "max_depth=None, min_samples_leaf=1", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=4)),
    ("Random Forest Regression", "max_depth=20, min_samples_leaf=1", RandomForestRegressor(n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=4)),
    ("Random Forest Regression", "max_depth=None, min_samples_leaf=2", RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=4)),
    ("Random Forest Regression", "max_depth=20, min_samples_leaf=2", RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=4)),
    ("Random Forest Regression", "max_depth=None, min_samples_leaf=5", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=4)),
]
val_records = []
selected_configs = {}
for family, cfg_label, reg in candidates:
    pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", reg)])
    pipe.fit(X_train, y_train)
    tr_r2 = r2_score(y_train, pipe.predict(X_train))
    val_pred = pipe.predict(X_val)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
    val_r2 = float(r2_score(y_val, val_pred))
    val_records.append({
        "Model": family,
        "Config": cfg_label,
        "Train R2": round(float(tr_r2), 4),
        "Val R2": round(val_r2, 4),
        "Val RMSE (PKR)": round(val_rmse, 2),
        "Gap (Train-Val)": round(float(tr_r2 - val_r2), 4),
    })
    if family not in selected_configs or val_rmse < selected_configs[family]["val_rmse"]:
        selected_configs[family] = {"cfg": cfg_label, "reg": reg, "val_r2": val_r2, "val_rmse": val_rmse}
val_df = pd.DataFrame(val_records)
print("\n=== VALIDATION CONFIGURATION COMPARISON (TEST SET UNTOUCHED) ===")
print(val_df.to_string(index=False))

# Recommend best overall model using validation RMSE BEFORE inspecting test results
recommended_model = ""
lowest_val_rmse = float("inf")
for family, info in selected_configs.items():
    if info["val_rmse"] < lowest_val_rmse:
        lowest_val_rmse = info["val_rmse"]
        recommended_model = family
print(f"\nRecommended model (chosen on validation RMSE): {recommended_model} ({selected_configs[recommended_model]['cfg']})")

# 7. Refit Selected Configurations on Full Development Set & Evaluate ONCE on Final Test Set
trained_models, test_preds, final_results = {}, {}, []
for family, info in selected_configs.items():
    start = time.perf_counter()
    pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", info["reg"])])
    pipe.fit(X_dev, y_dev)
    train_sec = round(time.perf_counter() - start, 2)
    dev_pred = pipe.predict(X_dev)
    pred = pipe.predict(X_test)
    mse = float(mean_squared_error(y_test, pred))
    rmse = float(np.sqrt(mse))
    assert abs(rmse - np.sqrt(mse)) < 1e-6
    trained_models[family] = pipe
    test_preds[family] = pred
    final_results.append({
        "Model": family,
        "Selected Config": info["cfg"],
        "Train R2": round(float(r2_score(y_dev, dev_pred)), 4),
        "Val R2": round(info["val_r2"], 4),
        "Test R2": round(float(r2_score(y_test, pred)), 4),
        "MAE (PKR)": round(float(mean_absolute_error(y_test, pred)), 2),
        "MSE": round(mse, 2),
        "RMSE (PKR)": round(rmse, 2),
        "Train Time (s)": train_sec,
    })
results_df = pd.DataFrame(final_results).sort_values("RMSE (PKR)").reset_index(drop=True)
best_test_model = results_df.iloc[0]["Model"]
print("\n=== FINAL EVALUATION ON UNTOUCHED TEST SET ===")
print(results_df.to_string(index=False))
print(f"\nLowest final test RMSE: {best_test_model}")

# 8. Concise Error Analysis on Recommended Model (No Extra Graph Files)
dev_loc_counts = X_dev["location_key"].value_counts()
analysis_df = pd.DataFrame({
    "city": houses.iloc[test_idx]["city"].values,
    "actual": y_test.values,
    "pred": test_preds[recommended_model],
    "room_status": np.where(unreported_mask.iloc[test_idx].values, "Unreported (0->NaN)", "Reported"),
    "loc_freq": np.where(X_test["location_key"].map(dev_loc_counts).fillna(0).values < 10, "Rare (<10 dev rows)", "Common (>=10 dev rows)"),
})
analysis_df["price_band"] = pd.cut(
    analysis_df["actual"] / CRORE,
    bins=[0, 1, 3, 10, 1000],
    labels=["< 1 Cr", "1–3 Cr", "3–10 Cr", "> 10 Cr"],
)
err_city = summarize_errors(analysis_df, "city", "City")
err_band = summarize_errors(analysis_df, "price_band", "Price Band")
err_room = summarize_errors(analysis_df, "room_status", "Rooms")
err_loc = summarize_errors(analysis_df, "loc_freq", "Location Freq")
print(f"\n=== ERROR ANALYSIS ({recommended_model} on Final Test Set) ===")
print("\nBy City:\n" + err_city.to_string(index=False))
print("\nBy Price Band:\n" + err_band.to_string(index=False))
print("\nBy Room Info:\n" + err_room.to_string(index=False))
print("\nBy Location Frequency:\n" + err_loc.to_string(index=False))

# 9. Evaluation Plots (6 Plots in plots/ -> 10 PNGs Total)
names = results_df["Model"].tolist()
plot_files = {
    "Linear Regression": "actual_vs_predicted_linear_regression.png",
    "Decision Tree Regression": "actual_vs_predicted_decision_tree.png",
    "Random Forest Regression": "actual_vs_predicted_random_forest.png",
}
y_test_cr = y_test / CRORE
line_min, line_max = float(y_test_cr.min()), float(y_test_cr.max())
for name in names:
    predicted = test_preds[name] / CRORE
    low = min(0, float(predicted.min()), line_min)
    high = max(float(predicted.max()), line_max)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, limits, label in zip(axes, [(low, high), (-2, 10)], ["Full range", "Zoom (−2 to 10 Cr)"]):
        ax.scatter(y_test_cr, predicted, alpha=0.2, s=8, color="#3A86FF")
        ax.plot(limits, limits, "r--", label="Perfect prediction")
        ax.set(xlim=limits, ylim=limits, xlabel="Actual (Cr PKR)", ylabel="Predicted (Cr PKR)", title=label)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Actual vs Predicted: {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, plot_files[name]), dpi=150)
    plt.close(fig)
x_pos = np.arange(len(names))
all_r2 = results_df["Train R2"].tolist() + results_df["Val R2"].tolist() + results_df["Test R2"].tolist()
plt.figure(figsize=(8, 5))
plt.bar(x_pos - 0.25, results_df["Train R2"], width=0.24, color="#457B9D", label="Train R² (Dev)")
plt.bar(x_pos, results_df["Val R2"], width=0.24, color="#E9C46A", label="Val R² (Selection)")
plt.bar(x_pos + 0.25, results_df["Test R2"], width=0.24, color="#2A9D8F", label="Test R² (Final)")
for bars in plt.gca().containers:
    plt.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x_pos, names)
plt.ylim(min(0.0, min(all_r2)) - 0.08, max(1.0, max(all_r2)) + 0.08)
plt.ylabel("R² Score (higher is better)")
plt.title("Train, Validation & Final Test R² Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "r2_comparison.png"), dpi=150)
plt.close()
for col, fname, title, color in [
    ("MAE (PKR)", "mae_comparison.png", "Final Test MAE Comparison (Lakh PKR)", "#E76F51"),
    ("RMSE (PKR)", "rmse_comparison.png", "Final Test RMSE Comparison (Lakh PKR)", "#F4A261"),
]:
    vals = results_df[col] / LAKH
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, vals, color=color, width=0.5)
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, f"{b.get_height():.1f}", ha="center", fontsize=9)
    plt.ylim(0, max(vals) * 1.18)
    plt.ylabel("Error (Lakh PKR, lower is better)")
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname), dpi=150)
    plt.close()

# 10. Save Results CSV and Compressed Models Bundle
dev_houses = houses.iloc[dev_idx]
city_locations = {
    c: sorted(dev_houses.loc[dev_houses["city"] == c, "location"].unique().tolist())
    for c in sorted(dev_houses["city"].unique())
}
results_df.to_csv(RESULTS_FILE, index=False)
summary = {
    "original_rows": int(original_count),
    "original_columns": int(df.shape[1]),
    "houses_for_sale": int(houses_for_sale_count),
    "invalid_removed": invalid_removed,
    "exact_dups_removed": exact_dups_removed,
    "same_agent_removed": same_agent_removed,
    "multi_groups_count": multi_groups_count,
    "multi_group_rows": multi_group_rows,
    "cleaned_rows": int(len(houses)),
    "train_rows": int(len(X_train)),
    "val_rows": int(len(X_val)),
    "dev_rows": int(len(X_dev)),
    "test_rows": int(len(X_test)),
    "city_counts": city_counts,
    "raw_loc_count": raw_loc_count,
    "city_loc_count": city_loc_count,
    "date_range": date_range_text,
    "area_sqft_ratio_median": round(float(sqft_ratio.median()), 4),
    "feature_ranges": {},
    "location_counts": dev_loc_counts.to_dict(),
    "error_analysis": {
        "by_city": err_city.to_dict(orient="records"),
        "by_price_band": err_band.to_dict(orient="records"),
        "by_rooms": err_room.to_dict(orient="records"),
        "by_location_freq": err_loc.to_dict(orient="records"),
    },
}
for col in NUM_FEATURES:
    summary["feature_ranges"][col] = {"min": float(dev_houses[col].min()), "max": float(dev_houses[col].max()), "median": float(dev_houses[col].median())}
joblib.dump({
    "models": trained_models,
    "results": results_df.to_dict(orient="records"),
    "validation_results": val_df.to_dict(orient="records"),
    "recommended_model": recommended_model,
    "best_test_model": best_test_model,
    "cities": sorted(city_locations.keys()),
    "city_locations": city_locations,
    "feature_columns": ORIGINAL_FEATURES,
    "summary": summary,
}, MODELS_FILE, compress=3)
print(f"\nSaved {RESULTS_FILE}, {MODELS_FILE}, and 10 plots in {PLOTS_DIR}.")
