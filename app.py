# Pakistan House Price Prediction System — Streamlit Dashboard
# AI-211 (GIKI) | Sheheryar Ahmed (2025785), Saim Khan (2025760)

# 1. Imports and Page Setup
import os
import joblib
import pandas as pd
import streamlit as st
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_FILE = os.path.join(BASE_DIR, "models.pkl")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
st.set_page_config(page_title="Pakistan House Price Prediction System", page_icon="🏠", layout="wide")

# 2. Helper Function to Format PKR with Lakh / Crore Units
def format_pkr(amount):
    sign = "-" if amount < 0 else ""
    abs_amount = abs(amount)
    if abs_amount >= 10_000_000:
        unit_text = f"{abs_amount / 10_000_000:.2f} Crore"
    else:
        unit_text = f"{abs_amount / 100_000:.2f} Lakh"
    return f"{sign}PKR {abs_amount:,.0f} — {sign}{unit_text}"

# 3. Load Saved Models and Metadata (No Retraining in Dashboard)
if not os.path.exists(MODELS_FILE):
    st.error("models.pkl not found. Please run 'python main.py' first.")
    st.stop()
try:
    data = joblib.load(MODELS_FILE)
except Exception as exc:
    st.error(f"Cannot load models: {exc}. Install requirements and rerun main.py.")
    st.stop()
if "location_counts" not in data.get("summary", {}):
    st.error("Old model bundle. Run the updated main.py first.")
    st.stop()
models = data["models"]
model_names = list(models.keys())
results_df = pd.DataFrame(data["results"])
val_df = pd.DataFrame(data["validation_results"])
recommended_model = data["recommended_model"]
best_test_model = data["best_test_model"]
city_locations = data["city_locations"]
summary = data["summary"]
ranges = summary["feature_ranges"]

# 4. Header
st.title("Pakistan House Price Prediction System")
st.subheader("AI-211 Semester Project — GIKI")
st.write("**Group Members:** Sheheryar Ahmed (2025785)  |  Saim Khan (2025760)")
st.divider()
tab_predict, tab_perf, tab_data = st.tabs(["Price Prediction", "Model Performance", "Dataset Information"])

# 5. Tab 1: Price Prediction
with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        city = st.selectbox("City", options=data["cities"])
        location = st.selectbox("Location", options=city_locations[city])
        count = summary["location_counts"].get(f"{city} | {location}", 0)
        if count < 10:
            st.warning(f"Only {count} development listings for this locality; prediction may be unreliable.")
        area_marla = st.number_input(
            "House Area (Marlas)",
            min_value=float(ranges["area_marla"]["min"]),
            max_value=float(ranges["area_marla"]["max"]),
            value=float(ranges["area_marla"]["median"]),
            step=0.5,
        )
    with col2:
        bedrooms = st.number_input(
            "Bedrooms", min_value=int(ranges["bedrooms"]["min"]), max_value=int(ranges["bedrooms"]["max"]),
            value=int(ranges["bedrooms"]["median"]), step=1,
        )
        baths = st.number_input(
            "Bathrooms", min_value=int(ranges["baths"]["min"]), max_value=int(ranges["baths"]["max"]),
            value=int(ranges["baths"]["median"]), step=1,
        )
        selected_model = st.radio(
            "Select Model", options=model_names,
            index=model_names.index(recommended_model), horizontal=True,
        )
    if st.button("Predict House Price", type="primary"):
        # Apply the exact same city-specific location key used in training
        sample = pd.DataFrame([{
            "area_marla": area_marla,
            "bedrooms": bedrooms,
            "baths": baths,
            "city": city,
            "location_key": f"{city} | {location}",
        }])
        all_preds = {}
        for name in model_names:
            all_preds[name] = float(models[name].predict(sample)[0])
        main_pred = all_preds[selected_model]
        st.metric(f"Estimated Asking Price ({selected_model})", format_pkr(main_pred))
        if main_pred < 0:
            st.warning(
                f"{selected_model} predicted a negative price ({format_pkr(main_pred)}). "
                "Negative house prices are invalid; linear models can extrapolate below zero."
            )
        st.subheader("Comparison Across All Three Models")
        comp_rows = []
        for name, val in all_preds.items():
            comp_rows.append({
                "Model": name,
                "Predicted Price": format_pkr(val),
                "Note": "Invalid (negative)" if val < 0 else "",
            })
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)
        chart_df = pd.DataFrame(
            {"Predicted Price (Crore PKR)": [v / 10_000_000 for v in all_preds.values()]},
            index=list(all_preds.keys()),
        )
        st.bar_chart(chart_df)

# 6. Tab 2: Model Performance
with tab_perf:
    st.subheader("Final Evaluation on Untouched Test Set")
    st.dataframe(results_df, hide_index=True, use_container_width=True)
    best_rmse = float(results_df.loc[results_df["Model"] == best_test_model, "RMSE (PKR)"].iloc[0])
    st.success(
        f"**Recommended Model (validation RMSE):** {recommended_model}  |  "
        f"**Lowest Final Test RMSE:** {best_test_model} ({format_pkr(best_rmse)}). "
        "Train R² is computed on the full development set; Val R² is from configuration selection."
    )
    st.caption(
        "R² Guide: 1.0 = perfect predictions, 0.0 = same as predicting the target mean, "
        "negative = worse than the mean. R² is not classification accuracy; e.g., 0.85 means "
        "~85% of the variation in the evaluated target is explained by the model."
    )
    c1, c2, c3 = st.columns(3)
    for col, fname, cap in [
        (c1, "r2_comparison.png", "Train, Val & Test R²"),
        (c2, "mae_comparison.png", "Final Test MAE (Lakh PKR)"),
        (c3, "rmse_comparison.png", "Final Test RMSE (Lakh PKR)"),
    ]:
        col.image(os.path.join(PLOTS_DIR, fname), caption=cap, use_container_width=True)
    st.subheader("Actual vs Predicted House Prices (Final Test Set)")
    p1, p2, p3 = st.columns(3)
    for col, fname, cap in [
        (p1, "actual_vs_predicted_linear_regression.png", "Linear Regression"),
        (p2, "actual_vs_predicted_decision_tree.png", "Decision Tree Regression"),
        (p3, "actual_vs_predicted_random_forest.png", "Random Forest Regression"),
    ]:
        col.image(os.path.join(PLOTS_DIR, fname), caption=cap, use_container_width=True)
    with st.expander("Validation Configuration Selection Table"):
        st.dataframe(val_df, hide_index=True, use_container_width=True)
    with st.expander(f"Error Analysis ({recommended_model} on Final Test Set)"):
        ea = summary["error_analysis"]
        ec1, ec2 = st.columns(2)
        ec1.write("**By City**")
        ec1.dataframe(pd.DataFrame(ea["by_city"]), hide_index=True, use_container_width=True)
        ec1.write("**By Room Info**")
        ec1.dataframe(pd.DataFrame(ea["by_rooms"]), hide_index=True, use_container_width=True)
        ec2.write("**By Price Band**")
        ec2.dataframe(pd.DataFrame(ea["by_price_band"]), hide_index=True, use_container_width=True)
        ec2.write("**By Location Frequency**")
        ec2.dataframe(pd.DataFrame(ea["by_location_freq"]), hide_index=True, use_container_width=True)
    st.subheader("How Each Algorithm Works")
    st.write("- **Multiple Linear Regression (Baseline):** Learns a weighted linear formula combining area, rooms, city, and city-specific location.")
    st.write("- **Decision Tree Regression:** Splits houses using yes/no rules and predicts the mean price in each leaf.")
    st.write("- **Random Forest Regression (`n_estimators=100`):** Trains 100 decision trees using bootstrap samples and averages their predictions. With default `max_features=1.0`, all encoded features are available at each split.")
    st.caption("Preprocessing uses Scikit-learn ColumnTransformer (applies different transformations to different columns, not necessarily in parallel) inside a Pipeline.")

# 7. Tab 3: Dataset Information
with tab_data:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Listings", f"{summary['original_rows']:,}")
    m2.metric("Usable Houses", f"{summary['cleaned_rows']:,}")
    m3.metric("Dev (Train / Val)", f"{summary['train_rows']:,} / {summary['val_rows']:,}")
    m4.metric("Final Test Set", f"{summary['test_rows']:,}")
    st.write(f"**Listing Period:** {summary['date_range']}  |  **Cities:** {', '.join(data['cities'])}")
    st.write(f"**Selected Features (5):** {', '.join(data['feature_columns'])}  |  **Target:** `price` (PKR)")
    st.write(
        f"**Location Keys:** {summary['raw_loc_count']:,} raw names → {summary['city_loc_count']:,} city-specific keys (`city | location`)  |  "
        f"**Area Check:** median `area_sqft / area_marla = {summary['area_sqft_ratio_median']}`"
    )
    st.write(
        f"**Cleaning & Grouping:** {summary['houses_for_sale']:,} houses for sale → "
        f"{summary['invalid_removed']:,} invalid removed → {summary['exact_dups_removed']:,} exact duplicates removed → "
        f"{summary['same_agent_removed']:,} same-agent repeats removed → {summary['cleaned_rows']:,} usable houses "
        f"({summary['multi_groups_count']:,} uncertain repeat groups covering {summary['multi_group_rows']:,} rows kept & grouped during splitting)."
    )
    e1, e2 = st.columns(2)
    e1.image(os.path.join(PLOTS_DIR, "area_vs_price.png"), caption="Area vs Price", use_container_width=True)
    e1.image(os.path.join(PLOTS_DIR, "price_distribution.png"), caption="Price Distribution (up to 20 Crore PKR)", use_container_width=True)
    e2.image(os.path.join(PLOTS_DIR, "price_by_city.png"), caption="Prices by City (log scale)", use_container_width=True)
    e2.image(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), caption="Correlation Heatmap", use_container_width=True)

# 8. Disclaimer Footer
st.divider()
st.caption(
    "**Disclaimer:** This model is trained on historical advertised property prices from Pakistan, "
    "primarily from 2018–2019. Predictions are educational estimates of historical asking prices, "
    "not confirmed transaction prices or current market valuations. Coordinates may represent localities; changed-price repeat ads may cross splits."
)
