import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_APP_PATH = os.path.join("cleaned_data", "real_estate_app_data.csv")
DATA_CLEAN_PATH = os.path.join("cleaned_data", "real_estate_clean.csv")
SUMMARY_PATH = os.path.join("cleaned_data", "dataset_summary.json")
MODEL_DIR = "models"


@st.cache_data
def load_data():
    if os.path.exists(DATA_APP_PATH):
        df = pd.read_csv(DATA_APP_PATH)
    elif os.path.exists(DATA_CLEAN_PATH):
        df = pd.read_csv(DATA_CLEAN_PATH)
    else:
        st.error("Cleaned dataset not found in 'cleaned_data/' folder. Please run data_prep.py first.")
        st.stop()
    return df


@st.cache_data
def load_summary():
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_models():
    required = [
        "best_classifier.pkl",
        "best_regressor.pkl",
        "scaler.pkl",
        "label_encoders.pkl",
        "feature_columns.pkl",
    ]
    paths = {name: os.path.join(MODEL_DIR, name) for name in required}
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    return (
        joblib.load(paths["best_classifier.pkl"]),
        joblib.load(paths["best_regressor.pkl"]),
        joblib.load(paths["scaler.pkl"]),
        joblib.load(paths["label_encoders.pkl"]),
        joblib.load(paths["feature_columns.pkl"]),
    )


df = load_data()
summary = load_summary()
models_bundle = load_models()

# ---------------- SIDEBAR NAVIGATION ----------------
st.sidebar.markdown("## 🏠 Real Estate Analytics")
st.sidebar.caption("Real Estate Investment Advisor Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate to:",
    [
        "📊 Overview & KPIs",
        "🔮 Investment Predictor",
        "📈 Interactive EDA Dashboard",
        "✅ 20 EDA Insights",
        "🗂️ Explore Dataset",
        "👤 About Creator",
    ],
)

st.sidebar.divider()
st.sidebar.info("MLflow Tracking UI:\nhttp://127.0.0.1:5000")

# ---------------- PAGE 1: OVERVIEW & KPIs ----------------
if page == "📊 Overview & KPIs":
    st.title("Real Estate Investment Advisor")
    st.markdown(
        "An end-to-end machine learning and analytics dashboard built with **Python, Pandas, Scikit-learn, XGBoost, MLflow, Plotly, and Streamlit** "
        "to evaluate property profitability, uncover regional price trends, and forecast 5-year property values."
    )
    st.divider()

    # KPI Calculations
    total_props = summary.get("total_rows", len(df))
    avg_price = summary.get(
        "avg_price_lakhs",
        round(df["Price_in_Lakhs"].mean(), 2) if "Price_in_Lakhs" in df.columns else 0.0,
    )
    avg_future = summary.get(
        "avg_future_price_5y",
        round(df["Future_Price_5Y"].mean(), 2) if "Future_Price_5Y" in df.columns else 0.0,
    )
    good_inv_pct = summary.get(
        "good_investment_pct",
        round(df["Good_Investment"].mean() * 100, 2) if "Good_Investment" in df.columns else 0.0,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Properties Analyzed", f"{int(total_props):,}")
    k2.metric("Avg Current Price", f"₹ {avg_price:,.2f} L")
    k3.metric("Avg 5Y Future Price", f"₹ {avg_future:,.2f} L")
    k4.metric("Good Investment Rate", f"{good_inv_pct:.2f}%")

    st.divider()

    # Side-by-side Plotly Charts (Blue Gradient Bar + Donut)
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top Cities by Average Price (Lakhs)")
        if "City" in df.columns and "Price_in_Lakhs" in df.columns:
            city_df = (
                df.groupby("City", as_index=False)["Price_in_Lakhs"]
                .mean()
                .sort_values("Price_in_Lakhs", ascending=False)
                .head(12)
            )
            fig_bar = px.bar(
                city_df,
                x="City",
                y="Price_in_Lakhs",
                color="Price_in_Lakhs",
                color_continuous_scale="Blues",
                labels={"Price_in_Lakhs": "Avg Price (Lakhs)", "City": "City"},
            )
            fig_bar.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("Property Breakdown by Type")
        if "Property_Type" in df.columns:
            type_df = df["Property_Type"].value_counts().reset_index()
            type_df.columns = ["Property_Type", "Count"]
            fig_donut = px.pie(
                type_df,
                names="Property_Type",
                values="Count",
                hole=0.45,
                color_discrete_sequence=["#0068C9", "#83C9FF", "#FF2B2B", "#FFABAB", "#29B09D"],
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent")
            fig_donut.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_donut, use_container_width=True)

    st.divider()
    st.subheader("Dataset & Pipeline Summary")
    summary_table = pd.DataFrame(
        [
            {
                "Artifact": "real_estate_clean.csv",
                "Description": "Full cleaned housing dataset with engineered features & target variables",
                "Columns": len(df.columns),
                "Status": "Ready" if os.path.exists(DATA_CLEAN_PATH) else "Missing",
            },
            {
                "Artifact": "real_estate_app_data.csv",
                "Description": "Lightweight dataset sample optimized for Streamlit & GitHub deployment",
                "Columns": len(df.columns),
                "Status": f"Loaded ({len(df):,} rows)",
            },
            {
                "Artifact": "best_classifier.pkl & best_regressor.pkl",
                "Description": "MLflow-tracked best Classification (Good Investment) & Regression (5Y Price) models",
                "Columns": len(models_bundle[4]) if models_bundle else 0,
                "Status": "Ready" if models_bundle else "Run: python src\\train_models.py",
            },
        ]
    )
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

# ---------------- PAGE 2: INVESTMENT PREDICTOR ----------------
elif page == "🔮 Investment Predictor":
    st.title("Property Investment & 5-Year Value Predictor")
    st.markdown("Enter property specifications below to classify investment viability and estimate 5-year future value.")

    if models_bundle is None:
        st.warning(
            "Trained model files were not found in `models/`. "
            "Please run `python src\\train_models.py` in your VS Code PowerShell terminal, then refresh this page."
        )
    else:
        clf_model, reg_model, scaler, encoders, feature_cols = models_bundle

        base_row = {}
        for col in feature_cols:
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    base_row[col] = float(df[col].median())
                else:
                    mode_val = df[col].mode()
                    base_row[col] = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            else:
                base_row[col] = 0.0

        c1, c2, c3 = st.columns(3)
        with c1:
            city_val = st.selectbox("City", sorted(df["City"].dropna().astype(str).unique())) if "City" in df.columns else None
            city_sub = df[df["City"].astype(str) == city_val] if city_val else df
            loc_opts = sorted(city_sub["Locality"].dropna().astype(str).unique()) if "Locality" in df.columns else []
            loc_val = st.selectbox("Locality", loc_opts) if loc_opts else None
            prop_type_val = (
                st.selectbox("Property Type", sorted(df["Property_Type"].dropna().astype(str).unique()))
                if "Property_Type" in df.columns
                else None
            )
            bhk_val = st.number_input("BHK", min_value=1, max_value=10, value=3, step=1)

        with c2:
            size_val = st.number_input("Size (in SqFt)", min_value=200.0, max_value=25000.0, value=1500.0, step=50.0)
            price_val = st.number_input("Current Price (in Lakhs ₹)", min_value=1.0, max_value=5000.0, value=100.0, step=5.0)
            year_built_val = st.number_input("Year Built", min_value=1970, max_value=2026, value=2020, step=1)
            furnished_val = (
                st.selectbox("Furnished Status", sorted(df["Furnished_Status"].dropna().astype(str).unique()))
                if "Furnished_Status" in df.columns
                else None
            )

        with c3:
            schools_val = st.slider("Nearby Schools", 0, 20, 4)
            hospitals_val = st.slider("Nearby Hospitals", 0, 20, 3)
            parking_val = st.slider("Parking Spaces", 0, 10, 1)
            transport_val = (
                st.selectbox("Public Transport Accessibility", sorted(df["Public_Transport_Accessibility"].dropna().astype(str).unique()))
                if "Public_Transport_Accessibility" in df.columns
                else None
            )

        if st.button("Predict Investment & 5-Year Price", type="primary"):
            row = base_row.copy()
            updates = {
                "City": city_val,
                "Locality": loc_val,
                "Property_Type": prop_type_val,
                "BHK": bhk_val,
                "Size_in_SqFt": size_val,
                "Price_in_Lakhs": price_val,
                "Year_Built": year_built_val,
                "Furnished_Status": furnished_val,
                "Nearby_Schools": schools_val,
                "Nearby_Hospitals": hospitals_val,
                "Parking_Space": parking_val,
                "Public_Transport_Accessibility": transport_val,
            }
            for k, v in updates.items():
                if k in row and v is not None:
                    row[k] = v

            ppsf = (float(price_val) * 100000.0) / max(float(size_val), 1.0)
            if "Price_per_SqFt" in row:
                row["Price_per_SqFt"] = ppsf
            if "Age_of_Property" in row:
                row["Age_of_Property"] = max(0, 2026 - int(year_built_val))
            if "Infra_Score" in row:
                row["Infra_Score"] = float(schools_val) + float(hospitals_val)

            input_df = pd.DataFrame([row])[feature_cols].copy()
            for col, le in encoders.items():
                if col in input_df.columns:
                    val_str = str(input_df[col].iloc[0])
                    input_df[col] = le.transform([val_str])[0] if val_str in le.classes_ else 0

            for col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors="coerce").fillna(0.0)

            input_scaled = scaler.transform(input_df)
            pred_class = int(clf_model.predict(input_scaled)[0])
            conf = float(clf_model.predict_proba(input_scaled)[0][pred_class]) * 100 if hasattr(clf_model, "predict_proba") else 0.0
            pred_5y = float(reg_model.predict(input_scaled)[0])
            gain = pred_5y - float(price_val)
            roi_pct = (gain / max(float(price_val), 1.0)) * 100.0

            st.divider()
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                if pred_class == 1:
                    st.success(f"### Good Investment\nConfidence: **{conf:.1f}%**")
                else:
                    st.error(f"### High Risk / Avoid\nConfidence: **{conf:.1f}%**")
            r2.metric("Estimated 5-Year Price", f"₹ {pred_5y:,.2f} L", f"{gain:+.2f} L")
            r3.metric("Projected 5-Year ROI", f"{roi_pct:+.1f}%")
            r4.metric("Current Price / SqFt", f"₹ {ppsf:,.0f}")

            if hasattr(reg_model, "feature_importances_"):
                st.subheader("Top Feature Importances (Price Forecast Model)")
                imp_df = (
                    pd.DataFrame({"Feature": feature_cols, "Importance": reg_model.feature_importances_})
                    .sort_values("Importance", ascending=True)
                    .tail(10)
                )
                fig_imp = px.bar(
                    imp_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Blues",
                )
                fig_imp.update_layout(height=380)
                st.plotly_chart(fig_imp, use_container_width=True)

# ---------------- PAGE 3: INTERACTIVE EDA DASHBOARD ----------------
elif page == "📈 Interactive EDA Dashboard":
    st.title("Interactive EDA Dashboard")
    st.markdown("Filter properties dynamically to analyze pricing patterns, area correlations, and investment distribution.")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cities = sorted(df["City"].dropna().astype(str).unique()) if "City" in df.columns else []
        sel_cities = st.multiselect("Select Cities", cities, default=cities[:5])
    with f2:
        ptypes = sorted(df["Property_Type"].dropna().astype(str).unique()) if "Property_Type" in df.columns else []
        sel_types = st.multiselect("Property Type", ptypes, default=ptypes)
    with f3:
        bhks = sorted(df["BHK"].dropna().unique()) if "BHK" in df.columns else []
        sel_bhks = st.multiselect("BHK", bhks, default=bhks)
    with f4:
        max_p = float(df["Price_in_Lakhs"].max()) if "Price_in_Lakhs" in df.columns else 500.0
        price_cap = st.slider("Max Price (Lakhs)", 10.0, max_p, min(350.0, max_p))

    filt = df.copy()
    if sel_cities and "City" in filt.columns:
        filt = filt[filt["City"].astype(str).isin(sel_cities)]
    if sel_types and "Property_Type" in filt.columns:
        filt = filt[filt["Property_Type"].astype(str).isin(sel_types)]
    if sel_bhks and "BHK" in filt.columns:
        filt = filt[filt["BHK"].isin(sel_bhks)]
    if "Price_in_Lakhs" in filt.columns:
        filt = filt[filt["Price_in_Lakhs"] <= price_cap]

    st.caption(f"Showing **{len(filt):,}** matching properties")

    if filt.empty:
        st.warning("No properties match the selected filters.")
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            if "Size_in_SqFt" in filt.columns and "Price_in_Lakhs" in filt.columns:
                sample_f = filt.sample(min(len(filt), 2500), random_state=42)
                fig_sc = px.scatter(
                    sample_f,
                    x="Size_in_SqFt",
                    y="Price_in_Lakhs",
                    color="Property_Type" if "Property_Type" in sample_f.columns else None,
                    title="Property Size vs Price (Lakhs)",
                    opacity=0.65,
                )
                st.plotly_chart(fig_sc, use_container_width=True)
        with ch2:
            if "Good_Investment" in filt.columns:
                inv_counts = filt["Good_Investment"].map({1: "Good Investment", 0: "Not Recommended"}).value_counts().reset_index()
                inv_counts.columns = ["Status", "Count"]
                fig_inv = px.pie(
                    inv_counts,
                    names="Status",
                    values="Count",
                    hole=0.45,
                    title="Good Investment Split (Filtered)",
                    color_discrete_sequence=["#0068C9", "#FF2B2B"],
                )
                st.plotly_chart(fig_inv, use_container_width=True)

        if "City" in filt.columns and "Price_per_SqFt" in filt.columns:
            fig_box = px.box(
                filt,
                x="City",
                y="Price_per_SqFt",
                color="City",
                title="Price per SqFt Distribution Across Selected Cities",
            )
            st.plotly_chart(fig_box, use_container_width=True)

# ---------------- PAGE 4: 20 EDA INSIGHTS ----------------
elif page == "✅ 20 EDA Insights":
    st.title("20 Exploratory Data Analysis (EDA) Insights")
    st.markdown("Select any business question below to view the corresponding interactive visual insight.")

    questions = [
        "1. What is the distribution of property prices?",
        "2. What is the distribution of property sizes?",
        "3. How does price per sq ft vary by property type?",
        "4. Relationship between property size and price",
        "5. Outliers in price per sq ft & property size",
        "6. Average price per sq ft by state",
        "7. Average property price by city",
        "8. Median age of properties by locality (Top 15)",
        "9. BHK distribution across top cities",
        "10. Top 5 most expensive localities",
        "11. Correlation heatmap of numeric features",
        "12. Nearby schools vs price per sq ft",
        "13. Nearby hospitals vs price per sq ft",
        "14. Price variation by furnished status",
        "15. Price per sq ft by facing direction",
        "16. Property count by owner type",
        "17. Property count by availability status",
        "18. Parking space vs property price",
        "19. Amenities count vs price per sq ft",
        "20. Public transport accessibility vs price per sq ft",
    ]
    q = st.selectbox("Choose an EDA Question:", questions)
    idx = questions.index(q) + 1

    if idx == 1 and "Price_in_Lakhs" in df.columns:
        st.plotly_chart(px.histogram(df, x="Price_in_Lakhs", nbins=40, title=q, color_discrete_sequence=["#0068C9"]), use_container_width=True)
    elif idx == 2 and "Size_in_SqFt" in df.columns:
        st.plotly_chart(px.histogram(df, x="Size_in_SqFt", nbins=40, title=q, color_discrete_sequence=["#0068C9"]), use_container_width=True)
    elif idx == 3 and {"Property_Type", "Price_per_SqFt"}.issubset(df.columns):
        st.plotly_chart(px.box(df, x="Property_Type", y="Price_per_SqFt", color="Property_Type", title=q), use_container_width=True)
    elif idx == 4 and {"Size_in_SqFt", "Price_in_Lakhs"}.issubset(df.columns):
        s = df.sample(min(len(df), 3000), random_state=42)
        st.plotly_chart(px.scatter(s, x="Size_in_SqFt", y="Price_in_Lakhs", opacity=0.5, title=q), use_container_width=True)
    elif idx == 5:
        c1, c2 = st.columns(2)
        if "Price_per_SqFt" in df.columns:
            c1.plotly_chart(px.box(df, y="Price_per_SqFt", title="Price per SqFt Outliers"), use_container_width=True)
        if "Size_in_SqFt" in df.columns:
            c2.plotly_chart(px.box(df, y="Size_in_SqFt", title="Size (SqFt) Outliers"), use_container_width=True)
    elif idx == 6 and {"State", "Price_per_SqFt"}.issubset(df.columns):
        g = df.groupby("State", as_index=False)["Price_per_SqFt"].mean().sort_values("Price_per_SqFt", ascending=False).head(15)
        st.plotly_chart(px.bar(g, x="State", y="Price_per_SqFt", color="Price_per_SqFt", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 7 and {"City", "Price_in_Lakhs"}.issubset(df.columns):
        g = df.groupby("City", as_index=False)["Price_in_Lakhs"].mean().sort_values("Price_in_Lakhs", ascending=False).head(15)
        st.plotly_chart(px.bar(g, x="City", y="Price_in_Lakhs", color="Price_in_Lakhs", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 8 and {"Locality", "Age_of_Property"}.issubset(df.columns):
        g = df.groupby("Locality", as_index=False)["Age_of_Property"].median().sort_values("Age_of_Property", ascending=False).head(15)
        st.plotly_chart(px.bar(g, x="Locality", y="Age_of_Property", color="Age_of_Property", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 9 and {"City", "BHK"}.issubset(df.columns):
        top_c = df["City"].value_counts().head(8).index
        sub = df[df["City"].isin(top_c)]
        st.plotly_chart(px.histogram(sub, x="City", color="BHK", barmode="group", title=q), use_container_width=True)
    elif idx == 10 and {"Locality", "Price_in_Lakhs"}.issubset(df.columns):
        g = df.groupby("Locality", as_index=False)["Price_in_Lakhs"].mean().sort_values("Price_in_Lakhs", ascending=False).head(5)
        st.plotly_chart(px.bar(g, x="Price_in_Lakhs", y="Locality", orientation="h", color="Price_in_Lakhs", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 11:
        corr = df.select_dtypes(include=[np.number]).corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title=q, height=600), use_container_width=True)
    elif idx == 12 and {"Nearby_Schools", "Price_per_SqFt"}.issubset(df.columns):
        g = df.groupby("Nearby_Schools", as_index=False)["Price_per_SqFt"].mean()
        st.plotly_chart(px.line(g, x="Nearby_Schools", y="Price_per_SqFt", markers=True, title=q), use_container_width=True)
    elif idx == 13 and {"Nearby_Hospitals", "Price_per_SqFt"}.issubset(df.columns):
        g = df.groupby("Nearby_Hospitals", as_index=False)["Price_per_SqFt"].mean()
        st.plotly_chart(px.line(g, x="Nearby_Hospitals", y="Price_per_SqFt", markers=True, title=q), use_container_width=True)
    elif idx == 14 and {"Furnished_Status", "Price_in_Lakhs"}.issubset(df.columns):
        st.plotly_chart(px.box(df, x="Furnished_Status", y="Price_in_Lakhs", color="Furnished_Status", title=q), use_container_width=True)
    elif idx == 15 and {"Facing", "Price_per_SqFt"}.issubset(df.columns):
        st.plotly_chart(px.box(df, x="Facing", y="Price_per_SqFt", color="Facing", title=q), use_container_width=True)
    elif idx == 16 and "Owner_Type" in df.columns:
        g = df["Owner_Type"].value_counts().reset_index()
        g.columns = ["Owner_Type", "Count"]
        st.plotly_chart(px.bar(g, x="Owner_Type", y="Count", color="Count", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 17 and "Availability_Status" in df.columns:
        g = df["Availability_Status"].value_counts().reset_index()
        g.columns = ["Availability_Status", "Count"]
        st.plotly_chart(px.pie(g, names="Availability_Status", values="Count", hole=0.45, title=q), use_container_width=True)
    elif idx == 18 and {"Parking_Space", "Price_in_Lakhs"}.issubset(df.columns):
        g = df.groupby("Parking_Space", as_index=False)["Price_in_Lakhs"].mean()
        st.plotly_chart(px.bar(g, x="Parking_Space", y="Price_in_Lakhs", color="Price_in_Lakhs", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 19 and "Price_per_SqFt" in df.columns:
        if "Amenity_Count" in df.columns:
            cnt_col = df["Amenity_Count"]
        elif "Amenities" in df.columns:
            cnt_col = df["Amenities"].fillna("").apply(lambda s: len([x.strip() for x in str(s).replace(";", ",").split(",") if x.strip()]))
        else:
            cnt_col = None
        if cnt_col is not None:
            tmp = pd.DataFrame({"Amenity_Count": cnt_col, "Price_per_SqFt": df["Price_per_SqFt"]})
            g = tmp.groupby("Amenity_Count", as_index=False)["Price_per_SqFt"].mean()
            st.plotly_chart(px.bar(g, x="Amenity_Count", y="Price_per_SqFt", color="Price_per_SqFt", color_continuous_scale="Blues", title=q), use_container_width=True)
    elif idx == 20 and {"Public_Transport_Accessibility", "Price_per_SqFt"}.issubset(df.columns):
        g = df.groupby("Public_Transport_Accessibility", as_index=False)["Price_per_SqFt"].mean()
        st.plotly_chart(px.bar(g, x="Public_Transport_Accessibility", y="Price_per_SqFt", color="Price_per_SqFt", color_continuous_scale="Blues", title=q), use_container_width=True)
    else:
        st.info("Required columns for this chart were not found in the current dataset.")

# ---------------- PAGE 5: EXPLORE DATASET ----------------
elif page == "🗂️ Explore Dataset":
    st.title("Explore Cleaned Dataset")
    st.markdown("Inspect records, check column data types, or download the dataset slice.")

    search_city = st.text_input("Search by City or Locality (optional):", "")
    view_df = df.copy()
    if search_city.strip():
        mask = pd.Series(False, index=view_df.index)
        for col in ["City", "Locality", "State"]:
            if col in view_df.columns:
                mask |= view_df[col].astype(str).str.contains(search_city.strip(), case=False, na=False)
        view_df = view_df[mask]

    st.dataframe(view_df.head(200), use_container_width=True)
    st.download_button(
        "Download Filtered Data as CSV",
        data=view_df.head(5000).to_csv(index=False).encode("utf-8"),
        file_name="real_estate_filtered.csv",
        mime="text/csv",
    )

# ---------------- PAGE 6: ABOUT CREATOR ----------------
elif page == "👤 About Creator":
    st.title("About Creator")
    st.markdown(
        """
### Shubham jaswal
**Real Estate Investment Advisor — Machine Learning & Analytics Capstone Project**

#### Project Overview
This application helps homebuyers, real estate investors, and analytics teams evaluate long-term property profitability by combining:
- **Classification Modeling** to determine whether a property is a *Good Investment*
- **Regression Modeling** to forecast the *Estimated Property Price after 5 Years*
- **MLflow Experiment Tracking** for logging metrics, comparing 10+ ML models, and registering top performers
- **Interactive Plotly & Streamlit Visualizations** covering 20 business EDA questions

#### Tech Stack
- **Languages & Data:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Experiment Tracking:** MLflow Tracking & Model Registry
- **Visualization & Deployment:** Plotly, Matplotlib, Seaborn, Streamlit
        """
    )