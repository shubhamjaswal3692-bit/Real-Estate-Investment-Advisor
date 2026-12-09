import json
import os
import numpy as np
import pandas as pd

DATA_FOLDER = "Data" if os.path.exists("Data") else "data"
CLEAN_FOLDER = "cleaned_data"
APP_SAMPLE_ROWS = 15000


def find_dataset():
    expected = os.path.join(DATA_FOLDER, "india_housing_prices.csv")
    if os.path.exists(expected):
        return expected
    if os.path.exists(DATA_FOLDER):
        csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]
        if csv_files:
            return os.path.join(DATA_FOLDER, csv_files[0])
    return None


def standardize_columns(df):
    canonical_map = {
        "id": "ID",
        "state": "State",
        "city": "City",
        "locality": "Locality",
        "property_type": "Property_Type",
        "bhk": "BHK",
        "size_in_sqft": "Size_in_SqFt",
        "price_in_lakhs": "Price_in_Lakhs",
        "price_per_sqft": "Price_per_SqFt",
        "year_built": "Year_Built",
        "furnished_status": "Furnished_Status",
        "floor_no": "Floor_No",
        "total_floors": "Total_Floors",
        "age_of_property": "Age_of_Property",
        "nearby_schools": "Nearby_Schools",
        "nearby_hospitals": "Nearby_Hospitals",
        "public_transport_accessibility": "Public_Transport_Accessibility",
        "parking_space": "Parking_Space",
        "security": "Security",
        "amenities": "Amenities",
        "facing": "Facing",
        "owner_type": "Owner_Type",
        "availability_status": "Availability_Status",
    }
    new_cols = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        new_cols[col] = canonical_map.get(key, str(col).strip())
    return df.rename(columns=new_cols)


def parse_yes_no_or_num(series):
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0) > 0).astype(int)
    s = series.astype(str).str.strip().str.lower()
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.5:
        return (num.fillna(0) > 0).astype(int)
    return s.apply(lambda x: 0 if x in ("no", "none", "0", "nan", "", "false", "unknown") else 1)


def parse_transport_score(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(series.median()).clip(1, 3)
    s = series.astype(str).str.strip().str.lower()
    mapping = {"low": 1, "medium": 2, "high": 3}
    mapped = s.map(mapping)
    if mapped.notna().mean() > 0.3:
        return mapped.fillna(2).astype(int)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.3:
        return num.fillna(num.median())
    return pd.Series(2, index=series.index)


def count_amenities(val):
    if pd.isna(val):
        return 0
    text = str(val).strip()
    if not text or text.lower() in ("none", "unknown", "nan", "no"):
        return 0
    items = [x.strip() for x in text.replace(";", ",").split(",") if x.strip()]
    return len(items)


def main():
    filepath = find_dataset()
    if not filepath:
        print(f"Error: No CSV file found in '{DATA_FOLDER}' folder!")
        return

    print(f"1. Loading dataset: {filepath}")
    df = pd.read_csv(filepath)
    raw_rows = len(df)
    print(f"   Raw Shape: {df.shape}")

    df = standardize_columns(df)

    # Remove duplicates
    duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Clean numeric columns
    numeric_cols = [
        "BHK",
        "Size_in_SqFt",
        "Price_in_Lakhs",
        "Price_per_SqFt",
        "Year_Built",
        "Floor_No",
        "Total_Floors",
        "Age_of_Property",
        "Nearby_Schools",
        "Nearby_Hospitals",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            median_val = df[col].median()
            df[col] = df[col].fillna(0 if pd.isna(median_val) else median_val)

    # Clean categorical columns
    cat_cols = [
        "State",
        "City",
        "Locality",
        "Property_Type",
        "Furnished_Status",
        "Public_Transport_Accessibility",
        "Parking_Space",
        "Security",
        "Amenities",
        "Facing",
        "Owner_Type",
        "Availability_Status",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})

    # Keep valid positive size and price records
    df = df[(df["Size_in_SqFt"] > 0) & (df["Price_in_Lakhs"] > 0)].copy()

    # Recalculate Price_per_SqFt cleanly in INR per SqFt
    df["Price_per_SqFt"] = ((df["Price_in_Lakhs"] * 100000.0) / df["Size_in_SqFt"]).round(2)

    # Ensure Age_of_Property is clean and non-negative
    if "Age_of_Property" not in df.columns and "Year_Built" in df.columns:
        df["Age_of_Property"] = (2026 - df["Year_Built"]).clip(lower=0)
    elif "Age_of_Property" in df.columns:
        df["Age_of_Property"] = df["Age_of_Property"].clip(lower=0)

    print("2. Performing Feature Engineering...")
    # Engineered features
    df["Amenity_Count"] = df["Amenities"].apply(count_amenities) if "Amenities" in df.columns else 0
    df["Transport_Score"] = (
        parse_transport_score(df["Public_Transport_Accessibility"])
        if "Public_Transport_Accessibility" in df.columns
        else 2
    )
    df["Parking_Flag"] = parse_yes_no_or_num(df["Parking_Space"]) if "Parking_Space" in df.columns else 0
    df["Security_Flag"] = parse_yes_no_or_num(df["Security"]) if "Security" in df.columns else 0

    if "Availability_Status" in df.columns:
        avail_lower = df["Availability_Status"].str.lower()
        df["Ready_to_Move"] = avail_lower.apply(
            lambda x: 1 if ("ready" in x or "available" in x) and "under" not in x else 0
        )
    else:
        df["Ready_to_Move"] = 1

    if "Floor_No" in df.columns and "Total_Floors" in df.columns:
        df["Floor_Ratio"] = (df["Floor_No"] / df["Total_Floors"].replace(0, np.nan)).fillna(0).clip(0, 1).round(3)
    else:
        df["Floor_Ratio"] = 0.5

    schools = df["Nearby_Schools"] if "Nearby_Schools" in df.columns else pd.Series(0, index=df.index)
    hospitals = df["Nearby_Hospitals"] if "Nearby_Hospitals" in df.columns else pd.Series(0, index=df.index)
    df["Infrastructure_Score"] = (
        schools.clip(0, 10) * 0.30
        + hospitals.clip(0, 10) * 0.25
        + df["Transport_Score"] * 1.20
        + df["Amenity_Count"].clip(0, 10) * 0.35
    ).round(2)

    # ==========================================================
    # TARGET 1 (REGRESSION): Future_Price_5Y (in Lakhs)
    # Compound growth: Current * (1 + r)^5 with city & feature-based growth rate
    # ==========================================================
    print("3. Generating Target Variables (Future_Price_5Y & Good_Investment)...")
    city_median_pps = df.groupby("City")["Price_per_SqFt"].transform("median")
    city_median_price = df.groupby("City")["Price_in_Lakhs"].transform("median")

    # City demand bonus based on relative city price level
    city_rank = df.groupby("City")["Price_per_SqFt"].transform("mean").rank(pct=True)

    prop_bonus = (
        df["Property_Type"]
        .str.lower()
        .map({"villa": 0.008, "independent house": 0.005, "apartment": 0.003})
        .fillna(0.002)
    )

    annual_rate = (
        0.072
        + 0.014 * city_rank
        + prop_bonus
        + 0.004 * df["Transport_Score"]
        + 0.002 * df["Amenity_Count"].clip(0, 8)
        + 0.0012 * schools.clip(0, 10)
        + 0.0010 * hospitals.clip(0, 10)
        + 0.004 * df["Ready_to_Move"]
        + 0.003 * df["Security_Flag"]
        - 0.0004 * df["Age_of_Property"].clip(0, 40)
    ).clip(0.05, 0.14)

    df["Future_Price_5Y"] = (df["Price_in_Lakhs"] * ((1.0 + annual_rate) ** 5)).round(2)

    # ==========================================================
    # TARGET 2 (CLASSIFICATION): Good_Investment (0 or 1)
    # Domain multi-factor score: price value + BHK + readiness + livability
    # ==========================================================
    investment_score = (
        (df["Price_per_SqFt"] <= city_median_pps).astype(int) * 2
        + (df["Price_in_Lakhs"] <= city_median_price).astype(int) * 1
        + (df["BHK"] >= 3).astype(int) * 1
        + (df["Ready_to_Move"] == 1).astype(int) * 1
        + ((df["Amenity_Count"] >= 3) | (df["Transport_Score"] >= 2) | (df["Security_Flag"] == 1)).astype(int) * 1
    )

    threshold = 3
    good_inv = (investment_score >= threshold).astype(int)
    pos_ratio = good_inv.mean()
    if pos_ratio < 0.25 or pos_ratio > 0.75:
        threshold = int(investment_score.median())
        good_inv = (investment_score >= threshold).astype(int)

    df["Good_Investment"] = good_inv

    # Save outputs
    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    full_path = os.path.join(CLEAN_FOLDER, "real_estate_clean.csv")
    app_path = os.path.join(CLEAN_FOLDER, "real_estate_app_data.csv")
    summary_path = os.path.join(CLEAN_FOLDER, "dataset_summary.json")

    df.to_csv(full_path, index=False)

    if len(df) > APP_SAMPLE_ROWS:
        # Stratified sample by Good_Investment for fast Streamlit & GitHub upload
        sample_df = (
            df.groupby("Good_Investment", group_keys=False)
            .apply(lambda g: g.sample(n=int(round(APP_SAMPLE_ROWS * len(g) / len(df))), random_state=42))
            .reset_index(drop=True)
        )
    else:
        sample_df = df.copy()

    sample_df.to_csv(app_path, index=False)

    summary = {
        "raw_rows": int(raw_rows),
        "cleaned_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "app_sample_rows": int(len(sample_df)),
        "total_columns": int(len(df.columns)),
        "states_count": int(df["State"].nunique()) if "State" in df.columns else 0,
        "cities_count": int(df["City"].nunique()) if "City" in df.columns else 0,
        "good_investment_pct": round(float(df["Good_Investment"].mean() * 100), 2),
        "avg_price_lakhs": round(float(df["Price_in_Lakhs"].mean()), 2),
        "avg_future_price_5y": round(float(df["Future_Price_5Y"].mean()), 2),
        "avg_price_per_sqft": round(float(df["Price_per_SqFt"].mean()), 2),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    full_mb = os.path.getsize(full_path) / (1024 * 1024)
    app_mb = os.path.getsize(app_path) / (1024 * 1024)

    print("\n4. Cleaning & Target Summary:")
    print(f"   Raw Rows           : {raw_rows:,}")
    print(f"   Duplicates Removed : {duplicates_removed:,}")
    print(f"   Cleaned Shape      : {df.shape}")
    print(f"   Good Investment %  : {summary['good_investment_pct']}%")
    print(f"   Avg Current Price  : {summary['avg_price_lakhs']} Lakhs")
    print(f"   Avg 5Y Future Price: {summary['avg_future_price_5y']} Lakhs")
    print(f"\nDone! Saved:")
    print(f" - {full_path} ({full_mb:.2f} MB)")
    print(f" - {app_path} ({app_mb:.2f} MB) -> Lightweight file for GitHub & Streamlit")
    print(f" - {summary_path}")


if __name__ == "__main__":
    main()