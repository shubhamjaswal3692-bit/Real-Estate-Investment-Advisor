import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Output folder for EDA charts
PLOT_DIR = os.path.join("notebooks", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(os.path.join("cleaned_data", "real_estate_clean.csv"))
print("Dataset loaded successfully!")
print("Shape (rows, columns):", df.shape)
print("\nColumns list:\n", list(df.columns))
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])

sns.set_theme(style="whitegrid")


def save_fig(filename):
    path = os.path.join(PLOT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# --- 1-5: Price & Size Analysis ---
# 1. Distribution of property prices
if "Price_in_Lakhs" in df.columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(df["Price_in_Lakhs"].dropna(), bins=40, kde=True)
    plt.title("1. Distribution of Property Prices (in Lakhs)")
    save_fig("01_price_distribution.png")

# 2. Distribution of property sizes
size_col = "Size_in_SqFt" if "Size_in_SqFt" in df.columns else None
if size_col:
    plt.figure(figsize=(8, 4))
    sns.histplot(df[size_col].dropna(), bins=40, kde=True)
    plt.title("2. Distribution of Property Sizes (SqFt)")
    save_fig("02_size_distribution.png")

# 3. Price per sq ft by property type
ppsf_col = "Price_per_SqFt" if "Price_per_SqFt" in df.columns else None
if ppsf_col and "Property_Type" in df.columns:
    plt.figure(figsize=(9, 4))
    sns.boxplot(data=df, x="Property_Type", y=ppsf_col)
    plt.xticks(rotation=25)
    plt.title("3. Price per SqFt by Property Type")
    save_fig("03_ppsf_by_property_type.png")

# 4. Relationship between property size and price
if size_col and "Price_in_Lakhs" in df.columns:
    sample_df = df.sample(min(len(df), 5000), random_state=42)
    plt.figure(figsize=(8, 4))
    sns.scatterplot(data=sample_df, x=size_col, y="Price_in_Lakhs", alpha=0.4)
    plt.title("4. Property Size vs Price (in Lakhs)")
    save_fig("04_size_vs_price.png")

# 5. Outliers check in Price_per_SqFt and Size_in_SqFt
for col_name, fname in [(ppsf_col, "05_outliers_ppsf.png"), (size_col, "05_outliers_size.png")]:
    if col_name:
        plt.figure(figsize=(8, 3))
        sns.boxplot(x=df[col_name].dropna())
        plt.title(f"5. Outlier Check: {col_name}")
        save_fig(fname)

# --- 6-10: Location-based Analysis ---
# 6. Average price per sq ft by state
if ppsf_col and "State" in df.columns:
    top_states = df.groupby("State")[ppsf_col].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 4))
    top_states.plot(kind="bar")
    plt.title("6. Top 10 States by Avg Price per SqFt")
    plt.ylabel("Avg Price per SqFt")
    save_fig("06_avg_ppsf_by_state.png")

# 7. Average property price by city
if "Price_in_Lakhs" in df.columns and "City" in df.columns:
    top_cities = df.groupby("City")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 4))
    top_cities.plot(kind="bar")
    plt.title("7. Top 10 Cities by Avg Price (in Lakhs)")
    plt.ylabel("Avg Price (Lakhs)")
    save_fig("07_avg_price_by_city.png")

# 8. Median age of properties by locality (Top 10)
if "Age_of_Property" in df.columns and "Locality" in df.columns:
    med_age = df.groupby("Locality")["Age_of_Property"].median().sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 4))
    med_age.plot(kind="bar")
    plt.title("8. Top 10 Localities by Median Property Age")
    plt.ylabel("Median Age (Years)")
    save_fig("08_median_age_by_locality.png")

# 9. BHK distribution across cities (Top 6 cities)
if "BHK" in df.columns and "City" in df.columns:
    top6_cities = df["City"].value_counts().head(6).index
    sub_bhk = df[df["City"].isin(top6_cities)]
    plt.figure(figsize=(9, 4))
    sns.countplot(data=sub_bhk, x="City", hue="BHK")
    plt.title("9. BHK Distribution Across Top 6 Cities")
    save_fig("09_bhk_by_city.png")

# 10. Top 5 most expensive localities average price
if "Locality" in df.columns and "Price_in_Lakhs" in df.columns:
    top5_loc = df.groupby("Locality")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(5)
    plt.figure(figsize=(8, 4))
    top5_loc.plot(kind="barh")
    plt.title("10. Top 5 Most Expensive Localities (Avg Price in Lakhs)")
    plt.xlabel("Avg Price (Lakhs)")
    save_fig("10_top5_expensive_localities.png")

# --- 11-15: Feature Relationship & Correlation ---
# 11. Correlation heatmap of numeric features
num_df = df.select_dtypes(include=[np.number])
if not num_df.empty:
    plt.figure(figsize=(11, 8))
    corr = num_df.corr()
    sns.heatmap(corr, cmap="coolwarm", annot=False)
    plt.title("11. Correlation Heatmap (Numeric Features)")
    save_fig("11_correlation_heatmap.png")

# 12 & 13. Nearby schools & hospitals vs Price_per_SqFt
for col_n, fname, title_txt in [
    ("Nearby_Schools", "12_schools_vs_ppsf.png", "12. Nearby Schools vs Price per SqFt"),
    ("Nearby_Hospitals", "13_hospitals_vs_ppsf.png", "13. Nearby Hospitals vs Price per SqFt"),
]:
    if col_n in df.columns and ppsf_col:
        grp = df.groupby(col_n)[ppsf_col].mean()
        plt.figure(figsize=(8, 4))
        grp.plot(kind="line", marker="o")
        plt.title(title_txt)
        plt.ylabel("Avg Price per SqFt")
        save_fig(fname)

# 14. Price by Furnished_Status
if "Furnished_Status" in df.columns and "Price_in_Lakhs" in df.columns:
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="Furnished_Status", y="Price_in_Lakhs")
    plt.title("14. Price by Furnished Status")
    save_fig("14_price_by_furnished.png")

# 15. Price per SqFt by Facing direction
if "Facing" in df.columns and ppsf_col:
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x="Facing", y=ppsf_col)
    plt.title("15. Price per SqFt by Facing Direction")
    save_fig("15_ppsf_by_facing.png")

# --- 16-20: Investment / Amenities / Ownership Analysis ---
# 16. Owner_Type count
if "Owner_Type" in df.columns:
    plt.figure(figsize=(7, 4))
    df["Owner_Type"].value_counts().plot(kind="bar")
    plt.title("16. Properties by Owner Type")
    save_fig("16_owner_type_count.png")

# 17. Availability_Status count
if "Availability_Status" in df.columns:
    plt.figure(figsize=(7, 4))
    df["Availability_Status"].value_counts().plot(kind="bar")
    plt.title("17. Properties by Availability Status")
    save_fig("17_availability_status_count.png")

# 18. Parking_Space vs Price
if "Parking_Space" in df.columns and "Price_in_Lakhs" in df.columns:
    plt.figure(figsize=(7, 4))
    sns.barplot(data=df, x="Parking_Space", y="Price_in_Lakhs")
    plt.title("18. Parking Space vs Avg Price (in Lakhs)")
    save_fig("18_parking_vs_price.png")

# 19. Amenities vs Price_per_SqFt
if "Amenities" in df.columns and ppsf_col:
    amenity_cnt = df["Amenities"].fillna("").apply(
        lambda s: len([x.strip() for x in str(s).replace(";", ",").split(",") if x.strip()])
    )
    plt.figure(figsize=(8, 4))
    sns.barplot(x=amenity_cnt, y=df[ppsf_col])
    plt.xlabel("Number of Amenities")
    plt.ylabel("Avg Price per SqFt")
    plt.title("19. Amenities Count vs Price per SqFt")
    save_fig("19_amenities_vs_ppsf.png")

# 20. Public_Transport_Accessibility vs Price_per_SqFt
if "Public_Transport_Accessibility" in df.columns and ppsf_col:
    plt.figure(figsize=(7, 4))
    sns.barplot(data=df, x="Public_Transport_Accessibility", y=ppsf_col)
    plt.title("20. Public Transport Accessibility vs Price per SqFt")
    save_fig("20_transport_vs_ppsf.png")

print("\nEDA completed! All generated charts are inside 'notebooks/plots'.")