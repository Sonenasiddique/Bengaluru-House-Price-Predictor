import pandas as pd
from pathlib import Path


project_path=Path(__file__).parent
csv_path= Path(__file__).parent/"data"/"cleaned_bengaluru_house_data.csv"
df=pd.read_csv(csv_path)

print("\n==== EDA =====")
print("\n--  Dataset shape ---")
print(df.shape)
print("-- Dataset head --")
print(df.head())

print("=== Price Deatil === ")
print(df["price"].describe())
print("\n=== 10 Lowest price ===")
print(df[["location","BHK","total_sqft","price"]].sort_values("price").head(10))
print("\n=== 10 Highest Price ===")
print(df[["location","BHK","total_sqft","price"]].sort_values("price",ascending=False).head(10))

print("\n=== price outlier detection ===")
Q1=df["price"].quantile(0.25)
Q3=df["price"].quantile(0.75)

IQR= Q3-Q1
lower_bound= Q1 - 1.5 * IQR 
Upper_bound= Q3 + 1.5 * IQR

print("  Q1 :",Q1)
print(" Q3  :",Q3)
print(" IQR  :",IQR)
print(" Lower bound :",lower_bound)
print(" Upper bound :",Upper_bound)

df = df[(df['price'] >= lower_bound) & (df['price'] <= Upper_bound)]

outlier=df[
    (df["price"] < lower_bound) |
    (df["price"]  > Upper_bound)
]

print("\n=== Number of potential price outlier === :",len(outlier))
print("\n=== Lowest potential price outlier === ")
print(df[[
    "location","BHK","total_sqft","price"
]].sort_values("price").head(10))

print("\n=== Highest potential outlier ===")
print(df[[
    "location","BHK","total_sqft","price"
]].sort_values("price",ascending=False).head(10))



print("\n========== PRICE PER SQFT ANALYSIS ==========")

# Price is stored in lakhs, so multiply by 100,000 to convert to rupees
df["price_per_sqft"] = (
    df["price"] * 100000 / df["total_sqft"]
)

print("\nPrice per sqft statistics:")
print(df["price_per_sqft"].describe())

print("\n10 highest prices per sqft:")

print(
    df[["location", "BHK", "total_sqft", "price", "price_per_sqft"]]
    .sort_values("price_per_sqft", ascending=False)
    .head(10)
)

print("\n========== INVESTIGATE EXTREME PRICES ==========")

# Load the original dataset for comparison
original_path = project_path / "data" / "Bengaluru_House_Data.csv"
original_df = pd.read_csv(original_path)

# Inspect the highest price-per-sqft listings in the cleaned data
suspicious = df.nlargest(10, "price_per_sqft")

print(
    suspicious[
        ["location", "size", "BHK", "total_sqft", "price", "price_per_sqft"]
    ].to_string(index=False)
)

print("\nOriginal records with price = 750 lakh:")
print(
    original_df[original_df["price"] == 750]
    [["location", "size", "total_sqft", "bath", "balcony", "price"]]
    .to_string(index=False)
)

print("\n========== VERIFY ORIGINAL RECORDS BY PRICE ==========")

prices_to_check = [750, 500, 2250, 2600, 1400, 1063, 1250, 3600, 400, 718]

for price in prices_to_check:
    matches = original_df[original_df["price"] == price]

    print(f"\nPrice: {price} lakh")

    if matches.empty:
        print("No original record found for this price.")
    else:
        print(
            matches[
                ["location", "size", "total_sqft", "bath", "balcony", "price"]
            ].head(10).to_string(index=False)
        )


print("\n========== INVESTIGATE HIGH PRICE PER SQFT ==========")

# Work on a copy so the original DataFrame is unchanged
check_df = df.copy()

# Calculate price per square foot
check_df["price_per_sqft"] = (
    check_df["price"] * 100000 / check_df["total_sqft"]
)

# Display the 15 highest values
highest_price_sqft = check_df.nlargest(15, "price_per_sqft")

print(
    highest_price_sqft[
        ["location", "size", "total_sqft", "price", "price_per_sqft"]
    ].to_string(index=False)
)

print("\n========== PRICE PER SQFT OUTLIER ANALYSIS ==========")

Q1 = check_df["price_per_sqft"].quantile(0.25)
Q3 = check_df["price_per_sqft"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)

outliers = check_df[
    (check_df["price_per_sqft"] < lower_bound)
    | (check_df["price_per_sqft"] > upper_bound)
]

print("Number of potential outliers:", len(outliers))
print(
    "Percentage of potential outliers:",
    round(len(outliers) / len(check_df) * 100, 2),
    "%"
)


print("\n==== Top 20 Extreme Property Records ====")

top_20=check_df.nlargest(20,"price_per_sqft")

for _,row in top_20.iterrows():
    matches=original_df[
     (original_df["price"] ==row["price"])   &
     (original_df["total_sqft"].astype(str).str.strip() == str(row["total_sqft"]))
    ]
    if not matches.empty:
        original_location = matches.iloc[0]["location"]
    else:
        original_location = "original location not matched"
    """print(
        f"Location: {original_location} | "
        f"Size: {row['size']} | "
        f"Area: {row['total_sqft']} sqft | "
        f"Price: {row['price']} lakh | "
        f"Price/sqft: {row['price_per_sqft']:.2f}"
    )"""


    print("\n========== TOP 20 EXTREME PROPERTY RECORDS ==========")

top20 = check_df.nlargest(20, "price_per_sqft")

original_df = pd.read_csv(original_path)

# Convert simple numeric area strings to numbers.
# Values such as "2100 - 2850" remain missing for this comparison.
original_df["area_numeric"] = pd.to_numeric(
    original_df["total_sqft"],
    errors="coerce"
)

for _, row in top20.iterrows():

    matches = original_df[
        (original_df["price"] == row["price"])
        & (
            (original_df["area_numeric"] - row["total_sqft"]).abs()
            < 0.01
        )
    ]

    print(
        f"\nCleaned record: {row['total_sqft']} sqft, "
        f"{row['price']} lakh"
    )

    if matches.empty:
        print("No matching original record found using numeric area.")
    else:
        print(
            matches[
                ["location", "size", "total_sqft", "bath", "balcony", "price"]
            ].to_string(index=False)
        )

print("\n========== BEDROOM-AREA CONSISTENCY CHECK ==========")

check_df["sqft_per_bhk"] = (
    check_df["total_sqft"] / check_df["BHK"]
)

print(
    check_df.nsmallest(20, "sqft_per_bhk")[
        ["location", "size", "BHK", "total_sqft",
         "price", "sqft_per_bhk"]
    ].to_string(index=False)
)

print("\n========== LOW AREA PER BEDROOM ANALYSIS ==========")

low_area = check_df[check_df["sqft_per_bhk"] < 150]

print("Total properties:", len(check_df))
print("Properties below 150 sqft per bedroom:", len(low_area))

print(
    "Percentage:",
    round(len(low_area) / len(check_df) * 100, 2),
    "%"
)

print("\nBedroom count distribution:")
print(low_area["BHK"].value_counts().sort_index())

print("\nSample of flagged properties:")
print(
    low_area[
        ["location", "size", "BHK", "total_sqft", "price", "sqft_per_bhk"]
    ].head(20).to_string(index=False)
)

import matplotlib.pyplot as plt

print("\n========== PRICE DISTRIBUTION ==========")

plt.figure(figsize=(10, 6))

plt.hist(df["price"], bins=50, edgecolor="black")

plt.title("Distribution of Bengaluru House Prices")
plt.xlabel("Price (in lakhs)")
plt.ylabel("Number of Properties")

plt.tight_layout()
plt.show()

print("\n========== PRICE BY BEDROOM COUNT ==========")

price_by_bhk = (
    df.groupby("BHK")["price"]
    .median()
    .sort_index()
)

print(price_by_bhk)

plt.figure(figsize=(10, 6))

plt.bar(
    price_by_bhk.index.astype(str),
    price_by_bhk.values,
    edgecolor="black"
)

plt.title("Median House Price by Bedroom Count")
plt.xlabel("Number of Bedrooms (BHK)")
plt.ylabel("Median Price (in lakhs)")

plt.tight_layout()
plt.show()

print("\n========== PROPERTY COUNT BY BEDROOM COUNT ==========")

bhk_counts = df["BHK"].value_counts().sort_index()

print(bhk_counts)



print("\n========== RARE BEDROOM CATEGORIES ==========")

rare_bhk = df[df["BHK"] >= 11]

print(
    rare_bhk[
        ["location", "size", "BHK", "total_sqft", "bath", "price"]
    ].sort_values("BHK")
)

print("\n========== CHECK ORIGINAL RARE BHK RECORDS ==========")

rare_original = original_df[
    original_df["size"].astype(str).str.contains(
        r"11|12|13|16|19|27",
        regex=True,
        na=False
    )
]

print(
    rare_original[
        ["location", "size", "total_sqft", "bath", "price"]
    ].to_string(index=False)
)



print("\n========== TOP 20 LOCATIONS BY MEDIAN PRICE ==========")

location_prices = (
    df.groupby("location")["price"]
    .median()
    .sort_values(ascending=False)
    
).head(20)

print(location_prices)




print("\n========== AREA VS PRICE ==========")

print(df[["total_sqft", "price"]].describe())

plt.figure(figsize=(10, 6))

plt.scatter(
    df["total_sqft"],
    df["price"],
    alpha=0.4
)

plt.title("Property Area vs House Price")
plt.xlabel("Total Area (sq ft)")
plt.ylabel("Price (in lakhs)")

plt.tight_layout()
plt.show()

print("\n=== Numerical Feature Correlation ====")

numeric_col=["price","total_sqft","BHK","balcony","bath"]
correlation_matrix = df[numeric_col].corr()

print(correlation_matrix.round(2))

plt.figure(figsize=(8,6))
plt.imshow(correlation_matrix,vmin=-1,vmax=1,aspect="auto")
plt.colorbar(label="correlation")

plt.xticks(
    range(len(numeric_col)),
    numeric_col,
    rotation=45
)
plt.yticks(
    range(len(numeric_col)),
    numeric_col
)

plt.title("correaltion between numeric values")
plt.tight_layout()
plt.show()

print("\n=== Bathroom And Balcony Check ====")

print("identical value :",(df["bath"] == df["balcony"]).all())
print("different value :",(df["bath"] != df["balcony"]).sum())

print("\n========== ORIGINAL DATA CHECK ==========")

print("Original bathroom values:")
print(original_df["bath"].value_counts().head(10))

print("\nOriginal balcony values:")
print(original_df["balcony"].value_counts().head(10))

print("\n========== CLEANED DATA CHECK ==========")

print("Cleaned bathroom values:")
print(df["bath"].value_counts().sort_index())

print("\nCleaned balcony values:")
print(df["balcony"].value_counts().sort_index())

print("\n=== Area Type Analysis ===")
print("\n == Number Of Properties By Area Type ")
print(df["area_type"].value_counts())

print("\n=== Median price by area type === ")
print(
    df.groupby("area_type")["price"].median().sort_values(ascending=False)
)

print("\n========== LOCATION PRICE ANALYSIS ==========")

location_median_prices = (
    df.groupby("location")["price"]
    .median()
    .sort_values(ascending=False)
)

print("\n10 Locations with Highest Median Prices:")
print(location_median_prices.head(10))

print("\n10 Locations with Lowest Median Prices:")
print(location_median_prices.tail(10))

print("\n========== AVAILABILITY ANALYSIS ==========")

print("\nTop 10 Availability Categories by Property Count:")
print(df["availability"].value_counts().head(10))

print("\nMedian Price by Availability:")
print(
    df.groupby("availability")["price"]
    .median()
    .sort_values(ascending=False)
    .head(10)
)
print("\nTop 10 Availability Categories by Property Count:")
print(df["availability"].value_counts().head(10))

