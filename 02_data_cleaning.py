import pandas as pd
from pathlib import Path

csv_path=Path(__file__).parent/"data"/"Bengaluru_House_Data.csv"
df=pd.read_csv(csv_path)
print(" Original Data shape",df.shape)

df=df.drop("society",axis=1)
print("\n -- After dropping society --")
print(df.shape)
print(df.columns.to_list())

print("Before duplicate Row Removel : ",df.duplicated().sum())
df=df.drop_duplicates()
print("-- After Duplicate row  Removel : ",df.duplicated().sum())
print("Shape After Duplicate Row Removel",df.shape)

print(df.isnull().sum())
print("\nRows with Missing values :")
print(df[df["location"].isnull()])
df=df.dropna(subset=["location"])
print("\nAfter Removing Missing Location :")
print(df.shape)
print(df.isnull().sum())
print("\nRows with Missing size")
print(df[df["size"].isnull()])
df=df.dropna(subset=["size"])
print("\nAfter Removing Missing Size Rows")
print(df.shape)
print(df.isnull().sum())
df["BHK"]=df["size"].str.extract(r"(\d+)").astype(float)
print("\n -- Rows With Missing Values --")
print(df[df["bath"].isnull()] [["location","size","BHK","total_sqft","bath","price"]])
print("\n-- Average Bathroom By BHK --")
print(df.groupby("BHK")["bath"].agg(["count","mean","median","min","max"]).head(15))
bath_median_by_bhk=df.groupby("BHK")["bath"].transform("median")
df["bath"]=df["bath"].fillna(bath_median_by_bhk)
print("\n-- Missing Bath After Bath ---")
print(df["bath"].isnull().sum())
print("\n-- Balcony Value Count --")
print(df["balcony"].value_counts(dropna=False).sort_index())
print("\nBalcony Median:",df["balcony"].median())
df["balcony"]=df["balcony"].fillna(df["balcony"].median())
print("Balcony After Filling Missing Value")
print(df["balcony"].isnull().sum())
range_count=df["total_sqft"].str.contains("-",na=False).sum()
print("\n--- Total sqft Range Values ---")
print("Number Of Range Values :",range_count)
print("\n-- Sample Total sqft Range Values ---")
print(df[df["total_sqft"].str.contains("-",na=False)]["total_sqft"].head(20).to_list())

print("Total sqft Units ")
text_value=df[df["total_sqft"].str.contains(r"[a-zA-Z]",regex=True,na=False)]["total_sqft"]
print(text_value.to_list())

def convert_sqft(value):
    # case 1
    if "-" in value:
        numbers=value.split("-")
        low=float(numbers[0])
        hight=float(numbers[1])
        return(low+hight)/2
    # case 2 sq meter
    if "Sq. Meter" in value:
        number=float(value.replace("Sq. Meter","").strip())
        return number * 10.7639
    # case 3 : sq  yard
    if "Sq. Yards" in value:
        number=float(value.replace("Sq. Yards","").strip())
        return number * 9
    # case 4 :Acres
    if "Acres" in value:
        number=float(value.replace("Acres","").strip())
        return number * 43560
    # case 5 : ccents
    if "Cents" in value:
        number=float(value.replace("Cents","").strip())
        return number * 435.6
    # case 6 : perch
    if "Perch" in value:
        number=float(value.replace("Perch","").strip())
        return number * 272.25
    # case 7:
    if "Guntha" in value:
        number=float(value.replace("Guntha","").strip())
        return number * 1089
    # case 8
    if "Grounds" in value:
        number=float(value.replace("Grounds","").strip())
        return number * 2400
    
    # case 7 :Normal number
    return float(value)
 


print("\n-- Testing Total sqft ---")
print(convert_sqft("2100-2850"))
print(convert_sqft("1200"))
print(convert_sqft("520-645"))
print(convert_sqft("1000Sq. Meter"))
print(convert_sqft("1100Sq. Yards"))
print(convert_sqft("5.31Acres"))
print(convert_sqft("3Cents"))
print(convert_sqft("4125Perch"))
print(convert_sqft("38Guntha"))
print(convert_sqft("1Grounds"))



df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

print("\n-- Total Sqft After Conversion --")
print(df["total_sqft"].head(20))

print("\nTotal Sqft Data Type:")
print(df["total_sqft"].dtype)

print("Checking Total sqft Missing Values :",df["total_sqft"].isnull().sum())
print("No Of Rows :",len(df))


print(df["BHK"].value_counts().sort_index())
df = df[df["BHK"] <=14]
print("BHK extreme value removel :")
print(df['BHK'].value_counts().sort_index())



df["sqft_per_bhk"]=df["total_sqft"] / df["BHK"]
print("\n-- Smallest Bhk Per sqft ---")
print(
    df.sort_values("sqft_per_bhk") [["size","total_sqft","BHK","sqft_per_bhk","bath","price"]].head(20)
)
print("\n-- sqft less than 300 ---")
low_sqft=df[df["sqft_per_bhk"] < 300]
print("Number of Properties :",len(low_sqft))
print(
    low_sqft[["size","BHK","total_sqft","sqft_per_bhk","bath","price"]].head(30)
)

print("\n-- sqft less than 100 ---")
less_sqft=df[df["sqft_per_bhk"] < 100]
print("Number Of sqft Less Than 100 :",len(less_sqft))
print(
    less_sqft[["size","BHK","total_sqft","sqft_per_bhk","bath","price"]]
)

print("Before Removing Suspicious total_sqft : ",df.shape)
df =df[df["sqft_per_bhk"] >= 100]
print("After Removing Suspicious total_Sqft :",df.shape)

print("\n-- Minimum Sqft Per BHK After Cleaning --")

print(
    df[
        ["size", "BHK", "total_sqft", "sqft_per_bhk", "bath", "price"]
    ].sort_values("sqft_per_bhk").head(10)
)

print("\n--Extreme bhk Values ---")
extreme_bhk=df[df["BHK"]>10]
print("Number of Properties :",len(extreme_bhk))
print(
    extreme_bhk[
        ["size", "BHK", "total_sqft", "sqft_per_bhk", "bath", "balcony", "price"]
    ].sort_values("BHK")
)
df["price_per_sqft"]=(df["price"]*100000 / df["total_sqft"])
print("\n--- price per sqft statistic ---")
print(df["price_per_sqft"].describe())

print("\n-- low price per sqft ---")
print(df[[
    "location","size","BHK","total_sqft","price","price_per_sqft"
]].sort_values("price_per_sqft").head(10))

print("\n-- hightest price per sqft ---")
print( df[[
    "location","size","BHK","total_sqft","price","price_per_sqft"
]].sort_values("price_per_sqft",ascending=False).head(10))

print("\n-- very large propertiies --")
large_properties=df[df["total_sqft"] > 100000 ]
print(
    large_properties[[
        "location","size","BHK","total_sqft","price","price_per_sqft"
    ]].sort_values("total_sqft",ascending=False)
)
print("\n-- Total sqft Before Removing ---",df.shape)
df=df[df["total_sqft"] <=100000]
print("\n-- Total sqft After Removing ---",df.shape)

print("\n-- very large propertiies --")
large_properties=df[df["total_sqft"] > 100000 ]
print(" Number of Properties :",len(large_properties))

print("--price per sqft statistic--")
print(df["price_per_sqft"].describe())

print("\n-- low price per sqft ---")
print(df[[
    "location","size","BHK","total_sqft","price","price_per_sqft"
]].sort_values("price_per_sqft").head(15))

print("\n-- hightest price per sqft ---")
print( df[[
    "location","size","BHK","total_sqft","price","price_per_sqft"
]].sort_values("price_per_sqft",ascending=False).head(15))

print("\n-- Detailed High Price Per Sqft Properties --")

high_price_sqft = df.sort_values(
    "price_per_sqft", ascending=False
).head(20)

df = df[df['price_per_sqft'] >= 100]
print(
    high_price_sqft[
        [
            "location",
            "size",
            "BHK",
            "total_sqft",
            "price",
            "price_per_sqft"
        ]
    ].to_string(index=False)
)

Q1 = df["price_per_sqft"].quantile(0.25)
Q3 = df["price_per_sqft"].quantile(0.75)

IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Upper Bound:", upper_bound)

price_outliers = df[df["price_per_sqft"] > upper_bound]

print("Number of Price Outliers:", len(price_outliers))

location_median_price=df.groupby("location")["price_per_sqft"].transform("median")
df["location_median_price_per_sqft"]=location_median_price


df["price_sqft_ratio"]=(df["price_per_sqft"] / df["location_median_price_per_sqft"])

print("\n-- Highest Location Price Ratios --")

print(
    df[
        [
            "location",
            "size",
            "BHK",
            "total_sqft",
            "price",
            "price_per_sqft",
            "location_median_price_per_sqft",
            "price_sqft_ratio"
        ]
    ]
    .sort_values("price_sqft_ratio", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("Number of unique locations:", df["location"].nunique())

print("\nTop 30 locations:")

print(df["location"].value_counts().head(30))

location_count=df["location"].value_counts()
print("\n-- Location Frequency ---")
print(location_count.describe())

print("\n-- Location appearing once--")
print((location_count == 1).sum())

print("\n-- Location appearing 5 times or less ---")
print((location_count <= 5).sum())

# Remove extra spaces from location names
df["location"] = df["location"].str.strip()

# Convert multiple spaces into a single space
df["location"] = df["location"].str.replace(r"\s+", " ", regex=True)

print("Unique locations after basic cleaning:", df["location"].nunique())

print("\nLocations containing 'Raja Rajeshwari':")
print(
    df[df["location"].str.lower().str.contains("raja rajeshwari", na=False)]
    ["location"]
    .value_counts()
)


print("\n-- Location  with fewer than 10 properties  --")
print((location_count < 10).sum())
print("\n-- properties belonging to those rare properties ---")
print((location_count[location_count < 10]).sum())


# Count how many properties are present in each location
location_counts = df["location"].value_counts()

# Keep locations with at least 10 properties
#df["location"] = df["location"].apply(
   # lambda x: x if location_counts[x] >= 10 else "Other"
#)

print("Unique locations after grouping rare locations:")
print(df["location"].nunique())

print("\nLocation counts:")
print(df["location"].value_counts())

print("\n========== PRICE ANALYSIS ==========")

print("\nPrice Statistics:")
print(df["price"].describe())

print("\nLowest 10 Prices:")
print(df[["location", "BHK", "total_sqft", "price"]]
      .sort_values("price")
      .head(10))

print("\nHighest 10 Prices:")
print(df[["location", "BHK", "total_sqft", "price"]]
      .sort_values("price", ascending=False)
      .head(10))


cleaned_path= Path(__file__).parent/ "data" / "cleaned_bengaluru_house_data.csv"
df.to_csv(cleaned_path,index=False)
print("\n cleaned dataset saved successfully! ")
print(cleaned_path)

