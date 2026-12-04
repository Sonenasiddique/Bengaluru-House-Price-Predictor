import pandas as pd
from pathlib import Path
import numpy as np
csv_path = Path(__file__).parent / "data" / "Bengaluru_House_Data.csv"
df=pd.read_csv(csv_path)
print(" --/ first 5 rows --/")
print(df.head())
print(" -- Dataset shape -- ")
print(df.shape)
print("-- Dataset columns --")
print(df.columns.tolist())
print("-- datatype -- ")
print(df.dtypes)
print("-- missing values ---")
print(df.isnull().sum())
print(" -- Duplicate rows --")
print(df.duplicated().sum())
print(" -- Basic statistic --")
print(df.describe())
print("-- info of dataset --")
print(df.info())
print("-- unique area type ")
print(df["area_type"].value_counts())
print("-- unique availability values -- ")
print(df["availability"].value_counts().head(20))
print("-- Top location values")
print(df["location"].value_counts().head(20))
print("-- size values --")
print(df["size"].value_counts().head(20))
print("-- total_sqft values")
print(df["total_sqft"].value_counts().head(20))
print("\n-- houses ith more than 10 bathrooms --")
print(df[df["bath"]>10] [["location","size","bath","price"]])
print("\n-- Total sqft values countaining '-' (range) --")
print(df[df["total_sqft"].str.contains("-",na=False)] ["total_sqft"].head(20))
print("\n-- total sqft contanning letters -- ")
print(df[df["total_sqft"].str.contains("[a-zA-Z]",regex=True,na=False)] ["total_sqft"].head(20))
range_count=df["total_sqft"].str.contains("-",na=False).sum()
unit_count=df["total_sqft"].str.contains("[a-zA-Z]",regex=True,na=False).sum()
print("-- Total sqft investigation --")
print("range count ",range_count)
print("values containning unit/text ",unit_count)
print("\n -- largest bedroom count -- ")
size_numeric=(df["size"].str.extract(r"(\d+)",expand=False).astype(float))
print(size_numeric.sort_values(ascending=True).head(20))

print(" -- Raw Extreme values -- ")
print(df["size"].head(20).to_list())
print(df["size"].value_counts().tail(20))
print("-- Extreme size example ---")
extreme=df[df["size"].str.contains(
     r"^(27|43)\s",
     regex=True,
     na=False
)]
print(extreme[["size","bath","total_sqft","price"]])
print("-- Missing values percentage --")
missing_values=df.isnull().sum()
missing_percentage=(missing_values/len(df))*100
Missing_table=pd.DataFrame({
    "Missing values":missing_values,
    "Missing values percaentage":missing_percentage
})
print(Missing_table)

