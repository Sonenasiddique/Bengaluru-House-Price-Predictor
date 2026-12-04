import pandas as pd
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt


project_path = Path(__file__).parent
csv_path = project_path / "data" / "cleaned_bengaluru_house_data.csv"


df = pd.read_csv(csv_path)
print(" === Dataset shape : ===")
print(df.shape)

print("=== Dataset columns : ===")
print(df.columns.to_list())

print("=== Dataset head values : ====")
print(df.head())

print("=== Null values of Dataset : ====")
print(df.isnull().sum())

print(df.columns)




df = df.drop("size",axis=1)
df = df.drop("location_median_price_per_sqft",axis=1,errors='ignore')

df = df.drop("price_sqft_ratio",axis=1,errors='ignore')

df = df.drop("price_per_bhk",axis=1,errors='ignore')


categorical_columns=[
    "area_type",
    "location",
    "availability"
]


print("\n==== Selecting Features And Target ====")




feature_columns = [
    "area_type",
    "availability",
    "location",
    "BHK",
    "total_sqft",
    "bath",
    "balcony",
    "price_per_sqft"
]

# Keep original features for later error investigation
X_original = df[feature_columns].copy()
y = df["price"].copy()


# Apply One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=['area_type','availability','location'],
    dtype=int
)

# Select encoded features

X = df.drop("price",axis=1)

print("\nEncoded feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nRemaining categorical columns:")
print(X.select_dtypes(include=['object']).columns.tolist())


print("\n==== Splitting Data ====")

from sklearn.model_selection import train_test_split

X_train, X_test, X_train_details,X_test_details,y_train, y_test = train_test_split(
    X,
    X_original,
    y,
    test_size=0.2,
    random_state=42
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)






print("\n========== TRAINING LINEAR REGRESSION ==========")

from sklearn.linear_model import LinearRegression

model = LinearRegression()
#print(X_train.select_dtypes(include=['object']).columns)
model.fit(X_train, y_train)

print("\nModel training completed successfully!")


print("\n==== Making  Prediction ==== ")
y_pred = model.predict(X_test)

print(" first 10 actual price : ")
print(y_test.head(10).to_list())
print(" first 10 prdicted price : ")
print(y_pred[:10])

print("\n=== Model Evaluation ====")

from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score)

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = mean_squared_error(y_test,y_pred) ** 0.5
r2 = r2_score(y_test,y_pred)
print("\n Mean Absolute Error (MAE) : ",mae)
print("\nMean Squared Error (MSE)  :",mse)
print("\nRoot Mean Squared Error (RMSE) :",rmse)
print("\nR - Squared : ",r2)

print("\n === RANDOM FOREST MODEL ====")

from sklearn.ensemble import RandomForestRegressor
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs= -1 
)

rf_model.fit(X_train,y_train)

rf_y_pred= rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test,rf_y_pred)
rf_mse = mean_squared_error(y_test,rf_y_pred)
rf_rmse = mean_squared_error(y_test,rf_y_pred) ** 0.5
rf_r2 = r2_score(y_test,rf_y_pred)

print("\nRandom   Forest Mean Absolute Error (MAE) : ",rf_mae)
print("\nRandom Forest Mean Squared Error (MSE)  :",rf_mse)
print("\nRandom Forest Root Mean Squared Error (RMSE) :",rf_rmse)
print("\nRandom Forest R - Squared : ",rf_r2)

print("\n=== Actual VS Predicted Prices ===")

comparison = pd.DataFrame({
    "Actual_price":y_test.to_numpy(),
    "Predicted_price":rf_y_pred

})

comparison["Absolute error"] =(
    comparison["Actual_price"] -
    comparison["Predicted_price"]
).abs()

print(comparison.head(10).round(2))

print("\n=== Largest Prediction Error ===")
print(
    comparison
    .sort_values("Absolute error",ascending=False).
    head(10).
    round(2)
)

print("\n==== Invistigating Large Value ==== ")

error_details = X_test_details.copy()

error_details["Actual Price"] = y_test
error_details["Predicted Price"] = rf_y_pred

error_details["Absolute Error"] = (
    error_details["Actual Price"] -
     error_details["Predicted Price"]
).abs()

largest_errors = error_details.sort_values(
    by="Absolute Error",
    ascending=False
).head(10)

print(
    largest_errors[
        [
           "location",
           "area_type",
          "BHK",
            "total_sqft",
            "bath",
            "balcony",
            "Actual Price",
            "Predicted Price",
            "Absolute Error"
        ]
    ].round(2)
)


print("\n========== FULL DETAILS OF LARGEST ERRORS ==========")

print(
    largest_errors[
        [
            "location",
            "area_type",
            "BHK",
            "total_sqft",
            "bath",
            "balcony",
            "Actual Price",
            "Predicted Price",
            "Absolute Error"
        
        ]
    ].to_string(index=False)
)

from pathlib import Path
import joblib

base_dir = Path(__file__).resolve().parent.parent
model_dir = base_dir / "House_Price_Prediction"
model_dir.mkdir(exist_ok=True)

joblib.dump(model,model_dir/'rf_model.pkl')
joblib.dump(X.columns.to_list(),model_dir/'columns.pkl')
print(f"saved in :{model_dir}")