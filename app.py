import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# --- Page Setup ---
st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
st.title("🏠 Bengaluru House Price Prediction")
st.write("Enter house details to predict price")

model = joblib.load("rf_model.pkl")
expected_columns = joblib.load("columns.pkl")


# --- Get Options From Columns.pkl ---
# Your model was trained with get_dummies, so columns look like location_Whitefield, area_type_Super built-up Area
def get_options(prefix):
    return sorted([c.replace(prefix, "") for c in expected_columns if c.startswith(prefix)])

locations = get_options("location_")
area_types = get_options("area_type_")
availabilities = get_options("availability_")

# --- Frontend Inputs ---
col1, col2 = st.columns(2)

with col1:
    location = st.selectbox("Location", locations)
    area_type = st.selectbox("Area Type", area_types)
    availability = st.selectbox("Availability", availabilities)
    Bedroom = st.number_input("Bedroom", min_value=1, max_value=15, value=2)

with col2:
    total_sqft = st.number_input("Total Sqft", min_value=200, max_value=50000, value=1200)
    bath = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    balcony = st.number_input("Balcony", min_value=0, max_value=10, value=1)
    price_per_sqft = st.number_input("Price Per Sqft (₹)", min_value=300, max_value=30000, value=8000)

# --- Predict Button ---
if st.button("Predict Price", type="primary"):
    # Create empty row with all 0s, same order as training
    input_data = pd.DataFrame(0, index=[0], columns=expected_columns)

    # Fill numeric features
    if "BHK" in input_data.columns:
        input_data["BHK"] = Bedroom
    if "total_sqft" in input_data.columns:
        input_data["total_sqft"] = total_sqft
    if "bath" in input_data.columns:
        input_data["bath"] = bath
    if "balcony" in input_data.columns:
        input_data["balcony"] = balcony
    if "price_per_sqft" in input_data.columns:
        input_data["price_per_sqft"] = price_per_sqft

    # Fill one-hot features
    for col in [f"location_{location}", f"area_type_{area_type}", f"availability_{availability}"]:
        if col in input_data.columns:
            input_data[col] = 1

    # Predict
    prediction = model.predict(input_data)[0]

    st.success(f"### Predicted Price: ₹ {prediction:.2f} Lakhs")
    st.write(f"That is approx ₹ {prediction * 100000:,.0f}")
    st.balloons()
 
