
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

# --------------------------------
# 1. Load Model and Pickle Files
# --------------------------------

model = load_model('delivery_time_model.h5')

with open('ohe.pkl', 'rb') as file:
    ohe = pickle.load(file)

with open('traffic_mapping.pkl', 'rb') as file:
    traffic_mapping = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# --------------------------------
# 2. Streamlit Application
# --------------------------------

st.title("🚚 Food Delivery Time Prediction")

st.write(
    "Enter the order details below to estimate the food delivery time."
)

st.subheader("Order Details")


# --------------------------------
# 3. User Input Fields
# --------------------------------

distance = st.number_input(
    "Distance (km)",
    min_value=0.1,
    max_value=100.0,
    value=8.5
)

weather = st.selectbox(
    "Weather",
    ["Clear", "Rainy", "Foggy", "Windy", "Snowy"]
)

traffic = st.selectbox(
    "Traffic Level",
    ["Low", "Medium", "High"]
)

time_of_day = st.selectbox(
    "Time of Day",
    ["Morning", "Afternoon", "Evening", "Night"]
)

vehicle = st.selectbox(
    "Vehicle Type",
    ["Bike", "Scooter", "Car"]
)

preparation_time = st.number_input(
    "Preparation Time (minutes)",
    min_value=1,
    max_value=120,
    value=20
)

experience = st.number_input(
    "Courier Experience (years)",
    min_value=0,
    max_value=50,
    value=3
)


# --------------------------------
# 4. Create Input DataFrame
# --------------------------------

input_data = pd.DataFrame({
    'Distance_km': [distance],
    'Weather': [weather],
    'Traffic_Level': [traffic],
    'Time_of_Day': [time_of_day],
    'Vehicle_Type': [vehicle],
    'Preparation_Time_min': [preparation_time],
    'Courier_Experience_yrs': [experience]
})


# --------------------------------
# 5. Prediction
# --------------------------------

if st.button("Predict Delivery Time"):

    # Create a copy of original input
    prediction_data = input_data.copy()

    # One-Hot Encoding
    # Use the exact column names and order expected by the encoder
    ohe_input = prediction_data[list(ohe.feature_names_in_)]

    encoded_features = ohe.transform(ohe_input)

    encoded_df = pd.DataFrame(
        encoded_features,
        columns=ohe.get_feature_names_out()
    )

    # Ordinal Encoding
    prediction_data[['Traffic_Level']] = ordinal_encoder.transform(
        prediction_data[['Traffic_Level']]
    )

    # Drop original categorical columns
    prediction_data = prediction_data.drop(
        ['Weather', 'Time_of_Day', 'Vehicle_Type'],
        axis=1
    )

    # Concatenate encoded and numerical columns
    prediction_data = pd.concat(
        [
            prediction_data.reset_index(drop=True),
            encoded_df.reset_index(drop=True)
        ],
        axis=1
    )

    # Match the exact training feature order
    prediction_data = prediction_data[scaler.feature_names_in_]

    # Standard Scaling
    input_data_scaled = scaler.transform(prediction_data)

    # ANN Prediction
    prediction = model.predict(input_data_scaled, verbose=0)

    predicted_time = float(prediction[0][0])

    # Display Result
    st.success(
        f"Estimated Delivery Time: {predicted_time:.2f} minutes"
    )

    st.subheader("Order Details")
    st.dataframe(input_data, hide_index=True)
