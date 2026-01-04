import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ===============================
# Load model, encoders, and feature order
# ===============================
model = joblib.load("claim_rf_model.pkl")
label_encoders = joblib.load("label_encoders (1).pkl")
model_features = joblib.load("model_features.pkl")

st.set_page_config(page_title="Insurance Claim Status Predictor", layout="wide")

st.title("🏥 Insurance Claim Status Predictor")
st.write("Input claim details below to predict whether it will be Accepted or Rejected.")

# ===============================
# Input form
# ===============================
with st.form("claim_form"):
    st.subheader("Claim Details")

    user_input = {}

    # Dynamically create inputs based on feature types
    for feature in model_features:
        if feature in label_encoders:
            # Categorical
            options = list(label_encoders[feature].classes_)
            user_input[feature] = st.selectbox(feature, options)
        else:
            # Numerical
            user_input[feature] = st.number_input(feature, value=0.0)

    submitted = st.form_submit_button("Predict Claim Status")

if submitted:
    # Convert to DataFrame
    input_df = pd.DataFrame([user_input])

    # Encode categorical features
    for col, le in label_encoders.items():
        if col in input_df.columns:
            input_df[col] = le.transform(input_df[col])

    # Reorder columns to match training
    input_df = input_df[model_features]

    # Make prediction
    prediction = model.predict(input_df)
    prediction_label = "Accepted" if prediction[0] == 0 else "Rejected"

    st.success(f"Predicted Claim Status: **{prediction_label}**")
