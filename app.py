
import streamlit as st
import pickle
import pandas as pd
import sklearn

# Load saved model, scaler and features
with open("loan_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("loan_scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

with open("loan_features.pkl", "rb") as file:
    model_columns = pickle.load(file)

st.title("Loan Approval Prediction")
st.header("Enter Loan Applicant Details")

# Numerical inputs
loan = st.number_input("Requested Loan Amount ($)",
                       min_value=5000, max_value=2500000,
                       value=44000)

fico = st.slider("FICO Score", 300, 850, 634)

income = st.number_input("Monthly Gross Income ($)",
                         min_value=0, max_value=19997,
                         value=5154)

housing = st.number_input("Monthly Housing Payment ($)",
                          min_value=0, max_value=49500,
                          value=1669)

bankrupt = st.selectbox("Ever Bankrupt or Foreclosed", [0, 1])

# Categorical inputs
reason = st.selectbox("Reason for Loan", [
    "cover_an_unexpected_cost",
    "credit_card_refinancing",
    "home_improvement",
    "major_purchase",
    "other",
    "debt_consolidation"
])

fico_group = st.selectbox("FICO Score Group", [
    "poor", "fair", "good", "very_good", "excellent"
])

employment = st.selectbox("Employment Status", [
    "full_time", "part_time", "unemployed"
])

sector = st.selectbox("Employment Sector", [
    "consumer_discretionary",
    "information_technology",
    "energy",
    "consumer_staples",
    "communication_services",
    "materials",
    "utilities",
    "real_estate",
    "health_care",
    "industrials",
    "financials",
    "Unknown"
])

lender = st.selectbox("Lender", ["A", "B", "C"])

# Create input DataFrame
input_data = pd.DataFrame({
    "Requested_Loan_Amount": [loan],
    "FICO_score": [fico],
    "Monthly_Gross_Income": [income],
    "Monthly_Housing_Payment": [housing],
    "Ever_Bankrupt_or_Foreclose": [bankrupt],
    "Reason": [reason],
    "Fico_Score_group": [fico_group],
    "Employment_Status": [employment],
    "Employment_Sector": [sector],
    "Lender": [lender]
})

# Encode categorical variables
input_data_encoded = pd.get_dummies(input_data)

# Add missing predictor columns
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

# Match training column order
input_data_encoded = input_data_encoded[model_columns]

# Standardize inputs
input_data_scaled = scaler.transform(input_data_encoded)

# Predict loan approval
if st.button("Evaluate Loan"):
    prediction = model.predict(input_data_scaled)[0]
    probability = model.predict_proba(input_data_scaled)[0, 1]

    if prediction == 1:
        st.write("Predicted Result: Approved")
    else:
        st.write("Predicted Result: Denied")

    st.write("Approval Probability:", round(probability * 100, 2), "%")

st.write("Educational model demonstration only.")
