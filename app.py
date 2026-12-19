
import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("loan_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page settings
st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="🏦")

st.title("Loan Eligibility Prediction System")
st.write("Enter your details to check your loan eligibility.")

# Applicant information
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Term (Days)", min_value=0, value=360)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Prediction button
if st.button("Check Loan Eligibility"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)[0]

    if prediction == "Y":
        st.success("Congratulations! Your loan is predicted to be eligible.")
    else:
        st.error("Your loan is predicted to be ineligible.")
