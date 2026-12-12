import streamlit as st
import pickle
import pandas as pd

# UI improvement 1: browser tab title and icon (must be the first Streamlit call)
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

# Load the saved model (churn_predictor.pkl must be in the same folder as this file)
with open("churn_predictor.pkl", "rb") as file:
    model = pickle.load(file)

# The 7 features, in the SAME order and with the SAME encoding used to train the model
FEATURES = ["SeniorCitizen", "Partner", "tenure", "Contract",
            "InternetService", "PaperlessBilling", "MonthlyCharges"]

# Function to make predictions
def predict_churn(model, features):
    customer = pd.DataFrame([features], columns=FEATURES)
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]
    return prediction, probability

# Streamlit app
def main():
    # Required: full name in the page header
    st.title("Customer Churn Predictor")
    st.caption("Built by Joshua Santos")
    st.write("Enter the customer's details below to predict whether the customer will leave (churn):")

    # UI improvement 2: group the inputs into two columns
    col1, col2 = st.columns(2)
    with col1:
        senior = st.radio("Senior citizen (65 or older)?", ("No", "Yes"), horizontal=True)
        partner = st.radio("Has a partner?", ("No", "Yes"), horizontal=True)
        paperless = st.radio("Paperless billing?", ("No", "Yes"), horizontal=True)
        tenure = st.number_input("Tenure (months with the company)", min_value=0, max_value=72, step=1, value=12)
    with col2:
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["No", "DSL", "Fiber optic"])
        monthly = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=200.0, step=0.01, value=70.0)

    # Convert the inputs to the numeric codes the model was trained with
    yes_no = {"No": 0, "Yes": 1}
    contract_code = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    internet_code = {"No": 0, "DSL": 1, "Fiber optic": 2}

    # Prepare features for prediction (same order as FEATURES)
    features = [yes_no[senior], yes_no[partner], tenure, contract_code[contract],
                internet_code[internet], yes_no[paperless], monthly]

    # Prediction
    if st.button("Predict", type="primary", use_container_width=True):
        prediction, probability = predict_churn(model, features)

        # UI improvement 3: show the result in color
        if prediction == 1:
            st.error("Prediction: Likely to CHURN")
        else:
            st.success("Prediction: Likely to STAY")

        # UI improvement 4: show the churn probability visually
        st.metric("Estimated churn probability", f"{probability:.0%}")
        st.progress(float(probability))

if __name__ == "__main__":
    main()
