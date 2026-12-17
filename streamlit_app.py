
import streamlit as st
import requests

st.title("Loan Default Prediction")
st.write("Enter Customer Details")

features = [f"X{i}" for i in range(1, 24)]

customer_data = {}

for feature in features:
    customer_data[feature] = st.number_input(
        feature,
        value=0.0
    )

customer_data["Unnamed: 0"] = st.number_input(
    "Customer ID",
    value=0.0
)

if st.button("Predict"):

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=customer_data
        )

        if response.status_code == 200:
            result = response.json()

            st.success("Prediction Completed")

            st.write("Prediction:", result["prediction"])
            st.write("Default Probability:", result["default_probability"])
            st.write("Risk Band:", result["risk_band"])

        else:
            st.error("Prediction Failed")
            st.write(response.text)

    except Exception as e:
        st.error(f"Connection Error: {e}")
