import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="AI Hospital",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI HOSPITAL")
st.subheader("Smart Patient Risk Prediction System")

st.write("Enter Patient Details")

age = st.number_input("Patient Age", 1, 100, 25)
gender = st.selectbox("Gender", ["Male", "Female"])
department = st.selectbox(
    "Department",
    ["Cardiology", "Neurology", "Orthopedics", "General Medicine", "Pediatrics"]
)
disease = st.selectbox(
    "Disease",
    ["Diabetes", "Hypertension", "Heart Disease", "Asthma", "Infection"]
)
bp = st.number_input("Blood Pressure", 50, 250, 120)
sugar = st.number_input("Sugar Level", 50, 400, 100)
stay = st.number_input("Stay Days", 1, 100, 3)

if st.button("🔍 Predict Risk"):

    model = joblib.load("Python_Code/hospital_risk_model.pkl")

    patient = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Department": [department],
        "Disease": [disease],
        "BP": [bp],
        "Sugar_Level": [sugar],
        "Stay_Days": [stay]
    })

    prediction = model.predict(patient)[0]

    st.success(f"Predicted Risk Level: {prediction}")

st.caption("Educational project using synthetic patient data.")