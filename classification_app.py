import streamlit as st
import pandas as pd
import joblib

# Load the saved machine learning model
model = joblib.load("classification_model.joblib")

# App title
st.title("Heart Disease Prediction App")

st.write("Enter patient information below to predict the likelihood of heart disease.")

# Patient information inputs
age = st.number_input("Age", min_value=1, max_value=120, value=50)

sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])

trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)

chol = st.number_input("Cholesterol", min_value=50, max_value=600, value=200)

fbs = st.selectbox("Fasting Blood Sugar", [0, 1])

restecg = st.selectbox("Resting ECG Results", [0, 1, 2])

thalch = st.number_input("Maximum Heart Rate", min_value=50, max_value=250, value=150)

exang = st.selectbox("Exercise-Induced Angina", [0, 1])

oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0)

slope = st.selectbox("Slope", [1, 2, 3])

ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])

thal = st.selectbox("Thalassemia", [3, 6, 7])

# Prediction button
if st.button("Predict Heart Disease"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalch": thalch,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Display result
    if prediction == 1:
        st.error("Prediction: Heart Disease Detected")
    else:
        st.success("Prediction: No Heart Disease Detected")

    # Display probability
    probability = model.predict_proba(input_data)[0][1]

    st.write("Probability of Heart Disease:")
    st.write(f"{probability * 100:.2f}%")
