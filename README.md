# Heart Disease Prediction App

## Project Description
This project uses machine learning to predict whether a patient may have heart disease based on health information.

The application uses a Logistic Regression classification model trained using the UCI Heart Disease Cleveland dataset.

## Features
- Enter patient health information.
- Predict the likelihood of heart disease.
- Display prediction results.
- Display the estimated probability of heart disease.

## Machine Learning Model
The model was trained using:
- Logistic Regression
- Scikit-learn
- StandardScaler
- SimpleImputer

## Dataset
UCI Heart Disease Dataset (Cleveland Cohort).

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## How to Run the Application

1. Install the required packages:

   pip install -r requirements.txt

2. Run the application:

   streamlit run classification_app.py

## Files
- classification_app.py: Streamlit application.
- classification_model.joblib: Saved machine learning model.
- requirements.txt: Required Python packages.
- README.md: Project description and instructions.
