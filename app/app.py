import streamlit as st
import pandas as pd
import pickle

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))

# Load training columns
columns = pickle.load(open("model/columns.pkl", "rb"))

# Title
st.title("Teen Mental Health Prediction System")

st.write("Enter student details below:")

# User Inputs
age = st.number_input("Age", min_value=10, max_value=25)

stress = st.slider("Stress Level", 0, 10)

sleep = st.slider("Sleep Hours", 0, 12)

anxiety = st.slider("Anxiety Level", 0, 10)

# Prediction Button
if st.button("Predict"):

    # Create empty dataframe with training columns
    input_data = pd.DataFrame(0, index=[0], columns=columns)

    # Fill entered values
    input_data['age'] = age
    input_data['stress_level'] = stress
    input_data['sleep_hours'] = sleep
    input_data['anxiety_level'] = anxiety

    # Predict
    prediction = model.predict(input_data)

    # Display result
    if prediction[0] == 1:
        st.error("High Depression Risk")

    else:
        st.success("Low Depression Risk")