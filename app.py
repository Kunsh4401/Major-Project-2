import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Healthcare AI", layout="wide")

# ---------------------------
# LOAD MODELS
# ---------------------------

diabetes_model = pickle.load(open("models/diabetes_model.pkl","rb"))
heart_model = pickle.load(open("models/heart_model.pkl","rb"))
kidney_model = pickle.load(open("models/kidney_model.pkl","rb"))
liver_model = pickle.load(open("models/liver_model.pkl","rb"))

# ---------------------------
# SIDEBAR
# ---------------------------

st.sidebar.title("Healthcare AI System")

page = st.sidebar.selectbox(
"Select Module",
[
"Home",
"Diabetes Prediction",
"Heart Disease Prediction",
"Kidney Disease Prediction",
"Liver Disease Prediction",
"Psychiatrist Chatbot"
]
)

# ---------------------------
# HOME PAGE
# ---------------------------

if page == "Home":

    st.title("AI Healthcare Diagnosis System")

    st.write("This AI system predicts the risk of major diseases using machine learning.")

    st.subheader("Modules Included")

    st.write("• Diabetes Prediction")
    st.write("• Heart Disease Prediction")
    st.write("• Kidney Disease Prediction")
    st.write("• Liver Disease Prediction")
    st.write("• Mental Health Chatbot")

    st.info("Developed for Major Project Presentation")

# ---------------------------
# DIABETES
# ---------------------------

elif page == "Diabetes Prediction":

    st.title("Diabetes Prediction")

    pregnancies = st.number_input("Pregnancies",0,20)
    glucose = st.number_input("Glucose Level")
    bp = st.number_input("Blood Pressure")
    bmi = st.number_input("BMI")
    age = st.number_input("Age")

    if st.button("Predict Diabetes"):

        data = np.array([[pregnancies,glucose,bp,bmi,age,0,0,0]])

        prediction = diabetes_model.predict(data)

        if prediction[0] == 1:
            st.error("High Risk of Diabetes")
        else:
            st.success("Low Risk of Diabetes")

# ---------------------------
# HEART
# ---------------------------

elif page == "Heart Disease Prediction":

    st.title("Heart Disease Prediction")

    age = st.number_input("Age")
    sex = st.selectbox("Sex",[0,1])
    cp = st.number_input("Chest Pain Type")
    trestbps = st.number_input("Resting Blood Pressure")
    chol = st.number_input("Cholesterol")
    thalach = st.number_input("Max Heart Rate")

    if st.button("Predict Heart Disease"):

        data = np.array([[age,sex,cp,trestbps,chol,thalach]])

        prediction = heart_model.predict(data)

        if prediction[0] == 1:
            st.error("Heart Disease Risk Detected")
        else:
            st.success("Heart Looks Healthy")

# ---------------------------
# KIDNEY
# ---------------------------

elif page == "Kidney Disease Prediction":

    st.title("Kidney Disease Prediction")

    age = st.number_input("Age")
    bp = st.number_input("Blood Pressure")
    creatinine = st.number_input("Serum Creatinine")
    bun = st.number_input("BUN Level")
    gfr = st.number_input("GFR")

    if st.button("Predict Kidney Disease"):

        data = np.array([[age,bp,creatinine,bun,gfr]])

        prediction = kidney_model.predict(data)

        if prediction[0] == 1:
            st.error("Kidney Disease Risk Detected")
        else:
            st.success("Kidney Function Normal")

# ---------------------------
# LIVER
# ---------------------------

elif page == "Liver Disease Prediction":

    st.title("Liver Disease Prediction")

    age = st.number_input("Age")
    total_bilirubin = st.number_input("Total Bilirubin")
    direct_bilirubin = st.number_input("Direct Bilirubin")
    alkaline = st.number_input("Alkaline Phosphotase")
    alt = st.number_input("ALT")

    if st.button("Predict Liver Disease"):

        data = np.array([[age,total_bilirubin,direct_bilirubin,alkaline,alt]])

        prediction = liver_model.predict(data)

        if prediction[0] == 1:
            st.error("Liver Disease Risk Detected")
        else:
            st.success("Liver Condition Normal")

# ---------------------------
# CHATBOT
# ---------------------------

elif page == "Psychiatrist Chatbot":

    st.title("Mental Health Support Chatbot")

    user_input = st.text_input("Talk to the chatbot")

    if user_input:

        msg = user_input.lower()

        if "sad" in msg or "depressed" in msg:
            st.write("I'm sorry you're feeling this way. Talking to friends or a counselor may help.")

        elif "stress" in msg:
            st.write("Try relaxation techniques like deep breathing or short walks.")

        elif "anxious" in msg:
            st.write("Anxiety can be managed with meditation and proper rest.")

        elif "hello" in msg:
            st.write("Hello! How are you feeling today?")

        else:
            st.write("I'm here to listen. Tell me more about how you feel.")