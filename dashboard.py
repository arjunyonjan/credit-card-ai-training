import streamlit as st
import requests

st.set_page_config(page_title="Credit Default Predictor", layout="centered")
st.title("💳 Credit Default Predictor")
st.markdown("Enter customer details to predict default probability.")

API_URL = "http://localhost:8000/predict"

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        limit = st.number_input("Credit Limit", min_value=0, value=50000)
        sex = st.selectbox("Sex", ["Male", "Female"])
        education = st.selectbox("Education", ["Graduate", "University", "High School", "Others"])
        marriage = st.selectbox("Marriage", ["Married", "Single", "Others"])
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
    with col2:
        st.subheader("Payment Status")
        pay_0 = st.selectbox("PAY_0 (Sep)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay_2 = st.selectbox("PAY_2 (Aug)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay_3 = st.selectbox("PAY_3 (Jul)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay_4 = st.selectbox("PAY_4 (Jun)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay_5 = st.selectbox("PAY_5 (May)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        pay_6 = st.selectbox("PAY_6 (Apr)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    with col3:
        st.subheader("Bill Amounts")
        bill1 = st.number_input("BILL_AMT1", value=0)
        bill2 = st.number_input("BILL_AMT2", value=0)
        bill3 = st.number_input("BILL_AMT3", value=0)
        bill4 = st.number_input("BILL_AMT4", value=0)
        bill5 = st.number_input("BILL_AMT5", value=0)
        bill6 = st.number_input("BILL_AMT6", value=0)

    st.subheader("Payment Amounts")
    col4, col5, col6 = st.columns(3)
    with col4:
        pay_amt1 = st.number_input("PAY_AMT1", value=0)
        pay_amt2 = st.number_input("PAY_AMT2", value=0)
    with col5:
        pay_amt3 = st.number_input("PAY_AMT3", value=0)
        pay_amt4 = st.number_input("PAY_AMT4", value=0)
    with col6:
        pay_amt5 = st.number_input("PAY_AMT5", value=0)
        pay_amt6 = st.number_input("PAY_AMT6", value=0)

    submitted = st.form_submit_button("Predict")

if submitted:
    sex_map = {"Male": 1, "Female": 2}
    edu_map = {"Graduate": 1, "University": 2, "High School": 3, "Others": 4}
    mar_map = {"Married": 1, "Single": 2, "Others": 3}
    payload = {
        "LIMIT_BAL": limit, "SEX": sex_map[sex], "EDUCATION": edu_map[education],
        "MARRIAGE": mar_map[marriage], "AGE": age, "PAY_0": pay_0,
        "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5,
        "PAY_6": pay_6, "BILL_AMT1": bill1, "BILL_AMT2": bill2,
        "BILL_AMT3": bill3, "BILL_AMT4": bill4, "BILL_AMT5": bill5,
        "BILL_AMT6": bill6, "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3, "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6,
    }
    try:
        resp = requests.post(API_URL, json=payload, timeout=10).json()
        prob = resp["probability"]
        pred = resp["class"]
        st.markdown("---")
        st.subheader("Prediction")
        if pred == 1:
            st.error(f"⚠️ **DEFAULT** — Probability: {prob*100:.1f}%")
        else:
            st.success(f"✅ **NO DEFAULT** — Probability: {prob*100:.1f}%")
        st.progress(prob)
    except Exception as e:
        st.error(f"API error: {e}")
