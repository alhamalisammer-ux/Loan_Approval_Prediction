import streamlit as st
import pandas as pd
import pickle

# Page settings
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Load model and tools
model = pickle.load(open("loan_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
.big-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #FFFFFF;
}
.subtitle {
    text-align: center;
    color: #B0B0B0;
    font-size: 18px;
    margin-bottom: 30px;
}
.card {
    background-color: #1E2230;
    padding: 25px;
    border-radius: 18px;
    margin-bottom: 20px;
}
.result-box {
    text-align: center;
    font-size: 26px;
    font-weight: bold;
    padding: 20px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="big-title">🏦 Loan Approval Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A machine learning web app that predicts whether a loan application is approved or rejected.</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# Input sections
st.subheader("👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 25)
    gender = st.selectbox("Gender", ["male", "female"])
    education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
    emp_exp = st.number_input("Employment Experience (Years)", 0, 60, 2)

with col2:
    income = st.number_input("Annual Income", 0, 1000000, 50000)
    home = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    cred_hist = st.number_input("Credit History Length", 0, 50, 5)

st.subheader("💰 Loan Details")

col3, col4 = st.columns(2)

with col3:
    loan_amount = st.number_input("Loan Amount", 0, 1000000, 10000)
    loan_rate = st.number_input("Interest Rate (%)", 0.0, 50.0, 10.0)

with col4:
    loan_percent = st.number_input("Loan Percent Income", 0.0, 1.0, 0.20)
    intent = st.selectbox(
        "Loan Intent",
        ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    )

default = st.selectbox("Previous Loan Defaults on File", ["No", "Yes"])

st.markdown("---")

# Predict button
if st.button("🔍 Predict Loan Status", use_container_width=True):

    input_data = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_emp_exp": emp_exp,
        "loan_amnt": loan_amount,
        "loan_int_rate": loan_rate,
        "loan_percent_income": loan_percent,
        "cb_person_cred_hist_length": cred_hist,
        "credit_score": credit_score,
        "person_gender": gender,
        "person_education": education,
        "person_home_ownership": home,
        "loan_intent": intent,
        "previous_loan_defaults_on_file": default
    }])

    input_data = pd.get_dummies(input_data, drop_first=True)
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    num_cols = [
        "person_age",
        "person_income",
        "person_emp_exp",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
        "credit_score"
    ]

    input_data[num_cols] = scaler.transform(input_data[num_cols])

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]
    st.write("Approval probability:", prob[1])
    if prediction == 1:
        st.success("✅ Loan Approved")
        st.balloons()
    else:
        st.error("❌ Loan Rejected")

st.markdown("---")