import streamlit as st
import numpy as np
import joblib

# ── Load saved model and scaler ───────────────────────────────
model  = joblib.load("loan_model.pkl")
scaler = joblib.load("loan_scaler.pkl")

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

# ── Header ────────────────────────────────────────────────────
st.title("🏦 Loan Approval Predictor")
st.markdown("Fill in the applicant details below to predict loan approval status.")
st.markdown("---")

# ── Input Fields ──────────────────────────────────────────────
st.subheader("👤 Personal Details")
col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.slider("Number of Dependents", 
                                  min_value=0, max_value=5, value=0)
    education        = st.selectbox("Education", 
                                     ["Graduate", "Not Graduate"])
    self_employed    = st.selectbox("Self Employed", 
                                     ["No", "Yes"])

with col2:
    income_annum = st.number_input("Annual Income (₹)", 
                                    min_value=0, 
                                    max_value=10000000, 
                                    value=500000, 
                                    step=10000)
    loan_term    = st.slider("Loan Term (Years)", 
                              min_value=2, max_value=20, value=10)
    cibil_score  = st.slider("CIBIL Score", 
                              min_value=300, max_value=900, value=650)

st.markdown("---")
st.subheader("💰 Loan & Asset Details")
col3, col4 = st.columns(2)

with col3:
    loan_amount              = st.number_input("Loan Amount (₹)", 
                                                min_value=0, 
                                                max_value=50000000, 
                                                value=1000000, 
                                                step=10000)
    residential_assets_value = st.number_input("Residential Assets Value (₹)", 
                                                min_value=0, 
                                                max_value=50000000, 
                                                value=1000000, 
                                                step=10000)
    commercial_assets_value  = st.number_input("Commercial Assets Value (₹)", 
                                                min_value=0, 
                                                max_value=50000000, 
                                                value=500000, 
                                                step=10000)

with col4:
    luxury_assets_value = st.number_input("Luxury Assets Value (₹)", 
                                           min_value=0, 
                                           max_value=50000000, 
                                           value=200000, 
                                           step=10000)
    bank_asset_value    = st.number_input("Bank Asset Value (₹)", 
                                           min_value=0, 
                                           max_value=50000000, 
                                           value=300000, 
                                           step=10000)

st.markdown("---")

# ── Encode inputs EXACTLY as training pipeline did ────────────
education_enc     = 1 if education     == "Graduate" else 0
self_employed_enc = 1 if self_employed == "Yes"       else 0

# ── Assemble feature array in EXACT same column order ─────────
input_data = np.array([[
    no_of_dependents,
    education_enc,
    self_employed_enc,
    income_annum,
    loan_amount,
    loan_term,
    cibil_score,
    residential_assets_value,
    commercial_assets_value,
    luxury_assets_value,
    bank_asset_value
]])

# ── Scale using saved scaler ──────────────────────────────────
input_scaled = scaler.transform(input_data)

# ── Predict Button ────────────────────────────────────────────
if st.button("🔍 Predict Loan Status", use_container_width=True):
    prediction  = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"✅ Loan APPROVED")
        st.metric(label="Approval Confidence", 
                  value=f"{probability[1] * 100:.1f}%")
    else:
        st.error(f"❌ Loan REJECTED")
        st.metric(label="Rejection Confidence", 
                  value=f"{probability[0] * 100:.1f}%")

    st.markdown("---")
    st.subheader("📋 Input Summary")
    summary = {
        "No. of Dependents":          no_of_dependents,
        "Education":                  education,
        "Self Employed":              self_employed,
        "Annual Income (₹)":          income_annum,
        "Loan Amount (₹)":            loan_amount,
        "Loan Term (Years)":          loan_term,
        "CIBIL Score":                cibil_score,
        "Residential Assets (₹)":     residential_assets_value,
        "Commercial Assets (₹)":      commercial_assets_value,
        "Luxury Assets (₹)":          luxury_assets_value,
        "Bank Assets (₹)":            bank_asset_value,
    }
    import pandas as pd
    summary_df = pd.DataFrame(summary.items(), columns=["Feature", "Value"])
    summary_df["Value"] = summary_df["Value"].astype(str)
    st.dataframe(summary_df, use_container_width=True)

st.markdown("---")
st.caption("ABA Project | Logistic Regression | Loan Approval Prediction")
