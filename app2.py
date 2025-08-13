import json
import streamlit as st
from insurance_calculator import InsuranceCalculator  # Ensure this module is in the same directory or installed


def process_fhir_data(uploaded_file):
    if not uploaded_file:
        st.warning("⚠️ Please upload a FHIR bundle in JSON format.")
        return

    try:
        fhir_bundle = json.load(uploaded_file)

        calculator = InsuranceCalculator(fhir_bundle)
        is_eligible, reasons = calculator.check_eligibility()
        premium_info = calculator.calculate_premium()  # Should return (amount, [risk factors])

        eligibility_status = "✅ Eligible for Insurance" if is_eligible else "❌ Not Eligible for Insurance"

        if is_eligible and premium_info:
            premium_amount, risk_factors = premium_info
            premium_display = f"${premium_amount:.2f}"
            risk_factors = risk_factors or ["No risk factors affecting premium"]
        else:
            premium_display = "Not calculated (ineligible)"
            risk_factors = []

        # Display results
        st.markdown("## 🩺 Insurance Result")
        if is_eligible:
            st.success(eligibility_status)
        else:
            st.error(eligibility_status)

        st.markdown(f"**Calculated Monthly Premium:** {premium_display}")

        with st.expander("📌 Disqualifying Reasons"):
            st.json(reasons if reasons else ["No disqualifications"])

        with st.expander("📊 Risk Factors Affecting Premium"):
            st.json(risk_factors)

    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")


# ---- Streamlit UI ----
st.set_page_config(page_title="Insurance Calculator", layout="centered")
st.title("🩺 Insurance Eligibility & Premium Calculator")
st.markdown("Upload a **FHIR bundle** (`.json`) to check insurance eligibility and calculate premium.")

uploaded_file = st.file_uploader("Step 1: Upload FHIR Bundle", type=["json"])

if st.button("Analyze"):
    process_fhir_data(uploaded_file)
