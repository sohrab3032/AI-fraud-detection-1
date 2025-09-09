import streamlit as st
import joblib
import pandas as pd

st.title("💳 Fraud Detection App")

# Load model safely
try:
    model = joblib.load('xgb_model.pkl')
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# File uploader
uploaded_file = st.file_uploader("📂 Upload a CSV file with transaction data", type=["csv"])

if uploaded_file is not None:
    # Read CSV
    try:
        data = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Failed to read CSV: {e}")
        st.stop()

    st.write("📊 Data preview:")
    st.dataframe(data.head())

    # Ensure feature alignment
    expected_features = model.feature_names_in_
    if not all(feature in data.columns for feature in expected_features):
        st.error("❌ Uploaded CSV does not contain the required features.")
        st.stop()
    data = data[expected_features]  # Reorder

    # Predict
    predictions = model.predict(data)
    data['Fraud Prediction'] = predictions

    st.write("✅ Prediction results:")
    st.dataframe(data)

    # Download
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download predictions as CSV",
        data=csv,
        file_name='fraud_predictions.csv',
        mime='text/csv',
    )
