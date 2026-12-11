import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page title and layout
st.set_page_config(
    page_title="Flight Ticket Price Predictor (Decision Tree)",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("✈️ Flight Ticket Price Predictor")
st.markdown("Welcome! This predictor uses a trained Decision Tree model to forecast airline ticket fares in INR (₹) based on specific flight options.")

# Load the serialized pipeline safely
@st.cache_resource
def load_flight_model():
    return joblib.load('flight_price_dt_model.sav')

try:
    model_pipeline = load_flight_model()
    model_loaded = True
except Exception as e:
    st.error(f"Could not load the model file. Please ensure 'flight_price_dt_model.sav' is present in the deployment root. Error: {e}")
    model_loaded = False

if model_loaded:
    with st.form("input_form"):
        st.subheader("Enter Flight Specifics")
        col1, col2 = st.columns(2)

        with col1:
            airline = st.selectbox("Airline", ['SpiceJet', 'AirAsia', 'Vistara', 'GO_FIRST', 'Indigo', 'Air_India'])
            source_city = st.selectbox("Source City", ['Delhi', 'Mumbai', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
            departure_time = st.selectbox("Departure Time", ['Evening', 'Early_Morning', 'Morning', 'Afternoon', 'Night', 'Late_Night'])
            stops = st.selectbox("Stops", ['zero', 'one', 'two_or_more'])
            duration = st.number_input("Duration (in Hours)", min_value=0.5, max_value=50.0, value=2.5, step=0.5)

        with col2:
            destination_city = st.selectbox("Destination City", ['Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
            arrival_time = st.selectbox("Arrival Time", ['Night', 'Morning', 'Early_Morning', 'Afternoon', 'Evening', 'Late_Night'])
            flight_class = st.selectbox("Travel Class", ['Economy', 'Business'])
            days_left = st.slider("Days Left until Departure", min_value=1, max_value=50, value=20)

        submit_button = st.form_submit_button("Forecast Flight Price")

    if submit_button:
        # Structure user choices into target prediction shape
        input_df = pd.DataFrame({
            'airline': [airline],
            'source_city': [source_city],
            'departure_time': [departure_time],
            'stops': [stops],
            'arrival_time': [arrival_time],
            'destination_city': [destination_city],
            'class': [flight_class],
            'duration': [duration],
            'days_left': [days_left]
        })

        # Conduct inference
        try:
            pred_price = model_pipeline.predict(input_df)[0]
            st.success(f"💰 Predicted Ticket Price: **₹{pred_price:,.2f}**")
        except Exception as pred_error:
            st.error(f"Inference error occurred: {pred_error}")
