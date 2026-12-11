
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page configuration
st.set_page_config(page_title="Flight Price Predictor", layout="centered")

st.title("✈️ Flight Ticket Price Predictor")
st.write("Enter the flight details below to predict the estimated price in INR.")

# Load the pre-trained pipeline using the .sav file
@st.cache_resource
def load_model():
    return joblib.load('flight_price_rf_model_small.sav')

model_pipeline = load_model()

# Create form for user inputs
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("Airline", ['SpiceJet', 'AirAsia', 'Vistara', 'GO_FIRST', 'Indigo', 'Air_India'])
        source_city = st.selectbox("Source City", ['Delhi', 'Mumbai', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
        departure_time = st.selectbox("Departure Time", ['Evening', 'Early_Morning', 'Morning', 'Afternoon', 'Night', 'Late_Night'])
        stops = st.selectbox("Stops", ['zero', 'one', 'two_or_more'])
        duration = st.number_input("Duration (Hours)", min_value=0.5, max_value=50.0, value=2.5, step=0.5)

    with col2:
        destination_city = st.selectbox("Destination City", ['Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
        arrival_time = st.selectbox("Arrival Time", ['Night', 'Morning', 'Early_Morning', 'Afternoon', 'Evening', 'Late_Night'])
        flight_class = st.selectbox("Class", ['Economy', 'Business'])
        days_left = st.slider("Days Left Before Departure", min_value=1, max_value=50, value=20)

    submit_button = st.form_submit_button("Predict Price")

if submit_button:
    # Store inputs into a pandas DataFrame
    input_data = pd.DataFrame({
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

    # Generate Prediction
    prediction = model_pipeline.predict(input_data)[0]

    # Display Result
    st.success(f"💰 Predicted Ticket Price: ₹{prediction:,.2f}")
