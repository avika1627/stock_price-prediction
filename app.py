import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib

# Title of the app
st.title("Stocks Predictor Avika")
st.markdown("Predict stock prices using an LSTM neural network.")

# Load the trained model and scaler (files must be in the same folder)
model = load_model("stock_lstm_model.h5")
scaler = joblib.load("scaler.save")

# Function to fetch stock data
@st.cache_data
def fetch_stock_data(ticker):
    data = yf.download(ticker, period="5y", interval="1d")
    data.reset_index(inplace=True)
    return data

# Function to preprocess data for LSTM
def preprocess_data(data):
    scaled_data = scaler.transform(data["Close"].values.reshape(-1,1))
    return scaled_data

# Function to prepare sequences for LSTM
def prepare_sequences(data, time_step=60):
    X = []
    for i in range(time_step, len(data)):
        X.append(data[i-time_step:i,0])
    X = np.array(X)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return X

# Sidebar for user input
st.sidebar.header("Stock Ticker")
ticker_input = st.sidebar.text_input("Enter stock ticker (e.g., AAPL):", "AAPL")

if ticker_input:
    st.subheader(f"Fetching data for {ticker_input} ...")
    data = fetch_stock_data(ticker_input)
    
    if data.empty:
        st.error("No data found for this ticker. Please try another one.")
    else:
        st.write("Latest 5 rows of data:")
        st.dataframe(data.tail())
        
        # Preprocess and prepare sequences
        scaled_data = preprocess_data(data)
        X = prepare_sequences(scaled_data)
        
        # Make predictions
        predictions = model.predict(X, verbose=0)
        predictions = scaler.inverse_transform(predictions)
        
        # Plot predicted vs actual prices
        st.subheader("Predicted vs Actual Closing Prices")
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(data["Date"][-len(predictions):], predictions, color='red', label="Predicted")
        ax.plot(data["Date"][-len(predictions):], data["Close"].tail(len(predictions)), color='blue', label="Actual")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price ($)")
        ax.legend()
        st.pyplot(fig)
        
        # Predict next day price
        last_60_days = scaled_data[-60:].reshape(1,60,1)
        next_day_scaled = model.predict(last_60_days, verbose=0)
        next_day_price = scaler.inverse_transform(next_day_scaled)[0][0]
        
        st.sidebar.subheader("Next Day Prediction")
        st.sidebar.write(f"Predicted stock price for {ticker_input} tomorrow: ${next_day_price:.2f}")
