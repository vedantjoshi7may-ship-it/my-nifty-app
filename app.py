import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

# App Header
st.set_page_config(page_title="Nifty 50 Predictor", layout="wide")
st.title("📈 Nifty 50: 10-Year Trend Predictor")
st.write("Analyzes 10 years of historical data to predict the next session.")

# 1. Fetch Data
@st.cache_data
def load_data():
    symbol = "^NSEI" 
    end_date = datetime.now()
    start_date = end_date - timedelta(days=3650)
    df = yf.download(symbol, start=start_date, end=end_date)
    # Ensure data is 1D for calculations
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df

try:
    data = load_data()

    # 2. Feature Engineering
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA50'] = data['Close'].rolling(window=50).mean()
    data.dropna(inplace=True)

    # Preparing Model
    data['Target'] = data['Close'].shift(-1)
    train_df = data.dropna().copy()

    X = train_df[['Close', 'MA10', 'MA50']]
    y = train_df['Target']

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    # 3. Making the Prediction
    latest_row = data.iloc[-1:][['Close', 'MA10', 'MA50']]
    prediction = model.predict(latest_row)[0]
    current_price = float(data['Close'].iloc[-1])

    # 4. Calculating Probability (Fixed the ValueError here)
    y_pred = model.predict(X)
    mae = np.mean(np.abs(y_pred - y.values))
    confidence = max(0, min(100, 100 - (mae / current_price * 1000)))

    # Display Results
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Nifty 50", f"{current_price:.2f}")
    col2.metric("Predicted Next Close", f"{prediction:.2f}")
    col3.metric("Prediction Confidence", f"{confidence:.1f}%")

    st.subheader("Nifty 50 Performance (10 Years)")
    st.line_chart(data['Close'])

except Exception as e:
    st.error(f"Waiting for Market Data... Please refresh in a moment. (Error: {e})")

st.info("Disclaimer: This tool is for educational research only. Predictions are based on historical probability, not financial certainty.")
