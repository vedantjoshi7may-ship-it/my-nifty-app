import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

# App Header
st.set_page_config(page_title="Nifty 50 Predictor", layout="wide")
st.title("📈 Nifty 50: 10-Year Trend Predictor")
st.write("Analyzes historical patterns to predict the next day's movement.")

# 1. Fetch Data (Last 10 Years)
@st.cache_data
def load_data():
    symbol = "^NSEI"  # Nifty 50 Ticker
    end_date = datetime.now()
    start_date = end_date - timedelta(days=3650) # 10 Years
    df = yf.download(symbol, start=start_date, end=end_date)
    return df

data = load_data()

# 2. Feature Engineering
data['MA10'] = data['Close'].rolling(window=10).mean()
data['MA50'] = data['Close'].rolling(window=50).mean()
data['Returns'] = data['Close'].pct_change()
data.dropna(inplace=True)

# Preparing Model
# We use Previous Close, MA10, and MA50 to predict the Next Day's Close
data['Target'] = data['Close'].shift(-1)
train_df = data.dropna()

X = train_df[['Close', 'MA10', 'MA50']]
y = train_df['Target']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. Making the Prediction
latest_data = data.iloc[-1:][['Close', 'MA10', 'MA50']]
prediction = model.predict(latest_data)[0]
current_price = data['Close'].iloc[-1]

# 4. Calculating Probability/Confidence
# Based on the Standard Error of the model vs historical volatility
errors = np.abs(model.predict(X) - y)
confidence = max(0, 100 - (errors.mean() / current_price * 100))

# Display Results
col1, col2, col3 = st.columns(3)
col1.metric("Current Nifty 50", f"{current_price:.2f}")
col2.metric("Predicted (Next Session)", f"{prediction:.2f}")
col3.metric("Prediction Confidence", f"{confidence:.1f}%")

st.subheader("Historical Context (10 Years)")
st.line_chart(data['Close'])

st.info("Disclaimer: This is an AI model based on historical data. Market investments are subject to risk. Use for educational purposes only.")