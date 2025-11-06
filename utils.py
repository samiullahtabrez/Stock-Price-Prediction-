import yfinance as yf
import pandas as pd
import numpy as np
import os
from prophet import Prophet
from pmdarima import auto_arima
import joblib
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def fetch_data(ticker, period='5y', interval='1d'):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No data found for ticker {ticker}")
    df.reset_index(inplace=True)
    df = df[['Date','Open','High','Low','Close','Adj Close','Volume']]
    return df

def forecast_prophet(df, periods=30):
    m = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
    dfp = df[['Date','Close']].rename(columns={'Date':'ds','Close':'y'})
    m.fit(dfp)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast

def forecast_arima(df, periods=30):
    series = df['Close'].astype(float)
    model = auto_arima(series, seasonal=False, error_action='ignore', suppress_warnings=True)
    fc, confint = model.predict(n_periods=periods, return_conf_int=True)
    last_date = df['Date'].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    forecast_df = pd.DataFrame({'ds': future_dates, 'yhat': fc, 'yhat_lower': confint[:,0], 'yhat_upper': confint[:,1]})
    return model, forecast_df

def create_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def prepare_lstm_data(df, lookback=60):
    data = df['Close'].values.reshape(-1,1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i-lookback:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler

def train_lstm(df, epochs=5, lookback=60):
    X, y, scaler = prepare_lstm_data(df, lookback)
    model = create_lstm_model((X.shape[1], 1))
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
    return model, scaler

def predict_lstm_future(model, scaler, df, periods=30, lookback=60):
    data = df['Close'].values.reshape(-1,1)
    scaled = scaler.transform(data)
    last_seq = scaled[-lookback:]
    preds = []
    cur_seq = last_seq.copy()
    for _ in range(periods):
        x = cur_seq.reshape((1, lookback, 1))
        p = model.predict(x, verbose=0)[0,0]
        preds.append(p)
        cur_seq = np.roll(cur_seq, -1)
        cur_seq[-1] = p
    preds = scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()
    last_date = df['Date'].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    out = pd.DataFrame({'ds': future_dates, 'yhat': preds})
    return out

def ensure_models_dir():
    if not os.path.exists('models'):
        os.makedirs('models')
