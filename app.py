import streamlit as st
from utils import fetch_data, forecast_prophet, forecast_arima, train_lstm, predict_lstm_future, ensure_models_dir
import plotly.graph_objs as go
import pandas as pd
import joblib
import time

st.set_page_config(page_title='Stock Price Prediction', layout='wide')
st.title('Stock Price Prediction Web App (Demo)')

ticker = st.text_input('Ticker (e.g. AAPL, MSFT, GOOGL)', value='AAPL')
col1, col2 = st.columns(2)
with col1:
    period = st.selectbox('History period', ['1y','2y','5y','10y'], index=2)
    interval = st.selectbox('Data interval', ['1d','1wk','1mo'], index=0)
with col2:
    model_choice = st.selectbox('Model', ['Prophet','Auto ARIMA','LSTM (TensorFlow)'])
    forecast_days = st.slider('Forecast horizon (days)', min_value=7, max_value=365, value=30)
    run = st.button('Run Forecast')

if run:
    with st.spinner('Fetching data...'):
        try:
            df = fetch_data(ticker, period=period, interval=interval)
        except Exception as e:
            st.error(f'Error fetching data: {e}')
            st.stop()

    st.subheader('Historical Close Price')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Close'))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    if model_choice == 'Prophet':
        with st.spinner('Training Prophet model...'):
            m, forecast = forecast_prophet(df, periods=forecast_days)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='Forecast'))
            fig2.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Historical'))
            fig2.update_layout(title='Prophet Forecast', height=500)
            st.plotly_chart(fig2, use_container_width=True)
            st.success('Prophet forecast ready.')
    elif model_choice == 'Auto ARIMA':
        with st.spinner('Training Auto ARIMA...'):
            model, forecast_df = forecast_arima(df, periods=forecast_days)
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat'], name='Forecast'))
            fig3.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Historical'))
            fig3.update_layout(title='ARIMA Forecast', height=500)
            st.plotly_chart(fig3, use_container_width=True)
            st.success('ARIMA forecast ready.')
    else:
        st.info('Training a small LSTM (may take time on CPU)...')
        with st.spinner('Training LSTM...'):
            model, scaler = train_lstm(df, epochs=5)
            forecast_lstm = predict_lstm_future(model, scaler, df, periods=forecast_days)
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=forecast_lstm['ds'], y=forecast_lstm['yhat'], name='Forecast'))
            fig4.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Historical'))
            fig4.update_layout(title='LSTM Forecast', height=500)
            st.plotly_chart(fig4, use_container_width=True)
            st.success('LSTM forecast ready.')

st.markdown('---')
st.markdown('**Disclaimer:** This app is for educational/demo purposes only. Do NOT use it for real trading decisions.')
