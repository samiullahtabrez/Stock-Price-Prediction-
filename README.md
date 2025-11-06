# Stock Price Prediction Web App (Streamlit)

This is a complete Streamlit-based stock price prediction web app (demo-quality).
It supports:
- Historical data fetching with `yfinance`
- Quick forecasting using Prophet
- Auto ARIMA forecasting using `pmdarima`
- Optional simple LSTM model using TensorFlow (may be slow on CPU)
- Interactive plots with Plotly
- Save/Load models (joblib / TensorFlow)

## How to run
1. Create a virtual environment (recommended) with Python 3.9-3.12:
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Notes
- This project downloads data from Yahoo Finance via `yfinance`.
- Prophet training is fast for small datasets; LSTM training can be slow and is provided as an example.
- For production or heavy use, consider caching models and using GPUs.

## Structure
- `app.py` — Streamlit front-end
- `models/` — saved models (created at runtime)
- `utils.py` — helper functions for data fetching and model training
- `requirements.txt` — pinned dependencies (updated to late-2025 stable releases)
