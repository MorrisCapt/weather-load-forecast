# Weather-Driven Load Forecasting (Germany, daily)

Forecasts daily German electricity consumption from temperature, calendar and lagged load, and backtests it
against naive baselines on a 2-year rolling-origin holdout (2016-2017).

## Result
2-year holdout (2016-2017), rolling-origin backtest, MAE in GWh/day.

![Forecast vs actual, last 60 days](docs/dashboard_forecast.png)

![Backtest metrics](docs/dashboard_metrics.png)

| Model | 1-day MAE | 1-day MAPE % | 7-day MAE | 7-day MAPE % |
|---|---|---|---|---|
| Persistence (t-h) | 102.30 | 7.72 | 50.97 | 3.79 |
| Seasonal naive (t-7) | 50.97 | 3.79 | 50.97 | 3.79 |
| LightGBM, calendar + lags only | 23.10 | 1.75 | 35.14 | 2.60 |
| LightGBM + weather | **22.83** | **1.73** | **32.57** | **2.42** |

- The weather model cuts MAE by 55% (1-day) and 36% (7-day) versus seasonal naive.
- Weather adds little at 1 day ahead (1.2% lower MAE than the no-weather model), because yesterday's load already carries most of the temperature signal.
- At 7 days ahead, weather features lower MAE by 7.3% versus the same model without them.
- Single run on one holdout; no confidence intervals.

## Data (open, no API key)
- Load: [Open Power System Data](https://data.open-power-system-data.org/), Germany daily consumption 2006-2017
- Weather: [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api), daily mean temperature, mean of Berlin, Hamburg, Munich, Cologne, Frankfurt

## Method
- Features: temperature, temperature anomaly vs pre-2016 day-of-year norm, heating/cooling degree-days (18 C base), day of week, month, seasonal sine/cosine, load lags (h, 7, 14)
- Model: LightGBM, refit every 30 days on an expanding window (no look-ahead)
- Baselines: persistence and seasonal naive; ablation without weather isolates what temperature adds

## Limitations
- Uses observed temperature, not weather forecasts. The 7-day weather gain is therefore an upper bound: real forecasts at that range are less accurate
- Unweighted city mean, not population-weighted; Germany-wide load only
- Daily resolution; no holiday calendar beyond day-of-week and season

## Run
```
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python weather_load_forecast.py --horizon 1
python weather_load_forecast.py --horizon 7
streamlit run dashboard.py
```