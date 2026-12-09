"""Weather-driven daily electricity load forecast for Germany, backtested against naive baselines.

Data (both open, no API key):
  * Load: Open Power System Data, Germany daily consumption (GWh), 2006-2017
  * Weather: Open-Meteo historical archive, daily mean temperature for 5 large German cities

Run:  python weather_load_forecast.py            (needs internet access to Open-Meteo)
      python weather_load_forecast.py --smoke    (pipeline test only, NOT a weather result)
"""
import argparse
import json
import urllib.request

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

OPSD_URL = "https://raw.githubusercontent.com/jenfly/opsd/master/opsd_germany_daily.csv"
CITIES = {"Berlin": (52.52, 13.41), "Hamburg": (53.55, 9.99), "Munich": (48.14, 11.58),
          "Cologne": (50.94, 6.96), "Frankfurt": (50.11, 8.68)}
START, END = "2006-01-01", "2017-12-31"
TEST_START = "2016-01-01"          # last two years held out
BASE_T = 18.0                      # heating / cooling degree-day base (deg C)


def load_series(path=None):
    df = pd.read_csv(path or OPSD_URL, parse_dates=["Date"], index_col="Date")
    return df


def fetch_temperature():
    frames = []
    for name, (lat, lon) in CITIES.items():
        url = ("https://archive-api.open-meteo.com/v1/archive"
               f"?latitude={lat}&longitude={lon}&start_date={START}&end_date={END}"
               "&daily=temperature_2m_mean&timezone=Europe%2FBerlin")
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)["daily"]
        frames.append(pd.Series(d["temperature_2m_mean"], index=pd.to_datetime(d["time"]), name=name))
    return pd.concat(frames, axis=1).mean(axis=1).rename("temp")


def climatology(temp, cutoff, window=15):
    """Smoothed day-of-year mean temperature from data BEFORE the test period only (no leakage)."""
    t = temp[temp.index < cutoff]
    c = t.groupby(t.index.day_of_year).mean().reindex(range(1, 367)).interpolate().bfill().ffill()
    pad = pd.concat([c.iloc[-window:], c, c.iloc[:window]])
    return pad.rolling(window, center=True, min_periods=1).mean().iloc[window:-window]


def build_features(load, weather, horizon=1, cutoff=TEST_START):
    """horizon = days ahead. Load lags used are >= horizon, so nothing unavailable at forecast time is used."""
    X = pd.DataFrame(index=load.index)
    for c in weather.columns:
        X[c] = weather[c]
    if "temp" in X:
        clim = climatology(X["temp"], cutoff)
        X["hdd"] = (BASE_T - X["temp"]).clip(lower=0)
        X["cdd"] = (X["temp"] - BASE_T).clip(lower=0)
        X["temp_anom"] = X["temp"] - X.index.day_of_year.map(clim).values
        X["temp_lag1"] = X["temp"].shift(1)
    X["dow"] = X.index.day_of_week
    X["month"] = X.index.month
    X["doy_sin"] = np.sin(2 * np.pi * X.index.day_of_year / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * X.index.day_of_year / 365.25)
    for lag in sorted({horizon, 7, 14}):
        if lag >= horizon:
            X[f"lag{lag}"] = load.shift(lag)
    X["lag_h"] = load.shift(horizon)        # persistence baseline at this horizon
    return X


def metrics(y, p):
    return {"MAE": float(np.mean(np.abs(y - p))),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "MAPE_%": float(np.mean(np.abs((y - p) / y)) * 100)}


def backtest(load, X, test_start=TEST_START, refit_every=30):
    """Rolling-origin backtest: expanding training window, refit every `refit_every` days."""
    data = X.join(load.rename("y")).dropna()
    test_idx = data.index[data.index >= test_start]
    preds = pd.Series(index=test_idx, dtype=float)
    feats = [c for c in data.columns if c != "y"]
    for i in range(0, len(test_idx), refit_every):
        block = test_idx[i:i + refit_every]
        train = data[data.index < block[0]]
        m = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                          min_child_samples=10, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)
        m.fit(train[feats], train["y"])
        preds.loc[block] = m.predict(data.loc[block, feats])
    actual = data.loc[test_idx, "y"]
    out = {
        "Persistence (t-h)": metrics(actual, data.loc[test_idx, "lag_h"]),
        "Seasonal naive (t-7)": metrics(actual, data.loc[test_idx, "lag7"]),
        "LightGBM + weather": metrics(actual, preds),
    }
    base = out["Seasonal naive (t-7)"]["MAE"]
    out["LightGBM + weather"]["MAE_reduction_vs_seasonal_naive_%"] = (1 - out["LightGBM + weather"]["MAE"] / base) * 100
    base_df = pd.DataFrame({"actual": actual, "forecast": preds,
                            "seasonal_naive": data.loc[test_idx, "lag7"],
                            "persistence": data.loc[test_idx, "lag_h"]})
    return out, base_df, m, feats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="pipeline test using wind/solar columns instead of temperature")
    ap.add_argument("--horizon", type=int, default=1, help="days ahead to forecast (1-7)")
    ap.add_argument("--opsd", help="local copy of opsd_germany_daily.csv")
    a = ap.parse_args()

    raw = load_series(a.opsd)
    load = raw["Consumption"]
    if a.smoke:
        weather = raw[["Wind", "Solar"]]
        print("SMOKE TEST: wind/solar used as stand-in features; results are NOT a weather-driven result.")
    else:
        weather = fetch_temperature().to_frame()
    res, pred_df, model, feats = backtest(load, build_features(load, weather, a.horizon))
    # Ablation: same model with calendar + lag features only, to isolate what weather adds
    nowx, nowx_df, *_ = backtest(load, build_features(load, pd.DataFrame(index=load.index), a.horizon))
    res["LightGBM calendar+lags only (no weather)"] = nowx["LightGBM + weather"]
    print(pd.DataFrame(res).T.round(2).to_string())
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    print("\nFeature importance (last refit):\n", imp.head(8).to_string())
    pred_df["forecast_no_weather"] = nowx_df["forecast"]
    pred_df.to_csv(f"backtest_predictions_h{a.horizon}.csv")
    pd.DataFrame(res).T.round(3).to_csv(f"backtest_metrics_h{a.horizon}.csv")
