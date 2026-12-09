"""Streamlit dashboard for the weather-driven load forecast backtest.
Run after weather_load_forecast.py (both horizons):  streamlit run dashboard.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Load forecast backtest", layout="wide")
st.title("Load forecast backtest: weather model vs baselines")
st.caption("Germany daily electricity load (GWh/day), 2-year rolling-origin holdout")

horizon = st.sidebar.selectbox("Forecast horizon (days ahead)", [1, 7], index=1)
pred = pd.read_csv(f"backtest_predictions_h{horizon}.csv", index_col=0, parse_dates=True)
metrics = pd.read_csv(f"backtest_metrics_h{horizon}.csv", index_col=0)

models = {"LightGBM + weather": "forecast", "LightGBM, no weather": "forecast_no_weather",
          "Seasonal naive (t-7)": "seasonal_naive", "Persistence (t-h)": "persistence"}
colors = {"LightGBM + weather": "#2a9d8f", "LightGBM, no weather": "#e9a23b",
          "Seasonal naive (t-7)": "#e76f51", "Persistence (t-h)": "#9b7ede"}
chosen = st.sidebar.multiselect("Forecasts to show", list(models),
                                default=["LightGBM + weather", "Seasonal naive (t-7)"])

lo, hi = pred.index.min().date(), pred.index.max().date()
default_start = max(lo, (pred.index.max() - pd.Timedelta(days=59)).date())
start, end = st.slider("Date range (default: last 60 days; widen to see the full holdout)",
                       lo, hi, (default_start, hi))
view = pred.loc[str(start):str(end)]

fig = go.Figure()
fig.add_scatter(x=view.index, y=view["actual"], name="Actual",
                line=dict(width=3, color="#8b95a1"))
for name in chosen:
    fig.add_scatter(x=view.index, y=view[models[name]], name=name,
                    line=dict(width=1.6, color=colors[name]))
fig.update_layout(yaxis_title="Load (GWh/day)", height=420, margin=dict(l=10, r=10, t=10, b=10),
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Backtest metrics (full holdout)")
    show = metrics[["MAE", "RMSE", "MAPE_%"]].copy()
    naive = metrics.loc["Seasonal naive (t-7)", "MAE"]
    show["vs naive"] = ((1 - show["MAE"] / naive) * 100).round(1).astype(str) + "%"
    st.dataframe(show.round(2))
with c2:
    st.subheader("Error by month (MAE, selected range)")
    fig2 = go.Figure()
    for name in chosen:
        e = (view["actual"] - view[models[name]]).abs()
        m = e.groupby(e.index.month).mean()
        fig2.add_bar(x=m.index, y=m.values, name=name, marker_color=colors[name])
    fig2.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Month", yaxis_title="MAE (GWh/day)",
                       legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig2, width="stretch")