import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import generate_time_series
from src.model import TimeSeriesTool

st.set_page_config(page_title="Time Series", page_icon="⏱️", layout="wide")
st.title("⏱️ Time Series Forecasting")
st.markdown("ARIMA and Exponential Smoothing (ETS) forecasting on synthetic data.")

series, t = generate_time_series(200)

c1, c2, c3 = st.columns(3)
with c1:
    method = st.selectbox("Method", ["arima", "ets"])
with c2:
    train_pct = st.slider("Train %", 50, 95, 90)
with c3:
    steps = st.slider("Forecast Steps", 5, 50, 20)

if st.button("Forecast", type="primary"):
    split = int(len(series) * train_pct / 100)
    train = series[:split]
    tool = TimeSeriesTool()
    if method == "arima":
        tool.fit_arima(train)
    else:
        tool.fit_ets(train)
    fc = tool.forecast(steps)
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=series, mode="lines", name="Historical", line=dict(color="steelblue")))
    fig.add_trace(go.Scatter(
        x=list(range(split, split + len(fc))), y=fc,
        mode="lines+markers", name="Forecast", line=dict(color="crimson"),
    ))
    fig.add_vline(x=split, line_dash="dash", line_color="gray")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    df = pd.DataFrame({"Step": range(1, steps + 1), "Forecast": fc})
    st.dataframe(df.set_index("Step"), use_container_width=True)
