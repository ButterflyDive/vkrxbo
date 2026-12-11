"""Price forecast: a GRU against a random walk, on the held-out tail."""

import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.globals import (
    display_no_ticker_message,
    get_companies_df,
    get_companies_info,
    get_stocks_df,
    row_count,
    select_options,
    ticker_prices,
)
from ml.price_gru import PriceGRU
from utils.const import (
    CHART_BLUE,
    CHART_GREY,
    CHART_INK,
    PLOT_HEIGHT,
    PLOT_TEMPLATE,
    ColumnNames,
    EnumPeriod,
)

MAX_PANDAS_ROWS = 20000
WINDOW = 60
EPOCHS = 40
PERIOD = EnumPeriod.FIVE_YEARS
HORIZONS = {5: "1 week", 21: "1 month"}


@st.cache_resource(show_spinner=False)
def load_model(ticker: str, horizon: int, mtime: float) -> PriceGRU:
    """Cached on the model file's timestamp, so retraining invalidates it."""
    gru = PriceGRU("models", window=WINDOW, horizon=horizon)
    gru.load_full(f"{ticker}_h{horizon}")
    return gru


@st.cache_data(show_spinner=False)
def replay(
    ticker: str, horizon: int, mtime: float, _gru: PriceGRU, _prices: pd.DataFrame
) -> pd.DataFrame:
    """Blind back-to-back forecasts over the held-out period (cached)."""
    return _gru.replay(_prices)


@st.cache_data(show_spinner=False)
def forward(
    ticker: str, horizon: int, mtime: float, _gru: PriceGRU, _prices: pd.DataFrame
) -> pd.DataFrame:
    """Forecast of the next horizon from the latest data (cached)."""
    return _gru.predict_future(_prices)


st.title("Price forecast")

companies_df = get_companies_df()
if companies_df is None:
    st.error("Failed to load company data.")
    st.stop()

companies_map = get_companies_info(companies_df)
selected_tickers, _ = select_options(companies_map, "forecast", with_period=False)
if not selected_tickers:
    display_no_ticker_message()
ticker = selected_tickers[0]

col_a, col_b = st.columns(2)
with col_a:
    horizon = st.radio("Horizon", list(HORIZONS), format_func=HORIZONS.get, horizontal=True)
with col_b:
    lookback = st.slider("History shown (sessions)", 30, 250, 90, step=10)

with st.spinner(f"Fetching {ticker}..."):
    stocks_df = get_stocks_df(PERIOD.value, [ticker])
if stocks_df is None or row_count(stocks_df) < WINDOW * 4:
    st.warning(f"Not enough history, {WINDOW * 4} sessions needed.")
    st.stop()

prices = ticker_prices(stocks_df, ticker, MAX_PANDAS_ROWS)

model_key = f"{ticker}_h{horizon}"
model_path = (
    PriceGRU("models", window=WINDOW, horizon=horizon).model_dir / f"{model_key}_price_gru.joblib"
)

if not model_path.exists():
    st.info(f"No model saved for {ticker} at this horizon.")
    if st.button(f"Train one ({EPOCHS} epochs)", use_container_width=True):
        with st.spinner("Training..."):
            try:
                PriceGRU("models", window=WINDOW, horizon=horizon).train(
                    prices, model_key, epochs=EPOCHS, verbose=0
                )
            except ValueError as exc:
                st.error(f"Training aborted: {exc}")
                st.stop()
        st.rerun()
    st.stop()

mtime = model_path.stat().st_mtime
gru = load_model(ticker, horizon, mtime)
history = replay(ticker, horizon, mtime, gru, prices)
actual = history["Actual"].to_numpy()
mape_gru = PriceGRU.mape(actual, history["GRU"].to_numpy())
mape_rw = PriceGRU.mape(actual, history["Random walk"].to_numpy())

ends = history.groupby("Path").last()
n_paths = len(ends)
n_right = int(
    (
        np.sign(ends["GRU"] - ends["Random walk"]) == np.sign(ends["Actual"] - ends["Random walk"])
    ).sum()
)

st.subheader("Held-out period, blind forecasts")
c1, c2, c3 = st.columns(3)
c1.metric("GRU, MAPE", f"{mape_gru:.2f} %")
c2.metric("Random walk, MAPE", f"{mape_rw:.2f} %")
c3.metric("GRU direction right", f"{n_right} / {n_paths}")


def segments(frame: pd.DataFrame, col: str) -> tuple[list, list]:
    """Every path as one line, starting from its origin close, with gaps between paths."""
    xs, ys = [], []
    for _, path in frame.groupby("Path"):
        xs += [path["Origin"].iloc[0], *path[ColumnNames.DATE.value], None]
        ys += [path["Random walk"].iloc[0], *path[col], None]
    return xs, ys


origins = history.groupby("Path").first()
tail = prices[prices[ColumnNames.DATE.value] >= origins["Origin"].iloc[0]]
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=tail[ColumnNames.DATE.value],
        y=tail[ColumnNames.CLOSE.value],
        mode="lines",
        name="Actual",
        line=dict(color=CHART_INK, width=1.6),
    )
)
x_rw, y_rw = segments(history, "Random walk")
fig.add_trace(
    go.Scatter(
        x=x_rw,
        y=y_rw,
        mode="lines",
        name=f"Random walk, {mape_rw:.2f} %",
        line=dict(color=CHART_GREY, width=2, dash="dash"),
    )
)
x_gru, y_gru = segments(history, "GRU")
fig.add_trace(
    go.Scatter(
        x=x_gru,
        y=y_gru,
        mode="lines",
        name=f"GRU, {mape_gru:.2f} %",
        line=dict(color=CHART_BLUE, width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=origins["Origin"],
        y=origins["Random walk"],
        mode="markers",
        name="Forecast made",
        marker=dict(color=CHART_INK, size=6),
    )
)
fig.update_layout(
    title=f"{ticker}, {n_paths} blind {HORIZONS[horizon]} forecasts "
    f"({origins['Origin'].iloc[0]:%b %Y} to {history[ColumnNames.DATE.value].iloc[-1]:%b %Y})",
    template=PLOT_TEMPLATE,
    height=PLOT_HEIGHT,
    xaxis_title="Date",
    yaxis_title="Close (USD)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, config={"responsive": True})
st.caption(
    f"Each blue segment is one forecast, made on the day marked by a dot using only the "
    f"prices up to that day, for the next {horizon} sessions in one go: the model never "
    "sees the real prices inside the segment. The grey dashes are the random walk, which "
    "simply says the price will stay where it is. MAPE is the average gap between forecast "
    "and reality over every day of every segment, on a period never used in training. If "
    "the blue segments do not land closer to the real line than the grey ones, the model "
    "has no edge. 'Direction right' counts the segments where the GRU at least called up "
    "or down correctly; a coin would get about half."
)

st.subheader(f"Next {HORIZONS[horizon]}")
future = forward(ticker, horizon, mtime, gru, prices)
last_date = prices[ColumnNames.DATE.value].iloc[-1]
last_close = float(prices[ColumnNames.CLOSE.value].iloc[-1])
path_dates = pd.concat([pd.Series([last_date]), future["Date"]], ignore_index=True)
path_prices = pd.concat([pd.Series([last_close]), future["Prediction"]], ignore_index=True)
recent = prices.tail(lookback)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=recent[ColumnNames.DATE.value],
        y=recent[ColumnNames.CLOSE.value],
        mode="lines",
        name=f"Last {lookback} sessions",
        line=dict(color=CHART_INK, width=1.6),
    )
)
fig.add_trace(
    go.Scatter(
        x=path_dates,
        y=[last_close] * len(path_dates),
        mode="lines",
        name="Random walk",
        line=dict(color=CHART_GREY, width=2.4, dash="dash"),
    )
)
fig.add_trace(
    go.Scatter(
        x=path_dates,
        y=path_prices,
        mode="lines+markers",
        name="GRU",
        line=dict(color=CHART_BLUE, width=2.4),
        marker=dict(size=6),
    )
)
fig.update_layout(
    title=f"{ticker}, {len(future)} sessions from {last_date:%d %b %Y}",
    template=PLOT_TEMPLATE,
    height=PLOT_HEIGHT,
    xaxis_title="Date",
    yaxis_title="Close (USD)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, config={"responsive": True})
st.caption(
    "Over ten names and ten years the GRU does not beat the free forecast "
    "at either horizon, and the gap widens with the horizon. That result is "
    "why the next page models risk instead of direction."
)
