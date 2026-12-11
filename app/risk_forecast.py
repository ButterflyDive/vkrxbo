# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Market risk: where the signal is, and the 1 % Value-at-Risk it buys."""

import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.globals import (
    display_no_ticker_message,
    get_companies_df,
    get_companies_info,
    get_stocks_df,
    row_count,
    select_options,
    ticker_prices,
)
from ml.backtest import backtest
from ml.baselines import garch_quantiles, historical_simulation
from ml.features import FEATURE_COLUMNS, autocorrelation
from ml.quantile_gru import DEFAULT_LEVELS, QuantileGRU
from utils.const import (
    CHART_AMBER,
    CHART_BLUE,
    CHART_GREY,
    CHART_RED,
    CHART_TEAL,
    PLOT_HEIGHT,
    PLOT_TEMPLATE,
    ColumnNames,
)

MAX_PANDAS_ROWS = 20000
WINDOW = 60
EPOCHS = 40
MAX_LAG = 30
# Ten years rather than five: every model is tested on the last 30 % of the
# history, and at 1 % five years left about 3 expected breaches in that window,
# too few for any test to tell a good model from a bad one. Ten years gives ~7.
HISTORY = "10y"
HS_WINDOW = 500
GARCH_REFIT = 25
MODELS = ["Historical simulation", "GARCH(1,1)-t", "Quantile GRU"]
ZONE_COLOR = {"green": CHART_TEAL, "yellow": CHART_AMBER, "red": CHART_RED}

MODEL_ABOUT = {
    "Historical simulation": (
        f"Looks back at the last {HS_WINDOW} sessions (about 2 years), sorts their returns "
        "and uses the 1 % worst as tomorrow's threshold. Nothing to train and no assumption "
        "about the shape of returns. Weak spot: a crash stays in its memory for 2 years, and "
        "it is slow to notice a new storm."
    ),
    "GARCH(1,1)-t": (
        "A classic statistical model: tomorrow's risk is a long-run average, plus part of "
        "yesterday's risk, plus part of yesterday's surprise. After a big move it raises the "
        "threshold at once, then lets it fade back to normal. The t stands for a fat-tailed "
        "(Student-t) distribution, because big losses happen more often than the usual bell "
        "curve says."
    ),
    "Quantile GRU": (
        f"A small neural network that reads the last {WINDOW} sessions of "
        f"{len(FEATURE_COLUMNS)} risk indicators (recent volatility, size of the moves, daily "
        "high-low range, volume...) and directly outputs the worst-case returns. It makes no "
        "assumption about the shape of returns: it learns it from the data."
    ),
}


@st.cache_data(show_spinner=False)
def run_baseline(key: str, kind: str, _prices: pd.DataFrame) -> pd.DataFrame:
    """Run a baseline VaR model; `key` carries ticker, history and last date for the cache."""
    if kind == "hs":
        return historical_simulation(_prices, window=HS_WINDOW)
    return garch_quantiles(_prices, refit_every=GARCH_REFIT)


def fig_autocorrelation(
    acf_returns: np.ndarray, acf_squared: np.ndarray, band: float, n_sessions: int, ticker: str
) -> go.Figure:
    """Autocorrelation of returns and of squared returns, with the noise band."""
    lags = np.arange(1, len(acf_returns) + 1)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=lags, y=acf_returns, name="Returns (direction)", marker=dict(color=CHART_GREY))
    )
    fig.add_trace(
        go.Bar(x=lags, y=acf_squared, name="Squared returns (size)", marker=dict(color=CHART_BLUE))
    )
    fig.add_hline(y=band, line_dash="dot", line_color="#64748b", annotation_text="95 % noise band")
    fig.add_hline(y=-band, line_dash="dot", line_color="#64748b")
    return fig.update_layout(
        title=f"{ticker}, autocorrelation at lags 1 to {len(lags)}, over {n_sessions:,} sessions",
        template=PLOT_TEMPLATE,
        height=PLOT_HEIGHT,
        barmode="group",
        xaxis_title="Lag k (sessions later)",
        yaxis_title="Autocorrelation",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )


def fig_var(
    realised: pd.Series, lines: dict[str, pd.Series], alpha: float, ticker: str
) -> go.Figure:
    """One panel per model: daily returns as dots, the VaR line, breaches as crosses."""
    titles = []
    for name, line in lines.items():
        breach = realised < line
        titles.append(
            f"{name}: {int(breach.sum())} breaches ({breach.mean():.1%}), target {alpha:.1%}"
        )
    fig = make_subplots(
        rows=len(lines), cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=titles
    )

    for row, line in enumerate(lines.values(), start=1):
        breach = realised < line
        first = row == 1
        fig.add_trace(
            go.Scatter(
                x=realised.index,
                y=realised,
                mode="markers",
                name="Daily return",
                marker=dict(color=CHART_GREY, size=3, opacity=0.55),
                legendgroup="ret",
                showlegend=first,
                hovertemplate="%{x|%d %b %Y}: %{y:.2f} %<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=line.index,
                y=line,
                mode="lines",
                name=f"{alpha:.1%} VaR",
                line=dict(color=CHART_BLUE, width=2),
                legendgroup="var",
                showlegend=first,
                hovertemplate="VaR %{y:.2f} %<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=realised.index[breach],
                y=realised[breach],
                mode="markers",
                name="Breach",
                marker=dict(color=CHART_RED, size=10, symbol="x"),
                legendgroup="breach",
                showlegend=first,
                hovertemplate="%{x|%d %b %Y}: %{y:.2f} %<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Return (%)", row=row, col=1)

    return fig.update_layout(
        title=f"{ticker}, {alpha:.1%} VaR against what happened",
        template=PLOT_TEMPLATE,
        height=260 * len(lines) + 120,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )


st.title("Market risk")

companies_df = get_companies_df()
if companies_df is None:
    st.error("Failed to load company data.")
    st.stop()

companies_map = get_companies_info(companies_df)
selected_tickers, _ = select_options(companies_map, "risk", with_period=False)
if not selected_tickers:
    display_no_ticker_message()
ticker = selected_tickers[0]

with st.spinner(f"Fetching {ticker}..."):
    stocks_df = get_stocks_df(HISTORY, [ticker])
if stocks_df is None or row_count(stocks_df) < WINDOW * 4:
    st.warning(f"Not enough history, {WINDOW * 4} sessions needed.")
    st.stop()

prices = ticker_prices(stocks_df, ticker, MAX_PANDAS_ROWS)
dates = prices[ColumnNames.DATE.value]

# 1. DIRECTION OR SIZE
st.subheader("1. What is predictable")
st.markdown(
    "**Autocorrelation** measures whether a stock's past moves say anything about its next "
    "ones. The bar at **lag k** (horizontal axis) is the correlation between each session's "
    "return and the return *k* sessions later: lag 1 compares every day with the next day, "
    "lag 5 with the same day one week later, and so on up to lag "
    f"{MAX_LAG}, about a month and a half. 0 means no link, +1 means the move always "
    "repeats, -1 means it always reverses."
)

returns = (np.log(prices[ColumnNames.CLOSE.value]).diff().dropna() * 100).to_numpy()
acf_returns, band = autocorrelation(returns, MAX_LAG)
acf_squared, _ = autocorrelation(returns**2, MAX_LAG)
st.plotly_chart(
    fig_autocorrelation(acf_returns, acf_squared, band, len(returns), ticker),
    config={"responsive": True},
)

c1, c2, c3 = st.columns(3)
c1.metric("Returns, lag 1", f"{acf_returns[0]:+.3f}")
c2.metric("Squared returns, lag 1", f"{acf_squared[0]:+.3f}")
c3.metric("Noise band", f"±{band:.3f}")
st.caption(
    "Grey bars stay close to 0: the direction of the next move cannot be predicted. "
    "Blue bars stand above the band: big moves follow big moves, and that is what the "
    "risk models below use."
)

with st.expander("Where does the noise band come from?"):
    st.markdown(
        "Even on pure noise, an autocorrelation measured on a finite sample is never exactly "
        "0: measured on n sessions, it wobbles around 0 by about 1 / √n. The dotted lines are "
        "drawn at ±1.96 / √n, the range where 95 % of the bars of a pure-noise series fall. "
        f"Here n = {len(returns):,} sessions, so the band is ±1.96 / √{len(returns):,} = "
        f"±{band:.3f}. A bar outside it is unlikely to be chance, but with {MAX_LAG} bars one "
        f"or two poking out by luck is expected (5 % of {MAX_LAG} is {0.05 * MAX_LAG:.1f}).\n\n"
        "One caveat: this formula assumes every day is equally agitated. Real returns are "
        "not, that is exactly what the blue bars show, so the grey bars wobble a little more "
        "than the band allows and a few more of them poke out than pure chance would give. "
        "That is why their size matters more than the count."
    )

# 2. THE 1 % VALUE-AT-RISK
st.subheader("2. The Value-at-Risk it makes possible")
st.markdown(
    "The **1 % Value-at-Risk (VaR)** answers one question: how bad can a normal bad day "
    "get? It is the daily loss that should be exceeded on only 1 session out of 100, about "
    "2 or 3 times a year. Each model sets this threshold every morning using only the past, "
    "then we count how often reality was worse (a breach). Too many breaches and the model "
    "underestimates risk; too few and it is needlessly cautious."
)
st.markdown(
    "**The three models**\n"
    + "\n".join(f"- **{name}**: {about}" for name, about in MODEL_ABOUT.items())
    + f"\n\nThey all work on the same {len(prices):,} sessions of {ticker} "
    f"({dates.iloc[0]:%b %Y} to {dates.iloc[-1]:%b %Y}): the first 70 % to learn, the last "
    "30 % to be tested."
)

col_a, col_b = st.columns([2, 1])
with col_a:
    chosen = st.multiselect("Models", MODELS, default=MODELS)
with col_b:
    alpha = st.select_slider(
        "VaR level", [0.005, 0.01, 0.025, 0.05], value=0.01, format_func=lambda a: f"{a:.1%}"
    )
retrain = st.radio("GRU", ["Load if available", "Force retrain"], horizontal=True)

if not st.button("Run backtest", use_container_width=True):
    st.stop()

frames: dict[str, pd.DataFrame] = {}
cache_key = f"{ticker}-{HISTORY}-{dates.iloc[-1]:%Y-%m-%d}"
for label, kind in (("Historical simulation", "hs"), ("GARCH(1,1)-t", "garch")):
    if label in chosen:
        with st.spinner(f"Running {label}..."):
            frames[label] = run_baseline(f"{cache_key}-{kind}", kind, prices)

if "Quantile GRU" in chosen:
    gru = QuantileGRU("models", window=WINDOW)
    model_key = f"{ticker}_{HISTORY}"
    saved = gru.model_dir / f"{model_key}_qgru.joblib"
    with st.spinner("Preparing the GRU (training takes about a minute)..."):
        if saved.exists() and retrain != "Force retrain":
            gru.load(model_key)
        else:
            try:
                gru.train(prices, model_key, epochs=EPOCHS)
            except ValueError as exc:
                st.error(f"Training aborted: {exc}")
                st.stop()
        frames["Quantile GRU"] = gru.predict_quantiles(prices)

if not frames:
    st.info("Select at least one model.")
    st.stop()

common = None
for frame in frames.values():
    index = frame.index[frame["is_eval"]]
    common = index if common is None else common.intersection(index)
common = pd.DatetimeIndex(sorted(common))
if len(common) < 60:
    st.error("Not enough common out-of-sample sessions between the chosen models.")
    st.stop()

expected = len(common) * alpha
low_power = (
    ""
    if expected >= 5
    else " That is few: a model can be off by a couple of breaches just by luck, "
    "so read the tests with care."
)
st.caption(
    f"Test window: {common[0]:%d %b %Y} to {common[-1]:%d %b %Y}, {len(common):,} "
    "sessions, identical for every model, each day forecast using only the days "
    f"before it. At {alpha:.1%}, about {expected:.1f} breaches are expected.{low_power}"
)

realised = frames[next(iter(frames))].loc[common, "realised"]
lines = {name: frames[name].loc[common, f"q{alpha:g}"] for name in MODELS if name in frames}
st.plotly_chart(fig_var(realised, lines, alpha, ticker), config={"responsive": True})
st.caption(
    "Grey dots: what really happened each session. Blue line: the model's loss "
    "threshold for that session. Red crosses: breaches, sessions that lost more than "
    "the model allowed for. A good model has about the target share of crosses, "
    "scattered rather than bunched."
)

rows = []
for name in lines:
    result = backtest(frames[name].loc[common], DEFAULT_LEVELS, var_alpha=alpha, eval_only=False)
    rows.append(
        {
            "Model": name,
            "Breaches": f"{result['exceptions']} / {result['n']}",
            "Rate": f"{result['rate']:.2%}",
            "Target": f"{alpha:.2%}",
            "Kupiec p": round(result["p_uc"], 3),
            "Independence p": round(result["p_ind"], 3),
            "Basel zone": result["zone"],
            "Pinball": round(result["pinball"], 4),
        }
    )
st.dataframe(
    pd.DataFrame(rows).style.map(
        lambda v: f"color: {ZONE_COLOR.get(v, '')}; font-weight: 600", subset=["Basel zone"]
    ),
    hide_index=True,
    width="stretch",
)

with st.expander("How to read this table"):
    st.markdown(
        "- **Breaches**: sessions where the real loss was worse than the model's VaR.\n"
        "- **Rate vs Target**: the share of breaches should be close to the target. Above "
        "it, the model underestimates risk; below it, the model is too cautious.\n"
        "- **Kupiec p**: is the breach rate compatible with the target? Below 0.05 means "
        "no, the model is off.\n"
        "- **Independence p**: are breaches spread out or bunched together? Below 0.05 "
        "means they bunch, the model reacts too slowly when the market turns stormy.\n"
        "- **Basel zone**: the regulators' traffic light on the breach count. Green is "
        "fine, yellow is suspicious, red would be rejected.\n"
        "- **Pinball**: an overall accuracy score of every forecast quantile, not just "
        "the VaR. Lower is better; only useful to compare models on the same ticker."
    )
