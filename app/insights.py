# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Insights: moving averages, volume profile, rolling Sharpe, A/D line, RSI, correlation."""

from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib import style as mpl_style
from matplotlib.figure import Figure

from app.globals import (
    clear_selected_tickers,
    display_no_ticker_message,
    get_companies_df,
    get_companies_info,
    get_logger,
    get_selected_tickers,
    get_stocks_df,
    row_count,
    select_options,
    set_selected_tickers,
    ticker_prices,
)
from DataFrameOperations import DataFrameOperations
from utils.const import (
    CHART_AMBER,
    CHART_BLUE,
    CHART_GREY,
    CHART_RED,
    CHART_TEAL,
    PLOT_HEIGHT,
    PLOT_TEMPLATE,
    ColumnNames,
    EnumPeriod,
    mapping_return_column_date,
)
from utils.utils import filter_df, period_to_yf_time_frame, to_pandas_limited

MAX_PANDAS_ROWS = 20000
MIN_DAYS_FOR_RSI = 14
MVG_AVG_DAYS = 3
RSI_DAYS = 14
ANNUAL_RF = 0.03
SHARPE_WINDOW = 3

# Thresholds of the buy / hold / sell rules of thumb.
MOMENTUM_BAND = 0.2
SHARPE_GOOD = 1.0
RSI_OVERSOLD, RSI_OVERBOUGHT = 30, 70
VOLUME_SPIKE = 1.5  # times the usual volume
SIGNAL_LOOKBACK = 20  # sessions, for the volume average and the A/D trend

BADGE_COLOR = {"Buy": "green", "Hold": "gray", "Sell": "red"}

DISCLAIMER = (
    "The Buy / Hold / Sell signals are classic rules of thumb computed on the latest data. "
    "They are not financial advice: each one alone is often wrong, and they mean more when "
    "several of them agree."
)

EXPLAIN = {
    "return": (
        "Daily return is how much the price moved from one close to the next, in percent. "
        f"The blue line averages the last {MVG_AVG_DAYS} days to smooth out the noise. "
        "**Rule of thumb:** blue line clearly above 0, prices are climbing (buy or stay in); "
        "clearly below 0, they are sliding (sell or wait); around 0, no clear trend (hold)."
    ),
    "sharpe": (
        "The Sharpe ratio is the return earned per unit of risk: the average return above "
        f"a {ANNUAL_RF:.0%} risk-free rate, divided by how much the returns swing, annualised. "
        f"It only looks at the last {SHARPE_WINDOW} periods, so it jumps around a lot. "
        "**Rule of thumb:** above 1 the stock pays well for its risk (buy or keep), between "
        "0 and 1 it is average (hold), below 0 cash did better (consider selling)."
    ),
    "volume": (
        "Volume is the number of shares traded each day. Spikes usually mean news: "
        "earnings, an analyst call, a sell-off. **Rule of thumb:** volume confirms the price. "
        "A spike on an up day shows strong buying (buy), a spike on a down day strong selling "
        "(sell); a move on thin volume is less trustworthy."
    ),
    "volume_period": (
        "Total and average shares traded per period. The dotted line shows how uneven "
        "the days are inside each period."
    ),
    "volume_ratio": (
        "Each period's volume compared with the stock's usual level: 1 means a normal "
        "period, 2 means twice as busy as usual. **Rule of thumb:** above "
        f"{VOLUME_SPIKE} on a rising period is strong buying interest, on a falling period "
        "strong selling."
    ),
    "ad_line": (
        "The Accumulation/Distribution line adds the day's volume when the stock closes near "
        "its high and subtracts it when it closes near its low. **Rule of thumb:** A/D rising "
        "while the price falls means buyers are quietly accumulating (possible buy); A/D "
        "falling while the price rises means the rally has few buyers behind it (possible "
        "sell); both moving together confirms the trend."
    ),
    "rsi": (
        "The RSI (Relative Strength Index) compares the size of recent gains with recent "
        f"losses over {RSI_DAYS} sessions, on a 0 to 100 scale. **Rule of thumb:** below "
        f"{RSI_OVERSOLD} the stock has fallen fast and often bounces (buy zone); above "
        f"{RSI_OVERBOUGHT} it has risen fast and often pulls back (sell zone); in between, "
        "hold. In a strong trend the RSI can stay in a zone for weeks, so waiting for it to "
        "cross back over the line is safer."
    ),
    "correlation": (
        "Each square shows how much two stocks move together, from -1 (always opposite) to "
        "+1 (in lockstep), measured on their daily returns. Red squares: strongly correlated, "
        "owning both is almost the same bet twice. Pale squares near 0: they move "
        "independently, good for spreading risk. Blue squares: they tend to move in opposite "
        "directions, one cushions the other. **Rule of thumb:** to diversify, combine stocks "
        "whose square is pale or blue, and treat anything above 0.8 as a single position."
    ),
}


#  SIGNALS: (action, reason) from the latest values
def signal_momentum(df: pd.DataFrame, num_days: int) -> tuple[str, str] | None:
    """Buy / Hold / Sell from the latest value of the moving average of returns."""
    ma_col = f"{ColumnNames.DAILY_RETURN.value}_MVG_AVG_{num_days}D"
    if df.empty or ma_col not in df.columns or df[ma_col].dropna().empty:
        return None
    last = float(df[ma_col].dropna().iloc[-1])
    reason = f"the {num_days}-day average return is {last:+.2f} % per day"
    if last > MOMENTUM_BAND:
        return "Buy", f"{reason}, prices are climbing."
    if last < -MOMENTUM_BAND:
        return "Sell", f"{reason}, prices are sliding."
    return "Hold", f"{reason}, no clear trend."


def signal_sharpe(df: pd.DataFrame) -> tuple[str, str] | None:
    """Buy / Hold / Sell from the latest rolling Sharpe ratio."""
    if df.empty:
        return None
    last = float(df[ColumnNames.SHARPE_RATIO.value].iloc[-1])
    reason = f"the latest Sharpe ratio is {last:.2f}"
    if last > SHARPE_GOOD:
        return "Buy", f"{reason}, a good reward for the risk taken."
    if last < 0:
        return "Sell", f"{reason}, cash would have done better."
    return "Hold", f"{reason}, an average reward for the risk."


def signal_volume(prices: pd.DataFrame) -> tuple[str, str] | None:
    """Buy / Hold / Sell from the last session's volume spike and price move."""
    if len(prices) < 3:
        return None
    volume, close = prices[ColumnNames.VOLUME.value], prices[ColumnNames.CLOSE.value]
    ratio = float(volume.iloc[-1] / volume.iloc[-SIGNAL_LOOKBACK - 1 : -1].mean())
    move = float((close.iloc[-1] / close.iloc[-2] - 1) * 100)
    reason = (
        f"the last session traded {ratio:.1f}x its usual volume while the price moved {move:+.2f} %"
    )
    if ratio >= VOLUME_SPIKE and move > 0:
        return "Buy", f"{reason}: strong buying."
    if ratio >= VOLUME_SPIKE and move < 0:
        return "Sell", f"{reason}: strong selling."
    return "Hold", f"{reason}: no strong message."


def signal_ad(df: pd.DataFrame) -> tuple[str, str] | None:
    """Buy / Hold / Sell from the A/D line trend against the price trend."""
    if len(df) < 5:
        return None
    recent = df.tail(SIGNAL_LOOKBACK)
    ad_up = recent[ColumnNames.AD_LINE.value].iloc[-1] > recent[ColumnNames.AD_LINE.value].iloc[0]
    price_up = recent[ColumnNames.CLOSE.value].iloc[-1] > recent[ColumnNames.CLOSE.value].iloc[0]
    reason = (
        f"over the last {len(recent)} sessions the A/D line is "
        f"{'up' if ad_up else 'down'} and the price is {'up' if price_up else 'down'}"
    )
    if ad_up and not price_up:
        return "Buy", f"{reason}: buyers are quietly accumulating."
    if price_up and not ad_up:
        return "Sell", f"{reason}: the rally has few buyers behind it."
    if ad_up:
        return "Hold", f"{reason}: the rise is backed by volume, stay in."
    return "Sell", f"{reason}: selling pressure is confirmed."


def signal_rsi(df: pd.DataFrame, col: str) -> tuple[str, str] | None:
    """Buy / Hold / Sell from the latest RSI against the 30 / 70 zones."""
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return None
    last = float(df[col].dropna().iloc[-1])
    reason = f"the RSI is at {last:.0f}"
    if last < RSI_OVERSOLD:
        return "Buy", f"{reason}, the stock is oversold."
    if last > RSI_OVERBOUGHT:
        return "Sell", f"{reason}, the stock is overbought."
    return "Hold", f"{reason}, neither overbought nor oversold."


def badge(action: str, text: str | None = None) -> str:
    """Streamlit markdown badge, coloured by the action."""
    return f":{BADGE_COLOR[action]}-badge[{text or action}]"


def show_signal(signal: tuple[str, str] | None) -> None:
    """Render one 'Signal now' line under a chart."""
    if signal:
        action, reason = signal
        st.markdown(f"**Signal now** {badge(action)} {reason}")


def show_summary(ticker: str, signals: list) -> None:
    """Render the per-ticker count of Buy / Hold / Sell signals and a verdict."""
    counts = Counter(action for action, _ in filter(None, signals))
    total = sum(counts.values())
    if not total:
        return
    badges = " ".join(badge(a, f"{a} {counts[a]}") for a in BADGE_COLOR if counts[a])
    action, top = counts.most_common(1)[0]
    verdict = (
        f"most signals point to **{action}**."
        if top > total / 2
        else "the signals disagree, so the prudent reading is **Hold**."
    )
    st.markdown(f"**{ticker} signals:** {badges} ({total} indicators): {verdict}")


#  FIGURES
def _layout(fig: go.Figure, title: str, y_title: str = "") -> go.Figure:
    return fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_title,
        template=PLOT_TEMPLATE,
        height=PLOT_HEIGHT,
    )


def _empty() -> go.Figure:
    return go.Figure().update_layout(template=PLOT_TEMPLATE, height=PLOT_HEIGHT)


def _period_col(df: pd.DataFrame, period: EnumPeriod) -> str:
    col = f"{period.value}_period"
    return col if col in df.columns else ColumnNames.DATE.value


def fig_moving_average(df: pd.DataFrame, num_days: int) -> go.Figure:
    """Daily return with its moving average."""
    if df.empty:
        return _empty()
    ma_col = f"{ColumnNames.DAILY_RETURN.value}_MVG_AVG_{num_days}D"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[ColumnNames.DATE.value],
            y=df[ColumnNames.DAILY_RETURN.value],
            mode="lines",
            name="Daily return",
            line=dict(color=CHART_GREY, width=1),
        )
    )
    if ma_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df[ColumnNames.DATE.value],
                y=df[ma_col],
                mode="lines",
                name=f"{num_days}-day average",
                line=dict(color=CHART_BLUE, width=2),
            )
        )
    return _layout(fig, "Daily return and its moving average", "Return (%)")


def fig_volume(df: pd.DataFrame) -> go.Figure:
    """Daily traded volume."""
    if df.empty:
        return _empty()
    fig = go.Figure(
        go.Bar(
            x=df[ColumnNames.DATE.value],
            y=df[ColumnNames.VOLUME.value],
            marker=dict(color=CHART_BLUE, opacity=0.6),
            name="Volume",
        )
    )
    return _layout(fig, "Daily volume", "Shares")


def fig_volume_by_period(df: pd.DataFrame, period: EnumPeriod) -> go.Figure:
    """Total, average and dispersion of the volume per period."""
    if df.empty:
        return _empty()
    x = df[_period_col(df, period)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=x, y=df["total_volume"], name="Total", marker=dict(color=CHART_BLUE, opacity=0.5))
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["avg_volume"],
            mode="lines",
            name="Average",
            line=dict(color=CHART_TEAL, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["volume_volatility"],
            mode="lines",
            name="Volatility",
            line=dict(color=CHART_AMBER, dash="dot"),
        )
    )
    return _layout(fig, "Volume by period", "Shares")


def fig_volume_ratio(df: pd.DataFrame, period: EnumPeriod) -> go.Figure:
    """Each period's volume against the ticker's average period volume."""
    if df.empty or "volume_ratio" not in df.columns:
        return _empty()
    fig = go.Figure(
        go.Scatter(
            x=df[_period_col(df, period)],
            y=df["volume_ratio"],
            mode="lines+markers",
            name="Ratio",
            line=dict(color=CHART_AMBER),
        )
    )
    fig.add_hline(y=1, line_dash="dash", line_color=CHART_GREY)
    return _layout(fig, "Volume against its own average", "Ratio")


def rolling_sharpe(
    df: pd.DataFrame, period: EnumPeriod, window: int = SHARPE_WINDOW
) -> pd.DataFrame:
    """Rolling Sharpe ratio, annualised, risk-free rate scaled to the period of the returns."""
    col_ret = mapping_return_column_date.get(period)
    if df.empty or col_ret not in df.columns:
        return pd.DataFrame()

    periods_per_year = {
        EnumPeriod.DAY: 252,
        EnumPeriod.WEEK: 52,
        EnumPeriod.MONTH: 12,
        EnumPeriod.QUARTER: 4,
    }.get(period, 1)
    rf = ANNUAL_RF / periods_per_year * 100.0

    df = df.copy()
    rolling = df[col_ret].rolling(window)
    # Annualised
    df[ColumnNames.SHARPE_RATIO.value] = (
        (rolling.mean() - rf) / rolling.std() * periods_per_year**0.5
    )
    return df[df[ColumnNames.SHARPE_RATIO.value].notnull()]


def fig_sharpe(df: pd.DataFrame, period: EnumPeriod, window: int = SHARPE_WINDOW) -> go.Figure:
    """Rolling annualised Sharpe ratio with the 1 and 2 reference levels."""
    if df.empty:
        return _empty()
    fig = go.Figure(
        go.Scatter(
            x=df[_period_col(df, period)],
            y=df[ColumnNames.SHARPE_RATIO.value],
            mode="lines",
            line=dict(color=CHART_BLUE),
            name="Sharpe",
        )
    )
    for level in (1, 2):
        fig.add_hline(y=level, line_dash="dash", line_color=CHART_GREY)
    return _layout(fig, f"Rolling Sharpe ratio, annualised ({window} periods)", "Sharpe")


def fig_ad_line(df: pd.DataFrame) -> go.Figure:
    """Accumulation / distribution line with the close on a second axis."""
    if df.empty:
        return _empty()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[ColumnNames.DATE.value],
            y=df[ColumnNames.AD_LINE.value],
            mode="lines",
            name="A/D line",
            line=dict(color=CHART_TEAL),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df[ColumnNames.DATE.value],
            y=df[ColumnNames.CLOSE.value],
            mode="lines",
            name="Close",
            yaxis="y2",
            line=dict(color=CHART_GREY, width=1),
        )
    )
    fig = _layout(fig, "Accumulation / distribution against price", "A/D line")
    return fig.update_layout(yaxis2=dict(title="Close (USD)", overlaying="y", side="right"))


def fig_rsi(df: pd.DataFrame, col: str) -> go.Figure:
    """RSI with the overbought and oversold levels."""
    if df.empty or col not in df.columns:
        return _empty()
    fig = go.Figure(
        go.Scatter(
            x=df[ColumnNames.DATE.value],
            y=df[col],
            mode="lines",
            name="RSI",
            line=dict(color=CHART_BLUE),
        )
    )
    fig.add_hline(
        y=RSI_OVERBOUGHT, line_dash="dash", line_color=CHART_RED, annotation_text="Overbought"
    )
    fig.add_hline(
        y=RSI_OVERSOLD, line_dash="dash", line_color=CHART_TEAL, annotation_text="Oversold"
    )
    return _layout(fig, f"RSI over {RSI_DAYS} sessions", "RSI")


def correlation_matrix(corr) -> pd.DataFrame:
    """Square ticker x ticker matrix from the long (ticker_a, ticker_b, correlation) frame."""
    pairs = to_pandas_limited(corr, [], MAX_PANDAS_ROWS)
    if pairs.empty:
        return pd.DataFrame()
    a, b, c = "ticker_a", "ticker_b", ColumnNames.CORRELATION.value
    both = pd.concat([pairs[[a, b, c]], pairs[[a, b, c]].rename(columns={a: b, b: a})])
    matrix = both.pivot_table(index=a, columns=b, values=c, aggfunc="mean")
    tickers = sorted(set(matrix.index) | set(matrix.columns))
    matrix = matrix.reindex(index=tickers, columns=tickers).astype(float)
    np.fill_diagonal(matrix.values, 1.0)
    return matrix


def fig_correlation_map(matrix: pd.DataFrame) -> Figure:
    """Seaborn heatmap of the correlation matrix, one square per pair."""
    side = max(4.0, 0.8 * len(matrix) + 2)
    with mpl_style.context("dark_background"):
        fig = Figure(figsize=(side + 1, side))
        ax = fig.subplots()
        sns.heatmap(
            matrix,
            vmin=-1,
            vmax=1,
            center=0,
            cmap="RdBu_r",
            square=True,
            annot=len(matrix) <= 12,
            fmt=".2f",
            linewidths=0.5,
            linecolor="black",
            cbar_kws={"label": "Correlation", "shrink": 0.8},
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
    return fig


#  PAGE

st.title("Insights")
st.caption(DISCLAIMER)

companies_df = get_companies_df()
if companies_df is None:
    st.error("Failed to load company list.")
    st.stop()

companies_map = get_companies_info(companies_df)
selected_tickers, time_window = select_options(companies_map, "insights")
selected_tickers = selected_tickers or get_selected_tickers()
set_selected_tickers(selected_tickers)
if not selected_tickers:
    display_no_ticker_message()

with st.spinner("Loading data..."):
    stock_df = get_stocks_df(period_to_yf_time_frame(time_window), selected_tickers)
if stock_df is None:
    st.error("No stock data returned.")
    st.stop()

enable_rsi = row_count(stock_df) >= MIN_DAYS_FOR_RSI
if not enable_rsi:
    st.warning(f"RSI needs at least {MIN_DAYS_FOR_RSI} sessions.")

ops = DataFrameOperations(get_logger(), stock_df, selected_tickers)
roi_period = (
    EnumPeriod.DAY
    if time_window in (EnumPeriod.DAY, EnumPeriod.WEEK)
    else EnumPeriod.WEEK
    if time_window in (EnumPeriod.MONTH, EnumPeriod.QUARTER)
    else EnumPeriod.MONTH
)
returns = ops.calculate_period_return(roi_period)
volumes = ops.analyze_volume_by_period(roi_period)
mavg = ops.calculate_moving_average(MVG_AVG_DAYS)
ad = ops.calc_ad_line()
rsi = ops.calc_rsi(RSI_DAYS) if enable_rsi else None
corr = ops.get_correlation_df(top_k=len(selected_tickers)) if len(selected_tickers) > 1 else None


def per_ticker(frame, ticker: str) -> pd.DataFrame:
    """One ticker's rows in time order."""
    if frame is None:
        return pd.DataFrame()
    df = to_pandas_limited(filter_df(frame, ticker, ColumnNames.TICKER.value), [], MAX_PANDAS_ROWS)
    order = [c for c in df.columns if c == ColumnNames.DATE.value or c.endswith("_period")]
    return df.sort_values(order[0]).reset_index(drop=True) if order and not df.empty else df


for i, ticker in enumerate(selected_tickers):
    prices = ticker_prices(stock_df, ticker, MAX_PANDAS_ROWS)
    if prices.empty:
        st.info(f"No data for {ticker}.")
        continue

    returns_pd, volumes_pd = per_ticker(returns, ticker), per_ticker(volumes, ticker)
    mavg_pd, ad_pd, rsi_pd = (
        per_ticker(mavg, ticker),
        per_ticker(ad, ticker),
        per_ticker(rsi, ticker),
    )
    sharpe_pd = rolling_sharpe(returns_pd, roi_period)
    rsi_col = f"RSI_{RSI_DAYS}D"
    signals = {
        "momentum": signal_momentum(mavg_pd, MVG_AVG_DAYS),
        "sharpe": signal_sharpe(sharpe_pd),
        "volume": signal_volume(prices),
        "ad_line": signal_ad(ad_pd),
        "rsi": signal_rsi(rsi_pd, rsi_col) if enable_rsi else None,
    }

    with st.expander(f"{ticker} ({companies_map.get(ticker, ticker)})", expanded=i == 0):
        show_summary(ticker, list(signals.values()))
        tabs = st.tabs(["Return", "Volume", "A/D line", "RSI"])

        with tabs[0]:
            st.plotly_chart(
                fig_moving_average(mavg_pd, MVG_AVG_DAYS),
                key=f"{ticker}_ma",
                config={"responsive": True},
            )
            st.caption(EXPLAIN["return"])
            show_signal(signals["momentum"])
            st.plotly_chart(
                fig_sharpe(sharpe_pd, roi_period),
                key=f"{ticker}_sharpe",
                config={"responsive": True},
            )
            st.caption(EXPLAIN["sharpe"])
            show_signal(signals["sharpe"])

        with tabs[1]:
            st.plotly_chart(fig_volume(prices), key=f"{ticker}_vol", config={"responsive": True})
            st.caption(EXPLAIN["volume"])
            show_signal(signals["volume"])
            if not volumes_pd.empty:
                st.plotly_chart(
                    fig_volume_by_period(volumes_pd, roi_period),
                    key=f"{ticker}_vol_period",
                    config={"responsive": True},
                )
                st.caption(EXPLAIN["volume_period"])
                st.plotly_chart(
                    fig_volume_ratio(volumes_pd, roi_period),
                    key=f"{ticker}_vol_ratio",
                    config={"responsive": True},
                )
                st.caption(EXPLAIN["volume_ratio"])

        with tabs[2]:
            st.plotly_chart(fig_ad_line(ad_pd), key=f"{ticker}_ad", config={"responsive": True})
            st.caption(EXPLAIN["ad_line"])
            show_signal(signals["ad_line"])

        with tabs[3]:
            if enable_rsi:
                st.plotly_chart(
                    fig_rsi(rsi_pd, rsi_col), key=f"{ticker}_rsi", config={"responsive": True}
                )
                st.caption(EXPLAIN["rsi"])
                show_signal(signals["rsi"])

st.subheader("How the selected stocks move together")
matrix = correlation_matrix(corr) if corr is not None else pd.DataFrame()
if len(matrix) < 2:
    st.info("Select at least two tickers to see their correlation map.")
else:
    st.pyplot(fig_correlation_map(matrix), width=min(900, max(420, 150 + 70 * len(matrix))))
    st.caption(EXPLAIN["correlation"])
    if len(matrix) >= 3:
        upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1)).stack()
        (hi_a, hi_b), (lo_a, lo_b) = upper.idxmax(), upper.idxmin()
        st.markdown(
            f"Most alike: **{hi_a} and {hi_b}** ({upper.max():.2f}). "
            f"Best pair to spread risk: **{lo_a} and {lo_b}** ({upper.min():.2f})."
        )

clear_selected_tickers()
