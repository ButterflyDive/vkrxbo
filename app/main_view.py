# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Dashboard: candlesticks, descriptive statistics and data quality per ticker."""

import pandas as pd
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import streamlit as st

from app.globals import (
    display_no_ticker_message,
    engine_name,
    get_companies_df,
    get_companies_info,
    get_selected_tickers,
    get_stocks_df,
    row_count,
    select_options,
    set_selected_tickers,
    ticker_prices,
)
from utils.const import CHART_RED, CHART_TEAL, PLOT_HEIGHT, PLOT_TEMPLATE, ColumnNames
from utils.utils import period_to_yf_time_frame

MAX_PANDAS_ROWS = 20000
MARKET_CALENDAR = mcal.get_calendar("NYSE")
PRICE_COLUMNS = [
    ColumnNames.DATE.value,
    ColumnNames.OPEN.value,
    ColumnNames.HIGH.value,
    ColumnNames.LOW.value,
    ColumnNames.CLOSE.value,
]


def candlestick(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlestick chart of one ticker with a range slider."""
    return go.Figure(
        data=[
            go.Candlestick(
                x=df[ColumnNames.DATE.value],
                open=df[ColumnNames.OPEN.value],
                high=df[ColumnNames.HIGH.value],
                low=df[ColumnNames.LOW.value],
                close=df[ColumnNames.CLOSE.value],
                increasing_line_color=CHART_TEAL,
                decreasing_line_color=CHART_RED,
                showlegend=False,
            )
        ],
        layout=dict(
            title=f"{ticker} close",
            xaxis=dict(type="date", title="Date", rangeslider=dict(visible=True)),
            yaxis=dict(title="Price (USD)", tickprefix="$"),
            template=PLOT_TEMPLATE,
            height=PLOT_HEIGHT + 80,
        ),
    )


def display_tabs(df: pd.DataFrame, ticker: str) -> None:
    """Statistics, data-quality and history tabs for one ticker."""
    tab_stats, tab_quality, tab_history = st.tabs(["Statistics", "Quality", "History"])

    with tab_stats:
        desc = df.select_dtypes("number").describe().T.round(2)
        st.table(
            desc.rename(columns={"50%": "median"})[
                ["mean", "std", "min", "25%", "median", "75%", "max"]
            ]
        )

    with tab_quality:
        start, end = df[ColumnNames.DATE.value].min(), df[ColumnNames.DATE.value].max()
        sessions = len(MARKET_CALENDAR.valid_days(start_date=start, end_date=end))
        st.markdown(f"Range: {start.date()} to {end.date()}")
        st.markdown(f"Observations: {len(df)}")
        # A gap below 100 % means Yahoo skipped sessions the exchange was open.
        st.markdown(
            f"Completeness: {len(df) / sessions * 100:.1f} % of NYSE sessions"
            if sessions
            else "Completeness: unknown"
        )

    with tab_history:
        n_show = st.radio(
            "Rows",
            [n for n in (5, 10, 20, 40) if n <= len(df)] or [len(df)],
            index=0,
            horizontal=True,
            key=f"rows_{ticker}",
        )
        hist = df.tail(n_show).sort_values(ColumnNames.DATE.value, ascending=False)
        st.dataframe(
            hist[PRICE_COLUMNS].assign(
                **{
                    ColumnNames.DATE.value: lambda d: d[ColumnNames.DATE.value].dt.strftime(
                        "%Y-%m-%d"
                    )
                }
            ),
            hide_index=True,
            width="stretch",
            key=f"history_{ticker}",
        )


st.title("NASDAQ-100 dashboard")

companies_df = get_companies_df()
if companies_df is None:
    st.error("Failed to load company data.")
    st.stop()

companies_map = get_companies_info(companies_df)
selected_tickers, period_enum = select_options(companies_map, "main_view")
if not selected_tickers:
    display_no_ticker_message()

with st.spinner("Fetching prices..."):
    stocks_df = get_stocks_df(period_to_yf_time_frame(period_enum), selected_tickers)
if stocks_df is None:
    st.error("No stock data returned.")
    st.stop()

st.caption(
    f"{row_count(stocks_df):,} rows, {engine_name(stocks_df)} engine "
    "(chosen from the estimated volume)."
)

for ticker in selected_tickers:
    prices = ticker_prices(stocks_df, ticker, MAX_PANDAS_ROWS)
    if prices.empty:
        st.info(f"No data for {ticker}.")
        continue

    with st.expander(f"{ticker} ({companies_map.get(ticker, ticker)})", expanded=True):
        st.plotly_chart(
            candlestick(prices, ticker), config={"responsive": True}, key=f"chart_{ticker}"
        )
        display_tabs(prices, ticker)
        if st.button("Open in Insights", key=f"insights_btn_{ticker}"):
            set_selected_tickers(get_selected_tickers() + [ticker])
            st.switch_page("app/insights.py")
