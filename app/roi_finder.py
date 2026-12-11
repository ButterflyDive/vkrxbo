# free signals: https://194-242-56-10.sslip.io/m/gh
"""Screener: ranks a sector by average daily return and flags how stable it is."""

import pandas as pd
import pyspark.sql.functions as F
import streamlit as st
from pyspark.sql import DataFrame as SparkDataFrame

from app.globals import (
    get_companies_df,
    get_companies_info,
    get_logger,
    get_selected_tickers,
    get_stocks_df,
    set_selected_tickers,
)
from DataFrameOperations import DataFrameOperations
from utils.const import (
    NEGATIVE_COLOR,
    NEUTRAL_COLOR,
    POSITIVE_COLOR,
    STABLE,
    UNSTABLE,
    VERY_POSITIVE_COLOR,
    VERY_STABLE,
    VERY_UNSTABLE,
    ColumnNames,
    EnumPeriod,
    mapping_return_column_date,
)
from utils.utils import filter_df, period_to_yf_time_frame, to_pandas_limited

MAX_PANDAS_ROWS = 20000
RANK_PERIOD = EnumPeriod.DAY
STABILITY_COLOR = {
    VERY_STABLE: POSITIVE_COLOR,
    STABLE: POSITIVE_COLOR,
    UNSTABLE: NEUTRAL_COLOR,
    VERY_UNSTABLE: NEGATIVE_COLOR,
}


def stability_label(std: float) -> str:
    """Daily returns are in percent, so the thresholds read as points of return."""
    if std <= 1:
        return VERY_STABLE
    if std <= 2:
        return STABLE
    return UNSTABLE if std <= 3 else VERY_UNSTABLE


def rank_by_return(ops: DataFrameOperations, return_df, n_top: int) -> pd.DataFrame:
    """Top n names by average daily return, as a Pandas frame in both engines."""
    base = mapping_return_column_date.get(RANK_PERIOD)
    avg_col = f"AVG_{base}" if base else ColumnNames.AVG_DAILY_RETURN.value
    ranked = ops.highest_avg_return_period(return_df, RANK_PERIOD, n_top)
    if ranked is None:
        return pd.DataFrame(
            columns=[
                ColumnNames.TICKER.value,
                ColumnNames.COMPANY_NAME.value,
                ColumnNames.AVG_DAILY_RETURN.value,
            ]
        )

    columns = ranked.columns if isinstance(ranked, SparkDataFrame) else ranked.columns.tolist()
    if avg_col not in columns:
        avg_col = ColumnNames.AVG_DAILY_RETURN.value
    keep = [
        c
        for c in (
            ColumnNames.TICKER.value,
            ColumnNames.COMPANY_NAME.value,
            ColumnNames.SECTOR.value,
            avg_col,
        )
        if c in columns
    ]

    if isinstance(ranked, SparkDataFrame):
        top = ranked.select(*keep).orderBy(F.desc(avg_col)).limit(n_top).toPandas()
    else:
        top = ranked[keep].sort_values(avg_col, ascending=False).head(n_top)
    return top.rename(columns={avg_col: ColumnNames.AVG_DAILY_RETURN.value}).reset_index(drop=True)


def return_stats(return_df, ticker: str) -> tuple:
    """Min, max and standard deviation of the daily return, plus the two dates."""
    subset = filter_df(return_df, ticker, ColumnNames.TICKER.value)
    col = ColumnNames.DAILY_RETURN.value
    if isinstance(subset, SparkDataFrame):
        low, high, std = subset.agg(F.min(col), F.max(col), F.stddev(col)).collect()[0]
        dates = [
            subset.filter(F.col(col) == value).select(ColumnNames.DATE.value).first()[0]
            for value in (low, high)
        ]
    else:
        low, high, std = subset[col].min(), subset[col].max(), subset[col].std()
        dates = [
            subset.loc[subset[col].idxmin(), ColumnNames.DATE.value],
            subset.loc[subset[col].idxmax(), ColumnNames.DATE.value],
        ]
    return subset, low, high, std, dates[0], dates[1]


def display_cards(top: pd.DataFrame, return_df) -> None:
    """One card per ranked ticker: return, stability, extremes and a chart."""
    columns = st.columns(2, gap="medium")
    for idx, row in top.iterrows():
        ticker = row[ColumnNames.TICKER.value]
        subset, low, high, std, low_date, high_date = return_stats(return_df, ticker)
        stability = stability_label(std)
        avg = row[ColumnNames.AVG_DAILY_RETURN.value]

        with columns[idx % 2], st.container(border=True):
            st.subheader(f"{row.get(ColumnNames.COMPANY_NAME.value, ticker)} ({ticker})")
            st.markdown(
                f"Average daily return "
                f"<span style='color:{VERY_POSITIVE_COLOR if avg > 0 else NEGATIVE_COLOR}'>"
                f"{avg:.2f} %</span>, stability "
                f"<span style='color:{STABILITY_COLOR[stability]}'>{stability}</span> "
                f"(sigma {std:.2f})",
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)
            c1.metric("Best session", f"{high:.2f} %", f"{high_date}", delta_color="off")
            c2.metric("Worst session", f"{low:.2f} %", f"{low_date}", delta_color="off")

            plot = to_pandas_limited(
                subset, [ColumnNames.DATE.value, ColumnNames.DAILY_RETURN.value], 2000
            )
            if not plot.empty:
                plot = plot.sort_values(ColumnNames.DATE.value)
                st.line_chart(
                    plot.set_index(ColumnNames.DATE.value)[ColumnNames.DAILY_RETURN.value],
                    height=180,
                )

            if st.button("Track", key=f"track_{ticker}_{idx}"):
                set_selected_tickers(get_selected_tickers() + [ticker])
                st.rerun()


st.title("Screener")

companies_df = get_companies_df()
if companies_df is None:
    st.error("Failed to load company data.")
    st.stop()

sectors = ["All"] + companies_df[ColumnNames.SECTOR.value].dropna().unique().tolist()
selected_sectors = st.multiselect("Sectors", options=sectors, key="sectors_roi_finder")
if not selected_sectors:
    st.warning("Select at least one sector.")
    st.stop()

companies_map = get_companies_info(companies_df, by_sector=True, selected_sectors=selected_sectors)
if not companies_map:
    st.error("No company in the selected sectors.")
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    period = st.selectbox(
        "Period",
        [
            EnumPeriod.WEEK,
            EnumPeriod.MONTH,
            EnumPeriod.QUARTER,
            EnumPeriod.YEAR,
            EnumPeriod.TWO_YEARS,
            EnumPeriod.FIVE_YEARS,
        ],
        format_func=period_to_yf_time_frame,
        index=0,
    )
with col_b:
    n_top = st.number_input(
        "Names to show", min_value=1, max_value=len(companies_map), value=min(4, len(companies_map))
    )

with st.spinner("Ranking..."):
    stocks_df = get_stocks_df(period_to_yf_time_frame(period), list(companies_map.keys()))
if stocks_df is None:
    st.error("No stock data available.")
    st.stop()

# The stock cache is shared per period
ops = DataFrameOperations(get_logger(), stocks_df, list(companies_map.keys()))
returns_df = ops.calculate_daily_return()
top = rank_by_return(ops, returns_df, int(n_top))
if len(selected_sectors) == 1 and ColumnNames.SECTOR.value in top.columns:
    top = top.drop(columns=[ColumnNames.SECTOR.value])

with st.container(border=True):
    st.subheader("Ranking")
    st.dataframe(top.assign(Rank=top.index + 1), hide_index=True, width="stretch")
    st.caption(
        "Daily return: (close / previous close - 1) x 100. "
        "Stability: standard deviation of those returns, in points. "
        "Very stable below 1, stable below 2, unstable below 3."
    )

display_cards(top, returns_df)
