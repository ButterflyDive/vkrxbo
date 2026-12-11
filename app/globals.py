# free signals: https://194-242-56-10.sslip.io/m/gh
"""Shared state and helpers for every Streamlit page: session, data loading, widgets."""

import contextlib

import pandas as pd
import streamlit as st
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.storagelevel import StorageLevel

from NasdaqDF import NasdaqDF
from Session import Session
from utils.const import COMPANIES_CSV, ColumnNames, EnumPeriod
from utils.utils import (
    convert_to_date,
    filter_df,
    period_to_yf_time_frame,
    to_pandas_limited,
    union_frames,
)

DEFAULT_ANALYSIS_PERIOD = "1y"
CACHE_LIMIT_MB = 512
OHLCV = [
    ColumnNames.DATE.value,
    ColumnNames.OPEN.value,
    ColumnNames.HIGH.value,
    ColumnNames.LOW.value,
    ColumnNames.CLOSE.value,
    ColumnNames.VOLUME.value,
]


#  SESSION, SPARK, LOGGER


@st.cache_resource(show_spinner=False)
def get_session() -> Session:
    """Return the process-wide Session singleton (Spark and logger)."""
    return Session.get_instance()


@st.cache_resource(show_spinner=False)
def get_spark():
    """Return the shared SparkSession."""
    return get_session().get_spark_session()


@st.cache_resource(show_spinner=False)
def get_logger():
    """Return the application logger."""
    return get_session().get_logger()


@st.cache_resource(show_spinner=False)
def get_nasdaq() -> NasdaqDF:
    """Reusable NasdaqDF handler (Pandas + Spark hybrid)."""
    return NasdaqDF(
        spark=get_spark(),
        logger=get_logger(),
        csv_path=COMPANIES_CSV,
        analysis_period=DEFAULT_ANALYSIS_PERIOD,
    )


def _init_state() -> None:
    """Create the per-browser-session keys."""
    st.session_state.setdefault("cached_companies", None)
    st.session_state.setdefault("cached_stocks", {})


#  CACHE MANAGEMENT


def _estimate_spark_cache_size(spark_df: SparkDataFrame) -> float:
    """Approximate Spark DataFrame memory size (MB)."""
    try:
        sample = spark_df.rdd.takeSample(False, 5)
        avg_row_len = sum(len(str(r)) for r in sample) / max(len(sample), 1)
        return avg_row_len * spark_df.count() / 1e6
    except Exception:
        return 0.0


def _prune_cache_if_needed() -> None:
    """Evict cached stock DataFrames once the memory cap is exceeded."""
    total_est = 0.0
    to_remove = []
    cache = st.session_state["cached_stocks"]

    for key, df in cache.items():
        if isinstance(df, SparkDataFrame):
            total_est += _estimate_spark_cache_size(df)
        else:
            total_est += len(df) * 0.0001
        if total_est > CACHE_LIMIT_MB:
            to_remove.append(key)

    for key in to_remove:
        df = cache.pop(key, None)
        if isinstance(df, SparkDataFrame):
            with contextlib.suppress(Exception):
                df.unpersist()


def _persist(df):
    """Materialise a Spark frame in memory; a no-op for Pandas."""
    if isinstance(df, SparkDataFrame):
        with contextlib.suppress(Exception):
            df.persist(StorageLevel.MEMORY_AND_DISK)
            df.count()
    return df


#  LOADERS


@st.cache_resource(show_spinner=True)
def get_companies_df() -> pd.DataFrame | None:
    """Load the NASDAQ-100 company list (ticker, name, industry, sector)."""
    df = get_nasdaq().load_companies_df()
    if df is None or df.empty:
        get_logger().warning("Companies DataFrame is empty.")
        return None
    return df


def get_stocks_df(
    period: str, tickers: list[str] | None = None
) -> pd.DataFrame | SparkDataFrame | None:
    """Load stock prices for a Yahoo period, merged with the company metadata."""
    _init_state()
    nasdaq = get_nasdaq()
    nasdaq.analysis_period = period

    companies = st.session_state["cached_companies"]
    if companies is None:
        companies = st.session_state["cached_companies"] = get_companies_df()

    cached_stocks = st.session_state["cached_stocks"]
    existing_df = cached_stocks.get(period)

    missing_tickers = tickers or []
    if existing_df is not None and missing_tickers:
        try:
            if isinstance(existing_df, SparkDataFrame):
                cached_tickers = [
                    r[ColumnNames.TICKER.value]
                    for r in existing_df.select(ColumnNames.TICKER.value).distinct().collect()
                ]
            else:
                cached_tickers = existing_df[ColumnNames.TICKER.value].unique().tolist()
            missing_tickers = [t for t in missing_tickers if t not in cached_tickers]
        except Exception as e:
            get_logger().warning(f"Cache ticker check failed: {e}")

    if existing_df is not None and not missing_tickers:
        get_logger().info(f"Reusing cached stocks for {period}.")
        return existing_df

    get_logger().info(f"Fetching {len(missing_tickers or tickers or [])} tickers for {period}.")
    new_stocks = nasdaq.load_stocks_df(tickers=missing_tickers or tickers)
    if new_stocks is None:
        return existing_df
    new_merged = nasdaq.merge_dataframes(new_stocks, companies)
    if new_merged is None:
        return existing_df

    # The cached frame and the new batch can come from different engines.
    merged = new_merged if existing_df is None else union_frames(existing_df, new_merged)
    cached_stocks[period] = _persist(merged)
    _prune_cache_if_needed()
    return merged


def ticker_prices(stocks_df, ticker: str, limit: int = 20000) -> pd.DataFrame:
    """For one ticker, one row per session, in date order."""
    prices = to_pandas_limited(filter_df(stocks_df, ticker, ColumnNames.TICKER.value), OHLCV, limit)
    prices[ColumnNames.DATE.value] = convert_to_date(prices[ColumnNames.DATE.value])
    return (
        prices.dropna(subset=[ColumnNames.DATE.value])
        .drop_duplicates(subset=[ColumnNames.DATE.value])
        .sort_values(ColumnNames.DATE.value)
        .reset_index(drop=True)
    )


#  UI HELPERS


@st.cache_data(show_spinner=False)
def get_companies_info(
    companies_df: pd.DataFrame,
    by_sector: bool = False,
    selected_sectors: list | None = None,
) -> dict[str, str]:
    """Map each ticker to its company name, optionally filtered by sector."""
    try:
        df = companies_df.copy()
        if by_sector and selected_sectors and "All" not in selected_sectors:
            df = df[df[ColumnNames.SECTOR.value].isin(selected_sectors)]
        return (
            df[[ColumnNames.TICKER.value, ColumnNames.COMPANY_NAME.value]]
            .dropna()
            .set_index(ColumnNames.TICKER.value)[ColumnNames.COMPANY_NAME.value]
            .to_dict()
        )
    except Exception as e:
        st.error(f"Error building company map: {e}")
        return {}


def select_options(
    companies_map: dict[str, str], page: str, with_period: bool = True
) -> tuple[list[str], EnumPeriod | None]:
    """Ticker picker, plus an analysis-period picker when the page uses one.

    Returns the selected tickers and the period (None when `with_period` is False).
    """
    periods = [
        EnumPeriod.DAY,
        EnumPeriod.WEEK,
        EnumPeriod.MONTH,
        EnumPeriod.QUARTER,
        EnumPeriod.YEAR,
        EnumPeriod.TWO_YEARS,
        EnumPeriod.FIVE_YEARS,
    ]
    if page == "insights":
        periods.remove(EnumPeriod.DAY)

    period = None
    with st.container(border=True):
        if with_period:
            col_period, col_tickers = st.columns(2, gap="medium")
            with col_period:
                period = st.pills(
                    "Analysis Period",
                    options=periods,
                    format_func=period_to_yf_time_frame,
                    selection_mode="single",
                    default=EnumPeriod.MONTH,
                    key=f"time_window_{page}",
                )
        else:
            col_tickers = st.container()
        with col_tickers:
            selected = st.multiselect(
                "Tickers",
                options=list(companies_map.keys()),
                default=[t for t in get_selected_tickers() if t in companies_map],
                format_func=lambda x: f"{x} - {companies_map[x]}",
                key=f"selected_tickers_{page}",
            )
    return selected, period


def set_selected_tickers(tickers: list[str]) -> None:
    """Remember tickers across pages (e.g. 'Track' in the screener)."""
    st.session_state["selected_tickers"] = sorted(set(tickers))


def get_selected_tickers() -> list[str]:
    """Return the tickers remembered across pages."""
    return st.session_state.get("selected_tickers", [])


def clear_selected_tickers() -> None:
    """Forget the tickers remembered across pages."""
    st.session_state.pop("selected_tickers", None)


def display_no_ticker_message() -> None:
    """Ask for a ticker, link to the screener, and stop the page."""
    with st.container(border=True):
        st.markdown("Select at least one ticker to continue.")
        st.page_link("app/roi_finder.py", label="Open the screener")
    st.stop()


def row_count(df) -> int:
    """Row count valid on both engines: Spark DataFrames have no __len__."""
    return df.count() if isinstance(df, SparkDataFrame) else len(df)


def engine_name(df) -> str:
    """Which engine NasdaqDF picked for this frame."""
    return "Spark" if isinstance(df, SparkDataFrame) else "Pandas"
