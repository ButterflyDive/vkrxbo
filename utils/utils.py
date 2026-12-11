# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Helpers shared by the Pandas and Spark paths: periods, engine choice, conversions."""

from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql import functions as F
from pyspark.sql.column import Column

from utils.const import PRICES_DIR, ColumnNames, EnumPeriod


# Spark / Pandas period formatting
def format_period_column(period: EnumPeriod, date_column: str) -> Column:
    """Format a date column to match the specified period for Spark aggregation."""
    date_col = F.col(date_column)

    if period == EnumPeriod.WEEK:
        year_col = F.year(date_col).cast("string")
        week_col = F.format_string("%02d", F.weekofyear(date_col))
        year_col = F.when(
            (week_col == "01") & (F.month(date_col) == 12),
            (F.year(date_col) + 1).cast("string"),
        ).otherwise(year_col)
        return F.concat(year_col, F.lit("-W"), week_col)

    unit = "year" if period in (EnumPeriod.TWO_YEARS, EnumPeriod.FIVE_YEARS) else period.value
    return F.date_format(F.date_trunc(unit, date_col), period.get_format())


def format_period_column_pd(df: pd.DataFrame, date_column: str, period: EnumPeriod) -> pd.Series:
    """Format a Pandas date column to match the specified period."""
    dates = pd.to_datetime(df[date_column], errors="coerce")

    if period == EnumPeriod.WEEK:
        return dates.dt.strftime("%G-W%V")
    if period == EnumPeriod.MONTH:
        return dates.dt.strftime("%Y-%m")
    if period == EnumPeriod.QUARTER:
        year = dates.dt.year
        quarter = ((dates.dt.month - 1) // 3 + 1).astype(str)
        return year.astype(str) + "-Q" + quarter
    if period in (EnumPeriod.YEAR, EnumPeriod.TWO_YEARS, EnumPeriod.FIVE_YEARS):
        return dates.dt.strftime("%Y")
    return dates.dt.strftime("%Y-%m-%d")


# Yahoo Finance period mapping
def period_to_yf_time_frame(period: EnumPeriod) -> str:
    """Convert an EnumPeriod to the matching Yahoo Finance period string."""
    return {
        EnumPeriod.DAY: "1d",
        EnumPeriod.WEEK: "5d",
        EnumPeriod.MONTH: "1mo",
        EnumPeriod.QUARTER: "3mo",
        EnumPeriod.YEAR: "1y",
        EnumPeriod.TWO_YEARS: "2y",
        EnumPeriod.FIVE_YEARS: "5y",
    }.get(period, "1mo")


# Pandas / Spark utilities
def convert_to_date(date_series: pd.Series) -> pd.Series:
    """Convert a Series to datetime64 (compatible with .dt accessors)."""
    return pd.to_datetime(date_series, errors="coerce", format="%Y-%m-%d")


def estimate_working_days(period: str) -> int:
    """Estimate the number of trading sessions in a Yahoo period string ("1mo", "5y"...)."""
    mapping = {
        "1d": 1,
        "5d": 5,
        "1mo": 21,
        "3mo": 63,
        "1y": 252,
        "2y": 504,
        "5y": 1260,
        "10y": 2520,
    }
    return mapping.get(period, 63)


def select_processing_mode(n_tickers: int, period: str) -> dict:
    """Choose the engine from the estimated data volume.

    Args:
        n_tickers: Number of tickers to process.
        period: Yahoo period string ("1d", "5d", "1mo", "3mo", "1y", "2y", "5y", "10y").

    Returns:
        A dict with `mode` ('pandas', 'pandas_threads', 'spark' or 'spark_batch'),
        `threads`, `use_spark`, `batch_size` and `partitions`.
    """
    est_volume = n_tickers * estimate_working_days(period)

    if est_volume < 5_000:
        return dict(mode="pandas", threads=False, use_spark=False, batch_size=1, partitions=1)
    if est_volume < 50_000:
        return dict(
            mode="pandas_threads", threads=True, use_spark=False, batch_size=1, partitions=1
        )
    if est_volume < 200_000:
        return dict(mode="spark", threads=False, use_spark=True, batch_size=5, partitions=6)
    partitions = min(12, max(6, n_tickers // 50))
    batch_size = min(5, max(2, n_tickers // partitions))
    return dict(
        mode="spark_batch",
        threads=False,
        use_spark=True,
        batch_size=batch_size,
        partitions=partitions,
    )


def filter_df(
    df: SparkDataFrame | pd.DataFrame, ticker: str, ticker_col: str
) -> SparkDataFrame | pd.DataFrame:
    """Return the rows of one ticker, on either engine."""
    if isinstance(df, SparkDataFrame):
        return df.filter(F.col(ticker_col) == ticker)
    return df[df[ticker_col] == ticker].copy()


def to_pandas_limited(
    df: SparkDataFrame | pd.DataFrame, cols: list[str], limit: int = 20000
) -> pd.DataFrame:
    """Convert a Spark or Pandas DataFrame to Pandas, keeping `cols` and at most `limit` rows."""
    if isinstance(df, SparkDataFrame):
        if cols:
            return df.select(*cols).limit(limit).toPandas()
        return df.limit(limit).toPandas()
    if cols:
        return df[cols].head(limit).copy()
    return df.head(limit).copy()


def _pandas_to_spark(pdf: pd.DataFrame, like: SparkDataFrame) -> SparkDataFrame:
    """A Pandas frame as a Spark frame with the columns and types of `like`."""
    pdf = pdf.reindex(columns=like.columns)
    # Spark refuses NaN in a string column
    pdf = pdf.astype(object).where(pdf.notna(), None)
    return like.sparkSession.createDataFrame(pdf, schema=like.schema)


def union_frames(
    existing: SparkDataFrame | pd.DataFrame, new: SparkDataFrame | pd.DataFrame
) -> SparkDataFrame | pd.DataFrame:
    """Stack two price frames and drop duplicate (ticker, date) rows, on either engine."""
    keys = [ColumnNames.TICKER.value, ColumnNames.DATE.value]
    if not isinstance(existing, SparkDataFrame) and not isinstance(new, SparkDataFrame):
        return pd.concat([existing, new], ignore_index=True).drop_duplicates(subset=keys)
    if not isinstance(existing, SparkDataFrame):
        existing = _pandas_to_spark(existing, like=new)
    if not isinstance(new, SparkDataFrame):
        new = _pandas_to_spark(new, like=existing)
    return existing.unionByName(new, allowMissingColumns=True).dropDuplicates(keys)


def snapshot_tickers(data_dir: Path = PRICES_DIR, requested: list[str] | None = None) -> list[str]:
    """Tickers to benchmark: `requested`, or by default every snapshot in `data_dir`."""
    data_dir = Path(data_dir)
    tickers = requested or sorted(p.stem for p in data_dir.glob("*.csv"))
    missing = [t for t in tickers if not (data_dir / f"{t}.csv").exists()]
    if not tickers or missing:
        raise FileNotFoundError(
            f"No price snapshot for {' '.join(missing) or 'any ticker'} in {data_dir}. "
            f"Run: python scripts/fetch_prices.py {' '.join(missing)}".rstrip()
        )
    return tickers


def load_snapshot(data_dir: Path, ticker: str) -> pd.DataFrame:
    """Read one ticker's price snapshot (written by scripts/fetch_prices.py), sorted by date."""
    return (
        pd.read_csv(Path(data_dir) / f"{ticker}.csv", parse_dates=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy of `df` indexed by date."""
    df = df.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.set_index("Date")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex or a 'Date' column.")
    return df.sort_index()
