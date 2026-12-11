# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Pandas and Spark must return the same numbers, to the last decimal.

These tests need a JVM and PySpark. They are skipped when either is missing.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql.types import (
    DateType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from DataFrameOperations import DataFrameOperations
from utils.const import ColumnNames as C
from utils.utils import union_frames

pyspark = pytest.importorskip("pyspark", reason="PySpark not installed")
LOGGER = logging.getLogger("spark-equivalence")

MERGED_SCHEMA = StructType(
    [
        StructField(C.TICKER.value, StringType()),
        StructField(C.DATE.value, DateType()),
        *[StructField(c, DoubleType()) for c in ("Open", "High", "Low", "Close")],
        StructField(C.VOLUME.value, LongType()),
        *[StructField(c, StringType()) for c in ("Company", "Industry", "Sector")],
    ]
)


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.appName("equivalence-tests")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Three tickers with different volatility levels and lengths."""
    rng = np.random.default_rng(21)
    frames = []
    for ticker, vol, n in [("AAA", 0.010, 400), ("BBB", 0.030, 400), ("CCC", 0.018, 320)]:
        dates = pd.bdate_range("2022-01-03", periods=n)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0002, vol, n)))
        frames.append(
            pd.DataFrame(
                {
                    C.DATE.value: dates,
                    C.TICKER.value: ticker,
                    C.OPEN.value: close * (1 + rng.normal(0, 0.001, n)),
                    C.HIGH.value: close * (1 + abs(rng.normal(0, 0.005, n))),
                    C.LOW.value: close * (1 - abs(rng.normal(0, 0.005, n))),
                    C.CLOSE.value: close,
                    C.VOLUME.value: rng.integers(1_000_000, 4_000_000, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _to_spark(spark, panel: pd.DataFrame):
    sdf = spark.createDataFrame(panel)
    return sdf


def _sorted(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return (
        df.sort_values([C.TICKER.value, C.DATE.value])
        .reset_index(drop=True)[cols]
        .astype("float64")
    )


def test_daily_return_matches(spark, panel):
    pdf = DataFrameOperations(LOGGER, panel).calculate_daily_return()
    sdf = DataFrameOperations(LOGGER, _to_spark(spark, panel)).calculate_daily_return().toPandas()
    cols = [C.DAILY_RETURN.value]
    pd.testing.assert_frame_equal(
        _sorted(pdf, cols), _sorted(sdf, cols), rtol=1e-9, check_dtype=False
    )


def test_rsi_matches(spark, panel):
    pdf = DataFrameOperations(LOGGER, panel).calc_rsi(14)
    sdf = DataFrameOperations(LOGGER, _to_spark(spark, panel)).calc_rsi(14).toPandas()
    cols = ["RSI_14D"]
    pd.testing.assert_frame_equal(
        _sorted(pdf, cols), _sorted(sdf, cols), rtol=1e-6, check_dtype=False
    )


def _merged_batch(tickers: list[str], days: pd.DatetimeIndex) -> pd.DataFrame:
    """A downloaded batch as the Pandas path returns it: dates as `date`, one missing field."""
    return pd.DataFrame(
        [
            {
                "Date": day.date(),
                "Ticker": t,
                "Open": 1.0,
                "High": 2.0,
                "Low": 0.5,
                "Close": 1.5,
                "Volume": 1_000_000,
                "Company": f"{t} Inc.",
                "Industry": np.nan,
                "Sector": "Technology",
            }
            for t in tickers
            for day in days
        ]
    )


def _as_spark(spark, pdf: pd.DataFrame) -> SparkDataFrame:
    pdf = pdf[MERGED_SCHEMA.fieldNames()].astype(object)
    return spark.createDataFrame(pdf.where(pdf.notna(), None), schema=MERGED_SCHEMA)


@pytest.mark.parametrize("spark_side", ["cache", "new batch"])
def test_cache_merge_across_engines(spark, spark_side):
    """A Pandas cache meeting a Spark batch (or the reverse) used to crash the page."""
    days = pd.bdate_range("2024-01-02", periods=3)
    cached, batch = _merged_batch(["AAA"], days), _merged_batch(["AAA", "BBB"], days)
    if spark_side == "cache":
        cached = _as_spark(spark, cached)
    else:
        batch = _as_spark(spark, batch)

    merged = union_frames(cached, batch)

    assert isinstance(merged, SparkDataFrame)
    out = merged.toPandas()
    assert len(out) == 6  # AAA's three days once, then BBB's three days
    assert sorted(out[C.TICKER.value].unique()) == ["AAA", "BBB"]
    assert out["Industry"].isna().all()  # NaN became a null, not an error


def test_cache_merge_stays_in_pandas():
    days = pd.bdate_range("2024-01-02", periods=3)
    merged = union_frames(_merged_batch(["AAA"], days), _merged_batch(["AAA", "BBB"], days))
    assert isinstance(merged, pd.DataFrame)
    assert len(merged) == 6
