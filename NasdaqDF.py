# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Market data acquisition: company list, Yahoo downloads on Pandas or Spark, merge."""

import logging
import time
import warnings
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from logging import Logger
from pathlib import Path

import pandas as pd
import yfinance as yf
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)
from pyspark.storagelevel import StorageLevel

from utils.const import ColumnNames
from utils.utils import estimate_working_days, select_processing_mode

warnings.filterwarnings("ignore", category=UserWarning, module="yfinance")

# Constants
BATCH_SIZE_DEFAULT = 5
MAX_RETRIES = 3
RETRY_DELAY_BASE = 1.5

# Spark Partition Download Function
STOCK_COLUMNS = ColumnNames.get_ordered_items()  # Date, Ticker, Open, High, Low, Close, Volume


def _conform_to_schema(df: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """Coerce one yfinance frame to exactly the declared Spark schema."""
    df = df.reset_index()
    date_col = next((c for c in df.columns if str(c).lower().startswith("date")), None)
    if date_col is None:
        return None
    out = pd.DataFrame(
        {
            ColumnNames.DATE.value: pd.to_datetime(df[date_col], errors="coerce").dt.date,
            ColumnNames.TICKER.value: ticker,
        }
    )
    for col in (
        ColumnNames.OPEN.value,
        ColumnNames.HIGH.value,
        ColumnNames.LOW.value,
        ColumnNames.CLOSE.value,
    ):
        if col not in df.columns:
            return None
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if ColumnNames.VOLUME.value not in df.columns:
        return None
    out[ColumnNames.VOLUME.value] = (
        pd.to_numeric(df[ColumnNames.VOLUME.value], errors="coerce").fillna(0).astype("int64")
    )
    out = out.dropna(subset=[ColumnNames.DATE.value, ColumnNames.CLOSE.value])
    return out[STOCK_COLUMNS] if not out.empty else None


def _empty_stock_frame() -> pd.DataFrame:
    """Typed empty frame, so a partition with no data still matches the schema."""
    return pd.DataFrame(
        {
            ColumnNames.DATE.value: pd.Series(dtype="object"),
            ColumnNames.TICKER.value: pd.Series(dtype="object"),
            ColumnNames.OPEN.value: pd.Series(dtype="float64"),
            ColumnNames.HIGH.value: pd.Series(dtype="float64"),
            ColumnNames.LOW.value: pd.Series(dtype="float64"),
            ColumnNames.CLOSE.value: pd.Series(dtype="float64"),
            ColumnNames.VOLUME.value: pd.Series(dtype="int64"),
        }
    )[STOCK_COLUMNS]


def spark_download_partition(iterator, analysis_period, batch_size=BATCH_SIZE_DEFAULT):
    """Executed inside Spark workers, no reference to SparkContext."""

    def _fetch_with_retry(tickers_str):
        for attempt in range(MAX_RETRIES):
            try:
                df = yf.download(
                    tickers_str,
                    period=analysis_period,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                    rounding=True,
                    auto_adjust=False,
                )
                if not df.empty:
                    return df
            except Exception:
                pass
            time.sleep(RETRY_DELAY_BASE * (2**attempt))
        return None

    def _chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    for pdf in iterator:
        tickers_batch = pdf[ColumnNames.TICKER.value].dropna().tolist()
        if not tickers_batch:
            yield _empty_stock_frame()
            continue

        results = []
        with ThreadPoolExecutor(max_workers=min(4, len(tickers_batch))) as executor:
            futures = {
                executor.submit(_fetch_with_retry, " ".join(sub)): sub
                for sub in _chunks(tickers_batch, max(1, int(batch_size)))
            }
            for f in as_completed(futures):
                sub = futures[f]
                data = f.result()
                if data is None or data.empty:
                    continue
                if isinstance(data.columns, pd.MultiIndex):
                    for t in data.columns.levels[0]:
                        conformed = _conform_to_schema(data[t], t)
                        if conformed is not None:
                            results.append(conformed)
                else:
                    conformed = _conform_to_schema(data, sub[0])
                    if conformed is not None:
                        results.append(conformed)

        # Always yield a schema-shaped frame
        yield pd.concat(results, ignore_index=True) if results else _empty_stock_frame()


class NasdaqDF:
    """Optimized hybrid Nasdaq data handler supporting Pandas and Spark."""

    def __init__(self, spark: SparkSession, logger: Logger, csv_path: Path, analysis_period: str):
        self.spark = spark
        self.logger_name = logger.name
        self.csv_path = csv_path
        self.analysis_period = analysis_period
        self.stock_schema = self._define_stock_schema()
        self.tickers_df: pd.DataFrame | None = None

    # SCHEMA
    def _define_stock_schema(self) -> StructType:
        """Define Spark schema for standardized stock market data."""
        return StructType(
            [
                StructField(ColumnNames.DATE.value, DateType(), True),
                StructField(ColumnNames.TICKER.value, StringType(), True),
                StructField(ColumnNames.OPEN.value, DoubleType(), True),
                StructField(ColumnNames.HIGH.value, DoubleType(), True),
                StructField(ColumnNames.LOW.value, DoubleType(), True),
                StructField(ColumnNames.CLOSE.value, DoubleType(), True),
                StructField(ColumnNames.VOLUME.value, LongType(), True),  # can be very large
            ]
        )

    # COMPANIES
    def load_companies_df(self) -> pd.DataFrame | None:
        """Load and clean company metadata from the Nasdaq CSV file."""
        logger = logging.getLogger(self.logger_name)
        logger.info("Loading companies CSV...")
        try:
            df = pd.read_csv(self.csv_path, sep=";", dtype=str).dropna(
                subset=[ColumnNames.TICKER.value]
            )
            df = df[
                [
                    ColumnNames.TICKER.value,
                    ColumnNames.COMPANY_NAME.value,
                    ColumnNames.INDUSTRY.value,
                    ColumnNames.SECTOR.value,
                ]
            ].drop_duplicates(subset=[ColumnNames.TICKER.value])

            df[ColumnNames.TICKER.value] = df[ColumnNames.TICKER.value].str.strip().str.upper()
            self.tickers_df = df[[ColumnNames.TICKER.value]].drop_duplicates()

            logger.info(f"Loaded {len(df):,} companies ({len(self.tickers_df)} unique tickers).")
            return df
        except Exception as e:
            logger.error(f"Failed to load companies CSV: {e}")
            return None

    # NORMALIZATION
    def _normalize_tickers(self, tickers: str | Iterable | pd.DataFrame | None) -> list[str]:
        """Normalize tickers input into a clean uppercase list."""
        if tickers is None:
            return (
                self.tickers_df[ColumnNames.TICKER.value].tolist()
                if self.tickers_df is not None
                else []
            )
        if isinstance(tickers, str):
            return [tickers.strip().upper()]
        if isinstance(tickers, pd.DataFrame):
            return tickers[ColumnNames.TICKER.value].dropna().astype(str).str.upper().tolist()
        if isinstance(tickers, Iterable):
            return [str(t).strip().upper() for t in tickers if t]
        return []

    # YFINANCE WRAPPER
    def _fetch_with_retry(self, tickers_str: str) -> pd.DataFrame | None:
        """Download ticker data from Yahoo Finance with retry and exponential backoff."""
        logger = logging.getLogger(self.logger_name)
        for attempt in range(MAX_RETRIES):
            try:
                df = yf.download(
                    tickers_str,
                    period=self.analysis_period,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                    rounding=True,
                )
                if not df.empty:
                    return df
                logger.warning(f"No data from Yahoo (attempt {attempt + 1}) for {tickers_str}")
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(RETRY_DELAY_BASE * (2**attempt))
        return None

    # PANDAS PATH
    def _download_pandas_fast(
        self, tickers: list[str], threads: bool = True
    ) -> pd.DataFrame | None:
        """Download multiple tickers using Pandas + yfinance efficiently."""
        logger = logging.getLogger(self.logger_name)
        logger.info(f"Downloading {len(tickers)} tickers via Pandas...")
        try:
            data = yf.download(
                " ".join(tickers),
                period=self.analysis_period,
                progress=False,
                group_by="ticker",
                threads=threads,
                rounding=True,
                auto_adjust=False,
            )

            if data.empty:
                logger.warning("No data returned from Yahoo Finance.")
                return None

            # Same normalisation as the Spark path
            frames = []
            if isinstance(data.columns, pd.MultiIndex):
                available = set(data.columns.levels[0])
                for t in tickers:
                    if t not in available:
                        logger.warning(f"No data returned for {t}.")
                        continue
                    conformed = _conform_to_schema(data[t], t)
                    if conformed is not None:
                        frames.append(conformed)
            else:
                conformed = _conform_to_schema(data, tickers[0])
                if conformed is not None:
                    frames.append(conformed)

            if not frames:
                logger.warning("Yahoo Finance returned no usable rows.")
                return None

            df = pd.concat(frames, ignore_index=True)
            logger.info(
                f"Loaded {len(df):,} rows via Pandas ({'threads' if threads else 'single-thread'})."
            )
            return df
        except Exception as e:
            logger.error(f"Pandas download failed: {e}")
            return None

    # SPARK PATH
    def _download_spark_parallel(
        self, tickers: list[str], batch_size: int, partitions: int
    ) -> DataFrame | None:
        """Parallelized download with Spark partitions and multithreading."""
        logger = logging.getLogger(self.logger_name)
        ticker_schema = StructType([StructField(ColumnNames.TICKER.value, StringType(), True)])
        tickers_df = self.spark.createDataFrame([(t,) for t in tickers], ticker_schema)
        tickers_df = tickers_df.repartition(partitions, F.col(ColumnNames.TICKER.value))

        selected_period = self.analysis_period
        selected_batch = batch_size

        stock_df = tickers_df.mapInPandas(
            lambda iterator: spark_download_partition(iterator, selected_period, selected_batch),
            schema=self.stock_schema,
        )

        stock_df.persist(StorageLevel.MEMORY_AND_DISK)
        count = stock_df.count()  # materialises the persisted plan once
        logger.info(f"Downloaded {count:,} rows via Spark ({partitions} partitions).")
        return stock_df

    def load_stocks_df(
        self, tickers: str | Iterable[str] | pd.DataFrame | None = None
    ) -> pd.DataFrame | DataFrame | None:
        """Download market data, on Pandas or Spark depending on the estimated volume.

        Returns a Pandas or a Spark DataFrame, or None when nothing was downloaded.
        """
        logger = logging.getLogger(self.logger_name)
        t0 = time.perf_counter()
        raw_list = self._normalize_tickers(tickers)
        tickers_list = list(dict.fromkeys(raw_list))  # unique, stable
        if not tickers_list:
            logger.warning("No tickers provided or found.")
            return None

        n_tickers = len(tickers_list)
        strategy = select_processing_mode(n_tickers, self.analysis_period)
        horizon = estimate_working_days(self.analysis_period)
        logger.info(f"{n_tickers} tickers × {horizon} days → mode={strategy['mode']}")

        try:
            if not strategy.get("use_spark", False):
                df = self._download_pandas_fast(
                    tickers_list, threads=bool(strategy.get("threads", True))
                )
                if df is None or df.empty:
                    logger.warning("No rows returned (Pandas).")
                    return None
                df[ColumnNames.TICKER.value] = df[ColumnNames.TICKER.value].astype(str)
                dt = time.perf_counter() - t0
                logger.info(f"Loaded {len(df):,} rows in {dt:.2f}s [engine=Pandas].")
                return df

            sdf = self._download_spark_parallel(
                tickers_list,
                batch_size=int(strategy.get("batch_size", BATCH_SIZE_DEFAULT)),
                partitions=int(strategy.get("partitions", 4)),
            )
            if sdf is None or sdf.rdd.isEmpty():
                logger.warning("No rows returned (Spark).")
                return None

            rows = sdf.count()
            dt = time.perf_counter() - t0
            logger.info(f"Loaded {rows:,} rows in {dt:.2f}s [engine=Spark].")
            return sdf

        except Exception as e:
            logger.error(f"load_stocks_df failed: {e}")
            return None

    def merge_dataframes(
        self,
        stock_df: pd.DataFrame | DataFrame | None,
        companies_df: pd.DataFrame | None,
        threshold: int = 500_000,
    ) -> pd.DataFrame | DataFrame | None:
        """Merge stock and company data automatically using Pandas or Spark."""
        logger = logging.getLogger(self.logger_name)
        if stock_df is None or companies_df is None:
            logger.warning("Cannot merge: one or both DataFrames are None.")
            return None

        try:
            if isinstance(stock_df, pd.DataFrame):
                n_rows = len(stock_df)
                if n_rows < threshold:
                    merged = pd.merge(
                        stock_df,
                        companies_df,
                        on=ColumnNames.TICKER.value,
                        how="left",
                        validate="many_to_one",
                    )
                    logger.info(f"Merged {n_rows:,} rows (Pandas).")
                    return merged

                logger.info(f"Switching to Spark merge for {n_rows:,} rows.")
                stock_spark = self.spark.createDataFrame(stock_df, schema=self.stock_schema)
                comp_spark = self.spark.createDataFrame(companies_df)
            else:
                stock_spark = stock_df
                comp_spark = self.spark.createDataFrame(companies_df)

            merged_spark = stock_spark.join(comp_spark, on=ColumnNames.TICKER.value, how="left")
            merged_spark = merged_spark.dropDuplicates(
                [ColumnNames.TICKER.value, ColumnNames.DATE.value]
            )
            merged_spark.persist(StorageLevel.MEMORY_AND_DISK)
            rows = merged_spark.count()
            logger.info(f"Merged {rows:,} rows (Spark).")
            return merged_spark
        except Exception as e:
            logger.error(f"Merge failed: {e}")
            return None
