# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Analytics over stock prices with one API for Pandas and Spark DataFrames."""

import logging

import pandas as pd

# PySpark is optional at import time. The Spark branches below are only reached
# when the input really is a Spark DataFrame.
try:
    from pyspark.sql import DataFrame as SparkDataFrame
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.functions import round as fround
    from pyspark.storagelevel import StorageLevel

    SPARK_AVAILABLE = True
except ImportError:
    F = Window = fround = None
    StorageLevel = None

    class SparkDataFrame:
        """Placeholder used when PySpark is not installed."""

    SPARK_AVAILABLE = False

from utils.const import ColumnNames, EnumPeriod, mapping_return_column_date
from utils.utils import format_period_column, format_period_column_pd


class DataFrameOperations:
    """Unified analytics engine for stock data.

    Supports both Pandas and Spark DataFrames with an identical API. When
    `selected_tickers` is given, every method works on those tickers only.
    """

    DEFAULT_RSI_PERIOD = 14
    DEFAULT_CORR_TOPK = 20

    def __init__(
        self,
        logger: logging.Logger,
        stock_df: SparkDataFrame | pd.DataFrame | None,
        selected_tickers: list[str] | None = None,
    ):
        self.logger_name = logger.name
        self.stock_df = stock_df
        self.selected_tickers = selected_tickers or []

    def _log(self, msg: str, level: str = "info"):
        log = logging.getLogger(self.logger_name)
        getattr(log, level, log.info)(msg)

    # UTILITAIRES
    @staticmethod
    def _is_empty(df) -> bool:
        if df is None:
            return True
        if isinstance(df, SparkDataFrame):
            try:
                return df.limit(1).count() == 0
            except Exception:
                return True
        if isinstance(df, pd.DataFrame):
            return df.empty
        return True

    def _safe_cache(self, df, tag: str = ""):
        if self._is_empty(df):
            self._log(f"Empty DataFrame skipped from caching [{tag}]", level="warning")
            return None
        if isinstance(df, SparkDataFrame):
            df.persist(StorageLevel.MEMORY_AND_DISK)
        return df

    def _filter_selected(self, df):
        if not self.selected_tickers:
            return df
        if isinstance(df, pd.DataFrame):
            return df[df[ColumnNames.TICKER.value].isin(self.selected_tickers)]
        return df.filter(F.col(ColumnNames.TICKER.value).isin(self.selected_tickers))

    # DAILY RETURN
    def calculate_daily_return(self):
        """Close-to-close percentage return, computed per ticker.

        Defined as 100 * (Close_t - Close_{t-1}) / Close_{t-1}.
        """
        self._log("Computing daily return.")
        df = self.stock_df
        if self._is_empty(df):
            self._log("Empty input for daily return.", level="warning")
            return None

        if isinstance(df, pd.DataFrame):
            df = self._filter_selected(df).copy()
            df = df.sort_values([ColumnNames.TICKER.value, ColumnNames.DATE.value])
            prev_close = df.groupby(ColumnNames.TICKER.value)[ColumnNames.CLOSE.value].shift(1)
            df[ColumnNames.DAILY_RETURN.value] = (
                100.0 * (df[ColumnNames.CLOSE.value] - prev_close) / prev_close
            ).round(4)
            return df

        cols = [
            F.col(ColumnNames.DATE.value),
            F.col(ColumnNames.TICKER.value),
            F.col(ColumnNames.OPEN.value),
            F.col(ColumnNames.CLOSE.value),
            F.col(ColumnNames.HIGH.value),
            F.col(ColumnNames.LOW.value),
            F.col(ColumnNames.VOLUME.value),
        ]
        if ColumnNames.COMPANY_NAME.value in df.columns:
            cols.append(F.col(ColumnNames.COMPANY_NAME.value))
        else:
            cols.append(F.lit(None).alias(ColumnNames.COMPANY_NAME.value))
        if ColumnNames.SECTOR.value in df.columns:
            cols.append(F.col(ColumnNames.SECTOR.value))
        else:
            cols.append(F.lit(None).alias(ColumnNames.SECTOR.value))

        df = self._filter_selected(df).select(*cols)
        win = Window.partitionBy(ColumnNames.TICKER.value).orderBy(ColumnNames.DATE.value)
        prev_close = F.lag(ColumnNames.CLOSE.value, 1).over(win)
        df = df.withColumn(
            ColumnNames.DAILY_RETURN.value,
            fround(100.0 * (F.col(ColumnNames.CLOSE.value) - prev_close) / prev_close, 4),
        )
        return self._safe_cache(df, "daily_return")

    # PERIOD RETURN
    def calculate_period_return(self, period: EnumPeriod):
        """Compute aggregated returns over specified period (week, month, quarter, etc.)."""
        df = self.stock_df
        if self._is_empty(df):
            return None
        if period == EnumPeriod.DAY:
            return self.calculate_daily_return()

        rate_col = mapping_return_column_date.get(period)
        if rate_col is None:
            self._log(f"Unsupported period: {period}", level="warning")
            return None

        if isinstance(df, pd.DataFrame):
            df = self._filter_selected(df).copy()
            df[ColumnNames.DATE.value] = pd.to_datetime(df[ColumnNames.DATE.value], errors="coerce")

            period_col = f"{period.value}_period"
            df[period_col] = format_period_column_pd(df, ColumnNames.DATE.value, period)
            agg = (
                df.groupby([ColumnNames.TICKER.value, period_col])
                .agg(
                    first_open=(ColumnNames.OPEN.value, "first"),
                    last_close=(ColumnNames.CLOSE.value, "last"),
                )
                .reset_index()
            )
            agg[rate_col] = 100 * (agg["last_close"] - agg["first_open"]) / agg["first_open"]
            return agg

        df = self._filter_selected(df).select(
            ColumnNames.DATE.value,
            ColumnNames.TICKER.value,
            ColumnNames.OPEN.value,
            ColumnNames.CLOSE.value,
        )
        pcol = format_period_column(period, ColumnNames.DATE.value).alias(f"{period.value}_period")
        agg = (
            df.groupBy(ColumnNames.TICKER.value, pcol)
            .agg(
                F.first(ColumnNames.OPEN.value).alias(f"first_{ColumnNames.OPEN.value}"),
                F.last(ColumnNames.CLOSE.value).alias(f"last_{ColumnNames.CLOSE.value}"),
            )
            .withColumn(
                rate_col,
                fround(
                    100.0
                    * (
                        F.col(f"last_{ColumnNames.CLOSE.value}")
                        - F.col(f"first_{ColumnNames.OPEN.value}")
                    )
                    / F.col(f"first_{ColumnNames.OPEN.value}"),
                    4,
                ),
            )
        )
        return self._safe_cache(agg, f"{period.value}_return")

    # HIGHEST AVERAGE RETURN
    def highest_avg_return_period(self, return_df, period: EnumPeriod, top_n: int = 5):
        """Compute tickers with highest average return in the given period."""
        if self._is_empty(return_df):
            return None

        rate_col = mapping_return_column_date.get(period)
        if rate_col is None:
            self._log(f"Unsupported period for average return: {period}", level="warning")
            return None

        if isinstance(return_df, pd.DataFrame):
            df = self._filter_selected(return_df).copy()
            if rate_col not in df.columns:
                return None
            grouped = (
                df.groupby(
                    [
                        ColumnNames.TICKER.value,
                        ColumnNames.COMPANY_NAME.value,
                        ColumnNames.SECTOR.value,
                    ]
                )[rate_col]
                .mean()
                .reset_index()
                .rename(columns={rate_col: f"AVG_{rate_col}"})
            )
            return grouped.sort_values(by=f"AVG_{rate_col}", ascending=False).head(top_n)

        df = self._filter_selected(return_df)
        result = (
            df.groupBy(
                ColumnNames.TICKER.value, ColumnNames.COMPANY_NAME.value, ColumnNames.SECTOR.value
            )
            .agg(F.avg(F.col(rate_col)).alias(f"AVG_{rate_col}"))
            .orderBy(F.desc(f"AVG_{rate_col}"))
            .limit(top_n)
        )
        return self._safe_cache(result, "highest_avg_return")

    # VOLUME ANALYSIS
    def analyze_volume_by_period(self, period: EnumPeriod):
        """Analyze volume aggregation and volatility per period."""
        df = self.stock_df
        if self._is_empty(df):
            return None

        if isinstance(df, pd.DataFrame):
            df = self._filter_selected(df).copy()
            df[ColumnNames.DATE.value] = pd.to_datetime(df[ColumnNames.DATE.value], errors="coerce")

            period_col = f"{period.value}_period"
            df[period_col] = (
                format_period_column_pd(df, ColumnNames.DATE.value, period)
                if period != EnumPeriod.DAY
                else df[ColumnNames.DATE.value].dt.strftime("%Y-%m-%d")
            )
            grouped = (
                df.groupby([ColumnNames.TICKER.value, period_col])
                .agg(
                    total_volume=(ColumnNames.VOLUME.value, "sum"),
                    avg_volume=(ColumnNames.VOLUME.value, "mean"),
                    volume_volatility=(ColumnNames.VOLUME.value, "std"),
                )
                .reset_index()
            )
            grouped["volume_ratio"] = grouped["total_volume"] / grouped.groupby(
                ColumnNames.TICKER.value
            )["total_volume"].transform("mean")
            return grouped

        df = self._filter_selected(df).select(
            ColumnNames.DATE.value, ColumnNames.TICKER.value, ColumnNames.VOLUME.value
        )
        date_key = (
            format_period_column(period, ColumnNames.DATE.value).alias(f"{period.value}_period")
            if period != EnumPeriod.DAY
            else F.col(ColumnNames.DATE.value)
        )
        grouped = df.groupBy(ColumnNames.TICKER.value, date_key).agg(
            F.sum(ColumnNames.VOLUME.value).alias("total_volume"),
            F.avg(ColumnNames.VOLUME.value).alias("avg_volume"),
            F.stddev(ColumnNames.VOLUME.value).alias("volume_volatility"),
        )
        avg_total = grouped.groupBy(ColumnNames.TICKER.value).agg(
            F.avg("total_volume").alias("avg_total_volume_per_ticker")
        )
        result = grouped.join(avg_total, on=ColumnNames.TICKER.value, how="left").withColumn(
            "volume_ratio",
            F.round(F.col("total_volume") / F.col("avg_total_volume_per_ticker"), 4),
        )
        return self._safe_cache(result, "volume_by_period")

    # MOVING AVERAGE
    def calculate_moving_average(self, num_days: int = 3):
        """Compute moving average and deviation over N days."""
        df = self.calculate_daily_return()
        if self._is_empty(df):
            return None

        if isinstance(df, pd.DataFrame):
            df = self._filter_selected(df).copy()
            df = df.sort_values([ColumnNames.TICKER.value, ColumnNames.DATE.value])
            ma_col = f"{ColumnNames.DAILY_RETURN.value}_MVG_AVG_{num_days}D"
            diff_col = f"{ColumnNames.DAILY_RETURN.value}_DIFF_{num_days}D"
            df[ma_col] = (
                df.groupby(ColumnNames.TICKER.value)[ColumnNames.DAILY_RETURN.value]
                .rolling(num_days, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            df[diff_col] = df[ColumnNames.DAILY_RETURN.value] - df[ma_col]
            return df

        win = (
            Window.partitionBy(ColumnNames.TICKER.value)
            .orderBy(ColumnNames.DATE.value)
            .rowsBetween(-num_days + 1, 0)
        )
        ma_col = f"{ColumnNames.DAILY_RETURN.value}_MVG_AVG_{num_days}D"
        diff_col = f"{ColumnNames.DAILY_RETURN.value}_DIFF_{num_days}D"
        df = df.withColumn(ma_col, F.avg(F.col(ColumnNames.DAILY_RETURN.value)).over(win))
        df = df.withColumn(diff_col, F.col(ColumnNames.DAILY_RETURN.value) - F.col(ma_col))
        return self._safe_cache(df, f"moving_avg_{num_days}")

    # CORRELATION MATRIX
    def get_correlation_df(self, top_k: int | None = None):
        """Compute Pearson correlation between tickers on daily returns.

        Only the `top_k` most traded tickers (by total volume) are paired.
        """
        df = self._filter_selected(self.stock_df)
        if self._is_empty(df):
            return None
        top_k = top_k or self.DEFAULT_CORR_TOPK

        if isinstance(df, pd.DataFrame):
            if ColumnNames.DAILY_RETURN.value not in df.columns:
                self._log("Daily return missing. Computing for correlation.")
                df = self.calculate_daily_return()
                if df is None or df.empty:
                    self._log("No data available to compute correlation.", level="warning")
                    return None

            top = (
                df.groupby(ColumnNames.TICKER.value)[ColumnNames.VOLUME.value]
                .sum()
                .sort_values(ascending=False)
                .head(top_k)
                .index
            )
            sub = df[df[ColumnNames.TICKER.value].isin(top)].copy()
            if sub.empty:
                self._log("Filtered subset for correlation is empty.", level="warning")
                return None

            pivot = sub.pivot_table(
                index=ColumnNames.DATE.value,
                columns=ColumnNames.TICKER.value,
                values=ColumnNames.DAILY_RETURN.value,
                aggfunc="mean",
            )
            if pivot.shape[1] < 2:
                self._log("Not enough tickers for correlation matrix.", level="warning")
                return None

            corr = pivot.corr(method="pearson", min_periods=5)
            corr.index.name, corr.columns.name = "ticker_a", "ticker_b"
            corr = corr.stack().reset_index()
            corr.columns = ["ticker_a", "ticker_b", ColumnNames.CORRELATION.value]
            corr = (
                corr[corr["ticker_a"] != corr["ticker_b"]]
                .drop_duplicates(subset=["ticker_a", "ticker_b"])
                .sort_values(ColumnNames.CORRELATION.value, ascending=False)
                .reset_index(drop=True)
            )
            return corr

        # Spark path
        if ColumnNames.DAILY_RETURN.value not in df.columns:
            df = self.calculate_daily_return()
        vol_rank = (
            df.groupBy(ColumnNames.TICKER.value)
            .agg(F.sum(F.abs(ColumnNames.VOLUME.value)).alias("sum_vol"))
            .orderBy(F.desc("sum_vol"))
            .limit(top_k)
            .select(ColumnNames.TICKER.value)
        )
        df = df.join(vol_rank, on=ColumnNames.TICKER.value, how="inner")
        a, b = df.alias("a"), df.alias("b")
        cond = (F.col(f"a.{ColumnNames.DATE.value}") == F.col(f"b.{ColumnNames.DATE.value}")) & (
            F.col(f"a.{ColumnNames.TICKER.value}") < F.col(f"b.{ColumnNames.TICKER.value}")
        )
        joined = a.join(b, cond)
        corr = (
            joined.groupBy(
                F.col(f"a.{ColumnNames.TICKER.value}").alias("ticker_a"),
                F.col(f"b.{ColumnNames.TICKER.value}").alias("ticker_b"),
            )
            .agg(
                F.corr(
                    F.col(f"a.{ColumnNames.DAILY_RETURN.value}"),
                    F.col(f"b.{ColumnNames.DAILY_RETURN.value}"),
                ).alias(ColumnNames.CORRELATION.value)
            )
            .orderBy(F.desc(ColumnNames.CORRELATION.value))
        )
        return self._safe_cache(corr, "correlation_topk")

    # ACCUMULATION/DISTRIBUTION LINE
    def calc_ad_line(self):
        """Compute the Accumulation/Distribution (A/D) line of each ticker."""
        df = self._filter_selected(self.stock_df)
        if self._is_empty(df):
            return None

        if isinstance(df, pd.DataFrame):
            df = df.copy()
            close, high, low = (
                df[ColumnNames.CLOSE.value],
                df[ColumnNames.HIGH.value],
                df[ColumnNames.LOW.value],
            )
            mfm = (((close - low) - (high - close)) / (high - low)).fillna(0)
            df["MFV"] = mfm * df[ColumnNames.VOLUME.value]
            df[ColumnNames.AD_LINE.value] = df.groupby(ColumnNames.TICKER.value)["MFV"].cumsum()
            return df

        mfm = F.when(
            (F.col(ColumnNames.HIGH.value) - F.col(ColumnNames.LOW.value)) != 0,
            (
                (F.col(ColumnNames.CLOSE.value) - F.col(ColumnNames.LOW.value))
                - (F.col(ColumnNames.HIGH.value) - F.col(ColumnNames.CLOSE.value))
            )
            / (F.col(ColumnNames.HIGH.value) - F.col(ColumnNames.LOW.value)),
        ).otherwise(F.lit(0.0))
        df = df.withColumn("MFM", mfm).withColumn(
            "MFV", F.col("MFM") * F.col(ColumnNames.VOLUME.value)
        )
        win = Window.partitionBy(ColumnNames.TICKER.value).orderBy(ColumnNames.DATE.value)
        df = df.withColumn(ColumnNames.AD_LINE.value, F.sum("MFV").over(win))
        return self._safe_cache(df, "ad_line")

    # RSI
    def calc_rsi(self, num_days: int = DEFAULT_RSI_PERIOD):
        """Compute Relative Strength Index (RSI) for each ticker."""
        df = self._filter_selected(self.stock_df)
        epsilon = 1e-9
        if self._is_empty(df):
            return None

        if isinstance(df, pd.DataFrame):
            df = df.sort_values([ColumnNames.TICKER.value, ColumnNames.DATE.value]).copy()
            df["change"] = df.groupby(ColumnNames.TICKER.value)[ColumnNames.CLOSE.value].diff()
            df["gain"] = df["change"].clip(lower=0)
            df["loss"] = (-df["change"]).clip(lower=0)

            grouped = df.groupby(ColumnNames.TICKER.value)
            avg_gain = grouped["gain"].transform(lambda s: s.rolling(num_days).mean())
            avg_loss = grouped["loss"].transform(lambda s: s.rolling(num_days).mean())
            df[f"RSI_{num_days}D"] = 100 - (100 / (1 + (avg_gain / (avg_loss + epsilon))))
            return df[[ColumnNames.TICKER.value, ColumnNames.DATE.value, f"RSI_{num_days}D"]]

        win = Window.partitionBy(ColumnNames.TICKER.value).orderBy(ColumnNames.DATE.value)
        change = F.col(ColumnNames.CLOSE.value) - F.lag(ColumnNames.CLOSE.value, 1).over(win)
        gain = F.when(change > 0, change).otherwise(F.lit(0.0))
        loss = F.when(change < 0, -change).otherwise(F.lit(0.0))
        avg_win = win.rowsBetween(-num_days + 1, 0)
        rsi = 100 - (100 / (1 + (F.col("avg_gain") / (F.col("avg_loss") + epsilon))))

        df = (
            df.withColumn("gain", gain)
            .withColumn("loss", loss)
            .withColumn("_rn", F.row_number().over(win))
            .withColumn("avg_gain", F.avg("gain").over(avg_win))
            .withColumn("avg_loss", F.avg("loss").over(avg_win))
            .withColumn(f"RSI_{num_days}D", F.when(F.col("_rn") > num_days, rsi))
            .select(ColumnNames.TICKER.value, ColumnNames.DATE.value, f"RSI_{num_days}D")
        )
        return self._safe_cache(df, "rsi")
