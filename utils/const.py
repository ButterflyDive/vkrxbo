# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Constants shared by every layer: column names, periods, paths and colours."""

from enum import Enum
from pathlib import Path


# Column Names
class ColumnNames(Enum):
    """Standardized column names across financial datasets."""

    # yfinance standard columns
    DATE = "Date"
    TICKER = "Ticker"
    OPEN = "Open"
    HIGH = "High"
    LOW = "Low"
    CLOSE = "Close"
    VOLUME = "Volume"

    # Company info
    COMPANY_NAME = "Company"
    INDUSTRY = "Industry"
    SECTOR = "Sector"

    # Performance metrics
    DAILY_RETURN = "Daily Return"
    AVG_DAILY_RETURN = "Avg Daily Return"
    WEEKLY_RETURN = "Weekly Return"
    MONTHLY_RETURN = "Monthly Return"
    QUARTERLY_RETURN = "Quarterly Return"
    YEARLY_RETURN = "Yearly Return"
    AD_LINE = "AD line"
    CORRELATION = "Correlation"
    SHARPE_RATIO = "Sharpe Ratio"

    # ML Model features
    SMA_20 = "SMA_20"
    EMA_20 = "EMA_20"
    BOLLINGER_UPPER = "Bollinger_Upper"
    BOLLINGER_LOWER = "Bollinger_Lower"
    RSI_14 = "RSI_14"
    MACD = "MACD"
    RETURN = "Return"
    VOLATILITY = "Volatility"

    @staticmethod
    def get_ordered_items() -> list[str]:
        """Return the OHLCV columns, with date and ticker first, in schema order."""
        return [
            ColumnNames.DATE.value,
            ColumnNames.TICKER.value,
            ColumnNames.OPEN.value,
            ColumnNames.HIGH.value,
            ColumnNames.LOW.value,
            ColumnNames.CLOSE.value,
            ColumnNames.VOLUME.value,
        ]


class EnumPeriod(Enum):
    """Supported temporal aggregation periods."""

    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    QUARTER = "quarter"
    YEAR = "year"
    TWO_YEARS = "2y"
    FIVE_YEARS = "5y"

    def get_format(self) -> str:
        """Return Spark/Pandas-compatible date format."""
        formats = {
            EnumPeriod.DAY: "yyyy-MM-dd",
            EnumPeriod.WEEK: "yyyy-'W'ww",
            EnumPeriod.MONTH: "yyyy-MM",
            EnumPeriod.QUARTER: "yyyy-'Q'Q",
            EnumPeriod.YEAR: "yyyy",
            EnumPeriod.TWO_YEARS: "yyyy",
            EnumPeriod.FIVE_YEARS: "yyyy",
        }
        return formats[self]


# Project paths and metadata
PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPANIES_CSV = PROJECT_ROOT / "data" / "companies.csv"
PRICES_DIR = PROJECT_ROOT / "data" / "prices"
BENCHMARK_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "PEP", "COST", "AMD"]

APP_NAME = "MyStockApp"
APP_VERSION = "1.1"


VERY_STABLE = "Very Stable"
STABLE = "Stable"
UNSTABLE = "Unstable"
VERY_UNSTABLE = "Very Unstable"


# Color palette (UI / visualization)
VERY_POSITIVE_COLOR = "#4CAF50"
POSITIVE_COLOR = "#8BC34A"
NEUTRAL_COLOR = "#FF9800"
NEGATIVE_COLOR = "#F44336"

CHART_BLUE = "#1f9bd1"
CHART_TEAL = "#2bb894"
CHART_AMBER = "#d1a000"
CHART_RED = "#e06c3a"
CHART_GREY = "#b6bcc4"
CHART_INK = "#94a3b8"
PLOT_TEMPLATE = "plotly_dark"
PLOT_HEIGHT = 520


mapping_return_column_date = {
    EnumPeriod.DAY: ColumnNames.DAILY_RETURN.value,
    EnumPeriod.WEEK: ColumnNames.WEEKLY_RETURN.value,
    EnumPeriod.MONTH: ColumnNames.MONTHLY_RETURN.value,
    EnumPeriod.QUARTER: ColumnNames.QUARTERLY_RETURN.value,
    EnumPeriod.YEAR: ColumnNames.YEARLY_RETURN.value,
    EnumPeriod.TWO_YEARS: ColumnNames.YEARLY_RETURN.value,
    EnumPeriod.FIVE_YEARS: ColumnNames.YEARLY_RETURN.value,
}
