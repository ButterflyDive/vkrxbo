# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Create or refresh the daily price snapshots in data/prices/.

python scripts/fetch_prices.py                 # refresh all snapshots + the 10 benchmark ones
python scripts/fetch_prices.py NFLX ADBE       # add or refresh specific tickers
python scripts/fetch_prices.py --missing-only  # only download tickers with no snapshot yet
python scripts/fetch_prices.py --range 5y      # another history length (default 10y)

"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.const import BENCHMARK_TICKERS, PRICES_DIR

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
MARKET_CLOSE_HOUR = 16  # New York time


def fetch(ticker: str, rng: str = "10y", retries: int = 5) -> pd.DataFrame | None:
    """Download daily OHLCV for one ticker from the Yahoo chart endpoint."""
    params = {"range": rng, "interval": "1d"}
    for attempt in range(retries):
        try:
            r = requests.get(
                CHART_URL.format(ticker=ticker), params=params, headers=HEADERS, timeout=30
            )
            r.raise_for_status()
            result = r.json()["chart"]["result"][0]
            quote = result["indicators"]["quote"][0]
            df = pd.DataFrame(
                {
                    "Date": pd.to_datetime(result["timestamp"], unit="s", utc=True)
                    .tz_convert("America/New_York")
                    .normalize()
                    .tz_localize(None),
                    "Open": quote["open"],
                    "High": quote["high"],
                    "Low": quote["low"],
                    "Close": quote["close"],
                    "Volume": quote["volume"],
                }
            ).dropna()
            df["Ticker"] = ticker
            return drop_unfinished_session(df)
        except (requests.RequestException, KeyError, json.JSONDecodeError) as exc:
            # Yahoo rate-limits
            print(f"  {ticker}: attempt {attempt + 1}/{retries} failed ({exc})", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def drop_unfinished_session(df: pd.DataFrame) -> pd.DataFrame:
    """Remove today's row while the market is still open: its prices are not final yet."""
    now = pd.Timestamp.now(tz="America/New_York")
    if now.hour >= MARKET_CLOSE_HOUR:
        return df
    return df[df["Date"] < now.normalize().tz_localize(None)]


def tickers_to_fetch(requested: list[str], out_dir: Path, missing_only: bool) -> list[str]:
    """The requested tickers, or by default every existing snapshot plus the benchmark ones."""
    existing = {p.stem for p in out_dir.glob("*.csv")}
    tickers = requested or sorted(existing | set(BENCHMARK_TICKERS))
    return [t for t in tickers if t not in existing] if missing_only else tickers


def main() -> None:
    """Download every requested ticker into the output folder."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("tickers", nargs="*", help="default: existing snapshots + the 10 benchmark ones")
    p.add_argument("--range", default="10y", help="1y, 2y, 5y, 10y, max…")
    p.add_argument("--out-dir", type=Path, default=PRICES_DIR)
    p.add_argument("--missing-only", action="store_true", help="skip tickers already on disk")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tickers = tickers_to_fetch([t.upper() for t in args.tickers], args.out_dir, args.missing_only)
    if not tickers:
        print("Every snapshot is already on disk, nothing to download.")
        return

    failed = []
    for ticker in tickers:
        target = args.out_dir / f"{ticker}.csv"
        df = fetch(ticker, args.range)
        if df is None or df.empty:
            # The previous snapshot, if any, is left untouched.
            failed.append(ticker)
            print(
                f"{ticker}: FAILED, previous file kept" if target.exists() else f"{ticker}: FAILED"
            )
            continue
        action = "refreshed" if target.exists() else "created"
        df.to_csv(target, index=False)
        print(
            f"{ticker}: {action}, {len(df)} rows, {df.Date.min().date()} → {df.Date.max().date()}"
        )
        time.sleep(3)

    if failed:
        sys.exit(f"Failed: {' '.join(failed)}. Run the script again for those tickers.")


if __name__ == "__main__":
    main()
