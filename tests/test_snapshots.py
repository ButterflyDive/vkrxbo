# free signals: https://194-242-56-10.sslip.io/m/gh
"""Which price snapshots the scripts fetch and read. No network involved."""

import pandas as pd
import pytest

from scripts.fetch_prices import drop_unfinished_session, tickers_to_fetch
from utils.const import BENCHMARK_TICKERS
from utils.utils import snapshot_tickers


def _touch(folder, *tickers):
    for t in tickers:
        (folder / f"{t}.csv").write_text("Date,Close\n2024-01-02,1.0\n")


def test_empty_folder_fetches_the_benchmark(tmp_path):
    assert tickers_to_fetch([], tmp_path, missing_only=False) == sorted(BENCHMARK_TICKERS)


def test_default_refreshes_existing_snapshots_too(tmp_path):
    _touch(tmp_path, "AAPL", "NFLX")
    tickers = tickers_to_fetch([], tmp_path, missing_only=False)
    assert "NFLX" in tickers and set(BENCHMARK_TICKERS) <= set(tickers)


def test_missing_only_skips_files_on_disk(tmp_path):
    _touch(tmp_path, "AAPL", "MSFT")
    tickers = tickers_to_fetch([], tmp_path, missing_only=True)
    assert "AAPL" not in tickers and "MSFT" not in tickers and "NVDA" in tickers
    assert tickers_to_fetch(["AAPL"], tmp_path, missing_only=True) == []


def test_unfinished_session_is_dropped_before_the_close():
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.normalize().tz_localize(None)
    df = pd.DataFrame({"Date": [today - pd.Timedelta(days=1), today], "Close": [1.0, 2.0]})
    kept = drop_unfinished_session(df)
    assert len(kept) == (2 if now.hour >= 16 else 1)
    assert kept["Date"].iloc[0] == today - pd.Timedelta(days=1)


def test_scripts_read_every_snapshot_by_default(tmp_path):
    _touch(tmp_path, "MSFT", "AAPL")
    assert snapshot_tickers(tmp_path) == ["AAPL", "MSFT"]
    assert snapshot_tickers(tmp_path, ["MSFT"]) == ["MSFT"]


def test_missing_snapshot_says_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_prices.py"):
        snapshot_tickers(tmp_path)
    _touch(tmp_path, "AAPL")
    with pytest.raises(FileNotFoundError, match="fetch_prices.py NFLX"):
        snapshot_tickers(tmp_path, ["AAPL", "NFLX"])
