"""The held-out replay must line up with the calendar, or the chart lies."""

import numpy as np
import pandas as pd
import pytest

from ml.price_gru import PriceGRU

HORIZON = 5
WINDOW = 60


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    return pd.DataFrame(
        {
            "Date": pd.bdate_range("2022-01-03", periods=n),
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": rng.integers(1e6, 5e6, n),
        }
    )


class ZeroModel:
    """Forecasts a flat log-return, i.e. exactly the random walk."""

    def predict(self, X, verbose=0):
        return np.zeros((len(X), HORIZON))


def test_replay_is_aligned_on_the_calendar(prices):
    gru = PriceGRU("models", window=WINDOW, horizon=HORIZON)
    gru.prepare(prices, fit_scaler=True)
    gru.model = ZeroModel()
    replay = gru.replay(prices)

    # A zero-return forecast is the random walk, so the two curves must coincide.
    assert np.allclose(replay["GRU"], replay["Random walk"])

    # Each row compares the close of date d with the close on the path's
    closes = prices.set_index("Date")["Close"]
    assert np.allclose(replay["Actual"], closes.loc[replay["Date"]].to_numpy())
    assert np.allclose(replay["Random walk"], closes.loc[replay["Origin"]].to_numpy())

    # Every path covers a full horizon, starting the session after its origin.
    for _, path in replay.groupby("Path"):
        assert len(path) == HORIZON
        first = closes.index.get_loc(path["Origin"].iloc[0])
        assert list(path["Date"]) == list(closes.index[first + 1 : first + 1 + HORIZON])

    # Paths are back to back and never overlap: each starts where the last ended.
    assert replay["Date"].is_unique
    origins = replay.groupby("Path")["Origin"].first().to_numpy()
    ends = replay.groupby("Path")["Date"].last().to_numpy()
    assert (origins[1:] == ends[:-1]).all()

    # Check held-out size
    assert 0.15 < len(replay) / len(prices) < 0.25
