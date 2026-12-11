# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Look-ahead and alignment tests for the risk features."""

import numpy as np
import pandas as pd
import pytest

from ml.features import FEATURE_COLUMNS, build_features, ewma_volatility


@pytest.fixture
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    dates = pd.bdate_range("2022-01-03", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * (1 + abs(rng.normal(0, 0.006, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        }
    )


def test_target_is_tomorrows_return(prices):
    """ret_next at row t must equal ret at row t+1, or the model learns to
    predict a return it has already been shown."""
    feats = build_features(prices)
    np.testing.assert_allclose(
        feats["ret_next"].to_numpy()[:-1], feats["ret"].to_numpy()[1:], rtol=1e-12
    )


def test_next_date_matches_the_target(prices):
    feats = build_features(prices)
    assert (pd.DatetimeIndex(feats["next_date"])[:-1] == feats.index[1:]).all()


def test_no_future_leak_in_any_feature(prices):
    """Changing only the last close must leave every earlier feature untouched."""
    base = build_features(prices)
    tampered = prices.copy()
    tampered.loc[tampered.index[-1], ["Open", "High", "Low", "Close"]] *= 1.5
    after = build_features(tampered)

    common = base.index.intersection(after.index)[:-1]  # last row's own features may move
    pd.testing.assert_frame_equal(
        base.loc[common, FEATURE_COLUMNS], after.loc[common, FEATURE_COLUMNS]
    )


def test_ewma_volatility_is_causal():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 1.5, 500)
    sigma = ewma_volatility(r)
    r2 = r.copy()
    r2[-1] = 40.0  # a crash on the final day
    np.testing.assert_allclose(sigma, ewma_volatility(r2))


def test_ewma_reacts_faster_than_a_rolling_window():
    r = np.concatenate([np.full(200, 0.5), np.full(40, 5.0)])
    ewma = ewma_volatility(r)
    rolling = pd.Series(r).rolling(60, min_periods=2).std().to_numpy()
    # Exponential estimate reacts faster than a rolling window,
    # so the EWMA volatility must be higher than the rolling one
    assert ewma[210] > rolling[210]


def test_non_positive_close_is_rejected(prices):
    bad = prices.copy()
    bad.loc[10, "Close"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        build_features(bad)


def test_warmup_rows_are_dropped_not_filled(prices):
    """Back-filling a rolling statistic copies a future value into the past."""
    feats = build_features(prices)
    assert not feats[FEATURE_COLUMNS].isna().any().any()
    assert len(feats) < len(prices)
