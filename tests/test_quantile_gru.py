# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for the quantile GRU: alignment, leakage, monotonicity, persistence."""

import numpy as np
import pandas as pd
import pytest

from ml.features import FEATURE_COLUMNS, build_features
from ml.quantile_gru import DEFAULT_LEVELS, MonotoneQuantileHead, QuantileGRU


@pytest.fixture
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 500
    dates = pd.bdate_range("2021-01-04", periods=n)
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


def test_window_and_target_are_aligned(prices):
    """y[k] must be the return of the day named by target_dates[k]."""
    gru = QuantileGRU("/tmp/qgru_test", window=30)
    _, y, dates, _ = gru.make_sequences(prices)

    # Built from the raw prices: the very last target date is the session after the last feature row
    raw = prices.set_index("Date")["Close"].astype("float64")
    lookup = np.log(raw).diff() * 100.0
    expected = np.array([lookup.loc[d] for d in dates])
    np.testing.assert_allclose(expected, y.ravel(), rtol=1e-12)


def test_scaler_never_sees_the_evaluation_period(prices):
    gru = QuantileGRU("/tmp/qgru_test", window=30, train_fraction=0.7)
    _, _, _, split = gru.make_sequences(prices)

    values = build_features(prices)[FEATURE_COLUMNS].to_numpy(dtype="float64")
    fit_end = split - 1 + gru.window
    assert fit_end < len(values)
    np.testing.assert_allclose(gru.scaler.mean_, values[:fit_end].mean(axis=0))


def test_quantiles_never_cross_even_untrained():
    """The monotone head is a structural guarantee, not a learned behaviour.

    A crossing would mean a 1 % VaR smaller than the 5 % one.
    Checking it on random weights and random inputs.
    """
    import tensorflow as tf

    head = MonotoneQuantileHead(DEFAULT_LEVELS)
    rng = np.random.default_rng(0)
    x = tf.constant(rng.normal(0, 50, size=(256, 32)), dtype=tf.float32)
    out = head(x).numpy()

    assert out.shape == (256, len(DEFAULT_LEVELS))
    assert np.all(np.diff(out, axis=1) > 0)


def test_short_history_fails_loudly(prices):
    gru = QuantileGRU("/tmp/qgru_test", window=60)
    with pytest.raises(ValueError, match="Not enough history"):
        gru.make_sequences(prices.head(80))


def test_predict_before_training_raises(prices):
    with pytest.raises(RuntimeError, match="No model"):
        QuantileGRU("/tmp/qgru_test", window=30).predict_quantiles(prices)


def test_train_predict_save_load_roundtrip(tmp_path, prices):
    gru = QuantileGRU(str(tmp_path), window=30)
    info = gru.train(prices, "TEST", epochs=2)
    assert info["n_train"] > 0 and info["n_eval"] > 0

    first = gru.predict_quantiles(prices)
    assert np.all(np.diff(first[gru.columns].to_numpy(), axis=1) > 0)
    assert first["is_eval"].sum() > 0

    reloaded = QuantileGRU(str(tmp_path), window=999)
    reloaded.load("TEST")
    assert reloaded.window == 30  # geometry comes back with the weights
    second = reloaded.predict_quantiles(prices)
    np.testing.assert_allclose(
        first[gru.columns].to_numpy(), second[reloaded.columns].to_numpy(), rtol=1e-5
    )


def test_pinball_loss_is_minimised_at_the_true_quantile():
    """Sanity check on the objective itself, independent of any network."""
    import tensorflow as tf

    from ml.quantile_gru import PinballLoss

    rng = np.random.default_rng(2)
    sample = rng.normal(0, 1, 200_000).astype("float32").reshape(-1, 1)
    loss = PinballLoss([0.05])

    from scipy import stats

    truth = stats.norm.ppf(0.05)
    at_truth = float(
        loss(tf.constant(sample), tf.constant(np.full((len(sample), 1), truth, "float32")))
    )
    for offset in (-0.3, -0.1, 0.1, 0.3):
        shifted = float(
            loss(
                tf.constant(sample),
                tf.constant(np.full((len(sample), 1), truth + offset, "float32")),
            )
        )
        assert shifted > at_truth
