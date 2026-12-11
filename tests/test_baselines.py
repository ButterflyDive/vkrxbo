"""Tests for the reference VaR models: fairness of the comparison, mostly."""

import numpy as np
import pandas as pd
import pytest

from ml.baselines import eval_start_date, garch_quantiles, historical_simulation
from ml.quantile_gru import DEFAULT_LEVELS

COLUMNS = [f"q{level:g}" for level in DEFAULT_LEVELS]


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    """Fat-tailed, volatility-clustered series, the regime the models target."""
    rng = np.random.default_rng(9)
    n = 1200
    sigma = np.empty(n)
    sigma[0] = 1.0
    eps = rng.standard_t(5, n) / np.sqrt(5 / 3)
    r = np.empty(n)
    for t in range(n):
        if t:
            sigma[t] = np.sqrt(0.02 + 0.08 * r[t - 1] ** 2 + 0.90 * sigma[t - 1] ** 2)
        r[t] = sigma[t] * eps[t]
    close = 100 * np.exp(np.cumsum(r / 100))
    dates = pd.bdate_range("2019-01-02", periods=n)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close,
            "Close": close,
            "High": close * (1 + abs(rng.normal(0, 0.004, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.004, n))),
            "Volume": rng.integers(1_000_000, 3_000_000, n),
        }
    )


def test_quantiles_are_ordered(prices):
    out = historical_simulation(prices)
    assert np.all(np.diff(out[COLUMNS].to_numpy(), axis=1) >= 0)


def test_no_look_ahead(prices):
    """Rewriting the last close must not change any earlier forecast."""
    base = historical_simulation(prices)
    tampered = prices.copy()
    tampered.loc[tampered.index[-1], ["Open", "High", "Low", "Close"]] *= 1.4
    after = historical_simulation(tampered)

    common = base.index.intersection(after.index)[:-1]
    np.testing.assert_allclose(
        base.loc[common, COLUMNS].to_numpy(), after.loc[common, COLUMNS].to_numpy(), rtol=1e-9
    )


def test_every_model_shares_the_same_evaluation_start(prices):
    """A benchmark scored on different samples is not a benchmark."""
    split = eval_start_date(prices)
    out = historical_simulation(prices)
    assert out.index[out["is_eval"]].min() >= split
    assert not out.loc[out.index < split, "is_eval"].any()


def test_garch_student_t_is_well_calibrated(prices):
    """On a fat-tailed, volatility-clustered series the Student-t GARCH should
    breach its 1 % VaR at roughly 1 %, the property the whole act 3 rests on."""
    garch = garch_quantiles(prices, leverage=False)
    rate = float((garch["realised"] < garch["q0.01"]).mean())
    assert 0.003 < rate < 0.025
