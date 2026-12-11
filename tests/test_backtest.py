# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the regulatory backtests, pinned against known reference values."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml.backtest import (
    acerbi_szekely_z2,
    basel_traffic_light,
    christoffersen_independence,
    expected_shortfall,
    kupiec_pof,
    pinball_loss,
)


# KUPIEC
def test_kupiec_accepts_a_perfectly_calibrated_model():
    x = np.zeros(1000)
    x[:10] = 1  # exactly 1 % of 1000
    res = kupiec_pof(x, 0.01)
    assert res["rate"] == pytest.approx(0.01)
    assert res["lr_uc"] == pytest.approx(0.0, abs=1e-9)
    assert res["p_uc"] == pytest.approx(1.0)


def test_kupiec_rejects_too_many_breaches():
    x = np.zeros(1000)
    x[:25] = 1  # 2.5 % where 1 % was promised
    assert kupiec_pof(x, 0.01)["p_uc"] < 0.01


def test_kupiec_also_rejects_too_few_breaches():
    """An over-stated VaR is a wrong model too: expensive, not just safe."""
    assert kupiec_pof(np.zeros(2000), 0.01)["p_uc"] < 0.01


# CHRISTOFFERSEN
def test_independence_separates_clustered_from_scattered_breaches():
    """Same count, opposite verdicts, the whole reason this test exists."""
    clustered = np.zeros(1000)
    clustered[100:120] = 1
    scattered = np.zeros(1000)
    scattered[::50] = 1

    assert christoffersen_independence(clustered)["p_ind"] < 0.01
    assert christoffersen_independence(scattered)["p_ind"] > 0.05
    assert clustered.sum() == scattered.sum()


# BASEL
@pytest.mark.parametrize(
    "count,expected",
    [
        (0, "green"),
        (4, "green"),
        (5, "yellow"),
        (9, "yellow"),
        (10, "red"),
        (15, "red"),
    ],
)
def test_basel_zones_match_the_published_thresholds(count, expected):
    """The reference window: 250 days at 99 % gives 0-4 / 5-9 / 10+."""
    assert basel_traffic_light(count, 250, 0.01) == expected


# SCORING
def test_pinball_loss_is_minimised_by_the_true_quantiles():
    rng = np.random.default_rng(4)
    sample = rng.normal(0, 1, 100_000)
    levels = [0.01, 0.05, 0.5, 0.95, 0.99]
    truth = np.tile(stats.norm.ppf(levels), (len(sample), 1))

    best = pinball_loss(sample, truth, levels)
    assert pinball_loss(sample, truth * 1.4, levels) > best
    assert pinball_loss(sample, truth * 0.6, levels) > best


# EXPECTED SHORTFALL
def test_expected_shortfall_approaches_the_gaussian_closed_form():
    levels = [0.005, 0.01, 0.025, 0.05]
    q = pd.DataFrame({f"q{lvl:g}": [stats.norm.ppf(lvl)] for lvl in levels})
    got = float(expected_shortfall(q, levels, 0.025)[0])
    exact = -stats.norm.pdf(stats.norm.ppf(0.025)) / 0.025

    assert got == pytest.approx(exact, rel=0.03)
    assert got > exact  # under-stated, never over-stated


def test_expected_shortfall_is_worse_than_the_var():
    levels = [0.005, 0.01, 0.025, 0.05]
    q = pd.DataFrame({f"q{lvl:g}": [stats.norm.ppf(lvl)] for lvl in levels})
    assert expected_shortfall(q, levels, 0.025)[0] < q["q0.025"].iloc[0]


def test_expected_shortfall_needs_a_level_below_alpha():
    levels = [0.05, 0.5]
    q = pd.DataFrame({f"q{lvl:g}": [0.0] for lvl in levels})
    with pytest.raises(ValueError, match="at or below"):
        expected_shortfall(q, levels, 0.01)


# ACERBI-SZEKELY
def test_z2_is_near_zero_when_the_tail_is_right_and_negative_when_it_is_not():
    rng = np.random.default_rng(1)
    realised = rng.standard_normal(20_000)
    levels = [0.005, 0.01, 0.025]
    q = pd.DataFrame({f"q{lvl:g}": np.full(20_000, stats.norm.ppf(lvl)) for lvl in levels})
    es = expected_shortfall(q, levels, 0.025)
    var = q["q0.025"].to_numpy()

    assert abs(acerbi_szekely_z2(realised, var, es, 0.025)) < 0.1
    assert acerbi_szekely_z2(realised, var * 0.7, es * 0.7, 0.025) < -1.0
