# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Regulatory backtests for Value-at-Risk and Expected Shortfall."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

BASEL_GREEN, BASEL_YELLOW, BASEL_RED = "green", "yellow", "red"


# COVERAGE TESTS
def kupiec_pof(exceedances: np.ndarray, alpha: float) -> dict:
    """Kupiec proportion-of-failures test (unconditional coverage)."""
    x = np.asarray(exceedances).astype(bool)
    n, k = len(x), int(x.sum())
    if n == 0:
        return {"n": 0, "exceptions": 0, "rate": np.nan, "lr_uc": np.nan, "p_uc": np.nan}
    pi_hat = k / n
    if k == 0:
        lr = -2 * n * np.log(1 - alpha)
    elif k == n:
        lr = -2 * n * np.log(alpha)
    else:
        ll_null = k * np.log(alpha) + (n - k) * np.log(1 - alpha)
        ll_alt = k * np.log(pi_hat) + (n - k) * np.log(1 - pi_hat)
        lr = -2 * (ll_null - ll_alt)
    return {
        "n": n,
        "exceptions": k,
        "rate": pi_hat,
        "lr_uc": float(lr),
        "p_uc": float(stats.chi2.sf(lr, 1)),
    }


def christoffersen_independence(exceedances: np.ndarray) -> dict:
    """Test that a breach today says nothing about a breach tomorrow."""
    x = np.asarray(exceedances).astype(int)
    if len(x) < 2:
        return {"lr_ind": np.nan, "p_ind": np.nan}
    prev, curr = x[:-1], x[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum())
    n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum())
    n11 = int(((prev == 1) & (curr == 1)).sum())

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)

    def ll(p, a, b):
        if p <= 0 or p >= 1:
            return 0.0
        return a * np.log(1 - p) + b * np.log(p)

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - (ll(pi01, n00, n01) + ll(pi11, n10, n11)))
    lr = max(float(lr), 0.0)
    return {
        "lr_ind": lr,
        "p_ind": float(stats.chi2.sf(lr, 1)),
        "n11": n11,
        "clustered": bool(pi11 > pi01),
    }


def christoffersen_cc(exceedances: np.ndarray, alpha: float) -> dict:
    """Joint test: right frequency *and* independent breaches (chi-square, 2 df)."""
    uc = kupiec_pof(exceedances, alpha)
    ind = christoffersen_independence(exceedances)
    lr = uc["lr_uc"] + ind["lr_ind"]
    return {**uc, **ind, "lr_cc": float(lr), "p_cc": float(stats.chi2.sf(lr, 2))}


def basel_traffic_light(n_exceptions: int, n_obs: int, alpha: float = 0.01) -> str:
    """Basel traffic-light zone from the binomial cumulative probability."""
    if n_obs == 0:
        return BASEL_RED
    cdf = stats.binom.cdf(n_exceptions, n_obs, alpha)
    if cdf < 0.95:
        return BASEL_GREEN
    if cdf < 0.9999:
        return BASEL_YELLOW
    return BASEL_RED


# SCORING AND EXPECTED SHORTFALL
def pinball_loss(realised: np.ndarray, quantiles: np.ndarray, levels: Sequence[float]) -> float:
    """Average pinball loss, a strictly proper scoring rule for quantiles."""
    realised = np.asarray(realised).reshape(-1, 1)
    taus = np.asarray(levels).reshape(1, -1)
    error = realised - np.asarray(quantiles)
    return float(np.mean(np.maximum(taus * error, (taus - 1.0) * error)))


def expected_shortfall(
    quantiles: pd.DataFrame, levels: Sequence[float], alpha: float = 0.025
) -> np.ndarray:
    """Average loss beyond the VaR, integrated over the predicted quantile grid."""
    levels = np.asarray(levels)
    mask = levels <= alpha + 1e-12
    used = levels[mask]
    if len(used) == 0:
        raise ValueError(f"No quantile level at or below alpha={alpha}.")
    q = quantiles.iloc[:, np.where(mask)[0]].to_numpy(dtype="float64")

    grid = np.concatenate([[0.0], used])
    vals = np.concatenate([q[:, :1], q], axis=1)  # flat extension down to u = 0
    return np.trapezoid(vals, grid, axis=1) / alpha


def acerbi_szekely_z2(
    realised: np.ndarray, var_level: np.ndarray, es: np.ndarray, alpha: float
) -> float:
    """Acerbi-Szekely Z2 statistic for Expected Shortfall.

    (1 / (n·alpha)) · Σ_breach |realised| / |ES|
    > 0: ES is conservative
    < 0: ES is under-stated
    = 0: tail is correct, ES is accurate.
    """
    realised = np.asarray(realised)
    breach = realised < var_level
    n = len(realised)
    if n == 0 or not breach.any():
        return np.nan
    magnitude = -np.asarray(es)[breach]
    return float(np.sum(realised[breach] / (n * alpha * magnitude)) + 1.0)


# REPORT
def backtest(
    frame: pd.DataFrame,
    levels: Sequence[float],
    var_alpha: float = 0.01,
    es_alpha: float = 0.025,
    eval_only: bool = True,
) -> dict:
    """Full verdict for one model on one ticker."""
    df = frame[frame["is_eval"]] if (eval_only and "is_eval" in frame) else frame
    cols = [f"q{lvl:g}" for lvl in levels]
    q = df[cols]
    realised = df["realised"].to_numpy(dtype="float64")

    var_col = f"q{var_alpha:g}"
    if var_col not in q:
        raise ValueError(f"Level {var_alpha} is not among the predicted quantiles.")
    var_line = q[var_col].to_numpy(dtype="float64")
    breaches = realised < var_line

    res = christoffersen_cc(breaches, var_alpha)
    res["zone"] = basel_traffic_light(res["exceptions"], res["n"], var_alpha)
    res["pinball"] = pinball_loss(realised, q.to_numpy(dtype="float64"), levels)

    es = expected_shortfall(q, levels, es_alpha)
    es_var = q[f"q{es_alpha:g}"].to_numpy(dtype="float64")
    tail = realised[realised < es_var]
    res["es_mean_pred"] = float(np.mean(es))
    res["es_realised"] = float(np.mean(tail)) if len(tail) else np.nan
    res["es_z2"] = acerbi_szekely_z2(realised, es_var, es, es_alpha)
    res["var_alpha"] = var_alpha
    res["es_alpha"] = es_alpha
    return res
