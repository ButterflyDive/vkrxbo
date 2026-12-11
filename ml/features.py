# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Risk features: everything the models see about the state of the market."""

from __future__ import annotations

import numpy as np
import pandas as pd

EWMA_LAMBDA = 0.94

FEATURE_COLUMNS = [
    "ret",  # log-returns in percent
    "abs_ret",  # absolute returns
    "neg_ret",  # negative returns, clipped at zero
    "ewma_vol",  # exponentially weighted moving average volatility
    "rv_5",  # realised volatility over 5, 21, and 63 days
    "rv_21",
    "rv_63",
    "parkinson_5",  # 5-day range-based volatility (Parkinson, 1980)
    "vol_of_vol",  # 21-day rolling std of 21-day realised volatility
    "range_rel",  # relative range
    "volume_z",  # z-score of log-volume, 63-day rolling
    "rv_ratio",  # ratio of short-term to long-term realised volatility
    "day_sin",  # cyclic calendar encoding
    "day_cos",
    "month_sin",
    "month_cos",
]


def ewma_volatility(returns: np.ndarray, lam: float = EWMA_LAMBDA, warmup: int = 60) -> np.ndarray:
    """RiskMetrics EWMA volatility, causal by construction."""
    returns = np.asarray(returns, dtype="float64")
    n = len(returns)
    var = np.empty(n, dtype="float64")
    seed = returns[:warmup]
    var[0] = float(np.var(seed)) if len(seed) > 1 else float(returns[0] ** 2)
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * returns[t - 1] ** 2
    return np.sqrt(var)


def autocorrelation(x: np.ndarray, max_lag: int = 30) -> tuple[np.ndarray, float]:
    """Autocorrelations at lags 1..max_lag, 95 % noise threshold (assuming gaussian)."""
    x = np.asarray(x, dtype="float64")
    x = x[~np.isnan(x)]
    x = x - x.mean()
    denom = float((x * x).sum())
    acf = np.array([float((x[:-k] * x[k:]).sum() / denom) for k in range(1, max_lag + 1)])
    return acf, float(1.96 / np.sqrt(len(x)))


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 5) -> pd.Series:
    """Range-based volatility estimator (Parkinson, 1980)."""
    log_hl = np.log(high.to_numpy(dtype="float64") / low.to_numpy(dtype="float64"))
    factor = 1.0 / (4.0 * np.log(2.0))
    return (
        pd.Series(log_hl**2 * factor, index=high.index)
        .rolling(window, min_periods=max(2, window // 2))
        .mean()
        .pow(0.5)
    )


def build_features(df: pd.DataFrame, lam: float = EWMA_LAMBDA) -> pd.DataFrame:
    """Return a frame indexed by date with FEATURE_COLUMNS plus 'ret_next'."""
    df = df.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    df = df.sort_index()

    close = df["Close"].astype("float64")
    if (close <= 0).any():
        raise ValueError("Close prices must be strictly positive to take log-returns.")

    out = pd.DataFrame(index=df.index)
    ret = np.log(close).diff() * 100.0
    out["ret"] = ret
    out["abs_ret"] = ret.abs()
    out["neg_ret"] = (-ret).clip(lower=0.0)

    r = ret.fillna(0.0).to_numpy()
    out["ewma_vol"] = ewma_volatility(r, lam)
    for w in (5, 21, 63):
        out[f"rv_{w}"] = ret.rolling(w, min_periods=max(2, w // 3)).std()
    out["parkinson_5"] = parkinson_volatility(df["High"], df["Low"], 5) * 100.0

    out["vol_of_vol"] = out["rv_21"].rolling(21, min_periods=5).std()
    out["rv_ratio"] = out["rv_5"] / out["rv_63"].replace(0.0, np.nan)
    out["range_rel"] = (df["High"] - df["Low"]) / close * 100.0

    vol = np.log1p(df["Volume"].astype("float64"))
    out["volume_z"] = (vol - vol.rolling(63, min_periods=10).mean()) / vol.rolling(
        63, min_periods=10
    ).std().replace(0.0, np.nan)

    # Cyclic calendar encoding: Friday and Monday are consecutive sessions
    out["day_sin"] = np.sin(2 * np.pi * out.index.dayofweek / 7)
    out["day_cos"] = np.cos(2 * np.pi * out.index.dayofweek / 7)
    out["month_sin"] = np.sin(2 * np.pi * out.index.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * out.index.month / 12)

    out["ret_next"] = ret.shift(-1)
    out["next_date"] = pd.Series(out.index, index=out.index).shift(-1)

    out = out[FEATURE_COLUMNS + ["ret_next", "next_date"]]
    return out.replace([np.inf, -np.inf], np.nan).dropna()
