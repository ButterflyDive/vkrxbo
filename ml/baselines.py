"""The VaR models the GRU has to beat."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ml.features import build_features
from ml.quantile_gru import DEFAULT_LEVELS


def _returns_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Log-returns in percent, indexed by their own date, aligned with the GRU."""
    feats = build_features(prices)
    return pd.DataFrame(
        {"realised": feats["ret_next"].to_numpy()},
        index=pd.DatetimeIndex(feats["next_date"]),
    )


def eval_start_date(prices: pd.DataFrame, train_fraction: float = 0.7) -> pd.Timestamp:
    """First date of the out-of-sample window, defined once for every model."""
    idx = _returns_frame(prices).index
    return pd.Timestamp(idx[int(len(idx) * train_fraction)])


def _assemble(
    index,
    quantiles: np.ndarray,
    realised: np.ndarray,
    levels: Sequence[float],
    split_date: pd.Timestamp,
) -> pd.DataFrame:
    out = pd.DataFrame(quantiles, index=index, columns=[f"q{lvl:g}" for lvl in levels])
    out["realised"] = realised
    out["is_eval"] = pd.DatetimeIndex(index) >= split_date
    return out


# 1. HISTORICAL SIMULATION
def historical_simulation(
    prices: pd.DataFrame,
    window: int = 500,
    levels: Sequence[float] = DEFAULT_LEVELS,
    train_fraction: float = 0.7,
) -> pd.DataFrame:
    """Empirical quantiles of the last `window` returns."""
    df = _returns_frame(prices)
    r = df["realised"].to_numpy()
    n = len(r)
    split_date = pd.Timestamp(df.index[int(n * train_fraction)])
    taus = np.asarray(levels)

    q = np.full((n, len(taus)), np.nan)
    for t in range(n):
        lo = max(0, t - window)
        past = r[lo:t]  # strictly before t: no look-ahead
        if len(past) >= 30:
            q[t] = np.quantile(past, taus)
    valid = ~np.isnan(q[:, 0])
    return _assemble(df.index[valid], q[valid], r[valid], levels, split_date)


# 2. GARCH FAMILY
def garch_quantiles(
    prices: pd.DataFrame,
    leverage: bool = False,
    dist: str = "t",
    refit_every: int = 25,
    levels: Sequence[float] = DEFAULT_LEVELS,
    train_fraction: float = 0.7,
) -> pd.DataFrame:
    """GARCH(1,1), or GJR-GARCH(1,1,1), with Student-t innovations."""
    from arch import arch_model
    from arch.univariate import Normal, StudentsT

    df = _returns_frame(prices)
    r = df["realised"].to_numpy()
    n = len(r)
    split = max(1, int(n * train_fraction))
    split_date = pd.Timestamp(df.index[split])
    taus = np.asarray(levels)

    def make(sample: np.ndarray):
        return arch_model(
            sample,
            mean="Constant",
            vol="GARCH",
            p=1,
            o=1 if leverage else 0,
            q=1,
            dist=dist,
            rescale=False,
        )

    quantiles = np.full((n, len(taus)), np.nan)
    params = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(split, n):
            sample = r[:t]  # strictly before t
            if params is None or (t - split) % refit_every == 0:
                params = make(sample).fit(disp="off", show_warning=False).params
            res = make(sample).fix(params, first_obs=0)
            fc = res.forecast(horizon=1, reindex=False)
            mu = float(fc.mean.values[-1, 0])
            sigma = float(np.sqrt(fc.variance.values[-1, 0]))

            innov = StudentsT() if dist == "t" else Normal()
            extra = [float(params["nu"])] if dist == "t" else []
            quantiles[t] = mu + sigma * innov.ppf(taus, extra)

    valid = ~np.isnan(quantiles[:, 0])
    return _assemble(df.index[valid], quantiles[valid], r[valid], levels, split_date)
