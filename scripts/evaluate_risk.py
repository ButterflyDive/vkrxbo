"""Benchmark every VaR model on the same days and backtest the results.

    python scripts/evaluate_risk.py --tickers AAPL MSFT NVDA --epochs 80

Outputs
-------
reports/risk_metrics.csv          one row per (ticker, model)
reports/quantiles/<TICKER>.csv    the forecast paths, for the figures
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.backtest import backtest
from ml.baselines import garch_quantiles, historical_simulation
from ml.quantile_gru import DEFAULT_LEVELS, QuantileGRU
from utils.const import PRICES_DIR
from utils.utils import load_snapshot, snapshot_tickers

MODEL_ORDER = ["Historical simulation", "GARCH(1,1)-t", "GJR-GARCH-t", "Quantile GRU"]


def run_ticker(prices: pd.DataFrame, ticker: str, args) -> tuple[list[dict], pd.DataFrame]:
    """Run every VaR model on one ticker and backtest them on common dates."""
    frames: dict[str, pd.DataFrame] = {}

    t0 = time.time()
    gru = QuantileGRU(str(args.model_dir), window=args.window, train_fraction=args.train_fraction)
    info = gru.train(prices, ticker, epochs=args.epochs, verbose=args.verbose)
    frames["Quantile GRU"] = gru.predict_quantiles(prices)
    gru_seconds = time.time() - t0
    print(
        f"  GRU trained in {gru_seconds:.0f}s "
        f"({info['epochs_run']} epochs, eval from {info['eval_start']})",
        flush=True,
    )

    frames["Historical simulation"] = historical_simulation(
        prices, window=args.hs_window, train_fraction=args.train_fraction
    )
    frames["GARCH(1,1)-t"] = garch_quantiles(
        prices, leverage=False, train_fraction=args.train_fraction
    )
    frames["GJR-GARCH-t"] = garch_quantiles(
        prices, leverage=True, train_fraction=args.train_fraction
    )

    # Common out-of-sample window across every model.
    common = None
    for frame in frames.values():
        idx = frame.index[frame["is_eval"]]
        common = idx if common is None else common.intersection(idx)
    common = pd.DatetimeIndex(sorted(common))
    if len(common) < 100:
        raise ValueError(f"{ticker}: only {len(common)} common evaluation days.")

    rows, tidy = [], []
    for name in MODEL_ORDER:
        frame = frames[name].loc[common].copy()
        # Every model now sees the identical realised series by construction.
        assert np.allclose(
            frame["realised"].to_numpy(), frames[MODEL_ORDER[0]].loc[common, "realised"].to_numpy()
        )
        res = backtest(
            frame, DEFAULT_LEVELS, var_alpha=args.var_alpha, es_alpha=args.es_alpha, eval_only=False
        )
        res.update(
            ticker=ticker,
            model=name,
            eval_start=str(common[0].date()),
            eval_end=str(common[-1].date()),
        )
        if name == "Quantile GRU":
            res["train_seconds"] = round(gru_seconds, 1)
        rows.append(res)

        block = frame.copy()
        block.insert(0, "model", name)
        tidy.append(block)

    return rows, pd.concat(tidy).rename_axis("Date")


def main() -> None:
    """Benchmark every ticker and write reports/risk_metrics.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", help="default: every snapshot in data/prices/")
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--hs-window", type=int, default=500)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--var-alpha", type=float, default=0.01)
    p.add_argument("--es-alpha", type=float, default=0.025)
    p.add_argument(
        "--save-frames",
        nargs="*",
        default=["AAPL"],
        help="Tickers whose forecast paths are written out for the figures",
    )
    p.add_argument("--data-dir", type=Path, default=PRICES_DIR)
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models")
    p.add_argument("--verbose", type=int, default=0)
    args = p.parse_args()
    try:
        tickers = snapshot_tickers(args.data_dir, args.tickers)
    except FileNotFoundError as exc:
        p.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "quantiles").mkdir(exist_ok=True)

    all_rows = []
    for ticker in tickers:
        print(f"\n=== {ticker} ===", flush=True)
        prices = load_snapshot(args.data_dir, ticker)
        rows, tidy = run_ticker(prices, ticker, args)
        all_rows.extend(rows)
        if ticker in (args.save_frames or []):
            tidy.to_csv(args.out_dir / "quantiles" / f"{ticker}.csv", float_format="%.6f")
        for r in rows:
            print(
                f"  {r['model']:22s} exceptions {r['exceptions']:3d}/{r['n']} "
                f"({r['rate'] * 100:4.2f}%)  Kupiec p={r['p_uc']:.3f}  "
                f"CC p={r['p_cc']:.3f}  {r['zone']:6s}  pinball={r['pinball']:.4f}",
                flush=True,
            )

    cols = [
        "ticker",
        "model",
        "eval_start",
        "eval_end",
        "n",
        "exceptions",
        "rate",
        "p_uc",
        "p_ind",
        "p_cc",
        "zone",
        "pinball",
        "es_mean_pred",
        "es_realised",
        "es_z2",
        "var_alpha",
        "es_alpha",
    ]
    res = pd.DataFrame(all_rows)
    res = res[[c for c in cols if c in res.columns]]
    res.to_csv(args.out_dir / "risk_metrics.csv", index=False)

    print("\n" + "=" * 78)
    print("Mean across tickers, by model")
    summary = (
        res.groupby("model")
        .agg(
            mean_rate=("rate", "mean"),
            kupiec_passed=("p_uc", lambda s: int((s > 0.05).sum())),
            cc_passed=("p_cc", lambda s: int((s > 0.05).sum())),
            green=("zone", lambda s: int((s == "green").sum())),
            mean_pinball=("pinball", "mean"),
            mean_es_z2=("es_z2", "mean"),
        )
        .reindex(MODEL_ORDER)
    )
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
