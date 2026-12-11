# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Part 2: reproduce the failed experiment.

python scripts/evaluate_price_gru.py --tickers AAPL MSFT NVDA --epochs 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.price_gru import PriceGRU
from utils.const import PRICES_DIR
from utils.utils import load_snapshot, snapshot_tickers


def main() -> None:
    """Train and score the price GRU on every ticker, then write the report CSV."""
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", help="default: every snapshot in data/prices/")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--data-dir", type=Path, default=PRICES_DIR)
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models")
    p.add_argument(
        "--save-paths",
        nargs="*",
        default=["AAPL"],
        help="Tickers whose blind held-out forecasts are written out for the figures",
    )
    p.add_argument("--verbose", type=int, default=0)
    args = p.parse_args()
    try:
        tickers = snapshot_tickers(args.data_dir, args.tickers)
    except FileNotFoundError as exc:
        p.error(str(exc))

    (args.out_dir / "paths").mkdir(parents=True, exist_ok=True)
    rows = []

    for ticker in tickers:
        print(f"\n=== {ticker} ===", flush=True)
        prices = load_snapshot(args.data_dir, ticker)
        gru = PriceGRU(str(args.model_dir), window=args.window, horizon=args.horizon)
        m = gru.train(prices, f"{ticker}_h{args.horizon}", epochs=args.epochs, verbose=args.verbose)
        if ticker in args.save_paths:
            gru.replay(prices).to_csv(
                args.out_dir / "paths" / f"{ticker}_h{args.horizon}.csv",
                index=False,
                float_format="%.4f",
            )
        m.update(
            ticker=ticker,
            horizon=args.horizon,
            n_rows=len(prices),
            start=str(prices["Date"].min().date()),
            end=str(prices["Date"].max().date()),
        )
        rows.append(m)
        print(
            json.dumps(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, indent=2
            ),
            flush=True,
        )

    res = pd.DataFrame(rows)[
        [
            "ticker",
            "horizon",
            "n_rows",
            "start",
            "end",
            "n_val_samples",
            "mae",
            "baseline_mae",
            "rmse",
            "baseline_rmse",
            "mape",
            "baseline_mape",
            "hit_rate",
            "baseline_hit_rate",
            "return_correlation",
        ]
    ]
    res.to_csv(args.out_dir / f"price_gru_h{args.horizon}.csv", index=False)

    print("\n" + res.round(4).to_string(index=False))
    print(
        f"\nMean MAPE: GRU {res.mape.mean():.3f} % vs random walk {res.baseline_mape.mean():.3f} %"
    )
    print(f"Beats the baseline on {(res.mape < res.baseline_mape).sum()} / {len(res)} tickers")
    print(
        f"Mean hit rate {res.hit_rate.mean():.3f} "
        f"vs majority class {res.baseline_hit_rate.mean():.3f}"
    )
    print(f"Mean |return correlation| {res.return_correlation.abs().mean():.4f}")


if __name__ == "__main__":
    main()
