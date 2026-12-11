"""Rebuild the README figures, without retraining anything.

python scripts/plot_report.py
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INK, MUTED, BASELINE, BASELINE_DARK = "#111827", "#4b5563", "#b6bcc4", "#6b7280"
BLUE, VERMILLION, TEAL, PURPLE = "#005F8A", "#D55E00", "#00916E", "#8C5BB0"

# Part 3 shows three models, GJR-GARCH also runs and stays in
# reports/risk_metrics.csv for anyone who wants the fourth.
ACT3_MODELS = ["Historical simulation", "GARCH(1,1)-t", "Quantile GRU"]
ACT3_COLOR = {"Historical simulation": BASELINE_DARK, "GARCH(1,1)-t": TEAL, "Quantile GRU": BLUE}


def _clean(ax, axis: str = "y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, alpha=0.22, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d1d5db")


def _save(fig, out: Path):
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"   {out.name}")


def load_panel(data_dir: Path) -> tuple[pd.DataFrame, str]:
    """Stack the snapshots and attach sector metadata; return the period label."""
    paths = sorted(glob.glob(str(data_dir / "*.csv")))
    if not paths:
        sys.exit(f"No price snapshot in {data_dir}. Run: python scripts/fetch_prices.py")
    frames = [pd.read_csv(p, parse_dates=["Date"]) for p in paths]
    panel = pd.concat(frames, ignore_index=True)
    companies = pd.read_csv(ROOT / "data" / "companies.csv", sep=";", dtype=str)
    panel = panel.merge(companies[["Ticker", "Company", "Sector"]], on="Ticker", how="left")
    period = f"{panel['Date'].min():%b %Y} to {panel['Date'].max():%b %Y}"
    return panel, period


# Part 1: THE DASHBOARD
def plot_dashboard_kpis(panel: pd.DataFrame, period: str, out: Path) -> None:
    """The four KPIs the Streamlit pages show."""
    from DataFrameOperations import DataFrameOperations
    from utils.const import ColumnNames as C
    from utils.const import EnumPeriod

    ops = DataFrameOperations(logging.getLogger("kpi"), panel)
    returns = ops.calculate_daily_return()
    n_tickers = panel[C.TICKER.value].nunique()

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8.4))

    # (a) roi_finder.py: average daily return and stability
    stats = (
        returns.groupby(C.TICKER.value)[C.DAILY_RETURN.value]
        .agg(avg="mean", sigma="std")
        .sort_values("avg")
    )
    ax1.barh(stats.index, stats["avg"], color=BLUE, height=0.62)
    for ticker, row in stats.iterrows():
        ax1.text(
            row["avg"], ticker, f"  σ={row['sigma']:.1f}", va="center", fontsize=8.5, color=MUTED
        )
    ax1.set_title("Average daily return and stability", fontsize=11, color=INK)
    ax1.set_xlabel("% per session", fontsize=9.5, color=MUTED)
    ax1.set_xlim(0, stats["avg"].max() * 1.45)
    _clean(ax1, axis="x")

    # (b) insights.py: rolling Sharpe ratio
    monthly = ops.calculate_period_return(EnumPeriod.MONTH)
    col = "Monthly Return"
    rf = 0.03 / 12 * 100.0  # annual risk-free, monthly, in percentage points
    for ticker, colour in zip(["PEP", "NVDA"], [TEAL, VERMILLION], strict=True):
        sub = monthly[monthly[C.TICKER.value] == ticker].sort_values("month_period")
        if sub.empty:
            continue
        roll = sub[col].rolling(6)
        # Annualised
        sharpe = ((roll.mean() - rf) / roll.std() * np.sqrt(12)).dropna()
        x = pd.PeriodIndex(sub.loc[sharpe.index, "month_period"], freq="M").to_timestamp()
        ax2.plot(x, sharpe, lw=1.6, color=colour, label=ticker)
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.axhline(1, color=MUTED, lw=0.9, ls="--")
    ax2.annotate(
        "Sharpe = 1",
        xy=(0.01, 1),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=8.5,
        color=MUTED,
    )
    ax2.set_title("6-month rolling Sharpe ratio", fontsize=11, color=INK)
    ax2.legend(frameon=False, fontsize=9)
    _clean(ax2)

    # (c) insights.py: RSI with its overbought / oversold bands
    rsi = ops.calc_rsi(14)
    sub = rsi[rsi[C.TICKER.value] == "AAPL"].dropna().tail(500)
    ax3.plot(sub[C.DATE.value], sub["RSI_14D"], lw=1.2, color=PURPLE)
    ax3.axhline(70, color=VERMILLION, lw=0.9, ls="--")
    ax3.axhline(30, color=TEAL, lw=0.9, ls="--")
    ax3.fill_between(sub[C.DATE.value], 30, 70, color=BASELINE, alpha=0.18)
    ax3.annotate(
        "overbought 70",
        xy=(0.01, 70),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=8.5,
        color=VERMILLION,
    )
    ax3.annotate(
        "oversold 30",
        xy=(0.01, 30),
        xycoords=("axes fraction", "data"),
        xytext=(0, -12),
        textcoords="offset points",
        fontsize=8.5,
        color=TEAL,
    )
    ax3.set_title("RSI over 14 days, AAPL, last 500 trading days", fontsize=11, color=INK)
    ax3.set_ylim(0, 100)
    _clean(ax3)

    # (d) insights.py: correlation of daily returns
    corr = returns.pivot_table(
        index=C.DATE.value, columns=C.TICKER.value, values=C.DAILY_RETURN.value
    ).corr()
    order = corr.mean().sort_values(ascending=False).index
    corr = corr.loc[order, order]
    im = ax4.imshow(corr.to_numpy(), cmap="BuPu", vmin=0.1, vmax=0.8)
    ax4.set_xticks(range(len(order)), order, rotation=90, fontsize=8)
    ax4.set_yticks(range(len(order)), order, fontsize=8)
    ax4.set_title("Correlation of daily returns", fontsize=11, color=INK)
    ax4.tick_params(colors=MUTED)
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_visible(False)

    fig.suptitle(
        f"Dashboard KPIs, {n_tickers} NASDAQ-100 companies, {period}",
        fontsize=13,
        color=INK,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save(fig, out)


# Part 2: THE PRICE MODEL, AT TWO HORIZONS
def plot_horizons(frames: dict[int, pd.DataFrame], period: str, out: Path) -> None:
    """Same model, same data, two forecast horizons, side by side."""
    horizons = sorted(frames)
    fig, axes = plt.subplots(1, len(horizons), figsize=(13, 4.6), sharey=True)
    axes = np.atleast_1d(axes)

    top = max(max(f["mape"].max(), f["baseline_mape"].max()) for f in frames.values())
    for ax, h in zip(axes, horizons, strict=True):
        m = frames[h].sort_values("baseline_mape")
        x = np.arange(len(m))
        ax.bar(x - 0.21, m["baseline_mape"], width=0.4, color=BASELINE, label="Random walk")
        ax.bar(x + 0.21, m["mape"], width=0.4, color=BLUE, label="Price GRU")
        for xi, (b, g) in enumerate(zip(m["baseline_mape"], m["mape"], strict=True)):
            ax.text(xi - 0.21, b, f"{b:.1f}", ha="center", va="bottom", fontsize=7, color=MUTED)
            ax.text(xi + 0.21, g, f"{g:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, m["ticker"], fontsize=8.5)
        label = "5 sessions (1 week)" if h == 5 else f"{h} sessions (1 month)"
        wins = int((m["mape"] < m["baseline_mape"]).sum())
        ax.set_title(
            f"Horizon: {label}\nGRU wins on {wins} of {len(m)} companies", fontsize=10.5, color=INK
        )
        ax.set_ylim(0, top * 1.16)
        _clean(ax)
    axes[0].set_ylabel("MAPE on the held-out period (%)", fontsize=9.5, color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")

    fig.suptitle(
        f"Forecasting the price, lower is better. 10 NASDAQ-100 companies, {period}",
        fontsize=12.5,
        color=INK,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out)


def plot_blind_forecast(
    paths: pd.DataFrame, prices: pd.DataFrame, ticker: str, horizon: int, out: Path
) -> None:
    """Back-to-back blind forecasts over the held-out period, against what happened."""
    paths = paths.assign(Date=pd.to_datetime(paths["Date"]), Origin=pd.to_datetime(paths["Origin"]))
    tail = prices[prices["Date"] >= paths["Origin"].min()]
    mape_gru = np.mean(np.abs(paths["Actual"] - paths["GRU"]) / paths["Actual"]) * 100
    mape_rw = np.mean(np.abs(paths["Actual"] - paths["Random walk"]) / paths["Actual"]) * 100

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(tail["Date"], tail["Close"], color=INK, lw=1.3, label="Actual close")
    for i, (_, path) in enumerate(paths.groupby("Path")):
        origin, start = path["Origin"].iloc[0], path["Random walk"].iloc[0]
        x = [origin, *path["Date"]]
        ax.plot(
            x,
            [start, *path["Random walk"]],
            color=BASELINE_DARK,
            lw=1.4,
            ls="--",
            label=f"Random walk, MAPE {mape_rw:.2f} %" if i == 0 else None,
        )
        ax.plot(
            x,
            [start, *path["GRU"]],
            color=BLUE,
            lw=1.8,
            label=f"GRU, MAPE {mape_gru:.2f} %" if i == 0 else None,
        )
        ax.scatter([origin], [start], s=16, color=INK, zorder=5)
    ax.set_title(
        f"{ticker}: Forecasts of {horizon} days ahead",
        fontsize=11,
        color=INK,
    )
    ax.set_ylabel("Close (USD)", fontsize=9.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    _save(fig, out)


# Part 3: THE FINDING, AND THE THREE-MODEL COMPARISON
def plot_finding(data_dir: Path, period: str, out: Path, max_lag: int = 30) -> dict:
    """Autocorrelation of returns against that of squared returns."""
    from ml.features import autocorrelation

    ret_acf, sq_acf, bands = [], [], []
    for path in sorted(glob.glob(str(data_dir / "*.csv"))):
        close = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")["Close"]
        r = (np.log(close).diff().dropna() * 100).to_numpy()
        a, band = autocorrelation(r, max_lag)
        b, _ = autocorrelation(r**2, max_lag)
        ret_acf.append(a)
        sq_acf.append(b)
        bands.append(band)

    ret_m, sq_m = np.mean(ret_acf, axis=0), np.mean(sq_acf, axis=0)
    band = float(np.mean(bands))
    lags = np.arange(1, max_lag + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, series, title, colour in [
        (ax1, ret_m, "Returns: can you predict the direction?", BASELINE),
        (ax2, sq_m, "Squared returns: can you predict the size?", BLUE),
    ]:
        ax.bar(lags, series, color=colour, width=0.72)
        ax.axhspan(-band, band, color=INK, alpha=0.09, lw=0)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel("Lag (trading days)", fontsize=9.5, color=MUTED)
        _clean(ax)
    ax1.set_ylabel("Autocorrelation", fontsize=9.5, color=MUTED)
    ax1.annotate("mostly noisy", xy=(12, band + 0.02), fontsize=9.5, color=INK)
    ax2.annotate("some signal", xy=(12, sq_m[0] * 0.75), fontsize=9.5, color=INK)
    fig.suptitle(
        f"Finding the signal: Mean Autocorrelation of {len(ret_acf)} NASDAQ-100 companies, "
        f"{period}",
        fontsize=12.5,
        color=INK,
        y=0.99,
    )
    fig.text(
        0.5, 0.015, "Shaded band = 95 % noise threshold.", ha="center", fontsize=9, color=MUTED
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    _save(fig, out)
    return {"ret_lag1": ret_m[0], "sq_lag1": sq_m[0], "sq_lag22": sq_m[21], "band": band}


def plot_var_comparison(
    frames: pd.DataFrame, metrics: pd.DataFrame, ticker: str, out: Path, var_alpha: float = 0.01
) -> None:
    """One panel per model on one ticker, and the average breach rate over every name."""
    col = f"q{var_alpha:g}"
    realised = frames[frames["model"] == ACT3_MODELS[0]].set_index("Date")["realised"]
    start, end = realised.index.min(), realised.index.max()

    fig = plt.figure(figsize=(13.5, 7.8))
    grid = fig.add_gridspec(len(ACT3_MODELS), 2, width_ratios=[2.3, 1], hspace=0.45, wspace=0.28)
    axes = [fig.add_subplot(grid[0, 0])]
    axes += [
        fig.add_subplot(grid[i, 0], sharex=axes[0], sharey=axes[0])
        for i in range(1, len(ACT3_MODELS))
    ]
    for ax, name in zip(axes, ACT3_MODELS, strict=True):
        line = frames[frames["model"] == name].set_index("Date")[col]
        breach = realised < line
        ax.scatter(realised.index, realised, s=4, color=BASELINE, label="Daily return")
        ax.plot(line.index, line.to_numpy(), lw=1.5, color=BLUE, label=f"{var_alpha:.0%} VaR")
        ax.scatter(
            realised.index[breach],
            realised[breach],
            s=42,
            marker="x",
            color=VERMILLION,
            zorder=5,
            label="Breach",
        )
        ax.set_title(
            f"{name}: {int(breach.sum())} breaches ({breach.mean():.1%}), target {var_alpha:.0%}",
            fontsize=10,
            color=INK,
            loc="left",
        )
        ax.set_ylabel("Return (%)", fontsize=9, color=MUTED)
        _clean(ax)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.06, 0.945),
    )

    ax2 = fig.add_subplot(grid[:, 1])
    n_names = metrics["ticker"].nunique()
    sub = (
        metrics[metrics["model"].isin(ACT3_MODELS)]
        .groupby("model")["rate"]
        .mean()
        .reindex(ACT3_MODELS)
        * 100
    )
    ax2.barh(range(len(sub)), sub.to_numpy(), color=[ACT3_COLOR[m] for m in sub.index], height=0.55)
    ax2.axvline(var_alpha * 100, color=INK, ls="--", lw=1.2)
    for i, value in enumerate(sub.to_numpy()):
        ax2.text(value, i, f"  {value:.2f} %", va="center", fontsize=9.5, color=INK)
    ax2.set_yticks(range(len(sub)), sub.index, fontsize=9)
    ax2.set_xlim(0, sub.max() * 1.35)
    ax2.invert_yaxis()
    ax2.set_xlabel(
        f"Breach rate (%), dashed line = the {var_alpha:.0%} target", fontsize=9, color=MUTED
    )
    ax2.set_title(f"Average over the {n_names} companies", fontsize=10.5, color=INK)
    _clean(ax2, axis="x")

    fig.suptitle(
        f"One-day {var_alpha:.0%} Value-at-Risk, {ticker}, "
        f"{start:%b %Y} to {end:%b %Y} ({len(realised)} trading days)",
        fontsize=12.5,
        color=INK,
        y=0.99,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.07)
    _save(fig, out)


def main() -> None:
    """Draw every README figure from the snapshots and the report CSVs."""
    p = argparse.ArgumentParser()
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "prices")
    p.add_argument("--ticker", default="AAPL")
    args = p.parse_args()
    reports = args.reports_dir
    reports.mkdir(parents=True, exist_ok=True)

    panel, period = load_panel(args.data_dir)

    print("act 1")
    plot_dashboard_kpis(panel, period, reports / "act1_dashboard_kpis.png")

    print("act 2")
    frames = {}
    for path in sorted(glob.glob(str(reports / "price_gru_h*.csv"))):
        df = pd.read_csv(path)
        frames[int(df["horizon"].iloc[0])] = df
    if frames:
        plot_horizons(frames, period, reports / "act2_horizons.png")
        for h, df in sorted(frames.items()):
            print(
                f"   h={h:2d}: MAPE {df.mape.mean():.2f} % vs {df.baseline_mape.mean():.2f} %, "
                f"wins {int((df.mape < df.baseline_mape).sum())}/{len(df)}, "
                f"return corr {df.return_correlation.mean():+.4f}"
            )
    else:
        print("   run scripts/evaluate_price_gru.py first")

    paths_csv = reports / "paths" / f"{args.ticker}_h21.csv"
    if paths_csv.exists():
        prices = panel[panel["Ticker"] == args.ticker].sort_values("Date")
        plot_blind_forecast(
            pd.read_csv(paths_csv), prices, args.ticker, 21, reports / "act2_blind_forecast.png"
        )

    print("act 3")
    stats = plot_finding(args.data_dir, period, reports / "act3_finding.png")
    print(
        f"   returns lag1 {stats['ret_lag1']:+.3f}, squared lag1 {stats['sq_lag1']:+.3f}, "
        f"lag22 {stats['sq_lag22']:+.3f}, band {stats['band']:.3f}"
    )

    risk_path = reports / "risk_metrics.csv"
    quant_path = reports / "quantiles" / f"{args.ticker}.csv"
    if risk_path.exists() and quant_path.exists():
        risk = pd.read_csv(risk_path)
        plot_var_comparison(
            pd.read_csv(quant_path, parse_dates=["Date"]),
            risk,
            args.ticker,
            reports / "act3_var.png",
            var_alpha=float(risk["var_alpha"].iloc[0]),
        )
    else:
        print("   run scripts/evaluate_risk.py first")


if __name__ == "__main__":
    main()
