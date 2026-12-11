> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# NASDAQ-100: from a dashboard to a risk model

This began as a big-data course project: a Streamlit dashboard for NASDAQ-100 companies, running on Pandas or PySpark depending on how much data you request. Then I got curious and added two machine-learning experiments on top:

1. Can a neural network predict stock prices? Short answer: no—it does worse than simply guessing that the price will not move.
2. If the direction cannot be predicted, can the risk be? Yes—and a classic statistical model (GARCH) does it better than our neural network.

Built with Python 3.11, PySpark, Pandas, TensorFlow/Keras, arch, Streamlit.

## Screenshots

<p align="center">
  <img src="screenshots/insights.png" alt="Insights page: signals and correlation heatmap" width="900">
</p>
<p align="center"><em>Insights: moving average, Sharpe ratio, RSI and A/D line with plain-language Buy / Hold / Sell signals, plus a correlation heatmap.</em></p>

<p align="center">
  <img src="screenshots/market_risk_var.png" alt="Market risk page: Value-at-Risk backtest panels" width="900">
</p>
<p align="center"><em>Market risk: a daily 1&nbsp;% VaR backtest for historical simulation, GARCH(1,1)-t and the quantile GRU, with breaches flagged.</em></p>

<p align="center">
  <img src="screenshots/screener.png" alt="Screener page: sector ranking table" width="900">
</p>
<p align="center"><em>Screener: rank NASDAQ-100 sectors by average daily return and stability.</em></p>

## The app

| Page | What you can do |
|---|---|
| **Dashboard** | Statistics and data quality for any ticker |
| **Screener** | Choose one or more sectors and rank their companies by average daily return and stability |
| **Insights** | Moving average, Sharpe ratio, volume, A/D line and RSI, each explained in plain words with a ``Buy / Hold / Sell`` rule of thumb, plus a correlation heatmap of the selected stocks |
| **Price forecast** | Our GRU forecasts
the **random walk**, which just says "the price will stay where it is today". Both are tested on
the last 20 % of each stock's history, which the network never sees during training.

<p align="center">
  <img src="reports/act2_horizons.png" alt="Price GRU against the random walk at two horizons" width="900">
</p>

| | 1 week | 1 month |
|---|---|---|
| Average error (MAPE), GRU | 3.65 % | 6.44 % |
| Average error (MAPE), random walk | **2.87 %** | **5.34 %** |
| Stocks where the GRU wins | 0 / 10 | 0 / 10 |
| Correlation between predicted and real next-day return | about 0 (+0.005) | about 0 (-0.003) |

The GRU loses on every stock, at both horizons. The last row explains why: its predictions have
basically no link with what really happens.

MAPE alone is misleading. If you predict "tomorrow = today", your MAPE is just the average size of a daily move, so a "low" MAPE of 2 % means nothing unless
you compare it with the random walk.

To make it concrete, the **Price forecast** page cuts the test period into back-to-back months
and forecasts each month in one go from its first day, without looking at any real price in
between:

<p align="center">
  <img src="reports/act2_blind_forecast.png" alt="Blind monthly forecasts on AAPL" width="900">
</p>

On AAPL, over these 24 months, the GRU's error is 4.50 % against 3.59 % for the random walk. It
gets the direction of the month right 15 times out of 24, which sounds good, but it is very dependent of the stock and period chosen. I ran others test and the median was around 50%: the GRU is no better than a coin flip at guessing whether the price will go up or down.

### 3. You cannot predict the direction, but you can predict the size

<p align="center">
  <img src="reports/act3_finding.png" alt="Autocorrelation of returns and squared returns" width="860">
</p>

Autocorrelation measures whether today's move tells you anything about the move *k* days later.
For returns, it is close to zero: -0.06 at lag 1, and the bars stay mostly inside the 95 % noise
band (±0.039), so going up or down is basically noise. For squared returns, which only keep the
size of the move and not its sign, it is clearly positive: +0.19 at lag 1, still +0.04 a month
later, and 19 of the 30 lags are above the noise band. Big moves follow big moves, calm days
follow calm days: this is **volatility clustering**, and it is exactly what a risk model can use.

### 4. Value-at-Risk: the classic GARCH models win

The **1 % Value-at-Risk (VaR)** is the daily loss that should only be exceeded on 1 day out of
100, so 2 or 3 times a year. We compared these models:

- **Historical simulation**: takes the 1 % worst return of the last 500 days. No model, no training.
- **GARCH(1,1)-t** (Bollerslev, 1986): tomorrow's risk is a long-run level, plus part of
  yesterday's risk, plus part of yesterday's shock, with a fat-tailed Student-t distribution.
  It only has 5 parameters: the mean, three for the variance and the degrees of freedom.
- **GJR-GARCH-t**: the same, except a fall raises tomorrow's risk more than a rise of the same
  size. It only runs in the benchmark script, not in the app.
- **Quantile GRU**: a neural network (about 27,000 parameters) that reads the last 60 days of
  16 risk indicators and directly outputs 13 quantiles of tomorrow's return. It is trained with
  the pinball loss, and its quantiles cannot cross by construction.

How they are tested: every day, each model forecasts the next day's VaR using only the data up to
today, over 730 trading days (October 2023 to September 2026) that none of them was trained on.
GARCH re-estimates its parameters every 25 days with all the data so far. The GRU is trained once
on the data before October 2023 and then frozen, although it still reads the real last 60 days as
input. Then we count the **breaches**, the days that lost more than the VaR. At 1 %, about 7
breaches are expected over 730 days.

<p align="center">
  <img src="reports/act3_var.png" alt="The three VaR models against realised returns" width="900">
</p>

| Model | Breach rate (target 1 %) | Kupiec test passed | Basel green zone | Pinball loss |
|---|---|---|---|---|
| Historical simulation | 1.25 % | 10 / 10 | 9 / 10 | 0.3140 |
| GARCH(1,1)-t | 1.19 % | 10 / 10 | 9 / 10 | 0.3086 |
| **GJR-GARCH-t** | **1.14 %** | **10 / 10** | **10 / 10** | **0.3078** |
| Quantile GRU | 1.51 % | 7 / 10 | 6 / 10 | 0.3175 |

The Kupiec test checks whether the breach rate is statistically compatible with 1 %. The Basel
green zone is the traffic light regulators use on the number of breaches. The pinball loss scores
all the predicted quantiles at once, and lower is better.

The two GARCH models come out on top: closest to the 1 % target and the lowest pinball losses,
with GJR-GARCH in the green zone on all 10 stocks. The GRU breaches too often (1.51 %), passes
the Kupiec test on only 7 stocks and stays green on 6 of them. Every model breaches a bit more than 1 %, partly because of the April 2025
sell-off, which you can see as a cluster of crosses on the AAPL chart. So a model with 5
parameters beats a network with 27,000: the important step was not the model, it was choosing to
predict the risk instead of the price. The numbers per stock are in
[`reports/risk_metrics.csv`](reports/risk_metrics.csv).

## Run it locally

You need **Python 3.11** (PySpark 3.5 does not support 3.13), **Java 17** for Spark
(`java -version` must work), and an internet connection for the Yahoo Finance prices.

```bash
git clone https://github.com/thomhasito/nasdaq-risk.git
cd nasdaq-risk
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run application.py
```

The app opens at <http://localhost:8501>. The first time you open **Price forecast** or
**Market risk** for a ticker, a network is trained (about a minute), then saved in `models/`
and reused.

Checks:

```bash
pytest -q        # tests
ruff check .     # lint
ruff format .    # formatting
```

To reproduce the results and figures above (about half an hour on a laptop CPU):

```bash
python scripts/evaluate_price_gru.py --horizon 5
python scripts/evaluate_price_gru.py --horizon 21
python scripts/evaluate_risk.py
python scripts/plot_report.py
```

The scripts run on every price file in `data/prices/`. To use newer data, refresh the files
first, then run the four commands above again:

```bash
python scripts/fetch_prices.py                 # refresh data/prices/, created with the 10 tickers if missing
python scripts/fetch_prices.py NFLX            # add a ticker to the benchmark
python scripts/fetch_prices.py --missing-only  # only download tickers that have no file yet
```

Each refresh downloads the last 10 years again (`--range` to change it) instead of adding the new
days at the end, because Yahoo revises past prices after a stock split. Today's session is left
out until the New York close. `python data/maj_nasdaq.py` updates the list of NASDAQ-100
companies.

## Project layout

```
application.py            Streamlit entry point and page routing
app/                      The five pages, and globals.py (shared loading and widgets)
NasdaqDF.py               Yahoo downloads, engine choice (Pandas or Spark), merge
DataFrameOperations.py    Indicators with the same API on Pandas and Spark
Session.py                Shared SparkSession and logger
ml/
  price_gru.py            GRU price forecaster (result 2)
  features.py             Risk indicators and autocorrelation (result 3)
  quantile_gru.py         Quantile GRU VaR model (result 4)
  baselines.py            Historical simulation, GARCH-t, GJR-GARCH-t
  backtest.py             Kupiec, Christoffersen, Basel traffic light, pinball, Expected Shortfall
scripts/                  fetch_prices, evaluate_price_gru, evaluate_risk, plot_report
data/                     companies.csv, its update script, and the price files
reports/                  Benchmark CSVs and the figures above
tests/                    pytest suite
```

## Limitations and next steps

- One stock at a time. A portfolio VaR would need the links between stocks, and correlations
  go up exactly during the crashes where diversification should help.
- Daily data only. Intraday prices would measure volatility much more precisely.
- Survivorship bias: `data/companies.csv` holds today's NASDAQ-100, not the companies that were
  in the index ten years ago.
- The ``Buy / Hold / Sell`` signals on the Insights page are textbook rules of thumb, not a tested
  trading strategy.
- The GRU is trained once while GARCH keeps updating. Retraining it regularly, or training one
  network on all the stocks together to give it more data, would make the comparison fairer.

Made by **Thomas Balsalobre**. Market data: Yahoo Finance. List of companies: Wikipedia. For learning purposes only, this is not investment advice.


---

**📡 free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
