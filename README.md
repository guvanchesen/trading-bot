# Automated Trading Bot with Backtesting

Course project for **IT Project: Advanced Concepts of Algorithmics and Software Development** (VIZJA University, Warsaw).
Topic 2 – Automated Trading Bot. Individual project by Guvanch.

> ⚠️ For educational purposes only. This project uses simulated trading and is not financial advice. No real money is used.

## About the project

This bot tests trading strategies on historical market data (backtesting) and runs them in simulated trading (paper trading).
It calculates technical indicators, generates buy and sell signals, applies risk rules, and measures the results with clear metrics.

## Planned features

- Download historical price data (yfinance) and store it in a database
- Technical indicators: SMA, EMA, RSI, Bollinger Bands
- Strategies: moving-average crossover, RSI mean-reversion, Bollinger breakout
- Backtesting engine without look-ahead bias
- Risk management: stop-loss, take-profit, position sizing
- Metrics: total return, maximum drawdown, Sharpe ratio, win rate
- Web dashboard with price charts and buy/sell markers

## Technologies

Python, pandas, NumPy, yfinance, FastAPI, React, Chart.js, MongoDB, pytest, Docker, GitHub Actions

## Project structure (planned)

```
trading-bot/
├── data/          # data download and storage
├── indicators/    # SMA, EMA, RSI, Bollinger Bands
├── strategies/    # buy/sell rules
├── backtest/      # backtesting engine
├── risk/          # stop-loss, position sizing
├── api/           # FastAPI backend
├── frontend/      # React dashboard
└── tests/         # pytest tests
```

## Status

| Milestone | Description | Status |
|---|---|---|
| M1 | Project proposal and repository setup | Done |
| M2 | Data loader and indicators | Done |
| M3 | Strategies and backtesting engine | Planned |
| M4 | Risk management and metrics | Planned |
| M5 | API and dashboard | Planned |
| M6 | Testing, Docker, CI/CD, final report | Planned |

## How to run

Requires Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the libraries
pip install -r requirements.txt

# 3. Run the tests
pytest

# 4. Download prices, calculate indicators and save a chart
python main.py                   # AAPL, last 5 years
python main.py --ticker BTC-USD  # Bitcoin
```

The chart is saved in `output/`, and downloaded prices are cached in `data/raw/`.

## Indicators (Milestone 2)

| Indicator | Function | Algorithm | Time |
|---|---|---|---|
| Simple Moving Average | `sma()` | Sliding window with a running total | O(n) |
| Exponential Moving Average | `ema()` | One pass, starts from the SMA | O(n) |
| Relative Strength Index | `rsi()` | Wilder's smoothing of gains and losses | O(n) |
| Bollinger Bands | `bollinger_bands()` | Sliding window with running sum and sum of squares | O(n) |

The tests check the results against pandas, against small examples calculated by hand, and that no indicator uses future data (no look-ahead bias).
