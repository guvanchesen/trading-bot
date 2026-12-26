import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to a file, no window needed
import matplotlib.pyplot as plt

import pandas as pd

from backtest.engine import (
    RiskRules,
    buy_and_hold,
    max_drawdown_pct,
    run_backtest,
    sharpe_ratio,
    summarize,
    total_return_pct,
)
from data.loader import load_prices, load_prices_from_csv
from indicators.indicators import add_all_indicators
from optimize.optimizer import train_test_optimize, walk_forward
from strategies.strategies import STRATEGIES

OUTPUT_DIR = Path(__file__).parent / "output"


def save_chart(table, ticker: str) -> Path:
    """Draw price + moving averages + Bollinger Bands, and RSI below it."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    last_year = table.iloc[-252:]  # about 252 trading days in one year

    fig, (ax_price, ax_rsi) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    # Top chart: price, moving averages and Bollinger Bands
    ax_price.plot(last_year.index, last_year["Close"], label="Close", color="black", linewidth=1.2)
    ax_price.plot(last_year.index, last_year["SMA_20"], label="SMA 20", linewidth=1)
    ax_price.plot(last_year.index, last_year["SMA_50"], label="SMA 50", linewidth=1)
    ax_price.fill_between(
        last_year.index, last_year["BB_lower"], last_year["BB_upper"],
        color="gray", alpha=0.15, label="Bollinger Bands (20, 2)",
    )
    ax_price.set_title(f"{ticker}: price and indicators (last year)")
    ax_price.set_ylabel("Price")
    ax_price.legend(loc="upper left")
    ax_price.grid(alpha=0.3)

    # Bottom chart: RSI with the 30 and 70 lines
    ax_rsi.plot(last_year.index, last_year["RSI_14"], color="purple", linewidth=1)
    ax_rsi.axhline(70, color="red", linestyle="--", linewidth=0.8)
    ax_rsi.axhline(30, color="green", linestyle="--", linewidth=0.8)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI 14")
    ax_rsi.grid(alpha=0.3)

    fig.tight_layout()
    file_path = OUTPUT_DIR / f"{ticker.upper()}_indicators.png"
    fig.savefig(file_path, dpi=120)
    plt.close(fig)
    return file_path


def save_backtest_chart(table, results: dict, strategy_name: str, ticker: str) -> Path:
    """
    Top: price with the buy (green ^) and sell (red v) points of one strategy.
    Bottom: account value of every strategy compared with buy-and-hold.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, (ax_price, ax_equity) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1]}
    )

    # Top chart: price + buy/sell markers
    trades = results[strategy_name].trades
    ax_price.plot(table.index, table["Close"], color="black", linewidth=1, label="Close")
    ax_price.scatter(
        [t.entry_date for t in trades], [t.entry_price for t in trades],
        marker="^", color="green", s=60, label="Buy", zorder=3,
    )
    closed = [t for t in trades if not t.is_open]
    ax_price.scatter(
        [t.exit_date for t in closed], [t.exit_price for t in closed],
        marker="v", color="red", s=60, label="Sell", zorder=3,
    )
    ax_price.set_title(f"{ticker}: trades of {strategy_name}")
    ax_price.set_ylabel("Price")
    ax_price.legend(loc="upper left")
    ax_price.grid(alpha=0.3)

    # Bottom chart: account value of every strategy
    first_equity = next(iter(results.values())).equity
    buy_and_hold = table["Close"] / table["Close"].iloc[0] * first_equity.iloc[0]
    ax_equity.plot(table.index, buy_and_hold, color="gray", linestyle="--", label="Buy and hold")
    for name, result in results.items():
        ax_equity.plot(result.equity.index, result.equity, linewidth=1.2, label=name)
    ax_equity.set_title("Account value (starting with 10,000)")
    ax_equity.set_ylabel("Value")
    ax_equity.legend(loc="upper left")
    ax_equity.grid(alpha=0.3)

    fig.tight_layout()
    file_path = OUTPUT_DIR / f"{ticker.upper()}_backtest.png"
    fig.savefig(file_path, dpi=120)
    plt.close(fig)
    return file_path


def run_all_strategies(table, fee_pct: float, risk: RiskRules) -> dict:
    """Run every strategy through the backtesting engine. Returns {name: result}."""
    results = {}
    for name, strategy in STRATEGIES.items():
        position = strategy(table)
        results[name] = run_backtest(table, position, fee_pct=fee_pct, risk=risk)
    return results


def run_optimization(table, fee_pct: float, risk: RiskRules) -> None:
    """Grid search with train/test split, then the walk-forward test."""
    print("\n=== Optimization: best settings on the first 70 %, checked on the last 30 % ===")
    rows = [train_test_optimize(table, name, fee_pct=fee_pct, risk=risk) for name in STRATEGIES]
    print(pd.DataFrame(rows).set_index("Strategy").to_string())

    print("\n=== Walk-forward test: optimize on 2 years, trade the next 6 months, repeat ===")
    summary = []
    for name in STRATEGIES:
        result = walk_forward(table, name, fee_pct=fee_pct, risk=risk)
        summary.append({
            "Strategy": name,
            "Return %": round(total_return_pct(result.equity), 2),
            "Max drawdown %": round(max_drawdown_pct(result.equity), 2),
            "Sharpe": round(sharpe_ratio(result.equity), 2),
            "Windows": len(result.windows),
        })

    # Buy and hold over exactly the same days, for a fair comparison
    same_days = table.loc[result.equity.index]
    benchmark = buy_and_hold(same_days, fee_pct=fee_pct).equity
    summary.append({
        "Strategy": "buy_and_hold",
        "Return %": round(total_return_pct(benchmark), 2),
        "Max drawdown %": round(max_drawdown_pct(benchmark), 2),
        "Sharpe": round(sharpe_ratio(benchmark), 2),
        "Windows": "-",
    })
    first_day, last_day = result.equity.index[0].date(), result.equity.index[-1].date()
    print(f"Traded period: {first_day} to {last_day}")
    print(pd.DataFrame(summary).set_index("Strategy").to_string())


def main():
    parser = argparse.ArgumentParser(description="Download prices and calculate indicators.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol, e.g. AAPL or BTC-USD")
    parser.add_argument("--years", type=int, default=5, help="How many years of data")
    parser.add_argument("--refresh", action="store_true", help="Download again even if cached")
    parser.add_argument("--csv", help="Use this CSV file instead of downloading")
    parser.add_argument(
        "--strategy", default="ma_crossover", choices=list(STRATEGIES),
        help="Strategy whose buy/sell points are drawn on the chart",
    )
    parser.add_argument("--fee", type=float, default=0.1, help="Trading fee in percent")
    parser.add_argument("--position-size", type=float, default=100, help="Percent of the account per trade")
    parser.add_argument("--stop-loss", type=float, help="Sell after this percent loss, e.g. 8")
    parser.add_argument("--take-profit", type=float, help="Sell after this percent gain, e.g. 20")
    parser.add_argument("--optimize", action="store_true", help="Run grid search and walk-forward test")
    args = parser.parse_args()

    risk = RiskRules(
        position_size_pct=args.position_size,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
    )

    # 1. Get the prices
    if args.csv:
        prices = load_prices_from_csv(args.csv)
        ticker = Path(args.csv).stem
    else:
        prices = load_prices(args.ticker, args.years, args.refresh)
        ticker = args.ticker

    print(f"\n{len(prices)} days of data, from {prices.index[0].date()} to {prices.index[-1].date()}")

    # 2. Calculate the indicators
    table = add_all_indicators(prices)

    # 3. Show the last 5 days
    columns = ["Close", "SMA_20", "SMA_50", "EMA_20", "RSI_14", "BB_lower", "BB_upper"]
    print("\nLast 5 days:")
    print(table[columns].tail().round(2).to_string())

    # 4. Save the chart
    chart_path = save_chart(table, ticker)
    print(f"\nChart saved to {chart_path}")

    # 5. Backtest every strategy and compare with buy-and-hold
    results = run_all_strategies(table, args.fee, risk)
    rows = [summarize(name, result) for name, result in results.items()]
    rows.append(summarize("buy_and_hold", buy_and_hold(table, fee_pct=args.fee)))
    comparison = pd.DataFrame(rows).set_index("Strategy")

    rules = f"position size {risk.position_size_pct:g}%"
    if risk.stop_loss_pct is not None:
        rules += f", stop-loss {risk.stop_loss_pct:g}%"
    if risk.take_profit_pct is not None:
        rules += f", take-profit {risk.take_profit_pct:g}%"
    print(f"\nBacktest results (start 10,000, fee {args.fee}% per trade, {rules}):")
    print(comparison.to_string())

    # 6. Save the backtest chart
    backtest_path = save_backtest_chart(table, results, args.strategy, ticker)
    print(f"Backtest chart saved to {backtest_path}")

    # 7. Optional: parameter optimization
    if args.optimize:
        run_optimization(table, args.fee, risk)


if __name__ == "__main__":
    main()
