import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to a file, no window needed
import matplotlib.pyplot as plt

from data.loader import load_prices, load_prices_from_csv
from indicators.indicators import add_all_indicators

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


def main():
    parser = argparse.ArgumentParser(description="Download prices and calculate indicators.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol, e.g. AAPL or BTC-USD")
    parser.add_argument("--years", type=int, default=5, help="How many years of data")
    parser.add_argument("--refresh", action="store_true", help="Download again even if cached")
    parser.add_argument("--csv", help="Use this CSV file instead of downloading")
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
