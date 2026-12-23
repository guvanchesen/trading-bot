"""
Data loader: downloads historical daily prices and saves them as CSV files.

The first time we ask for a ticker, we download it from Yahoo Finance.
After that, we read the saved CSV file (cache), so we do not download again.
"""

from pathlib import Path

import pandas as pd

# Folder where downloaded price files are saved: data/raw/
RAW_DATA_DIR = Path(__file__).parent / "raw"

# The columns we keep from the downloaded data
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download_prices(ticker: str, years: int = 5) -> pd.DataFrame:
    """
    Download daily prices for one ticker (for example "AAPL" or "BTC-USD")
    from Yahoo Finance and return them as a DataFrame.
    """
    # We import yfinance here, so the rest of the project (and the tests)
    # still work on a computer where yfinance is not installed.
    import yfinance as yf

    history = yf.Ticker(ticker).history(period=f"{years}y", interval="1d")

    if history.empty:
        raise ValueError(f"No data found for ticker '{ticker}'.")

    prices = history[PRICE_COLUMNS].copy()

    # Yahoo returns dates with a time zone. We remove it to keep dates simple.
    prices.index = prices.index.tz_localize(None).normalize()
    prices.index.name = "Date"
    return prices


def save_prices(prices: pd.DataFrame, ticker: str) -> Path:
    """Save prices to data/raw/<TICKER>.csv and return the file path."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = RAW_DATA_DIR / f"{ticker.upper()}.csv"
    prices.to_csv(file_path)
    return file_path


def load_prices_from_csv(file_path) -> pd.DataFrame:
    """Read a price CSV file (with a 'Date' column) into a DataFrame."""
    prices = pd.read_csv(file_path, index_col="Date", parse_dates=True)
    missing = [col for col in PRICE_COLUMNS if col not in prices.columns]
    if missing:
        raise ValueError(f"CSV file is missing columns: {missing}")
    return prices.sort_index()


def load_prices(ticker: str, years: int = 5, refresh: bool = False) -> pd.DataFrame:
    """
    Main function to get prices.

    - If the CSV file already exists and refresh is False: read it from disk.
    - Otherwise: download from Yahoo Finance and save it.
    """
    file_path = RAW_DATA_DIR / f"{ticker.upper()}.csv"

    if file_path.exists() and not refresh:
        print(f"Loading cached data from {file_path}")
        return load_prices_from_csv(file_path)

    print(f"Downloading {years} years of data for {ticker} ...")
    prices = download_prices(ticker, years)
    saved_path = save_prices(prices, ticker)
    print(f"Saved {len(prices)} rows to {saved_path}")
    return prices
