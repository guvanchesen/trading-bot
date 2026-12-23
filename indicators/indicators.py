import math

import pandas as pd


def sma(prices: pd.Series, window: int) -> pd.Series:
    if window < 1:
        raise ValueError("window must be at least 1")

    values = prices.to_list()
    result = [math.nan] * len(values)
    running_total = 0.0

    for i, price in enumerate(values):
        running_total += price  # new price enters the window

        if i >= window:
            running_total -= values[i - window]  # oldest price leaves

        if i >= window - 1:  # the window is full
            result[i] = running_total / window

    return pd.Series(result, index=prices.index, name=f"SMA_{window}")


def ema(prices: pd.Series, window: int) -> pd.Series:
    if window < 1:
        raise ValueError("window must be at least 1")

    values = prices.to_list()
    result = [math.nan] * len(values)
    if len(values) < window:
        return pd.Series(result, index=prices.index, name=f"EMA_{window}")

    k = 2 / (window + 1)

    # Starting value: simple average of the first `window` prices
    previous_ema = sum(values[:window]) / window
    result[window - 1] = previous_ema

    for i in range(window, len(values)):
        previous_ema = values[i] * k + previous_ema * (1 - k)
        result[i] = previous_ema

    return pd.Series(result, index=prices.index, name=f"EMA_{window}")


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    if window < 1:
        raise ValueError("window must be at least 1")

    values = prices.to_list()
    result = [math.nan] * len(values)
    if len(values) <= window:
        return pd.Series(result, index=prices.index, name=f"RSI_{window}")

    def to_rsi(avg_gain: float, avg_loss: float) -> float:
        if avg_loss == 0 and avg_gain == 0:
            return 50.0  # price did not move at all
        if avg_loss == 0:
            return 100.0  # only gains
        rs = avg_gain / avg_loss
        return 100 - 100 / (1 + rs)

    # Steps 1 and 2 for the first `window` changes
    gains, losses = 0.0, 0.0
    for i in range(1, window + 1):
        change = values[i] - values[i - 1]
        gains += max(change, 0)
        losses += max(-change, 0)

    avg_gain = gains / window
    avg_loss = losses / window
    result[window] = to_rsi(avg_gain, avg_loss)

    # Step 3: Wilder's smoothing for the rest of the days
    for i in range(window + 1, len(values)):
        change = values[i] - values[i - 1]
        gain = max(change, 0)
        loss = max(-change, 0)
        avg_gain = (avg_gain * (window - 1) + gain) / window
        avg_loss = (avg_loss * (window - 1) + loss) / window
        result[i] = to_rsi(avg_gain, avg_loss)

    return pd.Series(result, index=prices.index, name=f"RSI_{window}")


def bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    if window < 1:
        raise ValueError("window must be at least 1")

    values = prices.to_list()
    middle = [math.nan] * len(values)
    upper = [math.nan] * len(values)
    lower = [math.nan] * len(values)

    running_sum = 0.0
    running_sum_sq = 0.0

    for i, price in enumerate(values):
        running_sum += price
        running_sum_sq += price * price

        if i >= window:
            old_price = values[i - window]
            running_sum -= old_price
            running_sum_sq -= old_price * old_price

        if i >= window - 1:
            mean = running_sum / window
            # max(..., 0) protects against tiny negative numbers
            # caused by floating-point rounding
            variance = max(running_sum_sq / window - mean * mean, 0.0)
            std = math.sqrt(variance)

            middle[i] = mean
            upper[i] = mean + num_std * std
            lower[i] = mean - num_std * std

    return pd.DataFrame(
        {"BB_middle": middle, "BB_upper": upper, "BB_lower": lower},
        index=prices.index,
    )


def add_all_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    table = prices.copy()
    close = table["Close"]

    table["SMA_20"] = sma(close, 20)
    table["SMA_50"] = sma(close, 50)
    table["EMA_20"] = ema(close, 20)
    table["RSI_14"] = rsi(close, 14)

    bands = bollinger_bands(close, window=20, num_std=2.0)
    table = table.join(bands)

    return table
