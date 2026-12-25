"""
Trading strategies.

Every strategy reads a price table that already has the indicator columns
(made by add_all_indicators) and returns a "position" Series:
    1 = we want to own the asset
    0 = we want to be out of the market (hold cash)

The strategies only decide WHAT we want. The backtesting engine decides
WHEN the trade happens (on the next day), so no strategy can use future data.

All strategies run in O(n) time.
"""

import pandas as pd


def ma_crossover(table: pd.DataFrame, fast: str = "SMA_20", slow: str = "SMA_50") -> pd.Series:
    """
    Moving-average crossover (trend following).

    Rule: own the asset while the fast average is above the slow average.
    - fast crosses ABOVE slow -> buy
    - fast crosses BELOW slow -> sell
    """
    position = (table[fast] > table[slow]).astype(int)

    # Before both averages exist (first 50 days) we stay out of the market
    position[table[fast].isna() | table[slow].isna()] = 0
    return position.rename("position")


def rsi_mean_reversion(
    table: pd.DataFrame, column: str = "RSI_14", buy_below: float = 30, sell_above: float = 70
) -> pd.Series:
    """
    RSI mean reversion (buy low, sell high).

    Rule:
    - RSI drops below 30 (oversold)   -> buy
    - RSI rises above 70 (overbought) -> sell
    - in between: keep what we have

    "Keep what we have" means the strategy must remember its last decision,
    so we go through the days one by one with a simple loop.
    """
    positions = []
    holding = 0

    for value in table[column]:
        if pd.isna(value):
            holding = 0
        elif value < buy_below:
            holding = 1
        elif value > sell_above:
            holding = 0
        # otherwise: no change
        positions.append(holding)

    return pd.Series(positions, index=table.index, name="position")


def bollinger_breakout(table: pd.DataFrame) -> pd.Series:
    """
    Bollinger breakout (follow strong moves).

    Rule:
    - Close goes ABOVE the upper band -> buy (strong upward move)
    - Close falls BELOW the middle band -> sell (the move is over)
    - in between: keep what we have
    """
    positions = []
    holding = 0

    for close, upper, middle in zip(table["Close"], table["BB_upper"], table["BB_middle"]):
        if pd.isna(upper):
            holding = 0
        elif close > upper:
            holding = 1
        elif close < middle:
            holding = 0
        positions.append(holding)

    return pd.Series(positions, index=table.index, name="position")


# All strategies by name, so main.py and the tests can loop over them
STRATEGIES = {
    "ma_crossover": ma_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "bollinger_breakout": bollinger_breakout,
}
