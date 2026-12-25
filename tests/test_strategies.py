"""Unit tests for the trading strategies."""

import numpy as np
import pandas as pd

from indicators.indicators import add_all_indicators
from strategies.strategies import (
    STRATEGIES,
    bollinger_breakout,
    ma_crossover,
    rsi_mean_reversion,
)


def make_table(**columns):
    """Helper: build a small table with dates from lists of numbers."""
    length = len(next(iter(columns.values())))
    dates = pd.date_range("2024-01-01", periods=length, freq="D")
    return pd.DataFrame(columns, index=dates, dtype=float)


def test_ma_crossover_owns_only_when_fast_is_above_slow():
    table = make_table(SMA_20=[1, 3, 3, 1], SMA_50=[2, 2, 2, 2])
    assert ma_crossover(table).tolist() == [0, 1, 1, 0]


def test_ma_crossover_stays_out_when_averages_are_missing():
    table = make_table(SMA_20=[np.nan, 3], SMA_50=[np.nan, np.nan])
    assert ma_crossover(table).tolist() == [0, 0]


def test_rsi_buys_below_30_and_sells_above_70():
    # RSI:        50  25  40  60  75  50
    # position:    0   1   1   1   0   0   (keeps holding between 30 and 70)
    table = make_table(RSI_14=[50, 25, 40, 60, 75, 50])
    assert rsi_mean_reversion(table).tolist() == [0, 1, 1, 1, 0, 0]


def test_bollinger_buys_above_upper_and_sells_below_middle():
    table = make_table(
        Close=[100, 111, 106, 99],
        BB_upper=[110, 110, 110, 110],
        BB_middle=[100, 100, 100, 100],
    )
    # 111 > upper -> buy, 106 is between -> keep, 99 < middle -> sell
    assert bollinger_breakout(table).tolist() == [0, 1, 1, 0]


def test_all_strategies_return_only_0_or_1():
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 1, 300))
    table = add_all_indicators(make_table(Close=close))

    for name, strategy in STRATEGIES.items():
        position = strategy(table)
        assert len(position) == len(table), name
        assert set(position.unique()) <= {0, 1}, name
