"""Unit tests for the backtesting engine and the metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest.engine import (
    buy_and_hold_return_pct,
    max_drawdown_pct,
    run_backtest,
    total_return_pct,
    win_rate_pct,
)


def make_prices(opens, closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Open": opens, "Close": closes}, index=dates, dtype=float)


def make_position(values, prices):
    return pd.Series(values, index=prices.index)


def test_no_signal_means_no_trades_and_flat_equity():
    prices = make_prices([10, 11, 12], [10, 11, 12])
    result = run_backtest(prices, make_position([0, 0, 0], prices), initial_cash=1000)
    assert result.trades == []
    assert result.equity.tolist() == [1000, 1000, 1000]


def test_trade_is_executed_on_next_day_open():
    prices = make_prices(opens=[10, 20, 30], closes=[15, 25, 35])
    # Signal on day 0 -> buy on day 1 at the OPEN price (20), not at day 0
    result = run_backtest(prices, make_position([1, 1, 1], prices), fee_pct=0)
    trade = result.trades[0]
    assert trade.entry_date == prices.index[1]
    assert trade.entry_price == 20


def test_buy_and_sell_without_fees_by_hand():
    prices = make_prices(opens=[10, 10, 20, 20], closes=[10, 10, 20, 20])
    # buy signal day 0 -> buy day 1 at 10; sell signal day 1 -> sell day 2 at 20
    result = run_backtest(prices, make_position([1, 0, 0, 0], prices), initial_cash=1000, fee_pct=0)
    assert len(result.trades) == 1
    assert result.trades[0].return_pct == pytest.approx(100)
    assert result.equity.iloc[-1] == pytest.approx(2000)


def test_fees_reduce_the_result():
    prices = make_prices(opens=[10, 10, 20, 20], closes=[10, 10, 20, 20])
    position = make_position([1, 0, 0, 0], prices)
    free = run_backtest(prices, position, fee_pct=0).equity.iloc[-1]
    with_fee = run_backtest(prices, position, fee_pct=0.1).equity.iloc[-1]
    assert with_fee < free


def test_open_trade_at_the_end_stays_open():
    prices = make_prices([10, 11, 12], [10, 11, 12])
    result = run_backtest(prices, make_position([1, 1, 1], prices))
    assert result.trades[0].is_open
    assert math.isnan(result.trades[0].return_pct)


def test_backtest_does_not_use_future_data():
    """Changing a future price must not change past account values."""
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 1, 100))
    prices = make_prices(close, close)
    position = make_position((np.arange(100) // 10) % 2, prices)  # in/out every 10 days

    original = run_backtest(prices, position).equity

    changed = prices.copy()
    changed.iloc[60] *= 2
    new = run_backtest(changed, position).equity

    pd.testing.assert_series_equal(original.iloc[:60], new.iloc[:60])


# ---------- Metrics ----------

def test_max_drawdown_by_hand():
    equity = pd.Series([100, 120, 90, 130])
    # biggest fall: from 120 to 90 = -25 %
    assert max_drawdown_pct(equity) == pytest.approx(-25)


def test_max_drawdown_is_zero_when_only_rising():
    assert max_drawdown_pct(pd.Series([1, 2, 3, 4])) == 0


def test_total_return():
    assert total_return_pct(pd.Series([100, 150])) == pytest.approx(50)


def test_buy_and_hold_return():
    prices = make_prices([10, 15], [10, 15])
    assert buy_and_hold_return_pct(prices) == pytest.approx(50)


def test_win_rate_counts_only_closed_trades():
    prices = make_prices(
        opens=[10, 10, 20, 20, 15, 10, 10],
        closes=[10, 10, 20, 20, 15, 10, 10],
    )
    # trade 1: buy 10, sell 20 (win); trade 2: buy 15, sell 10 (loss); trade 3 stays open
    position = make_position([1, 0, 0, 1, 0, 1, 1], prices)
    result = run_backtest(prices, position, fee_pct=0)
    assert len(result.trades) == 3
    assert win_rate_pct(result.trades) == pytest.approx(50)
