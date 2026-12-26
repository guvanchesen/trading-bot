"""Unit tests for risk management and the Sharpe ratio."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest.engine import RiskRules, buy_and_hold, run_backtest, sharpe_ratio


def make_prices(values):
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"Open": values, "Close": values}, index=dates, dtype=float)


def always_in(prices):
    return pd.Series(1, index=prices.index)


def test_stop_loss_sells_next_day_after_the_fall():
    # buy at 100 on day 1; day 2 close 85 is -15 % -> sell on day 3 open (80)
    prices = make_prices([100, 100, 85, 80, 90])
    risk = RiskRules(stop_loss_pct=10)
    result = run_backtest(prices, always_in(prices), fee_pct=0, risk=risk)

    trade = result.trades[0]
    assert trade.exit_reason == "stop_loss"
    assert trade.exit_date == prices.index[3]
    assert trade.exit_price == 80


def test_take_profit_sells_after_the_rise():
    prices = make_prices([100, 100, 125, 130, 140])
    risk = RiskRules(take_profit_pct=20)
    result = run_backtest(prices, always_in(prices), fee_pct=0, risk=risk)

    trade = result.trades[0]
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == 130


def test_no_new_buy_after_stop_until_strategy_says_sell():
    # strategy keeps saying 1, so after the stop-loss there must be no new trade
    prices = make_prices([100, 100, 80, 80, 90, 100])
    result = run_backtest(prices, always_in(prices), fee_pct=0, risk=RiskRules(stop_loss_pct=10))
    assert len(result.trades) == 1


def test_buys_again_after_strategy_resets():
    prices = make_prices([100, 100, 80, 80, 80, 90, 90])
    position = pd.Series([1, 1, 1, 0, 1, 1, 1], index=prices.index)
    result = run_backtest(prices, position, fee_pct=0, risk=RiskRules(stop_loss_pct=10))
    assert len(result.trades) == 2


def test_position_size_keeps_the_rest_in_cash():
    # invest 50 % of 1000; price doubles -> 500 cash + 1000 in shares = 1500
    prices = make_prices([10, 10, 20])
    result = run_backtest(prices, always_in(prices), initial_cash=1000, fee_pct=0,
                          risk=RiskRules(position_size_pct=50))
    assert result.equity.iloc[-1] == pytest.approx(1500)


def test_without_risk_rules_result_is_unchanged():
    rng = np.random.default_rng(5)
    values = 100 + np.cumsum(rng.normal(0, 1, 200))
    prices = make_prices(values)
    position = pd.Series((np.arange(200) // 15) % 2, index=prices.index)
    plain = run_backtest(prices, position).equity
    with_default_rules = run_backtest(prices, position, risk=RiskRules()).equity
    pd.testing.assert_series_equal(plain, with_default_rules)


# ---------- Sharpe ratio ----------

def test_sharpe_by_hand():
    # daily returns: +10 %, -5 %  ->  mean 0.025, sample std 0.10607
    equity = pd.Series([100, 110, 104.5])
    expected = 0.025 / np.std([0.10, -0.05], ddof=1) * math.sqrt(252)
    assert sharpe_ratio(equity) == pytest.approx(expected)


def test_sharpe_is_zero_for_flat_account():
    assert sharpe_ratio(pd.Series([100, 100, 100, 100])) == 0


def test_sharpe_is_negative_when_losing():
    assert sharpe_ratio(pd.Series([100, 95, 96, 90, 88])) < 0


def test_buy_and_hold_owns_from_day_one_to_the_end():
    prices = make_prices([10, 10, 20])
    result = buy_and_hold(prices, initial_cash=1000, fee_pct=0)
    assert result.equity.iloc[-1] == pytest.approx(2000)
    assert result.trades[0].is_open
