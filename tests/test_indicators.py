"""
Unit tests for the indicators.

Run all tests from the project folder with:
    pytest
"""

import math

import numpy as np
import pandas as pd
import pytest

from indicators.indicators import add_all_indicators, bollinger_bands, ema, rsi, sma


def make_prices(values):
    """Helper: turn a list of numbers into a price Series with dates."""
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=dates, dtype=float)


@pytest.fixture
def random_prices():
    """300 days of random-walk prices, the same every time (seed=42)."""
    rng = np.random.default_rng(42)
    values = 100 + np.cumsum(rng.normal(0, 1, 300))
    return make_prices(values)


# ---------- SMA ----------

def test_sma_small_example_by_hand():
    prices = make_prices([1, 2, 3, 4, 5])
    result = sma(prices, 3)
    # First two values: not enough data yet
    assert math.isnan(result.iloc[0])
    assert math.isnan(result.iloc[1])
    # (1+2+3)/3 = 2, (2+3+4)/3 = 3, (3+4+5)/3 = 4
    assert result.iloc[2:].tolist() == [2.0, 3.0, 4.0]


def test_sma_matches_pandas(random_prices):
    expected = random_prices.rolling(20).mean()
    result = sma(random_prices, 20)
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_sma_rejects_bad_window():
    with pytest.raises(ValueError):
        sma(make_prices([1, 2, 3]), 0)


# ---------- EMA ----------

def test_ema_small_example_by_hand():
    prices = make_prices([2, 4, 6, 8])
    result = ema(prices, 3)
    # Start value: SMA of first 3 = (2+4+6)/3 = 4
    # k = 2 / (3+1) = 0.5  ->  next = 8*0.5 + 4*0.5 = 6
    assert math.isnan(result.iloc[1])
    assert result.iloc[2] == pytest.approx(4.0)
    assert result.iloc[3] == pytest.approx(6.0)


def test_ema_of_constant_price_is_constant():
    result = ema(make_prices([10] * 30), 5)
    assert result.dropna().eq(10).all()


# ---------- RSI ----------

def test_rsi_is_always_between_0_and_100(random_prices):
    values = rsi(random_prices, 14).dropna()
    assert len(values) > 0
    assert values.between(0, 100).all()


def test_rsi_only_rising_prices_is_100():
    result = rsi(make_prices(range(1, 31)), 14)
    assert result.dropna().eq(100).all()


def test_rsi_only_falling_prices_is_0():
    result = rsi(make_prices(range(30, 0, -1)), 14)
    assert result.dropna().eq(0).all()


def test_rsi_first_value_appears_after_window():
    result = rsi(make_prices(range(1, 31)), 14)
    # We need 14 changes, which means 15 prices, so index 14 is the first value
    assert math.isnan(result.iloc[13])
    assert not math.isnan(result.iloc[14])


def test_rsi_does_not_use_future_data(random_prices):
    """Changing a future price must not change past RSI values (no look-ahead)."""
    original = rsi(random_prices, 14)
    changed_prices = random_prices.copy()
    changed_prices.iloc[200] += 50
    changed = rsi(changed_prices, 14)
    pd.testing.assert_series_equal(original.iloc[:200], changed.iloc[:200])


# ---------- Bollinger Bands ----------

def test_bollinger_matches_pandas(random_prices):
    bands = bollinger_bands(random_prices, window=20, num_std=2)
    mean = random_prices.rolling(20).mean()
    std = random_prices.rolling(20).std(ddof=0)  # population standard deviation

    np.testing.assert_allclose(bands["BB_middle"], mean, equal_nan=True)
    np.testing.assert_allclose(bands["BB_upper"], mean + 2 * std, equal_nan=True)
    np.testing.assert_allclose(bands["BB_lower"], mean - 2 * std, equal_nan=True)


def test_bollinger_order_is_lower_middle_upper(random_prices):
    bands = bollinger_bands(random_prices).dropna()
    assert (bands["BB_lower"] <= bands["BB_middle"]).all()
    assert (bands["BB_middle"] <= bands["BB_upper"]).all()


# ---------- All together ----------

def test_add_all_indicators_adds_columns(random_prices):
    table = pd.DataFrame({"Close": random_prices})
    result = add_all_indicators(table)
    for column in ["SMA_20", "SMA_50", "EMA_20", "RSI_14", "BB_middle", "BB_upper", "BB_lower"]:
        assert column in result.columns
    assert len(result) == len(table)
