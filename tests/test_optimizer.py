"""Unit tests for parameter optimization and the walk-forward test."""

import numpy as np
import pandas as pd
import pytest

from indicators.indicators import add_all_indicators
from optimize.optimizer import (
    PARAM_GRIDS,
    all_combinations,
    grid_search,
    make_position,
    train_test_optimize,
    walk_forward,
)


@pytest.fixture
def table():
    """700 days of random-walk prices with indicators."""
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0.05, 1, 700))
    dates = pd.bdate_range("2022-01-03", periods=700)
    prices = pd.DataFrame({"Open": close, "Close": close}, index=dates)
    return add_all_indicators(prices)


def test_all_combinations():
    result = all_combinations({"a": [1, 2], "b": [3, 4]})
    assert len(result) == 4
    assert {"a": 2, "b": 3} in result


def test_make_position_with_default_settings_matches_milestone_3(table):
    from strategies.strategies import STRATEGIES
    default = make_position(table, "ma_crossover", {"fast": 20, "slow": 50})
    pd.testing.assert_series_equal(default, STRATEGIES["ma_crossover"](table), check_names=False)


def test_grid_search_returns_best_first(table):
    results = grid_search(table, "rsi_mean_reversion", 0, 400)
    sharpes = [sharpe for _, sharpe in results]
    assert sharpes == sorted(sharpes, reverse=True)
    assert len(results) == len(all_combinations(PARAM_GRIDS["rsi_mean_reversion"]))


def test_grid_search_skips_invalid_ma_settings(table):
    for params, _ in grid_search(table, "ma_crossover", 0, 400):
        assert params["fast"] < params["slow"]


def test_train_test_split_point(table):
    result = train_test_optimize(table, "bollinger_breakout", train_ratio=0.7)
    assert result["Split date"] == table.index[490].date()   # 700 * 0.7 = 490


def test_walk_forward_covers_every_day_after_first_train_period(table):
    result = walk_forward(table, "ma_crossover", train_days=300, test_days=100)
    # test periods: 300-400, 400-500, 500-600, 600-700
    assert len(result.windows) == 4
    assert len(result.equity) == 400
    assert result.equity.index[0] == table.index[300]
    assert result.equity.index.is_unique


def test_walk_forward_uses_only_past_data(table):
    """Changing prices AFTER the first test period must not change its settings."""
    first = walk_forward(table, "rsi_mean_reversion", train_days=300, test_days=100).windows[0]

    changed = table.copy()
    changed.iloc[450:, changed.columns.get_loc("RSI_14")] = 50
    changed_first = walk_forward(changed, "rsi_mean_reversion", train_days=300, test_days=100).windows[0]

    assert first["Params"] == changed_first["Params"]
