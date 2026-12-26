"""
Parameter optimization for the trading strategies.

Every strategy has settings (parameters), for example the two moving-average
windows of the crossover strategy. This module searches for good settings.

1. Grid search: try every combination from a list and keep the one with the
   best Sharpe ratio.                                  Time: O(p * n)
   p = number of combinations, n = number of days.

2. Train/test split: search only on the first 70 % of the data (train),
   then check the chosen settings on the last 30 % (test), which the search
   never saw. If the test result is much worse, the settings were "overfitted"
   (they only fit the past by chance).

3. Walk-forward test: repeat step 2 many times as time moves on:
   optimize on 2 years, trade the next 6 months, move 6 months forward,
   repeat. Only the "trade" periods are joined into one result, so every day
   of the result was traded with settings chosen from earlier data only.
                                                       Time: O(w * p * n_train)
   w = number of windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Optional

import pandas as pd

from backtest.engine import RiskRules, run_backtest, sharpe_ratio
from indicators.indicators import bollinger_bands, sma
from strategies.strategies import bollinger_breakout, ma_crossover, rsi_mean_reversion

# Settings to try for each strategy
PARAM_GRIDS = {
    "ma_crossover": {"fast": [5, 10, 20, 30], "slow": [50, 100, 150]},
    "rsi_mean_reversion": {"buy_below": [20, 25, 30, 35], "sell_above": [60, 65, 70, 75, 80]},
    "bollinger_breakout": {"window": [10, 20, 30], "num_std": [1.5, 2.0, 2.5]},
}

# The standard settings used in Milestone 3
DEFAULT_PARAMS = {
    "ma_crossover": {"fast": 20, "slow": 50},
    "rsi_mean_reversion": {"buy_below": 30, "sell_above": 70},
    "bollinger_breakout": {"window": 20, "num_std": 2.0},
}


def all_combinations(grid: dict) -> list:
    """{"a": [1, 2], "b": [3]}  ->  [{"a": 1, "b": 3}, {"a": 2, "b": 3}]"""
    names = list(grid)
    return [dict(zip(names, values)) for values in product(*grid.values())]


def make_position(table: pd.DataFrame, strategy_name: str, params: dict) -> pd.Series:
    """
    Run one strategy with the given settings on the whole table.
    Indicators only look backwards, so calculating them on the whole table
    does not leak future data into earlier days.
    """
    close = table["Close"]

    if strategy_name == "ma_crossover":
        frame = pd.DataFrame({"fast": sma(close, params["fast"]), "slow": sma(close, params["slow"])})
        return ma_crossover(frame, fast="fast", slow="slow")

    if strategy_name == "rsi_mean_reversion":
        return rsi_mean_reversion(table, buy_below=params["buy_below"], sell_above=params["sell_above"])

    if strategy_name == "bollinger_breakout":
        frame = bollinger_bands(close, window=params["window"], num_std=params["num_std"])
        frame["Close"] = close
        return bollinger_breakout(frame)

    raise ValueError(f"Unknown strategy: {strategy_name}")


def is_valid(strategy_name: str, params: dict) -> bool:
    """Skip combinations that make no sense (fast average must be faster)."""
    if strategy_name == "ma_crossover":
        return params["fast"] < params["slow"]
    return True


def score(table, position, start, end, fee_pct, risk) -> float:
    """Sharpe ratio of a backtest on the days start..end-1 only."""
    result = run_backtest(table.iloc[start:end], position.iloc[start:end], fee_pct=fee_pct, risk=risk)
    return sharpe_ratio(result.equity)


def grid_search(
    table: pd.DataFrame,
    strategy_name: str,
    start: int,
    end: int,
    fee_pct: float = 0.1,
    risk: Optional[RiskRules] = None,
) -> list:
    """
    Try every setting on days start..end-1.
    Returns a list of (params, sharpe), best first.
    """
    results = []
    for params in all_combinations(PARAM_GRIDS[strategy_name]):
        if not is_valid(strategy_name, params):
            continue
        position = make_position(table, strategy_name, params)
        results.append((params, score(table, position, start, end, fee_pct, risk)))

    results.sort(key=lambda item: item[1], reverse=True)
    return results


def train_test_optimize(
    table: pd.DataFrame,
    strategy_name: str,
    train_ratio: float = 0.7,
    fee_pct: float = 0.1,
    risk: Optional[RiskRules] = None,
) -> dict:
    """Optimize on the train part, then measure on the unseen test part."""
    # round(), not int(): 700 * 0.7 is 489.99999... in floating point
    split = round(len(table) * train_ratio)

    best_params, train_sharpe = grid_search(table, strategy_name, 0, split, fee_pct, risk)[0]
    best_position = make_position(table, strategy_name, best_params)
    default_position = make_position(table, strategy_name, DEFAULT_PARAMS[strategy_name])

    return {
        "Strategy": strategy_name,
        "Best params": best_params,
        "Train Sharpe": round(train_sharpe, 2),
        "Test Sharpe": round(score(table, best_position, split, len(table), fee_pct, risk), 2),
        "Default test Sharpe": round(score(table, default_position, split, len(table), fee_pct, risk), 2),
        "Split date": table.index[split].date(),
    }


@dataclass
class WalkForwardResult:
    equity: pd.Series                            # joined equity of all test periods
    windows: list = field(default_factory=list)  # one dict per window


def walk_forward(
    table: pd.DataFrame,
    strategy_name: str,
    train_days: int = 504,      # about 2 years
    test_days: int = 126,       # about 6 months
    initial_cash: float = 10_000.0,
    fee_pct: float = 0.1,
    risk: Optional[RiskRules] = None,
) -> WalkForwardResult:
    """Optimize on the past, trade the next period, move forward, repeat."""
    cash = initial_cash
    pieces = []
    windows = []

    test_start = train_days
    while test_start < len(table):
        test_end = min(test_start + test_days, len(table))

        # 1. choose settings using ONLY the train period before test_start
        best_params, _ = grid_search(table, strategy_name, test_start - train_days, test_start, fee_pct, risk)[0]

        # 2. trade the next period with those settings
        position = make_position(table, strategy_name, best_params)
        result = run_backtest(
            table.iloc[test_start:test_end], position.iloc[test_start:test_end],
            initial_cash=cash, fee_pct=fee_pct, risk=risk,
        )
        pieces.append(result.equity)
        cash = result.equity.iloc[-1]

        windows.append({
            "Test from": table.index[test_start].date(),
            "Test to": table.index[test_end - 1].date(),
            "Params": best_params,
            "Period return %": round((result.equity.iloc[-1] / result.equity.iloc[0] - 1) * 100, 2),
        })
        test_start = test_end

    return WalkForwardResult(equity=pd.concat(pieces), windows=windows)
