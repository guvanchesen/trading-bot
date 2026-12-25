"""
Backtesting engine: replays the price history day by day and simulates trades.

How it works:
1. A strategy gives a position for every day (1 = own, 0 = cash),
   decided with that day's CLOSING price.
2. The engine executes the change on the NEXT day's OPENING price.
   This is how it would work in real life: you see the close, then you
   place an order for the next morning. It also prevents look-ahead bias.
3. Every day we record the account value ("equity") = cash + shares * price.
4. Every buy-sell pair is saved as one trade.

Position size in Milestone 3: all available cash is used for each trade.
Risk management (stop-loss, position sizing) comes in Milestone 4.

Time: O(n), one pass over the days.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Trade:
    """One completed (or still open) trade."""
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    @property
    def return_pct(self) -> float:
        """Profit or loss of this trade in percent (before fees)."""
        if self.exit_price is None:
            return float("nan")
        return (self.exit_price / self.entry_price - 1) * 100


@dataclass
class BacktestResult:
    """Everything the engine produces for one strategy."""
    equity: pd.Series                       # account value for every day
    trades: list = field(default_factory=list)
    initial_cash: float = 10_000.0


def run_backtest(
    prices: pd.DataFrame,
    position: pd.Series,
    initial_cash: float = 10_000.0,
    fee_pct: float = 0.1,
) -> BacktestResult:
    """
    Simulate a strategy.

    prices:       table with 'Open' and 'Close' columns
    position:     strategy output (1 = own, 0 = cash), same dates as prices
    initial_cash: starting money
    fee_pct:      trading fee in percent, paid on every buy and every sell
    """
    fee = fee_pct / 100
    cash = initial_cash
    shares = 0.0
    trades = []
    equity = []

    opens = prices["Open"].to_list()
    closes = prices["Close"].to_list()
    dates = prices.index
    wanted = position.to_list()

    for day in range(len(prices)):
        # --- 1. Execute yesterday's decision at today's open ---
        if day > 0:
            decision = wanted[day - 1]
            price = opens[day]

            if decision == 1 and shares == 0:          # BUY
                shares = cash * (1 - fee) / price
                cash = 0.0
                trades.append(Trade(entry_date=dates[day], entry_price=price, shares=shares))

            elif decision == 0 and shares > 0:         # SELL
                cash = shares * price * (1 - fee)
                trades[-1].exit_date = dates[day]
                trades[-1].exit_price = price
                shares = 0.0

        # --- 2. Record the account value at today's close ---
        equity.append(cash + shares * closes[day])

    equity_series = pd.Series(equity, index=dates, name="equity")
    return BacktestResult(equity=equity_series, trades=trades, initial_cash=initial_cash)


# ---------------- Metrics ----------------

def total_return_pct(equity: pd.Series) -> float:
    """How much the account grew from the first to the last day, in percent."""
    return (equity.iloc[-1] / equity.iloc[0] - 1) * 100


def max_drawdown_pct(equity: pd.Series) -> float:
    """
    Maximum drawdown: the biggest fall from a peak, in percent (a negative number).
    Example: 100 -> 120 -> 90 gives (90 - 120) / 120 = -25 %.

    Algorithm: keep the highest value seen so far (running peak). O(n).
    """
    peak = equity.iloc[0]
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        drawdown = (value - peak) / peak * 100
        worst = min(worst, drawdown)
    return worst


def win_rate_pct(trades: list) -> float:
    """Share of closed trades that made a profit, in percent."""
    closed = [t for t in trades if not t.is_open]
    if not closed:
        return float("nan")
    wins = sum(1 for t in closed if t.exit_price > t.entry_price)
    return wins / len(closed) * 100


def buy_and_hold_return_pct(prices: pd.DataFrame) -> float:
    """The benchmark: buy on the first day, sell on the last day."""
    return (prices["Close"].iloc[-1] / prices["Close"].iloc[0] - 1) * 100


def summarize(name: str, result: BacktestResult) -> dict:
    """One row of the comparison table."""
    return {
        "Strategy": name,
        "Final value": round(result.equity.iloc[-1], 2),
        "Return %": round(total_return_pct(result.equity), 2),
        "Max drawdown %": round(max_drawdown_pct(result.equity), 2),
        "Trades": len(result.trades),
        "Win rate %": round(win_rate_pct(result.trades), 1),
    }
