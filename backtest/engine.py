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

Risk management (Milestone 4, all optional):
- position_size_pct: invest only this part of the account in each trade
- stop_loss_pct:     sell when the price falls this much below the buy price
- take_profit_pct:   sell when the price rises this much above the buy price
Stop-loss and take-profit are checked with the closing price and executed
at the next day's open, the same way as the strategy signals.

Time: O(n), one pass over the days.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass
class RiskRules:
    """Risk settings. None means "rule not used"."""
    position_size_pct: float = 100.0
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None


@dataclass
class Trade:
    """One completed (or still open) trade."""
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None   # "signal", "stop_loss" or "take_profit"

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
    risk: Optional[RiskRules] = None,
) -> BacktestResult:
    """
    Simulate a strategy.

    prices:       table with 'Open' and 'Close' columns
    position:     strategy output (1 = own, 0 = cash), same dates as prices
    initial_cash: starting money
    fee_pct:      trading fee in percent, paid on every buy and every sell
    risk:         optional RiskRules (position size, stop-loss, take-profit)
    """
    if risk is None:
        risk = RiskRules()

    fee = fee_pct / 100
    size = risk.position_size_pct / 100

    cash = initial_cash
    shares = 0.0
    trades = []
    equity = []

    # Set when a stop-loss or take-profit closes a trade. We then wait until
    # the strategy itself says "sell" (0) before buying again; otherwise the
    # engine would buy back the very next day.
    waiting_for_reset = False
    pending_exit = None   # "stop_loss" or "take_profit", executed tomorrow

    opens = prices["Open"].to_list()
    closes = prices["Close"].to_list()
    dates = prices.index
    wanted = position.to_list()

    for day in range(len(prices)):
        # --- 1. Execute yesterday's decisions at today's open ---
        if day > 0:
            decision = wanted[day - 1]
            price = opens[day]

            if decision == 0:
                waiting_for_reset = False

            if shares > 0 and (pending_exit or decision == 0):      # SELL
                cash += shares * price * (1 - fee)
                trades[-1].exit_date = dates[day]
                trades[-1].exit_price = price
                trades[-1].exit_reason = pending_exit or "signal"
                if pending_exit:
                    waiting_for_reset = True
                shares = 0.0
                pending_exit = None

            elif shares == 0 and decision == 1 and not waiting_for_reset:  # BUY
                invest = cash * size
                shares = invest * (1 - fee) / price
                cash -= invest
                trades.append(Trade(entry_date=dates[day], entry_price=price, shares=shares))

        # --- 2. Check the risk rules with today's close ---
        if shares > 0:
            entry = trades[-1].entry_price
            change_pct = (closes[day] / entry - 1) * 100
            if risk.stop_loss_pct is not None and change_pct <= -risk.stop_loss_pct:
                pending_exit = "stop_loss"
            elif risk.take_profit_pct is not None and change_pct >= risk.take_profit_pct:
                pending_exit = "take_profit"

        # --- 3. Record the account value at today's close ---
        equity.append(cash + shares * closes[day])

    equity_series = pd.Series(equity, index=dates, name="equity")
    return BacktestResult(equity=equity_series, trades=trades, initial_cash=initial_cash)


def buy_and_hold(prices: pd.DataFrame, initial_cash: float = 10_000.0, fee_pct: float = 0.1) -> BacktestResult:
    """The benchmark as a backtest: own the asset every day."""
    always = pd.Series(1, index=prices.index)
    return run_backtest(prices, always, initial_cash=initial_cash, fee_pct=fee_pct)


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


def sharpe_ratio(equity: pd.Series) -> float:
    """
    Sharpe ratio: return per unit of risk (risk-free rate assumed 0).

        daily returns r = equity_today / equity_yesterday - 1
        Sharpe = mean(r) / std(r) * sqrt(252)

    Higher is better. Above 1 is usually considered good. O(n).
    """
    daily = equity.pct_change().dropna()
    std = daily.std()
    if len(daily) < 2 or std == 0 or math.isnan(std):
        return 0.0
    return daily.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR)


def win_rate_pct(trades: list) -> float:
    """Share of closed trades that made a profit, in percent."""
    closed = [t for t in trades if not t.is_open]
    if not closed:
        return float("nan")
    wins = sum(1 for t in closed if t.exit_price > t.entry_price)
    return wins / len(closed) * 100


def buy_and_hold_return_pct(prices: pd.DataFrame) -> float:
    """The benchmark: buy on the first day, sell on the last day (no fees)."""
    return (prices["Close"].iloc[-1] / prices["Close"].iloc[0] - 1) * 100


def summarize(name: str, result: BacktestResult) -> dict:
    """One row of the comparison table."""
    return {
        "Strategy": name,
        "Final value": round(result.equity.iloc[-1], 2),
        "Return %": round(total_return_pct(result.equity), 2),
        "Max drawdown %": round(max_drawdown_pct(result.equity), 2),
        "Sharpe": round(sharpe_ratio(result.equity), 2),
        "Trades": len(result.trades),
        "Win rate %": round(win_rate_pct(result.trades), 1),
    }
