"""Trading agents for the agent-based market simulation.

Phase 2 scope
-------------
Three agent types, all sharing one decision template adapted from
Chiarella and Iori (2002):

1. The agent forms an expected log return ``r_hat`` from its own signal.
2. It turns that into an expected price ``p_hat = p_ref * exp(r_hat)``,
   where ``p_ref`` is the reference price (the last defined mid-price, or
   the initial fundamental value before any mid-price has existed).
3. If ``r_hat > 0`` it submits a buy limit order at ``p_hat * (1 - k)``; if
   ``r_hat < 0`` a sell limit order at ``p_hat * (1 + k)``; if ``r_hat == 0``
   it does nothing. ``k`` is drawn uniformly from ``[0, spread_k_max]`` per
   order, so an agent that expects a small move shades its quote below (buy)
   or above (sell) the current price and rests on the book, while one that
   expects a large move crosses the spread and trades immediately.

What differs by type is only the signal:

* **Fundamentalist**: ``r_hat = g_f * log(fundamental / p_ref)``, expecting
  the price to revert a fraction ``g_f`` of the way to the fundamental.
* **Trend-follower**: ``r_hat = g_c * log(p_ref / MA)`` where ``MA`` is the
  simple moving average of the last ``window_ticks`` reference prices.
  Positive when the price is above its moving average (momentum).
* **Noise trader**: ``r_hat ~ Normal(0, sigma_n)``, independent of
  everything. Their job is liquidity: with symmetric random expectations
  and wide shading they populate both sides of the book.

Budget constraint (no short-selling, no borrowing): a sell is capped at
shares held, a buy at ``floor(cash / limit_price)``. Because each agent holds
at most one resting order (it cancels before re-submitting) and fills never
execute at a worse price than the limit, a constraint that holds at
submission still holds at execution.

Positions: ``cash``, ``shares`` and ``avg_cost`` (volume-weighted average
purchase price of the shares currently held, reset when the position is
closed). Phase 4's loss-averse agents use ``avg_cost`` as their reference
point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from orderbook import Side


@dataclass(frozen=True)
class MarketView:
    """What an agent is allowed to see when it is activated.

    ``reference_price`` is in price units (not ticks). ``moving_average`` is
    the simple moving average of the last ``window_ticks`` reference prices
    (``None`` if the trend-follower window has no observations yet).
    ``fundamental`` is the current fundamental value.
    """

    tick: int
    reference_price: float
    fundamental: float
    moving_average: Optional[float]


@dataclass(frozen=True)
class OrderIntent:
    """An order an agent wants to submit, in integer ticks."""

    side: Side
    price_ticks: int
    quantity: int


class Agent:
    """Base class holding identity, endowment and position accounting.

    Subclasses implement :meth:`expected_return`. Everything else, including
    the mapping from expected return to a limit order and the budget
    constraint, is shared so that the only modelling difference between
    types is the signal.
    """

    type_name = "base"

    def __init__(
        self,
        agent_id: int,
        cash: float,
        shares: int,
        order_size: int,
        spread_k_max: float,
        tick_size: float,
    ) -> None:
        if cash < 0 or shares < 0 or order_size < 1 or spread_k_max < 0 or tick_size <= 0:
            raise ValueError("invalid agent parameters")
        self.agent_id = agent_id
        self.cash = float(cash)
        self.shares = int(shares)
        self.order_size = int(order_size)
        self.spread_k_max = float(spread_k_max)
        self.tick_size = float(tick_size)
        self.avg_cost: Optional[float] = None  # None when shares == 0
        self.n_orders = 0
        self.n_fills = 0

    # -- signal (overridden) --------------------------------------------

    def expected_return(self, view: MarketView, rng: np.random.Generator) -> float:
        raise NotImplementedError

    # -- decision -----------------------------------------------------------

    def decide(self, view: MarketView, rng: np.random.Generator) -> Optional[OrderIntent]:
        """Turn the signal into a limit order, or ``None`` for no action."""
        r_hat = self.expected_return(view, rng)
        if r_hat == 0.0 or not math.isfinite(r_hat):
            return None
        p_hat = view.reference_price * math.exp(r_hat)
        k = rng.uniform(0.0, self.spread_k_max)
        if r_hat > 0:
            side = Side.BUY
            limit = p_hat * (1.0 - k)
        else:
            side = Side.SELL
            limit = p_hat * (1.0 + k)
        price_ticks = self.to_ticks(limit)
        quantity = self.affordable_quantity(side, price_ticks)
        if quantity <= 0:
            return None
        return OrderIntent(side=side, price_ticks=price_ticks, quantity=quantity)

    def to_ticks(self, price: float) -> int:
        """Round a price to the nearest tick (at least one tick)."""
        return max(1, int(round(price / self.tick_size)))

    def affordable_quantity(self, side: Side, price_ticks: int) -> int:
        """Order size capped by the budget constraint."""
        if side is Side.SELL:
            return min(self.order_size, self.shares)
        price = price_ticks * self.tick_size
        return min(self.order_size, int(math.floor(self.cash / price + 1e-12)))

    # -- position accounting --------------------------------------------

    def on_fill(self, side: Side, price: float, quantity: int) -> None:
        """Update cash, shares and average cost after an execution.

        ``price`` is in price units. Raises if the fill would violate the
        no-short / no-borrow rule, which can only happen through a bug.
        """
        if quantity <= 0:
            raise ValueError("fill quantity must be positive")
        value = price * quantity
        if side is Side.BUY:
            if value > self.cash + 1e-9:
                raise RuntimeError(f"agent {self.agent_id} cannot pay {value} with cash {self.cash}")
            held_value = (self.avg_cost or 0.0) * self.shares
            self.shares += quantity
            self.cash -= value
            self.avg_cost = (held_value + value) / self.shares
        else:
            if quantity > self.shares:
                raise RuntimeError(f"agent {self.agent_id} cannot sell {quantity} with {self.shares} shares")
            self.shares -= quantity
            self.cash += value
            if self.shares == 0:
                self.avg_cost = None
        self.n_fills += 1

    def wealth(self, price: float) -> float:
        """Mark-to-market wealth at ``price``."""
        return self.cash + self.shares * price


class Fundamentalist(Agent):
    """Expects the price to revert towards the fundamental value."""

    type_name = "fundamentalist"

    def __init__(self, agent_id: int, reversion_gain: float, **kwargs: float) -> None:
        super().__init__(agent_id, **kwargs)
        if reversion_gain < 0:
            raise ValueError("reversion_gain must be >= 0")
        self.reversion_gain = float(reversion_gain)

    def expected_return(self, view: MarketView, rng: np.random.Generator) -> float:
        return self.reversion_gain * math.log(view.fundamental / view.reference_price)


class TrendFollower(Agent):
    """Extrapolates the deviation of the price from its moving average."""

    type_name = "trend_follower"

    def __init__(self, agent_id: int, trend_gain: float, **kwargs: float) -> None:
        super().__init__(agent_id, **kwargs)
        if trend_gain < 0:
            raise ValueError("trend_gain must be >= 0")
        self.trend_gain = float(trend_gain)

    def expected_return(self, view: MarketView, rng: np.random.Generator) -> float:
        if view.moving_average is None or view.moving_average <= 0:
            return 0.0
        return self.trend_gain * math.log(view.reference_price / view.moving_average)


class NoiseTrader(Agent):
    """Random expectation; supplies liquidity on both sides of the book."""

    type_name = "noise_trader"

    def __init__(self, agent_id: int, return_std: float, **kwargs: float) -> None:
        super().__init__(agent_id, **kwargs)
        if return_std < 0:
            raise ValueError("return_std must be >= 0")
        self.return_std = float(return_std)

    def expected_return(self, view: MarketView, rng: np.random.Generator) -> float:
        if self.return_std == 0.0:
            return 0.0
        return float(rng.normal(0.0, self.return_std))
