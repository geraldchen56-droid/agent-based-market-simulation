"""Limit order book and matching engine for the agent-based market simulation.

Phase 1 scope
-------------
This module implements the market mechanism only. It knows nothing about
agents' strategies, the fundamental value, trading days, or the circuit
breaker. Those live in later phases (``agents.py``, ``market.py``) and talk
to the book through the small public API of :class:`OrderBook`.

Conventions (all of these are also recorded in DESIGN_LOG.md)
--------------------------------------------------------------
* **Prices are integers.** Every price inside the book is an integer number
  of ticks (``price_ticks``). The reported price is
  ``price_ticks * tick_size``. Keeping the book integer-only means price
  comparisons are exact and price-time priority can never be corrupted by
  floating-point error.
* **Quantities are positive integers** (shares).
* **Time is an integer tick.** The book holds ``current_tick``; the caller
  (the simulation loop) moves it forward with :meth:`OrderBook.advance_to`.
  Every submission is stamped with the current tick and with a global
  arrival ``sequence`` number, which is what breaks ties at the same price.
* **Matching rule (continuous double auction).** An incoming order is the
  *aggressor*. It is matched against the opposite side starting at the best
  price, first-in-first-out within a price level, for as long as its limit
  price allows (a market order has no limit). Each fill executes at the
  **resting order's price**. Whatever is left of a limit order rests on the
  book; whatever is left of a market order is discarded (immediate-or-cancel).
* **Expiry.** A limit order submitted at tick ``t`` with
  ``lifetime_ticks = L`` receives ``expiry_tick = t + L``. It can trade at
  ticks ``t, ..., t + L - 1`` and is removed when the book is advanced to
  tick ``t + L`` (before anything is submitted at that tick).
  ``lifetime_ticks=None`` means good-till-cancelled.
* **Self-trade prevention.** By default an agent's incoming order is not
  allowed to trade against that same agent's resting order. The resting
  order is cancelled (status ``STP_CANCELLED``) and matching continues.
  Set ``allow_self_trade=True`` to let such trades happen.
* **Mid-price** is defined only when both sides of the book are non-empty.
  Otherwise :meth:`OrderBook.mid_price_ticks` returns ``None``; the book never
  invents a price.
"""

from __future__ import annotations

import bisect
import heapq
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Set, Tuple

import pandas as pd


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Side(Enum):
    """Which side of the market an order is on."""

    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"


class OrderStatus(Enum):
    """Lifecycle state of an order.

    ACTIVE         resting on the book with ``remaining > 0``.
    FILLED         ``remaining`` reached zero through trades.
    CANCELLED      removed by :meth:`OrderBook.cancel`.
    EXPIRED        removed by the expiry sweep in :meth:`OrderBook.advance_to`.
    KILLED         a market order whose unfilled remainder was discarded
                   because the opposite side had no more liquidity.
    STP_CANCELLED  a resting order removed by self-trade prevention because
                   its own owner submitted a crossing order.
    """

    ACTIVE = "active"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    KILLED = "killed"
    STP_CANCELLED = "stp_cancelled"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Order:
    """A single order. Mutable: ``remaining``, ``status`` and
    ``completed_tick`` change as the order is filled, cancelled or expires.

    ``eq=False`` makes equality identity-based so that two orders with the
    same field values are never confused with each other inside the book.
    """

    order_id: int
    agent_id: int
    side: Side
    order_type: OrderType
    quantity: int
    price_ticks: Optional[int]  # None for market orders
    submitted_tick: int
    sequence: int  # global arrival counter; breaks ties within a price level
    expiry_tick: Optional[int]  # None = good-till-cancelled
    remaining: int
    status: OrderStatus = OrderStatus.ACTIVE
    completed_tick: Optional[int] = None  # tick at which it left the book

    @property
    def filled_quantity(self) -> int:
        return self.quantity - self.remaining

    @property
    def is_active(self) -> bool:
        return self.status is OrderStatus.ACTIVE


@dataclass(frozen=True)
class Trade:
    """One execution. Enough is recorded to reconstruct prices, volumes and
    who traded with whom."""

    trade_id: int
    tick: int
    price_ticks: int
    quantity: int
    buy_order_id: int
    sell_order_id: int
    buyer_agent_id: int
    seller_agent_id: int
    aggressor_side: Side  # side of the incoming order that caused the trade


@dataclass(frozen=True)
class SubmitResult:
    """What :meth:`OrderBook.submit_limit` / :meth:`submit_market` return."""

    order: Order
    trades: Tuple[Trade, ...]

    @property
    def filled_quantity(self) -> int:
        return self.order.filled_quantity


# ---------------------------------------------------------------------------
# One side of the book
# ---------------------------------------------------------------------------


class BookSide:
    """All resting orders on one side, organised as FIFO queues per price.

    ``_prices`` is kept sorted ascending. The best price is therefore the
    last element for bids and the first element for asks. Price levels in a
    simulated market number in the tens to low hundreds, so a sorted list
    with ``bisect`` is simple and fast enough; this is a software choice,
    not a modelling one.
    """

    def __init__(self, side: Side) -> None:
        self.side = side
        self._prices: List[int] = []
        self._levels: Dict[int, Deque[Order]] = {}
        self._n_orders = 0
        self._quantity = 0

    # -- queries ---------------------------------------------------------

    def __len__(self) -> int:
        return self._n_orders

    @property
    def is_empty(self) -> bool:
        return not self._prices

    @property
    def total_quantity(self) -> int:
        """Sum of ``remaining`` over all resting orders on this side."""
        return self._quantity

    def best_price(self) -> Optional[int]:
        if not self._prices:
            return None
        return self._prices[-1] if self.side is Side.BUY else self._prices[0]

    def peek_best(self) -> Order:
        """The order with the highest priority on this side (best price,
        earliest arrival). Raises ``IndexError`` if the side is empty."""
        best = self.best_price()
        if best is None:
            raise IndexError("book side is empty")
        return self._levels[best][0]

    def quantity_at(self, price_ticks: int) -> int:
        level = self._levels.get(price_ticks)
        return sum(o.remaining for o in level) if level else 0

    def orders_at(self, price_ticks: int) -> List[Order]:
        """Resting orders at a price, in priority (arrival) order."""
        return list(self._levels.get(price_ticks, ()))

    def depth(self, n_levels: Optional[int] = None) -> List[Tuple[int, int, int]]:
        """Best-first list of ``(price_ticks, total_quantity, n_orders)``."""
        prices = self._prices[::-1] if self.side is Side.BUY else self._prices
        if n_levels is not None:
            prices = prices[:n_levels]
        return [
            (p, sum(o.remaining for o in self._levels[p]), len(self._levels[p]))
            for p in prices
        ]

    # -- mutation (used only by OrderBook) -------------------------------

    def add(self, order: Order) -> None:
        assert order.price_ticks is not None
        level = self._levels.get(order.price_ticks)
        if level is None:
            level = deque()
            self._levels[order.price_ticks] = level
            bisect.insort(self._prices, order.price_ticks)
        level.append(order)
        self._n_orders += 1
        self._quantity += order.remaining

    def remove(self, order: Order) -> None:
        """Remove an arbitrary resting order (cancel / expiry / STP)."""
        assert order.price_ticks is not None
        level = self._levels[order.price_ticks]
        level.remove(order)  # identity comparison because Order has eq=False
        self._n_orders -= 1
        self._quantity -= order.remaining
        if not level:
            self._drop_level(order.price_ticks)

    def pop_best(self) -> Order:
        """Remove and return the highest-priority order."""
        best = self.best_price()
        if best is None:
            raise IndexError("book side is empty")
        level = self._levels[best]
        order = level.popleft()
        self._n_orders -= 1
        self._quantity -= order.remaining
        if not level:
            self._drop_level(best)
        return order

    def reduce(self, order: Order, quantity: int) -> None:
        """Record a partial fill of ``quantity`` against a resting order."""
        order.remaining -= quantity
        self._quantity -= quantity

    def _drop_level(self, price_ticks: int) -> None:
        del self._levels[price_ticks]
        idx = bisect.bisect_left(self._prices, price_ticks)
        assert self._prices[idx] == price_ticks
        del self._prices[idx]


# ---------------------------------------------------------------------------
# The book
# ---------------------------------------------------------------------------


class OrderBook:
    """Price-time-priority limit order book with continuous matching.

    Parameters
    ----------
    tick_size:
        Reported price per integer tick (e.g. ``0.01`` for cent ticks).
        Used only by :meth:`to_price`; all matching is in integer ticks.
    allow_self_trade:
        If ``False`` (default) an agent's incoming order never trades against
        that agent's own resting order; the resting order is cancelled
        instead (status ``STP_CANCELLED``). If ``True`` such trades happen
        like any other.
    """

    def __init__(self, tick_size: float = 0.01, allow_self_trade: bool = False) -> None:
        if not isinstance(tick_size, (int, float)) or isinstance(tick_size, bool) or tick_size <= 0:
            raise ValueError(f"tick_size must be a positive number, got {tick_size!r}")
        self.tick_size = float(tick_size)
        self.allow_self_trade = bool(allow_self_trade)

        self.bids = BookSide(Side.BUY)
        self.asks = BookSide(Side.SELL)
        self.trades: List[Trade] = []

        self.current_tick = 0
        self.last_trade_price_ticks: Optional[int] = None

        self._orders: Dict[int, Order] = {}  # every order ever submitted
        self._agent_active: Dict[int, Set[int]] = {}  # agent_id -> active order ids
        self._expiry_heap: List[Tuple[int, int]] = []  # (expiry_tick, order_id)
        self._next_order_id = 0
        self._next_sequence = 0

    # -- price conversion ------------------------------------------------

    def to_price(self, price_ticks: float) -> float:
        """Convert ticks to the reported price unit."""
        return price_ticks * self.tick_size

    # -- top-of-book queries ---------------------------------------------

    def best_bid(self) -> Optional[int]:
        return self.bids.best_price()

    def best_ask(self) -> Optional[int]:
        return self.asks.best_price()

    def mid_price_ticks(self) -> Optional[float]:
        """Mid-price in ticks, or ``None`` if either side is empty.

        May be a half-tick (e.g. ``100.5``); half-integers are exactly
        representable as floats so this introduces no rounding error.
        """
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2

    def spread_ticks(self) -> Optional[int]:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    # -- order lookup -----------------------------------------------------

    def get_order(self, order_id: int) -> Optional[Order]:
        return self._orders.get(order_id)

    def active_orders_for_agent(self, agent_id: int) -> List[Order]:
        ids = self._agent_active.get(agent_id, ())
        return [self._orders[i] for i in sorted(ids)]

    @property
    def n_active_orders(self) -> int:
        return len(self.bids) + len(self.asks)

    # -- time -------------------------------------------------------------

    def advance_to(self, tick: int) -> List[Order]:
        """Move the book's clock to ``tick`` and expire due orders.

        Every active limit order with ``expiry_tick <= tick`` is removed and
        marked ``EXPIRED``. Returns the expired orders (in expiry order).
        The clock may not move backwards.
        """
        if not isinstance(tick, int) or isinstance(tick, bool):
            raise TypeError(f"tick must be an int, got {tick!r}")
        if tick < self.current_tick:
            raise ValueError(
                f"cannot move the book clock backwards: current={self.current_tick}, requested={tick}"
            )
        self.current_tick = tick
        expired: List[Order] = []
        heap = self._expiry_heap
        while heap and heap[0][0] <= tick:
            expiry_tick, order_id = heapq.heappop(heap)
            order = self._orders[order_id]
            if not order.is_active or order.expiry_tick != expiry_tick:
                continue  # already filled / cancelled; lazy deletion
            self._side_of(order).remove(order)
            self._finish(order, OrderStatus.EXPIRED)
            expired.append(order)
        return expired

    # -- submission -------------------------------------------------------

    def submit_limit(
        self,
        agent_id: int,
        side: Side,
        price_ticks: int,
        quantity: int,
        lifetime_ticks: Optional[int] = None,
    ) -> SubmitResult:
        """Submit a limit order at the book's current tick.

        The order is matched immediately against the opposite side as far as
        its price allows; any remainder rests on the book until filled,
        cancelled, or expired.
        """
        self._validate_common(agent_id, side, quantity)
        if not isinstance(price_ticks, int) or isinstance(price_ticks, bool) or price_ticks <= 0:
            raise ValueError(f"price_ticks must be a positive int, got {price_ticks!r}")
        if lifetime_ticks is not None and (
            not isinstance(lifetime_ticks, int) or isinstance(lifetime_ticks, bool) or lifetime_ticks < 1
        ):
            raise ValueError(f"lifetime_ticks must be None or an int >= 1, got {lifetime_ticks!r}")

        expiry = None if lifetime_ticks is None else self.current_tick + lifetime_ticks
        order = self._new_order(agent_id, side, OrderType.LIMIT, price_ticks, quantity, expiry)
        trades = self._match(order)
        if order.remaining > 0:
            self._rest(order)
        else:
            self._finish(order, OrderStatus.FILLED)
        return SubmitResult(order=order, trades=tuple(trades))

    def submit_market(self, agent_id: int, side: Side, quantity: int) -> SubmitResult:
        """Submit a market order at the book's current tick.

        Executes against the opposite side at the resting prices until the
        quantity is filled or the opposite side is empty. Any unfilled
        remainder is discarded (status ``KILLED`` if anything is left, with
        ``filled_quantity`` showing how much did trade). On an empty opposite
        side the whole order is killed and no trade occurs.
        """
        self._validate_common(agent_id, side, quantity)
        order = self._new_order(agent_id, side, OrderType.MARKET, None, quantity, None)
        trades = self._match(order)
        self._finish(order, OrderStatus.FILLED if order.remaining == 0 else OrderStatus.KILLED)
        return SubmitResult(order=order, trades=tuple(trades))

    # -- cancellation -----------------------------------------------------

    def cancel(self, order_id: int) -> bool:
        """Cancel an active order. Returns ``True`` if it was active and has
        now been removed; ``False`` if the id is unknown or the order had
        already left the book (filled, expired, cancelled, killed)."""
        order = self._orders.get(order_id)
        if order is None or not order.is_active:
            return False
        self._side_of(order).remove(order)
        self._finish(order, OrderStatus.CANCELLED)
        return True

    # -- book inspection --------------------------------------------------

    def depth(self, n_levels: Optional[int] = None) -> Dict[str, List[Tuple[int, int, int]]]:
        """Best-first depth on both sides: ``(price_ticks, quantity, n_orders)``."""
        return {"bids": self.bids.depth(n_levels), "asks": self.asks.depth(n_levels)}

    def trades_to_dataframe(self) -> pd.DataFrame:
        """The full trade log as a DataFrame (one row per execution)."""
        columns = [
            "trade_id", "tick", "price_ticks", "price", "quantity",
            "buy_order_id", "sell_order_id", "buyer_agent_id", "seller_agent_id",
            "aggressor_side",
        ]
        rows = [
            (
                t.trade_id, t.tick, t.price_ticks, self.to_price(t.price_ticks), t.quantity,
                t.buy_order_id, t.sell_order_id, t.buyer_agent_id, t.seller_agent_id,
                t.aggressor_side.value,
            )
            for t in self.trades
        ]
        return pd.DataFrame(rows, columns=columns)

    def check_invariants(self) -> None:
        """Raise ``AssertionError`` if the book is in an inconsistent state.

        Checks: no crossed book; every resting order is ACTIVE with
        ``remaining > 0`` and is on the correct side; side quantity counters
        agree with the orders; the per-agent index matches the book;
        expired-by-clock orders are not resting.
        """
        bid, ask = self.best_bid(), self.best_ask()
        assert bid is None or ask is None or bid < ask, f"crossed book: bid {bid} >= ask {ask}"
        seen: Set[int] = set()
        for side in (self.bids, self.asks):
            total_q = 0
            total_n = 0
            prev_price: Optional[int] = None
            for price in side._prices:
                assert prev_price is None or price > prev_price, "price list not sorted"
                prev_price = price
                level = side._levels[price]
                assert level, f"empty level {price} left on {side.side}"
                prev_seq = -1
                for o in level:
                    assert o.is_active, f"non-active order {o.order_id} resting"
                    assert o.remaining > 0, f"order {o.order_id} resting with remaining 0"
                    assert o.side is side.side and o.price_ticks == price
                    assert o.sequence > prev_seq, "FIFO order broken within level"
                    prev_seq = o.sequence
                    assert o.expiry_tick is None or o.expiry_tick > self.current_tick, (
                        f"order {o.order_id} should have expired"
                    )
                    assert o.order_id in self._agent_active.get(o.agent_id, ()), "agent index missing"
                    seen.add(o.order_id)
                    total_q += o.remaining
                    total_n += 1
            assert total_q == side.total_quantity, "side quantity counter drifted"
            assert total_n == len(side), "side order counter drifted"
        indexed = {oid for ids in self._agent_active.values() for oid in ids}
        assert indexed == seen, "agent index does not match the book"

    # -- internals --------------------------------------------------------

    @staticmethod
    def _validate_common(agent_id: int, side: Side, quantity: int) -> None:
        if not isinstance(agent_id, int) or isinstance(agent_id, bool):
            raise TypeError(f"agent_id must be an int, got {agent_id!r}")
        if not isinstance(side, Side):
            raise TypeError(f"side must be a Side, got {side!r}")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValueError(f"quantity must be a positive int, got {quantity!r}")

    def _new_order(
        self,
        agent_id: int,
        side: Side,
        order_type: OrderType,
        price_ticks: Optional[int],
        quantity: int,
        expiry_tick: Optional[int],
    ) -> Order:
        order = Order(
            order_id=self._next_order_id,
            agent_id=agent_id,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price_ticks=price_ticks,
            submitted_tick=self.current_tick,
            sequence=self._next_sequence,
            expiry_tick=expiry_tick,
            remaining=quantity,
        )
        self._next_order_id += 1
        self._next_sequence += 1
        self._orders[order.order_id] = order
        return order

    def _side_of(self, order: Order) -> BookSide:
        return self.bids if order.side is Side.BUY else self.asks

    def _crosses(self, incoming: Order, resting_price: int) -> bool:
        """Does the incoming order's limit allow a trade at ``resting_price``?"""
        if incoming.order_type is OrderType.MARKET:
            return True
        assert incoming.price_ticks is not None
        if incoming.side is Side.BUY:
            return incoming.price_ticks >= resting_price
        return incoming.price_ticks <= resting_price

    def _match(self, incoming: Order) -> List[Trade]:
        """Match ``incoming`` against the opposite side. Mutates both the
        incoming order and the resting orders it hits; appends to the trade
        log. Returns the trades generated by this call."""
        opposite = self.asks if incoming.side is Side.BUY else self.bids
        trades: List[Trade] = []
        while incoming.remaining > 0 and not opposite.is_empty:
            resting = opposite.peek_best()
            assert resting.price_ticks is not None
            if not self._crosses(incoming, resting.price_ticks):
                break
            if resting.agent_id == incoming.agent_id and not self.allow_self_trade:
                opposite.pop_best()
                self._finish(resting, OrderStatus.STP_CANCELLED)
                continue
            qty = min(incoming.remaining, resting.remaining)
            price = resting.price_ticks  # execution at the resting order's price

            incoming.remaining -= qty
            if qty == resting.remaining:
                opposite.pop_best()
                resting.remaining = 0
                self._finish(resting, OrderStatus.FILLED)
            else:
                opposite.reduce(resting, qty)

            buy, sell = (incoming, resting) if incoming.side is Side.BUY else (resting, incoming)
            trade = Trade(
                trade_id=len(self.trades),
                tick=self.current_tick,
                price_ticks=price,
                quantity=qty,
                buy_order_id=buy.order_id,
                sell_order_id=sell.order_id,
                buyer_agent_id=buy.agent_id,
                seller_agent_id=sell.agent_id,
                aggressor_side=incoming.side,
            )
            self.trades.append(trade)
            trades.append(trade)
            self.last_trade_price_ticks = price
        return trades

    def _rest(self, order: Order) -> None:
        """Place the (remaining part of a) limit order on the book."""
        self._side_of(order).add(order)
        self._agent_active.setdefault(order.agent_id, set()).add(order.order_id)
        if order.expiry_tick is not None:
            heapq.heappush(self._expiry_heap, (order.expiry_tick, order.order_id))

    def _finish(self, order: Order, status: OrderStatus) -> None:
        """Mark an order as no longer active and drop it from the agent index."""
        assert status is not OrderStatus.ACTIVE
        order.status = status
        order.completed_tick = self.current_tick
        ids = self._agent_active.get(order.agent_id)
        if ids is not None:
            ids.discard(order.order_id)
            if not ids:
                del self._agent_active[order.agent_id]
