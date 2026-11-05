"""Phase 1 tests: order book, matching engine, cancellation, expiry, trade log.

These tests exercise the market mechanism in isolation, with hand-written
order sequences whose correct outcome can be worked out on paper. The last
section adds a seeded randomised test that checks structural invariants over
many operations.
"""

from __future__ import annotations

import numpy as np
import pytest

from orderbook import (
    BookSide,
    Order,
    OrderBook,
    OrderStatus,
    OrderType,
    Side,
    Trade,
)

B, S = Side.BUY, Side.SELL


def make_book(**kwargs) -> OrderBook:
    return OrderBook(tick_size=0.01, **kwargs)


def seed_two_sided(book: OrderBook) -> None:
    """Bids 98 (5), 99 (10); asks 101 (10), 102 (5). Agent ids 1..4."""
    book.submit_limit(agent_id=1, side=B, price_ticks=99, quantity=10)
    book.submit_limit(agent_id=2, side=B, price_ticks=98, quantity=5)
    book.submit_limit(agent_id=3, side=S, price_ticks=101, quantity=10)
    book.submit_limit(agent_id=4, side=S, price_ticks=102, quantity=5)


# ---------------------------------------------------------------------------
# Ordering of bids and asks
# ---------------------------------------------------------------------------


class TestOrdering:
    def test_best_bid_is_highest_and_best_ask_is_lowest(self):
        book = make_book()
        for p in (97, 100, 99):
            book.submit_limit(1, B, p, 1)
        for p in (105, 103, 104):
            book.submit_limit(2, S, p, 1)
        assert book.best_bid() == 100
        assert book.best_ask() == 103
        assert [lvl[0] for lvl in book.bids.depth()] == [100, 99, 97]
        assert [lvl[0] for lvl in book.asks.depth()] == [103, 104, 105]
        book.check_invariants()

    def test_depth_aggregates_quantity_and_count_per_level(self):
        book = make_book()
        book.submit_limit(1, B, 100, 3)
        book.submit_limit(2, B, 100, 4)
        book.submit_limit(3, B, 99, 1)
        assert book.bids.depth() == [(100, 7, 2), (99, 1, 1)]
        assert book.bids.depth(n_levels=1) == [(100, 7, 2)]
        assert book.depth() == {"bids": [(100, 7, 2), (99, 1, 1)], "asks": []}

    def test_mid_price_and_spread(self):
        book = make_book()
        seed_two_sided(book)
        assert book.mid_price_ticks() == 100.0
        assert book.spread_ticks() == 2
        book.submit_limit(5, S, 102, 1)  # does not change best ask
        assert book.mid_price_ticks() == 100.0
        book.submit_limit(5, B, 100, 1)  # new best bid 100, ask 101
        assert book.mid_price_ticks() == 100.5
        assert book.spread_ticks() == 1

    def test_to_price_uses_tick_size(self):
        book = OrderBook(tick_size=0.05)
        assert book.to_price(2000) == pytest.approx(100.0)
        assert book.to_price(100.5) == pytest.approx(5.025)


# ---------------------------------------------------------------------------
# Empty / one-sided books
# ---------------------------------------------------------------------------


class TestEmptyAndOneSided:
    def test_empty_book_has_no_prices(self):
        book = make_book()
        assert book.best_bid() is None
        assert book.best_ask() is None
        assert book.mid_price_ticks() is None
        assert book.spread_ticks() is None
        assert book.last_trade_price_ticks is None
        assert book.n_active_orders == 0

    def test_one_sided_book_has_no_mid_price(self):
        book = make_book()
        book.submit_limit(1, B, 100, 5)
        assert book.best_bid() == 100
        assert book.best_ask() is None
        assert book.mid_price_ticks() is None
        assert book.spread_ticks() is None

    def test_market_order_on_empty_opposite_side_is_killed_without_trade(self):
        book = make_book()
        book.submit_limit(1, B, 100, 5)  # only bids
        result = book.submit_market(2, B, 3)  # wants asks, there are none
        assert result.trades == ()
        assert result.order.status is OrderStatus.KILLED
        assert result.order.remaining == 3
        assert result.order.filled_quantity == 0
        assert book.trades == []
        assert book.n_active_orders == 1  # the original bid is untouched
        book.check_invariants()


# ---------------------------------------------------------------------------
# Matching: fills, prices, residuals
# ---------------------------------------------------------------------------


class TestMatching:
    def test_full_fill_of_resting_order_by_market_order(self):
        book = make_book()
        seed_two_sided(book)
        result = book.submit_market(agent_id=9, side=B, quantity=10)
        assert len(result.trades) == 1
        t = result.trades[0]
        assert (t.price_ticks, t.quantity) == (101, 10)
        assert (t.buyer_agent_id, t.seller_agent_id) == (9, 3)
        assert t.aggressor_side is B
        assert result.order.status is OrderStatus.FILLED
        assert book.get_order(2).status is OrderStatus.FILLED  # agent 3's ask was order_id 2
        assert book.best_ask() == 102
        assert book.last_trade_price_ticks == 101
        book.check_invariants()

    def test_partial_fill_leaves_resting_order_with_residual(self):
        book = make_book()
        seed_two_sided(book)
        result = book.submit_market(agent_id=9, side=S, quantity=4)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(99, 4)]
        resting = book.get_order(0)  # agent 1's bid at 99 for 10
        assert resting.status is OrderStatus.ACTIVE
        assert resting.remaining == 6
        assert resting.filled_quantity == 4
        assert book.bids.depth() == [(99, 6, 1), (98, 5, 1)]
        book.check_invariants()

    def test_market_order_walks_multiple_levels_and_prices_each_at_resting_price(self):
        book = make_book()
        seed_two_sided(book)
        result = book.submit_market(agent_id=9, side=B, quantity=12)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(101, 10), (102, 2)]
        assert result.order.status is OrderStatus.FILLED
        assert book.asks.depth() == [(102, 3, 1)]
        book.check_invariants()

    def test_market_order_with_insufficient_liquidity_is_partially_filled_then_killed(self):
        book = make_book()
        seed_two_sided(book)  # 15 shares on the ask side in total
        result = book.submit_market(agent_id=9, side=B, quantity=20)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(101, 10), (102, 5)]
        assert result.order.status is OrderStatus.KILLED
        assert result.order.filled_quantity == 15
        assert result.order.remaining == 5
        assert book.asks.is_empty
        assert book.best_ask() is None
        assert book.mid_price_ticks() is None
        assert book.n_active_orders == 2  # the two bids remain
        book.check_invariants()

    def test_crossing_limit_order_executes_at_resting_price_not_its_own(self):
        """Price improvement goes to the aggressor: a buy limit at 105 against
        an ask at 101 trades at 101."""
        book = make_book()
        seed_two_sided(book)
        result = book.submit_limit(agent_id=9, side=B, price_ticks=105, quantity=10)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(101, 10)]
        assert result.order.status is OrderStatus.FILLED
        assert book.best_ask() == 102
        book.check_invariants()

    def test_crossing_limit_order_stops_at_its_limit_and_rests_the_remainder(self):
        book = make_book()
        seed_two_sided(book)
        # Buy 15 at 101: fills 10 at 101, cannot touch 102, remaining 5 rests at 101.
        result = book.submit_limit(agent_id=9, side=B, price_ticks=101, quantity=15)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(101, 10)]
        assert result.order.status is OrderStatus.ACTIVE
        assert result.order.remaining == 5
        assert book.best_bid() == 101
        assert book.best_ask() == 102
        assert book.bids.depth() == [(101, 5, 1), (99, 10, 1), (98, 5, 1)]
        book.check_invariants()

    def test_limit_order_sweeping_two_levels_then_resting(self):
        book = make_book()
        seed_two_sided(book)
        result = book.submit_limit(agent_id=9, side=S, price_ticks=98, quantity=20)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(99, 10), (98, 5)]
        assert result.order.remaining == 5
        assert book.bids.is_empty
        assert book.asks.depth()[0] == (98, 5, 1)
        assert book.best_ask() == 98
        book.check_invariants()

    def test_non_crossing_limit_order_simply_rests(self):
        book = make_book()
        seed_two_sided(book)
        result = book.submit_limit(agent_id=9, side=B, price_ticks=100, quantity=7)
        assert result.trades == ()
        assert result.order.status is OrderStatus.ACTIVE
        assert book.best_bid() == 100
        assert book.trades == []

    def test_equal_prices_match_at_that_price(self):
        """Boundary: a buy limit exactly at the best ask crosses."""
        book = make_book()
        book.submit_limit(1, S, 100, 5)
        result = book.submit_limit(2, B, 100, 5)
        assert [(t.price_ticks, t.quantity) for t in result.trades] == [(100, 5)]
        assert book.n_active_orders == 0
        book.check_invariants()

    def test_one_tick_below_best_ask_does_not_cross(self):
        book = make_book()
        book.submit_limit(1, S, 100, 5)
        result = book.submit_limit(2, B, 99, 5)
        assert result.trades == ()
        assert book.best_bid() == 99 and book.best_ask() == 100

    def test_book_is_never_crossed_after_matching(self):
        book = make_book()
        seed_two_sided(book)
        for price, side in [(103, B), (97, S), (101, B), (99, S), (100, B), (100, S)]:
            book.submit_limit(9, side, price, 3)
            bid, ask = book.best_bid(), book.best_ask()
            assert bid is None or ask is None or bid < ask
            book.check_invariants()

    def test_quantity_conservation_per_order(self):
        """For every order: quantity == remaining + sum of its trade quantities."""
        book = make_book()
        seed_two_sided(book)
        book.submit_market(9, B, 12)
        book.submit_limit(9, S, 98, 20)
        book.submit_market(8, S, 1)
        traded = {}
        for t in book.trades:
            traded[t.buy_order_id] = traded.get(t.buy_order_id, 0) + t.quantity
            traded[t.sell_order_id] = traded.get(t.sell_order_id, 0) + t.quantity
        for oid in range(7):
            o = book.get_order(oid)
            assert o.quantity == o.remaining + traded.get(oid, 0)


# ---------------------------------------------------------------------------
# Price-time priority
# ---------------------------------------------------------------------------


class TestPriceTimePriority:
    def test_better_price_executes_first(self):
        book = make_book()
        book.submit_limit(1, S, 102, 5)  # worse ask, arrived first
        book.submit_limit(2, S, 101, 5)  # better ask, arrived second
        result = book.submit_market(9, B, 5)
        assert result.trades[0].seller_agent_id == 2
        assert result.trades[0].price_ticks == 101

    def test_same_price_executes_in_arrival_order(self):
        book = make_book()
        book.submit_limit(1, S, 101, 5)
        book.submit_limit(2, S, 101, 5)
        book.submit_limit(3, S, 101, 5)
        result = book.submit_market(9, B, 7)
        assert [(t.seller_agent_id, t.quantity) for t in result.trades] == [(1, 5), (2, 2)]
        assert book.asks.orders_at(101)[0].agent_id == 2
        assert book.asks.orders_at(101)[0].remaining == 3

    def test_partially_filled_resting_order_keeps_its_queue_position(self):
        book = make_book()
        book.submit_limit(1, B, 100, 10)
        book.submit_limit(2, B, 100, 10)
        book.submit_market(9, S, 3)  # agent 1 now has 7 left, still first
        result = book.submit_market(9, S, 8)
        assert [(t.buyer_agent_id, t.quantity) for t in result.trades] == [(1, 7), (2, 1)]

    def test_new_order_at_existing_price_queues_behind(self):
        book = make_book()
        book.submit_limit(1, B, 100, 5)
        book.submit_market(9, S, 2)  # agent 1 partially filled: 3 left
        book.submit_limit(2, B, 100, 5)  # joins behind agent 1
        result = book.submit_market(9, S, 4)
        assert [(t.buyer_agent_id, t.quantity) for t in result.trades] == [(1, 3), (2, 1)]

    def test_sequence_numbers_are_strictly_increasing_in_arrival_order(self):
        book = make_book()
        orders = [book.submit_limit(1, B, 90 + i, 1).order for i in range(5)]
        assert [o.sequence for o in orders] == [0, 1, 2, 3, 4]
        assert [o.order_id for o in orders] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    def test_cancel_existing_order_removes_it(self):
        book = make_book()
        r = book.submit_limit(1, B, 100, 5)
        book.submit_limit(1, B, 99, 5)
        assert book.cancel(r.order.order_id) is True
        assert r.order.status is OrderStatus.CANCELLED
        assert r.order.completed_tick == 0
        assert book.best_bid() == 99
        assert book.active_orders_for_agent(1) == [book.get_order(1)]
        book.check_invariants()

    def test_cancel_nonexistent_id_returns_false(self):
        book = make_book()
        assert book.cancel(12345) is False
        assert book.cancel(-1) is False

    def test_cancel_twice_returns_false_second_time(self):
        book = make_book()
        r = book.submit_limit(1, B, 100, 5)
        assert book.cancel(r.order.order_id) is True
        assert book.cancel(r.order.order_id) is False
        assert r.order.status is OrderStatus.CANCELLED

    def test_cancel_filled_order_returns_false_and_keeps_filled_status(self):
        book = make_book()
        r = book.submit_limit(1, S, 100, 5)
        book.submit_market(2, B, 5)
        assert r.order.status is OrderStatus.FILLED
        assert book.cancel(r.order.order_id) is False
        assert r.order.status is OrderStatus.FILLED

    def test_cancel_killed_market_order_returns_false(self):
        book = make_book()
        r = book.submit_market(1, B, 5)
        assert r.order.status is OrderStatus.KILLED
        assert book.cancel(r.order.order_id) is False

    def test_cancel_partially_filled_order_keeps_filled_quantity(self):
        book = make_book()
        r = book.submit_limit(1, S, 100, 10)
        book.submit_market(2, B, 4)
        assert book.cancel(r.order.order_id) is True
        assert r.order.filled_quantity == 4
        assert r.order.remaining == 6  # the unfilled part is simply withdrawn
        assert book.asks.is_empty
        book.check_invariants()

    def test_cancelling_middle_of_queue_preserves_order_of_others(self):
        book = make_book()
        ids = [book.submit_limit(a, B, 100, 1).order.order_id for a in (1, 2, 3)]
        book.cancel(ids[1])
        assert [o.agent_id for o in book.bids.orders_at(100)] == [1, 3]
        result = book.submit_market(9, S, 2)
        assert [t.buyer_agent_id for t in result.trades] == [1, 3]


# ---------------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------------


class TestExpiry:
    def test_order_lives_for_exactly_lifetime_ticks(self):
        """Submitted at tick 10 with lifetime 3 -> expiry_tick 13.
        Tradeable at ticks 10, 11, 12; gone when the book advances to 13."""
        book = make_book()
        book.advance_to(10)
        r = book.submit_limit(1, B, 100, 5, lifetime_ticks=3)
        assert r.order.expiry_tick == 13
        assert book.advance_to(12) == []
        assert r.order.is_active and book.best_bid() == 100
        expired = book.advance_to(13)
        assert expired == [r.order]
        assert r.order.status is OrderStatus.EXPIRED
        assert r.order.completed_tick == 13
        assert book.best_bid() is None
        book.check_invariants()

    def test_order_can_still_trade_on_its_last_live_tick(self):
        book = make_book()
        r = book.submit_limit(1, S, 100, 5, lifetime_ticks=2)  # live at ticks 0 and 1
        book.advance_to(1)
        result = book.submit_market(2, B, 5)
        assert len(result.trades) == 1
        assert r.order.status is OrderStatus.FILLED

    def test_order_cannot_trade_once_expired(self):
        book = make_book()
        book.submit_limit(1, S, 100, 5, lifetime_ticks=2)
        book.advance_to(2)
        result = book.submit_market(2, B, 5)
        assert result.trades == ()
        assert result.order.status is OrderStatus.KILLED

    def test_lifetime_one_expires_at_next_tick(self):
        book = make_book()
        r = book.submit_limit(1, B, 100, 1, lifetime_ticks=1)
        assert book.advance_to(1) == [r.order]

    def test_good_till_cancelled_never_expires(self):
        book = make_book()
        r = book.submit_limit(1, B, 100, 1)  # lifetime_ticks=None
        assert r.order.expiry_tick is None
        assert book.advance_to(10_000) == []
        assert r.order.is_active

    def test_advancing_several_ticks_at_once_expires_everything_due(self):
        book = make_book()
        a = book.submit_limit(1, B, 100, 1, lifetime_ticks=1)
        b = book.submit_limit(2, B, 99, 1, lifetime_ticks=3)
        c = book.submit_limit(3, B, 98, 1, lifetime_ticks=5)
        expired = book.advance_to(4)
        assert expired == [a.order, b.order]
        assert c.order.is_active
        book.check_invariants()

    def test_expiry_of_cancelled_or_filled_order_is_a_no_op(self):
        """Lazy deletion: ids left in the expiry heap for orders that have
        already left the book must be skipped silently."""
        book = make_book()
        a = book.submit_limit(1, B, 100, 5, lifetime_ticks=2)
        b = book.submit_limit(2, S, 101, 5, lifetime_ticks=2)
        book.cancel(a.order.order_id)
        book.submit_market(3, B, 5)  # fills b
        assert book.advance_to(2) == []
        assert a.order.status is OrderStatus.CANCELLED
        assert b.order.status is OrderStatus.FILLED
        book.check_invariants()

    def test_partially_filled_order_expires_with_its_residual(self):
        book = make_book()
        r = book.submit_limit(1, S, 100, 10, lifetime_ticks=2)
        book.submit_market(2, B, 3)
        expired = book.advance_to(2)
        assert expired == [r.order]
        assert r.order.filled_quantity == 3 and r.order.remaining == 7

    def test_clock_cannot_move_backwards(self):
        book = make_book()
        book.advance_to(5)
        with pytest.raises(ValueError):
            book.advance_to(4)
        assert book.advance_to(5) == []  # same tick is allowed (idempotent)

    def test_submissions_are_stamped_with_current_tick(self):
        book = make_book()
        book.advance_to(7)
        r = book.submit_limit(1, B, 100, 1)
        assert r.order.submitted_tick == 7
        book.submit_market(2, S, 1)
        assert book.trades[0].tick == 7


# ---------------------------------------------------------------------------
# Self-trade prevention
# ---------------------------------------------------------------------------


class TestSelfTrade:
    def test_default_prevents_self_trade_by_cancelling_resting_order(self):
        book = make_book()
        own = book.submit_limit(1, S, 100, 5)
        other = book.submit_limit(2, S, 100, 5)  # queued behind agent 1
        result = book.submit_limit(1, B, 100, 5)  # agent 1 would hit itself
        assert own.order.status is OrderStatus.STP_CANCELLED
        assert [(t.seller_agent_id, t.quantity) for t in result.trades] == [(2, 5)]
        assert other.order.status is OrderStatus.FILLED
        assert book.n_active_orders == 0
        book.check_invariants()

    def test_stp_leaves_uncrossed_book_when_nothing_else_to_trade(self):
        book = make_book()
        own = book.submit_limit(1, S, 100, 5)
        result = book.submit_limit(1, B, 101, 5)
        assert own.order.status is OrderStatus.STP_CANCELLED
        assert result.trades == ()
        assert result.order.is_active
        assert book.best_bid() == 101 and book.best_ask() is None
        book.check_invariants()

    def test_allow_self_trade_option_lets_agent_trade_with_itself(self):
        book = make_book(allow_self_trade=True)
        book.submit_limit(1, S, 100, 5)
        result = book.submit_limit(1, B, 100, 5)
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.buyer_agent_id == t.seller_agent_id == 1


# ---------------------------------------------------------------------------
# Trade log and agent index
# ---------------------------------------------------------------------------


class TestTradeLogAndIndex:
    def test_trade_log_records_ids_agents_prices_and_time(self):
        book = make_book()
        book.advance_to(3)
        seed_two_sided(book)
        book.submit_market(9, S, 12)
        assert [t.trade_id for t in book.trades] == [0, 1]
        t0, t1 = book.trades
        assert (t0.tick, t0.price_ticks, t0.quantity) == (3, 99, 10)
        assert (t0.buy_order_id, t0.sell_order_id) == (0, 4)
        assert (t0.buyer_agent_id, t0.seller_agent_id) == (1, 9)
        assert t0.aggressor_side is S
        assert (t1.price_ticks, t1.quantity, t1.buyer_agent_id) == (98, 2, 2)
        assert isinstance(t0, Trade)

    def test_trades_to_dataframe_schema_and_values(self):
        book = make_book()
        seed_two_sided(book)
        book.submit_market(9, B, 12)
        df = book.trades_to_dataframe()
        assert list(df.columns) == [
            "trade_id", "tick", "price_ticks", "price", "quantity",
            "buy_order_id", "sell_order_id", "buyer_agent_id", "seller_agent_id",
            "aggressor_side",
        ]
        assert len(df) == 2
        assert df["price_ticks"].tolist() == [101, 102]
        assert df["price"].tolist() == pytest.approx([1.01, 1.02])
        assert df["quantity"].tolist() == [10, 2]
        assert df["aggressor_side"].tolist() == ["buy", "buy"]

    def test_empty_trade_log_dataframe_has_columns(self):
        df = make_book().trades_to_dataframe()
        assert len(df) == 0 and "price_ticks" in df.columns

    def test_active_orders_for_agent_tracks_lifecycle(self):
        book = make_book()
        a = book.submit_limit(1, B, 99, 5)
        b = book.submit_limit(1, B, 98, 5)
        c = book.submit_limit(1, S, 105, 5, lifetime_ticks=2)
        assert book.active_orders_for_agent(1) == [a.order, b.order, c.order]
        book.cancel(a.order.order_id)
        assert book.active_orders_for_agent(1) == [b.order, c.order]
        book.submit_market(2, S, 5)  # fills b
        assert book.active_orders_for_agent(1) == [c.order]
        book.advance_to(2)  # expires c
        assert book.active_orders_for_agent(1) == []
        assert book.active_orders_for_agent(42) == []


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("qty", [0, -1, 1.5, "3", True])
    def test_rejects_bad_quantity(self, qty):
        book = make_book()
        with pytest.raises((ValueError, TypeError)):
            book.submit_limit(1, B, 100, qty)
        with pytest.raises((ValueError, TypeError)):
            book.submit_market(1, B, qty)

    @pytest.mark.parametrize("price", [0, -5, 100.0, None, True])
    def test_rejects_bad_limit_price(self, price):
        with pytest.raises((ValueError, TypeError)):
            make_book().submit_limit(1, B, price, 1)

    @pytest.mark.parametrize("life", [0, -1, 2.0, True])
    def test_rejects_bad_lifetime(self, life):
        with pytest.raises((ValueError, TypeError)):
            make_book().submit_limit(1, B, 100, 1, lifetime_ticks=life)

    def test_rejects_bad_side_and_agent(self):
        with pytest.raises(TypeError):
            make_book().submit_limit(1, "buy", 100, 1)
        with pytest.raises(TypeError):
            make_book().submit_limit("a", B, 100, 1)

    @pytest.mark.parametrize("ts", [0, -0.01, "0.01", None])
    def test_rejects_bad_tick_size(self, ts):
        with pytest.raises(ValueError):
            OrderBook(tick_size=ts)

    def test_rejects_bad_tick(self):
        with pytest.raises(TypeError):
            make_book().advance_to(1.0)

    def test_rejected_order_leaves_book_unchanged(self):
        book = make_book()
        with pytest.raises(ValueError):
            book.submit_limit(1, B, 100, 0)
        assert book.n_active_orders == 0
        assert book.get_order(0) is None
        r = book.submit_limit(1, B, 100, 1)
        assert r.order.order_id == 0  # ids are not consumed by rejected orders


# ---------------------------------------------------------------------------
# Randomised invariant test and reproducibility
# ---------------------------------------------------------------------------


def _random_session(seed: int, n_ops: int = 2000) -> OrderBook:
    rng = np.random.default_rng(seed)
    book = OrderBook(tick_size=0.01)
    tick = 0
    live_ids: list[int] = []
    for _ in range(n_ops):
        u = rng.random()
        if u < 0.05:
            tick += int(rng.integers(1, 4))
            book.advance_to(tick)
        elif u < 0.15 and live_ids:
            book.cancel(int(rng.choice(live_ids)))
        elif u < 0.35:
            book.submit_market(int(rng.integers(0, 10)), rng.choice([B, S]), int(rng.integers(1, 20)))
        else:
            life = None if rng.random() < 0.3 else int(rng.integers(1, 15))
            r = book.submit_limit(
                int(rng.integers(0, 10)), rng.choice([B, S]),
                int(rng.integers(90, 111)), int(rng.integers(1, 20)), lifetime_ticks=life,
            )
            live_ids.append(r.order.order_id)
        book.check_invariants()
    return book


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_sessions_keep_invariants_and_conserve_quantity(seed):
    book = _random_session(seed)
    traded: dict[int, int] = {}
    for t in book.trades:
        assert t.quantity > 0 and t.price_ticks > 0
        traded[t.buy_order_id] = traded.get(t.buy_order_id, 0) + t.quantity
        traded[t.sell_order_id] = traded.get(t.sell_order_id, 0) + t.quantity
    all_orders = [book.get_order(i) for i in range(book._next_order_id)]
    for o in all_orders:
        assert o.quantity == o.remaining + traded.get(o.order_id, 0)
        if o.order_type is OrderType.MARKET:
            assert o.status in (OrderStatus.FILLED, OrderStatus.KILLED)
    # buyer/seller agent ids never coincide under default self-trade prevention
    assert all(t.buyer_agent_id != t.seller_agent_id for t in book.trades)
    assert len(book.trades) > 0  # the session should actually have traded


def test_same_seed_gives_identical_trade_log():
    a = _random_session(7, n_ops=800).trades_to_dataframe()
    b = _random_session(7, n_ops=800).trades_to_dataframe()
    assert a.equals(b)


def test_different_seed_gives_different_trade_log():
    a = _random_session(7, n_ops=800).trades_to_dataframe()
    b = _random_session(8, n_ops=800).trades_to_dataframe()
    assert not a.equals(b)


def test_bookside_direct_api():
    side = BookSide(Side.SELL)
    assert side.is_empty and side.best_price() is None and len(side) == 0
    o = Order(0, 1, Side.SELL, OrderType.LIMIT, 5, 100, 0, 0, None, 5)
    side.add(o)
    assert side.best_price() == 100 and side.total_quantity == 5
    assert side.quantity_at(100) == 5 and side.quantity_at(101) == 0
    with pytest.raises(IndexError):
        BookSide(Side.BUY).peek_best()
    with pytest.raises(IndexError):
        BookSide(Side.BUY).pop_best()
