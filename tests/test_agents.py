"""Tests for the Phase 2 agents: signals, order construction, rounding,
budget constraint and position accounting."""

import math

import numpy as np
import pytest

from agents import Agent, Fundamentalist, MarketView, NoiseTrader, TrendFollower
from orderbook import Side

COMMON = dict(cash=10_000.0, shares=100, order_size=10, spread_k_max=0.01, tick_size=0.01)


def view(ref=100.0, fund=100.0, ma=None, tick=0):
    return MarketView(tick=tick, reference_price=ref, fundamental=fund, moving_average=ma)


def rng(seed=0):
    return np.random.default_rng(seed)


# -- signals ---------------------------------------------------------------


def test_fundamentalist_expects_reversion_towards_fundamental():
    ag = Fundamentalist(0, reversion_gain=0.5, **COMMON)
    assert ag.expected_return(view(ref=100, fund=110), rng()) == pytest.approx(0.5 * math.log(1.1))
    assert ag.expected_return(view(ref=110, fund=100), rng()) == pytest.approx(0.5 * math.log(100 / 110))
    assert ag.expected_return(view(ref=100, fund=100), rng()) == 0.0


def test_trend_follower_follows_deviation_from_moving_average():
    ag = TrendFollower(0, trend_gain=2.0, window_ticks=100, **COMMON)
    assert ag.window_ticks == 100
    assert ag.expected_return(view(ref=102, ma=100), rng()) == pytest.approx(2.0 * math.log(1.02))
    assert ag.expected_return(view(ref=98, ma=100), rng()) == pytest.approx(2.0 * math.log(0.98))
    # No moving average yet: no signal, no order.
    assert ag.expected_return(view(ref=102, ma=None), rng()) == 0.0
    assert ag.decide(view(ref=102, ma=None), rng()) is None


def test_noise_trader_signal_is_seeded_and_zero_mean():
    ag = NoiseTrader(0, return_std=0.01, **COMMON)
    draws_a = [ag.expected_return(view(), rng(7)) for _ in range(1)]
    draws_b = [ag.expected_return(view(), rng(7)) for _ in range(1)]
    assert draws_a == draws_b  # same seed, same draw
    g = rng(1)
    sample = np.array([ag.expected_return(view(), g) for _ in range(20_000)])
    assert abs(sample.mean()) < 0.0005
    assert sample.std() == pytest.approx(0.01, rel=0.05)
    assert NoiseTrader(1, return_std=0.0, **COMMON).decide(view(), g) is None


def test_base_agent_signal_is_abstract():
    with pytest.raises(NotImplementedError):
        Agent(0, **COMMON).expected_return(view(), rng())


# -- decision rule -----------------------------------------------------------


def test_positive_expectation_gives_buy_below_expected_price():
    ag = Fundamentalist(0, reversion_gain=1.0, **COMMON)
    v = view(ref=100, fund=105)
    for seed in range(20):
        intent = ag.decide(v, rng(seed))
        assert intent is not None and intent.side is Side.BUY
        p_hat = 105.0
        assert p_hat * (1 - 0.01) - 0.01 <= intent.price_ticks * 0.01 <= p_hat + 0.01
        assert intent.quantity == 10


def test_negative_expectation_gives_sell_above_expected_price():
    ag = Fundamentalist(0, reversion_gain=1.0, **COMMON)
    v = view(ref=100, fund=95)
    for seed in range(20):
        intent = ag.decide(v, rng(seed))
        assert intent is not None and intent.side is Side.SELL
        assert 95.0 - 0.01 <= intent.price_ticks * 0.01 <= 95.0 * 1.01 + 0.01


def test_zero_expectation_gives_no_order():
    ag = Fundamentalist(0, reversion_gain=1.0, **COMMON)
    assert ag.decide(view(ref=100, fund=100), rng()) is None


def test_shading_zero_means_limit_equals_expected_price():
    params = dict(COMMON, spread_k_max=0.0)
    ag = Fundamentalist(0, reversion_gain=1.0, **params)
    intent = ag.decide(view(ref=100, fund=103), rng())
    assert intent.price_ticks == 10_300


def test_rounding_to_nearest_tick():
    ag = Fundamentalist(0, reversion_gain=1.0, **COMMON)
    assert ag.to_ticks(100.004) == 10_000
    assert ag.to_ticks(100.006) == 10_001
    assert ag.to_ticks(0.0) == 1  # never below one tick
    ag5 = Fundamentalist(0, reversion_gain=1.0, **dict(COMMON, tick_size=0.05))
    assert ag5.to_ticks(100.02) == 2000
    assert ag5.to_ticks(100.03) == 2001


# -- budget constraint ---------------------------------------------------


def test_sell_capped_by_shares_held_no_short_selling():
    ag = Fundamentalist(0, reversion_gain=1.0, **dict(COMMON, shares=3))
    intent = ag.decide(view(ref=100, fund=90), rng())
    assert intent.side is Side.SELL and intent.quantity == 3
    ag.shares = 0
    assert ag.decide(view(ref=100, fund=90), rng()) is None


def test_buy_capped_by_cash_no_borrowing():
    ag = Fundamentalist(0, reversion_gain=1.0, **dict(COMMON, cash=250.0, spread_k_max=0.0))
    intent = ag.decide(view(ref=100, fund=100 * math.exp(0.001)), rng())
    assert intent.side is Side.BUY
    assert intent.quantity == 2  # 250 / 100.10 -> 2 shares
    ag.cash = 50.0
    assert ag.decide(view(ref=100, fund=101), rng()) is None


def test_affordable_quantity_exact_division():
    ag = Fundamentalist(0, reversion_gain=1.0, **dict(COMMON, cash=300.0, order_size=5))
    assert ag.affordable_quantity(Side.BUY, 10_000) == 3


# -- position accounting --------------------------------------------------


def test_fill_updates_cash_shares_and_average_cost():
    ag = NoiseTrader(0, return_std=0.01, **dict(COMMON, cash=1000.0, shares=0))
    assert ag.avg_cost is None
    ag.on_fill(Side.BUY, 10.0, 5)
    assert ag.cash == pytest.approx(950.0) and ag.shares == 5 and ag.avg_cost == pytest.approx(10.0)
    ag.on_fill(Side.BUY, 20.0, 5)
    assert ag.shares == 10 and ag.avg_cost == pytest.approx(15.0)
    ag.on_fill(Side.SELL, 30.0, 4)
    assert ag.shares == 6 and ag.avg_cost == pytest.approx(15.0)  # selling keeps avg cost
    assert ag.cash == pytest.approx(1000 - 50 - 100 + 120)
    ag.on_fill(Side.SELL, 30.0, 6)
    assert ag.shares == 0 and ag.avg_cost is None
    assert ag.n_fills == 4
    assert ag.wealth(12.0) == pytest.approx(ag.cash)


def test_initial_endowment_has_no_average_cost_without_basis():
    ag = NoiseTrader(0, return_std=0.01, **COMMON)
    assert ag.shares == 100 and ag.avg_cost is None
    ag.on_fill(Side.BUY, 50.0, 10)
    # Without a cost basis the endowment is counted at zero cost.
    assert ag.avg_cost == pytest.approx(500.0 / 110)


def test_initial_endowment_cost_basis():
    ag = NoiseTrader(0, return_std=0.01, cost_basis=100.0, **COMMON)
    assert ag.avg_cost == pytest.approx(100.0)
    ag.on_fill(Side.BUY, 50.0, 10)
    assert ag.avg_cost == pytest.approx((100 * 100 + 50 * 10) / 110)
    # No shares endowed: no basis even if one is given.
    flat = NoiseTrader(1, return_std=0.01, cost_basis=100.0, **dict(COMMON, shares=0))
    assert flat.avg_cost is None
    with pytest.raises(ValueError):
        NoiseTrader(2, return_std=0.01, cost_basis=-1.0, **COMMON)


def test_fill_violating_constraint_raises():
    ag = NoiseTrader(0, return_std=0.01, **dict(COMMON, cash=10.0, shares=1))
    with pytest.raises(RuntimeError):
        ag.on_fill(Side.BUY, 100.0, 1)
    with pytest.raises(RuntimeError):
        ag.on_fill(Side.SELL, 100.0, 2)
    with pytest.raises(ValueError):
        ag.on_fill(Side.SELL, 100.0, 0)


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        Fundamentalist(0, reversion_gain=-1, **COMMON)
    with pytest.raises(ValueError):
        TrendFollower(0, trend_gain=-1, window_ticks=10, **COMMON)
    with pytest.raises(ValueError):
        NoiseTrader(0, return_std=-1, **COMMON)
    with pytest.raises(ValueError):
        NoiseTrader(0, return_std=0.1, **dict(COMMON, order_size=0))
