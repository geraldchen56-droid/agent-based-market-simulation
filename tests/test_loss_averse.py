"""Tests for the Phase 5 loss-averse trend-follower and the treatment
(DESIGN_LOG "Phase 5 build" 5.1 to 5.4, P.4)."""

import copy
import math

import numpy as np
import pytest

from agents import LossAverseTrendFollower, MarketView, TrendFollower, prospect_value
from config import DEFAULT_CONFIG_PATH, load_config, validate_config
from market import Market, build_agents, n_loss_averse
from orderbook import Side

SIGMA = 0.0114


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


def agent(cost=100.0, shares=100, cash=10000.0, lam=2.25, k_max=0.01, sigma=SIGMA):
    """A loss-averse agent with trend_gain 1, so r_hat = log(p / MA)."""
    return LossAverseTrendFollower(
        0, trend_gain=1.0, window_ticks=100, loss_aversion=lam, alpha=0.88, beta=0.88,
        volatility_belief=sigma, quadrature_nodes=41, cash=cash, shares=shares, order_size=10,
        spread_k_max=k_max, tick_size=0.01, cost_basis=cost)


def view_for(r_hat, p=100.0):
    return MarketView(tick=0, reference_price=p, fundamental=p, moving_average=p * math.exp(-r_hat))


# -- value function ----------------------------------------------------------


def test_value_function_points_and_loss_aversion_asymmetry():
    v = lambda x: float(prospect_value(x, 2.25, 0.88, 0.88))
    assert v(0.0) == 0.0
    assert v(1.0) == pytest.approx(1.0)
    assert v(-1.0) == pytest.approx(-2.25)
    for x in (0.5, 3.0, 40.0):
        assert -v(-x) == pytest.approx(2.25 * v(x))


def test_value_function_concave_in_gains_convex_in_losses():
    v = lambda x: float(prospect_value(x, 2.25, 0.88, 0.88))
    assert v(2.0) < 2 * v(1.0)  # concave for gains
    assert v(-2.0) > 2 * v(-1.0)  # convex for losses
    assert v(5.0) > v(4.0) and v(-4.0) > v(-5.0)  # increasing


# -- decision rule -----------------------------------------------------------

# Approved pattern (Gerald, 2026-11-06): rows are g = log(p / c), columns
# r_hat / sigma = -1, -0.25, 0, +0.25, +0.5.
TABLE = {
    -0.15: "SSBBB",
    -0.01: "SSSBB",
    0.00: "SSSSB",
    0.15: "SSSBB",
}


@pytest.mark.parametrize("g, expected", sorted(TABLE.items()))
def test_choice_table_reproduces_approved_pattern(g, expected):
    a = agent(cost=100.0 * math.exp(-g))
    got = "".join(a.choose_action(100.0, u * SIGMA)[0].upper() for u in (-1, -0.25, 0, 0.25, 0.5))
    assert got == expected


def test_expected_values_use_the_three_outcome_formulas():
    """Recompute E[v(x)] for each action by brute-force Monte Carlo."""
    a = agent(cost=95.0)
    r_hat = 0.004
    vals = a.expected_values(100.0, r_hat)
    rng = np.random.default_rng(0)
    p_next = 100.0 * np.exp(r_hat - SIGMA ** 2 / 2 + SIGMA * rng.standard_normal(400_000))
    q, n, c, p = 100, 10, 95.0, 100.0
    mc = {
        "hold": q * (p_next - c),
        "sell": n * (p - c) + (q - n) * (p_next - c),
        "buy": q * (p_next - c) + n * (p_next - p),
    }
    for action, x in mc.items():
        assert vals[action] == pytest.approx(float(prospect_value(x, 2.25, 0.88, 0.88).mean()), rel=5e-3)


def test_flat_agent_compares_only_hold_and_buy_and_needs_a_strong_signal():
    a = agent(shares=0, cost=None)
    assert a.avg_cost is None
    assert set(a.expected_values(100.0, 0.0)) == {"hold", "buy"}
    assert a.choose_action(100.0, 0.0) == "hold"
    assert a.choose_action(100.0, 0.30 * SIGMA) == "hold"  # threshold is about 0.34 sigma
    assert a.choose_action(100.0, 0.40 * SIGMA) == "buy"


def test_agent_without_cash_cannot_buy():
    a = agent(cash=50.0)
    assert "buy" not in a.expected_values(100.0, 0.01)


def test_reference_point_after_partial_sell_and_when_flat():
    a = agent(cost=100.0, shares=20)
    a.on_fill(Side.BUY, 110.0, 10)  # average cost (20*100 + 10*110) / 30
    assert a.avg_cost == pytest.approx(3100 / 30)
    a.on_fill(Side.SELL, 120.0, 15)  # a sale leaves the average cost unchanged
    assert a.avg_cost == pytest.approx(3100 / 30)
    a.on_fill(Side.SELL, 90.0, 15)  # flat: no reference point
    assert a.shares == 0 and a.avg_cost is None
    assert set(a.expected_values(100.0, 0.0)) == {"hold", "buy"}


def test_reference_point_moves_the_choice():
    """Same signal and price, different cost basis, different action."""
    at_cost = agent(cost=100.0)
    underwater = agent(cost=100.0 * math.exp(0.15))
    assert at_cost.choose_action(100.0, 0.0) == "sell"
    assert underwater.choose_action(100.0, 0.0) == "buy"


def test_order_price_follows_the_signal_when_side_agrees():
    a = agent(cost=100.0, k_max=0.0)
    r_hat = 2 * SIGMA
    intent = a.decide(view_for(r_hat), np.random.default_rng(0))
    assert intent.side is Side.BUY
    assert intent.price_ticks == round(100.0 * math.exp(r_hat) / 0.01)
    intent = a.decide(view_for(-r_hat), np.random.default_rng(0))
    assert intent.side is Side.SELL
    assert intent.price_ticks == round(100.0 * math.exp(-r_hat) / 0.01)


def test_order_against_the_signal_is_priced_at_the_current_price():
    a = agent(cost=100.0, k_max=0.0)  # at cost, a weak up-signal leads to a sell
    intent = a.decide(view_for(0.25 * SIGMA), np.random.default_rng(0))
    assert intent.side is Side.SELL
    assert intent.price_ticks == 10000
    deep = agent(cost=100.0 * math.exp(0.15), k_max=0.0)  # underwater, flat signal: buy at p
    intent = deep.decide(view_for(0.0), np.random.default_rng(0))
    assert intent.side is Side.BUY and intent.price_ticks == 10000


def test_shading_is_applied_around_the_anchor():
    a = agent(cost=100.0, k_max=0.01)
    for seed in range(20):
        intent = a.decide(view_for(-2 * SIGMA), np.random.default_rng(seed))
        expected = 100.0 * math.exp(-2 * SIGMA)
        assert expected / 0.01 - 1 <= intent.price_ticks <= expected * 1.01 / 0.01 + 1


def test_hold_submits_nothing():
    a = agent(shares=0, cost=None)
    assert a.decide(view_for(0.0), np.random.default_rng(0)) is None


def test_no_loss_aversion_control_is_accepted():
    a = agent(lam=1.0)
    assert set(a.expected_values(100.0, 0.0)) == {"hold", "sell", "buy"}


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        agent(lam=0.0)
    with pytest.raises(ValueError):
        agent(sigma=0.0)


# -- treatment -------------------------------------------------------------


def with_share(cfg, share):
    c = copy.deepcopy(cfg)
    c["agents"]["loss_averse"]["share"] = share
    return c


@pytest.mark.parametrize("share, expected", [(0.0, 0), (0.1, 5), (0.25, 13), (0.5, 25), (1.0, 50)])
def test_number_converted_is_share_times_trend_followers_rounded_half_up(share, expected):
    assert n_loss_averse(share, 50) == expected


def test_conversion_counts_and_types(cfg):
    for share in (0.0, 0.1, 0.3, 0.5):
        agents = build_agents(with_share(cfg, share), 0.01, np.random.default_rng(0),
                              treatment_rng=np.random.default_rng(1))
        n_la = sum(isinstance(a, LossAverseTrendFollower) for a in agents)
        n_tf = sum(type(a) is TrendFollower for a in agents)
        assert n_la == n_loss_averse(share, 50)
        assert n_la + n_tf == 50
        assert [a.agent_id for a in agents] == list(range(len(agents)))


def test_conversion_reproducible_from_seed_and_varies_across_seeds(cfg):
    c = with_share(cfg, 0.3)
    ids = lambda m: [a.agent_id for a in m.agents if isinstance(a, LossAverseTrendFollower)]
    assert ids(Market(c, 4)) == ids(Market(c, 4))
    assert ids(Market(c, 4)) != ids(Market(c, 5))


def test_converted_agents_keep_their_horizons(cfg):
    base = Market(with_share(cfg, 0.0), 7)
    treated = Market(with_share(cfg, 0.5), 7)
    assert [getattr(a, "window_ticks", None) for a in base.agents] == \
        [getattr(a, "window_ticks", None) for a in treated.agents]


def test_share_zero_reproduces_the_baseline_run(cfg):
    plain = copy.deepcopy(cfg)
    del plain["agents"]["loss_averse"]
    del plain["circuit_breaker"]
    a = Market(plain, 2).run(30).ticks
    b = Market(with_share(cfg, 0.0), 2).run(30).ticks
    assert a.drop(columns="halted").equals(b.drop(columns="halted"))


def test_treated_run_is_reproducible_and_conserves_cash_and_shares(cfg):
    c = with_share(cfg, 0.5)
    r1 = Market(c, 3).run(40)
    r2 = Market(c, 3).run(40)
    assert r1.ticks.equals(r2.ticks)
    n = len(r1.agents)
    assert r1.agents["cash"].sum() == pytest.approx(n * cfg["agents"]["initial_cash"])
    assert r1.agents["shares"].sum() == n * cfg["agents"]["initial_shares"]
    assert (r1.agents["cash"] >= -1e-9).all() and (r1.agents["shares"] >= 0).all()
    assert (r1.ticks["agent_type"] == "loss_averse_trend_follower").any()


@pytest.mark.parametrize("key, bad", [("share", 1.5), ("share", -0.1), ("loss_aversion", 0),
                                      ("volatility_belief", 0), ("quadrature_nodes", 1)])
def test_invalid_loss_averse_config_rejected(cfg, key, bad):
    c = copy.deepcopy(cfg)
    c["agents"]["loss_averse"][key] = bad
    with pytest.raises(ValueError):
        validate_config(c)
