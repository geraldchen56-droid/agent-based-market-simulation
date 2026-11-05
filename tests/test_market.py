"""Tests for the Phase 2 simulation loop, config loading and daily
aggregation."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from config import DEFAULT_CONFIG_PATH, load_config, validate_config
from market import Market, _daily_table, build_agents, run_simulation


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


def small_cfg(cfg, nf=5, nt=5, nn=10, ticks_per_day=20):
    c = copy.deepcopy(cfg)
    c["agents"]["fundamentalist"]["count"] = nf
    c["agents"]["trend_follower"]["count"] = nt
    c["agents"]["noise_trader"]["count"] = nn
    c["time"]["ticks_per_day"] = ticks_per_day
    c["agents"]["trend_follower"]["max_window_days"] = 1
    return c


# -- config ----------------------------------------------------------------


def test_default_config_loads_and_has_all_blocks(cfg):
    for key in ("market_mechanics", "time", "fundamental", "agents"):
        assert key in cfg
    assert cfg["time"]["ticks_per_day"] >= 1


@pytest.mark.parametrize("path, bad", [
    (("time", "ticks_per_day"), 0),
    (("time", "ticks_per_day"), 10.5),
    (("fundamental", "initial_value"), 0),
    (("fundamental", "daily_volatility"), -0.1),
    (("agents", "order_size"), 0),
    (("agents", "noise_trader", "spread_k_max"), -1),
    (("agents", "noise_trader", "order_lifetime_ticks"), 0),
    (("agents", "noise_trader", "order_lifetime_ticks"), 2.5),
    (("market_mechanics", "market_order_remainder"), "fill"),
])
def test_invalid_config_values_rejected(cfg, path, bad):
    c = copy.deepcopy(cfg)
    block = c
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = bad
    with pytest.raises(ValueError):
        validate_config(c)


def test_missing_key_rejected(cfg):
    c = copy.deepcopy(cfg)
    del c["agents"]["trend_follower"]["max_window_days"]
    with pytest.raises(ValueError, match="max_window_days"):
        validate_config(c)


def test_no_agents_rejected(cfg):
    c = small_cfg(cfg, 0, 0, 0)
    with pytest.raises(ValueError):
        validate_config(c)


# -- population ------------------------------------------------------------


def test_build_agents_counts_ids_and_endowment(cfg):
    c = small_cfg(cfg, 3, 2, 4)
    agents = build_agents(c, 0.01)
    assert [a.type_name for a in agents] == ["fundamentalist"] * 3 + ["trend_follower"] * 2 + ["noise_trader"] * 4
    assert [a.agent_id for a in agents] == list(range(9))
    assert all(a.cash == c["agents"]["initial_cash"] and a.shares == c["agents"]["initial_shares"] for a in agents)


# -- determinism -------------------------------------------------------------


def test_same_seed_same_result(cfg):
    c = small_cfg(cfg)
    a = run_simulation(c, 3, 10)
    b = run_simulation(c, 3, 10)
    pd.testing.assert_frame_equal(a.ticks, b.ticks)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    pd.testing.assert_frame_equal(a.agents, b.agents)


def test_different_seed_different_result(cfg):
    c = small_cfg(cfg)
    a = run_simulation(c, 1, 10)
    b = run_simulation(c, 2, 10)
    assert not a.ticks["fundamental"].equals(b.ticks["fundamental"])


# -- time structure ----------------------------------------------------------


def test_tick_and_day_indexing(cfg):
    c = small_cfg(cfg, ticks_per_day=20)
    r = run_simulation(c, 0, 7)
    assert len(r.ticks) == 140
    assert r.ticks["tick"].tolist() == list(range(140))
    assert (r.ticks["day"] == r.ticks["tick"] // 20).all()
    assert len(r.days) == 7 and r.days["day"].tolist() == list(range(7))
    assert r.summary["n_ticks"] == 140 and r.summary["n_days"] == 7


def test_one_agent_acts_per_tick_and_all_agents_eventually_act(cfg):
    c = small_cfg(cfg, ticks_per_day=20)
    r = run_simulation(c, 0, 50)
    assert set(r.ticks["agent_id"]) == set(range(20))
    counts = r.ticks["agent_id"].value_counts()
    # Uniform activation: no agent acts wildly more often than another.
    assert counts.max() < 3 * counts.min()


def test_orders_expire_after_one_day(cfg):
    c = small_cfg(cfg, ticks_per_day=20)
    m = Market(c, 0)
    assert m.order_lifetime_ticks == 20
    for _ in range(5):
        m.step()
    for order_id, order in m.book._orders.items():
        if order.is_active and m.agents[order.agent_id].type_name != "noise_trader":
            assert order.expiry_tick == order.submitted_tick + 20


def test_noise_trader_orders_expire_after_their_own_lifetime(cfg):
    """Phase 3b: noise-trader quotes live agents.noise_trader.order_lifetime_ticks
    ticks (50, half a day at the baseline); other agents keep the market-wide
    lifetime of order_lifetime_days * ticks_per_day."""
    c = small_cfg(cfg, ticks_per_day=20)
    c["agents"]["noise_trader"]["order_lifetime_ticks"] = 7
    m = Market(c, 1)
    assert m.order_lifetime_ticks == 20 and m.noise_order_lifetime_ticks == 7
    seen_noise = seen_other = False
    for _ in range(300):
        m.step()
        for order in m.book._orders.values():
            if not order.is_active:
                continue
            agent = m.agents[order.agent_id]
            life = order.expiry_tick - order.submitted_tick
            if agent.type_name == "noise_trader":
                assert life == 7
                seen_noise = True
            else:
                assert life == 20
                seen_other = True
            assert order.expiry_tick > m.book.current_tick  # expired orders never rest
    assert seen_noise and seen_other
    m.book.check_invariants()


def test_noise_lifetime_defaults_to_market_lifetime_when_absent(cfg):
    c = small_cfg(cfg, ticks_per_day=20)
    c["agents"]["noise_trader"].pop("order_lifetime_ticks", None)
    m = Market(c, 0)
    assert m.noise_order_lifetime_ticks == m.order_lifetime_ticks == 20


def test_baseline_noise_lifetime_is_half_a_day(cfg):
    assert cfg["agents"]["noise_trader"]["order_lifetime_ticks"] == cfg["time"]["ticks_per_day"] // 2


def test_noise_order_actually_leaves_book_at_expiry(cfg):
    """A resting noise quote is gone exactly when the clock reaches its expiry."""
    c = small_cfg(cfg, nf=0, nt=0, nn=3, ticks_per_day=20)
    c["agents"]["noise_trader"]["order_lifetime_ticks"] = 4
    m = Market(c, 3)
    m.step()
    resting = [o for o in m.book._orders.values() if o.is_active]
    assert len(resting) == 1
    order = resting[0]
    # Stop the other agents from trading against it by stepping the book clock only.
    m.book.advance_to(order.expiry_tick - 1)
    assert order.is_active
    m.book.advance_to(order.expiry_tick)
    assert not order.is_active and order.status.value == "expired"


def test_agent_holds_at_most_one_resting_order(cfg):
    c = small_cfg(cfg)
    m = Market(c, 5)
    for _ in range(400):
        m.step()
        for ag in m.agents:
            assert len(m.book.active_orders_for_agent(ag.agent_id)) <= 1


# -- fundamental ---------------------------------------------------------------


def test_fundamental_is_log_random_walk_with_daily_variance(cfg):
    c = small_cfg(cfg, ticks_per_day=10)
    c["fundamental"]["daily_volatility"] = 0.02
    r = run_simulation(c, 0, 4000)
    f = r.ticks["fundamental"].to_numpy()
    assert f[0] == pytest.approx(c["fundamental"]["initial_value"])
    tick_steps = np.diff(np.log(f))
    assert tick_steps.std() == pytest.approx(0.02 / math.sqrt(10), rel=0.05)
    daily = np.diff(np.log(r.days["fundamental_close"].to_numpy()))
    assert daily.std() == pytest.approx(0.02, rel=0.08)


def test_zero_volatility_keeps_fundamental_constant(cfg):
    c = small_cfg(cfg)
    c["fundamental"]["daily_volatility"] = 0.0
    r = run_simulation(c, 0, 5)
    assert np.allclose(r.ticks["fundamental"], c["fundamental"]["initial_value"])


# -- prices and reference price ------------------------------------------------


def test_mid_is_nan_when_a_side_is_empty_and_reference_persists(cfg):
    c = small_cfg(cfg)
    m = Market(c, 0)
    assert m.reference_price == c["fundamental"]["initial_value"]
    m.step()  # first order: one side only, no mid
    row = m._tick_rows[-1]
    assert math.isnan(row[3])
    assert m.reference_price == c["fundamental"]["initial_value"]
    r = m.run(20)
    assert r.ticks["mid"].isna().iloc[0]
    # Whenever the mid is defined it is the average of best bid and ask.
    defined = r.ticks.dropna(subset=["mid"])
    assert np.allclose(defined["mid"], (defined["best_bid"] + defined["best_ask"]) / 2)
    assert 0.0 <= r.summary["undefined_mid_fraction"] <= 1.0


def test_reference_price_tracks_last_defined_mid(cfg):
    c = small_cfg(cfg)
    m = Market(c, 1)
    last = c["fundamental"]["initial_value"]
    for _ in range(300):
        m.step()
        mid = m._tick_rows[-1][3]
        if not math.isnan(mid):
            last = mid
        assert m.reference_price == last


def test_moving_average_window(cfg):
    c = small_cfg(cfg, ticks_per_day=10)
    m = Market(c, 2)
    assert m.moving_average(5) is None  # nothing recorded yet
    refs = []
    for _ in range(30):
        m.step()
        refs.append(m.reference_price)
        assert m.moving_average(5) == pytest.approx(np.mean(refs[-5:]))
        assert m.moving_average(100) == pytest.approx(np.mean(refs))  # fewer than 100 so far
        assert m.moving_average(1) == pytest.approx(refs[-1])


def test_trend_follower_horizons_drawn_uniformly_and_seeded(cfg):
    c = copy.deepcopy(cfg)
    c["agents"]["trend_follower"]["count"] = 2000
    c["agents"]["trend_follower"]["max_window_days"] = 20
    T = c["time"]["ticks_per_day"]
    a = [ag for ag in build_agents(c, 0.01, np.random.default_rng(3)) if ag.type_name == "trend_follower"]
    days = np.array([ag.window_ticks for ag in a]) / T
    assert days.min() >= 1 and days.max() <= 20 and np.all(days == days.round())
    # Every horizon from 1 to 20 days appears with roughly equal frequency.
    counts = np.bincount(days.astype(int), minlength=21)[1:]
    assert counts.min() > 50 and counts.max() < 150
    b = [ag for ag in build_agents(c, 0.01, np.random.default_rng(3)) if ag.type_name == "trend_follower"]
    assert [ag.window_ticks for ag in b] == [ag.window_ticks for ag in a]
    # The market draws horizons from its own seeded generator.
    assert [ag.window_ticks for ag in Market(c, 5).agents if ag.type_name == "trend_follower"] == \
        [ag.window_ticks for ag in Market(c, 5).agents if ag.type_name == "trend_follower"]


def test_each_trend_follower_sees_its_own_moving_average(cfg):
    c = small_cfg(cfg, nf=3, nt=3, nn=10, ticks_per_day=10)
    m = Market(c, 1)
    followers = [ag for ag in m.agents if ag.type_name == "trend_follower"]
    for i, ag in enumerate(followers):
        ag.window_ticks = (i + 1) * 10
    for _ in range(200):
        m.step()
    for ag in followers:
        assert m._view_for(ag, m.tick).moving_average == pytest.approx(m.moving_average(ag.window_ticks))
    assert m._view_for(followers[0], m.tick).moving_average != \
        pytest.approx(m._view_for(followers[2], m.tick).moving_average)
    # Non-trend agents get no moving average.
    assert m._view_for(m.agents[0], m.tick).moving_average is None


def test_endowed_shares_cost_basis_is_initial_fundamental(cfg):
    m = Market(cfg, 0)
    f0 = cfg["fundamental"]["initial_value"]
    assert all(ag.avg_cost == pytest.approx(f0) for ag in m.agents)
    c = copy.deepcopy(cfg)
    c["agents"]["endowment_cost_basis"] = "zero"
    assert all(ag.avg_cost is None for ag in Market(c, 0).agents)
    c["agents"]["endowment_cost_basis"] = "half"
    with pytest.raises(ValueError):
        validate_config(c)


# -- daily aggregation -----------------------------------------------------------


def test_daily_table_open_close_high_low_and_undefined_count():
    ticks = pd.DataFrame({
        "tick": range(6), "day": [0, 0, 0, 1, 1, 1],
        "fundamental": [1, 2, 3, 4, 5, 6.0],
        "mid": [np.nan, 10.0, 12.0, 11.0, np.nan, np.nan],
        "n_trades": [0, 1, 2, 0, 0, 1], "volume": [0, 5, 7, 0, 0, 3],
        "bid_depth": 0, "ask_depth": 0, "agent_id": 0, "agent_type": "x",
    })
    d = _daily_table(ticks)
    assert d.loc[0, ["open", "high", "low", "close"]].tolist() == [10.0, 12.0, 10.0, 12.0]
    assert d.loc[1, ["open", "high", "low", "close"]].tolist() == [11.0, 11.0, 11.0, 11.0]
    assert d["fundamental_close"].tolist() == [3.0, 6.0]
    assert d["n_trades"].tolist() == [3, 1] and d["volume"].tolist() == [12, 3]
    assert d["undefined_mid_ticks"].tolist() == [1, 2]


def test_day_without_any_mid_has_nan_close():
    ticks = pd.DataFrame({
        "tick": [0, 1], "day": [0, 0], "fundamental": [1.0, 1.0], "mid": [np.nan, np.nan],
        "n_trades": 0, "volume": 0, "bid_depth": 0, "ask_depth": 0, "agent_id": 0, "agent_type": "x",
    })
    d = _daily_table(ticks)
    assert math.isnan(d.loc[0, "close"]) and d.loc[0, "undefined_mid_ticks"] == 2


# -- conservation and constraints ------------------------------------------------


def test_cash_and_shares_are_conserved_and_never_negative(cfg):
    c = small_cfg(cfg)
    r = run_simulation(c, 4, 40)
    n = len(r.agents)
    assert r.agents["cash"].sum() == pytest.approx(n * c["agents"]["initial_cash"])
    assert r.agents["shares"].sum() == n * c["agents"]["initial_shares"]
    assert (r.agents["cash"] >= -1e-9).all() and (r.agents["shares"] >= 0).all()
    assert r.summary["n_trades"] > 0
    assert r.trades["quantity"].sum() == r.ticks["volume"].sum()


def test_fills_credited_to_both_parties(cfg):
    c = small_cfg(cfg)
    r = run_simulation(c, 6, 40)
    fills_from_trades = pd.concat([r.trades["buyer_agent_id"], r.trades["seller_agent_id"]]).value_counts()
    for _, row in r.agents.iterrows():
        assert row["n_fills"] == fills_from_trades.get(row["agent_id"], 0)


# -- baseline liquidity requirement -----------------------------------------------


def test_baseline_book_rarely_empties(cfg):
    """Gerald's Phase 1 condition: with the default configuration the
    mid-price should be undefined only rarely. Threshold 2% of ticks."""
    r = run_simulation(cfg, 0, 100)
    assert r.summary["undefined_mid_fraction"] < 0.02
    assert r.summary["days_without_close"] == 0


def test_plot_price_path_writes_file(cfg, tmp_path):
    from market import plot_price_path
    r = run_simulation(small_cfg(cfg), 0, 5)
    out = tmp_path / "fig" / "path.png"
    plot_price_path(r, out)
    assert out.exists() and out.stat().st_size > 0
