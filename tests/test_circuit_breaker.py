"""Tests for the Phase 5 market-wide circuit breaker (DESIGN_LOG P.3, P.4 and
"Phase 5 build" 5.5 to 5.8)."""

import copy

import pytest

from circuit_breaker import BreakerLevel, CircuitBreaker
from config import DEFAULT_CONFIG_PATH, load_config, validate_config
from market import Market

T = 100  # ticks per day in these unit tests


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


def nyse(halt=4, cutoff=9, reference=100.0):
    levels = [BreakerLevel(0.07, halt, True), BreakerLevel(0.13, halt, True), BreakerLevel(0.20, None, False)]
    return CircuitBreaker(levels, T, cutoff, reference)


# -- unit: levels, timing, once a day ----------------------------------------


@pytest.mark.parametrize("level, decline", [(1, 0.07), (2, 0.13), (3, 0.20)])
def test_each_level_fires_at_its_threshold_and_not_just_above_it(level, decline):
    cb = nyse()
    for lower in range(1, level):  # use up the lower levels so only this one can fire
        cb._fired_today[lower - 1] = True
    assert cb.check(10, 100.0 * (1 - decline) + 0.01) == []
    events = cb.check(11, 100.0 * (1 - decline))
    assert [e.level for e in events] == [level]


def test_a_fall_through_several_levels_fires_them_together():
    cb = nyse()
    events = cb.check(10, 85.0)  # 15% below: Levels 1 and 2
    assert [e.level for e in events] == [1, 2]
    assert cb.is_halted(11) and cb.is_halted(14) and not cb.is_halted(15)


def test_halt_covers_the_next_halt_ticks_ticks():
    cb = nyse(halt=4)
    (e,) = cb.check(20, 93.0)
    assert (e.halt_start, e.halt_end) == (21, 24)
    assert not cb.is_halted(20)
    assert all(cb.is_halted(t) for t in range(21, 25))
    assert not cb.is_halted(25)


def test_each_level_fires_at_most_once_per_day_and_resets_next_day():
    cb = nyse()
    assert len(cb.check(10, 92.0)) == 1
    assert cb.check(30, 92.0) == []  # Level 1 already used today
    assert cb.check(31, 101.0) == []
    assert cb.check(32, 92.0) == []
    cb.start_day(1, previous_close=None)  # reference kept at 100
    assert [e.level for e in cb.check(T + 10, 92.0)] == [1]


def test_levels_1_and_2_do_not_fire_in_the_last_9_ticks():
    cb = nyse()
    assert cb.check(T - 9, 85.0) == []  # position 91: inside the cut-off
    cb2 = nyse()
    assert [e.level for e in cb2.check(T - 10, 92.0)] == [1]  # position 90: allowed


def test_level_3_fires_late_in_the_day_and_halts_to_the_end_of_the_day():
    cb = nyse()
    events = cb.check(T - 5, 79.0)
    assert [e.level for e in events] == [3]  # Levels 1 and 2 are past their cut-off
    assert events[0].halt_end == T - 1
    assert all(cb.is_halted(t) for t in range(T - 4, T))
    assert not cb.is_halted(T)


def test_level_3_early_halts_the_whole_rest_of_the_day():
    cb = nyse()
    events = cb.check(5, 79.0)
    assert [e.level for e in events] == [1, 2, 3]
    assert all(cb.is_halted(t) for t in range(6, T)) and not cb.is_halted(T)


def test_halts_never_run_into_the_next_day():
    cb = nyse(halt=25)
    (e,) = cb.check(85, 92.0)
    assert e.halt_end == T - 1


def test_zero_halt_records_the_trigger_without_halting():
    cb = nyse(halt=0)
    (e,) = cb.check(10, 92.0)
    assert e.halt_end < e.halt_start
    assert not cb.is_halted(11)


def test_reference_is_previous_close_and_carries_over_a_day_without_close():
    cb = nyse(reference=100.0)
    cb.start_day(1, previous_close=120.0)
    assert cb.check(T + 1, 112.0) == []  # 6.7% below 120
    assert [e.level for e in cb.check(T + 2, 111.6)] == [1]  # 7% below 120
    cb.start_day(2, previous_close=None)
    assert cb.reference == 120.0


def test_undefined_mid_is_not_tested():
    cb = nyse()
    assert cb.check(10, None) == []
    assert cb.events == []


def test_invalid_levels_rejected():
    with pytest.raises(ValueError):
        CircuitBreaker([BreakerLevel(0.13, 4, True), BreakerLevel(0.07, 4, True)], T, 9, 100.0)
    with pytest.raises(ValueError):
        CircuitBreaker([BreakerLevel(1.2, 4, True)], T, 9, 100.0)
    with pytest.raises(ValueError):
        CircuitBreaker([BreakerLevel(0.07, 4, True)], T, T, 100.0)


# -- integration with the market ---------------------------------------------


def breaker_cfg(cfg, first_decline=0.07, halt=4, l3=0.20):
    c = copy.deepcopy(cfg)
    c["circuit_breaker"]["enabled"] = True
    c["circuit_breaker"]["levels"][0]["decline"] = first_decline
    c["circuit_breaker"]["levels"][0]["halt_ticks"] = halt
    c["circuit_breaker"]["levels"][1]["decline"] = max(0.13, first_decline + 0.01)
    c["circuit_breaker"]["levels"][2]["decline"] = l3
    return c


def test_market_uses_previous_close_as_reference(cfg):
    m = Market(breaker_cfg(cfg), 0)
    m.run(3)
    closes = m.collect().days["close"]
    assert m.breaker.reference == pytest.approx(closes.iloc[1])  # day 2 started from day 1's close


def test_no_submissions_or_trades_during_a_halt(cfg):
    # A 0.1% "Level 1" fires almost every day, giving many halts to check.
    r = Market(breaker_cfg(cfg, first_decline=0.001, halt=4), 0).run(30)
    halted = r.ticks[r.ticks["halted"]]
    assert len(r.halts) > 5 and len(halted) > 20
    assert (halted["order_sign"] == 0).all()
    assert (halted["n_trades"] == 0).all() and (halted["volume"] == 0).all()
    for _, e in r.halts.iterrows():  # every halted tick belongs to a recorded halt
        assert e["halt_end"] // 100 == e["tick"] // 100


def test_book_only_loses_orders_during_a_halt(cfg):
    """Apart from expiries and the drawn agents' cancellations, the book is
    unchanged through a halt: no order is added and none is filled."""
    m = Market(breaker_cfg(cfg, first_decline=0.001, halt=25), 1)
    checked = 0
    while checked < 3 and m.tick < 20 * 100:
        m.step()
        if m.breaker.is_halted(m.tick):
            snapshot = {o.order_id: o.remaining for o in m.book._orders.values() if o.is_active}
            while m.breaker.is_halted(m.tick):
                m.step()
                now = {o.order_id: o.remaining for o in m.book._orders.values() if o.is_active}
                assert set(now) <= set(snapshot)
                assert all(now[i] == snapshot[i] for i in now)
            checked += 1
    assert checked == 3


def test_level_3_halts_market_to_end_of_day_and_trading_resumes_next_day(cfg):
    c = breaker_cfg(cfg)
    c["circuit_breaker"]["levels"] = [
        {"decline": 0.001, "halt_ticks": "rest_of_day", "late_cutoff": False}]
    r = Market(c, 0).run(6)
    first = r.halts.iloc[0]
    day = int(first["day"])
    rest = r.ticks[(r.ticks["tick"] > first["tick"]) & (r.ticks["day"] == day)]
    assert rest["halted"].all()
    next_day = r.ticks[r.ticks["day"] == day + 1]
    assert not next_day["halted"].iloc[0]
    assert (next_day["order_sign"] != 0).any()


def test_breaker_off_matches_run_without_breaker_block(cfg):
    plain = copy.deepcopy(cfg)
    del plain["circuit_breaker"]
    a = Market(plain, 5).run(20)
    b = Market(cfg, 5).run(20)  # enabled: false in the default config
    assert a.ticks.equals(b.ticks)
    assert len(b.halts) == 0 and not b.ticks["halted"].any()


def test_halt_counts_reported_in_summary(cfg):
    r = Market(breaker_cfg(cfg, first_decline=0.001), 0).run(10)
    assert r.summary["n_halts_level1"] == float((r.halts["level"] == 1).sum()) > 0
    assert r.summary["halted_tick_fraction"] == pytest.approx(r.ticks["halted"].mean())


@pytest.mark.parametrize("path, bad", [
    (("enabled",), "yes"),
    (("late_cutoff_ticks",), 100),
    (("levels", 0, "decline"), 0.5),  # above Level 2
    (("levels", 0, "halt_ticks"), -1),
    (("levels", 2, "halt_ticks"), "all_day"),
    (("levels", 1, "late_cutoff"), "true"),
])
def test_invalid_breaker_config_rejected(cfg, path, bad):
    c = copy.deepcopy(cfg)
    block = c["circuit_breaker"]
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = bad
    with pytest.raises(ValueError):
        validate_config(c)
