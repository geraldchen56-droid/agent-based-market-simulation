"""Tests for the Phase 6 experiment: cells, configuration, caching, per-run
treatment outcomes, paired comparisons and the analysis driver."""

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

import experiments as ex
from config import DEFAULT_CONFIG_PATH, load_config, validate_config
from market import Market


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


def short(cfg, n_days=30, burn_in=10):
    c = copy.deepcopy(cfg)
    c["analysis"]["n_days"] = n_days
    c["analysis"]["burn_in_days"] = burn_in
    return c


CRASH = {"threshold": 0.15, "window_days": 20, "robustness_thresholds": [0.10, 0.20], "hill_tail_fraction": 0.05}


# -- cells and configuration ---------------------------------------------------------


def test_cells_follow_the_approved_design(cfg):
    cells = {c.name: c for c in ex.phase6_cells(cfg)}
    assert list(cells)[:2] == ["main_off", "main_on"]
    assert set(cells) == {"main_off", "main_on", "lambda_1", "lambda_1.5", "lambda_3", "halt_0", "halt_25",
                          "halt_rest_of_day", "threshold_5_10_15", "threshold_10_20_30"}
    assert cells["main_off"].n_seeds == cells["main_on"].n_seeds == cells["lambda_1"].n_seeds == 400
    for name in ("lambda_1.5", "lambda_3", "halt_0", "halt_25", "halt_rest_of_day", "threshold_5_10_15",
                 "threshold_10_20_30"):
        assert cells[name].n_seeds == 200
    assert not cells["main_off"].breaker and cells["main_on"].breaker
    assert all(cells[n].breaker is False for n in ("lambda_1", "lambda_1.5", "lambda_3"))
    assert all(cells[n].breaker for n in ("halt_0", "halt_25", "halt_rest_of_day", "threshold_5_10_15"))
    assert cells["lambda_3"].reference == "main_off" and cells["halt_25"].reference == "main_on"
    # Each robustness cell changes exactly one setting from the main specification.
    main_on = cells["main_on"]
    for name, field in (("halt_25", "halt_ticks"), ("threshold_10_20_30", "declines")):
        diff = [f for f in ("loss_aversion", "halt_ticks", "declines", "breaker")
                if getattr(cells[name], f) != getattr(main_on, f)]
        assert diff == [field]
    assert cells["lambda_1.5"].loss_aversion == 1.5 and cells["halt_rest_of_day"].halt_ticks == "rest_of_day"


def test_cell_config_sets_only_the_cell_settings(cfg):
    before = copy.deepcopy(cfg)
    cell = next(c for c in ex.phase6_cells(cfg) if c.name == "halt_rest_of_day")
    c = ex.cell_config(cfg, cell, 0.3)
    assert cfg == before  # the base configuration is not modified
    assert c["agents"]["loss_averse"]["share"] == 0.3
    assert c["agents"]["loss_averse"]["loss_aversion"] == 2.25
    assert c["circuit_breaker"]["enabled"] is True
    halts = [lv["halt_ticks"] for lv in c["circuit_breaker"]["levels"]]
    assert halts == ["rest_of_day", "rest_of_day", "rest_of_day"]
    thr = next(c_ for c_ in ex.phase6_cells(cfg) if c_.name == "threshold_5_10_15")
    c2 = ex.cell_config(cfg, thr, 0.0)
    assert [lv["decline"] for lv in c2["circuit_breaker"]["levels"]] == [0.05, 0.10, 0.15]
    assert [lv["halt_ticks"] for lv in c2["circuit_breaker"]["levels"]] == [4, 4, "rest_of_day"]
    validate_config(c2)
    off = ex.cell_config(cfg, next(c_ for c_ in ex.phase6_cells(cfg) if c_.name == "lambda_3"), 0.5)
    assert off["circuit_breaker"]["enabled"] is False and off["agents"]["loss_averse"]["loss_aversion"] == 3.0


def test_select_cells_rejects_unknown_names(cfg):
    cells = ex.phase6_cells(cfg)
    assert [c.name for c in ex.select_cells(cells, ["main_on"])] == ["main_on"]
    with pytest.raises(ValueError, match="unknown cell"):
        ex.select_cells(cells, ["main_maybe"])


def test_config_validation_of_phase6_keys(cfg):
    for path, value in (
        (("robustness", "n_seeds"), 0), (("robustness", "control_n_seeds"), -1),
        (("robustness", "thresholds"), [[0.2, 0.1]]), (("robustness", "thresholds"), [[1.5]]),
        (("breaker",), []), (("chunk",), 0),
    ):
        bad = copy.deepcopy(cfg)
        node = bad["experiments"]["loss_aversion"]
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            validate_config(bad)


# -- cache keys ------------------------------------------------------------------------


def key(c, cfg_):
    return ex.level_key(c, 600, 100, CRASH)


def test_identical_markets_share_a_cache_entry(cfg):
    cells = {c.name: c for c in ex.phase6_cells(cfg)}
    # A share of 0 has no loss-averse agent, so lambda cannot matter.
    keys = {n: key(ex.cell_config(cfg, cells[n], 0.0), cfg) for n in ("main_off", "lambda_1", "lambda_1.5", "lambda_3")}
    assert len(set(keys.values())) == 1
    # With the breaker off its thresholds and halt lengths cannot matter either.
    off = copy.deepcopy(cells["main_off"])
    assert key(ex.cell_config(cfg, off, 0.2), cfg) == key(
        ex.cell_config(cfg, cells["main_off"].__class__(**{**off.__dict__, "halt_ticks": 25}), 0.2), cfg)


def test_different_markets_do_not_share_a_cache_entry(cfg):
    cells = {c.name: c for c in ex.phase6_cells(cfg)}
    k = lambda n, s: key(ex.cell_config(cfg, cells[n], s), cfg)  # noqa: E731
    assert k("main_off", 0.2) != k("lambda_1", 0.2)  # lambda matters once agents are converted
    assert k("main_off", 0.2) != k("main_on", 0.2)
    assert k("main_on", 0.2) != k("halt_25", 0.2)
    assert k("main_on", 0.2) != k("threshold_5_10_15", 0.2)
    assert k("main_on", 0.0) != k("main_off", 0.0)  # the breaker can fire without any loss-averse agent
    assert k("main_off", 0.2) != k("main_off", 0.3)
    assert ex.level_key(ex.cell_config(cfg, cells["main_off"], 0.2), 600, 100, CRASH) != \
        ex.level_key(ex.cell_config(cfg, cells["main_off"], 0.2), 500, 100, CRASH)


# -- one run ---------------------------------------------------------------------------


def test_share_zero_run_equals_the_baseline_run(cfg):
    c = short(cfg)
    base = ex.run_one((c, 3, 30, 10, CRASH, False))["moments"]
    cell = next(x for x in ex.phase6_cells(c) if x.name == "main_off")
    treated0 = ex.run_one((ex.cell_config(c, cell, 0.0), 3, 30, 10, CRASH, False))["moments"]
    for k in ("volatility", "excess_kurtosis", "max_drawdown", "n_crashes", "undefined_mid_fraction",
              "mean_abs_mispricing"):
        assert treated0[k] == base[k] or (math.isnan(base[k]) and math.isnan(treated0[k]))
    assert treated0["n_loss_averse"] == 0 and treated0["la_shares_held_mean"] == 0.0
    assert treated0["la_order_share"] == 0.0 and math.isnan(treated0["la_order_rate"])
    assert treated0["n_halts_level1"] == treated0["n_halts_level2"] == treated0["n_halts_level3"] == 0.0


def test_run_one_records_the_loss_averse_holdings_and_orders(cfg):
    c = short(cfg, 40, 10)
    cell = next(x for x in ex.phase6_cells(c) if x.name == "main_on")
    out = ex.run_one((ex.cell_config(c, cell, 0.5), 1, 40, 10, CRASH, False))
    m = out["moments"]
    assert m["n_loss_averse"] == 25
    for k in ("la_shares_held_start", "la_shares_held_mean", "la_shares_held_end", "la_order_share",
              "halted_tick_fraction", "loss_averse_trend_follower_wealth_share_end"):
        assert 0.0 <= m[k] <= 1.0
    assert 0.0 <= m["la_order_rate"] <= 1.0
    # Start-of-window share of shares cannot exceed the headcount share of all agents by much: the endowment
    # is equal and the agents have traded for 10 days.
    assert m["la_shares_held_start"] < 0.5
    # The four types' wealth shares sum to one at both dates.
    for when in ("start", "end"):
        assert sum(m[f"{t}_wealth_share_{when}"] for t in ex.ALL_TYPES) == pytest.approx(1.0)
    assert "loss_averse_trend_follower_net_per_day_all" in m


def test_la_holdings_share_of_all_shares():
    class A:
        def __init__(self, s):
            self.shares = s
    assert ex.la_holdings([A(10), A(30)], 400) == pytest.approx(0.1)
    assert ex.la_holdings([], 400) == 0.0
    assert ex.la_holdings([A(5)], 0) == 0.0


def test_total_shares_are_conserved_so_the_holdings_denominator_is_fixed(cfg):
    c = short(cfg, 10, 2)
    c["agents"]["loss_averse"]["share"] = 0.5
    m = Market(c, 0)
    total = sum(a.shares for a in m.agents)
    for _ in range(300):
        m.step()
    assert sum(a.shares for a in m.agents) == total


def test_treatment_outcomes_from_synthetic_ticks():
    ticks = pd.DataFrame({
        "day": [0, 0, 1, 1, 1, 2, 2, 2],
        "agent_type": ["noise_trader", ex.LA_TYPE, ex.LA_TYPE, "noise_trader", "fundamentalist",
                       ex.LA_TYPE, "noise_trader", "noise_trader"],
        "order_sign": [1, -1, -1, 1, 0, 0, 1, -1],
        "halted": [False, False, True, True, False, False, False, False],
    })
    halts = pd.DataFrame({"level": [1, 2, 1, 3], "day": [0, 1, 1, 2]})
    o = ex.treatment_outcomes(ticks, halts, burn_in=1)  # analyse days 1 and 2
    # days 1-2: orders by sign != 0 -> rows 2, 3, 6, 7 = 4 orders, LA sent 1 (row 2); LA activations = 2 (rows 2, 5)
    assert o["la_order_share"] == pytest.approx(1 / 4)
    assert o["la_order_rate"] == pytest.approx(1 / 2)
    assert o["halted_tick_fraction"] == pytest.approx(2 / 6)
    assert (o["n_halts_level1"], o["n_halts_level2"], o["n_halts_level3"]) == (1.0, 1.0, 1.0)
    assert o["halt_days"] == 2.0
    empty = ex.treatment_outcomes(ticks, halts.iloc[0:0], burn_in=0)
    assert empty["n_halts_level1"] == 0.0 and empty["halt_days"] == 0.0


# -- caching ---------------------------------------------------------------------------


def test_run_level_resumes_from_the_cache_and_matches_a_fresh_run(cfg, tmp_path):
    c = short(cfg, 20, 5)
    cell = next(x for x in ex.phase6_cells(c) if x.name == "main_on")
    level = ex.cell_config(c, cell, 0.2)
    first = ex.run_level(level, range(3), 20, 5, CRASH, tmp_path, None, chunk=2, verbose=False)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert sorted(json.loads(files[0].read_text())) == ["0", "1", "2"]
    # A larger request reuses seeds 0-2 and runs only 3-4; a smaller one runs nothing.
    calls = []
    real = ex.run_one
    try:
        ex.run_one = lambda job: calls.append(job[1]) or real(job)  # type: ignore[assignment]
        again = ex.run_level(level, range(5), 20, 5, CRASH, tmp_path, None, chunk=2, verbose=False)
        assert calls == [3, 4]
        calls.clear()
        ex.run_level(level, range(2), 20, 5, CRASH, tmp_path, None, chunk=2, verbose=False)
        assert calls == []
    finally:
        ex.run_one = real
    fresh = [real((level, s, 20, 5, CRASH, False)) for s in range(5)]
    for a, b in zip(again, fresh):
        assert json.dumps(a, sort_keys=True) == json.dumps(json.loads(json.dumps(b)), sort_keys=True)
    assert json.dumps(again[:3]) == json.dumps(first)


def test_equivalent_cells_are_simulated_once(cfg, tmp_path):
    c = short(cfg, 15, 5)
    cells = {x.name: x for x in ex.phase6_cells(c)}
    calls = []
    real = ex.run_one
    try:
        ex.run_one = lambda job: calls.append(job[1]) or real(job)  # type: ignore[assignment]
        for n in ("main_off", "lambda_1", "lambda_3"):  # share 0: the same market
            ex.run_level(ex.cell_config(c, cells[n], 0.0), range(2), 15, 5, CRASH, tmp_path, None, verbose=False)
    finally:
        ex.run_one = real
    assert calls == [0, 1]


# -- paired comparisons ----------------------------------------------------------------


def test_paired_effect_recovers_a_known_difference():
    rng = np.random.default_rng(1)
    y = rng.poisson(2.0, 400).astype(float)
    x = y + 1.0 + rng.normal(0, 0.1, 400)
    e = ex.paired_effect(x, y, n_boot=500, seed=0)
    assert e["diff"] == pytest.approx(1.0, abs=0.05)
    assert e["diff_lo"] < e["diff"] < e["diff_hi"]
    assert e["diff_hi"] - e["diff_lo"] < 0.05
    assert e["ratio"] == pytest.approx(x.mean() / y.mean())
    assert e["ratio_lo"] < e["ratio"] < e["ratio_hi"] and e["n_pairs"] == 400


def test_paired_effect_pairs_matter():
    # Same marginals, different pairing: the paired CI is far narrower than an unpaired one would be.
    rng = np.random.default_rng(2)
    base = rng.normal(0, 5, 200)
    e = ex.paired_effect(base + 0.5, base, n_boot=500)
    assert e["diff_hi"] - e["diff_lo"] < 1e-9 + 0.01
    assert e["diff"] == pytest.approx(0.5)


def test_paired_effect_handles_nan_and_zero_denominators():
    e = ex.paired_effect(np.array([1.0, np.nan, 3.0]), np.array([0.0, 5.0, 0.0]), n_boot=200)
    assert e["n_pairs"] == 2 and e["diff"] == pytest.approx(2.0)
    assert math.isnan(ex.paired_effect(np.zeros(5), np.zeros(5), n_boot=50)["ratio"])
    empty = ex.paired_effect(np.array([np.nan]), np.array([1.0]), n_boot=10)
    assert empty["n_pairs"] == 0 and math.isnan(empty["diff"])


def _rows(cell, offset, seeds, shares=(0.0, 0.5)):
    return pd.DataFrame([{"cell": cell, "share": s, "seed": k, "crashes_per_1000_days": k % 3 + 10 * s + offset}
                         for s in shares for k in seeds])


def test_paired_by_share_aligns_seeds_and_pools_within_seed():
    a, b = _rows("a", 2.0, range(6)), _rows("b", 0.0, range(3, 9))  # overlap = seeds 3, 4, 5
    t = ex.paired_by_share(a, b, ["crashes_per_1000_days"], n_boot=100)
    assert set(t["n_pairs"]) == {3}
    assert np.allclose(t["diff"], 2.0)
    pooled = t[t["share"].isna()]
    assert len(pooled) == 1 and pooled.iloc[0]["diff"] == pytest.approx(2.0)
    assert sorted(t["share"].dropna()) == [0.0, 0.5]


def test_holdings_and_halts_tables():
    summary = pd.DataFrame({
        "cell": ["main_off"] * 2, "group": ["main"] * 2, "share": [0.0, 0.5], "n_loss_averse_mean": [0.0, 25.0],
        "undefined_mid_fraction_mean": [0.01, 0.01],
        **{f"{c}_{s}": [0.1, 0.2] for c in ex.HOLDINGS_COLUMNS[1:] for s in ("mean", "lo", "hi")}})
    h = ex.p6_holdings(summary, n_agents=200, n_trend_followers=50)
    assert list(h["headcount_share_of_trend_followers"]) == [0.0, 0.5]
    assert list(h["headcount_share_of_all_agents"]) == [0.0, 0.125]
    by_seed = pd.DataFrame({"cell": ["main_on"] * 4, "breaker": [1] * 4, "share": [0.0] * 4, "seed": range(4),
                            "n_halts_level1": [0, 1, 2, 0], "n_halts_level2": [0, 0, 1, 0],
                            "n_halts_level3": [0, 0, 0, 0], "halt_days": [0, 1, 2, 0],
                            "halted_tick_fraction": [0.0, 0.01, 0.03, 0.0]})
    t = ex.p6_halts(summary, by_seed)
    assert t.loc[0, "halts_level1_mean"] == pytest.approx(0.75)
    assert t.loc[0, "halts_total_mean"] == pytest.approx(1.0)
    assert t.loc[0, "share_of_runs_with_a_halt"] == pytest.approx(0.5)


# -- regression helpers ----------------------------------------------------------------


def test_fast_knot_bootstrap_matches_the_slow_path():
    rng = np.random.default_rng(0)
    shares = np.repeat([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 60)
    counts = rng.poisson(np.exp(-1.5 + 4.0 * np.maximum(0, shares - 0.3)))
    df = pd.DataFrame({"share": shares, "seed": np.tile(np.arange(60), 6), "n_crashes": counts})
    fast = ex.regression_analysis(df, n_boot=40, seed=3)["hinge_knot_bootstrap"]
    # Unbalance the design by dropping one row of the lowest level: the slow path is used.
    odd = df.drop(index=0)
    slow = ex.regression_analysis(odd, n_boot=40, seed=3)["hinge_knot_bootstrap"]
    assert set(fast["distribution"]) == set(slow["distribution"]) and abs(sum(fast["distribution"].values()) - 1) < 1e-9
    assert abs(fast["median"] - slow["median"]) <= 0.2  # same data up to one row, so close
    # And the fast path equals a direct re-implementation with the same draws.
    seeds = df["seed"].unique()
    knots = np.unique(shares)[1:-1]
    g = np.random.default_rng(3)
    draws = []
    for _ in range(40):
        pick = g.choice(seeds, size=len(seeds), replace=True)
        sub = pd.concat([df[df["seed"] == p] for p in pick])
        ll = [ex.fit_count_model(sub["share"].to_numpy(float), sub["n_crashes"].to_numpy(float), "poisson", "hinge",
                                 float(k), with_se=False)["loglik"] for k in knots]
        draws.append(float(knots[int(np.argmax(ll))]))
    assert fast["median"] == float(np.median(draws))


def test_p6_regressions_headline_uses_liquid_levels_and_all_levels_is_the_check():
    rng = np.random.default_rng(1)
    shares = np.repeat([0.0, 0.25, 0.5], 80)
    df = pd.DataFrame({"share": shares, "seed": np.tile(np.arange(80), 3),
                       "n_crashes": rng.poisson(np.exp(-1 + 2 * shares)), "n_crashes_thr10": rng.poisson(1.0, 240)})
    summary = pd.DataFrame({"share": [0.0, 0.25, 0.5], "liquid": [True, True, False]})
    ex_cfg = {"overdispersion_limit": 1.5, "bootstrap": {"seed": 0}, "knot_bootstrap": 10}
    r = ex.p6_regressions(df, summary, ex_cfg, 0.02, full=False)
    assert r["liquid_levels"] == [0.0, 0.25] and r["all_levels"] == [0.0, 0.25, 0.5]
    assert r["headline_liquid"]["poisson_linear"]["n"] == 160 and r["check_all_levels"]["poisson_linear"]["n"] == 240
    thr = ex.p6_regressions(df, summary, ex_cfg, 0.02, full=False, count_col="n_crashes_thr10")
    assert thr["count"] == "n_crashes_thr10"
    full = ex.p6_regressions(df, pd.DataFrame({"share": [0.0, 0.25, 0.5], "liquid": [True] * 3}), ex_cfg, 0.02, True)
    assert "hinge" in full["headline_liquid"] and full["headline_liquid"] is full["check_all_levels"]


# -- the whole pipeline on a miniature design ------------------------------------------


@pytest.fixture(scope="module")
def mini(cfg, tmp_path_factory):
    c = short(cfg, 25, 5)
    lx = c["experiments"]["loss_aversion"]
    lx.update(n_seeds=6, shares=[0.0, 0.25, 0.5], chunk=3, knot_bootstrap=5, bootstrap={"n_boot": 100, "seed": 0})
    lx["robustness"].update(n_seeds=4, control_n_seeds=6)
    out = tmp_path_factory.mktemp("phase6")
    return c, out


def test_collect_refuses_an_incomplete_cache(mini):
    c, out = mini
    with pytest.raises(RuntimeError, match="missing"):
        ex.collect_phase6(c, out)


def test_full_pipeline_on_a_miniature_design(mini):
    c, out = mini
    ex.run_phase6_cells(c, out, workers=1, verbose=False)
    res = ex.analyse_phase6(c, out, verbose=False)
    for name in ("by_seed_main", "by_seed_robustness", "crashes_main", "summary", "holdings", "halts",
                 "breaker_effect", "loss_aversion_effect", "share_contrast", "robustness_paired",
                 "crash_thresholds"):
        assert (out / f"phase6_{name}.csv").exists(), name
    for name in ("crash_rate_vs_share", "breaker_effect", "holdings", "halts", "robustness"):
        assert (out / f"phase6_{name}.png").stat().st_size > 1000
    reg = json.loads((out / "phase6_regression.json").read_text())
    assert {"main_off", "main_on", "lambda_1", "halt_25", "threshold_10_20_30"} <= set(reg)
    assert "crashes_thr10" in reg["main_off"] and "crashes_thr10" not in reg["lambda_1"]
    main = pd.read_csv(out / "phase6_by_seed_main.csv")
    rob = pd.read_csv(out / "phase6_by_seed_robustness.csv")
    assert len(main) == 2 * 3 * 6 and set(main["cell"]) == {"main_off", "main_on"}
    n = {"lambda_1": 6, "lambda_1.5": 4, "lambda_3": 4, "halt_0": 4, "halt_25": 4, "halt_rest_of_day": 4,
         "threshold_5_10_15": 4, "threshold_10_20_30": 4}
    assert {k: int((rob["cell"] == k).sum()) for k in n} == {k: v * 3 for k, v in n.items()}
    # The main cells' runs are paired by seed: the same seeds at every share and with the breaker on and off.
    assert main.groupby(["cell", "share"])["seed"].apply(lambda s: sorted(s)).apply(tuple).nunique() == 1
    # The breaker-off share-0 cell is the baseline market, whatever lambda: control and main agree exactly.
    a = main[(main["cell"] == "main_off") & (main["share"] == 0.0)].set_index("seed")
    b = rob[(rob["cell"] == "lambda_1") & (rob["share"] == 0.0)].set_index("seed").loc[a.index]
    assert np.allclose(a["volatility"], b["volatility"], equal_nan=True)
    # Breaker effect table: one pooled row per outcome, and per-share rows for the three shares.
    eff = pd.read_csv(out / "phase6_breaker_effect.csv")
    assert eff["share"].isna().sum() == len(ex.P6_EFFECT_OUTCOMES)
    assert eff[eff["outcome"] == "crashes_per_1000_days"]["share"].notna().sum() == 3
    # With no loss-averse agent at share 0 the loss-aversion effect is exactly zero.
    la = pd.read_csv(out / "phase6_loss_aversion_effect.csv")
    z = la[(la["outcome"] == "volatility") & (la["share"] == 0.0)].iloc[0]
    assert z["diff"] == 0.0
    halts = pd.read_csv(out / "phase6_halts.csv")
    assert set(halts["cell"]) == {"main_on", "halt_0", "halt_25", "halt_rest_of_day", "threshold_5_10_15",
                                  "threshold_10_20_30"}
    assert res["holdings"]["headcount_share_of_trend_followers"].round(2).tolist() == [0.0, 0.26, 0.5] * 2


def test_rerunning_the_miniature_design_uses_only_the_cache(mini):
    c, out = mini
    calls = []
    real = ex.run_one
    try:
        ex.run_one = lambda job: calls.append(job) or real(job)  # type: ignore[assignment]
        ex.run_phase6_cells(c, out, workers=1, verbose=False)
    finally:
        ex.run_one = real
    assert calls == []


def test_linear_only_fits_use_the_negative_binomial_when_overdispersed():
    rng = np.random.default_rng(4)
    shares = np.repeat([0.0, 0.25, 0.5], 200)
    lam = np.exp(-0.5 + shares) * rng.gamma(0.5, 2.0, len(shares))  # strongly overdispersed
    df = pd.DataFrame({"share": shares, "seed": np.tile(np.arange(200), 3), "n_crashes": rng.poisson(lam)})
    summary = pd.DataFrame({"share": [0.0, 0.25, 0.5], "liquid": [True] * 3})
    ex_cfg = {"overdispersion_limit": 1.5, "bootstrap": {"seed": 0}, "knot_bootstrap": 10}
    r = ex.p6_regressions(df, summary, ex_cfg, 0.02, full=False)["headline_liquid"]
    assert r["poisson_linear"]["dispersion"] > 1.5
    assert r["family_used"] == "negative_binomial" and "negative_binomial_linear" in r
    nb, po = r["negative_binomial_linear"], r["poisson_linear"]
    width = lambda f: f["rate_ratio_per_10pp_ci"][1] - f["rate_ratio_per_10pp_ci"][0]  # noqa: E731
    assert width(nb) > width(po)
