"""Tests for the Phase 4 sweep and analysis code (experiments.py)."""

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

import experiments as ex
from config import DEFAULT_CONFIG_PATH, load_config, validate_config


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


# -- population -----------------------------------------------------------------


def test_main_sweep_replaces_fundamentalists_one_for_one(cfg):
    for share, n_tf in [(0.0, 0), (0.05, 5), (0.5, 50), (0.6, 60)]:
        c = ex.population_for_share(cfg, share, "fundamentalist")
        a = c["agents"]
        assert a["trend_follower"]["count"] == n_tf
        assert a["fundamentalist"]["count"] == 100 - n_tf
        assert a["noise_trader"]["count"] == 100
    assert ex.population_for_share(cfg, 0.5, "fundamentalist")["agents"] == cfg["agents"]  # baseline


def test_robustness_sweep_replaces_noise_traders_keeping_fundamentalists(cfg):
    c = ex.population_for_share(cfg, 0.3, "noise_trader")
    a = c["agents"]
    assert (a["fundamentalist"]["count"], a["trend_follower"]["count"], a["noise_trader"]["count"]) == (50, 30, 70)


def test_population_for_share_rejects_bad_input(cfg):
    with pytest.raises(ValueError):
        ex.population_for_share(cfg, 1.5, "fundamentalist")
    with pytest.raises(ValueError):
        ex.population_for_share(cfg, 0.5, "chartist")
    c = copy.deepcopy(cfg)
    c["agents"]["noise_trader"]["count"] = 10
    with pytest.raises(ValueError, match="negative"):
        ex.population_for_share(c, 0.5, "noise_trader")


def test_population_does_not_touch_calibrated_parameters(cfg):
    c = ex.population_for_share(cfg, 0.2, "fundamentalist")
    for t in ex.AGENT_TYPES:
        for k, v in cfg["agents"][t].items():
            if k != "count":
                assert c["agents"][t][k] == v


# -- per-run reductions -----------------------------------------------------------


def test_daily_net_demand_signs_and_pivot():
    ticks = pd.DataFrame({
        "day": [0, 0, 0, 1, 1],
        "agent_type": ["fundamentalist", "trend_follower", "fundamentalist", "noise_trader", "trend_follower"],
        "order_sign": [1, -1, 0, 1, -1],
        "order_quantity": [10, 4, 0, 3, 7],
    })
    net = ex.daily_net_demand(ticks)
    assert list(net.columns) == list(ex.AGENT_TYPES)
    assert net.loc[0, "fundamentalist"] == 10 and net.loc[0, "trend_follower"] == -4
    assert net.loc[0, "noise_trader"] == 0 and net.loc[1, "noise_trader"] == 3
    assert net.loc[1, "trend_follower"] == -7


def test_mean_abs_mispricing():
    closes = np.array([100.0, np.nan, 110.0])
    fund = np.array([100.0, 100.0, 100.0])
    # NaN close forward filled to 100 -> |log 1| = 0; last day log 1.1.
    assert ex.mean_abs_mispricing(closes, fund) == pytest.approx(math.log(1.1) / 3)
    assert math.isnan(ex.mean_abs_mispricing(np.array([np.nan]), np.array([1.0])))


def test_crash_records_find_peak_trough_and_demand():
    p = np.full(60, 100.0)
    p[20:26] = [95, 90, 85, 80, 78, 82]  # 22% fall from day 19 (100) to day 24 (78)
    p[26:] = 85.0
    f = np.full(60, 100.0)
    f[20:] = 95.0  # fundamental fell 5% at the start of the crash
    net = pd.DataFrame({t: np.zeros(60) for t in ex.AGENT_TYPES})
    net.loc[20:24, "trend_follower"] = -10.0
    net.loc[20:24, "fundamentalist"] = 4.0
    recs = ex.crash_records(p, f, net, threshold=0.15, window=20)
    assert len(recs) == 1
    r = recs[0]
    assert r["peak_day"] == 19 and r["trough_day"] == 24 and r["duration_days"] == 5
    assert r["drawdown"] == pytest.approx(0.22)
    assert r["dlog_price"] == pytest.approx(math.log(0.78))
    assert r["dlog_fundamental"] == pytest.approx(math.log(0.95))
    assert r["trend_follower_net_per_day"] == pytest.approx(-50 / 6)
    assert r["fundamentalist_net_per_day"] == pytest.approx(20 / 6)
    assert r["trend_follower_net_lead_per_day"] == pytest.approx(-30 / 4)  # days 19-22
    assert ex.crash_records(np.full(60, 100.0), f, net, 0.15, 20) == []


def test_crash_records_align_when_the_first_closes_are_undefined():
    """Leading days with no defined close are dropped by the detector; the
    records must still be dated on the caller's day index."""
    p = np.full(60, 100.0)
    p[:3] = np.nan
    p[20:26] = [95, 90, 85, 80, 78, 82]
    p[26:] = 85.0
    f = np.full(60, 100.0)
    net = pd.DataFrame({t: np.zeros(60) for t in ex.AGENT_TYPES})
    recs = ex.crash_records(p, f, net, threshold=0.15, window=20)
    assert len(recs) == 1
    assert recs[0]["peak_day"] == 19 and recs[0]["trough_day"] == 24
    assert recs[0]["dlog_price"] == pytest.approx(math.log(0.78))
    assert ex.crash_records(np.full(60, np.nan), f, net, 0.15, 20) == []


# -- summaries and CIs ------------------------------------------------------------


def test_bootstrap_ci_is_seeded_and_brackets_the_mean():
    x = np.arange(1, 51, dtype=float)
    lo, hi = ex.bootstrap_ci(x, n_boot=500, seed=3)
    assert lo < x.mean() < hi
    assert (lo, hi) == ex.bootstrap_ci(x, n_boot=500, seed=3)
    assert hi - lo == pytest.approx(2 * 1.96 * x.std(ddof=1) / math.sqrt(50), rel=0.25)
    assert all(math.isnan(v) for v in ex.bootstrap_ci(np.array([np.nan])))


def test_summarise_one_row_per_share_with_counts_and_ci():
    rng = np.random.default_rng(0)
    rows = []
    for share in (0.0, 0.5):
        for seed in range(30):
            rows.append({"share": share, "seed": seed, "fundamentalist": 100, "trend_follower": int(100 * share),
                         "noise_trader": 100, "n_crashes": rng.poisson(2 + 6 * share),
                         "volatility": rng.normal(0.01, 0.001)})
    out = ex.summarise(pd.DataFrame(rows), outcomes=["n_crashes", "volatility"], n_boot=300)
    assert list(out["share"]) == [0.0, 0.5] and list(out["n_seeds"]) == [30, 30]
    assert out.loc[1, "n_crashes_mean"] > out.loc[1, "n_crashes_lo"] > out.loc[0, "n_crashes_hi"]
    assert out.loc[0, "trend_follower"] == 0 and out.loc[1, "trend_follower"] == 50


# -- regressions ------------------------------------------------------------------


def synthetic_counts(b, n_per_level=60, seed=1, alpha=0.0, levels=np.linspace(0, 0.6, 13)):
    rng = np.random.default_rng(seed)
    s = np.repeat(levels, n_per_level)
    mu = np.exp(math.log(3.0) + b * s)
    if alpha > 0:
        lam = rng.gamma(1 / alpha, alpha * mu)
        y = rng.poisson(lam)
    else:
        y = rng.poisson(mu)
    return s, y.astype(float)


def test_poisson_fit_recovers_slope_and_rate_ratio():
    s, y = synthetic_counts(b=2.0)
    fit = ex.fit_count_model(s, y, "poisson", "linear")
    assert fit["converged"]
    assert fit["coef"]["share"] == pytest.approx(2.0, abs=0.3)
    assert fit["rate_ratio_per_10pp"] == pytest.approx(math.exp(0.2), rel=0.05)
    assert fit["share_p"] < 1e-6 and 0.7 < fit["dispersion"] < 1.3
    assert fit["coef"]["share"] - 1.96 * fit["se"]["share"] < 2.0 < fit["coef"]["share"] + 1.96 * fit["se"]["share"]


def test_negative_binomial_fit_detects_overdispersion():
    s, y = synthetic_counts(b=1.5, alpha=0.5, seed=4)
    pois = ex.fit_count_model(s, y, "poisson", "linear")
    assert pois["dispersion"] > 1.5
    nb = ex.fit_count_model(s, y, "negative_binomial", "linear")
    assert nb["converged"] and 0.2 < nb["alpha"] < 1.0
    assert nb["coef"]["share"] == pytest.approx(1.5, abs=0.5)
    assert nb["loglik"] > pois["loglik"]
    assert nb["se"]["share"] > pois["se"]["share"]  # NB widens the interval


def test_hinge_model_finds_the_knot():
    rng = np.random.default_rng(7)
    levels = np.linspace(0, 0.6, 13)
    s = np.repeat(levels, 80)
    eta = math.log(2.0) + 0.5 * s + 6.0 * np.maximum(0.0, s - 0.35)
    y = rng.poisson(np.exp(eta)).astype(float)
    df = pd.DataFrame({"share": s, "n_crashes": y, "seed": np.tile(np.arange(80), 13)})
    reg = ex.regression_analysis(df, n_boot=30)
    assert reg["family_used"] in ("poisson", "negative_binomial")
    assert reg["hinge"]["knot"] in (0.3, 0.35, 0.4)
    assert reg["acceleration"]["detected"] is True
    assert reg["acceleration"]["slope_after"] > reg["acceleration"]["slope_before"]
    assert reg["lr_hinge"]["statistic"] > reg["lr_quadratic"]["statistic"] * 0  # both computed
    assert 0.25 <= reg["hinge_knot_bootstrap"]["median"] <= 0.45


def test_linear_data_shows_no_acceleration():
    s, y = synthetic_counts(b=1.0, n_per_level=40, seed=11)
    df = pd.DataFrame({"share": s, "n_crashes": y, "seed": np.tile(np.arange(40), 13)})
    reg = ex.regression_analysis(df, n_boot=20)
    assert reg["lr_hinge"]["statistic"] < 12  # no strong break in linear data
    assert "poisson_linear" in reg and reg["poisson_linear"]["rate_ratio_per_10pp"] == pytest.approx(math.exp(0.1), rel=0.1)


def test_design_matrices():
    s = np.array([0.0, 0.2, 0.4])
    assert ex._design(s, "linear").shape == (3, 2)
    assert ex._design(s, "quadratic")[:, 2] == pytest.approx(s * s)
    assert ex._design(s, "hinge", 0.2)[:, 2] == pytest.approx([0, 0, 0.2])
    with pytest.raises(ValueError):
        ex._design(s, "hinge")
    with pytest.raises(ValueError):
        ex._design(s, "cubic")


# -- mechanism and realism ----------------------------------------------------------


def test_mechanism_table_fractions_and_amplification():
    by_seed = pd.DataFrame({"share": [0.2] * 3, "seed": [0, 1, 2],
                            **{f"{t}_net_per_day_all": [0.0] * 3 for t in ex.AGENT_TYPES}})
    crashes = pd.DataFrame([
        dict(share=0.2, seed=0, dlog_price=-0.2, dlog_fundamental=-0.05, dlog_fundamental_pre=0.0, duration_days=5,
             fundamentalist_net_per_day=3.0, trend_follower_net_per_day=-8.0, noise_trader_net_per_day=0.0,
             fundamentalist_net_lead_per_day=2.0, trend_follower_net_lead_per_day=-9.0, noise_trader_net_lead_per_day=0.0),
        dict(share=0.2, seed=1, dlog_price=-0.18, dlog_fundamental=0.01, dlog_fundamental_pre=0.0, duration_days=7,
             fundamentalist_net_per_day=1.0, trend_follower_net_per_day=-4.0, noise_trader_net_per_day=0.0,
             fundamentalist_net_lead_per_day=1.0, trend_follower_net_lead_per_day=-4.0, noise_trader_net_lead_per_day=0.0),
    ])
    t = ex.mechanism_table(crashes, by_seed, n_boot=50)
    assert len(t) == 1 and t.loc[0, "n_crashes"] == 2
    assert t.loc[0, "frac_fundamental_fell"] == 0.5
    assert t.loc[0, "frac_trend_followers_net_sellers"] == 1.0
    assert t.loc[0, "frac_shock_amplified_pattern"] == 0.5
    assert t.loc[0, "amplification_ratio"] == pytest.approx((-0.19) / (-0.02))
    assert t.loc[0, "trend_follower_net_per_day_lo"] <= -6.0 <= t.loc[0, "trend_follower_net_per_day_hi"]
    empty = ex.mechanism_table(crashes.iloc[:0], by_seed, n_boot=5)
    assert empty.loc[0, "n_crashes"] == 0


def test_stylised_fact_flags_use_se_tolerance():
    targets = {"moments": {k: 0.0 for k in ex.metrics.CALIBRATION_MOMENTS},
               "se": {k: 1.0 for k in ex.metrics.CALIBRATION_MOMENTS}}
    rows = []
    for share, gap, undef in [(0.0, 1.0, 0.01), (0.5, 4.0, 0.01), (0.6, 1.0, 0.05)]:
        row = {"share": share, "undefined_mid_fraction_mean": undef}
        row.update({f"{k}_mean": gap for k in ex.metrics.CALIBRATION_MOMENTS})
        rows.append(row)
    flags = ex.stylised_fact_flags(pd.DataFrame(rows), targets, tolerance_se=3.0, max_undefined_mid=0.02)
    assert list(flags["matches_sp500"]) == [True, False, False]
    assert list(flags["n_moments_matched"]) == [7, 0, 7]
    assert list(flags["ok_undefined_mid"]) == [True, True, False]


# -- config and end-to-end ------------------------------------------------------------


@pytest.mark.parametrize("path, bad", [
    (("experiments", "trend_follower_share", "n_seeds"), 0),
    (("experiments", "trend_follower_share", "main", "replace"), "chartist"),
    (("experiments", "trend_follower_share", "main", "shares"), [1.5]),
    (("experiments", "trend_follower_share", "robustness", "shares"), []),
    (("experiments", "trend_follower_share", "overdispersion_limit"), -1),
])
def test_experiment_config_validation(cfg, path, bad):
    c = copy.deepcopy(cfg)
    block = c
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = bad
    with pytest.raises(ValueError):
        validate_config(c)


def _tiny_cfg(cfg, tmp_path=None):
    """A small, fast configuration for end-to-end runs; writes stand-in real
    moments to ``tmp_path`` when given."""
    c = copy.deepcopy(cfg)
    c["time"]["ticks_per_day"] = 20
    c["agents"]["noise_trader"]["order_lifetime_ticks"] = 10
    c["agents"]["fundamentalist"]["count"] = 10
    c["agents"]["trend_follower"]["count"] = 10
    c["agents"]["noise_trader"]["count"] = 20
    c["analysis"]["n_days"] = 80
    c["analysis"]["burn_in_days"] = 10
    e = c["experiments"]["trend_follower_share"]
    e["main"]["shares"] = [0.0, 0.5, 1.0]
    e["robustness"]["shares"] = [0.0, 0.5]
    e["bootstrap"]["n_boot"] = 50
    e["knot_bootstrap"] = 5
    e["example_shares"] = [0.0, 1.0]
    if tmp_path is not None:
        (tmp_path / "real_moments.json").write_text(json.dumps({
            "moments": {k: 0.0 for k in ex.metrics.CALIBRATION_MOMENTS},
            "se": {k: 1.0 for k in ex.metrics.CALIBRATION_MOMENTS},
            "drawdowns": {"crashes_per_1000_days": 0.77, "max_drawdown": 0.57}}))
    return c


def test_phase4_smoke_run_writes_all_outputs(cfg, tmp_path):
    c = _tiny_cfg(cfg, tmp_path)
    e = c["experiments"]["trend_follower_share"]
    sweeps = ex.run_phase4(c, tmp_path, workers=1, n_seeds=3, verbose=False)
    for name in ("main", "robustness"):
        for f in ("by_seed", "crashes", "mechanism", "stylised_facts"):
            assert (tmp_path / f"phase4_{f}_{name}.csv").exists()
        assert (tmp_path / f"phase4_{name}.csv").exists()
        assert (tmp_path / f"phase4_regression_{name}.json").exists()
        by_seed = sweeps[name]["by_seed"]
        assert len(by_seed) == 3 * len(e[name]["shares"])
        assert set(by_seed["seed"]) == {0, 1, 2}  # common random numbers
        assert by_seed["mean_abs_mispricing"].notna().all()
    main = sweeps["main"]["by_seed"]
    assert list(main[main["share"] == 1.0][["fundamentalist", "trend_follower", "noise_trader"]].iloc[0]) == [0, 20, 20]
    for f in ("phase4_crash_rate_vs_share.png", "phase4_max_drawdown_vs_share.png",
              "phase4_example_paths.png", "phase4_paths_main.csv"):
        assert (tmp_path / f).exists()
    paths = pd.read_csv(tmp_path / "phase4_paths_main.csv")
    assert set(paths["share"]) == {0.0, 0.5, 1.0} and (paths.groupby("share").size() == 70).all()


# -- liquidity flags and split sweeps -------------------------------------------------


def test_liquidity_flags_mark_levels_above_the_limit():
    summary = pd.DataFrame({"share": [0.0, 0.5, 0.6], "undefined_mid_fraction_mean": [0.01, 0.02, 0.31]})
    out = ex.liquidity_flags(summary, 0.02)
    assert list(out["liquid"]) == [True, True, False]  # the limit itself counts as liquid
    assert "liquid" not in summary.columns              # input left unchanged


def test_exclude_illiquid_must_be_boolean(cfg):
    c = copy.deepcopy(cfg)
    c["experiments"]["trend_follower_share"]["robustness"]["exclude_illiquid"] = "yes"
    with pytest.raises(ValueError, match="exclude_illiquid"):
        validate_config(c)


def test_sweeps_can_run_separately_and_figures_wait_for_both(cfg, tmp_path):
    c = _tiny_cfg(cfg, tmp_path)
    c["calibration"]["max_undefined_mid"] = -1.0  # every level illiquid: exercises the exclusion path
    c["experiments"]["trend_follower_share"]["robustness"]["exclude_illiquid"] = True
    ex.run_phase4(c, tmp_path, workers=1, n_seeds=3, verbose=False, sweeps=("main",))
    assert (tmp_path / "phase4_main.csv").exists() and (tmp_path / "phase4_paths_main.csv").exists()
    assert not (tmp_path / "phase4_crash_rate_vs_share.png").exists()
    assert not pd.read_csv(tmp_path / "phase4_main.csv")["liquid"].any()
    reg = json.loads((tmp_path / "phase4_regression_main.json").read_text())
    assert reg["excluded_illiquid_shares"] == []  # main sweep never excludes
    ex.run_phase4(c, tmp_path, workers=1, n_seeds=3, verbose=False, sweeps=("robustness",))
    rob = json.loads((tmp_path / "phase4_regression_robustness.json").read_text())
    assert rob["excluded_illiquid_shares"] == [0.0, 0.5] and "skipped" in rob  # nothing left to regress
    for f in ("phase4_crash_rate_vs_share.png", "phase4_max_drawdown_vs_share.png", "phase4_example_paths.png"):
        assert (tmp_path / f).exists()


def test_cached_levels_are_reused_and_identical(cfg, tmp_path):
    c = _tiny_cfg(cfg)
    cache = tmp_path / "cache"
    first = ex.run_sweep(c, [0.0, 0.5], "fundamentalist", [0, 1], verbose=False, cache_dir=cache)
    files = sorted(cache.glob("*.json"))
    assert len(files) == 2
    stamps = [f.stat().st_mtime_ns for f in files]
    second = ex.run_sweep(c, [0.0, 0.5], "fundamentalist", [0, 1], verbose=False, cache_dir=cache)
    assert [f.stat().st_mtime_ns for f in files] == stamps          # read, not rewritten
    pd.testing.assert_frame_equal(first[0], second[0])
    fresh = ex.run_sweep(c, [0.0, 0.5], "fundamentalist", [0, 1], verbose=False)  # no cache
    pd.testing.assert_frame_equal(first[0], fresh[0])


def test_cache_key_changes_with_inputs(cfg):
    c = _tiny_cfg(cfg)
    crash = {"threshold": 0.15}
    k = ex.level_cache_key(c, [0, 1], 80, 10, crash, 0)
    assert k == ex.level_cache_key(copy.deepcopy(c), [0, 1], 80, 10, crash, 0)
    assert k != ex.level_cache_key(c, [0, 1, 2], 80, 10, crash, 0)
    assert k != ex.level_cache_key(c, [0, 1], 81, 10, crash, 0)
    c2 = copy.deepcopy(c)
    c2["agents"]["noise_trader"]["count"] += 1
    assert k != ex.level_cache_key(c2, [0, 1], 80, 10, crash, 0)


# -- wealth shares (DESIGN_LOG 3b.4) ----------------------------------------------


def test_wealth_shares_start_at_headcount_shares_and_sum_to_one(cfg):
    from market import Market

    c = ex.population_for_share(cfg, 0.3, "fundamentalist")
    m = Market(c, 0)
    w = ex.wealth_shares(m)
    assert sum(w.values()) == pytest.approx(1.0)
    # Equal endowments valued at f_0 = the reference price before any trade.
    assert w["trend_follower"] == pytest.approx(30 / 200)
    assert w["noise_trader"] == pytest.approx(100 / 200)


def test_run_one_matches_run_simulation(cfg):
    from market import run_simulation

    c = copy.deepcopy(cfg)
    c["analysis"]["n_days"], c["analysis"]["burn_in_days"] = 40, 10
    an = c["analysis"]
    crash = dict(an["crash"], hill_tail_fraction=an["hill_tail_fraction"])
    out = ex.run_one((c, 3, 40, 10, crash, True))
    ref = run_simulation(c, 3, 40).days["close"].to_numpy()[10:]
    np.testing.assert_array_equal(np.asarray(out["path"]["close"]), ref)
    m = out["moments"]
    assert 0.0 <= m["trend_follower_wealth_share_end"] <= 1.0
    assert sum(m[f"{t}_wealth_share_start"] for t in ex.AGENT_TYPES) == pytest.approx(1.0)


def test_negative_binomial_fit_survives_no_overdispersion():
    # Equidispersed (Poisson) counts push alpha towards zero; the bounded
    # fit must return finite estimates instead of overflowing.
    rng = np.random.default_rng(0)
    s = np.repeat(np.linspace(0, 0.6, 7), 200)
    y = rng.poisson(np.exp(-1 + 3 * s))
    for model, knot in (("linear", None), ("hinge", 0.3)):
        out = ex.fit_count_model(s, y, "negative_binomial", model, knot, with_se=False)
        assert np.isfinite(out["loglik"])


def test_regression_uses_poisson_when_nb_alpha_hits_its_bound(monkeypatch):
    # Overdispersed linear Poisson fit (dispersion > 1.5) whose NB alpha
    # ends at the lower bound, as in the 2026-11-06 main sweep: inference
    # must fall back to the Poisson fit, whose interval has width.
    rng = np.random.default_rng(1)
    s = np.repeat(np.linspace(0, 0.6, 7), 300)
    y = rng.poisson(np.exp(-4 + 0.5 * s + 40 * np.maximum(s - 0.4, 0)))
    df = pd.DataFrame({"share": s, "n_crashes": y, "seed": np.tile(np.arange(300), 7)})
    real_fit = ex.fit_count_model

    def at_bound(share, counts, family="poisson", model="linear", knot=None, with_se=True):
        out = real_fit(share, counts, family, model, knot, with_se)
        if family == "negative_binomial":
            out["alpha"] = 2e-9
        return out

    monkeypatch.setattr(ex, "fit_count_model", at_bound)
    reg = ex.regression_analysis(df, 1.5, n_boot=5, seed=0)
    assert reg["poisson_linear"]["dispersion"] > 1.5
    assert reg["family_used"] == "poisson"
    assert "family_note" in reg
    lo, hi = reg["poisson_linear"]["rate_ratio_per_10pp_ci"]
    assert hi > lo


def test_regression_from_saved_drops_illiquid_levels(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["experiments"]["trend_follower_share"]["knot_bootstrap"] = 3
    rng = np.random.default_rng(2)
    shares = np.linspace(0, 0.6, 4)
    by_seed = pd.DataFrame({"share": np.repeat(shares, 30), "seed": np.tile(np.arange(30), 4),
                            "n_crashes": rng.poisson(np.repeat(1 + 4 * shares, 30))})
    by_seed.to_csv(tmp_path / "phase4_by_seed_main.csv", index=False)
    pd.DataFrame({"share": shares, "liquid": [True, True, True, False]}).to_csv(tmp_path / "phase4_main.csv",
                                                                                index=False)
    reg = ex.regression_from_saved(c, tmp_path, "main", liquid_only=True)
    assert reg["excluded_illiquid_shares"] == [0.6]
    assert (tmp_path / "phase4_regression_main_liquid_only.json").exists()
