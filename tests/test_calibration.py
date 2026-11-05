"""Tests for calibration.py: parameter mapping, objective, config writing."""

import copy
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import pytest

import calibration as cal
import metrics
from config import DEFAULT_CONFIG_PATH, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_PATH)


def test_param_paths_round_trip(cfg):
    params = {"reversion_gain": 0.3, "trend_gain": 0.2, "noise_return_std": 0.015, "max_window_days": 7.4}
    c = cal.with_params(cfg, params)
    assert cal.get_param(c, "reversion_gain") == 0.3
    assert cal.get_param(c, "max_window_days") == 7  # rounded to an integer
    assert cal.get_param(cfg, "reversion_gain") == cfg["agents"]["fundamentalist"]["reversion_gain"]  # untouched


def test_vector_mapping_is_log_for_scales_and_rounds_window():
    p = {"reversion_gain": 0.5, "trend_gain": 0.2, "noise_return_std": 0.01, "max_window_days": 12}
    x = cal.to_vector(p)
    assert x[:3] == pytest.approx(np.log([0.5, 0.2, 0.01]))
    back = cal.from_vector(x + np.array([0, 0, 0, 0.4]))
    assert back["reversion_gain"] == pytest.approx(0.5) and back["max_window_days"] == 12
    assert cal.from_vector([0, 0, 0, -3.0])["max_window_days"] == 1  # floored at one day


def small_targets():
    names = metrics.CALIBRATION_MOMENTS + metrics.VALIDATION_MOMENTS
    return {"moments": {k: 0.1 for k in names}, "se": {k: 0.05 for k in names}}


def test_objective_is_sum_of_squared_standardised_gaps_plus_penalty(cfg):
    c = copy.deepcopy(cfg)
    c["calibration"]["n_seeds"] = 2
    c["analysis"]["n_days"] = 60
    c["analysis"]["burn_in_days"] = 10
    c["calibration"]["max_undefined_mid"] = 0.0001  # force the penalty branch
    obj = cal.Objective(c, small_targets(), pool=None)
    row = obj.evaluate({"reversion_gain": 0.1, "trend_gain": 0.5, "noise_return_std": 0.01, "max_window_days": 20})
    fit = sum(((row[f"sim_{k}"] - 0.1) / 0.05) ** 2 for k in metrics.CALIBRATION_MOMENTS)
    assert row["fit"] == pytest.approx(fit)
    u = row["undefined_mid_fraction"]
    expected_penalty = 1000.0 * (max(0.0, u - 0.0001) / 0.0001) ** 2
    assert row["penalty"] == pytest.approx(expected_penalty)
    assert row["objective"] == pytest.approx(row["fit"] + row["penalty"])
    assert len(obj.log) == 1
    # Same parameters, same seeds: deterministic (common random numbers).
    again = obj.evaluate({"reversion_gain": 0.1, "trend_gain": 0.5, "noise_return_std": 0.01, "max_window_days": 20})
    assert again["objective"] == pytest.approx(row["objective"])
    assert obj(cal.to_vector({"reversion_gain": 0.1, "trend_gain": 0.5, "noise_return_std": 0.01,
                              "max_window_days": 20})) == pytest.approx(row["objective"])


def test_no_penalty_below_threshold(cfg):
    c = copy.deepcopy(cfg)
    c["calibration"]["n_seeds"] = 1
    c["analysis"]["n_days"] = 60
    c["analysis"]["burn_in_days"] = 10
    c["calibration"]["max_undefined_mid"] = 1.0
    row = cal.Objective(c, small_targets(), None).evaluate(
        {"reversion_gain": 0.1, "trend_gain": 0.5, "noise_return_std": 0.01, "max_window_days": 20})
    assert row["penalty"] == 0.0


def test_cached_evaluation_equals_fresh_and_skips_simulation(cfg, tmp_path, monkeypatch):
    """Resuming: a parameter set already in the trace is not re-simulated, and
    the reused row equals what a fresh (seeded) evaluation gives."""
    c = copy.deepcopy(cfg)
    c["calibration"]["n_seeds"] = 1
    c["analysis"]["n_days"] = 60
    c["analysis"]["burn_in_days"] = 10
    params = {"reversion_gain": 0.3, "trend_gain": 0.2, "noise_return_std": 0.01, "max_window_days": 5}
    first = cal.Objective(c, small_targets(), None)
    fresh = first.evaluate(params)
    trace = tmp_path / "trace.csv"
    pd.DataFrame(first.log).to_csv(trace, index=False)

    calls = []
    real_sim = cal.simulate_moments
    monkeypatch.setattr(cal, "simulate_moments", lambda *a, **k: calls.append(1) or real_sim(*a, **k))
    resumed = cal.Objective(c, small_targets(), None, cache=pd.read_csv(trace))
    hit = resumed(cal.to_vector(params))  # goes through exp/log, as the optimiser does
    assert calls == [] and resumed.cache_hits == 1
    assert hit == pytest.approx(fresh["objective"], rel=1e-12)
    # A new point is still simulated.
    resumed.evaluate({**params, "trend_gain": 0.25})
    assert calls == [1] and len(resumed.log) == 2


def test_replace_scalar_keeps_comments_and_targets_the_right_block():
    text = (
        "agents:\n"
        "  fundamentalist:\n"
        "    count: 50\n"
        "    reversion_gain: 0.1  # placeholder\n"
        "  trend_follower:\n"
        "    trend_gain: 0.5\n"
        "    max_window_days: 20\n"
    )
    out = cal._replace_scalar(text, ("agents", "fundamentalist"), "reversion_gain", 0.4321)
    assert "    reversion_gain: 0.4321  # placeholder\n" in out
    assert "trend_gain: 0.5" in out
    out = cal._replace_scalar(out, ("agents", "trend_follower"), "max_window_days", 7)
    assert "    max_window_days: 7\n" in out
    with pytest.raises(ValueError):
        cal._replace_scalar(text, ("agents", "noise_trader"), "return_std", 0.1)
    with pytest.raises(ValueError):
        cal._replace_scalar(text, ("agents", "fundamentalist"), "trend_gain", 0.1)


def test_stage_apply_writes_config(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    params = {"reversion_gain": 0.77, "trend_gain": 0.11, "noise_return_std": 0.0123, "max_window_days": 9}
    (results / "calibration_result.json").write_text(json.dumps({"parameters": params}))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(DEFAULT_CONFIG_PATH.read_text())
    cal.stage_apply(config_path, results)
    c = load_config(config_path)
    assert c["agents"]["fundamentalist"]["reversion_gain"] == pytest.approx(0.77)
    assert c["agents"]["trend_follower"]["trend_gain"] == pytest.approx(0.11)
    assert c["agents"]["noise_trader"]["return_std"] == pytest.approx(0.0123)
    assert c["agents"]["trend_follower"]["max_window_days"] == 9
    assert "# Starting fundamental value" in config_path.read_text()  # comments kept


@pytest.mark.skipif(not Path("data/sp500_daily.csv").exists(), reason="data/sp500_daily.csv is not tracked")
def test_real_targets_match_bundled_data(cfg):
    c = copy.deepcopy(cfg)
    c["calibration"]["bootstrap"]["n_boot"] = 20
    t = cal.real_targets(c)
    assert t["n_days"] == 9067
    assert set(t["moments"]) == set(metrics.CALIBRATION_MOMENTS + metrics.VALIDATION_MOMENTS)
    assert all(v > 0 for v in t["se"].values())
    assert t["drawdowns"]["n_crashes"] >= 3  # 1998, 2008, 2020 at least
    assert t["drawdowns"]["max_drawdown"] > 0.5  # 2007-09


@pytest.mark.parametrize("path, bad", [
    (("analysis", "burn_in_days"), 5000),
    (("analysis", "crash", "threshold"), 1.5),
    (("analysis", "crash", "window_days"), 1),
    (("calibration", "n_seeds"), 0),
    (("calibration", "grid", "max_window_days"), [2.5]),
    (("calibration", "nelder_mead", "initial_step"), [1, 2]),
])
def test_phase3_config_validation(cfg, path, bad):
    c = copy.deepcopy(cfg)
    block = c
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = bad
    with pytest.raises(ValueError):
        load_config.__globals__["validate_config"](c)


def test_real_abs_acf_falls_back_to_stored_table(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["calibration"]["real_data"]["path"] = "data/does_not_exist.csv"
    pd.DataFrame({"lag": [1, 2, 3], "real": [0.3, 0.2, 0.1], "sim_mean": [0, 0, 0]}).to_csv(
        tmp_path / "validation_abs_acf.csv", index=False)
    assert cal.real_abs_acf(c, tmp_path, [1, 3]) == {1: 0.3, 3: 0.1}
    with pytest.raises(ValueError, match="lacks lags"):
        cal.real_abs_acf(c, tmp_path, [1, 4])
    with pytest.raises(FileNotFoundError):
        cal.real_abs_acf(c, tmp_path / "empty", [1])
