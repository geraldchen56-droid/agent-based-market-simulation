"""Tests for plots.py (Phase 7): figures come only from saved results."""

from __future__ import annotations

import ast
import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plots
from config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL_MODULES = {"market", "agents", "orderbook", "experiments", "calibration", "metrics",
                 "circuit_breaker", "diagnostics"}


def _needed_sources() -> set:
    return {s for spec in plots.FIGURES.values() for s in spec.sources}


have_results = pytest.mark.skipif(
    not all((RESULTS / s).exists() for s in _needed_sources()),
    reason="saved results not present")


def test_plots_imports_no_model_code():
    """plots.py must not import any module that runs or rebuilds the model."""
    tree = ast.parse((ROOT / "plots.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & MODEL_MODULES
    assert imported <= {"__future__", "argparse", "json", "dataclasses", "pathlib", "typing",
                        "matplotlib", "numpy", "pandas", "config"}


def test_fitted_rate_per_1000_known_values():
    days = 500
    lin = {"model": "linear", "knot": None, "coef": {"intercept": np.log(0.5), "share": 0.0}}
    assert np.allclose(plots.fitted_rate_per_1000(lin, np.array([0.0, 0.3]), days), 1.0)
    hinge = {"model": "hinge", "knot": 0.3,
             "coef": {"intercept": 0.0, "share": -1.0, "hinge": 3.0}}
    s = np.array([0.0, 0.3, 0.5])
    expected = np.exp([0.0, -0.3, -0.5 + 3.0 * 0.2]) * 1000 / days
    assert np.allclose(plots.fitted_rate_per_1000(hinge, s, days), expected)
    quad = {"model": "quadratic", "knot": None,
            "coef": {"intercept": 0.0, "share": 1.0, "share_sq": 2.0}}
    assert np.allclose(plots.fitted_rate_per_1000(quad, np.array([0.5]), days),
                       np.exp(0.5 + 0.5) * 2.0)


@have_results
def test_stored_hinge_reproduces_saved_rate_at_baseline():
    """The curve in fig05 is the stored fit: at share 0.5 it lies inside the CI of the saved mean."""
    import json
    cfg = load_config()
    reg = json.loads((RESULTS / "phase6_regression.json").read_text())
    summ = pd.read_csv(RESULTS / "phase6_summary.csv")
    for cell in ("main_off", "main_on"):
        fit = reg[cell]["crashes_15pct"]["headline_liquid"]["hinge"]
        row = summ[(summ["cell"] == cell) & np.isclose(summ["share"], 0.5)].iloc[0]
        rate = plots.fitted_rate_per_1000(fit, np.array([0.5]), plots.analysed_days(cfg))[0]
        assert row["crashes_per_1000_days_lo"] <= rate <= row["crashes_per_1000_days_hi"]


def test_pooled_row():
    df = pd.DataFrame({"share": [0.0, 0.1, np.nan], "ratio": [1.0, 0.9, 0.95]})
    assert plots.pooled_row(df)["ratio"] == 0.95
    with pytest.raises(ValueError):
        plots.pooled_row(df.dropna())


def test_crash_order_flow_synthetic():
    crashes = pd.DataFrame({
        "cell": ["main_off"] * 4 + ["main_on"],
        "share": [0.0, 0.0, 0.5, 0.5, 0.0],
        "fundamentalist_net_per_day": [-10.0, -20.0, -4.0, -6.0, 99.0],
        "trend_follower_net_per_day": [-1.0, -3.0, -2.0, -2.0, 99.0],
        "loss_averse_trend_follower_net_per_day": [0.0, 0.0, -8.0, -12.0, 99.0],
        "noise_trader_net_per_day": [1.0, 1.0, 1.0, 1.0, 99.0],
    })
    flow = plots.crash_order_flow(crashes)
    f0 = flow[(flow["type"] == "fundamentalist") & (flow["share"] == 0.0)].iloc[0]
    assert f0["mean"] == -15.0 and f0["n_crashes"] == 2
    se = np.std([-10.0, -20.0], ddof=1) / np.sqrt(2)
    assert np.isclose(f0["hi"] - f0["mean"], 1.96 * se)
    n0 = flow[(flow["type"] == "noise_trader") & (flow["share"] == 0.5)].iloc[0]
    assert n0["lo"] == n0["hi"] == 1.0  # zero spread
    assert (flow["mean"] != 99.0).all()  # other cells excluded


def test_missing_results_file_names_the_producing_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="experiments.py --phase 6"):
        plots.make_figures(["fig3_la_crash_rate"], results=tmp_path, out_dir=tmp_path / "f")
    with pytest.raises(FileNotFoundError, match="calibration.py"):
        plots.make_figures(["fig1_calibration_fit"], results=tmp_path, out_dir=tmp_path / "f")


def test_unknown_figure_name(tmp_path):
    with pytest.raises(KeyError):
        plots.make_figures(["fig99_nothing"], results=tmp_path, out_dir=tmp_path)


@have_results
def test_every_figure_is_drawn_from_saved_results(tmp_path):
    written = plots.make_figures(out_dir=tmp_path, formats=["pdf", "png"])
    names = {p.name for p in written}
    for name in plots.FIGURES:
        for fmt in ("pdf", "png"):
            assert f"{name}.{fmt}" in names
            assert (tmp_path / f"{name}.{fmt}").stat().st_size > 5_000
    captions = (tmp_path / "captions.md").read_text()
    for name in plots.FIGURES:
        assert f"{plots.figure_label(name)}: `{name}`" in captions
    assert plots.figure_label("figA2_x") == "Figure A2" and plots.figure_label("fig3_x") == "Figure 3"


@have_results
def test_figure_shows_the_numbers_in_the_csv(tmp_path):
    """Change a saved table and the figure changes with it: nothing is hard-coded."""
    res = tmp_path / "results"
    res.mkdir()
    for s in plots.FIGURES["fig3_la_crash_rate"].sources:
        shutil.copy(RESULTS / s, res / s)
    summ = pd.read_csv(res / "phase6_summary.csv")
    cols = [c for c in summ.columns if c.startswith("crashes_per_1000_days_") and
            c.rsplit("_", 1)[1] in ("mean", "lo", "hi") and "thr" not in c]
    summ.loc[summ["cell"] == "lambda_1", cols] *= 3.0
    summ.to_csv(res / "phase6_summary.csv", index=False)
    cfg = load_config()
    plots.apply_style(8)
    fig = plots.fig3_la_crash_rate(plots.Context(res, cfg, plots.plot_settings(cfg)))
    ax = fig.axes[0]
    target = summ[summ["cell"] == "lambda_1"].sort_values("share")["crashes_per_1000_days_mean"].to_numpy()
    found = any(len(l.get_ydata()) == len(target) and np.allclose(l.get_ydata(), target)
                for l in ax.get_lines())
    assert found
    assert ax.get_ylim()[1] >= target.max()


@have_results
def test_pdf_output_is_reproducible(tmp_path):
    a = plots.make_figures(["fig4_la_vs_control"], out_dir=tmp_path / "a", formats=["pdf"])[0]
    b = plots.make_figures(["fig4_la_vs_control"], out_dir=tmp_path / "b", formats=["pdf"])[0]
    assert a.read_bytes() == b.read_bytes()


def test_figure_sources_are_listed_result_files():
    for spec in plots.FIGURES.values():
        assert spec.sources and all(s.endswith((".csv", ".json")) for s in spec.sources)
        assert spec.caption.strip()


def test_config_plots_block_validation():
    cfg = load_config()
    assert plots.plot_settings(cfg)["output_dir"] == "figures"
    bad = copy.deepcopy(cfg)
    bad["plots"]["formats"] = ["jpg"]
    with pytest.raises(ValueError):
        validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["plots"]["png_dpi"] = 10
    with pytest.raises(ValueError):
        validate_config(bad)
