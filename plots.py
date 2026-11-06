"""Publication figures for the paper, drawn only from saved results.

Every figure in the paper is made here from the CSV and JSON files that
``calibration.py`` and ``experiments.py`` write to ``results/``. Nothing in
this module runs the model: it imports no simulation code, so a figure can be
redrawn in seconds and always shows exactly the numbers in the saved tables.

Usage::

    python plots.py                 # every figure, PDF and PNG, to figures/
    python plots.py --list          # figure names, sources and captions
    python plots.py --only fig3_la_crash_rate figA4_robustness

Settings (output folder, formats, resolution, widths, font size) are in the
``plots`` block of ``config.yaml``. The figure list, the source files of each
figure and a draft caption are also written to ``figures/captions.md``.

Design rules (DESIGN_LOG 7.2): one y-axis per panel; at most three colours
in a panel, always paired with a second cue (marker shape, line style or a
direct label) so that no series is identified by colour alone; error bars are
the 95% intervals stored in the results files; fitted curves come from the
coefficients stored in the regression JSON files, not from a new fit.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from config import load_config  # noqa: E402  (configuration only, no model code)

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Colours and style
# --------------------------------------------------------------------------

# Categorical slots, in a fixed order (a colour follows the series, never its
# rank). The first three pass colour-blind separation for every pair at once.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
# One-hue ordinal ramp (light to dark blue) for ordered quantities.
BLUE_RAMP = ("#86b6ef", "#2a78d6", "#104281")
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# Which script writes each results file, for the error message when one is missing.
PRODUCER = {
    "phase4": "python experiments.py --sweep all",
    "phase6": "python experiments.py --phase 6 --stage all",
    "moments_comparison": "python calibration.py --stage all",
    "validation_abs_acf": "python calibration.py --stage all",
    "real_moments": "python calibration.py --stage real",
}


def plot_settings(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the ``plots`` block of the configuration with defaults filled."""
    p = dict(cfg.get("plots", {}))
    p.setdefault("results_dir", "results")
    p.setdefault("output_dir", "figures")
    p.setdefault("formats", ["pdf", "png"])
    p.setdefault("png_dpi", 300)
    p.setdefault("width_single_in", 3.5)
    p.setdefault("width_double_in", 7.0)
    p.setdefault("font_size", 8)
    return p


def apply_style(font_size: float) -> None:
    """Set the Matplotlib defaults shared by every figure."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "errorbar.capsize": 0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,  # embed TrueType so journal PDFs keep editable text
        "ps.fonttype": 42,
    })


# --------------------------------------------------------------------------
# Loading results
# --------------------------------------------------------------------------

def load_csv(results: Path, name: str) -> pd.DataFrame:
    """Read ``results/<name>.csv``, explaining how to create it if missing."""
    path = Path(results) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; create it with: {_producer(name)}")
    return pd.read_csv(path)


def load_json(results: Path, name: str) -> Dict[str, Any]:
    """Read ``results/<name>.json``, explaining how to create it if missing."""
    path = Path(results) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; create it with: {_producer(name)}")
    return json.loads(path.read_text())


def _producer(name: str) -> str:
    for prefix, cmd in PRODUCER.items():
        if name.startswith(prefix):
            return cmd
    return "the script that writes it (see PROGRESS.md, Result files)"


def analysed_days(cfg: Mapping[str, Any]) -> int:
    """Number of analysed days per run (run length minus burn-in)."""
    an = cfg["analysis"]
    return int(an["n_days"]) - int(an["burn_in_days"])


def fitted_rate_per_1000(fit: Mapping[str, Any], share: np.ndarray, days: int) -> np.ndarray:
    """Crash rate per 1,000 days implied by a stored count regression.

    The regressions model the number of crashes in one run of ``days``
    analysed days with a log link: ``log E[count] = b0 + b1 s`` (linear),
    ``+ b2 s^2`` (quadratic) or ``+ b2 max(s - knot, 0)`` (hinge). The rate
    per 1,000 days is ``E[count] * 1000 / days``."""
    c = fit["coef"]
    s = np.asarray(share, dtype=float)
    eta = c["intercept"] + c["share"] * s
    if fit["model"] == "quadratic":
        eta = eta + c["share_sq"] * s ** 2
    elif fit["model"] == "hinge":
        eta = eta + c["hinge"] * np.maximum(s - float(fit["knot"]), 0.0)
    return np.exp(eta) * 1000.0 / days


def pooled_row(df: pd.DataFrame) -> pd.Series:
    """The pooled-over-shares row of a paired-effect table (share left blank)."""
    rows = df[df["share"].isna()]
    if len(rows) != 1:
        raise ValueError(f"expected one pooled row, found {len(rows)}")
    return rows.iloc[0]


# --------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------

def _pct_axis(ax: Axes, axis: str = "x") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def _errorbars(ax: Axes, x, mean, lo, hi, *, color: str, marker: str, label: Optional[str],
               hollow: Optional[Sequence[bool]] = None, line: bool = True, offset: float = 0.0) -> None:
    """Points with 95% interval bars; ``hollow`` marks points drawn open."""
    x = np.asarray(x, dtype=float) + offset
    mean, lo, hi = (np.asarray(v, dtype=float) for v in (mean, lo, hi))
    if line:
        ax.plot(x, mean, color=color, lw=1.0, alpha=0.6, zorder=2)
    ax.vlines(x, lo, hi, color=color, lw=1.0, zorder=2)
    open_ = np.zeros(len(x), bool) if hollow is None else np.asarray(hollow, bool)
    ax.plot(x[~open_], mean[~open_], marker, color=color, mec="white", mew=0.6, ls="none",
            zorder=3, label=label)
    if open_.any():
        ax.plot(x[open_], mean[open_], marker, color="white", mec=color, mew=1.0, ls="none", zorder=3)


def _panel_label(ax: Axes, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", color=INK)


def _ref_line(ax: Axes, y: float, label: Optional[str] = None, **kw) -> None:
    ax.axhline(y, color=kw.pop("color", INK_2), lw=kw.pop("lw", 0.8), ls=kw.pop("ls", "--"), zorder=1, **kw)
    if label:
        ax.text(1.0, y, f" {label}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                color=INK_2, fontsize=plt.rcParams["legend.fontsize"])


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Context:
    """What every figure function needs."""

    results: Path
    cfg: Mapping[str, Any]
    settings: Mapping[str, Any]

    @property
    def w1(self) -> float:
        return float(self.settings["width_single_in"])

    @property
    def w2(self) -> float:
        return float(self.settings["width_double_in"])


def figA1_example_paths(ctx: Context) -> Figure:
    """Price and fundamental value for one seed at three trend-follower shares."""
    paths = load_csv(ctx.results, "phase4_paths_main")
    shares = [float(s) for s in ctx.cfg["experiments"]["trend_follower_share"]["example_shares"]]
    fig, axes = plt.subplots(len(shares), 1, figsize=(ctx.w2, 1.45 * len(shares)), sharex=True)
    for i, (ax, s) in enumerate(zip(np.atleast_1d(axes), shares)):
        d = paths[np.isclose(paths["share"], s)].sort_values("day")
        if d.empty:
            raise ValueError(f"phase4_paths_main has no path at share {s}")
        ax.plot(d["day"], d["fundamental"], color=INK_2, lw=0.9, ls="--", label="Fundamental value")
        ax.plot(d["day"], d["close"], color=BLUE, lw=1.0, label="Price (daily close)")
        ax.set_title(f"Trend-followers {s * 100:.0f}% of non-noise agents", loc="left")
        ax.set_ylabel("Price")
        if i == 0:
            ax.legend(loc="upper right", ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel(
        f"Trading day after the {int(ctx.cfg['analysis']['burn_in_days'])}-day burn-in")
    fig.tight_layout(h_pad=0.6)
    return fig


MOMENT_LABELS = {
    "volatility": "Volatility",
    "excess_kurtosis": "Excess kurtosis",
    "ac_r_1": "AC of returns, lag 1",
    "ac_abs_1": "AC of |returns|, lag 1",
    "ac_abs_5": "AC of |returns|, lag 5",
    "ac_abs_10": "AC of |returns|, lag 10",
    "ac_abs_20": "AC of |returns|, lag 20",
    "hill_tail_index": "Hill tail index",
    "ac_abs_30": "AC of |returns|, lag 30",
    "ac_abs_40": "AC of |returns|, lag 40",
    "ac_abs_50": "AC of |returns|, lag 50",
}


def fig1_calibration_fit(ctx: Context) -> Figure:
    """Calibrated baseline against the S&P 500: moment gaps and |r| autocorrelation."""
    mom = load_csv(ctx.results, "moments_comparison")
    acf = load_csv(ctx.results, "validation_abs_acf")
    tol = float(ctx.cfg["experiments"]["trend_follower_share"]["stylised_fact_tolerance_se"])
    mom = mom[mom["role"].isin(["target", "validation"])].reset_index(drop=True)

    fig, (a, b) = plt.subplots(1, 2, figsize=(ctx.w2, 2.9), gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(mom))[::-1]
    a.axvspan(-tol, tol, color=GRID, alpha=0.6, lw=0, zorder=0)
    a.axvline(0, color=BASELINE, lw=0.8, zorder=1)
    tgt = (mom["role"] == "target").to_numpy()
    gap = mom["standardised_gap"].to_numpy(float)
    a.plot(gap[tgt], y[tgt], "o", color=BLUE, mec="white", mew=0.6, label="Calibration target")
    a.plot(gap[~tgt], y[~tgt], "o", color="white", mec=BLUE, mew=1.0, label="Held out")
    a.set_yticks(y, [MOMENT_LABELS.get(m, m) for m in mom["moment"]])
    a.grid(axis="y", visible=False)
    a.grid(axis="x", visible=True)
    a.set_xlabel("Simulated minus real, in bootstrap standard errors")
    a.text(tol, y.max() + 0.9, f"±{tol:g} SE", ha="right", va="bottom", color=INK_2,
           fontsize=plt.rcParams["legend.fontsize"])
    a.set_ylim(-0.7, y.max() + 1.6)
    a.legend(loc="lower right")
    _panel_label(a, "a")

    b.fill_between(acf["lag"], acf["sim_mean"] - acf["sim_sd"], acf["sim_mean"] + acf["sim_sd"],
                   color=BLUE, alpha=0.15, lw=0)
    b.plot(acf["lag"], acf["sim_mean"], color=BLUE, label="Model (mean ± 1 sd across seeds)")
    b.plot(acf["lag"], acf["real"], color=ORANGE, ls="--", label="S&P 500, 1990-2025")
    b.axhline(0, color=BASELINE, lw=0.8)
    b.set_xlabel("Lag (trading days)")
    b.set_ylabel("Autocorrelation of |returns|")
    b.set_xlim(0, acf["lag"].max() + 1)
    b.legend(loc="upper right")
    _panel_label(b, "b")
    fig.tight_layout(w_pad=1.5)
    return fig


def fig2_tf_share_crashes(ctx: Context) -> Figure:
    """Phase 4: crash rate and maximum drawdown against the trend-follower share."""
    main = load_csv(ctx.results, "phase4_main")
    rob = load_csv(ctx.results, "phase4_robustness")
    reg = load_json(ctx.results, "phase4_regression_main_liquid_only")
    real = load_csv(ctx.results, "moments_comparison").set_index("moment")
    days = analysed_days(ctx.cfg)

    fig, (a, b) = plt.subplots(1, 2, figsize=(ctx.w2, 2.7))
    for df, color, marker, name, off in ((main, BLUE, "o", "Replace fundamentalists (main)", -0.004),
                                         (rob, ORANGE, "s", "Replace noise traders", 0.004)):
        hollow = ~df["liquid"].astype(bool)
        _errorbars(a, df["share"], df["crashes_per_1000_days_mean"], df["crashes_per_1000_days_lo"],
                   df["crashes_per_1000_days_hi"], color=color, marker=marker, label=name,
                   hollow=hollow, offset=off)
        _errorbars(b, df["share"], df["max_drawdown_mean"], df["max_drawdown_lo"], df["max_drawdown_hi"],
                   color=color, marker=marker, label=name, hollow=hollow, offset=off)
    liquid = main.loc[main["liquid"].astype(bool), "share"]
    s = np.linspace(float(liquid.min()), float(liquid.max()), 200)
    a.plot(s, fitted_rate_per_1000(reg["hinge"], s, days), color=INK, lw=0.9, ls=":",
           label=f"Hinge fit, knot {float(reg['hinge']['knot']) * 100:.0f}%", zorder=4)
    _ref_line(a, float(real.loc["crashes_per_1000_days", "real"]), "S&P 500", ls="--", lw=0.7)
    a.set_yscale("log")
    a.set_ylabel("Crashes per 1,000 days (log scale)")
    b.set_ylabel("Maximum drawdown")
    _pct_axis(b, "y")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.set_xlabel("Trend-followers, share of non-noise agents")
        _pct_axis(ax)
        _panel_label(ax, letter)
    handles, labels = a.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", color="white", mec=INK_2, mew=1.0, ls="none"))
    labels.append("Illiquid level (open marker)")
    a.legend(handles, labels, loc="upper left")
    fig.tight_layout(w_pad=2.5)
    return fig


def figA2_tf_mechanism(ctx: Context) -> Figure:
    """Phase 4: how far price and fundamental fall in crashes, main sweep."""
    m = load_csv(ctx.results, "phase4_mechanism_main")
    liquid = load_csv(ctx.results, "phase4_main").set_index("share")["liquid"].astype(bool)
    hollow = ~m["share"].map(liquid).fillna(True).to_numpy(bool)

    fig, (a, b) = plt.subplots(1, 2, figsize=(ctx.w2, 2.6))
    for col, color, marker, ls, label in (("dlog_price_mean", BLUE, "o", "-", "Price"),
                                          ("dlog_fundamental_mean", ORANGE, "s", "--", "Fundamental value")):
        v = -m[col].to_numpy(float)
        a.plot(m["share"], v, color=color, ls=ls, lw=1.2, zorder=2)
        _errorbars(a, m["share"], v, v, v, color=color, marker=marker, label=None, hollow=hollow, line=False)
        a.plot([], [], color=color, ls=ls, marker=marker, mec="white", label=label)
    a.set_ylabel("Mean fall in crash window (log points)")
    a.set_ylim(bottom=0)
    a.legend(loc="center left")
    _errorbars(b, m["share"], m["amplification_ratio"], m["amplification_ratio"], m["amplification_ratio"],
               color=BLUE, marker="o", label=None, hollow=hollow)
    _ref_line(b, 1.0, "No amplification", ls="--", lw=0.7)
    b.set_yscale("log")
    b.set_ylabel("Price fall / fundamental fall (log scale)")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.set_xlabel("Trend-followers, share of non-noise agents")
        _pct_axis(ax)
        _panel_label(ax, letter)
    fig.tight_layout(w_pad=2.5)
    return fig


def _p6_cell(summary: pd.DataFrame, cell: str) -> pd.DataFrame:
    d = summary[summary["cell"] == cell].sort_values("share")
    if d.empty:
        raise ValueError(f"phase6_summary has no cell {cell!r}")
    return d


def fig3_la_crash_rate(ctx: Context) -> Figure:
    """Phase 6 headline: crash rate against the loss-averse share, breaker off and on."""
    summary = load_csv(ctx.results, "phase6_summary")
    reg = load_json(ctx.results, "phase6_regression")
    days = analysed_days(ctx.cfg)
    fig, ax = plt.subplots(figsize=(ctx.w1 * 1.35, 2.8))
    series = (("main_off", BLUE, "o", "Breaker off", -0.01),
              ("main_on", ORANGE, "s", "Breaker on", 0.0),
              ("lambda_1", AQUA, "^", "Control: λ = 1, breaker off", 0.01))
    for cell, color, marker, label, off in series:
        d = _p6_cell(summary, cell)
        _errorbars(ax, d["share"], d["crashes_per_1000_days_mean"], d["crashes_per_1000_days_lo"],
                   d["crashes_per_1000_days_hi"], color=color, marker=marker, label=label,
                   line=False, offset=off)
        if cell in ("main_off", "main_on"):
            fit = reg[cell]["crashes_15pct"]["headline_liquid"]["hinge"]
            s = np.linspace(float(d["share"].min()), float(d["share"].max()), 200)
            ax.plot(s + off, fitted_rate_per_1000(fit, s, days), color=color, lw=1.1,
                    ls="-" if cell == "main_off" else "--", zorder=2)
        else:
            ax.plot(d["share"] + off, d["crashes_per_1000_days_mean"], color=color, lw=0.9, ls=":", zorder=2)
    ax.set_xlabel("Loss-averse agents, share of trend-followers")
    ax.set_ylabel("Crashes per 1,000 days")
    ax.set_ylim(bottom=0)
    _pct_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK_2, lw=1.1))
    labels.append("Hinge fit (λ = 2.25)")
    ax.legend(handles, labels, loc="lower left", ncol=1)
    fig.tight_layout()
    return fig


def _ratio_panel(ax: Axes, eff: pd.DataFrame, outcome: str, color: str, ylabel: str) -> None:
    d = eff[eff["outcome"] == outcome]
    by_share = d[d["share"].notna() & (d["share"] > 0)].sort_values("share")
    pooled = pooled_row(d)
    x = np.arange(len(by_share) + 1, dtype=float)
    x[-1] += 0.5  # gap before the pooled estimate
    mean = np.r_[by_share["ratio"].to_numpy(), pooled["ratio"]]
    lo = np.r_[by_share["ratio_lo"].to_numpy(), pooled["ratio_lo"]]
    hi = np.r_[by_share["ratio_hi"].to_numpy(), pooled["ratio_hi"]]
    _errorbars(ax, x[:-1], mean[:-1], lo[:-1], hi[:-1], color=color, marker="o", label=None, line=False)
    _errorbars(ax, x[-1:], mean[-1:], lo[-1:], hi[-1:], color=INK, marker="D", label=None, line=False)
    _ref_line(ax, 1.0, ls="--", lw=0.7)
    ax.set_xticks(x, [f"{s * 100:.0f}%" for s in by_share["share"]] + ["Pooled"])
    ax.set_xlabel("Loss-averse agents, share of trend-followers")
    ax.set_ylabel(ylabel)


def fig4_la_vs_control(ctx: Context) -> Figure:
    """Phase 6: loss aversion against the λ = 1 control at the same headcount (paired)."""
    eff = load_csv(ctx.results, "phase6_loss_aversion_effect")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ctx.w2, 2.6))
    _ratio_panel(a, eff, "crashes_per_1000_days", BLUE, "Crash rate, λ = 2.25 / λ = 1")
    _ratio_panel(b, eff, "volatility", BLUE, "Volatility, λ = 2.25 / λ = 1")
    _panel_label(a, "a")
    _panel_label(b, "b")
    fig.tight_layout(w_pad=2.5)
    return fig


def figA3_crash_thresholds(ctx: Context) -> Figure:
    """Phase 6: crash rate by crash threshold (10%, 15%, 20% in 20 days)."""
    thr = load_csv(ctx.results, "phase6_crash_thresholds")
    levels = sorted(thr["threshold"].unique(), key=lambda t: float(str(t).rstrip("%")))
    fig, axes = plt.subplots(1, len(levels), figsize=(ctx.w2, 2.5))
    for i, (ax, t) in enumerate(zip(np.atleast_1d(axes), levels)):
        for cell, color, marker, label, off in (("main_off", BLUE, "o", "Breaker off", -0.006),
                                                ("main_on", ORANGE, "s", "Breaker on", 0.006)):
            d = thr[(thr["threshold"] == t) & (thr["cell"] == cell)].sort_values("share")
            _errorbars(ax, d["share"], d["mean"], d["lo"], d["hi"], color=color, marker=marker,
                       label=label, offset=off)
        ax.set_title(f"Fall of {t} or more in 20 days", loc="left")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Loss-averse share")
        _pct_axis(ax)
        _panel_label(ax, "abc"[i])
        if i == 0:
            ax.set_ylabel("Crashes per 1,000 days")
            ax.legend(loc="lower left")
    fig.tight_layout(w_pad=1.5)
    return fig


def fig5_holdings(ctx: Context) -> Figure:
    """Phase 6: the loss-averse agents' headcount against their holdings and orders."""
    h = load_csv(ctx.results, "phase6_holdings")
    d = h[h["cell"] == "main_off"].sort_values("share")
    fig, ax = plt.subplots(figsize=(ctx.w1 * 1.35, 2.7))
    ax.plot(d["share"], d["headcount_share_of_all_agents"], color=INK, ls="--", lw=1.0,
            label="Headcount (share of all agents)")
    for (col, label), color, marker in zip(
            (("la_shares_held_start", "Shares held, start of window"),
             ("la_shares_held_mean", "Shares held, average over window"),
             ("la_shares_held_end", "Shares held, end of run")), BLUE_RAMP, ("v", "o", "^")):
        _errorbars(ax, d["share"], d[f"{col}_mean"], d[f"{col}_lo"], d[f"{col}_hi"], color=color,
                   marker=marker, label=label)
    _errorbars(ax, d["share"], d["la_order_share_mean"], d["la_order_share_lo"], d["la_order_share_hi"],
               color=ORANGE, marker="s", label="Orders submitted")
    ax.set_xlabel("Loss-averse agents, share of trend-followers")
    ax.set_ylabel("Share of the market")
    ax.set_ylim(bottom=0)
    _pct_axis(ax)
    _pct_axis(ax, "y")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig6_breaker(ctx: Context) -> Figure:
    """Phase 6: breaker on minus off (paired) and how often the breaker fires."""
    eff = load_csv(ctx.results, "phase6_breaker_effect")
    halts = load_csv(ctx.results, "phase6_halts")
    d = eff[eff["outcome"] == "crashes_per_1000_days"]
    by_share = d[d["share"].notna()].sort_values("share")
    pooled = pooled_row(d)

    fig, (a, b) = plt.subplots(1, 2, figsize=(ctx.w2, 2.6))
    x = np.arange(len(by_share) + 1, dtype=float)
    x[-1] += 0.5
    _errorbars(a, x[:-1], by_share["diff"], by_share["diff_lo"], by_share["diff_hi"], color=ORANGE,
               marker="s", label=None, line=False)
    _errorbars(a, x[-1:], [pooled["diff"]], [pooled["diff_lo"]], [pooled["diff_hi"]], color=INK,
               marker="D", label=None, line=False)
    _ref_line(a, 0.0, ls="--", lw=0.7)
    a.set_xticks(x, [f"{s * 100:.0f}%" for s in by_share["share"]] + ["Pooled"])
    a.set_xlabel("Loss-averse agents, share of trend-followers")
    a.set_ylabel("Crashes per 1,000 days, on minus off")
    _panel_label(a, "a")

    m = halts[halts["cell"] == "main_on"].sort_values("share")
    _errorbars(b, m["share"], m["halts_level1_mean"], m["halts_level1_lo"], m["halts_level1_hi"],
               color=ORANGE, marker="s", label="Level 1 halts")
    n2 = float((m["halts_level2_mean"] * m["n_runs"]).sum())
    n3 = float((m["halts_level3_mean"] * m["n_runs"]).sum())
    runs = int(m["n_runs"].sum())
    b.text(0.98, 0.95, f"Level 2: {n2:.0f} in {runs:,} runs\nLevel 3: {n3:.0f}", transform=b.transAxes,
           ha="right", va="top", color=INK_2, fontsize=plt.rcParams["legend.fontsize"])
    b.set_xlabel("Loss-averse agents, share of trend-followers")
    b.set_ylabel(f"Level 1 halts per {analysed_days(ctx.cfg)}-day run")
    b.set_ylim(bottom=0)
    _pct_axis(b)
    _panel_label(b, "b")
    fig.tight_layout(w_pad=2.5)
    return fig


ROBUSTNESS_ROWS: Tuple[Tuple[str, str, str, str], ...] = (
    # (cell, reference cell, row label, group heading)
    ("lambda_1", "main_off", "λ = 1 (no loss aversion)", "Loss aversion (vs λ = 2.25, breaker off)"),
    ("lambda_1.5", "main_off", "λ = 1.5", "Loss aversion (vs λ = 2.25, breaker off)"),
    ("lambda_3", "main_off", "λ = 3", "Loss aversion (vs λ = 2.25, breaker off)"),
    ("halt_0", "main_on", "No halt (Levels 1-2)", "Halt length (vs 4 ticks)"),
    ("halt_25", "main_on", "25 ticks", "Halt length (vs 4 ticks)"),
    ("halt_rest_of_day", "main_on", "Rest of the day", "Halt length (vs 4 ticks)"),
    ("threshold_5_10_15", "main_on", "5 / 10 / 15%", "Thresholds (vs 7 / 13 / 20%)"),
    ("threshold_10_20_30", "main_on", "10 / 20 / 30%", "Thresholds (vs 7 / 13 / 20%)"),
)


def figA4_robustness(ctx: Context) -> Figure:
    """Phase 6 robustness: pooled crash-rate ratio of each cell to its reference (paired)."""
    r = load_csv(ctx.results, "phase6_robustness_paired")
    r = r[(r["outcome"] == "crashes_per_1000_days") & r["share"].isna()]
    rows: List[Tuple[float, pd.Series, str, str]] = []
    ypos, y, last_group, headings = [], 0.0, None, []
    for cell, ref, label, group in ROBUSTNESS_ROWS:
        hit = r[(r["cell"] == cell) & (r["versus"] == ref)]
        if len(hit) != 1:
            raise ValueError(f"phase6_robustness_paired has no pooled row for {cell} vs {ref}")
        if group != last_group:
            y -= 0.6 if last_group is not None else 0.0
            headings.append((y, group))
            y -= 1.0
            last_group = group
        rows.append((y, hit.iloc[0], label, group))
        ypos.append(y)
        y -= 1.0

    fig, ax = plt.subplots(figsize=(ctx.w1 * 1.6, 0.27 * (len(rows) + 2 * len(headings)) + 0.6))
    for yy, row, _, _ in rows:
        ax.hlines(yy, row["ratio_lo"], row["ratio_hi"], color=BLUE, lw=1.2)
        ax.plot(row["ratio"], yy, "o", color=BLUE, mec="white", mew=0.6)
        ax.text(1.01, yy, f"{row['ratio']:.2f} ({row['ratio_lo']:.2f}-{row['ratio_hi']:.2f})",
                transform=ax.get_yaxis_transform(), va="center", ha="left", color=INK_2,
                fontsize=plt.rcParams["legend.fontsize"])
    for yy, group in headings:
        ax.text(0.0, yy, group, transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontweight="bold", color=INK, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    ax.axvline(1.0, color=INK_2, lw=0.8, ls="--", zorder=1)
    ax.set_yticks([yy for yy, *_ in rows], [lab for _, _, lab, _ in rows])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(min(ypos) - 0.7, max(h for h, _ in headings) + 0.7)
    ax.set_xlabel("Crash rate relative to the reference cell (pooled over shares, log scale)")
    fig.tight_layout()
    return fig


ORDER_FLOW_TYPES = (
    ("fundamentalist", "Fundamentalists"),
    ("trend_follower", "Trend-followers"),
    ("loss_averse_trend_follower", "Loss-averse agents"),
    ("noise_trader", "Noise traders"),
)


def crash_order_flow(crashes: pd.DataFrame, cell: str = "main_off") -> pd.DataFrame:
    """Mean net order flow per day inside crash windows, by agent type and share.

    Returns one row per (type, share) with the mean over crashes and a normal
    95% interval (mean ± 1.96 standard errors across crashes)."""
    d = crashes[crashes["cell"] == cell]
    out = []
    for t, _ in ORDER_FLOW_TYPES:
        col = f"{t}_net_per_day"
        for share, g in d.groupby("share"):
            v = g[col].dropna().to_numpy(float)
            if len(v) == 0:
                continue
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            out.append({"type": t, "share": float(share), "n_crashes": len(v), "mean": v.mean(),
                        "lo": v.mean() - 1.96 * se, "hi": v.mean() + 1.96 * se})
    return pd.DataFrame(out)


def figA5_crash_order_flow(ctx: Context) -> Figure:
    """Phase 6: who sells during crashes, by agent type (breaker off)."""
    flow = crash_order_flow(load_csv(ctx.results, "phase6_crashes_main"))
    fig, axes = plt.subplots(1, len(ORDER_FLOW_TYPES), figsize=(ctx.w2, 2.3), sharey=True)
    for i, (ax, (t, label)) in enumerate(zip(axes, ORDER_FLOW_TYPES)):
        d = flow[flow["type"] == t].sort_values("share")
        if t == "loss_averse_trend_follower":
            d = d[d["share"] > 0]  # no such agents at share 0
        _errorbars(ax, d["share"], d["mean"], d["lo"], d["hi"], color=BLUE, marker="o", label=None)
        ax.axhline(0, color=BASELINE, lw=0.8, zorder=1)
        ax.set_title(label, loc="left")
        ax.set_xlim(-0.04, 0.54)
        ax.set_xlabel("Loss-averse share")
        _pct_axis(ax)
        _panel_label(ax, "abcd"[i])
    axes[0].set_ylabel("Net shares bought per day\nin crash windows")
    fig.tight_layout(w_pad=0.8)
    return fig


# --------------------------------------------------------------------------
# Registry, captions and command line
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FigureSpec:
    """One paper figure: how to draw it, what it reads and a draft caption."""

    func: Callable[[Context], Figure]
    sources: Tuple[str, ...]
    caption: str


FIGURES: Dict[str, FigureSpec] = {
    "fig1_calibration_fit": FigureSpec(
        fig1_calibration_fit, ("moments_comparison.csv", "validation_abs_acf.csv"),
        "Fit of the calibrated baseline to the S&P 500 (1990-2025). (a) Gap between the mean "
        "simulated moment and the real moment in block-bootstrap standard errors; filled points "
        "are calibration targets, open points were held out; the band marks the tolerance used "
        "for the stylised-fact flags. (b) Autocorrelation of absolute daily returns."),
    "fig2_tf_share_crashes": FigureSpec(
        fig2_tf_share_crashes,
        ("phase4_main.csv", "phase4_robustness.csv", "phase4_regression_main_liquid_only.json",
         "moments_comparison.csv"),
        "Crash frequency (a) and maximum drawdown (b) against the share of trend-followers among "
        "the 100 non-noise agents, 400 seeds per level, with 95% seed-bootstrap intervals. Open "
        "markers are illiquid levels (mean undefined mid-price above 2%). The dotted curve is the "
        "hinge Poisson fit on the liquid main levels; the dashed line is the S&P 500 rate."),
    "fig3_la_crash_rate": FigureSpec(
        fig3_la_crash_rate, ("phase6_summary.csv", "phase6_regression.json"),
        "Crashes (falls of 15% within 20 days) per 1,000 trading days against the share of "
        "trend-followers that are loss-averse, with the circuit breaker off and on and for the "
        "λ = 1 control, 400 seeds per point, 95% seed-bootstrap intervals. Curves are the "
        "negative-binomial hinge fits stored for each breaker setting."),
    "fig4_la_vs_control": FigureSpec(
        fig4_la_vs_control, ("phase6_loss_aversion_effect.csv",),
        "Effect of loss aversion at a fixed headcount: ratio of the outcome with λ = 2.25 to the "
        "same market with λ = 1, paired by seed, for crash rate (a) and volatility (b). Pooled "
        "averages the shares within each seed first. 95% seed-bootstrap intervals."),
    "fig5_holdings": FigureSpec(
        fig5_holdings, ("phase6_holdings.csv",),
        "Loss-averse agents as a share of all agents (headcount) against their share of all "
        "shares outstanding (start of the analysed window, average and end of run) and of "
        "submitted orders, breaker off. The gap shows the converted agents leaving the market."),
    "fig6_breaker": FigureSpec(
        fig6_breaker, ("phase6_breaker_effect.csv", "phase6_halts.csv"),
        "Circuit breaker. (a) Crash rate with the breaker on minus off, paired by seed, by "
        "loss-averse share and pooled. (b) Level 1 halts per run with the main breaker; the "
        "numbers of Level 2 and Level 3 halts are given in the panel."),
    "figA1_example_paths": FigureSpec(
        figA1_example_paths, ("phase4_paths_main.csv",),
        "Daily closing price and fundamental value for one seed (seed 0) at three trend-follower "
        "shares (main sweep), over the 500 analysed days. Gaps are days that end with one side "
        "of the order book empty, so no closing mid-price exists."),
    "figA2_tf_mechanism": FigureSpec(
        figA2_tf_mechanism, ("phase4_mechanism_main.csv", "phase4_main.csv"),
        "Crash anatomy in the main trend-follower sweep. (a) Mean fall of the log price and of "
        "the log fundamental value over crash windows. (b) Amplification ratio, the price fall "
        "divided by the fundamental fall; open markers are illiquid levels."),
    "figA3_crash_thresholds": FigureSpec(
        figA3_crash_thresholds, ("phase6_crash_thresholds.csv",),
        "Crash rate against the loss-averse share for three crash definitions, breaker off and "
        "on. Loss aversion removes 10% falls but makes 20% falls more frequent at high shares."),
    "figA4_robustness": FigureSpec(
        figA4_robustness, ("phase6_robustness_paired.csv",),
        "Robustness: crash rate of each robustness cell relative to its reference cell, paired "
        "by seed and pooled over the loss-averse shares, with 95% seed-bootstrap intervals. "
        "Loss-aversion cells are compared with λ = 2.25 (breaker off); halt and threshold cells "
        "with the main breaker (4-tick halts, 7 / 13 / 20%). Comparisons are unadjusted."),
    "figA5_crash_order_flow": FigureSpec(
        figA5_crash_order_flow, ("phase6_crashes_main.csv",),
        "Net shares bought per day inside crash windows by agent type, against the loss-averse "
        "share (breaker off). Panel (b) is the trend-followers that were not converted, (c) the "
        "loss-averse trend-followers. Mean over crashes with mean ± 1.96 standard errors."),
}


def figure_label(name: str) -> str:
    """Paper label from a figure name: ``fig3_...`` -> "Figure 3", ``figA2_...`` -> "Figure A2"."""
    return "Figure " + name.split("_", 1)[0][3:]


def write_captions(names: Sequence[str], out_dir: Path) -> Path:
    """Write ``captions.md``: each figure's file, sources and draft caption."""
    lines = ["# Figures", "", "Generated by `python plots.py` from the files in `results/`. "
             "Captions are drafts for the paper.", ""]
    for name in FIGURES:
        if name not in names:
            continue
        spec = FIGURES[name]
        lines += [f"## {figure_label(name)}: `{name}`", "", spec.caption, "",
                  "Sources: " + ", ".join(f"`results/{s}`" for s in spec.sources), ""]
    path = out_dir / "captions.md"
    path.write_text("\n".join(lines))
    return path


def make_figures(names: Optional[Sequence[str]] = None, *, results: Optional[Path] = None,
                 out_dir: Optional[Path] = None, cfg: Optional[Mapping[str, Any]] = None,
                 formats: Optional[Sequence[str]] = None) -> List[Path]:
    """Draw the named figures (all by default) and return the files written."""
    cfg = load_config() if cfg is None else cfg
    settings = plot_settings(cfg)
    results = Path(results) if results is not None else ROOT / settings["results_dir"]
    out_dir = Path(out_dir) if out_dir is not None else ROOT / settings["output_dir"]
    formats = list(formats) if formats is not None else list(settings["formats"])
    names = list(FIGURES) if names is None else list(names)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise KeyError(f"unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    apply_style(float(settings["font_size"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(results=results, cfg=cfg, settings=settings)
    written: List[Path] = []
    for name in names:
        fig = FIGURES[name].func(ctx)
        for fmt in formats:
            path = out_dir / f"{name}.{fmt}"
            kwargs = {"dpi": int(settings["png_dpi"])} if fmt == "png" else {}
            if fmt == "pdf":
                kwargs["metadata"] = {"CreationDate": None}  # same input, same bytes
            fig.savefig(path, **kwargs)
            written.append(path)
        plt.close(fig)
    if set(names) == set(FIGURES):
        written.append(write_captions(names, out_dir))
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the paper figures from saved results.")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="draw only these figures")
    parser.add_argument("--list", action="store_true", help="list the figures and exit")
    parser.add_argument("--results", type=Path, help="results folder (default from config.yaml)")
    parser.add_argument("--out", type=Path, help="output folder (default from config.yaml)")
    parser.add_argument("--formats", nargs="+", help="file formats, e.g. pdf png")
    args = parser.parse_args(argv)
    if args.list:
        for name, spec in FIGURES.items():
            print(f"{name}\n  sources: {', '.join(spec.sources)}\n  {spec.caption}\n")
        return
    for path in make_figures(args.only, results=args.results, out_dir=args.out, formats=args.formats):
        print(path)


if __name__ == "__main__":
    main()
