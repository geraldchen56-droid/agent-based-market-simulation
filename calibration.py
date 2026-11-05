"""Calibration of the baseline model to the stylised facts of a real index.

Phase 3 scope
-------------
**Method of simulated moments (MSM).** For a parameter vector ``theta`` the
model is simulated for ``n_seeds`` seeds (the same seeds for every
``theta``: common random numbers, so the objective is a deterministic
function of ``theta`` and differences between candidates are not swamped by
simulation noise). The moments of each run are averaged over seeds and
compared with the moments of the real series through

    J(theta) = sum_m ((m_sim(theta) - m_real) / se_m)^2  [+ penalty]

an identity-weighted quadratic form in *standardised* moment gaps: each gap
is divided by the standard error ``se_m`` of the real moment, estimated by
a moving-block bootstrap of the real returns (``metrics.block_bootstrap_se``),
so that a moment the data pin down precisely (volatility, lag-1
autocorrelation) weighs more than one it measures loosely (kurtosis). The
full optimal-weighting MSM (Duffie and Singleton 1993) would replace the
diagonal by the inverse bootstrap covariance; the diagonal version is the
transparent choice Gerald approved.

**Penalty.** A parameter set under which the book is empty on more than
``max_undefined_mid`` (2%) of ticks is not an acceptable market whatever
its moments, so the objective adds ``penalty_scale * ((u - 0.02) / 0.02)^2``
when the mean undefined-mid fraction ``u`` exceeds 2%. Without it the
optimiser is drawn to configurations where aggressive trend-followers
empty one side of the book for most of the day.

**Targets** (``metrics.CALIBRATION_MOMENTS``): daily volatility, excess
kurtosis, lag-1 autocorrelation of returns, autocorrelation of absolute
returns at lags 1, 5, 10 and 20. **Held out** for validation: the Hill tail
index and the decay of the absolute-return autocorrelation out to lag 50.

**Free parameters**: fundamentalist gain ``g_f``, trend gain ``g_c``,
noise-trader return standard deviation ``sigma_n`` and the maximum
trend-follower horizon ``L_max`` (days). The first three are optimised in
log space (they are positive scales); ``L_max`` is an integer, so the
search treats it as a real number and rounds it inside the objective.
Everything else (population 50 / 50 / 100, ``k_max``, fundamental
volatility, order size, endowments) stays at the baseline.

**Search**: a coarse grid first (``calibration.grid``), then Nelder-Mead
(SciPy) started from the best grid point with an initial simplex of
``initial_step`` in each coordinate. Nelder-Mead needs no gradient, which
matters because the objective is piecewise constant in ``L_max`` and only
approximately smooth elsewhere.

Stages (``python calibration.py --stage ...``): ``real`` computes the
target moments and their standard errors; ``grid`` evaluates the grid;
``refine`` runs Nelder-Mead; ``apply`` writes the calibrated values into
``config.yaml``; ``report`` produces the moment comparison, burn-in check
and validation tables; ``all`` runs everything in order.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

import metrics
from config import DEFAULT_CONFIG_PATH, load_config
from market import run_simulation

RESULTS_DIR = Path(__file__).with_name("results")
PARAM_NAMES = ["reversion_gain", "trend_gain", "noise_return_std", "max_window_days"]
PARAM_PATHS = {
    "reversion_gain": ("agents", "fundamentalist", "reversion_gain"),
    "trend_gain": ("agents", "trend_follower", "trend_gain"),
    "noise_return_std": ("agents", "noise_trader", "return_std"),
    "max_window_days": ("agents", "trend_follower", "max_window_days"),
}


# -- parameter handling --------------------------------------------------------


def set_param(cfg: Dict[str, Any], name: str, value: float) -> None:
    block = cfg
    for key in PARAM_PATHS[name][:-1]:
        block = block[key]
    block[PARAM_PATHS[name][-1]] = int(round(value)) if name == "max_window_days" else float(value)


def get_param(cfg: Mapping[str, Any], name: str) -> float:
    block: Any = cfg
    for key in PARAM_PATHS[name]:
        block = block[key]
    return block


def with_params(cfg: Mapping[str, Any], params: Mapping[str, float]) -> Dict[str, Any]:
    c = copy.deepcopy(dict(cfg))
    for name, value in params.items():
        set_param(c, name, value)
    return c


def to_vector(params: Mapping[str, float]) -> np.ndarray:
    """Optimiser coordinates: log of the three scales, L_max as is."""
    return np.array([math.log(params["reversion_gain"]), math.log(params["trend_gain"]),
                     math.log(params["noise_return_std"]), float(params["max_window_days"])])


def from_vector(x: Sequence[float]) -> Dict[str, float]:
    return {
        "reversion_gain": math.exp(x[0]),
        "trend_gain": math.exp(x[1]),
        "noise_return_std": math.exp(x[2]),
        "max_window_days": int(round(max(1.0, x[3]))),
    }


# -- simulation of moments -------------------------------------------------------


def _one_run(args: Tuple[Dict[str, Any], int, int, int]) -> Dict[str, float]:
    cfg, seed, n_days, burn_in = args
    result = run_simulation(cfg, seed, n_days)
    return metrics.moments_from_result(result, burn_in)


def simulate_moments(cfg: Mapping[str, Any], seeds: Iterable[int], n_days: int, burn_in: int,
                     pool: Optional[Pool] = None) -> pd.DataFrame:
    """One row of moments per seed (common random numbers: the caller passes
    the same seeds for every parameter vector)."""
    jobs = [(dict(cfg), int(s), int(n_days), int(burn_in)) for s in seeds]
    rows = pool.map(_one_run, jobs) if pool is not None else [_one_run(j) for j in jobs]
    return pd.DataFrame(rows)


# -- real targets ------------------------------------------------------------


def real_targets(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Moments of the real series and their block-bootstrap standard errors."""
    cal = cfg["calibration"]
    an = cfg["analysis"]
    df = metrics.load_index_csv(Path(__file__).parent / cal["real_data"]["path"],
                                cal["real_data"]["start"], cal["real_data"]["end"])
    r = df["log_return"].to_numpy()[1:]
    names = list(metrics.CALIBRATION_MOMENTS) + list(metrics.VALIDATION_MOMENTS)
    moments = metrics.moments_from_returns(r, hill_fraction=an["hill_tail_fraction"])
    se = metrics.block_bootstrap_se(r, names, block_length=cal["bootstrap"]["block_length"],
                                    n_boot=cal["bootstrap"]["n_boot"], seed=cal["bootstrap"]["seed"],
                                    hill_fraction=an["hill_tail_fraction"])
    closes = metrics.moments_from_closes(
        df["Adj Close"].to_numpy(), crash_threshold=an["crash"]["threshold"],
        crash_window=an["crash"]["window_days"], robustness_thresholds=an["crash"]["robustness_thresholds"],
        hill_fraction=an["hill_tail_fraction"])
    return {
        "source": cal["real_data"]["path"],
        "start": str(df["Date"].iloc[0].date()), "end": str(df["Date"].iloc[-1].date()),
        "n_days": int(len(df)),
        "moments": {k: float(moments[k]) for k in names},
        "se": se,
        "drawdowns": {k: float(v) for k, v in closes.items() if "crash" in k or "drawdown" in k},
    }


# -- objective -----------------------------------------------------------------


class Objective:
    """Callable MSM objective with an evaluation log."""

    def __init__(self, cfg: Mapping[str, Any], targets: Mapping[str, Any], pool: Optional[Pool],
                 cache: Optional[pd.DataFrame] = None) -> None:
        """``cache`` holds rows of an earlier evaluation log. A parameter set
        found in it is not simulated again: its logged row is reused. Runs are
        seeded, so a cached row equals what a fresh evaluation would return,
        and a deterministic optimiser restarted with the cache retraces its
        earlier path before continuing (used to resume an interrupted run)."""
        self.cfg = cfg
        self.targets = targets
        self.pool = pool
        cal = cfg["calibration"]
        self.seeds = list(range(int(cal["n_seeds"])))
        self.n_days = int(cfg["analysis"]["n_days"])
        self.burn_in = int(cfg["analysis"]["burn_in_days"])
        self.max_undefined = float(cal["max_undefined_mid"])
        self.penalty_scale = float(cal["penalty_scale"])
        self.moment_names = list(metrics.CALIBRATION_MOMENTS)
        self.log: List[Dict[str, float]] = []
        self.cache = cache if cache is not None and len(cache) else None
        self.cache_hits = 0

    def _cached(self, params: Mapping[str, float]) -> Optional[Dict[str, float]]:
        """Logged row for ``params`` if the cache holds it, else ``None``."""
        if self.cache is None:
            return None
        mask = np.ones(len(self.cache), dtype=bool)
        for name in PARAM_NAMES:
            mask &= np.isclose(self.cache[name].to_numpy(dtype=float), float(params[name]), rtol=1e-12, atol=0.0)
        if not mask.any():
            return None
        return {k: float(v) for k, v in self.cache.loc[mask].iloc[0].items()}

    def gaps(self, sim_mean: Mapping[str, float]) -> Dict[str, float]:
        m, se = self.targets["moments"], self.targets["se"]
        return {k: (sim_mean[k] - m[k]) / se[k] for k in self.moment_names}

    def evaluate(self, params: Mapping[str, float]) -> Dict[str, float]:
        cached = self._cached(params)
        if cached is not None:
            self.cache_hits += 1
            self.log.append(cached)
            return cached
        t0 = time.time()
        table = simulate_moments(with_params(self.cfg, params), self.seeds, self.n_days, self.burn_in, self.pool)
        mean = table.mean(numeric_only=True)
        gaps = self.gaps(mean)
        undefined = float(mean["undefined_mid_fraction"])
        fit = float(sum(g * g for g in gaps.values()))
        excess = max(0.0, undefined - self.max_undefined) / self.max_undefined
        penalty = self.penalty_scale * excess * excess
        row: Dict[str, float] = {**{k: float(v) for k, v in params.items()}}
        row.update({f"sim_{k}": float(mean[k]) for k in self.moment_names + metrics.VALIDATION_MOMENTS})
        row.update({f"gap_{k}": float(v) for k, v in gaps.items()})
        row.update(undefined_mid_fraction=undefined, fit=fit, penalty=penalty,
                   objective=fit + penalty, seconds=time.time() - t0)
        self.log.append(row)
        return row

    def __call__(self, x: Sequence[float]) -> float:
        return self.evaluate(from_vector(x))["objective"]


# -- stages ----------------------------------------------------------------


def stage_real(cfg: Mapping[str, Any], out: Path) -> Dict[str, Any]:
    targets = real_targets(cfg)
    (out / "real_moments.json").write_text(json.dumps(targets, indent=2))
    rows = [{"moment": k, "real": targets["moments"][k], "se": targets["se"][k],
             "role": "target" if k in metrics.CALIBRATION_MOMENTS else "validation"}
            for k in targets["moments"]]
    pd.DataFrame(rows).to_csv(out / "real_moments.csv", index=False)
    return targets


def load_targets(out: Path) -> Dict[str, Any]:
    return json.loads((out / "real_moments.json").read_text())


def stage_grid(cfg: Mapping[str, Any], targets: Mapping[str, Any], out: Path, pool: Optional[Pool],
               verbose: bool = True) -> pd.DataFrame:
    obj = Objective(cfg, targets, pool)
    grid = cfg["calibration"]["grid"]
    points = list(product(*(grid[name] for name in PARAM_NAMES)))
    for i, values in enumerate(points):
        row = obj.evaluate(dict(zip(PARAM_NAMES, values)))
        if verbose:
            print(f"grid {i + 1}/{len(points)} {dict(zip(PARAM_NAMES, values))} "
                  f"J={row['objective']:.1f} (fit {row['fit']:.1f}, undef {row['undefined_mid_fraction']:.3f}) "
                  f"{row['seconds']:.0f}s", flush=True)
        pd.DataFrame(obj.log).to_csv(out / "calibration_grid.csv", index=False)
    return pd.DataFrame(obj.log)


def stage_refine(cfg: Mapping[str, Any], targets: Mapping[str, Any], out: Path, pool: Optional[Pool],
                 verbose: bool = True, resume: bool = False) -> Dict[str, Any]:
    """Nelder-Mead from the best grid point. With ``resume`` the evaluations
    already in ``calibration_nelder_mead.csv`` are reused, so an interrupted
    run continues where it stopped and reaches the same result."""
    grid = pd.read_csv(out / "calibration_grid.csv")
    best = grid.loc[grid["objective"].idxmin()]
    start = {name: float(best[name]) for name in PARAM_NAMES}
    nm = cfg["calibration"]["nelder_mead"]
    trace_path = out / "calibration_nelder_mead.csv"
    cache = pd.read_csv(trace_path) if resume and trace_path.exists() else None
    obj = Objective(cfg, targets, pool, cache=cache)
    x0 = to_vector(start)
    steps = np.array(nm["initial_step"], dtype=float)
    simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))])

    def fun(x: np.ndarray) -> float:
        value = obj(x)
        if verbose:
            p = from_vector(x)
            print(f"NM eval {len(obj.log)} {p} J={value:.1f} (cache hits {obj.cache_hits})", flush=True)
        pd.DataFrame(obj.log).to_csv(trace_path, index=False)
        return value

    res = optimize.minimize(fun, x0, method="Nelder-Mead",
                            options=dict(initial_simplex=simplex, maxfev=int(nm["max_evaluations"]),
                                         xatol=float(nm["xatol"]), fatol=float(nm["fatol"]), adaptive=False))
    trace = pd.DataFrame(obj.log)
    best_row = trace.loc[trace["objective"].idxmin()]
    final = {name: float(best_row[name]) for name in PARAM_NAMES}
    final["max_window_days"] = int(round(final["max_window_days"]))
    result = {
        "grid_best": {**start, "objective": float(best["objective"])},
        "nelder_mead": {"evaluations": int(len(trace)), "converged": bool(res.success),
                        "message": str(res.message), "objective": float(best_row["objective"]),
                        "fit": float(best_row["fit"]), "penalty": float(best_row["penalty"])},
        "parameters": final,
        "simulated_moments": {k: float(best_row[f"sim_{k}"]) for k in metrics.CALIBRATION_MOMENTS + metrics.VALIDATION_MOMENTS},
        "standardised_gaps": {k: float(best_row[f"gap_{k}"]) for k in metrics.CALIBRATION_MOMENTS},
        "undefined_mid_fraction": float(best_row["undefined_mid_fraction"]),
    }
    (out / "calibration_result.json").write_text(json.dumps(result, indent=2))
    return result


def stage_apply(config_path: Path, out: Path) -> Dict[str, float]:
    """Write the calibrated values into ``config.yaml`` in place, keeping
    comments, and record them under ``calibration.calibrated``."""
    params = json.loads((out / "calibration_result.json").read_text())["parameters"]
    text = config_path.read_text()
    text = _replace_scalar(text, ("agents", "fundamentalist"), "reversion_gain", params["reversion_gain"])
    text = _replace_scalar(text, ("agents", "trend_follower"), "trend_gain", params["trend_gain"])
    text = _replace_scalar(text, ("agents", "trend_follower"), "max_window_days", params["max_window_days"])
    text = _replace_scalar(text, ("agents", "noise_trader"), "return_std", params["noise_return_std"])
    config_path.write_text(text)
    load_config(config_path)  # validate what was written
    return params


def _replace_scalar(text: str, block_path: Sequence[str], key: str, value: float) -> str:
    """Replace ``key: <value>`` inside the nested block ``block_path`` of a
    YAML text, assuming two-space indentation per level."""
    lines = text.split("\n")
    depth = 0
    i = 0
    while depth < len(block_path):
        pattern = re.compile(rf"^{'  ' * depth}{re.escape(block_path[depth])}:\s*$")
        while i < len(lines) and not pattern.match(lines[i]):
            i += 1
        if i == len(lines):
            raise ValueError(f"config: block {'.'.join(block_path)} not found")
        depth += 1
        i += 1
    indent = "  " * depth
    pattern = re.compile(rf"^({re.escape(indent)}{re.escape(key)}:\s*)([^#\s]+)(.*)$")
    while i < len(lines):
        if lines[i].strip() and not lines[i].startswith(indent):
            break  # left the block
        m = pattern.match(lines[i])
        if m:
            rendered = str(int(value)) if isinstance(value, int) else f"{value:.6g}"
            lines[i] = f"{m.group(1)}{rendered}{m.group(3)}"
            return "\n".join(lines)
        i += 1
    raise ValueError(f"config: key {'.'.join(block_path)}.{key} not found")


def stage_report(cfg: Mapping[str, Any], targets: Mapping[str, Any], out: Path, pool: Optional[Pool]) -> None:
    """Moment comparison at the calibrated baseline, burn-in sensitivity,
    validation moments and the absolute-return autocorrelation figure."""
    an = cfg["analysis"]
    cal = cfg["calibration"]
    seeds = list(range(int(cal["n_seeds"])))
    n_days, burn_in = int(an["n_days"]), int(an["burn_in_days"])

    # Full per-seed table at the calibrated baseline (also used for the burn-in check).
    jobs = [(dict(cfg), int(s), n_days) for s in seeds]
    results = pool.map(_run_only, jobs) if pool is not None else [_run_only(j) for j in jobs]
    kw = dict(crash_threshold=an["crash"]["threshold"], crash_window=an["crash"]["window_days"],
              robustness_thresholds=an["crash"]["robustness_thresholds"], hill_fraction=an["hill_tail_fraction"])
    per_seed = pd.DataFrame([metrics.moments_from_result(r, burn_in, **kw) for r in results])
    per_seed.to_csv(out / "baseline_moments_by_seed.csv", index=False)

    # Comparison table: real vs simulated mean and across-seed sd.
    rows = []
    for k in metrics.CALIBRATION_MOMENTS + metrics.VALIDATION_MOMENTS:
        rows.append({"moment": k, "role": "target" if k in metrics.CALIBRATION_MOMENTS else "validation",
                     "real": targets["moments"][k], "real_se": targets["se"][k],
                     "sim_mean": per_seed[k].mean(), "sim_sd": per_seed[k].std(ddof=1),
                     "standardised_gap": (per_seed[k].mean() - targets["moments"][k]) / targets["se"][k]})
    for k, v in targets["drawdowns"].items():
        rows.append({"moment": k, "role": "descriptive", "real": v, "real_se": math.nan,
                     "sim_mean": per_seed[k].mean(), "sim_sd": per_seed[k].std(ddof=1), "standardised_gap": math.nan})
    pd.DataFrame(rows).to_csv(out / "moments_comparison.csv", index=False)

    # Burn-in sensitivity (appendix).
    burn_rows = []
    for b in an["burn_in_check_days"]:
        tbl = pd.DataFrame([metrics.moments_from_result(r, int(b), **kw) for r in results])
        row = {"burn_in_days": int(b), "analysed_days": int(n_days - b)}
        for k in metrics.CALIBRATION_MOMENTS + ["hill_tail_index", "crashes_per_1000_days", "max_drawdown"]:
            row[f"{k}_mean"] = tbl[k].mean()
            row[f"{k}_sd"] = tbl[k].std(ddof=1)
        burn_rows.append(row)
    pd.DataFrame(burn_rows).to_csv(out / "burn_in_check.csv", index=False)

    # Validation: |r| autocorrelation decay to lag 50, real vs simulated.
    lags = list(range(1, 51))
    real_acf = real_abs_acf(cfg, out, lags)
    sim_acf = np.array([[metrics.autocorrelation(np.abs(metrics.log_returns(metrics.analysed_closes(r.days, burn_in))), k)
                         for k in lags] for r in results])
    val = pd.DataFrame({"lag": lags, "real": [real_acf[k] for k in lags],
                        "sim_mean": sim_acf.mean(axis=0), "sim_sd": sim_acf.std(axis=0, ddof=1)})
    val.to_csv(out / "validation_abs_acf.csv", index=False)
    _plot_abs_acf(val, out / "validation_abs_acf.png")


def real_abs_acf(cfg: Mapping[str, Any], out: Path, lags: Sequence[int]) -> Dict[int, float]:
    """Absolute-return autocorrelation of the real series at ``lags``. Read
    from the index CSV when it is present (``data/*.csv`` is not tracked);
    otherwise from the ``real`` column of an earlier
    ``validation_abs_acf.csv``, which holds the same numbers."""
    cal = cfg["calibration"]
    csv_path = Path(__file__).parent / cal["real_data"]["path"]
    if csv_path.exists():
        real_df = metrics.load_index_csv(csv_path, cal["real_data"]["start"], cal["real_data"]["end"])
        return metrics.abs_autocorrelations(real_df["log_return"].to_numpy()[1:], lags)
    stored = out / "validation_abs_acf.csv"
    if not stored.exists():
        raise FileNotFoundError(f"{csv_path} is missing and {stored} holds no stored real ACF")
    prev = pd.read_csv(stored).set_index("lag")["real"]
    missing = [k for k in lags if k not in prev.index]
    if missing:
        raise ValueError(f"{stored} lacks lags {missing}")
    return {int(k): float(prev[k]) for k in lags}


def _run_only(args: Tuple[Dict[str, Any], int, int]):
    cfg, seed, n_days = args
    return run_simulation(cfg, seed, n_days)


def _plot_abs_acf(val: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(val["lag"], val["real"], "k-", lw=1.2, label="S&P 500, 1990-2025")
    ax.plot(val["lag"], val["sim_mean"], "C0-", lw=1.2, label="Model, mean over seeds")
    ax.fill_between(val["lag"], val["sim_mean"] - val["sim_sd"], val["sim_mean"] + val["sim_sd"],
                    color="C0", alpha=0.2, label="Model, ±1 sd across seeds")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Lag (trading days)")
    ax.set_ylabel("Autocorrelation of |r|")
    ax.set_title("Volatility clustering: absolute-return autocorrelation (lags 1-20 targeted, 21-50 held out)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -- CLI --------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Calibrate the baseline by the method of simulated moments.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--stage", choices=["real", "grid", "refine", "apply", "report", "all"], default="all")
    parser.add_argument("--results", default=str(RESULTS_DIR))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true",
                        help="refine: reuse evaluations already in calibration_nelder_mead.csv")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    stages = ["real", "grid", "refine", "apply", "report"] if args.stage == "all" else [args.stage]

    with Pool(max(1, args.workers)) as pool:
        targets: Optional[Dict[str, Any]] = None
        for stage in stages:
            t0 = time.time()
            if stage == "real":
                targets = stage_real(cfg, out)
                print(json.dumps({k: targets[k] for k in ("source", "start", "end", "n_days", "moments", "se")}, indent=1))
            else:
                targets = targets or load_targets(out)
                if stage == "grid":
                    stage_grid(cfg, targets, out, pool)
                elif stage == "refine":
                    print(json.dumps(stage_refine(cfg, targets, out, pool, resume=args.resume), indent=1))
                elif stage == "apply":
                    print("config.yaml updated with", stage_apply(config_path, out))
                    cfg = load_config(config_path)
                elif stage == "report":
                    stage_report(cfg, targets, out, pool)
                    print(pd.read_csv(out / "moments_comparison.csv").to_string())
            print(f"stage {stage} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
