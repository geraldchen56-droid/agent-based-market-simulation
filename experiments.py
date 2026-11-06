"""Phase 4: how the share of trend-followers drives crash frequency.

Design (approved protocol)
--------------------------
All calibrated parameters are held at their Phase 3b values. Only the
population mix changes.

* **Main sweep.** The trend-follower share runs from 0% to 60% in steps of
  5%. The share is the fraction of the *non-noise* pool (fundamentalists
  plus trend-followers, 100 agents at the baseline): trend-followers
  replace fundamentalists one for one and the 100 noise traders are kept,
  so the baseline 50 / 50 / 100 population is the 50% point. (A share of the
  whole population cannot reach 60% while replacing only fundamentalists.)
* **Robustness sweep.** The same *numbers* of trend-followers (0, 10, ...,
  60) replace noise traders instead, with the 50 fundamentalists kept, so
  the two sweeps differ only in whom the trend-followers displace.
* ``n_seeds`` seeds per share level (100 by default), runs of ``n_days``
  days with the first ``burn_in_days`` discarded, the *same* seeds at every
  level (common random numbers; because the population size or mix differs
  the random streams diverge after the first draw, so the pairing reduces
  but does not remove seed noise between levels).

Outcomes per run (then per level: mean and 95% bootstrap confidence
interval across seeds): crashes per 1,000 days at the 15% / 20-day
definition (10% and 20% as robustness), mean crash depth and duration,
maximum drawdown, volatility, excess kurtosis, lag-1 return
autocorrelation, mean absolute mispricing ``|log p - log f|``, and the
undefined-mid fraction.

Analysis
--------
* **Regression.** A Poisson regression of the crash count per run on the
  share, ``log E[count] = a + b * share``; the effect size is the rate
  ratio per ten percentage points, ``exp(0.1 b)``. The Pearson dispersion
  (chi-squared over degrees of freedom) is reported; when it exceeds
  ``overdispersion_limit`` a negative-binomial (NB2) regression is fitted
  by maximum likelihood and reported instead (both are kept in the table).
* **Nonlinearity.** The linear model is compared with a quadratic one and
  with a hinge (piecewise-linear) model whose knot is chosen by maximum
  likelihood among the interior share levels. Likelihood-ratio statistics
  are reported; the hinge statistic is not chi-squared distributed because
  the knot is searched, so the knot's location is also bootstrapped across
  seeds. "Where crash risk accelerates" is the hinge knot when the hinge
  beats the linear model and the slope beyond the knot is larger.
* **Mechanism.** Inside each crash window (peak day to trough day) the net
  demand of each agent type (signed submitted order quantity) is compared
  with its net demand on ordinary days, and the fall of the fundamental over
  the window is compared with the fall of the price. A crash "starts with a
  fundamental shock amplified by trend-followers" when the fundamental
  fell, the price fell by more, and trend-followers were net sellers while
  fundamentalists were net buyers.
* **Realism.** A share level "matches the S&P 500" when every calibration
  moment is within ``stylised_fact_tolerance_se`` bootstrap standard errors
  of the real moment and the undefined-mid fraction is below the
  calibration limit.

Outputs go to ``results/phase4_*.csv`` and ``.png``; everything is
reproducible from ``config.yaml`` and the seeds.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import hashlib
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

import metrics
from config import DEFAULT_CONFIG_PATH, load_config
from market import Market, n_loss_averse

RESULTS_DIR = Path(__file__).with_name("results")
AGENT_TYPES = ("fundamentalist", "trend_follower", "noise_trader")
# Phase 6 adds the converted trend-followers as a fourth type (agents.py).
LA_TYPE = "loss_averse_trend_follower"
ALL_TYPES = AGENT_TYPES + (LA_TYPE,)
OUTCOMES: List[str] = [
    "crashes_per_1000_days", "crashes_per_1000_days_thr10", "crashes_per_1000_days_thr20",
    "n_crashes", "mean_crash_drawdown", "mean_crash_duration", "max_drawdown",
    "volatility", "excess_kurtosis", "ac_r_1", "ac_abs_1", "ac_abs_5", "ac_abs_10", "ac_abs_20",
    "hill_tail_index", "mean_abs_mispricing", "undefined_mid_fraction",
    "trend_follower_wealth_share_start", "trend_follower_wealth_share_end",
]


# -- population -----------------------------------------------------------------


def population_for_share(cfg: Mapping[str, Any], share: float, replace: str) -> Dict[str, Any]:
    """Config with the trend-follower share set to ``share``.

    ``replace = "fundamentalist"``: the non-noise pool (fundamentalists +
    trend-followers at the baseline) is split ``share`` / ``1 - share``;
    noise traders unchanged. ``replace = "noise_trader"``: the same number
    of trend-followers is taken from the noise traders; fundamentalists
    unchanged. ``share`` is relative to the baseline non-noise pool in both
    cases, so a given share means the same number of trend-followers.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must lie in [0, 1], got {share}")
    if replace not in ("fundamentalist", "noise_trader"):
        raise ValueError(f"replace must be 'fundamentalist' or 'noise_trader', got {replace!r}")
    c = copy.deepcopy(dict(cfg))
    a = c["agents"]
    n_f0, n_t0, n_n0 = (int(a[t]["count"]) for t in AGENT_TYPES)
    pool = n_f0 + n_t0
    n_tf = int(round(share * pool))
    if replace == "fundamentalist":
        n_f, n_n = pool - n_tf, n_n0
    else:
        n_f, n_n = n_f0, n_n0 - n_tf
    if min(n_f, n_n) < 0:
        raise ValueError(f"share {share} replacing {replace} gives a negative count")
    a["fundamentalist"]["count"] = n_f
    a["trend_follower"]["count"] = n_tf
    a["noise_trader"]["count"] = n_n
    return c


# -- one run ----------------------------------------------------------------------


def daily_net_demand(ticks: pd.DataFrame, types: Sequence[str] = AGENT_TYPES) -> pd.DataFrame:
    """Signed submitted order quantity per day and agent type (buy +, sell -),
    one column per type in ``types``, zero where a type did not act."""
    flow = ticks["order_sign"] * ticks["order_quantity"]
    table = flow.astype(float).groupby([ticks["day"], ticks["agent_type"]]).sum().unstack(fill_value=0.0)
    for t in types:
        if t not in table.columns:
            table[t] = 0.0
    return table[list(types)].astype(float)


def mean_abs_mispricing(closes: np.ndarray, fundamentals: np.ndarray) -> float:
    """Mean of ``|log p_t - log f_t|`` over days with a defined close
    (closes forward filled first, as in the return calculation)."""
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().to_numpy()
    f = np.asarray(fundamentals, dtype=float)
    ok = ~np.isnan(p)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(np.log(p[ok]) - np.log(f[ok]))))


def crash_records(closes: np.ndarray, fundamentals: np.ndarray, net: pd.DataFrame,
                  threshold: float, window: int, lead_days: int = 3) -> List[Dict[str, float]]:
    """One record per crash episode: price and fundamental log change from
    peak to trough, net demand by type over the window and over its first
    ``lead_days`` days (per day), and the window length in days. ``net`` is
    indexed like ``closes`` (analysed days)."""
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().to_numpy()
    f = np.asarray(fundamentals, dtype=float)
    # The detector drops leading days with no defined close (nothing to
    # forward fill from), so its day indices start at the first defined
    # close; shift them back onto this series' indexing.
    defined = np.flatnonzero(~np.isnan(p))
    if len(defined) == 0:
        return []
    offset = int(defined[0])
    out = []
    for ep in metrics.detect_crashes(p, threshold, window):
        peak, b = ep.peak + offset, ep.trough + offset
        # The detector dates the peak at the first day of a plateau; the fall
        # starts on the last day at the peak price, so use that day.
        a = peak + int(np.flatnonzero(p[peak:b + 1] == p[peak])[-1])
        span = max(1, b - a)
        win = net.iloc[a:b + 1]
        lead = net.iloc[a:min(b, a + lead_days) + 1]
        rec = {
            "peak_day": float(a), "trough_day": float(b), "duration_days": float(b - a),
            "drawdown": float(ep.drawdown),
            "dlog_price": float(math.log(p[b] / p[a])),
            "dlog_fundamental": float(math.log(f[b] / f[a])),
            "dlog_fundamental_pre": float(math.log(f[a] / f[max(0, a - window)])),
        }
        for t in (t for t in ALL_TYPES if t in net.columns):
            rec[f"{t}_net_per_day"] = float(win[t].sum() / (span + 1))
            rec[f"{t}_net_lead_per_day"] = float(lead[t].mean())
        out.append(rec)
    return out


def wealth_shares(market: Market) -> Dict[str, float]:
    """Each agent type's share of total mark-to-market wealth (cash plus
    shares valued at the current reference price). The headcount share is
    fixed, but with no borrowing an agent's orders are capped by what it
    owns, so this is the share of the market each type can actually move
    (DESIGN_LOG 3b.4)."""
    p = market.reference_price
    w = {t: 0.0 for t in ALL_TYPES}
    for ag in market.agents:
        w[ag.type_name] += ag.cash + ag.shares * p
    total = sum(w.values())
    return {t: v / total for t, v in w.items()}


def la_holdings(agents: Sequence[Any], total_shares: int) -> float:
    """Loss-averse agents' share of all shares held (the total is conserved
    by trading, so it is fixed for a run)."""
    return float(sum(a.shares for a in agents) / total_shares) if total_shares else 0.0


def treatment_outcomes(ticks: pd.DataFrame, halts: pd.DataFrame, burn_in: int) -> Dict[str, float]:
    """Phase 6 outcomes over the analysed days: the loss-averse agents' share
    of submitted orders and the rate at which their activations produce an
    order, and the circuit-breaker activity (halts by level, halted ticks,
    days with a halt). Zero or NaN where the treatment is absent."""
    t = ticks[ticks["day"] >= burn_in]
    out: Dict[str, float] = {}
    sent = t["order_sign"] != 0
    la = t["agent_type"] == LA_TYPE
    out["la_order_share"] = float((sent & la).sum() / sent.sum()) if sent.any() else float("nan")
    out["la_order_rate"] = float((sent & la).sum() / la.sum()) if la.any() else float("nan")
    out["halted_tick_fraction"] = float(t["halted"].mean()) if len(t) else float("nan")
    h = halts[halts["day"] >= burn_in] if len(halts) else halts
    for lv in (1, 2, 3):
        out[f"n_halts_level{lv}"] = float((h["level"] == lv).sum()) if len(h) else 0.0
    out["halt_days"] = float(h["day"].nunique()) if len(h) else 0.0
    return out


def run_one(args: Tuple[Dict[str, Any], int, int, int, Dict[str, Any], bool]) -> Dict[str, Any]:
    """Simulate one seed and reduce it to the per-run outcomes, the crash
    records and (optionally) the daily close / fundamental path."""
    cfg, seed, n_days, burn_in, crash, keep_path = args
    # Stepping the market by hand is the same tick sequence as
    # run_simulation; it only lets the wealth shares be read at the end of
    # the burn-in as well as at the end of the run (DESIGN_LOG 3b.4), and the
    # loss-averse agents' share of shares held at the end of every analysed
    # day (DESIGN_LOG 6.2).
    m = Market(cfg, seed)
    treated = [a for a in m.agents if a.type_name == LA_TYPE]
    total_shares = int(sum(a.shares for a in m.agents))
    for _ in range(burn_in * m.ticks_per_day):
        m.step()
    share_start = wealth_shares(m)
    held_start = la_holdings(treated, total_shares)
    held = []
    for _ in range(n_days - burn_in):
        for _ in range(m.ticks_per_day):
            m.step()
        held.append(la_holdings(treated, total_shares))
    share_end = wealth_shares(m)
    result = m.collect()
    days = result.days.iloc[burn_in:].reset_index(drop=True)
    closes = days["close"].to_numpy(dtype=float)
    fund = days["fundamental_close"].to_numpy(dtype=float)
    kw = dict(crash_threshold=crash["threshold"], crash_window=crash["window_days"],
              robustness_thresholds=crash["robustness_thresholds"], hill_fraction=crash["hill_tail_fraction"])
    mom = metrics.moments_from_result(result, burn_in, **kw)
    net = daily_net_demand(result.ticks, ALL_TYPES)
    net = net.reindex(range(burn_in, burn_in + len(days)), fill_value=0.0).reset_index(drop=True)
    recs = crash_records(closes, fund, net, crash["threshold"], crash["window_days"])
    mom["mean_crash_duration"] = float(np.mean([r["duration_days"] for r in recs])) if recs else float("nan")
    mom["mean_abs_mispricing"] = mean_abs_mispricing(closes, fund)
    for t in ALL_TYPES:
        mom[f"{t}_net_per_day_all"] = float(net[t].mean())
        mom[f"{t}_wealth_share_start"] = share_start[t]
        mom[f"{t}_wealth_share_end"] = share_end[t]
    mom["n_loss_averse"] = float(len(treated))
    mom["la_shares_held_start"] = held_start
    mom["la_shares_held_mean"] = float(np.mean(held)) if held else float("nan")
    mom["la_shares_held_end"] = held[-1] if held else float("nan")
    mom.update(treatment_outcomes(result.ticks, result.halts, burn_in))
    out: Dict[str, Any] = {"moments": mom, "crashes": recs}
    if keep_path:
        out["path"] = {"close": closes.tolist(), "fundamental": fund.tolist()}
    return out


# -- sweeps ---------------------------------------------------------------------


def level_cache_key(c: Mapping[str, Any], seeds: Sequence[int], n_days: int, burn_in: int,
                    crash: Mapping[str, Any], path_seed: Optional[int]) -> str:
    """Hash of everything that determines one share level's runs, so a cached
    level is reused only when the configuration, seeds and run length are
    identical."""
    blob = json.dumps({"cfg": c, "seeds": [int(s) for s in seeds], "n_days": n_days, "burn_in": burn_in,
                       "crash": crash, "path_seed": path_seed}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def run_sweep(cfg: Mapping[str, Any], shares: Sequence[float], replace: str, seeds: Sequence[int],
              pool: Optional[Pool] = None, path_seed: Optional[int] = None,
              verbose: bool = True, cache_dir: Optional[Path] = None,
              ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[float, Dict[str, list]]]:
    """Run every (share, seed) pair. Returns the per-run outcome table, the
    pooled crash records (with share and seed) and the example paths.

    With ``cache_dir``, each finished share level is saved there and reused
    on a later call with the same inputs, so an interrupted sweep resumes at
    the first unfinished level. Caching changes nothing in the results:
    every run is seeded, so a cached level equals a rerun level."""
    an = cfg["analysis"]
    crash = dict(an["crash"], hill_tail_fraction=an["hill_tail_fraction"])
    n_days, burn_in = int(an["n_days"]), int(an["burn_in_days"])
    rows, recs, paths = [], [], {}
    for share in shares:
        c = population_for_share(cfg, share, replace)
        counts = {t: c["agents"][t]["count"] for t in AGENT_TYPES}
        t0 = time.time()
        cache_file = None
        if cache_dir is not None:
            key = level_cache_key(c, seeds, n_days, burn_in, crash, path_seed)
            cache_file = Path(cache_dir) / f"{replace}_{float(share):.4f}_{key}.json"
        if cache_file is not None and cache_file.exists():
            outs = json.loads(cache_file.read_text())
        else:
            jobs = [(c, int(s), n_days, burn_in, crash, s == path_seed) for s in seeds]
            outs = pool.map(run_one, jobs) if pool is not None else [run_one(j) for j in jobs]
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(outs))
                tmp.replace(cache_file)  # atomic: a level is either fully cached or not at all
        for s, o in zip(seeds, outs):
            row = {"share": float(share), "replace": replace, "seed": int(s), **counts, **o["moments"]}
            rows.append(row)
            for r in o["crashes"]:
                recs.append({"share": float(share), "seed": int(s), **r})
            if "path" in o:
                paths[float(share)] = o["path"]
        if verbose:
            rate = np.mean([o["moments"]["crashes_per_1000_days"] for o in outs])
            print(f"{replace:>14} share {share:.2f} {counts} crashes/1000d {rate:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(recs), paths


# -- summaries --------------------------------------------------------------------


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``x`` (NaNs dropped)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarise(by_seed: pd.DataFrame, outcomes: Iterable[str] = OUTCOMES, n_boot: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Per share level: mean, across-seed sd and 95% bootstrap CI of each outcome."""
    rows = []
    for share, g in by_seed.groupby("share", sort=True):
        row: Dict[str, float] = {"share": float(share), "n_seeds": int(len(g))}
        for t in AGENT_TYPES:
            if t in g.columns:
                row[t] = int(g[t].iloc[0])
        for k in outcomes:
            if k not in g.columns:
                continue
            x = g[k].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(x, n_boot, seed)
            row[f"{k}_mean"] = float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
            row[f"{k}_sd"] = float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else float("nan")
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


# -- count regressions ------------------------------------------------------------


def _design(share: np.ndarray, model: str, knot: Optional[float] = None) -> np.ndarray:
    s = np.asarray(share, dtype=float)
    cols = [np.ones_like(s), s]
    if model == "quadratic":
        cols.append(s * s)
    elif model == "hinge":
        if knot is None:
            raise ValueError("hinge model needs a knot")
        cols.append(np.maximum(0.0, s - knot))
    elif model != "linear":
        raise ValueError(f"unknown model {model!r}")
    return np.column_stack(cols)


def _poisson_loglik(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    eta = X @ beta
    return float(np.sum(y * eta - np.exp(eta) - special.gammaln(y + 1)))


def _fit_poisson(X: np.ndarray, y: np.ndarray, beta0: np.ndarray, max_iter: int = 100, tol: float = 1e-10):
    """Newton-Raphson (iteratively reweighted least squares) for the Poisson
    log-linear model; returns coefficients, covariance and convergence."""
    beta = beta0.copy()
    converged = False
    for _ in range(max_iter):
        mu = np.exp(X @ beta)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * mu[:, None])
        step = np.linalg.solve(hess + 1e-12 * np.eye(len(beta)), grad)
        # Halve the step while the likelihood does not improve.
        ll0 = _poisson_loglik(beta, X, y)
        t = 1.0
        while t > 1e-6 and _poisson_loglik(beta + t * step, X, y) < ll0:
            t /= 2
        beta = beta + t * step
        if np.max(np.abs(t * step)) < tol:
            converged = True
            break
    mu = np.exp(X @ beta)
    cov = np.linalg.pinv(X.T @ (X * mu[:, None]))
    return beta, cov, converged


def _nb_loglik(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """NB2 log-likelihood with ``var = mu + alpha mu^2``; ``params`` are the
    coefficients followed by ``log alpha``."""
    beta, log_alpha = params[:-1], params[-1]
    r = math.exp(-log_alpha)
    mu = np.exp(X @ beta)
    return float(np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                        + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def _nb_grad(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, log_alpha = params[:-1], params[-1]
    r = math.exp(-log_alpha)
    mu = np.exp(X @ beta)
    g_beta = X.T @ ((y - mu) * r / (r + mu))
    dl_dr = np.sum(special.digamma(y + r) - special.digamma(r) + np.log(r / (r + mu)) + (mu - y) / (r + mu))
    return np.append(g_beta, -r * dl_dr)  # d r / d log alpha = -r


def fit_count_model(share: np.ndarray, counts: np.ndarray, family: str = "poisson", model: str = "linear",
                    knot: Optional[float] = None, with_se: bool = True) -> Dict[str, Any]:
    """Maximum-likelihood fit of ``log E[count] = X beta`` with a Poisson or
    NB2 likelihood. Returns coefficients, standard errors (inverse observed
    information), log-likelihood, Pearson dispersion and, for the slope,
    the rate ratio per ten percentage points of share."""
    X = _design(share, model, knot)
    y = np.asarray(counts, dtype=float)
    k = X.shape[1]
    beta0 = np.zeros(k)
    beta0[0] = math.log(max(y.mean(), 1e-3))
    if family == "poisson":
        params, cov, converged = _fit_poisson(X, y, beta0)
        loglik = _poisson_loglik(params, X, y)
        mu = np.exp(X @ params)
        alpha = 0.0
    elif family == "negative_binomial":
        beta_p, _, _ = _fit_poisson(X, y, beta0)
        start = np.append(beta_p, math.log(0.5))
        # log alpha is bounded to [-20, 10]: alpha = e^-20 is the Poisson
        # limit for any count in these data, and without the bound a fit
        # with no overdispersion drives log alpha towards minus infinity
        # until exp(-log alpha) overflows.
        bounds = [(None, None)] * k + [(-20.0, 10.0)]
        res = optimize.minimize(lambda p: -_nb_loglik(p, X, y), start, jac=lambda p: -_nb_grad(p, X, y),
                                method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500, gtol=1e-8))
        params = res.x
        converged = bool(res.success)
        loglik = -res.fun
        # Numerical Hessian of the negative log-likelihood for standard errors.
        if with_se:
            hess = _numerical_hessian(lambda p: -_nb_loglik(p, X, y), params)
            cov = np.linalg.pinv(hess)
        else:
            cov = np.full((len(params), len(params)), np.nan)
        alpha = math.exp(params[-1])
        mu = np.exp(X @ params[:-1])
    else:
        raise ValueError(f"unknown family {family!r}")
    var = mu + alpha * mu * mu
    dispersion = float(np.sum((y - mu) ** 2 / var) / max(1, len(y) - k))
    coef = params[:k]
    se = np.sqrt(np.clip(np.diag(cov)[:k], 0, None))
    names = ["intercept", "share"] + (["share_sq"] if model == "quadratic" else ["hinge"] if model == "hinge" else [])
    out: Dict[str, Any] = {
        "family": family, "model": model, "knot": knot, "loglik": float(loglik), "n": int(len(y)),
        "dispersion": dispersion, "alpha": float(alpha), "converged": bool(converged),
        "coef": {n: float(c) for n, c in zip(names, coef)}, "se": {n: float(s) for n, s in zip(names, se)},
    }
    b, sb = out["coef"]["share"], out["se"]["share"]
    out["rate_ratio_per_10pp"] = _safe_exp(0.1 * b)
    out["rate_ratio_per_10pp_ci"] = [_safe_exp(0.1 * (b - 1.96 * sb)), _safe_exp(0.1 * (b + 1.96 * sb))]
    out["share_z"] = b / sb if sb > 0 and np.isfinite(sb) else float("nan")
    out["share_p"] = float(2 * stats.norm.sf(abs(out["share_z"]))) if np.isfinite(out["share_z"]) else float("nan")
    if model == "hinge":
        c = out["coef"]["hinge"]
        out["slope_before_knot"], out["slope_after_knot"] = b, b + c
    return out


def _safe_exp(x: float) -> float:
    return float(np.exp(x)) if np.isfinite(x) and x < 700 else float("nan") if not np.isfinite(x) else float("inf")


def _numerical_hessian(fun, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n))
    f0 = fun(x)
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = h, h
            fpp = fun(x + ei + ej)
            fpm = fun(x + ei - ej)
            fmp = fun(x - ei + ej)
            fmm = fun(x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return H


# NB2 alpha below this is treated as the Poisson limit (log alpha is
# bounded at -20 in fit_count_model, alpha = 2e-9).
NB_ALPHA_FLOOR = 1e-6


def linear_count_fits(s: np.ndarray, y: np.ndarray, overdispersion_limit: float = 1.5) -> Dict[str, Any]:
    """Linear Poisson fit and, if overdispersed, the negative-binomial fit,
    with the family used for inference (DESIGN_LOG 4.4, 4.11)."""
    poisson = fit_count_model(s, y, "poisson", "linear")
    out: Dict[str, Any] = {"poisson_linear": poisson}
    family = "poisson"
    if poisson["dispersion"] > overdispersion_limit:
        nb = fit_count_model(s, y, "negative_binomial", "linear")
        out["negative_binomial_linear"] = nb
        family = "negative_binomial"
        # An NB2 fit whose alpha ends at the lower bound is the Poisson
        # model; its numerical standard errors are not defined there, so
        # inference uses the Poisson fit (DESIGN_LOG 4.11). This happens
        # when a high Pearson dispersion comes from a misspecified linear
        # curve rather than from overdispersion.
        if nb["alpha"] < NB_ALPHA_FLOOR:
            family = "poisson"
            out["family_note"] = (f"negative binomial alpha {nb['alpha']:.2e} at the lower bound "
                                  "(Poisson limit); Poisson used for inference")
    out["family_used"] = family
    return out


def regression_analysis(by_seed: pd.DataFrame, overdispersion_limit: float = 1.5,
                        n_boot: int = 500, seed: int = 0) -> Dict[str, Any]:
    """Poisson (and, if overdispersed, negative-binomial) regressions of the
    crash count on the share, the quadratic and hinge comparisons and a
    seed bootstrap of the hinge knot."""
    s = by_seed["share"].to_numpy(dtype=float)
    y = by_seed["n_crashes"].to_numpy(dtype=float)
    levels = np.unique(s)
    knots = levels[1:-1] if len(levels) > 2 else levels
    out = linear_count_fits(s, y, overdispersion_limit)
    family = out["family_used"]
    poisson = out["poisson_linear"]
    linear = out[f"{family}_linear"] if family == "negative_binomial" else poisson
    quad = fit_count_model(s, y, family, "quadratic")
    hinges = [fit_count_model(s, y, family, "hinge", float(k)) for k in knots]
    best = max(hinges, key=lambda h: h["loglik"])
    out["quadratic"] = quad
    out["hinge"] = best
    out["hinge_by_knot"] = {str(h["knot"]): h["loglik"] for h in hinges}
    lr_quad = 2 * (quad["loglik"] - linear["loglik"])
    lr_hinge = 2 * (best["loglik"] - linear["loglik"])
    out["lr_quadratic"] = {"statistic": float(lr_quad), "p_chi2_1": float(stats.chi2.sf(max(lr_quad, 0), 1))}
    out["lr_hinge"] = {"statistic": float(lr_hinge), "p_chi2_1_nominal": float(stats.chi2.sf(max(lr_hinge, 0), 1)),
                       "note": "knot searched over interior levels; nominal p-value is anti-conservative"}
    # Seed bootstrap of the knot location.
    rng = np.random.default_rng(seed)
    seeds = by_seed["seed"].unique()
    # Balanced design (every seed run at every level, as in both experiments):
    # resample rows of a seed x level matrix instead of concatenating
    # per-seed frames. The draws are the same, so the result is unchanged.
    wide = by_seed.pivot_table(index="seed", columns="share", values="n_crashes", aggfunc="first")
    balanced = len(wide) == len(seeds) and not wide.isna().any().any() and len(by_seed) == wide.size
    if balanced:
        wide = wide.loc[seeds]
        level_values = wide.columns.to_numpy(dtype=float)
        counts = wide.to_numpy(dtype=float)
    knot_draws = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        if balanced:
            rows = wide.index.get_indexer(pick)
            yy = counts[rows].ravel()
            ss = np.tile(level_values, len(rows))
        else:
            sub = pd.concat([by_seed[by_seed["seed"] == p] for p in pick])
            ss, yy = sub["share"].to_numpy(dtype=float), sub["n_crashes"].to_numpy(dtype=float)
        ll = [_hinge_loglik_fast(ss, yy, float(k), family) for k in knots]
        knot_draws.append(float(knots[int(np.argmax(ll))]))
    out["hinge_knot_bootstrap"] = {
        "median": float(np.median(knot_draws)),
        "ci95": [float(np.quantile(knot_draws, 0.025)), float(np.quantile(knot_draws, 0.975))],
        "distribution": {str(k): float(np.mean(np.isclose(knot_draws, k))) for k in knots},
    }
    accelerates = bool(lr_hinge > stats.chi2.isf(0.05, 1) and best["slope_after_knot"] > best["slope_before_knot"])
    out["acceleration"] = {
        "detected": accelerates,
        "knot": best["knot"] if accelerates else None,
        "slope_before": best["slope_before_knot"], "slope_after": best["slope_after_knot"],
    }
    return out


def _hinge_loglik_fast(s: np.ndarray, y: np.ndarray, knot: float, family: str) -> float:
    return fit_count_model(s, y, family, "hinge", knot, with_se=False)["loglik"]


# -- mechanism --------------------------------------------------------------------


def mechanism_table(crashes: pd.DataFrame, by_seed: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per share level: what happens inside crash windows. Means over pooled
    crashes with a seed-cluster bootstrap CI for the key quantities, plus the
    share of crashes that fit the "fundamental shock amplified by
    trend-followers" pattern and each type's net demand on all days."""
    rows = []
    for share, g in by_seed.groupby("share", sort=True):
        c = crashes[crashes["share"] == share] if len(crashes) else crashes
        row: Dict[str, float] = {"share": float(share), "n_crashes": int(len(c)), "n_seeds": int(len(g))}
        for t in AGENT_TYPES:
            row[f"{t}_net_per_day_all_days"] = float(g[f"{t}_net_per_day_all"].mean())
        if len(c) == 0:
            rows.append(row)
            continue
        keys = ["dlog_price", "dlog_fundamental", "dlog_fundamental_pre", "duration_days"] + \
               [f"{t}_net_per_day" for t in AGENT_TYPES] + [f"{t}_net_lead_per_day" for t in AGENT_TYPES]
        for k in keys:
            row[f"{k}_mean"] = float(c[k].mean())
        # Amplification: price fall relative to fundamental fall (ratio of means).
        row["amplification_ratio"] = float(c["dlog_price"].mean() / c["dlog_fundamental"].mean()) \
            if c["dlog_fundamental"].mean() < 0 else float("nan")
        fund_fell = c["dlog_fundamental"] < 0
        price_more = c["dlog_price"] < c["dlog_fundamental"]
        tf_sell = c["trend_follower_net_per_day"] < 0
        f_buy = c["fundamentalist_net_per_day"] > 0
        row["frac_fundamental_fell"] = float(fund_fell.mean())
        row["frac_price_fell_more_than_fundamental"] = float(price_more.mean())
        row["frac_trend_followers_net_sellers"] = float(tf_sell.mean())
        row["frac_fundamentalists_net_buyers"] = float(f_buy.mean())
        row["frac_shock_amplified_pattern"] = float((fund_fell & price_more & tf_sell & f_buy).mean())
        # Cluster bootstrap over seeds for the two headline means.
        rng = np.random.default_rng(seed)
        seeds = c["seed"].unique()
        for k in ("dlog_fundamental", "trend_follower_net_per_day", "fundamentalist_net_per_day"):
            draws = []
            for _ in range(n_boot):
                pick = rng.choice(seeds, size=len(seeds), replace=True)
                vals = np.concatenate([c.loc[c["seed"] == p, k].to_numpy() for p in pick])
                draws.append(vals.mean())
            row[f"{k}_lo"], row[f"{k}_hi"] = (float(np.quantile(draws, q)) for q in (0.025, 0.975))
        rows.append(row)
    return pd.DataFrame(rows)


# -- realism ------------------------------------------------------------------------


def stylised_fact_flags(summary: pd.DataFrame, targets: Mapping[str, Any], tolerance_se: float = 3.0,
                        max_undefined_mid: float = 0.02) -> pd.DataFrame:
    """Which share levels still match the S&P 500: each calibration moment
    within ``tolerance_se`` standard errors, and undefined mid under the
    limit. ``targets`` is the ``real_moments.json`` structure."""
    rows = []
    for _, r in summary.iterrows():
        row: Dict[str, Any] = {"share": r["share"]}
        ok_all = True
        for k in metrics.CALIBRATION_MOMENTS:
            gap = (r[f"{k}_mean"] - targets["moments"][k]) / targets["se"][k]
            row[f"gap_{k}"] = float(gap)
            row[f"ok_{k}"] = bool(abs(gap) <= tolerance_se)
            ok_all &= row[f"ok_{k}"]
        row["ok_undefined_mid"] = bool(r["undefined_mid_fraction_mean"] <= max_undefined_mid)
        row["matches_sp500"] = bool(ok_all and row["ok_undefined_mid"])
        row["n_moments_matched"] = int(sum(row[f"ok_{k}"] for k in metrics.CALIBRATION_MOMENTS))
        rows.append(row)
    return pd.DataFrame(rows)


# -- figures ------------------------------------------------------------------------

# Okabe-Ito, colour-blind safe; fixed assignment by entity.
COLOURS = {"main": "#0072B2", "robustness": "#D55E00", "real": "#000000", "fundamental": "#999999",
           "close": "#0072B2"}


def _ax_style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)


def plot_rate_vs_share(main: pd.DataFrame, robust: pd.DataFrame, real_rate: float, path: Path,
                       key: str = "crashes_per_1000_days", ylabel: str = "Crashes per 1,000 days (15% in 20 days)") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (name, df) in zip(axes, (("main", main), ("robustness", robust))):
        x = 100 * df["share"]
        ax.fill_between(x, df[f"{key}_lo"], df[f"{key}_hi"], color=COLOURS[name], alpha=0.2, lw=0,
                        label="95% bootstrap CI")
        ax.plot(x, df[f"{key}_mean"], color=COLOURS[name], lw=2, marker="o", ms=4, label="Model mean over seeds")
        if "liquid" in df.columns:
            # Illiquid levels (DESIGN_LOG 4.7) are drawn as hollow markers.
            bad = ~df["liquid"].astype(bool)
            if bad.any():
                ax.plot(x[bad], df.loc[bad, f"{key}_mean"], ls="none", marker="o", ms=7, mfc="white",
                        mec=COLOURS[name], mew=1.5, label="Mid undefined on > 2% of ticks")
        if np.isfinite(real_rate):
            ax.axhline(real_rate, color=COLOURS["real"], lw=1, ls="--", label="S&P 500, 1990-2025")
        ax.set_xlabel("Trend-follower share of the non-noise pool (%)")
        ax.set_title("Replacing fundamentalists" if name == "main" else "Replacing noise traders (robustness)")
        _ax_style(ax)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example_paths(paths: Mapping[float, Mapping[str, list]], shares: Sequence[float], path: Path,
                       seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shares = [s for s in shares if s in paths]
    fig, axes = plt.subplots(len(shares), 1, figsize=(9, 2.6 * len(shares)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, shares):
        close = np.array(paths[s]["close"], dtype=float)
        fund = np.array(paths[s]["fundamental"], dtype=float)
        ax.plot(fund, color=COLOURS["fundamental"], lw=1, ls="--", label="Fundamental value")
        ax.plot(close, color=COLOURS["close"], lw=1, label="Daily close")
        ax.set_title(f"Trend-follower share {100 * s:.0f}% (seed {seed})", loc="left", fontsize=10)
        ax.set_ylabel("Price")
        _ax_style(ax)
    axes[0].legend(frameon=False, loc="upper left")
    axes[-1].set_xlabel("Analysed day")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -- driver -------------------------------------------------------------------------


def liquidity_flags(summary: pd.DataFrame, limit: float) -> pd.DataFrame:
    """Add ``liquid``: True when the mean undefined-mid fraction at a level is
    at most ``limit`` (the Phase 1 liquidity condition, 2% by default).
    Illiquid levels measure an empty order book rather than the agents'
    behaviour, so they are flagged in every table (DESIGN_LOG 4.7)."""
    out = summary.copy()
    out["liquid"] = out["undefined_mid_fraction_mean"] <= limit
    return out


def run_one_sweep(cfg: Mapping[str, Any], name: str, out: Path, pool: Optional[Any] = None,
                  n_seeds: Optional[int] = None, verbose: bool = True) -> Dict[str, Any]:
    """Run one sweep (``main`` or ``robustness``) and write its ``phase4_*``
    files. Each sweep is self-contained so the two can be run as separate
    jobs; ``finalise_phase4`` then draws the figures from the saved CSVs."""
    ex = cfg["experiments"]["trend_follower_share"]
    spec = ex[name]
    n_seeds = int(ex["n_seeds"] if n_seeds is None else n_seeds)
    seeds = list(range(n_seeds))
    boot = ex["bootstrap"]
    limit = float(cfg["calibration"]["max_undefined_mid"])
    out.mkdir(parents=True, exist_ok=True)
    targets_path = out / "real_moments.json"
    targets = json.loads(targets_path.read_text()) if targets_path.exists() else None

    by_seed, crashes, paths = run_sweep(cfg, spec["shares"], spec["replace"], seeds, pool,
                                        path_seed=int(ex["example_seed"]), verbose=verbose,
                                        cache_dir=out / "cache_phase4")
    by_seed.to_csv(out / f"phase4_by_seed_{name}.csv", index=False)
    crashes.to_csv(out / f"phase4_crashes_{name}.csv", index=False)
    summary = liquidity_flags(summarise(by_seed, n_boot=int(boot["n_boot"]), seed=int(boot["seed"])), limit)
    summary.to_csv(out / f"phase4_{name}.csv", index=False)
    mech = mechanism_table(crashes, by_seed, n_boot=int(boot["n_boot"]), seed=int(boot["seed"]))
    mech.to_csv(out / f"phase4_mechanism_{name}.csv", index=False)

    # Regression: optionally restricted to liquid levels (config
    # ``exclude_illiquid``); the excluded levels are recorded in the output.
    excluded: List[float] = []
    reg_data = by_seed
    if bool(spec.get("exclude_illiquid", False)):
        excluded = [float(x) for x in summary.loc[~summary["liquid"], "share"]]
        reg_data = by_seed[~by_seed["share"].isin(excluded)]
    if reg_data["share"].nunique() >= 2:
        reg = regression_analysis(reg_data, float(ex["overdispersion_limit"]),
                                  n_boot=int(ex["knot_bootstrap"]), seed=int(boot["seed"]))
    else:
        # A slope needs at least two share levels; record why there is none.
        reg = {"skipped": "fewer than two liquid share levels remain after exclusion"}
    reg["excluded_illiquid_shares"] = excluded
    reg["liquidity_limit"] = limit
    (out / f"phase4_regression_{name}.json").write_text(json.dumps(reg, indent=2))

    flags = None
    if targets is not None:
        flags = stylised_fact_flags(summary, targets, float(ex["stylised_fact_tolerance_se"]), limit)
        flags.to_csv(out / f"phase4_stylised_facts_{name}.csv", index=False)
    if name == "main":
        # Example paths as a long CSV so the figure can be rebuilt without rerunning.
        long = [{"share": s, "day": d, "close": c, "fundamental": f}
                for s, p_ in paths.items()
                for d, (c, f) in enumerate(zip(p_["close"], p_["fundamental"]))]
        pd.DataFrame(long).to_csv(out / "phase4_paths_main.csv", index=False)
    return dict(by_seed=by_seed, crashes=crashes, summary=summary, mechanism=mech,
                regression=reg, flags=flags, paths=paths)


def finalise_phase4(cfg: Mapping[str, Any], out: Path) -> bool:
    """Draw the Phase 4 figures from the saved CSVs. Returns False (and does
    nothing) until both sweeps' summaries exist."""
    ex = cfg["experiments"]["trend_follower_share"]
    files = {n: out / f"phase4_{n}.csv" for n in ("main", "robustness")}
    if not all(f.exists() for f in files.values()):
        return False
    main_s, rob_s = (pd.read_csv(files[n]) for n in ("main", "robustness"))
    targets_path = out / "real_moments.json"
    targets = json.loads(targets_path.read_text()) if targets_path.exists() else None
    plot_rate_vs_share(main_s, rob_s,
                       float(targets["drawdowns"]["crashes_per_1000_days"]) if targets else float("nan"),
                       out / "phase4_crash_rate_vs_share.png")
    # No S&P 500 line here: the real maximum drawdown is over 36 years and
    # is not comparable with one over a run's analysed window.
    n_analysed = int(cfg["analysis"]["n_days"]) - int(cfg["analysis"]["burn_in_days"])
    plot_rate_vs_share(main_s, rob_s, float("nan"),
                       out / "phase4_max_drawdown_vs_share.png", key="max_drawdown",
                       ylabel=f"Maximum drawdown over {n_analysed:,} days")
    paths_df = pd.read_csv(out / "phase4_paths_main.csv")
    paths = {float(s): {"close": g["close"].tolist(), "fundamental": g["fundamental"].tolist()}
             for s, g in paths_df.groupby("share")}
    plot_example_paths(paths, [float(s) for s in ex["example_shares"]], out / "phase4_example_paths.png",
                       int(ex["example_seed"]))
    return True


def run_phase4(cfg: Mapping[str, Any], out: Path, workers: int = 4, n_seeds: Optional[int] = None,
               verbose: bool = True, sweeps: Sequence[str] = ("main", "robustness")) -> Dict[str, Any]:
    """Run the requested sweeps, then draw the figures once both sweeps'
    results are on disk."""
    pool = Pool(workers) if workers > 1 else None
    try:
        results = {name: run_one_sweep(cfg, name, out, pool, n_seeds, verbose) for name in sweeps}
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    finalise_phase4(cfg, out)
    return results


def regression_from_saved(cfg: Mapping[str, Any], out: Path, name: str, liquid_only: bool) -> Dict[str, Any]:
    """Refit the crash-count regressions from a saved per-seed CSV without
    rerunning any simulation. ``liquid_only`` drops the levels flagged
    illiquid in the saved summary and writes
    ``phase4_regression_{name}_liquid_only.json`` (the sensitivity check
    in DESIGN_LOG 4.10); otherwise the sweep's own rule (4.7) applies and
    ``phase4_regression_{name}.json`` is rewritten."""
    ex = cfg["experiments"]["trend_follower_share"]
    boot = ex["bootstrap"]
    spec = ex[name]
    by_seed = pd.read_csv(out / f"phase4_by_seed_{name}.csv")
    summary = pd.read_csv(out / f"phase4_{name}.csv")
    illiquid = [float(x) for x in summary.loc[~summary["liquid"].astype(bool), "share"]]
    excluded = illiquid if (liquid_only or bool(spec.get("exclude_illiquid", False))) else []
    reg_data = by_seed[~by_seed["share"].isin(excluded)]
    reg = regression_analysis(reg_data, float(ex["overdispersion_limit"]),
                              n_boot=int(ex["knot_bootstrap"]), seed=int(boot["seed"]))
    reg["excluded_illiquid_shares"] = excluded
    reg["liquidity_limit"] = float(cfg["calibration"]["max_undefined_mid"])
    suffix = "_liquid_only" if liquid_only else ""
    (out / f"phase4_regression_{name}{suffix}.json").write_text(json.dumps(reg, indent=2))
    return reg


# =====================================================================================
# Phase 6: loss-averse share x circuit breaker (DESIGN_LOG 6.1 to 6.x)
# =====================================================================================
#
# Design (approved, DESIGN_LOG P.5). The treatment is the share of the
# trend-follower group converted to loss-averse trend-followers (0-50% in steps
# of 10). Main experiment: that share x breaker off / on, 400 seeds per cell,
# paired by seed. Robustness, full share grid, 200 seeds per cell, each cell
# changing one setting from the main specification: prospect-theory lambda (1 is
# the control, at 400 seeds), the Level 1-2 halt length, the threshold set. Crash
# thresholds of 10% and 20% come from the main runs. Everything is cached per
# (configuration, seed) so a sweep can be stopped and resumed, and a cell that is
# identical to another (a share of 0 does not depend on lambda) is run once.

P6_PREFIX = "phase6"
P6_CODE_VERSION = "phase6-1"  # bump if run_one's outputs change, to invalidate caches
P6_OUTCOMES: List[str] = OUTCOMES + [
    "n_crashes_thr10", "n_crashes_thr20", "n_loss_averse",
    "loss_averse_trend_follower_wealth_share_start", "loss_averse_trend_follower_wealth_share_end",
    "la_shares_held_start", "la_shares_held_mean", "la_shares_held_end", "la_order_share", "la_order_rate",
    "halted_tick_fraction", "n_halts_level1", "n_halts_level2", "n_halts_level3", "halt_days",
]
# Outcomes whose breaker effect and loss-aversion effect are reported as paired differences.
P6_EFFECT_OUTCOMES = ["crashes_per_1000_days", "crashes_per_1000_days_thr10", "crashes_per_1000_days_thr20",
                      "max_drawdown", "volatility", "excess_kurtosis", "mean_abs_mispricing",
                      "undefined_mid_fraction"]


@dataclass(frozen=True)
class Cell:
    """One experimental cell: a market specification run at every share."""

    name: str
    group: str  # "main", "lambda", "halt" or "threshold"
    breaker: bool
    loss_aversion: float
    halt_ticks: Any  # Level 1-2 halt length: an int number of ticks or "rest_of_day"
    declines: Tuple[float, ...]  # breaker thresholds, one per level
    n_seeds: int
    reference: str  # robustness cells are compared with this cell ("" for the main cells)


def _tag(x: float) -> str:
    return f"{x:g}"


def phase6_cells(cfg: Mapping[str, Any]) -> List[Cell]:
    """Cells of the experiment, main cells first. A robustness value equal to
    the main specification's is skipped (it is the main cell)."""
    lx = cfg["experiments"]["loss_aversion"]
    rob = lx["robustness"]
    base_lam = float(cfg["agents"]["loss_averse"]["loss_aversion"])
    levels = cfg["circuit_breaker"]["levels"]
    base_halt = levels[0]["halt_ticks"]
    base_decl = tuple(float(lv["decline"]) for lv in levels)
    n_main, n_rob, n_ctrl = int(lx["n_seeds"]), int(rob["n_seeds"]), int(rob["control_n_seeds"])
    cells: List[Cell] = []
    for on in lx["breaker"]:
        cells.append(Cell("main_on" if on else "main_off", "main", bool(on), base_lam, base_halt, base_decl,
                          n_main, ""))
    for lam in rob["loss_aversion"]:
        if float(lam) == base_lam:
            continue
        cells.append(Cell(f"lambda_{_tag(float(lam))}", "lambda", False, float(lam), base_halt, base_decl,
                          n_ctrl if float(lam) == 1.0 else n_rob, "main_off"))
    for h in rob["halt_ticks"]:
        if h == base_halt:
            continue
        cells.append(Cell(f"halt_{h}", "halt", True, base_lam, h, base_decl, n_rob, "main_on"))
    for d in rob["thresholds"]:
        d = tuple(float(x) for x in d)
        if d == base_decl:
            continue
        cells.append(Cell("threshold_" + "_".join(str(int(round(100 * x))) for x in d), "threshold", True,
                          base_lam, base_halt, d, n_rob, "main_on"))
    return cells


def cell_config(cfg: Mapping[str, Any], cell: Cell, share: float) -> Dict[str, Any]:
    """Configuration for ``cell`` at loss-averse share ``share``: the base
    config with the treatment share, lambda, and the breaker's switch,
    Level 1-2 halt length and thresholds set from the cell."""
    c = copy.deepcopy(dict(cfg))
    c["agents"]["loss_averse"]["share"] = float(share)
    c["agents"]["loss_averse"]["loss_aversion"] = float(cell.loss_aversion)
    cb = c["circuit_breaker"]
    cb["enabled"] = bool(cell.breaker)
    for i, lv in enumerate(cb["levels"]):
        lv["decline"] = float(cell.declines[i])
        if i < 2:
            lv["halt_ticks"] = cell.halt_ticks
    return c


def canonical_level_config(c: Mapping[str, Any], n_days: int, burn_in: int,
                           crash: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything that determines a level's runs, with settings that cannot
    matter removed so that identical markets share a cache: with no
    converted agent lambda is irrelevant, and with the breaker off its
    thresholds and halt lengths are."""
    keep = {k: copy.deepcopy(c[k]) for k in
            ("market_mechanics", "time", "fundamental", "agents", "circuit_breaker") if k in c}
    la = keep["agents"].get("loss_averse")
    if la is not None and n_loss_averse(float(la["share"]), int(keep["agents"]["trend_follower"]["count"])) == 0:
        keep["agents"]["loss_averse"] = {"share": 0.0}
    if not keep["circuit_breaker"]["enabled"]:
        keep["circuit_breaker"] = {"enabled": False}
    return {"version": P6_CODE_VERSION, "cfg": keep, "n_days": n_days, "burn_in": burn_in, "crash": dict(crash)}


def level_key(c: Mapping[str, Any], n_days: int, burn_in: int, crash: Mapping[str, Any]) -> str:
    blob = json.dumps(canonical_level_config(c, n_days, burn_in, crash), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _read_cache(path: Path) -> Dict[int, Dict[str, Any]]:
    if not path.exists():
        return {}
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def _write_cache(path: Path, data: Mapping[int, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({str(k): v for k, v in data.items()}))
    tmp.replace(path)  # atomic: a reader sees the old file or the new one


def run_level(c: Mapping[str, Any], seeds: Sequence[int], n_days: int, burn_in: int, crash: Mapping[str, Any],
              cache_dir: Path, pool: Optional[Any] = None, chunk: int = 40, label: str = "",
              verbose: bool = True) -> List[Dict[str, Any]]:
    """Outputs of ``run_one`` for every seed, from the cache where present.
    Missing seeds are simulated ``chunk`` at a time and the cache is
    rewritten after each chunk, so a stopped run loses at most one chunk."""
    path = Path(cache_dir) / f"{level_key(c, n_days, burn_in, crash)}.json"
    data = _read_cache(path)
    todo = [int(s) for s in seeds if int(s) not in data]
    t0 = time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        jobs = [(c, s, n_days, burn_in, dict(crash), False) for s in part]
        outs = pool.map(run_one, jobs) if pool is not None else [run_one(j) for j in jobs]
        data.update(zip(part, outs))
        _write_cache(path, data)
    if verbose:
        rate = np.mean([data[int(s)]["moments"]["crashes_per_1000_days"] for s in seeds])
        print(f"{label:<28} {len(seeds)} seeds ({len(todo)} run, {len(seeds) - len(todo)} cached) "
              f"crashes/1000d {rate:.2f} ({time.time() - t0:.0f}s)", flush=True)
    return [data[int(s)] for s in seeds]


def _p6_run_settings(cfg: Mapping[str, Any]) -> Tuple[int, int, Dict[str, Any]]:
    an = cfg["analysis"]
    crash = dict(an["crash"], hill_tail_fraction=an["hill_tail_fraction"])
    return int(an["n_days"]), int(an["burn_in_days"]), crash


def select_cells(cells: Sequence[Cell], names: Optional[Sequence[str]]) -> List[Cell]:
    if not names:
        return list(cells)
    known = {c.name for c in cells}
    missing = [n for n in names if n not in known]
    if missing:
        raise ValueError(f"unknown cell(s) {missing}; known: {sorted(known)}")
    return [c for c in cells if c.name in set(names)]


def run_phase6_cells(cfg: Mapping[str, Any], out: Path, workers: int = 2, seeds_override: Optional[int] = None,
                     shares_override: Optional[Sequence[float]] = None, only: Optional[Sequence[str]] = None,
                     verbose: bool = True) -> None:
    """Simulate every (cell, share, seed) into ``out / cache_phase6``;
    nothing else is written. Resumable: finished seeds are read from the cache."""
    lx = cfg["experiments"]["loss_aversion"]
    shares = list(shares_override) if shares_override else [float(x) for x in lx["shares"]]
    n_days, burn_in, crash = _p6_run_settings(cfg)
    cache_dir = out / "cache_phase6"
    chunk = int(lx.get("chunk", 40))
    pool = Pool(workers) if workers > 1 else None
    try:
        for cell in select_cells(phase6_cells(cfg), only):
            n = int(seeds_override) if seeds_override else cell.n_seeds
            for share in shares:
                run_level(cell_config(cfg, cell, share), range(n), n_days, burn_in, crash, cache_dir, pool,
                          chunk, f"{cell.name} s={share:.2f}", verbose)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def collect_phase6(cfg: Mapping[str, Any], out: Path, only: Optional[Sequence[str]] = None,
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run table (one row per cell, share and seed) and the crash
    records, read from the cache. Raises if any run is missing."""
    lx = cfg["experiments"]["loss_aversion"]
    shares = [float(x) for x in lx["shares"]]
    n_days, burn_in, crash = _p6_run_settings(cfg)
    cache_dir = out / "cache_phase6"
    rows: List[Dict[str, Any]] = []
    recs: List[Dict[str, Any]] = []
    for cell in select_cells(phase6_cells(cfg), only):
        for share in shares:
            c = cell_config(cfg, cell, share)
            data = _read_cache(Path(cache_dir) / f"{level_key(c, n_days, burn_in, crash)}.json")
            missing = [s for s in range(cell.n_seeds) if s not in data]
            if missing:
                raise RuntimeError(f"{cell.name} share {share}: {len(missing)} of {cell.n_seeds} runs missing "
                                   f"from the cache; run --stage run first")
            counts = {t: int(c["agents"][t]["count"]) for t in AGENT_TYPES}
            for s in range(cell.n_seeds):
                o = data[s]
                rows.append({"cell": cell.name, "group": cell.group, "breaker": int(cell.breaker),
                             "loss_aversion": cell.loss_aversion, "share": round(share, 4), "seed": s,
                             **counts, **o["moments"]})
                if cell.group == "main":
                    for r in o["crashes"]:
                        recs.append({"cell": cell.name, "share": round(share, 4), "seed": s, **r})
    return pd.DataFrame(rows), pd.DataFrame(recs)


# -- paired comparisons --------------------------------------------------------------


def _finite_pairs(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def paired_effect(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0,
                  level: float = 0.95) -> Dict[str, float]:
    """Mean of ``x - y`` over paired runs with a percentile bootstrap interval
    (resampling pairs), and the ratio of means ``mean(x) / mean(y)`` with its
    interval (NaN where the denominator mean is zero)."""
    x, y = _finite_pairs(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    n = len(x)
    if n == 0:
        return {k: float("nan") for k in ("mean_x", "mean_y", "diff", "diff_lo", "diff_hi", "ratio",
                                           "ratio_lo", "ratio_hi")} | {"n_pairs": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d, qs = x - y, [(1 - level) / 2, 1 - (1 - level) / 2]
    dm = d[idx].mean(axis=1)
    mx, my = x[idx].mean(axis=1), y[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(my > 0, mx / my, np.nan)
    lo, hi = np.quantile(dm, qs)
    rlo, rhi = (np.nanquantile(ratios, qs) if np.isfinite(ratios).any() else (float("nan"),) * 2)
    return {"mean_x": float(x.mean()), "mean_y": float(y.mean()), "diff": float(d.mean()),
            "diff_lo": float(lo), "diff_hi": float(hi),
            "ratio": float(x.mean() / y.mean()) if y.mean() > 0 else float("nan"),
            "ratio_lo": float(rlo), "ratio_hi": float(rhi), "n_pairs": int(n)}


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot_table(index="seed", columns="share", values=col, aggfunc="first")


def paired_by_share(a: pd.DataFrame, b: pd.DataFrame, outcomes: Sequence[str], n_boot: int = 2000,
                    seed: int = 0) -> pd.DataFrame:
    """For every outcome and share: the paired difference ``a - b`` over the
    seeds both cells ran, plus a ``pooled`` row per outcome that averages the
    difference over shares within each seed first (seed-clustered, because one
    seed appears at every share). ``a`` and ``b`` are one cell's per-run rows."""
    rows = []
    for col in outcomes:
        wa, wb = _wide(a, col), _wide(b, col)
        seeds = wa.index.intersection(wb.index)
        shares = [s for s in wa.columns if s in wb.columns]
        for s in shares:
            e = paired_effect(wa.loc[seeds, s].to_numpy(), wb.loc[seeds, s].to_numpy(), n_boot, seed)
            rows.append({"outcome": col, "share": float(s), **e})
        e = paired_effect(wa.loc[seeds, shares].mean(axis=1).to_numpy(),
                          wb.loc[seeds, shares].mean(axis=1).to_numpy(), n_boot, seed)
        rows.append({"outcome": col, "share": float("nan"), **e})  # NaN share = pooled over shares
    return pd.DataFrame(rows)


# -- regressions ---------------------------------------------------------------------


def p6_regressions(cell_rows: pd.DataFrame, summary: pd.DataFrame, ex: Mapping[str, Any], limit: float,
                   full: bool, count_col: str = "n_crashes") -> Dict[str, Any]:
    """Crash-count regression on the loss-averse share for one cell. The
    headline uses the liquid levels (mean undefined-mid fraction at most
    ``limit``); the fit on all levels is the check. ``full`` adds the
    quadratic / hinge comparison and the knot bootstrap (500 resamples);
    otherwise only the linear fit (Poisson, or negative binomial if
    overdispersed, by the same rule) is reported."""
    liquid = [float(s) for s in summary.loc[summary["liquid"].astype(bool), "share"]]
    every = sorted(float(s) for s in cell_rows["share"].unique())
    out: Dict[str, Any] = {"liquid_levels": liquid, "all_levels": every, "count": count_col}
    cache: Dict[Tuple[float, ...], Any] = {}
    for scope, levels in (("headline_liquid", liquid), ("check_all_levels", every)):
        key = tuple(levels)
        if key not in cache:
            data = cell_rows[cell_rows["share"].isin(levels)].copy()
            data["n_crashes"] = data[count_col]
            if data["share"].nunique() < 2:
                cache[key] = {"skipped": "fewer than two liquid levels"}
            elif full and data["share"].nunique() >= 3:
                cache[key] = regression_analysis(data, float(ex["overdispersion_limit"]),
                                                 n_boot=int(ex["knot_bootstrap"]), seed=int(ex["bootstrap"]["seed"]))
            else:
                cache[key] = linear_count_fits(data["share"].to_numpy(dtype=float),
                                               data["n_crashes"].to_numpy(dtype=float),
                                               float(ex["overdispersion_limit"]))
        out[scope] = cache[key]
    return out


# -- summary tables ---------------------------------------------------------------------


def p6_summary(by_seed: pd.DataFrame, cells: Sequence[Cell], limit: float, n_boot: int, seed: int) -> pd.DataFrame:
    """Per cell and share: mean, sd and bootstrap CI of every outcome, with
    the cell's settings and the ``liquid`` flag."""
    frames = []
    for cell in cells:
        g = by_seed[by_seed["cell"] == cell.name]
        if g.empty:
            continue
        s = summarise(g, P6_OUTCOMES, n_boot, seed)
        s.insert(0, "cell", cell.name)
        s.insert(1, "group", cell.group)
        s.insert(2, "breaker", int(cell.breaker))
        s.insert(3, "loss_aversion", cell.loss_aversion)
        s.insert(4, "halt_ticks", str(cell.halt_ticks))
        s.insert(5, "thresholds", "/".join(str(int(round(100 * x))) for x in cell.declines))
        frames.append(liquidity_flags(s, limit))
    return pd.concat(frames, ignore_index=True)


HOLDINGS_COLUMNS = [
    "n_loss_averse", "la_shares_held_start", "la_shares_held_mean", "la_shares_held_end", "la_order_share",
    "la_order_rate", "loss_averse_trend_follower_wealth_share_start", "loss_averse_trend_follower_wealth_share_end",
]


def p6_holdings(summary: pd.DataFrame, n_agents: int, n_trend_followers: int) -> pd.DataFrame:
    """The headcount share next to the loss-averse agents' share of shares
    held and of submitted orders (DESIGN_LOG 6.2), for the main cells."""
    s = summary[summary["group"] == "main"].copy()
    s["headcount_share_of_trend_followers"] = s["n_loss_averse_mean"] / n_trend_followers
    s["headcount_share_of_all_agents"] = s["n_loss_averse_mean"] / n_agents
    keep = ["cell", "share", "headcount_share_of_trend_followers", "headcount_share_of_all_agents"]
    for c in HOLDINGS_COLUMNS[1:]:
        keep += [f"{c}_mean", f"{c}_lo", f"{c}_hi"]
    return s[keep + ["undefined_mid_fraction_mean"]].reset_index(drop=True)


def p6_halts(summary: pd.DataFrame, by_seed: pd.DataFrame) -> pd.DataFrame:
    """Circuit-breaker activity per breaker-on cell and share: mean halts per
    run by level (500 analysed days), share of runs with any halt, halted
    ticks and days with a halt."""
    rows = []
    on = by_seed[by_seed["breaker"] == 1]
    for (cell, share), g in on.groupby(["cell", "share"], sort=False):
        row: Dict[str, Any] = {"cell": cell, "share": float(share), "n_runs": int(len(g))}
        total = np.zeros(len(g))
        for lv in (1, 2, 3):
            x = g[f"n_halts_level{lv}"].to_numpy(dtype=float)
            total += x
            lo, hi = bootstrap_ci(x)
            row[f"halts_level{lv}_mean"], row[f"halts_level{lv}_lo"], row[f"halts_level{lv}_hi"] = x.mean(), lo, hi
        row["halts_total_mean"] = float(total.mean())
        row["share_of_runs_with_a_halt"] = float((total > 0).mean())
        for c in ("halt_days", "halted_tick_fraction"):
            x = g[c].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(x)
            row[f"{c}_mean"], row[f"{c}_lo"], row[f"{c}_hi"] = float(x.mean()), lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# -- figures -------------------------------------------------------------------------

P6_COLOURS = {"off": "#0072B2", "on": "#D55E00", "control": "#009E73", "high": "#CC79A7", "mid": "#E69F00",
              "ref": "#000000"}


def _p6_line(ax, df: pd.DataFrame, key: str, colour: str, label: str, marker: str = "o") -> None:
    x = 100 * df["share"]
    ax.fill_between(x, df[f"{key}_lo"], df[f"{key}_hi"], color=colour, alpha=0.18, lw=0)
    ax.plot(x, df[f"{key}_mean"], color=colour, lw=2, marker=marker, ms=4, label=label)


def _new_fig(*args, **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(*args, **kwargs)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)


XLAB = "Loss-averse share of trend-followers (%)"


def plot_p6_crash_rate(summary: pd.DataFrame, real_rate: float, path: Path) -> None:
    fig, ax = _new_fig(figsize=(6.2, 4.2))
    for cell, colour, label in (("main_off", P6_COLOURS["off"], "No circuit breaker"),
                                ("main_on", P6_COLOURS["on"], "Circuit breaker")):
        _p6_line(ax, summary[summary["cell"] == cell], "crashes_per_1000_days", colour, label)
    if np.isfinite(real_rate):
        ax.axhline(real_rate, color=P6_COLOURS["ref"], lw=1, ls="--", label="S&P 500, 1990-2025")
    ax.set_xlabel(XLAB)
    ax.set_ylabel("Crashes per 1,000 days (15% in 20 days)")
    ax.set_ylim(bottom=0)
    _ax_style(ax)
    ax.legend(frameon=False)
    _save(fig, path)


def plot_p6_breaker_effect(effect: pd.DataFrame, path: Path) -> None:
    fig, axes = _new_fig(1, 2, figsize=(10, 4), sharex=True)
    for ax, col, title in zip(axes, ("crashes_per_1000_days", "max_drawdown"),
                              ("Crashes per 1,000 days", "Maximum drawdown")):
        e = effect[(effect["outcome"] == col) & effect["share"].notna()]
        x = 100 * e["share"]
        ax.axhline(0, color="#777777", lw=1)
        ax.errorbar(x, e["diff"], yerr=[e["diff"] - e["diff_lo"], e["diff_hi"] - e["diff"]], fmt="o-",
                    color=P6_COLOURS["on"], capsize=3, lw=1.5)
        pooled = effect[(effect["outcome"] == col) & effect["share"].isna()]
        if len(pooled):
            p = pooled.iloc[0]
            ax.axhspan(p["diff_lo"], p["diff_hi"], color=P6_COLOURS["on"], alpha=0.12, lw=0,
                       label="Pooled over shares, 95% CI")
        ax.set_xlabel(XLAB)
        ax.set_ylabel("Breaker on minus breaker off (paired by seed)")
        ax.set_title(title, loc="left", fontsize=10)
        _ax_style(ax)
    axes[0].legend(frameon=False, loc="best")
    _save(fig, path)


def plot_p6_holdings(holdings: pd.DataFrame, path: Path) -> None:
    fig, ax = _new_fig(figsize=(6.2, 4.2))
    h = holdings[holdings["cell"] == "main_off"]
    x = 100 * h["share"]
    ax.plot(x, 100 * h["headcount_share_of_all_agents"], color=P6_COLOURS["ref"], ls="--", lw=1.2,
            label="Headcount share of all agents")
    for key, colour, label in (("la_shares_held_start", P6_COLOURS["control"], "Shares held, start of window"),
                               ("la_shares_held_mean", P6_COLOURS["off"], "Shares held, mean over window"),
                               ("la_shares_held_end", P6_COLOURS["high"], "Shares held, end of run"),
                               ("la_order_share", P6_COLOURS["mid"], "Submitted orders, mean over window")):
        ax.fill_between(x, 100 * h[f"{key}_lo"], 100 * h[f"{key}_hi"], color=colour, alpha=0.18, lw=0)
        ax.plot(x, 100 * h[f"{key}_mean"], color=colour, lw=2, marker="o", ms=4, label=label)
    ax.set_xlabel(XLAB)
    ax.set_ylabel("Loss-averse agents' share of the market (%)")
    ax.set_ylim(bottom=0)
    _ax_style(ax)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def plot_p6_halts(halts: pd.DataFrame, path: Path) -> None:
    fig, ax = _new_fig(figsize=(6.2, 4.2))
    h = halts[halts["cell"] == "main_on"]
    x = np.arange(len(h))
    width = 0.26
    for i, (lv, colour) in enumerate(zip((1, 2, 3), (P6_COLOURS["off"], P6_COLOURS["mid"], P6_COLOURS["on"]))):
        m = h[f"halts_level{lv}_mean"].to_numpy()
        err = [m - h[f"halts_level{lv}_lo"].to_numpy(), h[f"halts_level{lv}_hi"].to_numpy() - m]
        ax.bar(x + (i - 1) * width, m, width, yerr=err, color=colour, capsize=2, label=f"Level {lv}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * s:.0f}" for s in h["share"]])
    ax.set_xlabel(XLAB)
    ax.set_ylabel("Halts per run (500 days)")
    _ax_style(ax)
    ax.legend(frameon=False)
    _save(fig, path)


def plot_p6_robustness(summary: pd.DataFrame, path: Path) -> None:
    panels = [
        ("Loss-aversion coefficient (no breaker)", "main_off",
         [("lambda_1", "$\\lambda$ = 1 (control)", P6_COLOURS["control"]),
          ("lambda_1.5", "$\\lambda$ = 1.5", P6_COLOURS["mid"]), ("main_off", "$\\lambda$ = 2.25 (main)", P6_COLOURS["off"]),
          ("lambda_3", "$\\lambda$ = 3", P6_COLOURS["high"])]),
        ("Level 1-2 halt length (breaker on)", "main_on",
         [("halt_0", "No Level 1-2 halt", P6_COLOURS["control"]), ("main_on", "4 ticks (main)", P6_COLOURS["on"]),
          ("halt_25", "25 ticks", P6_COLOURS["mid"]), ("halt_rest_of_day", "Rest of day", P6_COLOURS["high"])]),
        ("Threshold set (breaker on)", "main_on",
         [("threshold_5_10_15", "5/10/15%", P6_COLOURS["control"]), ("main_on", "7/13/20% (main)", P6_COLOURS["on"]),
          ("threshold_10_20_30", "10/20/30%", P6_COLOURS["high"])]),
    ]
    fig, axes = _new_fig(1, 3, figsize=(13, 4), sharey=True)
    for ax, (title, _, lines) in zip(axes, panels):
        for cell, label, colour in lines:
            d = summary[summary["cell"] == cell]
            if len(d):
                _p6_line(ax, d, "crashes_per_1000_days", colour, label)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(XLAB)
        ax.set_ylim(bottom=0)
        _ax_style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Crashes per 1,000 days (15% in 20 days)")
    _save(fig, path)


# -- Phase 6 analysis driver ----------------------------------------------------------


def analyse_phase6(cfg: Mapping[str, Any], out: Path, verbose: bool = True) -> Dict[str, Any]:
    """Assemble the cached runs and write every ``phase6_*`` table, the
    regressions and the figures. Needs the full run (``--stage run``)."""
    lx = cfg["experiments"]["loss_aversion"]
    ex = cfg["experiments"]["trend_follower_share"]  # bootstrap / dispersion settings shared with Phase 4
    boot = lx.get("bootstrap", ex["bootstrap"])
    n_boot, bseed = int(boot["n_boot"]), int(boot["seed"])
    limit = float(cfg["calibration"]["max_undefined_mid"])
    reg_ex = {"overdispersion_limit": ex["overdispersion_limit"], "bootstrap": {"seed": bseed},
              "knot_bootstrap": int(lx.get("knot_bootstrap", ex["knot_bootstrap"]))}
    cells = phase6_cells(cfg)
    by_seed, crashes = collect_phase6(cfg, out)
    float_fmt = "%.8g"
    by_seed[by_seed["group"] == "main"].to_csv(out / f"{P6_PREFIX}_by_seed_main.csv", index=False, float_format=float_fmt)
    by_seed[by_seed["group"] != "main"].to_csv(out / f"{P6_PREFIX}_by_seed_robustness.csv", index=False,
                                               float_format=float_fmt)
    crashes.to_csv(out / f"{P6_PREFIX}_crashes_main.csv", index=False, float_format=float_fmt)

    summary = p6_summary(by_seed, cells, limit, n_boot, bseed)
    summary.to_csv(out / f"{P6_PREFIX}_summary.csv", index=False)
    a = cfg["agents"]
    n_tf = int(a["trend_follower"]["count"])
    n_agents = sum(int(a[t]["count"]) for t in AGENT_TYPES)
    holdings = p6_holdings(summary, n_agents, n_tf)
    holdings.to_csv(out / f"{P6_PREFIX}_holdings.csv", index=False)
    halts = p6_halts(summary, by_seed)
    halts.to_csv(out / f"{P6_PREFIX}_halts.csv", index=False)

    rows = {c.name: by_seed[by_seed["cell"] == c.name] for c in cells}
    sums = {c.name: summary[summary["cell"] == c.name] for c in cells}

    # Regressions: full set (linear, quadratic, hinge, knot bootstrap) for the two main cells; linear
    # Poisson for the robustness cells and for the 10% and 20% crash thresholds of the main cells.
    regs: Dict[str, Any] = {"liquidity_limit": limit}
    for c in cells:
        main = c.group == "main"
        regs[c.name] = {"crashes_15pct": p6_regressions(rows[c.name], sums[c.name], reg_ex, limit, full=main)}
        if main:
            for thr in ("thr10", "thr20"):
                regs[c.name][f"crashes_{thr}"] = p6_regressions(rows[c.name], sums[c.name], reg_ex, limit,
                                                                full=False, count_col=f"n_crashes_{thr}")
        if verbose:
            r = regs[c.name]["crashes_15pct"]["headline_liquid"]
            fam = r.get("family_used", "poisson")
            lin = r.get(f"{fam}_linear")
            if lin:
                print(f"regression {c.name:<22} rate ratio per 10pp {lin['rate_ratio_per_10pp']:.3f} "
                      f"CI {lin['rate_ratio_per_10pp_ci'][0]:.3f}-{lin['rate_ratio_per_10pp_ci'][1]:.3f}", flush=True)
    (out / f"{P6_PREFIX}_regression.json").write_text(json.dumps(_jsonable(regs), indent=2))

    # Paired comparisons.
    breaker = paired_by_share(rows["main_on"], rows["main_off"], P6_EFFECT_OUTCOMES, n_boot, bseed)
    breaker.to_csv(out / f"{P6_PREFIX}_breaker_effect.csv", index=False)
    la_effect = None
    control = next((c for c in cells if c.loss_aversion == 1.0 and c.group == "lambda"), None)
    if control is not None:
        la_effect = paired_by_share(rows["main_off"], rows[control.name], P6_EFFECT_OUTCOMES, n_boot, bseed)
        la_effect.to_csv(out / f"{P6_PREFIX}_loss_aversion_effect.csv", index=False)
    # Share-0 contrast: the effect of the treatment itself, 50% (or the top level) against 0, same seeds.
    top = max(float(s) for s in lx["shares"])
    dose = []
    for name in ("main_off", "main_on"):
        w = _wide(rows[name], "crashes_per_1000_days")
        e = paired_effect(w[top].to_numpy(), w[0.0].to_numpy(), n_boot, bseed)
        dose.append({"cell": name, "contrast": f"share {top:g} minus share 0", **e})
    pd.DataFrame(dose).to_csv(out / f"{P6_PREFIX}_share_contrast.csv", index=False)

    rob_rows = []
    for c in cells:
        if c.group == "main":
            continue
        ref = rows[c.reference]
        for col in ("crashes_per_1000_days", "max_drawdown"):
            e = paired_by_share(rows[c.name], ref, [col], n_boot, bseed)
            e.insert(0, "cell", c.name)
            e.insert(1, "versus", c.reference)
            rob_rows.append(e)
        if c.breaker:  # breaker effect under this rule: against the same market with no breaker
            e = paired_by_share(rows[c.name], rows["main_off"], ["crashes_per_1000_days", "max_drawdown"],
                                n_boot, bseed)
            e.insert(0, "cell", c.name)
            e.insert(1, "versus", "main_off")
            rob_rows.append(e)
    robustness = pd.concat(rob_rows, ignore_index=True)
    robustness.to_csv(out / f"{P6_PREFIX}_robustness_paired.csv", index=False)

    thr_rows = []
    for c in cells:
        if c.group != "main":
            continue
        for tag, key in (("10%", "crashes_per_1000_days_thr10"), ("15%", "crashes_per_1000_days"),
                         ("20%", "crashes_per_1000_days_thr20")):
            d = sums[c.name]
            for _, r in d.iterrows():
                thr_rows.append({"cell": c.name, "threshold": tag, "share": r["share"], "mean": r[f"{key}_mean"],
                                 "lo": r[f"{key}_lo"], "hi": r[f"{key}_hi"]})
    pd.DataFrame(thr_rows).to_csv(out / f"{P6_PREFIX}_crash_thresholds.csv", index=False)

    targets_path = out / "real_moments.json"
    real_rate = float(json.loads(targets_path.read_text())["drawdowns"]["crashes_per_1000_days"]) \
        if targets_path.exists() else float("nan")
    plot_p6_crash_rate(summary, real_rate, out / f"{P6_PREFIX}_crash_rate_vs_share.png")
    plot_p6_breaker_effect(breaker, out / f"{P6_PREFIX}_breaker_effect.png")
    plot_p6_holdings(holdings, out / f"{P6_PREFIX}_holdings.png")
    plot_p6_halts(halts, out / f"{P6_PREFIX}_halts.png")
    plot_p6_robustness(summary, out / f"{P6_PREFIX}_robustness.png")
    return dict(by_seed=by_seed, summary=summary, holdings=holdings, halts=halts, regression=regs,
                breaker=breaker, loss_aversion_effect=la_effect, robustness=robustness)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 4: trend-follower share experiment.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--results", default=str(RESULTS_DIR))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=None, help="override experiments.trend_follower_share.n_seeds")
    parser.add_argument("--sweep", choices=["main", "robustness", "all"], default="all",
                        help="run one sweep only (each writes its own files; figures are drawn once both exist)")
    parser.add_argument("--regression-only", action="store_true",
                        help="refit the regressions from the saved per-seed CSVs; no simulation")
    parser.add_argument("--liquid-only", action="store_true",
                        help="with --regression-only: drop illiquid levels, write *_liquid_only.json")
    parser.add_argument("--phase", type=int, choices=[4, 6], default=4,
                        help="4: trend-follower share sweep (default); 6: loss-averse share x circuit breaker")
    parser.add_argument("--stage", choices=["run", "analyse", "all"], default="all",
                        help="phase 6: run = simulate into the cache only; analyse = tables and figures from the cache")
    parser.add_argument("--cells", default=None, help="phase 6: comma-separated cell names (default all)")
    parser.add_argument("--shares", default=None, help="phase 6 --stage run: comma-separated shares (smoke runs)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    t0 = time.time()
    if args.phase == 6:
        out = Path(args.results)
        if args.stage in ("run", "all"):
            run_phase6_cells(cfg, out, args.workers, args.seeds,
                             [float(x) for x in args.shares.split(",")] if args.shares else None,
                             args.cells.split(",") if args.cells else None)
        if args.stage in ("analyse", "all"):
            analyse_phase6(cfg, out)
        print(f"done in {time.time() - t0:.0f}s")
        return
    names = ("main", "robustness") if args.sweep == "all" else (args.sweep,)
    if args.regression_only:
        for name in names:
            reg = regression_from_saved(cfg, Path(args.results), name, args.liquid_only)
            fam = reg["family_used"]
            lin = reg[f"{fam}_linear"]
            print(f"{name}{' liquid only' if args.liquid_only else ''}: {fam} rate ratio per 10pp "
                  f"{lin['rate_ratio_per_10pp']:.3f} CI {lin['rate_ratio_per_10pp_ci']}; "
                  f"acceleration {reg['acceleration']}; excluded {reg['excluded_illiquid_shares']}")
        print(f"done in {time.time() - t0:.0f}s")
        return
    sweeps = run_phase4(cfg, Path(args.results), args.workers, args.seeds, sweeps=names)
    cols = ["share", "fundamentalist", "trend_follower", "noise_trader", "crashes_per_1000_days_mean",
            "crashes_per_1000_days_lo", "crashes_per_1000_days_hi", "max_drawdown_mean", "ac_r_1_mean",
            "undefined_mid_fraction_mean", "liquid"]
    with pd.option_context("display.width", 250):
        for name in sweeps:
            print(f"\n{name} sweep")
            print(sweeps[name]["summary"][cols].round(4).to_string(index=False))
            reg = sweeps[name]["regression"]
            if "skipped" in reg:
                print("regression skipped:", reg["skipped"])
                continue
            fam = reg["family_used"]
            lin = reg[f"{fam}_linear"]
            print(f"{fam}: rate ratio per 10pp = {lin['rate_ratio_per_10pp']:.3f} "
                  f"CI {lin['rate_ratio_per_10pp_ci']}, dispersion {reg['poisson_linear']['dispersion']:.2f}")
            print("acceleration:", reg["acceleration"])
            if reg["excluded_illiquid_shares"]:
                print("excluded from regression (illiquid):", reg["excluded_illiquid_shares"])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
