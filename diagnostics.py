"""Within-run drift diagnostic (Phase 3b, part 2, step 1).

Phase 4 found that crashes are not spread evenly over a run: at 50-60%
trend-followers they bunch in the first quarter of the analysed sample, at
moderate shares they become more frequent towards the end. This script asks
whether the no-short-selling / no-borrowing budget constraints explain that
drift. It does not change the model: it runs the unmodified
:class:`market.Market` tick by tick and, at the end of every day, records
the inventory state of each agent type.

Recorded per day and type (``p`` = the day's last reference price, the
price agents quote around):

* ``cash``, ``shares``: totals held by the type; ``stock_frac`` = share of
  all shares in the market held by the type.
* ``can_buy``: fraction of the type with ``cash >= p`` (can afford at least
  one share); ``can_buy_full`` with ``cash >= order_size * p``.
* ``can_sell``: fraction with ``shares >= 1``; ``can_sell_full`` with
  ``shares >= order_size``.

Market-wide: ``close``, ``fundamental``, and ``cash_to_stock`` = total cash /
(total shares x ``p``). Total cash and total shares never change (trades only
move them between agents), so ``cash_to_stock`` is ``C / (S p)``: a pure
function of the price level, equal to 1 at the starting price of 100.

The crash episodes of each run are dated with the same detector as
Phase 4 (``metrics.detect_crashes`` on the analysed closes), so the state at
the start of every crash can be compared with the state on ordinary days.

Usage::

    python diagnostics.py --seeds 20 --workers 2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import metrics
from config import DEFAULT_CONFIG_PATH, load_config
from experiments import AGENT_TYPES, population_for_share
from market import Market

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_SHARES = (0.0, 0.30, 0.50, 0.60)
# Analysed days are split into blocks of this length for the time profile.
BLOCK_DAYS = 500


def daily_state(cfg: Mapping[str, Any], seed: int, n_days: int) -> pd.DataFrame:
    """Run one market and return one row per day with the inventory state
    by agent type at the close (module docstring)."""
    m = Market(cfg, seed)
    T = m.ticks_per_day
    order_size = int(cfg["agents"]["order_size"])
    by_type: Dict[str, List[Any]] = {t: [a for a in m.agents if a.type_name == t] for t in AGENT_TYPES}
    total_cash = sum(a.cash for a in m.agents)
    total_shares = sum(a.shares for a in m.agents)
    rows = []
    for day in range(n_days):
        for _ in range(T):
            m.step()
        p = m.reference_price
        mid = m.current_mid()
        row: Dict[str, float] = {
            "day": day, "price": p, "close_defined": float(mid is not None),
            "fundamental": m.fundamental,
            "cash_to_stock": total_cash / (total_shares * p),
        }
        for t, ags in by_type.items():
            n = len(ags)
            if n == 0:
                for k in ("cash", "shares", "stock_frac", "can_buy", "can_buy_full", "can_sell", "can_sell_full"):
                    row[f"{t}_{k}"] = math.nan
                continue
            cash = np.fromiter((a.cash for a in ags), float, n)
            sh = np.fromiter((a.shares for a in ags), float, n)
            row[f"{t}_cash"] = cash.sum()
            row[f"{t}_shares"] = sh.sum()
            row[f"{t}_stock_frac"] = sh.sum() / total_shares
            row[f"{t}_can_buy"] = float(np.mean(cash >= p))
            row[f"{t}_can_buy_full"] = float(np.mean(cash >= order_size * p))
            row[f"{t}_can_sell"] = float(np.mean(sh >= 1))
            row[f"{t}_can_sell_full"] = float(np.mean(sh >= order_size))
        rows.append(row)
    # Phase 4's daily close is the last defined mid of the day; recompute it
    # from the tick log so the crash dates match Phase 4 exactly.
    res = m.collect()
    df = pd.DataFrame(rows)
    df["close"] = res.days["close"].to_numpy(dtype=float)
    return df


def _one(args: Tuple[Dict[str, Any], float, int, int, int, Mapping[str, Any]]) -> Dict[str, Any]:
    cfg, share, seed, n_days, burn_in, crash = args
    c = population_for_share(cfg, share, "fundamentalist")
    df = daily_state(c, seed, n_days)
    an = df.iloc[burn_in:].reset_index(drop=True)
    p = an["close"].ffill().to_numpy()
    defined = np.flatnonzero(~np.isnan(p))
    offset = int(defined[0]) if len(defined) else 0
    eps = metrics.detect_crashes(p, crash["threshold"], crash["window_days"]) if len(defined) else []
    crashes = [{"start": e.start + offset, "peak": e.peak + offset, "trough": e.trough + offset,
                "drawdown": e.drawdown} for e in eps]
    df.insert(0, "seed", seed)
    df.insert(0, "share", share)
    return {"daily": df.to_dict(orient="list"), "crashes": crashes}


def run(cfg: Mapping[str, Any], shares: Sequence[float], seeds: Sequence[int], workers: int,
        cache: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    an = cfg["analysis"]
    n_days, burn_in = int(an["n_days"]), int(an["burn_in_days"])
    crash = an["crash"]
    jobs = [(dict(cfg), float(s), int(seed), n_days, burn_in, crash) for s in shares for seed in seeds]
    t0 = time.time()
    with Pool(max(1, workers)) as pool:
        outs = pool.map(_one, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    daily = pd.concat([pd.DataFrame(o["daily"]) for o in outs], ignore_index=True)
    crashes = pd.DataFrame([{"share": j[1], "seed": j[2], **c} for j, o in zip(jobs, outs) for c in o["crashes"]])
    cache.parent.mkdir(parents=True, exist_ok=True)
    daily.to_pickle(cache)
    crashes.to_csv(cache.with_suffix(".crashes.csv"), index=False)
    return daily, crashes


# -- analysis -------------------------------------------------------------------

STATE_COLS = [f"{t}_{k}" for t in AGENT_TYPES
              for k in ("stock_frac", "wealth_share", "can_buy", "can_sell", "can_buy_full", "can_sell_full")]
# Price bands (relative to the starting price of 100) for the crash-rate
# by price level table.
PRICE_BANDS = (0.0, 0.67, 0.9, 1.1, 1.5, np.inf)


def enrich(daily: pd.DataFrame) -> pd.DataFrame:
    """Add each type's share of total mark-to-market wealth (cash + shares x
    p) and ``log_cash_to_stock``."""
    d = daily.copy()
    wealth = {t: d[f"{t}_cash"] + d[f"{t}_shares"] * d["price"] for t in AGENT_TYPES}
    total = sum(w.fillna(0.0) for w in wealth.values())
    for t, w in wealth.items():
        d[f"{t}_wealth_share"] = w / total
    d["log_cash_to_stock"] = np.log(d["cash_to_stock"])
    return d


def crash_start_rows(daily: pd.DataFrame, crashes: pd.DataFrame, burn_in: int) -> pd.DataFrame:
    """The daily state row on the day each crash starts."""
    d = daily.set_index(["share", "seed", "day"])
    idx = [(s, int(sd), int(st) + burn_in) for s, sd, st in zip(crashes["share"], crashes["seed"], crashes["start"])]
    return d.loc[idx].reset_index()


def rate_by_bins(daily: pd.DataFrame, starts: pd.DataFrame, col: str, bins_by_share) -> pd.DataFrame:
    """Crash starts per 1,000 seed-days, per share level and bin of ``col``.
    ``bins_by_share(series)`` returns the bin edges for one level."""
    rows = []
    for share, g in daily.groupby("share"):
        edges = bins_by_share(g[col])
        days = pd.cut(g[col], edges, include_lowest=True).value_counts().sort_index()
        st = starts[starts["share"] == share]
        hits = pd.cut(st[col], edges, include_lowest=True).value_counts().reindex(days.index, fill_value=0)
        for interval, n in days.items():
            rows.append({"share": share, "bin_low": interval.left, "bin_high": interval.right,
                         "seed_days": int(n), "crash_starts": int(hits[interval]),
                         "crashes_per_1000d": 1000.0 * hits[interval] / n if n else np.nan})
    return pd.DataFrame(rows)


def plot_diagnostic(daily: pd.DataFrame, prof: pd.DataFrame, by_price: pd.DataFrame,
                    by_wealth: pd.DataFrame, path: Path) -> None:
    """Four panels: trend-follower wealth share over time; crash rate by
    500-day block; crash rate by price level; crash rate by trend-follower
    wealth-share quartile."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shares = sorted(daily["share"].unique())
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    col = {sh: palette[i % len(palette)] for i, sh in enumerate(shares)}
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for s in shares:
        if s == 0:
            continue
        g = daily[daily["share"] == s].groupby("day")["trend_follower_wealth_share"].mean()
        ax[0, 0].plot(g.index, g.values, lw=1.2, color=col[s], label=f"{int(100 * s)}% trend-followers")
    ax[0, 0].set(xlabel="Day (burn-in = first 100)", ylabel="Trend-followers' share of wealth",
                 title="(a) Trend-follower wealth share, mean over seeds")
    ax[0, 0].axvline(100, color="grey", lw=0.8, ls=":")
    ax[0, 0].legend(frameon=False)
    width = 0.8 / len(shares)
    for i, s in enumerate(shares):
        g = prof[prof["share"] == s]
        ax[0, 1].bar(g["block"] + (i - (len(shares) - 1) / 2) * width, g["crashes_per_1000d"], width,
                     color=col[s], label=f"{int(100 * s)}%")
    ax[0, 1].set(xlabel="Analysed days (block)", ylabel="Crashes per 1,000 days", yscale="symlog",
                 title="(b) Crash rate by 500-day block")
    ax[0, 1].set_xticks(range(4), ["1-500", "501-1000", "1001-1500", "1501-2000"])
    ax[0, 1].legend(frameon=False, title="share")
    for i, s in enumerate(shares):
        g = by_price[by_price["share"] == s].reset_index(drop=True)
        ax[1, 0].bar(np.arange(len(g)) + (i - (len(shares) - 1) / 2) * width, g["crashes_per_1000d"], width,
                     color=col[s], label=f"{int(100 * s)}%")
    labels = ["<0.67", "0.67-0.9", "0.9-1.1", "1.1-1.5", ">1.5"]
    ax[1, 0].set_xticks(range(len(labels)), labels)
    ax[1, 0].set(xlabel="Price relative to the starting price", ylabel="Crashes per 1,000 days",
                 yscale="symlog", title="(c) Crash rate by price level")
    ax[1, 0].legend(frameon=False, title="share")
    for s in shares:
        if s == 0:
            continue
        g = by_wealth[by_wealth["share"] == s].reset_index(drop=True)
        ax[1, 1].plot(np.arange(1, len(g) + 1), g["crashes_per_1000d"], marker="o", color=col[s], label=f"{int(100 * s)}%")
    ax[1, 1].set(xlabel="Quartile of trend-follower wealth share (within level)", ylabel="Crashes per 1,000 days",
                 title="(d) Crash rate by trend-follower wealth")
    ax[1, 1].set_xticks([1, 2, 3, 4])
    ax[1, 1].legend(frameon=False, title="share")
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def block_profile(daily: pd.DataFrame, crashes: pd.DataFrame, burn_in: int) -> pd.DataFrame:
    """Per share level and 500-day block of the analysed sample: crashes per
    1,000 days (dated by crash start) and the mean inventory state."""
    d = daily[daily["day"] >= burn_in].copy()
    d["block"] = (d["day"] - burn_in) // BLOCK_DAYS
    d["abs_log_level"] = np.abs(np.log(d["price"] / 100.0))
    prof = d.groupby(["share", "block"])[STATE_COLS + ["cash_to_stock", "abs_log_level"]].mean()
    n_seeds = d.groupby("share")["seed"].nunique()
    c = crashes.copy()
    c["block"] = c["start"] // BLOCK_DAYS
    counts = c.groupby(["share", "block"]).size()
    prof["crashes_per_1000d"] = [
        1000.0 * counts.get((s, b), 0) / (n_seeds[s] * BLOCK_DAYS) for s, b in prof.index]
    return prof.reset_index()


def crash_state_comparison(daily: pd.DataFrame, crashes: pd.DataFrame, burn_in: int) -> pd.DataFrame:
    """Mean inventory state on the day a crash starts versus all analysed
    days, per share level."""
    d = daily[daily["day"] >= burn_in].set_index(["share", "seed", "day"])
    rows = []
    for share, g in crashes.groupby("share"):
        idx = [(share, int(s), int(st) + burn_in) for s, st in zip(g["seed"], g["start"])]
        at = d.loc[idx, STATE_COLS + ["cash_to_stock"]].mean()
        allm = d.loc[share, STATE_COLS + ["cash_to_stock"]].mean()
        for k in at.index:
            rows.append({"share": share, "variable": k, "at_crash_start": at[k], "all_days": allm[k],
                         "n_crashes": len(g)})
    return pd.DataFrame(rows)


def onset_regression(daily: pd.DataFrame, crashes: pd.DataFrame, burn_in: int,
                     state_vars: Sequence[str]) -> Dict[str, Any]:
    """Logit of 'a crash starts today' on block dummies, with and without
    state variables, per share level. If the block effects shrink towards
    zero once the state is controlled for, the state explains the drift."""
    from scipy.optimize import minimize

    out: Dict[str, Any] = {}
    d = daily[daily["day"] >= burn_in].copy()
    d["t"] = d["day"] - burn_in
    d["block"] = d["t"] // BLOCK_DAYS
    starts = set(zip(crashes["share"], crashes["seed"], crashes["start"]))
    d["y"] = [float((s, sd, t) in starts) for s, sd, t in zip(d["share"], d["seed"], d["t"])]
    # A day inside an ongoing crash cannot start a new one; drop days covered
    # by an episode after its start (approximate with 20 days).
    covered = set()
    for s, sd, st in starts:
        covered.update((s, sd, st + k) for k in range(1, 20))
    keep = [(s, sd, t) not in covered for s, sd, t in zip(d["share"], d["seed"], d["t"])]
    d = d[keep]

    def logit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        def nll(b: np.ndarray) -> float:
            z = X @ b
            return float(np.sum(np.logaddexp(0.0, z) - y * z))

        def grad(b: np.ndarray) -> np.ndarray:
            pr = 1.0 / (1.0 + np.exp(-(X @ b)))
            return X.T @ (pr - y)

        b0 = np.zeros(X.shape[1])
        b0[0] = math.log(max(y.mean(), 1e-6) / (1 - max(y.mean(), 1e-6)))
        r = minimize(nll, b0, jac=grad, method="BFGS", options={"maxiter": 2000, "gtol": 1e-8})
        pr = 1.0 / (1.0 + np.exp(-(X @ r.x)))
        H = X.T @ (X * (pr * (1 - pr))[:, None])
        se = np.sqrt(np.diag(np.linalg.pinv(H)))
        return r.x, se

    for share, g in d.groupby("share"):
        y = g["y"].to_numpy()
        if y.sum() < 5:
            out[str(share)] = {"n_starts": int(y.sum()), "note": "too few crash starts"}
            continue
        blocks = sorted(g["block"].unique())
        B = np.column_stack([(g["block"] == b).to_numpy(float) for b in blocks[1:]])
        X0 = np.column_stack([np.ones(len(g)), B])
        S = g[list(state_vars)].to_numpy(float)
        S = (S - S.mean(0)) / np.where(S.std(0) > 0, S.std(0), 1.0)
        X1 = np.column_stack([X0, S])
        b0, se0 = logit(X0, y)
        b1, se1 = logit(X1, y)
        out[str(share)] = {
            "n_starts": int(y.sum()),
            "block_coef_time_only": {f"block{b}": [float(b0[i + 1]), float(se0[i + 1])] for i, b in enumerate(blocks[1:])},
            "block_coef_with_state": {f"block{b}": [float(b1[i + 1]), float(se1[i + 1])] for i, b in enumerate(blocks[1:])},
            "state_coef_per_sd": {v: [float(b1[len(blocks) + i]), float(se1[len(blocks) + i])]
                                  for i, v in enumerate(state_vars)},
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Inventory / budget-constraint drift diagnostic.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--shares", type=float, nargs="*", default=list(DEFAULT_SHARES))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--results", default=str(RESULTS_DIR))
    parser.add_argument("--reuse", action="store_true", help="analyse the cached runs only")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(args.results)
    cache = out / "cache_diagnostics" / "daily_state.pkl"
    burn_in = int(cfg["analysis"]["burn_in_days"])
    if args.reuse and cache.exists():
        daily = pd.read_pickle(cache)
        crashes = pd.read_csv(cache.with_suffix(".crashes.csv"))
    else:
        daily, crashes = run(cfg, args.shares, range(args.seeds), args.workers, cache)

    daily = enrich(daily)
    prof = block_profile(daily, crashes, burn_in)
    prof.to_csv(out / "diag_drift_by_block.csv", index=False)
    comp = crash_state_comparison(daily, crashes, burn_in)
    comp.to_csv(out / "diag_state_at_crash_start.csv", index=False)

    analysed = daily[daily["day"] >= burn_in].copy()
    analysed["rel_price"] = analysed["price"] / float(cfg["fundamental"]["initial_value"])
    starts = crash_start_rows(analysed, crashes, burn_in)
    by_price = rate_by_bins(analysed, starts, "rel_price", lambda s: list(PRICE_BANDS))
    by_price.to_csv(out / "diag_rate_by_price_level.csv", index=False)
    tf = analysed[analysed["share"] > 0]
    by_wealth = rate_by_bins(tf, starts[starts["share"] > 0], "trend_follower_wealth_share",
                             lambda s: list(np.quantile(s, [0, 0.25, 0.5, 0.75, 1.0])))
    by_wealth.to_csv(out / "diag_rate_by_tf_wealth.csv", index=False)
    reg = {str(s): onset_regression(daily[daily["share"] == s], crashes[crashes["share"] == s], burn_in,
                                    ["log_cash_to_stock", "trend_follower_wealth_share"])[str(s)]
           for s in sorted(daily["share"].unique()) if s > 0}
    (out / "diag_onset_regression.json").write_text(json.dumps(reg, indent=1))
    plot_diagnostic(daily, prof, by_price, by_wealth, out / "diag_drift.png")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)
    print(prof.round(3).to_string())
    print(by_price.round(2).to_string())
    print(by_wealth.round(3).to_string())
    print(json.dumps(reg, indent=1))


if __name__ == "__main__":
    main()
