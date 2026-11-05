"""Coarse sweep of the four calibration parameters for the explorer page.

Runs every grid point for seeds 0-2 (2,100 days, 100 burn-in) and writes
explorer/sweep.json. Then run explorer/build.py to produce explorer/index.html.
"""
import itertools, json, sys
from multiprocessing import Pool
import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)
import config, market, metrics, calibration  # noqa: E402

GF = [0.1, 0.5, 1.0, 2.0, 5.0]
GC = [0.0, 0.1, 0.25, 0.5]
LM = [1, 5, 20]
SN = [0.01, 0.02]
SEEDS = [0, 1, 2]
N_DAYS, BURN = 2100, 100
KEYS = ["volatility", "excess_kurtosis", "ac_r_1", "ac_abs_1", "ac_abs_5", "ac_abs_10", "ac_abs_20",
        "hill_tail_index", "max_drawdown", "crashes_per_1000_days", "crashes_per_1000_days_thr10",
        "undefined_mid_fraction"]

BASE = config.load_config(f"{REPO}/config.yaml")


def job(args):
    gf, gc, lm, sn, seed = args
    params = {"reversion_gain": gf, "trend_gain": gc, "max_window_days": lm, "noise_return_std": sn}
    cfg = calibration.with_params(BASE, params)
    res = market.run_simulation(cfg, seed, N_DAYS)
    m = metrics.moments_from_result(res, BURN)
    out = {k: (None if not np.isfinite(m[k]) else round(float(m[k]), 5)) for k in KEYS}
    if seed == 0:
        d = res.days.iloc[BURN:]
        out["close"] = [None if not np.isfinite(x) else round(float(x), 2) for x in d["close"]]
        out["fund"] = [round(float(x), 2) for x in d["fundamental_close"]]
    return (gf, gc, lm, sn, seed), out


if __name__ == "__main__":
    jobs = list(itertools.product(GF, GC, LM, SN, SEEDS))
    results = {}
    with Pool(2) as p:
        for i, (key, out) in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            results[key] = out
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
    cells = []
    for gf, gc, lm, sn in itertools.product(GF, GC, LM, SN):
        runs = [results[(gf, gc, lm, sn, s)] for s in SEEDS]
        mean = {}
        for k in KEYS:
            vals = [r[k] for r in runs if r[k] is not None]
            mean[k] = round(float(np.mean(vals)), 5) if vals else None
        cells.append({"gf": gf, "gc": gc, "lm": lm, "sn": sn, "m": mean,
                      "close": runs[0]["close"], "fund": runs[0]["fund"]})
    json.dump({"grid": {"gf": GF, "gc": GC, "lm": LM, "sn": SN}, "seeds": SEEDS, "cells": cells},
              open(Path(__file__).with_name("sweep.json"), "w"),
              separators=(",", ":"))
    print("done")
