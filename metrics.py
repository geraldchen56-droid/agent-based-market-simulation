"""Return statistics, stylised facts and crash detection.

Phase 3 scope
-------------
Everything here works on a one-dimensional array of daily closing prices
(simulated: the daily table of :class:`market.SimulationResult`; real: a
CSV loaded with :func:`load_index_csv`). Returns are log changes in
closes, ``r_t = log(P_t / P_{t-1})``.

Stylised facts (Cont 2001) measured:

* **Volatility**: sample standard deviation of daily log returns.
* **Excess kurtosis**: fourth standardised moment minus 3 (unbiased
  estimator from SciPy); fat tails give a positive value.
* **Autocorrelation of raw returns** at lag 1: near zero in real markets
  (absence of linear predictability).
* **Autocorrelation of absolute returns** at lags 1, 5, 10, 20 (and out to
  50 for validation): positive and slowly decaying in real markets
  (volatility clustering).
* **Hill tail index** of the top 5% of absolute returns: around 3 for
  stock indices (the "cubic law"); held out of the calibration as a
  validation moment.

Crashes (Gerald's definition, Phase 3): a crash is a peak-to-trough
drawdown of at least ``threshold`` (15% in the primary definition) within
any window of ``window`` trading days (20). Every window start whose
window contains such a drawdown is a "crash start"; runs of crash starts
less than ``window`` days apart overlap and are merged into one episode,
so a single fall is never counted twice. Maximum drawdown is the largest
peak-to-trough fall over the whole analysed sample.

All functions are pure NumPy / SciPy so they can be unit-tested on short
hand-made series; :func:`moments_from_closes` bundles the whole set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

CALIBRATION_MOMENTS: List[str] = [
    "volatility", "excess_kurtosis", "ac_r_1",
    "ac_abs_1", "ac_abs_5", "ac_abs_10", "ac_abs_20",
]
VALIDATION_MOMENTS: List[str] = ["hill_tail_index"] + [f"ac_abs_{k}" for k in (30, 40, 50)]
ABS_LAGS: List[int] = [1, 5, 10, 20, 30, 40, 50]


# -- returns ----------------------------------------------------------------


def log_returns(closes: Sequence[float]) -> np.ndarray:
    """Daily log returns from a close series; ``NaN`` closes are forward
    filled first (a day with no defined mid keeps the previous close), so
    the return on such a day is zero and the next day's return spans both."""
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().to_numpy()
    p = p[~np.isnan(p)]
    if len(p) < 2:
        return np.array([], dtype=float)
    if np.any(p <= 0):
        raise ValueError("closes must be positive")
    return np.diff(np.log(p))


def volatility(r: np.ndarray) -> float:
    """Sample standard deviation (ddof = 1) of daily log returns."""
    r = np.asarray(r, dtype=float)
    return float(np.std(r, ddof=1)) if len(r) > 1 else float("nan")


def excess_kurtosis(r: np.ndarray) -> float:
    """Unbiased excess kurtosis (0 for a normal distribution)."""
    r = np.asarray(r, dtype=float)
    if len(r) < 4:
        return float("nan")
    return float(stats.kurtosis(r, fisher=True, bias=False))


def autocorrelation(x: np.ndarray, lag: int) -> float:
    """Sample autocorrelation at ``lag``: the standard estimator with the
    full-sample mean and variance, ``sum (x_t - m)(x_{t+k} - m) / sum (x_t -
    m)^2`` (Box-Jenkins; it differs from ``pandas.Series.autocorr``, the
    Pearson correlation of the lagged pairs, by O(1/n))."""
    x = np.asarray(x, dtype=float)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    n = len(x)
    if n <= lag + 1:
        return float("nan")
    xm = x - x.mean()
    denom = float(np.dot(xm, xm))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(xm[:-lag], xm[lag:]) / denom)


def abs_autocorrelations(r: np.ndarray, lags: Iterable[int] = ABS_LAGS) -> Dict[int, float]:
    a = np.abs(np.asarray(r, dtype=float))
    return {int(k): autocorrelation(a, int(k)) for k in lags}


def hill_tail_index(r: np.ndarray, tail_fraction: float = 0.05) -> float:
    """Hill (1975) estimator of the tail index of ``|r|`` using the largest
    ``tail_fraction`` of observations: ``alpha = k / sum_{i<=k} log(x_(i) /
    x_(k+1))`` with order statistics ``x_(1) >= x_(2) >= ...``. Values near
    3 are typical of daily index returns (Cont 2001)."""
    a = np.sort(np.abs(np.asarray(r, dtype=float)))[::-1]
    a = a[a > 0]
    k = int(np.floor(tail_fraction * len(a)))
    if k < 2 or k + 1 > len(a):
        return float("nan")
    logs = np.log(a[:k] / a[k])
    s = float(logs.sum())
    return float(k / s) if s > 0 else float("nan")


# -- drawdowns and crashes ----------------------------------------------------


@dataclass(frozen=True)
class CrashEpisode:
    """One merged crash: ``start`` is the first window start that qualifies,
    ``end`` the last day covered by a qualifying window, ``peak`` / ``trough``
    the days of the largest within-window fall, ``drawdown`` its size."""

    start: int
    end: int
    peak: int
    trough: int
    drawdown: float


def _drawdown_curve(p: np.ndarray) -> np.ndarray:
    """Fractional fall from the running maximum, per day."""
    running_max = np.maximum.accumulate(p)
    return 1.0 - p / running_max


def max_drawdown(closes: Sequence[float]) -> float:
    """Largest peak-to-trough fall over the whole series (fraction)."""
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().dropna().to_numpy()
    if len(p) == 0:
        return float("nan")
    return float(_drawdown_curve(p).max())


def detect_crashes(closes: Sequence[float], threshold: float = 0.15, window: int = 20) -> List[CrashEpisode]:
    """Crash episodes: drawdowns of at least ``threshold`` within any
    ``window``-day window, overlapping windows merged (module docstring)."""
    if not (0 < threshold < 1):
        raise ValueError("threshold must be in (0, 1)")
    if window < 2:
        raise ValueError("window must be >= 2")
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().dropna().to_numpy()
    n = len(p)
    if n < 2:
        return []
    w = min(window, n)
    # Windows shorter than w at the end of the sample are contained in the
    # last full window, so full windows are enough.
    views = sliding_window_view(p, w)                       # (n - w + 1, w)
    running_max = np.maximum.accumulate(views, axis=1)
    dd = 1.0 - views / running_max                          # fall from the window's running peak
    worst = dd.max(axis=1)
    starts = np.flatnonzero(worst >= threshold)
    episodes: List[CrashEpisode] = []
    i = 0
    while i < len(starts):
        j = i
        while j + 1 < len(starts) and starts[j + 1] - starts[j] < w:
            j += 1                                          # consecutive starts overlap
        group = starts[i:j + 1]
        best = group[np.argmax(worst[group])]
        trough_off = int(np.argmax(dd[best]))
        peak_off = int(np.argmax(views[best][:trough_off + 1]))
        episodes.append(CrashEpisode(
            start=int(group[0]), end=int(group[-1] + w - 1),
            peak=int(best + peak_off), trough=int(best + trough_off),
            drawdown=float(worst[best]),
        ))
        i = j + 1
    return episodes


def crash_statistics(closes: Sequence[float], threshold: float = 0.15, window: int = 20) -> Dict[str, float]:
    """Crash count, rate per 1,000 days, mean and worst episode drawdown."""
    p = pd.Series(np.asarray(closes, dtype=float)).ffill().dropna().to_numpy()
    eps = detect_crashes(p, threshold, window)
    n_days = len(p)
    dds = np.array([e.drawdown for e in eps]) if eps else np.array([])
    return {
        "n_crashes": float(len(eps)),
        "crashes_per_1000_days": 1000.0 * len(eps) / n_days if n_days else float("nan"),
        "mean_crash_drawdown": float(dds.mean()) if len(dds) else float("nan"),
        "worst_crash_drawdown": float(dds.max()) if len(dds) else float("nan"),
    }


# -- bundles ------------------------------------------------------------------


def moments_from_closes(closes: Sequence[float], *, crash_threshold: float = 0.15,
                        crash_window: int = 20, robustness_thresholds: Sequence[float] = (0.10, 0.20),
                        hill_fraction: float = 0.05, abs_lags: Iterable[int] = ABS_LAGS) -> Dict[str, float]:
    """All statistics for one close series, as a flat dictionary."""
    r = log_returns(closes)
    out: Dict[str, float] = {
        "n_days": float(len(np.asarray(closes))),
        "n_returns": float(len(r)),
        "mean_return": float(r.mean()) if len(r) else float("nan"),
        "volatility": volatility(r),
        "excess_kurtosis": excess_kurtosis(r),
        "ac_r_1": autocorrelation(r, 1) if len(r) > 2 else float("nan"),
        "hill_tail_index": hill_tail_index(r, hill_fraction),
        "max_drawdown": max_drawdown(closes),
    }
    for k, v in abs_autocorrelations(r, abs_lags).items():
        out[f"ac_abs_{k}"] = v
    for key, val in crash_statistics(closes, crash_threshold, crash_window).items():
        out[key] = val
    for thr in robustness_thresholds:
        tag = f"{int(round(100 * thr))}"
        for key, val in crash_statistics(closes, thr, crash_window).items():
            out[f"{key}_thr{tag}"] = val
    return out


def analysed_closes(days: pd.DataFrame, burn_in_days: int) -> np.ndarray:
    """Daily closes after discarding the first ``burn_in_days`` days."""
    if burn_in_days < 0:
        raise ValueError("burn_in_days must be >= 0")
    closes = days["close"].to_numpy(dtype=float)
    return closes[burn_in_days:]


def moments_from_result(result, burn_in_days: int, **kwargs) -> Dict[str, float]:
    """Statistics of a :class:`market.SimulationResult` after burn-in, plus
    the run's undefined-mid diagnostics."""
    closes = analysed_closes(result.days, burn_in_days)
    out = moments_from_closes(closes, **kwargs)
    out["seed"] = float(result.seed)
    out["undefined_mid_fraction"] = result.summary["undefined_mid_fraction"]
    out["days_without_close"] = result.summary["days_without_close"]
    return out


# -- real data ----------------------------------------------------------------


def load_index_csv(path: Path | str, start: Optional[str] = None, end: Optional[str] = None,
                   date_column: str = "Date", price_column: str = "Adj Close") -> pd.DataFrame:
    """Load a daily index CSV and add ``log_return``.

    Two layouts are accepted. (1) A flat file with columns ``Date`` and
    ``Adj Close`` (a public mirror of the Yahoo Finance history, or a
    classic Yahoo download that also carries Open / High / Low / Close /
    Volume). (2) The current Yahoo Finance ``^GSPC`` export, whose first
    column is headed ``Price`` with two extra header rows (``Ticker`` and
    ``Date``) below it; those rows are dropped and the first column is
    treated as the date. If ``Adj Close`` is absent ``Close`` is used (for
    a price index the two coincide). Rows are sorted by date, restricted to
    ``[start, end]``, and must have positive prices and no duplicate dates.
    """
    df = pd.read_csv(path)
    if date_column not in df.columns and "Price" in df.columns:
        df = df.rename(columns={"Price": date_column})      # current Yahoo export
    if price_column not in df.columns and price_column == "Adj Close" and "Close" in df.columns:
        price_column = "Close"
    if date_column not in df.columns or price_column not in df.columns:
        raise ValueError(f"{path}: expected columns {date_column!r} and {price_column!r}, got {list(df.columns)}")
    df = df[[date_column, price_column]].rename(columns={date_column: "Date", price_column: "Adj Close"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")  # non-date header rows become NaT
    df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    df = df.dropna().sort_values("Date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{path}: no usable rows")
    if start is not None:
        df = df[df["Date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["Date"] <= pd.Timestamp(end)]
    df = df.reset_index(drop=True)
    if df["Date"].duplicated().any():
        raise ValueError(f"{path}: duplicate dates")
    if (df["Adj Close"] <= 0).any():
        raise ValueError(f"{path}: non-positive prices")
    df["log_return"] = np.log(df["Adj Close"]).diff()
    return df


def block_bootstrap_se(r: np.ndarray, moment_names: Sequence[str], block_length: int = 50,
                       n_boot: int = 500, seed: int = 0, **moment_kwargs) -> Dict[str, float]:
    """Standard errors of return-based moments by a moving-block bootstrap
    of the return series (blocks of ``block_length`` days resampled with
    replacement, Künsch 1989), used to standardise the calibration moment
    gaps. Only moments that depend on returns alone are supported."""
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = int(np.ceil(n / block_length))
    blocks = sliding_window_view(r, block_length)
    draws = {name: [] for name in moment_names}
    for _ in range(n_boot):
        idx = rng.integers(0, len(blocks), size=n_blocks)
        rb = blocks[idx].reshape(-1)[:n]
        m = _return_moments(rb, **moment_kwargs)
        for name in moment_names:
            draws[name].append(m[name])
    return {name: float(np.std(v, ddof=1)) for name, v in draws.items()}


def _return_moments(r: np.ndarray, hill_fraction: float = 0.05, abs_lags: Iterable[int] = ABS_LAGS) -> Dict[str, float]:
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    out = {
        "volatility": volatility(r),
        "excess_kurtosis": excess_kurtosis(r),
        "ac_r_1": autocorrelation(r, 1),
        "hill_tail_index": hill_tail_index(r, hill_fraction),
    }
    for k, v in abs_autocorrelations(r, abs_lags).items():
        out[f"ac_abs_{k}"] = v
    return out


def moments_from_returns(r: np.ndarray, **kwargs) -> Dict[str, float]:
    """Return-only moments (used for the real series, whose closes also go
    through :func:`moments_from_closes` for drawdowns and crashes)."""
    return _return_moments(np.asarray(r, dtype=float), **kwargs)


# -- CLI ------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Per-seed table of statistics for the configured baseline:
    ``python metrics.py --seeds 5 --out results/table.csv``."""
    import argparse

    from config import DEFAULT_CONFIG_PATH, load_config
    from market import run_simulation

    parser = argparse.ArgumentParser(description="Per-seed stylised-fact table for the baseline.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seeds", type=int, default=5, help="seeds 0 .. seeds - 1")
    parser.add_argument("--days", type=int, default=None, help="override analysis.n_days")
    parser.add_argument("--burn-in", type=int, default=None, help="override analysis.burn_in_days")
    parser.add_argument("--out", default=None, help="CSV path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    an = cfg.get("analysis", {})
    n_days = args.days or int(an.get("n_days", cfg["time"]["n_days"]))
    burn_in = args.burn_in if args.burn_in is not None else int(an.get("burn_in_days", 0))
    crash = an.get("crash", {})
    rows = []
    for seed in range(args.seeds):
        result = run_simulation(cfg, seed, n_days)
        rows.append(moments_from_result(
            result, burn_in, crash_threshold=crash.get("threshold", 0.15),
            crash_window=crash.get("window_days", 20),
            robustness_thresholds=crash.get("robustness_thresholds", (0.10, 0.20)),
            hill_fraction=an.get("hill_tail_fraction", 0.05)))
    table = pd.DataFrame(rows)
    cols = ["seed", "volatility", "excess_kurtosis", "ac_r_1", "ac_abs_1", "ac_abs_5", "ac_abs_10",
            "ac_abs_20", "hill_tail_index", "undefined_mid_fraction", "crashes_per_1000_days", "max_drawdown"]
    with pd.option_context("display.width", 200):
        print(table[cols].round(4).to_string(index=False))
        print("mean:", table[cols[1:]].mean().round(4).to_dict())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
