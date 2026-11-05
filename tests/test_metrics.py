"""Tests for metrics.py: returns, stylised-fact statistics, crash detection,
drawdowns, the real-data loader and the bootstrap."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import metrics
from metrics import (CrashEpisode, abs_autocorrelations, autocorrelation, block_bootstrap_se,
                     crash_statistics, detect_crashes, excess_kurtosis, hill_tail_index,
                     load_index_csv, log_returns, max_drawdown, moments_from_closes, volatility)


# -- returns and moments ------------------------------------------------------


def test_log_returns_basic_and_forward_fill():
    r = log_returns([100.0, 110.0, 99.0])
    assert r == pytest.approx([math.log(1.1), math.log(0.9)])
    # NaN close forward-filled: zero return that day, next day spans both.
    r = log_returns([100.0, math.nan, 121.0])
    assert r == pytest.approx([0.0, math.log(1.21)])
    assert len(log_returns([100.0])) == 0
    with pytest.raises(ValueError):
        log_returns([100.0, -1.0])


def test_volatility_and_kurtosis_against_known_distributions():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 0.01, 200_000)
    assert volatility(normal) == pytest.approx(0.01, rel=0.01)
    assert abs(excess_kurtosis(normal)) < 0.05
    laplace = rng.laplace(0, 1, 200_000)  # excess kurtosis 3
    assert excess_kurtosis(laplace) == pytest.approx(3.0, abs=0.15)
    assert math.isnan(excess_kurtosis(np.array([1.0, 2.0])))


def test_autocorrelation_matches_pandas_and_catches_structure():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    # pandas uses the Pearson correlation of the lagged pairs (separate means);
    # the standard ACF estimator here agrees to O(1/n).
    for lag in (1, 5, 20):
        assert autocorrelation(x, lag) == pytest.approx(pd.Series(x).autocorr(lag), abs=0.01)
    # AR(1) with coefficient 0.6 has lag-1 autocorrelation about 0.6.
    y = np.zeros(20_000)
    e = rng.normal(size=len(y))
    for t in range(1, len(y)):
        y[t] = 0.6 * y[t - 1] + e[t]
    assert autocorrelation(y, 1) == pytest.approx(0.6, abs=0.02)
    assert math.isnan(autocorrelation(np.ones(10), 1))  # zero variance
    assert math.isnan(autocorrelation(x[:3], 5))  # too short
    with pytest.raises(ValueError):
        autocorrelation(x, 0)


def test_abs_autocorrelations_dict_and_clustering():
    rng = np.random.default_rng(2)
    # GARCH-like volatility clustering: |r| is autocorrelated even if r is not.
    n = 30_000
    sigma = np.ones(n) * 0.01
    r = np.zeros(n)
    for t in range(1, n):
        sigma[t] = math.sqrt(1e-6 + 0.1 * r[t - 1] ** 2 + 0.88 * sigma[t - 1] ** 2)
        r[t] = sigma[t] * rng.normal()
    acs = abs_autocorrelations(r, [1, 5, 10])
    assert set(acs) == {1, 5, 10}
    assert acs[1] > 0.1 and acs[5] > 0.05 and acs[10] > 0.02
    assert abs(autocorrelation(r, 1)) < 0.03


def test_hill_tail_index_recovers_pareto_exponent():
    rng = np.random.default_rng(3)
    alpha = 3.0
    x = rng.pareto(alpha, 200_000) + 1.0  # Pareto with tail index alpha
    assert hill_tail_index(x, tail_fraction=0.05) == pytest.approx(alpha, rel=0.05)
    assert math.isnan(hill_tail_index(np.array([1.0, 2.0, 3.0]), 0.05))  # too few


# -- drawdowns and crashes -------------------------------------------------------


def test_max_drawdown():
    assert max_drawdown([100, 120, 90, 95, 130, 100]) == pytest.approx(0.25)
    assert max_drawdown([1, 2, 3]) == 0.0
    assert max_drawdown([100, math.nan, 50]) == pytest.approx(0.5)
    assert math.isnan(max_drawdown([]))


def test_detect_single_crash_within_window():
    p = np.full(100, 100.0)
    p[40:50] = np.linspace(100, 80, 10)  # 20% fall over ten days, then recovery
    p[50:] = 100.0
    eps = detect_crashes(p, threshold=0.15, window=20)
    assert len(eps) == 1
    e = eps[0]
    assert isinstance(e, CrashEpisode)
    assert e.drawdown == pytest.approx(0.20)
    assert e.peak <= 40 and e.trough == 49
    assert e.start <= 40 <= e.end
    # Threshold above the fall: no crash. Window too short to contain it: no crash.
    assert detect_crashes(p, threshold=0.25, window=20) == []
    assert detect_crashes(p, threshold=0.15, window=3) == []


def test_overlapping_windows_count_as_one_crash_and_separate_falls_as_two():
    p = np.full(300, 100.0)
    p[50:70] = np.linspace(100, 80, 20)
    p[70:150] = 100.0
    p[200:220] = np.linspace(100, 70, 20)
    p[220:] = 100.0
    eps = detect_crashes(p, threshold=0.15, window=20)
    assert len(eps) == 2
    assert eps[0].drawdown == pytest.approx(0.20) and eps[1].drawdown == pytest.approx(0.30)
    assert eps[0].end < eps[1].start
    # The 30% fall is a crash at the 20% threshold; the 20% fall is not.
    assert len(detect_crashes(p, threshold=0.20, window=20)) == 1
    stats = crash_statistics(p, 0.15, 20)
    assert stats["n_crashes"] == 2
    assert stats["crashes_per_1000_days"] == pytest.approx(2000 / 300)
    assert stats["mean_crash_drawdown"] == pytest.approx(0.25)
    assert stats["worst_crash_drawdown"] == pytest.approx(0.30)


def test_slow_decline_is_not_a_crash_but_shows_in_max_drawdown():
    p = np.exp(np.linspace(math.log(100), math.log(60), 400))  # 40% fall over 400 days
    assert max_drawdown(p) == pytest.approx(0.4)
    assert detect_crashes(p, threshold=0.15, window=20) == []
    assert crash_statistics(p)["n_crashes"] == 0
    assert math.isnan(crash_statistics(p)["mean_crash_drawdown"])


def test_crash_validation_and_short_series():
    with pytest.raises(ValueError):
        detect_crashes([1, 2], threshold=1.5)
    with pytest.raises(ValueError):
        detect_crashes([1, 2], window=1)
    assert detect_crashes([100.0], 0.15, 20) == []
    assert detect_crashes([100.0, 50.0], 0.15, 20)[0].drawdown == pytest.approx(0.5)  # series shorter than window


def test_moments_from_closes_bundle_keys():
    rng = np.random.default_rng(4)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    out = moments_from_closes(closes)
    for key in ("volatility", "excess_kurtosis", "ac_r_1", "ac_abs_1", "ac_abs_50", "hill_tail_index",
                "max_drawdown", "n_crashes", "crashes_per_1000_days", "n_crashes_thr10", "n_crashes_thr20"):
        assert key in out
    assert out["n_returns"] == 999
    assert out["n_crashes_thr10"] >= out["n_crashes"] >= out["n_crashes_thr20"]


# -- real data --------------------------------------------------------------------


def test_load_index_csv_sorts_filters_and_adds_returns(tmp_path):
    path = tmp_path / "idx.csv"
    pd.DataFrame({"Date": ["2020-01-03", "2020-01-02", "2020-01-06"],
                  "Adj Close": [110.0, 100.0, 121.0], "Volume": [1, 2, 3]}).to_csv(path, index=False)
    df = load_index_csv(path)
    assert list(df.columns) == ["Date", "Adj Close", "log_return"]
    assert list(df["Adj Close"]) == [100.0, 110.0, 121.0]
    assert math.isnan(df["log_return"].iloc[0])
    assert df["log_return"].iloc[1:].to_numpy() == pytest.approx([math.log(1.1), math.log(1.1)])
    sub = load_index_csv(path, start="2020-01-03")
    assert len(sub) == 2 and math.isnan(sub["log_return"].iloc[0])
    pd.DataFrame({"Date": ["2020-01-02", "2020-01-02"], "Adj Close": [1.0, 2.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_index_csv(path)
    pd.DataFrame({"Day": ["2020-01-02"], "Adj Close": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected columns"):
        load_index_csv(path)


def test_loader_accepts_current_yahoo_export_layout(tmp_path):
    path = tmp_path / "gspc.csv"
    path.write_text("Price,Close,High,Low,Open,Volume\n"
                    "Ticker,^GSPC,^GSPC,^GSPC,^GSPC,^GSPC\n"
                    "Date,,,,,\n"
                    "2020-01-02,100.0,101,99,100,1\n"
                    "2020-01-03,110.0,111,109,110,1\n")
    df = load_index_csv(path)
    assert list(df.columns) == ["Date", "Adj Close", "log_return"]
    assert list(df["Adj Close"]) == [100.0, 110.0]
    assert df["Date"].iloc[0] == pd.Timestamp("2020-01-02")
    # A classic download with Close and Adj Close prefers Adj Close.
    pd.DataFrame({"Date": ["2020-01-02"], "Close": [1.0], "Adj Close": [2.0]}).to_csv(path, index=False)
    assert load_index_csv(path)["Adj Close"].iloc[0] == 2.0


@pytest.mark.skipif(not Path("data/sp500_daily.csv").exists(), reason="data/sp500_daily.csv is not tracked")
def test_bundled_sp500_file_matches_specification():
    df = load_index_csv("data/sp500_daily.csv", "1990-01-01", "2025-12-31")
    assert df["Date"].iloc[0] == pd.Timestamp("1990-01-02")
    assert df["Date"].iloc[-1] == pd.Timestamp("2025-12-31")
    assert 36 * 245 < len(df) < 36 * 256
    assert df["Adj Close"].iloc[0] == pytest.approx(359.69)
    r = df["log_return"].to_numpy()[1:]
    assert 0.009 < volatility(r) < 0.014
    assert excess_kurtosis(r) > 5
    assert abs(autocorrelation(r, 1)) < 0.1
    assert abs_autocorrelations(r, [1])[1] > 0.15


def test_block_bootstrap_se_is_seeded_and_sensible():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, 2000)
    a = block_bootstrap_se(r, ["volatility", "ac_r_1"], block_length=20, n_boot=100, seed=1)
    b = block_bootstrap_se(r, ["volatility", "ac_r_1"], block_length=20, n_boot=100, seed=1)
    assert a == b
    # SE of the sd of n iid normals is about sd / sqrt(2n); of the lag-1 AC about 1 / sqrt(n).
    assert a["volatility"] == pytest.approx(0.01 / math.sqrt(2 * 2000), rel=0.4)
    assert a["ac_r_1"] == pytest.approx(1 / math.sqrt(2000), rel=0.4)
