# Progress

Read this file first in a new session. It says where the project stands,
what has been decided, and what comes next, so the whole repository does
not need to be re-read. Details of every decision are in `DESIGN_LOG.md`;
the full build specification is the project brief Gerald supplies.

## Phase status

| Phase | Content | Status |
|-------|---------|--------|
| 1 | Order book, matching engine, cancellation, expiry, trade log, tests | **Done** (2026-11-05, 76 tests) |
| 2 | Fundamental value, fundamentalist / trend-follower / noise agents, tick and day structure, simulation loop, sample price path | **Done** (2026-11-05, 120 tests pass in total) |
| 3 | metrics.py, S&P 500 data, method-of-simulated-moments calibration, validation | **Done** (2026-11-05, 151 tests pass in total) |
| 4 | Loss-averse trend-followers, circuit breaker, each with tests | Next |
| 5 | experiments.py: headline loss-averse-share x circuit-breaker sweep, supporting trend-follower-share sweep, robustness, CIs and tests | Not started |
| 6 | plots.py, full README, final documentation | Not started |

## Decisions already made (do not re-open without Gerald)

Phase 1 (approved 2026-11-05): market-order remainder discarded
(immediate-or-cancel); self-trades prevented by cancelling the agent's own
resting order; trades execute at the resting order's price; integer tick
prices and share quantities; book-owned integer clock; expiry at the start
of tick `t + L`; mid-price `None` when a side is empty.

Phase 2 (approved 2026-11-05, DESIGN_LOG 2.1 to 2.12):

1. One tick = one agent arrival; 100 ticks per day (`time.ticks_per_day`).
2. One agent per tick, drawn uniformly at random.
3. No short-selling, no borrowing; sells capped at shares held, buys at
   cash / price; equal endowments from config.
4. When no mid-price exists agents use the last defined mid as reference
   (initial fundamental before any mid). The share of such ticks is
   measured and reported.
5. Prices round to the nearest tick.
6. Mid sampled after every tick; daily close = last defined mid of the day.
7. Limit orders live one day; an agent cancels its resting order before
   submitting a new one (at most one order per agent).
8. Positions tracked as cash, shares and volume-weighted average cost of
   the current holding (reset when flat); this is Phase 4's reference
   point.

Also fixed in Phase 2: fundamental is a Gaussian random walk in logs
stepped every tick with daily variance `daily_volatility^2`; the common
Chiarella-Iori order rule (expected price shaded by `k ~ U(0, k_max)`);
baseline population 50 / 50 / 100 with the gains in `config.yaml`, chosen so
the mid-price is undefined on well under 1% of ticks.

Phase 3 (approved 2026-11-05, DESIGN_LOG "Phase 3 decisions" and 3.1 to
3.9):

0. Per-agent trend windows `L_i ~ U{1, ..., L_max}` days, drawn once at
   initialisation; `L_max` (`agents.trend_follower.max_window_days`) is a
   calibration parameter.
1. Runs of 2,100 days; first 100 discarded, 2,000 analysed. Appendix check
   at burn-ins 50 and 250.
2. Crash: peak-to-trough drawdown of at least 15% within any 20-day
   window, overlapping windows merged; robustness at 10% and 20%; maximum
   drawdown over all 2,000 analysed days.
3. Real data: S&P 500 daily closes 1990-01-02 to 2025-12-31,
   `data/sp500_daily.csv`, columns `Date`, `Adj Close`.
4. Calibration by the method of simulated moments: identity-weighted sum of
   squared moment gaps standardised by block-bootstrap standard errors of
   the real moments; grid then Nelder-Mead; 20 seeds per evaluation with
   common random numbers; a penalty when the undefined-mid share exceeds
   2%. Targets: volatility, excess kurtosis, `ac_r_1`, `ac_abs` at lags 1,
   5, 10, 20. Free: `g_f`, `g_c`, `sigma_n`, `L_max`. Held out: Hill tail
   index, `ac_abs` decay to lag 50.
5. Endowed shares have cost basis `f_0` (`agents.endowment_cost_basis`).
6. Experiments (revised 2026-11-05; Gerald delegated the choice, see
   below). Both sweeps run in Phase 5, after Phase 4 builds the agents and
   the breaker.
   * **Headline (answers the research question):** share of loss-averse
     trend-followers 0% to 50% in 10% steps, circuit breaker off and on,
     at least 100 seeds per configuration, calibrated parameters.
     Robustness on breaker threshold, halt length and lambda.
   * **Supporting (shows the baseline crash mechanism):** trend-follower
     share 0% to 40% in 10% steps (coarsened from 5%), 200 agents,
     fundamentalist to noise ratio 1:2, 50 seeds per step.
   * Outcomes for both: crashes per 1,000 days, mean and maximum drawdown,
     excess kurtosis, volatility clustering; means, 95% CIs, significance
     tests.
   * Why: the original approval made the trend-follower sweep the headline,
     but the paper's research question is about loss aversion and the
     circuit breaker, so that sweep is kept as the mechanism check rather
     than the main result.

## Calibration outcome (Phase 3)

Calibrated values (written into `config.yaml` by `calibration.py --stage
apply`): `g_f = 2.095`, `g_c = 0.118`, `sigma_n = 0.00633`, `L_max = 45`
days. Grid best `J = 344` at (2, 0.2, 0.005, 40); Nelder-Mead reached
`J = 287` after 80 evaluations (the cap; the last ten evaluations were all
within 4% of the best, so the surface is flat there). No penalty is active:
the undefined-mid share is 1.2% of ticks.

Fit at the calibrated baseline, 20 seeds (`results/moments_comparison.csv`;
gap = (model - real) / bootstrap standard error of the real moment):

| Moment | S&P 500 | Model (mean, sd over seeds) | Gap |
|--------|---------|------------------------------|-----|
| Volatility | 0.0114 | 0.0134 (0.0010) | +2.9 |
| Excess kurtosis | 10.9 | 8.3 (1.6) | -0.9 |
| `ac_r_1` | -0.08 | +0.32 (0.04) | **+15.0** |
| `ac_abs_1` | 0.28 | 0.29 (0.07) | +0.2 |
| `ac_abs_5` | 0.33 | 0.15 (0.04) | -3.8 |
| `ac_abs_10` | 0.28 | 0.13 (0.05) | -4.5 |
| `ac_abs_20` | 0.22 | 0.08 (0.06) | -4.9 |
| Hill tail index (held out) | 2.92 | 2.64 (0.27) | -0.9 |
| `ac_abs_30/40/50` (held out) | 0.17 / 0.16 / 0.14 | 0.03 / 0.02 / 0.00 | about -7 |

Reading: volatility, kurtosis, the lag-1 clustering and the held-out tail
index are matched within one to three standard errors. Two facts are not:
the lag-1 return autocorrelation stays at +0.32 (slow price discovery,
DESIGN_LOG 3.1 and 3.10), and volatility clustering decays far too fast
(gone by lag 30 where the S&P 500 is still at 0.17). Crash statistics
(descriptive, not targeted): 3.6 crashes per 1,000 days at the 15%
threshold against 0.77 in the S&P 500, with similar mean severity (24% vs
22%) and maximum drawdown (50% vs 57%). The model is therefore a market
that crashes about five times too often, which should be stated when the
Phase 4 treatment effects are reported.

Burn-in check (`results/burn_in_check.csv`): with burn-ins of 50, 100 and
250 days every target moment moves by less than 0.01 in autocorrelation
units, kurtosis by 0.2, volatility by 0.0002; the conclusion does not
depend on the burn-in.

## Flags for Gerald from Phase 3

* **The pre-calibration gate `|ac_r_1| < 0.05` was not met by the window
  fix.** With `L_max = 20` at the Phase 2 placeholders the lag-1
  autocorrelation is +0.41, and it is +0.38 with no trend-followers at all
  (`results/ac1_diagnostic.csv`). The cause is slow price discovery
  (DESIGN_LOG 3.1), not the momentum window; the autocorrelation falls
  with a larger fundamentalist gain or a smaller fundamental volatility.
  The calibration targets this moment with `g_f` free, so the gate was
  handed to the calibration rather than stopping the phase.
* **Two stylised facts remain unmatched after calibration**: `ac_r_1 =
  +0.32` (real -0.08) and the decay of volatility clustering (model gone
  by lag 30, real still 0.17 at lag 30). The levers not in the free set
  are `fundamental.daily_volatility` (the persistent component the market
  impounds slowly; halving it takes `ac_r_1` from +0.38 to +0.11 in the
  no-trend-follower diagnostic) and `order_lifetime_days` (stale quotes). Options for Gerald:
  (a) accept and state as a limitation, (b) add `daily_volatility` as a
  fifth free parameter and recalibrate (about an hour), (c) both. The
  Phase 4 treatment comparisons are within-model, so (a) is defensible.
* The model crashes about five times as often as the S&P 500 at the 15%
  definition (3.6 vs 0.77 per 1,000 days); severity is comparable.
* The undefined-mid penalty in the objective (DESIGN_LOG 3.7) is a Phase 3
  addition not in the approved list; it enforces the Phase 1 liquidity
  condition during the search. Remove `calibration.penalty_scale` to drop it.
* The S&P 500 file was obtained from a public mirror of the Yahoo Finance
  `^GSPC` history and cross-checked (data/README.md). Replace it with your
  own download if the paper needs a citable source; the loader and config
  need no change.

## Phase 3 result files

| File | Content |
|------|---------|
| `results/five_seed_window_fix.csv` | Five-seed table at the Phase 2 placeholders with `L_max = 20` (the "fix first" check) |
| `results/ac1_diagnostic.csv` | Where the return autocorrelation comes from |
| `results/real_moments.csv`, `.json` | S&P 500 target and validation moments with bootstrap standard errors |
| `results/calibration_grid.csv` | Every grid point: parameters, simulated moments, gaps, objective |
| `results/calibration_nelder_mead.csv` | Every Nelder-Mead evaluation |
| `results/calibration_result.json` | Best grid point, best refined point, final parameters |
| `results/baseline_moments_by_seed.csv` | 20 seeds at the calibrated baseline, all statistics |
| `results/moments_comparison.csv` | Real vs model, targets and held-out moments, crash statistics |
| `results/burn_in_check.csv` | Key moments at burn-ins 50 / 100 / 250 |
| `results/validation_abs_acf.csv`, `.png` | Absolute-return autocorrelation to lag 50, real vs model |

## Extensions (not to be built unless Gerald asks)

* Make `fundamental.daily_volatility` or `order_lifetime_days` free in the
  calibration (both act on the return autocorrelation).
* Optimal-weighting MSM with the full bootstrap covariance.
* A capped short position as a robustness check on the no-short-selling
  rule (DESIGN_LOG, Phase 2 approvals, item 3).
* Random order sizes.
* Market orders as an explicit agent choice.
* Burn-in handled inside `market.py` rather than in the metrics.

## Working rules carried forward

* Commits are authored `Gerald Chen <geraldchen55@gmail.com>` with no
  co-author or session trailers, using a per-command override, never global
  Git config. Push to `main`.
* Complete one phase, run tests, show real output, update DESIGN_LOG.md
  and this file, then stop for approval.
* Only NumPy, pandas, SciPy, Matplotlib, PyYAML and pytest may be used.

## How to run

```bash
pip install -r requirements.txt
python -m pytest
python market.py --seed 0 --days 500 --plot output/price_path_seed0.png
python metrics.py --seeds 5 --out results/table.csv
python calibration.py --stage all --workers 4   # about an hour on four cores
```
