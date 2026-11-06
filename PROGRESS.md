# Progress

Read this file first in a new session. It says where the project stands,
what has been decided, and what comes next, so the whole repository does
not need to be re-read. Details of every decision are in `DESIGN_LOG.md`;
the full build specification is the project brief Gerald supplies.

## Phase status

The phases were renumbered on 2026-11-05 (DESIGN_LOG, Phase 4 intro):
the trend-follower share sweep became Phase 4 and the loss-averse agents
and circuit breaker moved to Phase 5.

| Phase | Content | Status |
|-------|---------|--------|
| 1 | Order book, matching engine, cancellation, expiry, trade log, tests | **Done** (2026-11-05, 76 tests) |
| 2 | Fundamental value, fundamentalist / trend-follower / noise agents, tick and day structure, simulation loop, sample price path | **Done** (2026-11-05, 120 tests pass in total) |
| 3 | metrics.py, S&P 500 data, method-of-simulated-moments calibration, validation | **Done** (2026-11-05, 151 tests pass in total) |
| 3b | Half-day noise-quote lifetime, Gate A, tolerant data loader, per-tick order flow; drift diagnostic | **Done** (2026-11-06): part 1 2026-11-05; drift diagnostic (`diagnostics.py`, 3b.4); 600-day runs; recalibration (3b.5) |
| 4 | experiments.py: trend-follower share sweep (main + robustness), count regressions, mechanism, stylised-fact flags, figures | **Done**; rerun 2026-11-06 on the 3b calibration, 400 seeds x 600 days (DESIGN_LOG 4.10-4.11); results unchanged under the Phase 5 code (breaker off, no loss-averse agents). 249 tests pass in the combined suite |
| 5 | Loss-averse trend-followers (utility choice) and circuit breaker, each with tests | **Done** (2026-11-06, 246 tests pass, 2 skip without the S&P 500 file; DESIGN_LOG "Phase 5 build" 5.1 to 5.9) |
| 6 | Headline experiment: loss-averse share 0-50% x breaker off/on, 400 seeds, robustness on threshold, halt length, lambda | **Done** (2026-11-06; 14,800 runs; 273 tests pass, 2 skip; DESIGN_LOG "Phase 6" 6.1-6.7) |
| 7 | plots.py, full README, final documentation | **Done** (2026-11-06; 11 figures in `figures/`; 285 tests pass, 2 skip; DESIGN_LOG "Phase 7" 7.1-7.7) |

**The build is complete.** There is no Phase 8; what remains is the paper
(see "Open questions for Gerald" and "Flags for Gerald").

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
   the current holding (reset when flat); this is the loss-averse agents'
   reference point.

Also fixed in Phase 2: fundamental is a Gaussian random walk in logs
stepped every tick with daily variance `daily_volatility^2`; the common
Chiarella-Iori order rule (expected price shaded by `k ~ U(0, k_max)`);
baseline population 50 / 50 / 100.

Phase 3 (approved 2026-11-05, DESIGN_LOG "Phase 3 decisions" and 3.1 to
3.9):

0. Per-agent trend windows `L_i ~ U{1, ..., L_max}` days, drawn once at
   initialisation; `L_max` is a calibration parameter.
1. Runs of 600 days; first 100 discarded, 500 analysed (changed 2026-11-06
   from 2,100 / 2,000 by Gerald, DESIGN_LOG 3b.4; seeds x4).
2. Crash: peak-to-trough drawdown of at least 15% within any 20-day
   window, overlapping windows merged; robustness at 10% and 20%; maximum
   drawdown over all analysed days.
3. Real data: S&P 500 daily closes 1990-01-02 to 2025-12-31,
   `data/sp500_daily.csv` (not tracked; Gerald replaces it with his own
   Yahoo Finance `^GSPC` download).
4. Calibration by the method of simulated moments: identity-weighted sum of
   squared moment gaps standardised by block-bootstrap standard errors of
   the real moments; grid then Nelder-Mead; 80 seeds per evaluation (was 20) with
   common random numbers; penalty when the undefined-mid share exceeds
   2%. Targets: volatility, excess kurtosis, `ac_r_1`, `ac_abs` at lags 1,
   5, 10, 20. Free: `g_f`, `g_c`, `sigma_n`, `L_max`. Held out: Hill tail
   index, `ac_abs` decay to lag 50.
5. Endowed shares have cost basis `f_0` (`agents.endowment_cost_basis`).

Phase 3b (2026-11-05/06, DESIGN_LOG 3b.1 to 3b.5): noise-trader quotes live
50 ticks (half a day); other types keep one day. Gate A passed
(`ac_r_1 = +0.014` with no trend-followers). Runs shortened to 600 days with
four times the seeds (Gerald, 2026-11-06); every run records each type's
wealth share after burn-in and at the end. Recalibrated with saved real
targets (Gerald: no new S&P 500 download needed for this run).

Phase 4 (2026-11-05, DESIGN_LOG 4.1 to 4.9): share = trend-followers as a
fraction of the 100 non-noise agents; main sweep replaces fundamentalists
(0-60% in 5% steps, 100 noise traders), robustness replaces noise traders
(0-60% in 10% steps, 50 fundamentalists); 400 seeds (was 100); Poisson regression,
negative binomial above dispersion 1.5; quadratic and hinge tests with a
knot bootstrap; "acceleration" claimed only if the hinge wins and the
slope rises. Illiquid levels (mean undefined mid above 2%) are run and
flagged; excluded from the robustness regression only (Gerald, 4.7).

Phase 5 (approved 2026-11-05, DESIGN_LOG P.0 to P.4):

1. Loss aversion enters by **utility choice**: buy / hold / sell chosen by
   comparing the prospect-theory value of the outcome of each action,
   with the trend signal as the expected next-day return (`lambda = 2.25`,
   `alpha = beta = 0.88`; reference point = average cost of the holding).
   The exact form is written up at the start of the build and **shown to
   Gerald before any code**.
2. Treatment share is a share of the trend-follower group
   (0, 10, ..., 50%), converted at random once per run.
3. Circuit breaker on the NYSE pattern: 7% / 13% / 20% below the prior
   close; Levels 1-2 halt 4 ticks and not in the last 9 ticks; Level 3
   halts to the end of the day; each level once per day.
4. During a halt agents may cancel but not submit; expiry keeps running.
5. Trigger: the mid-price after every tick; no test when it is undefined.

Phase 5 build (2026-11-06, DESIGN_LOG 5.1 to 5.9; rule approved by Gerald
before coding):

6. One integrated account per agent; each action's outcome valued against
   the average cost: hold `q(p' - c)`, sell `n(p - c) + (q - n)(p' - c)`,
   buy `q(p' - c) + n(p' - p)`, with `p' = p exp(r_hat - sigma^2/2 +
   sigma z)`; expectation by 41-node Gauss-Hermite quadrature; highest
   `E[v]` wins, ties hold. Flat agents compare hold and buy only (`c = 0`).
7. Belief `sigma = 0.0114` (S&P 500 daily volatility), a config key
   (`agents.loss_averse.volatility_belief`), not calibrated.
8. Order price: anchored at `p exp(r_hat)` when the side agrees with the
   signal, at `p` otherwise, then shaded as in eq. 4.
9. Conversion drawn from a second generator seeded `(seed, 1)`, so a share
   of 0 reproduces the baseline run exactly and shares are paired by seed.
10. `lambda = 1` (no loss aversion, same curvature) is the Phase 6 control.
11. Breaker: all levels crossed in one tick fire together; mid tested on
    halted ticks too; halts stop at the close; a halted agent cancels and
    does nothing else.

## Phase 4 results in one paragraph (rerun 2026-11-06, calibrated baseline)

Crash frequency is flat in the trend-follower share up to about 40% and
rises steeply above it. Main sweep: 0.04 crashes per 1,000 days from 0% to
30%, 0.07 at 40%, 0.55 at the 50% baseline, 2.68 and 7.55 at the illiquid
55% and 60%. Hinge Poisson regression on the liquid main levels (0-50%):
knot at **40% (seed-bootstrap 95% interval 30-40%)**, rate ratio per 10
percentage points **1.13 below the knot and 10.7 above it**; the all-levels
fit agrees (knot 40%, 1.18 and 11.5). The robustness sweep is illiquid
from 40%, and on its liquid levels (0-30%) shows no effect (0.87, CI
0.66-1.15). Below 40% crashes are fundamental falls passed straight
through; from 45% the price falls 2-11 times as far as the fundamental and
trend-followers are net sellers in 98-100% of crashes. Trend-followers keep
their wealth over a run (60%: 0.295 to 0.270). The S&P 500 rate (0.77)
sits between 50% and 55%. No level matches every moment; the 50% baseline
matches 3 of 7. Full write-up: DESIGN_LOG 4.10.

## Phase 6 results in one paragraph (2026-11-06)

Crashes (15% in 20 days) per 1,000 days fall from 0.55 at 0% loss-averse
to 0.34 at 20% and 0.36 at 30%, then return to 0.64 at 50% (breaker off;
breaker on 0.51, 0.33, 0.29, 0.63). The pre-registered linear fit finds no
effect (negative binomial rate ratio per 10 points 1.02, 0.97-1.08; with
the breaker 1.05, 0.99-1.11); the hinge (knot 30%, bootstrap 20-40%) and
quadratic fits are far better. Against the `lambda = 1` control at the same
headcount, loss aversion cuts crashes by 22% pooled (ratio 0.78,
0.70-0.88) and volatility by 11% at 50% (0.89, 0.87-0.90). By threshold,
10% drawdowns fall monotonically and 20% crashes rise from 0.08 to 0.27.
The converted agents leave the market: at 50% they are 12.5% of agents but
hold 2.5% of shares on average (1.2% at the end) and send 3.4% of orders.
The circuit breaker has no detectable effect: pooled difference -0.023
crashes per 1,000 days (-0.052 to 0.005), ratio 0.95 (0.89-1.01); Level 1
fires 0.75 times per run at 0% and 0.23 at 50%, Level 2 twice in 2,400
runs, Level 3 never. Robustness cells show the same U; only `halt_25`
(1.13, 1.02-1.24 against the main breaker) excludes 1, one of eight
unadjusted comparisons. Full write-up: DESIGN_LOG 6.5.

## Phase 7 (2026-11-06, DESIGN_LOG 7.1 to 7.7)

12. Paper figures are drawn by `plots.py` from the saved results only (no
    model code imported); fitted curves use the stored regression
    coefficients. Settings in the `plots` block of `config.yaml`.
13. The quick-look figures in `results/` stay as they are; the paper uses
    `figures/`.
14. `README.md` now carries the full parameter table, including the
    loss-averse and breaker settings.

## Open questions for Gerald (paper, not code)

1. **Which figures go in the main text.** Recommended: main text Figures
   2, 3, 5, 6, 8, 9 (calibration, trend-follower result, headline, loss
   aversion against the control, the exit, the breaker); appendix Figures
   1, 4, 7, 10, 11. Check the IJHSR figure limit before deciding.
2. **Figure 1 gaps.** Days with no closing mid-price are left as gaps
   (DESIGN_LOG 7.5). Recommended: keep them, with the caption explaining
   them. The alternative fills them with the last defined mid.

## Gerald's answers before Phase 6 (2026-11-06; DESIGN_LOG P.5)

Gerald approved all recommendations:

1. **`L_max = 1` accepted** (3b.5 option a). No recalibration; the paper
   describes the trend-followers as one-day momentum traders.
2. **Loss-averse exit: keep the approved rule** (5.9 option a; `sigma`
   stays 0.0114). Phase 6 reports, at each share, the loss-averse agents'
   share of shares held and of submitted orders over the analysed window
   next to the headcount share, and the paper discusses the exit as a
   consequence of the disposition behaviour.
3. **Phase 6 grids.** Main: loss-averse share 0-50% in steps of 10 x
   breaker off/on, 400 seeds per cell, paired by seed. Robustness, full
   share grid, 200 seeds per cell: `lambda` in {1, 1.5, 3} with the breaker
   off (`lambda = 1`, the control, at 400 seeds); Level 1-2 halt length
   {0, 25, rest of day} and threshold sets {5/10/15%, 10/20/30%} with the
   breaker on (main: 4 ticks, 7/13/20%; 10/20/30% is the NYSE rule before
   2013); crash thresholds 10% and 20% from the main runs.
4. **Headline regression confirmed:** hinge Poisson on the liquid main
   levels 0-50% (4.10); the all-levels fit is the check.
5. **Overdispersion rule unchanged:** the 4.11 Poisson fallback stays; 4.4
   is not changed.

## Flags for Gerald

* **Phase 6: the share effect is U-shaped, not linear (DESIGN_LOG 6.5).**
  The approved linear headline is null; the paper leads with the paired
  effects and the hinge fit. The rise at 40-50% (large crashes, higher
  mispricing) is reported, not explained.
* **Phase 6: the treatment shrinks over a run** (6.5 item 3): the paper
  reports the holdings and order shares next to the headcount share.
* **Paper:** Section 3.9 uses equation numbers (9a) and (9b); Table 1 in
  the draft does not yet list the loss-averse parameters (`lambda`,
  `alpha`, `beta`, belief `sigma`, quadrature nodes) or the breaker
  settings. The README parameter table now has all of them, ready to copy.
* **Paper figures:** use `figures/*.pdf`; draft captions are in
  `figures/captions.md`.
* **Non-stationarity within runs: diagnosed and fixed (DESIGN_LOG 3b.4).**
  Long runs drift because trend-followers lose wealth and the price level
  wanders under fixed cash and shares. Fixed by 600-day runs with four
  times the seeds; report the trend-followers' wealth share next to the
  headcount share.
* No level matches the S&P 500 on every moment (4.10): few
  trend-followers give realistic volatility and return autocorrelation,
  many give realistic fat tails and clustering.
* Volatility clustering: worse after the recalibration (zero beyond lag 1;
  real 0.33 at lag 5, 0.17 at lag 30). The baseline now crashes less often
  than the S&P 500 (0.43 vs 0.77 per 1,000 days).
* The undefined-mid penalty in the calibration objective (DESIGN_LOG 3.7)
  is a Phase 3 addition not in the approved list.
* The S&P 500 file came from a public mirror and is not in the repository;
  the recalibration reused the saved targets. Replace it with your own
  download if the paper needs a citable source (`data/README.md`), then run
  `calibration.py --stage real` to recompute Table 2.

## Calibration outcome (Phase 3b, 2026-11-06; the values in `config.yaml`)

`g_f = 1.031`, `g_c = 0.205`, `sigma_n = 0.0125`, `L_max = 1` day;
Nelder-Mead `J = 202` after 80 evaluations (stopped at the evaluation
limit, flat for the last 30); undefined mid 1.4%. Fit (80 seeds of 500
days; `results/moments_comparison.csv`): volatility +4.0 SE, kurtosis
-2.2, `ac_r_1` +1.8, `ac_abs_1` -3.0, `ac_abs_5/10/20` -7.0 / -8.1 / -7.5,
Hill index (held out) +1.0. Phase 3 values (`g_f = 2.095`, `g_c = 0.118`,
`sigma_n = 0.00633`, `L_max = 45`, J = 287) are archived as
`results/phase3_*`.

## Result files

Phase 3: `real_moments.csv/.json`, `calibration_grid.csv`,
`calibration_nelder_mead.csv`, `calibration_result.json`,
`baseline_moments_by_seed.csv`, `moments_comparison.csv`,
`burn_in_check.csv`, `validation_abs_acf.csv/.png`,
`five_seed_window_fix.csv`, `ac1_diagnostic.csv`; Phase 3b:
`gate_a_noise_lifetime.csv`.

Phase 3b part 2 (drift diagnostic): `diag_drift_by_block.csv`,
`diag_state_at_crash_start.csv`, `diag_rate_by_price_level.csv`,
`diag_rate_by_tf_wealth.csv`, `diag_onset_regression.json`, `diag_drift.png`
(`python diagnostics.py --seeds 40 --workers 2`, about 8 minutes on two cores).

Phase 4 (`{name}` is `main` or `robustness`):

| File | Content |
|------|---------|
| `results/phase4_by_seed_{name}.csv` | One row per run: all outcomes and counts |
| `results/phase4_{name}.csv` | Per level: mean, sd, 95% bootstrap CI of every outcome; `liquid` flag |
| `results/phase4_crashes_{name}.csv` | One row per crash: dates, depth, price and fundamental change, net demand by type |
| `results/phase4_mechanism_{name}.csv` | Per level: mechanism summary (4.5) |
| `results/phase4_regression_{name}.json` | Poisson / NB, quadratic, hinge, knot bootstrap, excluded levels |
| `results/phase4_regression_main_liquid_only.json` | Main sweep on its liquid levels (0-50% in the rerun); `--regression-only --liquid-only` |
| `results/phase4_stylised_facts_{name}.csv` | Per level: gap to the S&P 500 for each moment, within-3-SE flags |
| `results/phase4_paths_main.csv` | Example price and fundamental paths (seed 0) |
| `results/phase4_crash_rate_vs_share.png` | Crash rate vs share, both sweeps, illiquid levels hollow |
| `results/phase4_max_drawdown_vs_share.png` | Maximum drawdown vs share |
| `results/phase4_example_paths.png` | Seed 0 at 0%, 30%, 60% |

`results/cache_phase4/` holds per-level run caches (not committed).

Phase 6:

| File | Content |
|------|---------|
| `results/phase6_by_seed_main.csv`, `phase6_by_seed_robustness.csv` | One row per run: cell, share, seed, all outcomes, holdings, orders, halts |
| `results/phase6_summary.csv` | Per cell and share: mean, sd, 95% bootstrap CI of every outcome; `liquid` flag |
| `results/phase6_crashes_main.csv` | One row per crash in the main cells, with net order flow of the four types |
| `results/phase6_regression.json` | Per cell: count regressions (headline liquid, check all levels); main cells add quadratic, hinge, knot bootstrap and the 10% / 20% thresholds |
| `results/phase6_holdings.csv` | Headcount share vs share of shares held (start, mean, end) and of orders |
| `results/phase6_halts.csv` | Halts per run by level, days with a halt, halted ticks, per breaker cell |
| `results/phase6_breaker_effect.csv` | Breaker on minus off, paired by seed, per share and pooled |
| `results/phase6_loss_aversion_effect.csv` | lambda 2.25 minus lambda 1, paired by seed, per share and pooled |
| `results/phase6_share_contrast.csv` | 50% minus 0% within each cell, paired |
| `results/phase6_robustness_paired.csv` | Each robustness cell minus its reference cell (and minus `main_off`) |
| `results/phase6_crash_thresholds.csv` | Crash rate at 10%, 15%, 20% by share, main cells |
| `results/phase6_crash_rate_vs_share.png`, `phase6_breaker_effect.png`, `phase6_holdings.png`, `phase6_halts.png`, `phase6_robustness.png` | Figures |

`results/cache_phase6/` holds per-seed run caches (not committed).

Phase 7 (`python plots.py`, about 5 s; `--list` for sources and captions):

| File | Content |
|------|---------|
| `figures/fig01_example_paths` to `fig11_crash_order_flow` (`.pdf`, `.png`) | Paper figures; README "Figures" lists them |
| `figures/captions.md` | Each figure's source files and draft caption |

## Extensions (not to be built unless Gerald asks)

* Make `fundamental.daily_volatility` or `order_lifetime_days` free in the
  calibration (both act on the return autocorrelation).
* Optimal-weighting MSM with the full bootstrap covariance.
* A capped short position as a robustness check on the no-short-selling
  rule (DESIGN_LOG, Phase 2 approvals, item 3); relevant to the
  non-stationarity flag.
* Random order sizes.
* Market orders as an explicit agent choice.
* Burn-in handled inside `market.py` rather than in the metrics.
* Crash counts without merging overlapping windows, or crash-days as the
  outcome, as a check on the fall in counts at high shares.

## Working rules carried forward

* Commits are authored `Gerald Chen <geraldchen55@gmail.com>` with no
  co-author or session trailers, using a per-command override, never global
  Git config. Push to `main` and check the remote head matches.
* Complete one phase, run tests, show real output, update DESIGN_LOG.md
  and this file, then stop for approval.
* Only NumPy, pandas, SciPy, Matplotlib, PyYAML and pytest may be used.

## How to run

```bash
pip install -r requirements.txt
python -m pytest
python market.py --seed 0 --days 500 --plot output/price_path_seed0.png
python metrics.py --seeds 5 --out results/table.csv
python calibration.py --stage all --workers 2    # about 2 h 40 min on two cores (needs data/sp500_daily.csv for the real stage)
python experiments.py --sweep all --workers 2    # Phase 4; resumable, about 2 hours on two cores
python experiments.py --sweep main --regression-only --liquid-only   # refit from saved CSVs
python experiments.py --phase 6 --stage run --workers 2   # Phase 6; resumable, about 2 h 40 min on two cores
python experiments.py --phase 6 --stage analyse          # tables and figures from the cache, about 25 s
python plots.py                                          # Phase 7: paper figures from saved results, about 5 s
```
