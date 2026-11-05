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
| 3 | metrics.py, real-index CSV interface, calibration protocol | Next |
| 4 | Loss-averse trend-followers, circuit breaker | Not started |
| 5 | Experiments, seeds, statistics, robustness | Not started |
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

## Open decisions for Phase 3 (to be presented as options before coding)

* Burn-in length to discard before computing statistics.
* Crash definition (drawdown threshold and window, or return threshold)
  and the horizon for maximum drawdown.
* Which real daily index CSV Gerald supplies, its column names, and the
  sample period.
* Calibration protocol: which parameters are free (trend gain, window,
  noise share, noise std, fundamental volatility) and which stylised facts
  are targeted; whether to calibrate by hand or by a small grid search.
* Whether to initialise `avg_cost` of the endowed shares to the initial
  fundamental instead of zero (affects Phase 4).

## Calibration flags from Phase 2 (for Phase 3)

* Raw daily returns have first-order autocorrelation about +0.34 at the
  baseline, far above real data. Candidates: lower `trend_gain`, longer
  `window_ticks`, larger noise share.
* Daily volatility about 1% and excess kurtosis 3 to 10 across seeds 0 to 4
  are in a plausible range; volatility clustering is present but weak.

## Extensions (not to be built unless Gerald asks)

* Heterogeneous trend-follower windows (Chiarella and Iori 2002).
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
```
