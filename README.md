# Agent-based market simulation

A limit-order-book stock market populated by fundamentalists,
trend-followers, noise traders and loss-averse trend-followers, built to
answer one question:

> How does the share of loss-averse trend-following traders affect the
> frequency and severity of crashes in a simulated limit order book market,
> and does a price-based circuit breaker reduce that instability?

The model is written in Python with NumPy, pandas, SciPy and Matplotlib.
Every parameter is in `config.yaml`, every run is seeded, and every number
and figure in the paper can be regenerated from this repository.
`DESIGN_LOG.md` records each modelling choice, the alternatives and the
reason; `PROGRESS.md` gives the current state of the project.

**Status: complete (Phases 1-7).** 2026-11-06.

## Main findings

* **Trend-followers (Phase 4).** Crash frequency is flat in the
  trend-follower share up to about 40% of the non-noise agents and rises
  steeply above it: a hinge Poisson regression puts the knot at 40%
  (seed-bootstrap 95% interval 30-40%), with a rate ratio per 10 percentage
  points of 1.13 below the knot and 10.7 above it. Above about 45% the
  price falls 2-11 times as far as the fundamental value during crashes,
  and trend-followers are net sellers in 98-100% of crashes.
* **Loss aversion (Phase 6).** Converting trend-followers into loss-averse
  trend-followers (prospect theory, λ = 2.25) gives a U-shaped crash
  rate: 0.55 crashes per 1,000 days at 0%, 0.34 at 20%, 0.64 at 50%.
  Against a λ = 1 control at the same headcount, loss aversion cuts crashes
  by 22% pooled over shares (ratio 0.78, 95% CI 0.70-0.88) and volatility by
  11% at 50%. It removes small and medium falls but makes 20% falls more
  frequent at high shares. The loss-averse agents largely leave the market:
  at 50% they are 12.5% of agents but hold 2.5% of shares on average.
* **Circuit breaker (Phase 6).** A breaker on the NYSE pattern (7 / 13 / 20%
  below the prior close) has no detectable effect: pooled difference -0.023
  crashes per 1,000 days (-0.052 to 0.005). Level 1 fires 0.75 times per
  500-day run at 0% and 0.23 at 50%; Level 2 fired twice in 2,400 runs and
  Level 3 never.

Full results: `DESIGN_LOG.md` sections 4.10 (trend-followers) and 6.5
(loss aversion and the breaker); figures in `figures/`.

## The model in brief

* **Market.** A continuous double auction with price-time priority. Prices
  are integer ticks of 0.01, quantities whole shares. Trades execute at the
  resting order's price. The mid-price is undefined when one side of the
  book is empty (about 1% of ticks in the baseline).
* **Time.** One tick is one arrival: a uniformly random agent acts. A day
  is 100 ticks. Runs last 600 days; the first 100 are discarded as burn-in
  and 500 are analysed.
* **Fundamental value.** A Gaussian random walk in logs, stepped every tick,
  with daily volatility 1%.
* **Order rule** (Chiarella and Iori 2002). Each agent forms an expected
  log return `r_hat`, sets `p_hat = p exp(r_hat)` from the reference price
  `p` (the last defined mid-price), draws `k ~ U(0, k_max)` and posts one
  limit order of 10 shares: a buy at `p_hat (1 - k)` if `r_hat > 0`, a sell
  at `p_hat (1 + k)` if `r_hat < 0`. An agent cancels its resting order
  before posting a new one. No short-selling and no borrowing.
* **Signals.** Fundamentalists `r_hat = g_f log(f / p)`; trend-followers
  `r_hat = g_c log(p / MA)`, with `MA` the moving average of the last day of
  reference prices; noise traders `r_hat ~ N(0, σ_n)`.
* **Loss-averse trend-followers** (Kahneman and Tversky 1979). They use the
  trend signal as their expected next-day return and choose buy, hold or
  sell by the prospect-theory value of each action's outcome measured
  against the average cost of their holding: `v(x) = x^0.88` for gains and
  `-λ (-x)^0.88` for losses, with the expectation taken under a lognormal
  belief by Gauss-Hermite quadrature.
* **Circuit breaker.** Levels 1 and 2 (7% and 13% below the prior close)
  halt trading for 4 ticks and cannot fire in the last 9 ticks of the day;
  Level 3 (20%) halts to the close. Each level fires at most once a day.
  During a halt agents may cancel but not submit.
* **Calibration.** Method of simulated moments against S&P 500 daily
  returns 1990-2025 (volatility, excess kurtosis, return autocorrelation at
  lag 1, autocorrelation of absolute returns at lags 1, 5, 10 and 20), with
  the Hill tail index and long-lag absolute autocorrelation held out.

## Parameters

All values are in `config.yaml`. "Calibrated" values come from the Phase 3b
calibration (`results/calibration_result.json`).

| Symbol | Meaning | Value | Key in `config.yaml` |
|---|---|---|---|
| | Tick size | 0.01 | `market_mechanics.tick_size` |
| | Ticks per day | 100 | `time.ticks_per_day` |
| | Order lifetime (fundamentalists, trend-followers) | 1 day | `time.order_lifetime_days` |
| | Order lifetime (noise traders) | 50 ticks | `agents.noise_trader.order_lifetime_ticks` |
| `f_0` | Initial fundamental value | 100 | `fundamental.initial_value` |
| `σ_f` | Daily volatility of the log fundamental | 0.01 | `fundamental.daily_volatility` |
| | Initial cash / shares per agent | 10,000 / 100 | `agents.initial_cash`, `agents.initial_shares` |
| | Order size | 10 shares | `agents.order_size` |
| | Agents: fundamentalists / trend-followers / noise traders | 50 / 50 / 100 | `agents.*.count` |
| `g_f` | Fundamentalist reversion gain | 1.031 (calibrated) | `agents.fundamentalist.reversion_gain` |
| `g_c` | Trend-follower gain | 0.205 (calibrated) | `agents.trend_follower.trend_gain` |
| `L_max` | Maximum trend window | 1 day (calibrated) | `agents.trend_follower.max_window_days` |
| `σ_n` | Noise-trader return dispersion | 0.0125 (calibrated) | `agents.noise_trader.return_std` |
| `k_max` | Order shading (fundamentalists, trend-followers / noise) | 0.01 / 0.03 | `agents.*.spread_k_max` |
| `λ` | Loss aversion | 2.25 (control 1; robustness 1.5, 3) | `agents.loss_averse.loss_aversion` |
| `α`, `β` | Value-function curvature, gains and losses | 0.88, 0.88 | `agents.loss_averse.alpha`, `.beta` |
| `σ_b` | Volatility belief of loss-averse agents | 0.0114 | `agents.loss_averse.volatility_belief` |
| | Quadrature nodes | 41 | `agents.loss_averse.quadrature_nodes` |
| | Breaker thresholds (Levels 1 / 2 / 3) | 7 / 13 / 20% below prior close | `circuit_breaker.levels` |
| | Halt length (Levels 1-2 / Level 3) | 4 ticks / rest of day | `circuit_breaker.levels` |
| | No Level 1-2 halts in the last | 9 ticks | `circuit_breaker.late_cutoff_ticks` |
| | Run length / burn-in | 600 / 100 days | `analysis.n_days`, `analysis.burn_in_days` |
| | Crash | fall of 15% within 20 days (robustness 10%, 20%) | `analysis.crash` |
| | Seeds per configuration | 400 (Phase 6 robustness 200) | `experiments.*.n_seeds` |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

The real-data file `data/sp500_daily.csv` is not tracked (see
`data/README.md`). Without it two tests skip; everything else, including
all figures, runs from the saved results.

## Reproducing the paper

Each step reads what the previous one saved, so any step can be rerun on
its own. Times are for two cores.

```bash
# 1. One run of the market, for a first look (seconds)
python market.py --seed 0 --days 500 --plot output/price_path_seed0.png

# 2. Calibration to the S&P 500 (about 2 h 40 min; needs data/sp500_daily.csv
#    for the real stage). Rewrites the four calibrated values in config.yaml.
python calibration.py --stage all --workers 2

# 3. Phase 4: trend-follower share sweeps (about 2 hours; resumable)
python experiments.py --sweep all --workers 2
python experiments.py --sweep main --regression-only --liquid-only

# 4. Phase 6: loss-averse share x circuit breaker, with robustness cells
#    (about 2 h 40 min; resumable), then tables from the cache (25 s)
python experiments.py --phase 6 --stage run --workers 2
python experiments.py --phase 6 --stage analyse

# 5. Paper figures from the saved results (about 5 s)
python plots.py
```

`python plots.py --list` prints each figure with its source files and a
draft caption; `--only NAME ...` redraws selected figures. The figures go to
`figures/` as PDF (vector, for the journal) and PNG (300 dpi), with the
captions in `figures/captions.md`. `plots.py` imports no model code: it
reads only `results/`, so the figures always show the numbers in the saved
tables.

## Figures

| File | Paper | Content |
|---|---|---|
| `fig1_calibration_fit` | Figure 1 | Moment gaps to the S&P 500; autocorrelation of absolute returns |
| `fig2_tf_share_crashes` | Figure 2 | Crash rate and maximum drawdown against the trend-follower share, with the hinge fit |
| `fig3_la_crash_rate` | Figure 3 | Headline: crash rate against the loss-averse share, breaker off and on, λ = 1 control |
| `fig4_la_vs_control` | Figure 4 | Crash rate and volatility, λ = 2.25 against λ = 1, paired by seed |
| `fig5_holdings` | Figure 5 | Headcount against shares held and orders sent by loss-averse agents |
| `fig6_breaker` | Figure 6 | Breaker on minus off; how often each level fires |
| `figA1_example_paths` | Figure A1 | Price and fundamental for one seed at 0%, 30%, 60% trend-followers |
| `figA2_tf_mechanism` | Figure A2 | Price and fundamental falls in crashes; amplification ratio |
| `figA3_crash_thresholds` | Figure A3 | Crash rate at the 10%, 15% and 20% definitions |
| `figA4_robustness` | Figure A4 | Pooled crash ratio of every robustness cell to its reference |
| `figA5_crash_order_flow` | Figure A5 | Net order flow of each agent type in crash windows |

The quick-look figures that `calibration.py` and `experiments.py` save to
`results/` while they run are kept for checking a run; the paper uses the
ones in `figures/`.

## Repository layout

| Path | Purpose |
|---|---|
| `orderbook.py` | Orders, book sides, price-time matching, fills, cancellation, expiry, trade log |
| `agents.py` | Fundamentalist, trend-follower, noise and loss-averse trend-follower agents |
| `circuit_breaker.py` | Market-wide breaker: levels, halts, late cut-off |
| `market.py` | Simulation loop: fundamental value, arrivals, days, breaker, per-tick and per-day records |
| `metrics.py` | Returns, stylised-fact moments, crashes, drawdowns, real-data loader |
| `calibration.py` | Method of simulated moments: real targets, grid, Nelder-Mead, validation |
| `diagnostics.py` | Within-run drift diagnostic (Phase 3b) |
| `experiments.py` | Phase 4 and Phase 6 experiments: sweeps, caching, regressions, paired effects, CSV output |
| `plots.py` | Paper figures from saved results |
| `config.py`, `config.yaml` | Configuration and its validation |
| `results/` | Saved tables (CSV, JSON) and quick-look figures |
| `figures/` | Paper figures (PDF, PNG) and draft captions |
| `data/` | Provenance of the S&P 500 series (the file itself is not tracked) |
| `tests/` | Automated tests (`python -m pytest`) |
| `explorer/` | Interactive explorer of a Phase 3 parameter sweep |
| `playable/index.html` | Small Fears: a simplified, playable explainer of the model for general readers |
| `DESIGN_LOG.md` | Every modelling decision, the alternatives and the reason |
| `PROGRESS.md` | Phase status, approved decisions, open questions, result files |

## Results files

`PROGRESS.md` ("Result files") lists every file in `results/` and what it
holds. The main ones:

* `moments_comparison.csv`, `validation_abs_acf.csv`: calibration fit.
* `phase4_main.csv`, `phase4_robustness.csv`: per trend-follower share,
  mean and 95% bootstrap interval of every outcome.
* `phase4_regression_main_liquid_only.json`: Poisson, quadratic and hinge
  fits and the knot bootstrap.
* `phase6_summary.csv`: per cell and loss-averse share, mean and 95%
  bootstrap interval of every outcome.
* `phase6_loss_aversion_effect.csv`, `phase6_breaker_effect.csv`,
  `phase6_robustness_paired.csv`: paired effects by seed.
* `phase6_regression.json`: count regressions for every cell.

## Order book conventions

* Prices inside the book are integers (ticks). Reported price =
  `price_ticks * tick_size`. Quantities are positive integers.
* The book has an integer clock (`current_tick`) that the simulation loop
  advances with `advance_to(tick)`; expired orders are removed then.
* Matching is continuous: an incoming order trades against the opposite
  side at the best price first, first come first served within a price, at
  the resting order's price. The remainder of a limit order rests; the
  remainder of a market order is discarded.
* A limit order with `lifetime_ticks = L` submitted at tick `t` can trade
  at ticks `t ... t+L-1` and is removed when the clock reaches `t+L`.
* An agent's incoming order never trades with its own resting order; the
  resting order is cancelled instead.

## Tests

`python -m pytest` runs the whole suite (unit tests of the order book,
agents, breaker and metrics; integration tests of the simulation loop;
the calibration and experiment pipelines on miniature designs; and the
figure pipeline). `PROGRESS.md` records the current test count.

## References

* Brock, W. A. and Hommes, C. H. (1998). Heterogeneous beliefs and routes to
  chaos in a simple asset pricing model. *Journal of Economic Dynamics and
  Control*, 22(8-9), 1235-1274.
* Chiarella, C. and Iori, G. (2002). A simulation analysis of the
  microstructure of double auction markets. *Quantitative Finance*, 2(5),
  346-353.
* Cont, R. (2001). Empirical properties of asset returns: stylized facts and
  statistical issues. *Quantitative Finance*, 1(2), 223-236.
* Kahneman, D. and Tversky, A. (1979). Prospect theory: an analysis of
  decision under risk. *Econometrica*, 47(2), 263-291.
* Lux, T. and Marchesi, M. (1999). Scaling and criticality in a stochastic
  multi-agent model of a financial market. *Nature*, 397(6719), 498-500.
* Tversky, A. and Kahneman, D. (1992). Advances in prospect theory:
  cumulative representation of uncertainty. *Journal of Risk and
  Uncertainty*, 5(4), 297-323.

## Author

Gerald Chen.
