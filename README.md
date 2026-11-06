# Agent-based market simulation

A Python simulation of a limit-order-book stock market used to study how the
share of loss-averse trend-following traders affects crash frequency and
severity, and whether a price-based circuit breaker changes that effect.

**Status: Phases 1-6 complete (model, calibration, trend-follower sweep,
loss-averse agents, circuit breaker, headline experiment).** See
`PROGRESS.md` for the current state and results. Plots from saved results
(`plots.py`) and the full README come in Phase 7.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the tests

```bash
python -m pytest
```

## Running one simulation

```bash
python market.py --seed 0 --days 500 --plot output/price_path_seed0.png
```

Prints summary diagnostics (including the share of ticks with no
mid-price) and saves a price-path figure. `--csv-dir` also writes the tick,
day, trade and agent tables.

## Statistics and calibration (Phase 3)

```bash
python metrics.py --seeds 5 --out results/table.csv       # per-seed stylised facts
python calibration.py --stage real                          # S&P 500 target moments
python calibration.py --stage all --workers 4               # grid, Nelder-Mead, apply, report
```

`calibration.py --stage all` takes about an hour on four cores (81 grid
points plus up to 80 Nelder-Mead evaluations, each 20 runs of 2,100 days).
It rewrites the four calibrated values in `config.yaml` and fills
`results/` (see `PROGRESS.md` for the file list). The real series is
`data/sp500_daily.csv` (`data/README.md` gives its provenance).

## Project layout (planned)

| File | Purpose | Status |
|------|---------|--------|
| `orderbook.py` | Order types, book sides, price-time matching, fills, cancellation, expiry, trade log | Phase 1, done |
| `config.py` | Loads and validates `config.yaml` | Phase 2, done |
| `agents.py` | Base agent and fundamentalist / trend-follower / noise / loss-averse agents | Phases 2 and 5, done |
| `market.py` | Simulation loop, fundamental value, days, circuit breaker | Phases 2 and 5, done |
| `metrics.py` | Returns, stylised-fact metrics, crashes, drawdown, real-data loader | Phase 3, done |
| `calibration.py` | Method of simulated moments: targets, grid, Nelder-Mead, report | Phase 3, done |
| `data/` | S&P 500 daily closes 1990-2025 and provenance | Phase 3, done |
| `results/` | Calibration, Phase 4 and Phase 6 tables and figures | grows each phase |
| `experiments.py` | Trend-follower sweep (Phase 4) and loss-averse / circuit-breaker experiment (Phase 6): sweeps, caching, statistics, CSV and figures | Phases 4 and 6, done |
| `plots.py` | Figures from saved results | Phase 7 |
| `config.yaml` | All model and experiment parameters | grows each phase |
| `tests/` | Automated tests | grows each phase |
| `playable/index.html` | Small Fears: a playable explainer of the model for general readers (simplified, self-contained page) | done |
| `DESIGN_LOG.md` | Dated record of material design decisions | grows each phase |

## Order book conventions (Phase 1)

* Prices inside the book are integers (ticks). Reported price =
  `price_ticks * tick_size`.
* Quantities are positive integers.
* The book has an integer clock (`current_tick`) that the simulation loop
  advances with `advance_to(tick)`; this is also when expired orders are
  removed.
* Matching is continuous: an incoming order trades against the opposite side
  at the best price first, first-come-first-served within a price, at the
  **resting order's price**. The remainder of a limit order rests; the
  remainder of a market order is discarded.
* A limit order with `lifetime_ticks = L` submitted at tick `t` can trade at
  ticks `t … t+L-1` and is removed when the clock reaches `t+L`.
* By default an agent cannot trade with itself; its resting order is
  cancelled instead.
* The mid-price is undefined (`None`) when either side of the book is empty.

See `DESIGN_LOG.md` for why each of these was chosen and what alternatives
exist.
