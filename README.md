# Agent-based market simulation

A Python simulation of a limit-order-book stock market used to study how the
share of loss-averse trend-following traders affects crash frequency and
severity, and whether a price-based circuit breaker changes that effect.

**Status: Phase 3 of 6 (metrics, real data, calibration) complete.** See
`PROGRESS.md` for the current state. Loss-averse agents, the circuit
breaker, experiments and plots are not implemented yet.
This README is expanded in Phase 6.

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
| `agents.py` | Base agent and fundamentalist / trend-follower / noise / loss-averse agents | Phase 2 done, 4 |
| `market.py` | Simulation loop, fundamental value, days, circuit breaker | Phase 2 done, 4 |
| `metrics.py` | Returns, stylised-fact metrics, crashes, drawdown, real-data loader | Phase 3, done |
| `calibration.py` | Method of simulated moments: targets, grid, Nelder-Mead, report | Phase 3, done |
| `data/` | S&P 500 daily closes 1990-2025 and provenance | Phase 3, done |
| `results/` | Calibration tables, moment comparison, validation figure | Phase 3, grows |
| `experiments.py` | Parameter sweeps, seeds, statistics, CSV output | Phase 5 |
| `plots.py` | Figures from saved results | Phase 6 |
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
