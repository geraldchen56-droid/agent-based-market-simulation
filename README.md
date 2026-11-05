# Agent-based market simulation

A Python simulation of a limit-order-book stock market used to study how the
share of loss-averse trend-following traders affects crash frequency and
severity, and whether a price-based circuit breaker changes that effect.

**Status: Phase 1 of 6 (order book and matching engine) complete.** See `PROGRESS.md` for the current state. Agents, the
simulation loop, metrics, experiments and plots are not implemented yet.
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

## Project layout (planned)

| File | Purpose | Status |
|------|---------|--------|
| `orderbook.py` | Order types, book sides, price-time matching, fills, cancellation, expiry, trade log | Phase 1, done |
| `agents.py` | Base agent and fundamentalist / trend-follower / noise / loss-averse agents | Phase 2, 4 |
| `market.py` | Simulation loop, fundamental value, days, circuit breaker | Phase 2, 4 |
| `metrics.py` | Returns, stylized-fact metrics, crashes, drawdown | Phase 3 |
| `experiments.py` | Parameter sweeps, seeds, statistics, CSV output | Phase 5 |
| `plots.py` | Figures from saved results | Phase 6 |
| `config.yaml` | All model and experiment parameters | grows each phase |
| `tests/` | Automated tests | grows each phase |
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
