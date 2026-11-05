# Progress

Read this file first in a new session. It says where the project stands,
what has been decided, and what comes next, so the whole repository does
not need to be re-read. Details of every decision are in `DESIGN_LOG.md`;
the full build specification is the project brief Gerald supplies.

## Phase status

| Phase | Content | Status |
|-------|---------|--------|
| 1 | Order book, matching engine, cancellation, expiry, trade log, tests | **Done** (2026-11-05, 76 tests pass) |
| 2 | Fundamental value, fundamentalist / trend-follower / noise agents, tick and day structure, simulation loop, sample price path | Next, awaiting Gerald's go-ahead |
| 3 | metrics.py, real-index CSV interface, calibration protocol | Not started |
| 4 | Loss-averse trend-followers, circuit breaker | Not started |
| 5 | Experiments, seeds, statistics, robustness | Not started |
| 6 | plots.py, full README, final documentation | Not started |

## Decisions already made (do not re-open without Gerald)

Approved by Gerald on 2026-11-05:

1. Unfilled market-order remainder is discarded (immediate-or-cancel).
   Phase 2 must give noise traders enough resting liquidity that the book
   rarely empties, and must report how often the mid-price is undefined.
2. Self-trades are prevented by cancelling the agent's own resting order
   (`allow_self_trade: false`).
3. Trades execute at the resting order's price.

Also fixed in Phase 1 (software conventions, see DESIGN_LOG 1.1 to 1.12):
integer tick prices, integer share quantities, book-owned integer clock
with `advance_to(tick)`, expiry at the start of tick `t + L`, mid-price is
`None` when a side is empty, invalid orders raise exceptions.

Approved by Gerald on 2026-11-05 for Phase 2 (details in DESIGN_LOG,
"Phase 2 decisions approved"):

4. One tick = one agent arrival; 100 ticks form a trading day.
5. Activation: exactly one agent per tick, drawn uniformly at random
   (with replacement) from the whole population.
6. No short-selling and no borrowing: an agent cannot sell more shares
   than it holds or buy more than its cash covers.
7. When the mid-price is undefined, an acting agent uses the last valid
   mid-price as its reference price.

## Open decisions for Phase 2 (to be presented as options before coding)

* How agents round a desired price to an integer tick.
* When in the tick the mid-price is sampled, and what the daily close is.
* Default limit-order lifetime; whether agents cancel stale orders before
  submitting new ones.
* How positions and entry prices are tracked (needed by Phase 4).
* Initial cash and share endowments (now binding, given decision 6), and
  whether resting orders reserve cash/shares when placed.

## Working rules carried forward

* Do not commit unless Gerald asks. Commits are authored
  `Gerald Chen <geraldchen55@gmail.com>` with no co-author or session
  trailers, using a per-command override, never global Git config.
* Push to `main`.
* Complete one phase, run tests, show real output, update DESIGN_LOG.md
  and this file, then stop for approval.
* Only NumPy, pandas, SciPy, Matplotlib, PyYAML and pytest may be used.

## How to run

```bash
pip install -r requirements.txt
python -m pytest
```
