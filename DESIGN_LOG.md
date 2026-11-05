# Design log

A dated, human-readable record of the material modelling and implementation
decisions in this project. Each entry states the decision, the alternatives
considered, why this one was chosen, whether it comes from a cited source, a
software convention, or a modelling assumption, and its consequences. Entries
marked **AWAITING DECISION** need Gerald's input before the phase in which
they become relevant.

Conventions used in the "basis" field:

* *software convention* - a standard engineering practice; does not change
  what the model means.
* *market-microstructure convention* - how real continuous double auctions
  behave; adopted because the model is meant to represent such a market.
* *modelling assumption* - a simplification whose choice could change
  results and must be defended in the methods section.
* *source* - follows from a cited reference (none are claimed in Phase 1).

---

## 2026-11-05 - Phase 1: order book and matching engine

### 1.1 Prices are integer ticks inside the book

* **Decision.** Every price in `orderbook.py` is an `int` number of ticks.
  The reported price is `price_ticks * tick_size`, with `tick_size` in
  `config.yaml` (`market_mechanics.tick_size`, default 0.01).
* **Alternatives.** Floating-point prices with a tolerance when comparing;
  `decimal.Decimal`.
* **Why.** Price-time priority depends on exact price equality (two orders at
  "the same price" must queue, not jump each other). Integers make equality
  and ordering exact and fast. Floats would need an epsilon in every
  comparison; Decimal is exact but slower and more verbose.
* **Basis.** Software convention; also how real exchanges store prices.
* **Consequences.** Agents (Phase 2) must round their desired price to a
  tick. That rounding rule is a Phase 2 decision and will be logged then.
  The mid-price may sit on a half-tick; it is returned as a float, which
  represents half-integers exactly.

### 1.2 Quantities are positive integers (shares)

* **Decision.** Order quantity, remaining quantity and trade quantity are
  positive `int`s. Zero or negative quantities are rejected with a
  `ValueError`.
* **Alternatives.** Real-valued quantities.
* **Why.** Integer shares avoid "dust" remainders from partial fills and make
  conservation checks (quantity = remaining + filled) exact.
* **Basis.** Software convention.
* **Consequences.** Agents' order-size rules must produce integers; an agent
  whose rule yields a size below one share submits nothing. (Phase 2.)

### 1.3 Matching rule and execution-price convention

* **Decision.** Continuous matching. An incoming order (the *aggressor*)
  trades against the opposite side starting from the best price, first-in-
  first-out within each price level, for as long as its limit allows. Each
  fill executes at the **resting order's price**. Matching happens
  immediately on submission; the book is therefore never crossed between
  submissions (checked by `check_invariants()` and by tests).
* **Alternatives.** (a) Execute at the aggressor's limit price. (b) Execute
  at the midpoint of the two limits. (c) Periodic batch auction instead of
  continuous matching.
* **Why.** Resting-price execution is how price-time-priority exchanges work
  and is the convention used in LOB simulation models such as Chiarella and
  Iori (2002) [verify exact wording before citing]. It gives price
  improvement to the aggressor and means a resting order never trades at a
  worse price than it asked for. Batch auctions are a different market
  design and outside the research question.
* **Basis.** Market-microstructure convention.
* **Consequences.** Trade prices are always prices of previously posted limit
  orders, so the transaction-price series is a sequence of limit prices.
  A limit order that crosses several levels produces several trades at
  different prices in one tick.

### 1.4 Time: an integer tick clock owned by the book

* **Decision.** The book holds `current_tick`. The simulation loop calls
  `advance_to(tick)` once per tick; submissions are stamped with the current
  tick and with a global arrival `sequence` number. Priority within a price
  level is by `sequence`, so arrival order is preserved even when many orders
  arrive at the same tick. The clock cannot move backwards.
* **Alternatives.** Passing a timestamp with every submission; using
  wall-clock or floating-point time.
* **Why.** One clock, advanced in one place, is easy to reason about and
  test. The sequence number removes any ambiguity about ties.
* **Basis.** Software convention.
* **Consequences.** What a tick *means* economically (how many ticks make a
  day, how many agents act per tick, in what order) is **not** decided in
  Phase 1. That is a Phase 2 decision that materially affects results and
  will be presented as options then.

### 1.5 Limit-order expiry boundary

* **Decision.** An order submitted at tick `t` with `lifetime_ticks = L`
  gets `expiry_tick = t + L`. It is eligible to trade at ticks
  `t, ..., t + L - 1` (exactly `L` ticks) and is removed with status
  `EXPIRED` when the clock is advanced to `t + L`, before anything is
  submitted at that tick. `lifetime_ticks = None` means good-till-cancelled.
  Expiry is tracked with a min-heap of `(expiry_tick, order_id)` with lazy
  deletion, so sweeping is cheap even with many resting orders.
* **Alternatives.** Expire at the *end* of tick `t + L` (so the order lives
  `L + 1` ticks); expire lazily only when an order is next touched during
  matching.
* **Why.** "Lives for exactly L ticks, removed at the start of tick t+L" is
  the simplest rule to state and test. Lazy-on-touch expiry would leave
  stale orders visible in depth and mid-price snapshots.
* **Basis.** Software convention; the lifetime *value* is a modelling
  parameter chosen in Phase 2 / calibration.
* **Consequences.** Orders expire before any new orders are placed in the
  same tick, so a mid-price recorded after expiry but before new
  submissions can be `None` if a side empties out. Phase 2 will document
  exactly when in the tick the mid-price is sampled.

### 1.6 Unfilled market-order remainder is discarded (immediate-or-cancel)

* **Decision.** A market order executes against whatever liquidity exists on
  the opposite side. Any unfilled remainder is discarded; the order's status
  becomes `KILLED` (with `filled_quantity` recording the partial fill). On an
  empty opposite side no trade occurs and nothing is added to the book.
* **Alternatives.** (a) Convert the remainder into a limit order at the last
  execution price. (b) Rest the remainder at the best available price on the
  agent's own side. (c) Reject the whole order unless it can be fully filled
  (fill-or-kill).
* **Why.** Immediate-or-cancel is the least assumption-laden: the book never
  manufactures a limit price the agent did not choose. Options (a) and (b)
  inject prices decided by the mechanism rather than by the agent, which
  would blur the line between agent behaviour and market design in the
  results. Option (c) would make large aggressive orders silently vanish
  during thin markets, exactly the moments the research question cares
  about.
* **Basis.** Modelling assumption (with market-microstructure precedent).
* **Consequences.** In a thin book, a large sell market order can empty the
  bid side and leave the mid-price undefined. This is realistic for a crash
  scenario but means agents in Phase 2 may need a rule for when no price is
  available. The spec lists this choice among the research-design
  safeguards. Approved by Gerald 2026-11-05 (see "Decisions approved").

### 1.7 Self-trade prevention

* **Decision.** By default (`allow_self_trade: false`) an incoming order is
  never matched against a resting order from the same `agent_id`. The
  resting order is cancelled (status `STP_CANCELLED`) and matching continues
  with the next order in the queue. The alternative behaviour is available
  via `allow_self_trade: true`.
* **Alternatives.** (a) Allow self-trades. (b) Skip the agent's own resting
  order without cancelling it. (c) Cancel the *incoming* order instead.
* **Why.** Self-trades would add volume and transactions that carry no
  transfer of risk between agents, which would contaminate volume and
  trade-count statistics. Option (b) is not safe: if the incoming order then
  rests, the book is crossed by the agent's own two orders. Cancelling the
  resting order (the exchange convention usually called "cancel resting")
  keeps the book uncrossed and is simple to explain. Cancelling the incoming
  order would make an agent that changed its mind unable to act.
* **Basis.** Modelling assumption with market-microstructure precedent.
* **Consequences.** How often this fires depends entirely on how agents
  manage their outstanding orders in Phase 2. If each agent cancels its own
  stale orders before submitting new ones (a common ABM convention), STP
  will rarely or never trigger. Trades therefore always have
  `buyer_agent_id != seller_agent_id` under the default.
  Approved by Gerald 2026-11-05 (see "Decisions approved").

### 1.8 Mid-price is undefined when either side is empty

* **Decision.** `mid_price_ticks()` returns `None` if either side of the book
  is empty. The book never substitutes the last trade price, the surviving
  side's best quote, or any other value.
* **Alternatives.** Fall back to last trade price; fall back to the
  one-sided best quote; carry the previous mid-price forward.
* **Why.** The specification requires missing prices to be handled
  explicitly, not silently filled. Deciding *how* to treat a tick with no
  mid-price in a price path or a return series is a Phase 2 / Phase 3
  decision that should be visible in the metrics code, not buried in the
  book.
* **Basis.** Project specification; software convention.
* **Consequences.** Downstream code must handle `None`. The book also exposes
  `last_trade_price_ticks` (last execution price, or `None` before any
  trade) so later phases can define a documented fallback if Gerald approves
  one.

### 1.9 Order lifecycle statuses

* **Decision.** `ACTIVE`, `FILLED`, `CANCELLED` (by the owner), `EXPIRED`
  (by the clock), `KILLED` (unfilled market remainder), `STP_CANCELLED`
  (self-trade prevention). Each order records `completed_tick`.
* **Why.** Distinguishing *why* an order left the book lets later analysis
  separate agent decisions from mechanism effects (for example, how much
  selling pressure was killed for lack of liquidity during a crash).
* **Basis.** Software convention.

### 1.10 Trade log contents

* **Decision.** Every execution is recorded as an immutable `Trade` with
  `trade_id`, `tick`, `price_ticks`, `quantity`, both order ids, both agent
  ids, and the aggressor side. `trades_to_dataframe()` adds the reported
  `price`. The log is kept in memory for the run.
* **Why.** This is the minimum needed to reconstruct the transaction-price
  series, per-agent fills (for position and entry-price accounting in
  Phase 2 and the loss-averse rule in Phase 4), and buy/sell-initiated volume.
* **Basis.** Project specification.
* **Consequences.** Memory grows linearly with trades. For 100 seeds x 12
  conditions this is fine if per-run logs are summarised and discarded;
  Phase 5 decides what is persisted.

### 1.11 Data structures (software only)

* **Decision.** Each side keeps a sorted Python list of price levels plus a
  `dict` from price to a FIFO `deque` of orders. Order lookup by id is a
  `dict`; per-agent active orders are indexed in a `dict` of sets.
* **Alternatives.** A heap per side; a balanced tree (`sortedcontainers`,
  not an approved dependency); a flat list scanned on every operation.
* **Why.** A simulated book has tens to low hundreds of price levels, so
  bisect on a list is fast and the code stays short and readable. No extra
  dependency is needed.
* **Basis.** Software convention. No effect on model meaning.

### 1.12 Input validation raises exceptions rather than rejecting silently

* **Decision.** Bad quantities, prices, lifetimes, sides, ticks and tick
  sizes raise `ValueError` / `TypeError`. A rejected order consumes no order
  id and leaves the book unchanged.
* **Why.** In this project an invalid order can only come from a bug in agent
  code; failing loudly is safer than a silent rejection that could hide a
  flaw in a decision rule.
* **Basis.** Software convention.

### Known limitations after Phase 1

* No agents, no simulation loop, no notion of a trading day yet.
* No per-tick recording of mid-price or depth; the book only answers
  queries. Recording is the Phase 2 loop's job.
* Only one market-order remainder policy (`cancel`) is implemented, though
  the config key is written so an alternative could be added if approved.
* Iceberg orders, order modification (replace-in-place without losing queue
  position), stop orders and hidden liquidity are deliberately out of scope.
* The randomised test checks structural invariants and quantity
  conservation but does not cross-check against an independent reference
  matcher.

### Decisions approved by Gerald on 2026-11-05 (Phase 1 defaults confirmed)

1. **Market-order remainder: discard (immediate-or-cancel).** Approved.
   Gerald's condition for Phase 2: noise traders should supply enough
   resting liquidity that the book rarely empties, so the "no mid-price"
   case stays rare. Whether that holds will be measured, not assumed
   (Phase 2 will report how often the mid-price is undefined).
2. **Self-trade handling: prevent, by cancelling the agent's own resting
   order.** Approved. Reason recorded: self-trades would inflate volume and
   distort the stylised-fact statistics.
3. **Execution price: the resting order's price.** Approved as the exchange
   convention and the easiest choice to defend.

The code already implemented these defaults; no code change was needed.
Sections 1.3, 1.6 and 1.7 remain the detailed record of alternatives.

Decisions deferred to Phase 2, where they become relevant: what one tick
represents and how many ticks form a day; agent activation order within a
tick; how agents round prices to ticks; when the mid-price is sampled; how
agents behave when no mid-price exists; default order lifetime.

### Phase 2 decisions approved by Gerald on 2026-11-05

1. **One tick = one agent arrival; 100 ticks per trading day.** Event-time
   clock in which each tick is a single decision, following the sequential
   arrival design of Chiarella and Iori (2002). 100 ticks keeps a day cheap
   to simulate, so long histories and 100+ seeds per configuration stay
   feasible, while giving enough intraday events for the circuit breaker's
   day-open reference. The value lives in config.yaml so it can be varied.
   Alternatives: all agents act each tick; calendar-time ticks with Poisson
   arrivals; more ticks per day.
2. **One agent per tick, uniform random selection.** Each agent is equally
   likely to act, so a strategy's share of the population equals its
   expected share of order flow. That makes the Phase 5 treatment variable
   (loss-averse share 0-50%) interpretable directly as a share of decisions.
   It also avoids the artefacts of a fixed activation order. Alternatives:
   all agents each tick in random order; strategy-specific arrival rates.
3. **No short-selling, no borrowing.** Agents trade only from the shares and
   cash they hold. This keeps wealth bounded and the model easy to defend.
   Known consequence, to be stated in the paper's limitations: in a
   downturn, selling pressure is capped by holdings, which may damp crash
   severity relative to a market with shorting. Candidate robustness check
   (Extensions, not built): a capped short position.
4. **No mid-price: use the last valid mid as reference.** Keeps agents
   acting when one side of the book is empty, which in turn lets the book
   refill. Close to the last-traded-price reference used in Chiarella and
   Iori (2002). Phase 2 still reports how often the mid-price is undefined;
   if that frequency is not small, this choice must be revisited.

