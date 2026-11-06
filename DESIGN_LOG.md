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

---

## 2026-11-05 - Phase 2: fundamental value, agents and simulation loop

Files: `config.py`, `agents.py`, `market.py`, `config.yaml` (blocks `time`,
`fundamental`, `agents`), `tests/test_agents.py`, `tests/test_market.py`,
sample figure `output/price_path_seed0.png`. All eight decisions that Phase 1
deferred were put to Gerald as options with trade-offs and approved on
2026-11-05; each is recorded below with the alternatives he was shown.

### 2.1 One tick is one agent arrival; 100 ticks make a day

* **Decision.** Each tick exactly one agent, drawn uniformly at random with
  replacement, is activated. A trading day is `time.ticks_per_day = 100`
  consecutive ticks; day `d` is ticks `[100 d, 100 d + 99]`.
* **Alternatives.** 500 ticks per day (finer intraday resolution, 5x slower
  runs); synchronous rounds in which every agent acts each tick, 20 rounds
  per day (Lux and Marchesi 1999, Brock and Hommes 1998 style).
* **Why.** Sequential random arrivals are how a continuous double auction
  actually receives orders and are the standard event-driven design for
  order-book ABMs (Chiarella and Iori 2002). Synchronous rounds would make
  all trend-followers react to the same signal at the same instant and
  exaggerate herding. 100 ticks per day keeps a 500-day run at about one
  second, which matters for the 100-seed sweeps in Phase 5.
* **Basis.** Source (Chiarella and Iori 2002) for the arrival structure;
  modelling assumption for the day length.
* **Consequences.** With N agents, an agent is activated on average every
  N ticks, i.e. N/100 days. The number of resting orders is bounded by the
  number of ticks in an order's lifetime (see 2.7), which is what limits
  book depth.

### 2.2 Activation: one uniformly random agent per tick

* **Decision.** `rng.integers(n_agents)` each tick; no activation-rate
  parameter and no fixed order.
* **Alternatives.** All agents each tick in shuffled order; each agent
  active with probability p per tick.
* **Why.** Fewest parameters; no first-mover artefact; equivalent to the
  Poisson arrival assumption of Chiarella and Iori (2002).
* **Basis.** Source / modelling assumption.

### 2.3 Fundamental value: Gaussian random walk in logs, updated every tick

* **Decision.** `log f_{t+1} = log f_t + (sigma_f / sqrt(T)) * z_t`,
  `z_t ~ N(0, 1)`, with `sigma_f = fundamental.daily_volatility` and `T`
  ticks per day, so the log fundamental has daily variance `sigma_f^2`.
  `f_0 = fundamental.initial_value`.
* **Alternatives.** Constant fundamental (Chiarella and Iori 2002); a jump
  once per day; an arithmetic (non-log) walk.
* **Why.** The specification asks for a Gaussian random walk. Logs keep the
  fundamental positive and make `log(f/p)` the natural mispricing
  variable. Updating per tick rather than per day avoids an artificial
  discontinuity at the day boundary that the circuit breaker (Phase 4,
  keyed to the day open) could otherwise interact with.
* **Basis.** Project specification; modelling assumption for the per-tick
  update. `daily_volatility = 0.01` is a placeholder for Phase 3.

### 2.4 Common decision template (Chiarella and Iori 2002)

* **Decision.** Every agent forms an expected log return `r_hat`, an
  expected price `p_hat = p_ref * exp(r_hat)`, draws `k ~ U(0, k_max)` and
  submits one limit order: buy at `p_hat (1 - k)` if `r_hat > 0`, sell at
  `p_hat (1 + k)` if `r_hat < 0`, nothing if `r_hat = 0`. If the limit
  crosses the opposite best quote the order trades immediately (the book
  handles this), otherwise it rests. Market orders are not used by agents.
* **Alternatives.** Separate market-order and limit-order agents (e.g.
  pure liquidity providers vs takers); demand functions that choose a
  quantity proportional to `r_hat` (Brock and Hommes 1998).
* **Why.** One rule for all types means the only thing that differs across
  types is the signal, so any difference in outcomes is attributable to the
  signal and not to a different order-placement mechanism. The shading
  `k` is what produces both liquidity (small `r_hat` relative to `k` gives
  a resting order) and price impact (large `r_hat` gives a marketable
  order), as in Chiarella and Iori (2002).
* **Basis.** Source. `k_max` per type is a modelling assumption
  (noise traders 0.03, others 0.01; see 2.9).

### 2.5 Signals

* **Fundamentalist.** `r_hat = g_f * log(f / p_ref)`, `g_f =
  agents.fundamentalist.reversion_gain` (default 0.1). Expects a fraction
  `g_f` of the mispricing to close.
* **Trend-follower.** `r_hat = g_c * log(p_ref / MA_L)`, where `MA_L` is
  the simple moving average of the last `L = window_ticks` reference prices
  (default 100 ticks, one day), `g_c = trend_gain` (default 0.5). Positive
  when price is above its average: momentum. With fewer than one
  observation in the window the signal is zero and the agent does nothing.
  The average is taken before the current tick's action, so the agent uses
  only information already in the market.
* **Noise trader.** `r_hat ~ N(0, sigma_n)`, `sigma_n = return_std`
  (default 0.01). Independent of all state.
* **Alternatives.** Trend signal as the average past return over L ticks
  (Chiarella and Iori 2002) rather than price-minus-moving-average; the
  two are equivalent up to scaling for a linear trend and the moving
  average form is what the specification asks for. Noise could enter as a
  term added to every agent's expectation rather than as a separate type;
  separate types are needed because the share of each type is the
  experimental variable.
* **Basis.** Source for the forms; the gains are placeholders until
  Phase 3 calibration (Cont 2001 stylised facts).

### 2.6 Reference price: last defined mid-price

* **Decision.** `p_ref` is the most recent defined mid-price in price units,
  or `f_0` before any mid-price has existed. It is updated after each tick.
  When a side of the book is empty the mid is `NaN` in the record but
  agents still act on `p_ref`, which refills the empty side.
* **Alternatives.** Skip the tick when there is no mid (nobody refills an
  empty book); use the fundamental as reference (pulls the price towards
  the fundamental exactly when the market is stressed, masking crashes);
  use the last trade price (bid-ask bounce).
* **Why.** Keeps agents acting on market information; the undefined-mid
  state is self-correcting and its frequency is measured
  (`summary["undefined_mid_fraction"]`, `days["undefined_mid_ticks"]`).
* **Basis.** Modelling assumption, approved by Gerald.

### 2.7 Order lifetime one day; an agent cancels before re-submitting

* **Decision.** `lifetime_ticks = order_lifetime_days * ticks_per_day` (100).
  On activation an agent first cancels any order it still has resting, so
  it holds at most one order at a time.
* **Alternatives.** No cancellation (several resting orders per agent,
  stale quotes linger, as in Chiarella and Iori 2002 where orders only
  expire); longer lifetime (5 days).
* **Why.** An agent's quote then always reflects its current view, which
  is the cleanest interpretation and what Phase 4's loss-averse agents
  need. It also makes the budget constraint (2.8) provably sufficient.
* **Basis.** Modelling assumption, approved by Gerald.
* **Consequences.** At most 100 orders can be resting at once (one new
  order per tick, each living 100 ticks), so depth is bounded; the
  population size and the noise traders' shading set how close the book
  gets to that bound (2.9).

### 2.8 No short-selling, no borrowing; constraint checked at submission

* **Decision.** Every agent starts with `initial_cash` (10 000) and
  `initial_shares` (100). A sell order is capped at shares held and a buy
  at `floor(cash / limit_price)`, with `order_size` (10) as the normal
  quantity. An order that would be zero is not submitted.
* **Alternatives.** No wealth constraint (Chiarella and Iori 2002);
  bounded inventory allowing short positions.
* **Why.** Positions and wealth stay bounded, which keeps the crash
  statistics of Phase 3 and 5 interpretable, and the average-cost reference
  point (2.10) is always defined for a long-only holder. The constraint is
  sufficient, not only necessary: since each agent has at most one order
  on the book (2.7) and the book never fills a limit order at a worse price
  than its limit (Phase 1, trades at the resting price), cash or shares
  reserved at submission are always available at execution. A violation
  raises `RuntimeError` in `Agent.on_fill`, which the tests exercise.
* **Basis.** Modelling assumption, approved by Gerald.

### 2.9 Population and liquidity: measured, not assumed

* **Decision.** Defaults 50 fundamentalists, 50 trend-followers, 100 noise
  traders; noise traders shade with `k_max = 0.03` (others 0.01); trend
  gain 0.5.
* **How chosen.** A scan over population sizes, shading and gains (seed 0,
  200 days) measured the share of ticks with no mid-price. With 30/30/40
  agents, `k_max = 0.02` and trend gain 1.0 it was 13%, with a whole side
  of the book emptying when trend-followers all crossed the spread in the
  same direction. The approved defaults give 0.05% (seed 0, 500 days) and
  0.04% to 0.54% over seeds 0 to 4, no day without a close, mean resting
  depth about 280 shares per side and about 15 trades a day.
* **Why these levers.** More agents raise the number of resting orders
  towards the lifetime bound of 2.7 at no cost in run time (cost is per
  tick, not per agent); wider noise shading makes noise traders rest more
  often, which is their intended role; the lower trend gain stops a 1%
  deviation from the moving average turning every trend-follower into an
  aggressor at once.
* **Basis.** Modelling assumption, chosen to satisfy Gerald's condition
  from Phase 1. The test `test_baseline_book_rarely_empties` fails if the
  share rises above 2%. All values remain placeholders for Phase 3.

### 2.10 Position accounting: average cost of the current holding

* **Decision.** `avg_cost` is the volume-weighted average purchase price of
  shares currently held, updated on every buy, unchanged on a sell, reset to
  `None` when the holding reaches zero. Endowed shares carry zero cost
  basis.
* **Alternatives.** Last purchase price; FIFO lots.
* **Why.** Standard reference point in prospect-theory trading models
  (Kahneman and Tversky 1979 define gains and losses against a reference
  point; the purchase price is the usual choice) and simple to explain.
  Phase 4 reads it. The zero-cost endowment is a known simplification: the
  initial 100 shares are treated as "house money"; Phase 4 may instead
  initialise `avg_cost` to `f_0` and that choice is logged as open.
* **Basis.** Source for the reference point; modelling assumption for the
  endowment.

### 2.11 Rounding to the nearest tick

* **Decision.** `price_ticks = max(1, round(price / tick_size))`.
* **Alternatives.** Round in the agent's favour (buys down, sells up).
* **Why.** Unbiased; buy and sell orders with the same target land on the
  same tick. Approved by Gerald.
* **Basis.** Software convention.

### 2.12 Mid-price sampled every tick; close is the last defined mid

* **Decision.** The mid is recorded after each tick's action (`NaN` if
  undefined). Daily open / high / low / close are the first / max / min /
  last defined mid of the day; a day with no defined mid has `NaN` close
  and is counted in `summary["days_without_close"]`. Daily returns (Phase 3)
  are log changes in closes.
* **Alternatives.** Close as the last trade price (undefined on tradeless
  days, bid-ask bounce); end-of-day sampling only (no intraday series, but
  the Phase 4 circuit breaker needs one).
* **Basis.** Market-microstructure convention, approved by Gerald.

### 2.13 Order of events within a tick (software)

1. `book.advance_to(t)` removes orders expiring at `t`.
2. The fundamental takes its random-walk step (not at `t = 0`).
3. One agent is drawn; it cancels its resting order.
4. It receives a `MarketView` (reference price, fundamental, moving
   average) and may submit one limit order.
5. Fills are credited to both counterparties (`Agent.on_fill`).
6. Mid, best quotes, depth, trades and volume are recorded; `p_ref` and the
   moving-average window are updated.

Everything random is drawn from one `numpy.random.default_rng(seed)`, so a
run is fully determined by `(config, seed)`; tests check this.

### Observations on the sample path (seed 0, 500 days)

Daily log-return standard deviation about 1% (seeds 0 to 4: 0.85% to
1.36%), excess kurtosis 3 to 10, first-order autocorrelation of absolute
returns 0.09 to 0.18 (volatility clustering present), but first-order
autocorrelation of raw returns about +0.34, which is far above the near-zero
value in real daily data (Cont 2001). The momentum rule with a one-day
window is the obvious cause. This is a Phase 3 calibration item (candidates:
lower trend gain, longer window, larger noise share), not a Phase 2 bug.

### Known limitations after Phase 2

* No burn-in: the book starts empty and the first few ticks have no mid.
  Phase 3 should discard an initial window before computing statistics.
* Agents never use market orders; all aggression comes from crossing
  limit orders.
* Order size is fixed (10 shares, capped by budget); no size heterogeneity.
* Trend-followers share one window length; Chiarella and Iori (2002) draw
  heterogeneous horizons. Listed as an extension.

---

### Phase 3 decisions approved by Gerald on 2026-11-05

Presented as options after Phase 2 and fixed by Gerald before any Phase 3
code was written. Each is implemented and detailed in sections 3.1 to 3.10.

0. **Fix first: per-agent momentum windows.** Replace the single one-day
   trend window with per-agent horizons `L_i ~ U{1, ..., L_max}` days
   drawn once at initialisation; `L_max` starts at 20 and is a calibration
   parameter. Rerun the five-seed table and check `|lag-1 return AC| < 0.05`
   and undefined mid `< 2%` before calibrating.
1. **Run length and burn-in.** 2,100 days per run; discard the first 100,
   analyse the remaining 2,000 (about eight trading years). Appendix check
   with burn-ins of 50 and 250.
2. **Crash definition.** Primary: peak-to-trough drawdown of at least 15%
   within any 20-trading-day window; robustness at 10% and 20%; overlapping
   episodes count once; maximum drawdown over the full 2,000 analysed days.
3. **Real data.** S&P 500 daily, 1 Jan 1990 to 31 Dec 2025, columns `Date`
   and `Adj Close`, log returns; US data only.
4. **Calibration.** Method of simulated moments, identity-weighted objective
   on standardised moment gaps; coarse grid then Nelder-Mead from the best
   grid point; each evaluation averages 20 seeds with common random
   numbers. Targets: daily volatility, excess kurtosis, lag-1 return
   autocorrelation, `|r|` autocorrelation at lags 1, 5, 10, 20. Free
   parameters: `g_f`, `g_c`, `sigma_n`, `L_max`; everything else fixed at
   the baseline (50 / 50 / 100, `k_max = 0.03`). Held out: Hill tail index
   (top 5% of `|r|`) and `|r|` autocorrelation decay to lag 50.
5. **Cost basis.** Endowed shares get the initial fundamental `f_0`.
6. **Headline experiment (Phase 4).** How does the share of trend-followers
   affect crash frequency and severity? 200 agents, fundamentalist to
   noise ratio 1:2, trend-follower share 0% to 40% in 5% steps, 50 seeds
   per step, calibrated parameters. Outcomes: crashes per 1,000 days, mean
   and maximum drawdown, excess kurtosis, volatility clustering.

---

## 2026-11-05 - Phase 3: metrics, real data and calibration

Files: `metrics.py`, `calibration.py`, `data/sp500_daily.csv`,
`data/README.md`, `config.yaml` (blocks `analysis`, `calibration`; new keys
`agents.trend_follower.max_window_days`, `agents.endowment_cost_basis`),
`agents.py` and `market.py` (per-agent windows, cost basis), `results/`
(all tables named below), `tests/test_metrics.py`,
`tests/test_calibration.py`.

### 3.1 Per-agent trend-follower horizons

* **Decision.** Each trend-follower `i` draws `L_i ~ U{1, ..., L_max}` days
  once at the start of a run from the run's seeded generator and uses the
  simple moving average of the last `L_i * ticks_per_day` reference prices
  (all of them while fewer exist). `L_max` is `agents.trend_follower.
  max_window_days`. The market keeps a prefix sum of reference prices so
  any window costs O(1) per activation; a window of 1 day reproduces the
  Phase 2 rule exactly.
* **Alternatives.** One shared window (Phase 2); horizons drawn from a
  continuous or log-uniform distribution; horizons re-drawn each day.
* **Why.** Chiarella and Iori (2002) draw each chartist's horizon uniformly
  from `{1, ..., L_max}`; a discrete uniform in days is the natural unit
  here because the moving average is over ticks within days. Drawing once
  keeps an agent's type stable, which Phase 4's treatment (share of
  trend-followers) needs. Approved by Gerald as the "fix first" item.
* **Basis.** Source (Chiarella and Iori 2002).
* **Finding.** The fix did *not* remove the positive lag-1 autocorrelation
  of daily returns: the five-seed table at the Phase 2 placeholders with
  `L_max = 20` gives `ac_r_1 = +0.41` (`results/five_seed_window_fix.csv`),
  against `+0.35` with the one-day window. The diagnostic in
  `results/ac1_diagnostic.csv` (three seeds, 600 analysed days each)
  locates the cause: with *no* trend-followers at all (`g_c = 0`) the
  autocorrelation is still `+0.38`, and it falls monotonically as the
  fundamentalists' gain rises (`+0.24` at `g_f = 0.5`, `+0.15` at 1,
  `+0.07` at 2, `-0.04` at 5) or as the fundamental's volatility falls
  (`+0.11` at half the baseline volatility, `-0.46` at zero, where only
  bid-ask bounce and mean reversion remain). The mechanism is slow price
  discovery: a fundamental shock is impounded over several days because
  each fundamentalist order moves the price only a fraction `g_f` of the
  gap, and the book is full of noise-trader quotes anchored on the stale
  reference price that must be traded through first. The Phase 2 diagnosis
  (the one-day window) was therefore wrong as the *main* cause, although
  heterogeneous horizons remain the right specification. Consequence: the
  pre-calibration gate `|ac_r_1| < 0.05` is not met by the fix alone; it
  is left to the calibration, which targets that moment and has `g_f`
  free. The undefined-mid gate (`0.6%` of ticks) is met.

### 3.2 Cost basis of the endowment

* **Decision.** Endowed shares carry `avg_cost = f_0` (config
  `agents.endowment_cost_basis: fundamental`; `zero` restores Phase 2).
  Later purchases average into it as before.
* **Why.** Phase 4's loss-averse agents evaluate gains and losses against
  their purchase price (Kahneman and Tversky 1979); endowed shares valued
  at zero would put every holder deep in the gain region from day one and
  mute loss aversion for a long burn-in. `f_0` is the price at which the
  market opens, so it is the natural "price paid". Approved by Gerald.
* **Basis.** Modelling assumption.

### 3.3 Returns, run length and burn-in

* **Decision.** Daily log returns of closes, `r_t = log(P_t / P_{t-1})`. A
  run is 2,100 days; the first 100 are discarded and 2,000 analysed
  (`analysis.n_days`, `analysis.burn_in_days`). Days without a defined
  close (none occur at the baseline) are forward-filled.
* **Alternatives.** Simple returns; longer or shorter burn-in; burn-in
  inside `market.py` (listed as an extension).
* **Why.** 2,000 days is about eight trading years: long enough for a
  kurtosis and a crash count per run to be meaningful, short enough for 50
  seeds per configuration. 100 days is well past the point where the book
  has filled and every trend-follower's longest window (`L_max` days) is
  complete. The appendix check (`results/burn_in_check.csv`) reports the
  key moments for burn-ins of 50, 100 and 250 days on the same runs.
* **Basis.** Modelling assumption, approved by Gerald.

### 3.4 Stylised-fact statistics

* **Decision.** Volatility: sample standard deviation of `r`. Excess
  kurtosis: unbiased fourth standardised moment minus 3 (SciPy). Return
  autocorrelation at lag 1 and absolute-return autocorrelation at lags 1 to
  50, with the standard full-sample estimator `sum (x_t - m)(x_{t+k} - m) /
  sum (x_t - m)^2`. Hill tail index on the largest 5% of `|r|`:
  `alpha = k / sum_{i<=k} log(x_(i) / x_(k+1))`.
* **Why.** These are the facts Cont (2001) lists as universal: absence of
  linear autocorrelation, heavy tails (tail index around 3), volatility
  clustering with slow decay. Lux and Marchesi (1999) use the same set to
  judge their model. The Hill estimator and lags beyond 20 are held out of
  the calibration so that the paper can report an out-of-sample check.
* **Basis.** Source (Cont 2001).

### 3.5 Crash definition and drawdowns

* **Decision.** For every window of 20 trading days, the largest fall from
  the window's running peak is computed; a window qualifies if that fall is
  at least 15%. Qualifying window starts fewer than 20 days apart overlap
  and are merged into one episode, whose severity is the largest
  within-window fall among its windows. Reported: number of crashes,
  crashes per 1,000 days, mean and worst episode drawdown; the same at 10%
  and 20% thresholds. Maximum drawdown is the largest fall from the running
  peak over all 2,000 analysed days, whatever its duration.
* **Alternatives.** A single-day return below a threshold (misses
  multi-day falls); a fall below a long moving average; fixed calendar
  blocks (would split one fall across two blocks).
* **Why.** Peak-to-trough within a fixed horizon is what a reader means by
  a crash, the horizon separates it from a slow bear market (which max
  drawdown captures instead), and merging prevents one event being counted
  on each of the days it spans. On the S&P 500 sample the definition finds
  7 crashes in 36 years (September 2001, July 2002, October 2008, March
  2009, August 2011, December 2018, March 2020), 0.77 per 1,000 days, with
  maximum drawdown 56.8% (October 2007 to March 2009). At 10% it finds 23
  (adding, among others, August 1990, October 1997, August 1998, April
  2000, May 2010, August 2015, June and September 2022, April 2025); at
  20% only October 2008, March 2009 and March 2020. These are the events
  a reader would list. Approved by Gerald.
* **Basis.** Modelling assumption.

### 3.6 Real data

* **Decision.** S&P 500 daily closes, 2 January 1990 to 31 December 2025
  (9,067 days), stored in `data/sp500_daily.csv` with columns `Date` and
  `Adj Close` (for the price index the adjusted close equals the close).
  Provenance and the cross-checks against two independent copies are in
  `data/README.md`. `metrics.load_index_csv` validates the file (sorted,
  no duplicate dates, positive prices) and adds log returns.
* **Why.** Gerald's specification. The moments over this sample are:
  volatility 1.14% per day, excess kurtosis 10.9, lag-1 autocorrelation
  -0.08, `|r|` autocorrelation 0.28 / 0.33 / 0.28 / 0.22 at lags 1 / 5 /
  10 / 20, Hill tail index 2.92 (`results/real_moments.csv`).
* **Basis.** Data.

### 3.7 Calibration objective

* **Decision.** Method of simulated moments: `J(theta) = sum_m ((m_sim -
  m_real) / se_m)^2`, with `m_sim` the mean over 20 seeds (seeds 0 to 19
  for every `theta`, so differences between candidates are not swamped by
  simulation noise) of the seven target moments, and `se_m` the standard
  error of the real moment from a moving-block bootstrap of the real
  returns (block length 50 days, 500 replications, Künsch 1989). The
  standard errors are: volatility 0.0007, kurtosis 2.7, `ac_r_1` 0.026,
  `ac_abs` 0.045 / 0.046 / 0.033 / 0.028.
* **Penalty.** `1000 * ((u - 0.02) / 0.02)^2` is added when the mean
  undefined-mid fraction `u` exceeds 2%, Gerald's liquidity condition from
  Phase 1. Without it the probe runs showed the optimiser rewarded
  parameter sets with aggressive trend-followers that empty one side of
  the book for over half the day (`results/ac1_diagnostic.csv`, last row:
  52% undefined). This is a feasibility constraint, not a target.
* **Alternatives.** Optimal weighting by the inverse bootstrap covariance
  (Duffie and Singleton 1993) rewards the fit of moments measured most
  precisely and is harder to explain; scaling gaps by the moment's own
  size fails for the near-zero autocorrelation; equal raw weights would
  let kurtosis (order 10) dominate the autocorrelations (order 0.1).
* **Why.** Dividing by the bootstrap standard error puts every gap in the
  same units ("how many standard errors away"), which is what an
  identity-weighted objective on standardised gaps means; the diagonal
  weighting was Gerald's choice.
* **Basis.** Source for the method (Duffie and Singleton 1993; Franke and
  Westerhoff 2012 apply it to a Lux-Marchesi-type model); modelling
  assumption for the diagonal weighting and penalty.

### 3.8 Search: grid then Nelder-Mead

* **Decision.** Grid over `g_f in {0.1, 0.5, 2}`, `g_c in {0.05, 0.2, 0.5}`,
  `sigma_n in {0.005, 0.01, 0.02}`, `L_max in {5, 20, 40}` (81 points, 20
  seeds of 2,100 days each). Nelder-Mead (SciPy) from the best grid point,
  in coordinates `(log g_f, log g_c, log sigma_n, L_max)` with initial
  steps `(0.5, 0.5, 0.3, 5)`, at most 80 evaluations, `L_max` rounded to an
  integer inside the objective. The best point along the whole trace is
  taken, not the simplex centroid.
* **Why.** The objective has no gradient and is piecewise constant in
  `L_max`; the grid guards against the simplex starting in the wrong
  basin. Log coordinates keep the scales positive and make a step mean a
  proportional change. Approved by Gerald.
* **Basis.** Software convention.

### 3.8a Resuming an interrupted Nelder-Mead run (software)

* **Decision.** `calibration.py --stage refine --resume` reuses every
  evaluation already logged in `results/calibration_nelder_mead.csv`: a
  parameter set found there (matched to 12 significant figures) is not
  simulated again and its logged row is returned.
* **Why.** One evaluation (20 seeds of 2,100 days) takes about four minutes
  on a two-core machine, so the 80-evaluation search does not fit in one
  sitting. Every run is seeded and Nelder-Mead is deterministic, so a
  restarted search retraces the same simplex steps from the cache and then
  continues; the result is identical to an uninterrupted run. Checked by
  `test_cached_evaluation_equals_fresh_and_skips_simulation`, and in
  practice the first resumed evaluation reproduced the grid value
  `J = 344.2` exactly.
* **Basis.** Software convention; does not change the estimator.

### 3.9 Reporting

`calibration.py --stage report` runs the calibrated baseline for the 20
calibration seeds and writes: `results/baseline_moments_by_seed.csv`,
`results/moments_comparison.csv` (real, standard error, simulated mean and
spread, standardised gap, for target, validation and descriptive crash
statistics), `results/burn_in_check.csv`, `results/validation_abs_acf.csv`
and the figure `results/validation_abs_acf.png` (absolute-return
autocorrelation to lag 50, real versus model). `metrics.py` is also a
command-line tool for per-seed tables.

### 3.10 Calibration result and what it says about the model

* **Result.** `g_f = 2.095`, `g_c = 0.118`, `sigma_n = 0.00633`, `L_max =
  45` (`results/calibration_result.json`). Grid best `J = 344`; Nelder-Mead
  `J = 287` after the 80-evaluation cap, with the last ten evaluations
  within 4% of the best. The grid value of the same starting point was 339
  because `exp(log x)` differs from `x` in the last bit and the simulation
  is chaotic in that bit; the difference (1.5%) is the scale of evaluation
  noise even under common random numbers.
* **Fit.** See the table in `PROGRESS.md` and
  `results/moments_comparison.csv`. Volatility (+2.9 se), kurtosis (-0.9
  se), lag-1 absolute-return autocorrelation (+0.2 se) and the held-out
  Hill index (-0.9 se) are matched. Not matched: `ac_r_1 = +0.32` versus
  -0.08 (gap 15 se; this single moment is 78% of the objective), and the
  slow decay of volatility clustering (model autocorrelation of `|r|` is
  0.15 / 0.13 / 0.08 at lags 5 / 10 / 20 against 0.33 / 0.28 / 0.22, and
  zero by lag 50 against 0.14; `results/validation_abs_acf.png`).
* **Interpretation.** The optimiser pushed `g_f` to 2 (fundamentalists
  jump almost to the fundamental in one order), which is the only free
  lever on `ac_r_1`, and lengthened `L_max` to 45 days, which is the lever
  on clustering at long lags: a trend-follower with a 45-day window keeps
  reacting to a shock for 45 days. The two pull against each other
  (longer windows raise `ac_r_1`), and the compromise leaves both short.
  Lux and Marchesi (1999) obtain long-memory clustering from switching
  between strategies, which this model does not have; Chiarella and Iori
  (2002) report positive return autocorrelation at short horizons with
  only chartists and fundamentalists, so the residual is a known property
  of this family rather than a bug.
* **Crash statistics (descriptive).** 3.6 crashes per 1,000 days at the
  15% threshold (S&P 500: 0.77), 7.4 at 10% (2.5), 2.1 at 20% (0.33); mean
  crash severity 24% (22%), worst 35% (30%), maximum drawdown 50% (57%).
  The model crashes roughly five times too often with realistic severity,
  a consequence of a daily volatility 18% above the S&P 500's and of thin
  depth (about 300 shares a side) relative to order flow.
* **Burn-in.** `results/burn_in_check.csv`: burn-ins of 50, 100 and 250
  days change no target moment by more than 0.01 (autocorrelations), 0.2
  (kurtosis) or 0.0002 (volatility).
* **Consequence for Phase 4.** The headline experiment compares
  configurations within the model, so the unmatched moments bias the
  level of crash frequency, not necessarily the treatment effect. The
  open options (accept and state; add `fundamental.daily_volatility` as a
  fifth free parameter) are listed in `PROGRESS.md` for Gerald.

---

## 2026-11-05 - Phase 3b: order-book fix and recalibration

Phase 3 left the lag-1 autocorrelation of daily returns at `+0.32`
against `-0.08` in the S&P 500, and the diagnostic in 3.1 showed the
cause was slow price discovery rather than the momentum traders. Phase 3b
fixes the mechanism in the book and recalibrates the same four parameters
under the same protocol (DESIGN_LOG "Phase 3 decisions"), with the
undefined-mid penalty kept.

### 3b.1 Noise-trader quotes expire after half a trading day

* **Decision.** A limit order submitted by a noise trader lives
  `agents.noise_trader.order_lifetime_ticks = 50` ticks (half a day of
  100 arrivals) instead of the market-wide `order_lifetime_days = 1`
  (100 ticks). Fundamentalists and trend-followers keep the one-day
  lifetime. The value is fixed, not calibrated.
* **Alternatives.** (a) Re-centre resting noise-trader quotes on the
  current reference price at the start of every day, keeping their offset
  and remaining life. (b) A shorter lifetime for every agent type. (c) A
  fifth free parameter.
* **Why a lifetime rather than re-centring.** In Chiarella and Iori (2002)
  and the order-book models built on it (Chiarella, Iori and Perello 2009)
  an unexecuted order is removed from the book after a fixed number of
  time steps `tau`; nothing in that family reprices a resting order, and a
  repriced quote would no longer be the quote the agent chose. A finite
  lifetime is therefore the faithful device, and it was already in the
  model (DESIGN_LOG 1.5, 2.7); Phase 3b only shortens it for the type
  whose quotes carry no information about value. Re-centring was also
  tried as the fallback the protocol allows (Gate A) and does nothing to
  the autocorrelation (see the table), because the stale quotes that slow
  discovery are those placed *within* the day, not those carried across
  days.
* **Why half a day.** The closing price is the mid-price at the last tick
  of the day. With a one-day lifetime the book at the close still holds
  noise quotes placed at any point in the previous 100 arrivals, anchored
  on reference prices up to a day old; a fundamental shock during the day
  moves the aggressive side of the book but the far side only decays as
  those quotes expire, so the close impounds the shock with a lag and the
  next day's return continues it. With a half-day lifetime every noise
  quote alive at the close was placed after the day's midpoint, so the
  closing mid is formed by quotes that have seen the day's information.
  Half a day is the longest lifetime with that property, which is why it
  is chosen rather than a shorter one: shorter lifetimes thin the book
  (mean depth falls from 343 shares with `tau = 100` to 160 with `tau = 25`
  and 96 with `tau = 10`), the undefined-mid share rises past the 2%
  limit at `tau = 10`, and the autocorrelation turns negative (bid-ask
  bounce). The dependence on `tau` is monotone, so the choice is a
  structural one, made once, and the moment is then calibrated with the
  four approved free parameters.
* **Gate A** (protocol: no trend-followers, `g_c = 0`, five seeds, 2,100
  days, 100 burn-in, all other parameters at the Phase 3 values;
  `results/gate_a_noise_lifetime.csv`):

  | Noise-quote rule | `ac_r_1` | undefined mid | mean depth (shares) |
  |---|---|---|---|
  | lifetime 100 ticks (Phase 3) | +0.103 | 0.04% | 343 |
  | lifetime 50 ticks (**chosen**) | **+0.014** | **0.12%** | 234 |
  | lifetime 25 ticks | -0.043 | 0.98% | 160 |
  | lifetime 20 ticks | -0.082 | 1.7% | 142 |
  | lifetime 10 ticks | -0.153 | 13.6% | 96 |
  | lifetime 5 ticks | -0.018 | 51% | 31 |
  | re-centre daily, lifetime 100 | +0.106 | 0.04% | 344 |

  Gate A (`|ac_r_1| < 0.05`, undefined mid `< 2%`) passes with the chosen
  value. (The `+0.38` quoted in 3.1 was measured at the Phase 2
  placeholder gains; at the calibrated `g_f = 2.09` the no-trend-follower
  autocorrelation under the old rule is `+0.10`.)
* **Basis.** Source for the device (Chiarella and Iori 2002: fixed order
  lifetime); modelling assumption for the value (half a day, structural
  argument above).
* **Consequences.** Depth per side falls by about a third, so the model's
  market is thinner; the calibration below absorbs this through
  `sigma_n` and the gains. Trend-follower and fundamentalist quotes still
  live a day, so their information stays on the book as before.
* **Software.** `Market.lifetime_for(agent)` chooses the lifetime by agent
  type; the key is optional and validated as a positive integer; four
  tests cover expiry timing, the default and the baseline value.

### 3b.2 Real-data file and loader

* `data/*.csv` is not tracked (the S&P 500 file came from a public mirror
  and Gerald will replace it with his own Yahoo Finance `^GSPC` download).
  The loader now accepts both the flat `Date, Adj Close` layout and the
  current Yahoo export (first column `Price`, two extra header rows,
  `Close` used when `Adj Close` is absent), and the tests that need the
  file skip when it is missing instead of failing. The Phase 3b
  calibration reuses the stored target moments and standard errors
  (`results/real_moments.json`, unchanged) and the stored real
  absolute-return autocorrelation curve (`results/validation_abs_acf.csv`)
  for the validation figure, so the recalibration is exactly comparable
  with Phase 3; `calibration.py --stage real` recomputes both once the
  file is in place.

### 3b.3 Order flow recorded per tick (software)

* Each tick row now records the sign, size and immediately filled part of
  the order submitted at that tick, so Phase 4 can measure net demand by
  agent type without re-running the book. Nothing in the dynamics changes.

### 3b.4 Within-run drift diagnostic (2026-11-06; no model change)

*Question.* Phase 4 (4.10, item 3) found crash counts drifting within runs:
down through the run at 50-60% trend-followers, up at 30%. Do the
no-short, no-borrowing budget constraints explain it?

*Method* (`diagnostics.py`, unmodified `Market`). Main sweep, shares 0%,
30%, 50%, 60%, seeds 0-39, 2,100-day runs. At every close, per type:
total cash and shares, share of all shares, share of mark-to-market
wealth, fraction of agents able to buy (cash at least one share at the
reference price; also a full 10-share lot) and able to sell (at least one
share; also a full lot). Crashes are dated by the Phase 4 detector. Outputs:
`results/diag_drift_by_block.csv`, `diag_state_at_crash_start.csv`,
`diag_rate_by_price_level.csv`, `diag_rate_by_tf_wealth.csv`,
`diag_onset_regression.json` (logit of "a crash starts today" on 500-day
block dummies, with and without the state), `diag_drift.png`. The 40-seed
crash counts by block reproduce the Phase 4 pattern (60%: 9.1, 3.3, 0.6,
0.2 per 1,000 days; 30%: 0.05, 0.15, 0.45, 1.2).

*Finding: yes, through two different channels.*

1. **High shares: trend-followers lose their wealth.** They buy after
   rises and sell after falls, mostly against fundamentalists, so wealth
   moves to the fundamentalists. Trend-followers' share of total wealth:
   60% level 0.30 at day 0, 0.22 at the end of burn-in, 0.07 by day 600,
   0.035 at day 2,100; 50% level 0.25, 0.23, 0.15, 0.07 (still falling when
   the run ends). With no borrowing, an agent's orders are capped by what
   it owns, so the group's market power falls with its wealth: the fraction
   of 60%-level trend-followers able to sell a full lot falls from 0.72 in
   the first block to 0.37 in the last. Within a level, the crash rate rises
   steeply with the trend-followers' wealth share (60%, bottom to top
   quartile: 0.3, 0.8, 2.8, 9.3 per 1,000 days; 50%: 2.0, 3.4, 5.9, 8.5).
   Adding the wealth share to the logit cuts the block effects by roughly
   half (50%, last block: -1.54 to -0.75; 60%, second block: -1.16 to
   -0.36). The headcount share stays fixed but the share of wealth, which
   is what trades, does not: the 50% "baseline" spends most of its run as a
   market where trend-followers hold under 15% of wealth. This is the
   market-selection argument (Friedman 1953; De Long, Shleifer, Summers
   and Waldmann 1991 on whether such traders survive) operating inside the
   model.
2. **Moderate shares: cash runs short when the price level is high.**
   Total cash and total shares never change, so the market's buying power
   relative to the stock, `C / (S p)`, falls as the price rises. The
   fundamental is a driftless log random walk (sd about 0.46 in logs after
   2,100 days), so the fraction of seed-days with the price above 1.5 times
   its start grows from 0.1-0.7% in the first block to 20-23% in the last, the
   same at every level (common seeds). At 30%, 23 of 37 crashes start in
   that state (3.5 crashes per 1,000 days there, at most 0.26 at any other
   price band); at their start only 74% of fundamentalists can afford one
   share (93% on an average day) and `C / (S p)` is 0.73 (1.07). Without
   the high-price days the 30% rate is 0.05, 0.15, 0.11, 0.50 across
   blocks. Low price levels do not cause crashes (shares, not cash, are
   then scarce, which would show as spikes). The 0% level shows no drift.

*What this means for the options in PROGRESS.*

* A longer burn-in does not fix either channel: the trend-followers'
  wealth share has not settled by day 2,100 at 50%, and every extra day
  widens the spread of price levels.
* Longer runs make channel 2 worse and average more of channel 1's
  transient into each count.
* Reporting as-is leaves the share axis confounded: part of the rise from
  30% to 45% comes from late, high-price stretches, and the 50-60% counts
  are dominated by the first few hundred days before the trend-followers
  are wiped out.

*Decision (Gerald, 2026-11-06).* Shorter runs with more seeds: 600 days
(100 burn-in, 500 analysed), 80 seeds per calibration evaluation (was 20)
and 400 per experiment level (was 100), so the analysed days per
configuration are unchanged. Every run now also records each type's share
of wealth at the end of the burn-in and at the end of the run
(`experiments.wealth_shares`), so the paper can report the wealth share
next to the headcount share. Changes Phase 3 decision 1.

### 3b.5 Recalibration under the half-day noise lifetime and 600-day runs (2026-11-06)

*Set-up.* Same method as 3.7-3.8 (identity-weighted MSM, grid then
Nelder-Mead, undefined-mid penalty), with the 600-day runs and 80 seeds of
3b.4. The real targets are the saved `results/real_moments.json` (identical
to Phase 3; the S&P 500 CSV is not in the repository, so the `real` stage
was not rerun). Grid: 81 points, 80 minutes on two cores. Nelder-Mead: 80
evaluations, 79 minutes; it stopped at the evaluation limit rather than the
tolerance, but the last 30 evaluations all sit between J = 202 and 219 within
a small region (`g_f` 0.92-1.12, `g_c` 0.19-0.22, `sigma_n` 0.012-0.014, `L_max` 1), so a longer search would not move the parameters
materially.

*Result* (`results/calibration_result.json`, now in `config.yaml`):

| Parameter | Phase 3 | Phase 3b |
|---|---|---|
| `g_f` (reversion gain) | 2.095 | 1.031 |
| `g_c` (trend gain) | 0.118 | 0.205 |
| `sigma_n` (noise return sd) | 0.00633 | 0.0125 |
| `L_max` (days) | 45 | **1** (lower bound) |
| J | 287 | 202 |
| Undefined mid | 1.2% | 1.4% |

Best grid point: `g_f = 0.5, g_c = 0.05, sigma_n = 0.02, L_max = 5`,
J = 307.

*Fit* (80 seeds, `results/moments_comparison.csv`; gap in bootstrap
standard errors of the real moment, Phase 3 in brackets): volatility
0.0142 vs 0.0114, +4.0 (+2.9); excess kurtosis 4.9 vs 10.9, -2.2 (-0.9);
`ac_r_1` -0.032 vs -0.079, +1.8 (+15.0); `ac_abs_1` 0.14 vs 0.28, -3.0
(+0.2); `ac_abs_5/10/20` 0.009 / 0.012 / 0.006 vs 0.33 / 0.28 / 0.22,
-7.0 / -8.1 / -7.5 (-3.8 / -4.5 / -4.9). Held out: Hill index 3.20 vs 2.92,
+1.0; `ac_abs` at lags 30-50 is zero against 0.14-0.17. Crashes: 0.43 per
1,000 days (S&P 500 0.77); mean maximum drawdown over 500 days 0.25. The
target moments barely move with the burn-in (50, 100, 250 days;
`burn_in_check.csv`).

*What it says.*

1. The return autocorrelation, the worst moment in Phase 3 (+15 SE), is now
   inside 2 SE. The half-day noise lifetime did what it was meant to do.
2. The fit bought that by giving up volatility clustering: beyond lag 1 the
   autocorrelation of absolute returns is zero. In Phase 3 the long
   trend-follower horizons carried the clustering and also the spurious
   return autocorrelation; the objective now prefers to drop both.
3. **`L_max` ended at its lower bound of 1**, so every trend-follower
   reacts to the deviation of the price from its own one-day average.
   The search wanted even shorter horizons. The trend-followers in the
   calibrated market are short-horizon momentum traders, not the
   multi-week trend-followers of Phase 3; the paper has to describe them
   that way, and the loss-averse treatment in Phase 5 inherits the one-day
   signal. This is a modelling consequence Gerald should look at before
   Phase 6 (PROGRESS, flags): the alternatives are to accept it, to fix
   `L_max` from the literature and calibrate the other three, or to add
   clustering at lags 5-20 more weight.
4. The model now crashes less often than the S&P 500 at the baseline
   (0.43 vs 0.77 per 1,000 days), where Phase 3's crashed more (3.6).

Archive: the Phase 3 calibration files are kept as `results/phase3_*`.

---

## 2026-11-05 - Phase 4: trend-follower share experiment

Gerald's brief for this session makes the trend-follower share sweep
Phase 4 and moves the loss-averse agents and the circuit breaker to Phase
5. `PROGRESS.md` (commit eb7bf6c) had the sweep as a supporting experiment
inside Phase 5 with 0-40% in 10% steps and 50 seeds; the brief is the
stricter design (0-60% in 5% steps, 100 seeds, a second sweep replacing
noise traders, a regression and a mechanism check), so the brief is
followed and the phase numbering is renumbered accordingly. All
calibrated parameters are held at their Phase 3b values; only the
population mix changes.

### 4.1 What "share" means

* **Decision.** The share is the fraction of the baseline *non-noise*
  pool (50 fundamentalists + 50 trend-followers = 100 agents) made up of
  trend-followers. Main sweep: `n_tf = 100 * share`, `n_f = 100 - n_tf`,
  100 noise traders throughout, share 0 to 60% in 5% steps (13 levels);
  the calibrated baseline is the 50% level. Robustness sweep: the same
  numbers of trend-followers (0, 10, ..., 60) replace noise traders
  instead, with 50 fundamentalists throughout.
* **Alternatives.** Share of the whole population of 200 (then 60% would
  need 120 trend-followers and no fundamentalists, which the brief's
  "replace fundamentalists one for one, noise share fixed" rules out);
  defining the robustness share relative to the noise pool (then a given
  share would mean a different number of trend-followers in the two
  sweeps and the comparison would confound count with displacement).
* **Why.** This is the only definition consistent with the brief, and it
  makes the two sweeps differ in exactly one thing: whom the
  trend-followers displace. Every table also carries the three counts, so
  the share of the whole market (`n_tf / 200`) can be read off.
* **Basis.** Modelling assumption following the brief.

### 4.2 Runs, seeds and common random numbers

* 400 seeds per level, 600 days, 100 burn-in (since 2026-11-06, 3b.4;
  the first run used 100 seeds of 2,100 days). Seeds 0-399 are used at
  every level. Because the number of agents or the
  mix differs between levels, the random streams diverge after the first
  agent draw, so the pairing is only partial; the between-level
  comparison therefore relies on the seed count rather than on exact
  variance reduction, and all intervals are computed across seeds.
* The trend-followers' horizons `L_i ~ U{1, ..., L_max}` (3.1) are drawn
  per run from the same `L_max = ` calibrated value at every level.

### 4.3 Outcomes

* Per run: crashes per 1,000 days at 15% / 20 days (10% and 20% as
  robustness), mean crash depth, mean crash duration (days from the last
  day at the peak price to the trough; the detector dates a flat peak at
  its first day, the experiment at its last), maximum drawdown,
  volatility, excess kurtosis, lag-1 return autocorrelation, the
  absolute-return autocorrelations, the Hill index, mean absolute
  mispricing `|log p_t - log f_t|` over the analysed days, and the
  undefined-mid fraction.
* Per level: mean, across-seed standard deviation and a 95% percentile
  bootstrap interval of the mean (2,000 resamples of the seeds, seeded).

### 4.4 Regression of crash counts on the share

* **Decision.** Poisson regression `log E[count_i] = a + b * share_i` on
  the per-run crash counts (equal exposure of 500 analysed days, so no
  offset is needed). Effect size: rate ratio per ten percentage points of share,
  `exp(0.1 b)`, with a Wald interval. Pearson dispersion
  (chi-squared / degrees of freedom) is reported; above 1.5 a
  negative-binomial (NB2, `var = mu + alpha mu^2`) regression fitted by
  maximum likelihood with analytic gradients replaces it for inference
  and both are kept in the output.
* **Nonlinearity.** The linear model is compared by likelihood ratio with
  a quadratic model and with a hinge (piecewise-linear) model whose knot
  is the interior share level with the highest likelihood. The hinge
  statistic is not chi-squared distributed because the knot is searched,
  so its nominal p-value is labelled as such and the knot location is
  bootstrapped across seeds (500 resamples) to give its uncertainty.
  "Crash risk accelerates at share `k`" is claimed only when the hinge
  beats the linear model at the 5% nominal level *and* the slope beyond
  the knot exceeds the slope before it.
* **Alternatives.** OLS on the rate (ignores the count nature and the
  mean-variance link); a spline with several knots (more flexible, less
  interpretable for a single threshold question); `statsmodels` (not in
  the permitted dependencies, so the GLMs are implemented in SciPy with
  tests that recover known slopes and dispersion on synthetic data).
* **Basis.** Statistical convention (Cameron and Trivedi 2013 for count
  regressions).

### 4.5 Mechanism check

* For every crash window (last day at the peak price to the trough) the
  experiment records the log change of the price and of the fundamental,
  the fundamental's change over the 20 days before the peak, and each
  type's net demand (signed submitted order quantity per day) over the
  window and over its first three days. Per level it reports the means,
  seed-cluster bootstrap intervals for the fundamental change and the
  two informed types' net demand, the amplification ratio (mean price
  fall over mean fundamental fall), and the share of crashes in which the
  fundamental fell, the price fell by more, trend-followers were net
  sellers and fundamentalists net buyers (the "fundamental shock
  amplified by trend-followers" pattern), alongside each type's net
  demand on all days for comparison.
* **Why submitted rather than executed quantity.** Net demand is what the
  agents try to do; executed quantity nets to zero across the market by
  construction and would only show who was on the passive side.
* **Basis.** Modelling assumption; the amplification reading follows the
  destabilising-chartist mechanism of Lux and Marchesi (1999) and
  Chiarella and Iori (2002).

### 4.6 Where the model stays realistic

* A level "matches the S&P 500" when every calibration moment (3.7) lies
  within three bootstrap standard errors of the real value and the
  undefined-mid fraction is below the 2% liquidity limit; the per-moment
  gaps and flags are written so the paper can say which facts hold at
  which share. Three standard errors is the tolerance used for Gate B in
  the brief.

### 4.7 Illiquid share levels are flagged, and left out of the robustness regression

* **Observation (2-seed smoke run).** When trend-followers replace noise
  traders, the mid-price is undefined on about 31% of ticks at a 50%
  share and 47% at 60%, against the 2% limit (`calibration.max_undefined_mid`).
  Noise traders are the model's liquidity supply (DESIGN_LOG 2.x), so
  removing them empties the book; outcomes at those levels describe an
  empty order book, not trend-following.
* **Decision (Gerald, 2026-11-05).** Run every level but flag it: each
  summary table carries a `liquid` column (mean undefined-mid fraction at
  most the limit). In the robustness sweep the illiquid levels are left
  out of the crash-count regression (`exclude_illiquid: true` in
  `config.yaml`) and the excluded shares are recorded in
  `phase4_regression_robustness.json`. The main sweep is flagged but never
  excluded, so the calibrated 50% baseline is always in its regression.
* **Alternatives.** Keep every level in the regression (the slope would
  then mix the trend-following effect with the liquidity collapse); drop
  the 50% and 60% robustness levels before running (loses the evidence
  that liquidity collapses, which is itself worth one sentence).
* **Paper wording.** "Replacing noise traders beyond 40% of the non-noise
  pool empties the order book (the mid-price is undefined on more than 2%
  of ticks); those levels are reported but excluded from the regression."

### 4.8 Bug fix: crash dating when the first analysed days have no close

* The crash detector (`metrics.detect_crashes`) drops leading days with
  no defined close (nothing to forward fill from), so its day indices
  start at the first defined close. `crash_records` indexed the
  forward-filled but untrimmed series with those indices, so the dates
  were shifted and, in one smoke-run seed, the peak lookup failed. The
  indices are now shifted back by the number of leading undefined days.
  Crash *counts* and drawdowns were never affected (they come from the
  detector alone); only the mechanism table's dating was. Regression test:
  `test_crash_records_align_when_the_first_closes_are_undefined`.

### 4.9 Running the sweeps (software, not modelling)

* `experiments.py --sweep main|robustness|all`: each sweep writes its own
  files; the figures are drawn from the saved CSVs once both summaries
  exist (`finalise_phase4`).
* Each finished share level is cached in `results/cache_phase4/` (not
  committed) under a hash of the level's configuration, seeds and run
  length, so a run cut off by a time limit resumes at the first
  unfinished level. Every run is seeded, so a cached level is identical
  to a rerun one (tested).

### 4.10 Results (rerun 2026-11-06: recalibrated baseline, 400 seeds, 600-day runs)

Both sweeps reran from an empty cache on the Phase 3b parameters (3b.5:
`g_f = 1.031`, `g_c = 0.205`, `sigma_n = 0.0125`, `L_max = 1`): 13 main
and 7 robustness levels, 400 seeds each, 500 analysed days per run
(about 63 minutes per sweep on two cores). The 5 November run (100 seeds,
2,100 days, Phase 3 parameters that were never fitted with the half-day
noise lifetime) is superseded; its write-up is in the git history of this
file (commit 8e15063).

**Crash rate against share (15% in 20 days, per 1,000 days, mean over
seeds; 95% bootstrap CI in `phase4_*.csv`).**

| Share (%) | 0 | 10 | 20 | 30 | 35 | 40 | 45 | 50 | 55* | 60* |
|---|---|---|---|---|---|---|---|---|---|---|
| Main (replace fundamentalists) | 0.04 | 0.04 | 0.04 | 0.04 | 0.05 | 0.07 | 0.18 | 0.55 | 2.68 | 7.55 |
| Robustness (replace noise) | 0.07 | 0.04 | 0.05 | 0.05 | | 0.19* | | 1.41* | | 3.48* |

`*` illiquid (mean undefined-mid above 2%): main 2.8% and 6.1% at 55%
and 60%; robustness 2.6%, 17.7% and 61% at 40%, 50% and 60%. **The 50%
main level (the calibrated baseline) is now liquid** (1.3%). In 5 of the
400 robustness runs at 60% the book is empty so long that no crash rate
is defined; the mean is over the other 395. The S&P 500 rate, 0.77, lies
between the 50% and 55% main levels (0.55 and 2.68) and between 40% and
50% in the robustness sweep. Mean crash depth rises from 16% to 18% at
50% and 22% at 60%; mean maximum drawdown over 500 days from 0.23 to 0.25
and 0.37 (monotone). The 10% threshold gives the same shape (main 1.94 to
4.87 at 50%), the 20% threshold has almost no crashes below 50%.

**Wealth (3b.4).** With one-day trend horizons and 600-day runs the
trend-followers keep their wealth: their share of total wealth moves from
0.249 after burn-in to 0.242 at the end of the run at 50% and from 0.295
to 0.270 at 60% (`trend_follower_wealth_share_*` in `phase4_main.csv`).
Headcount share and wealth share now agree, so the drift of the first run
no longer confounds the share axis.

**Regressions** (all Poisson; see 4.11 for why the main sweep's
negative binomial is not used).

* **Main, liquid levels 0-50%** (`phase4_regression_main_liquid_only.json`,
  `experiments.py --sweep main --regression-only --liquid-only`). The
  linear rate ratio per 10 percentage points is 2.10 (95% CI 1.86 to
  2.36), but the linear model does not describe the curve: a hinge beats
  it by LR 76.0 (nominal p below 1e-17) and leaves Pearson dispersion
  1.01. Hinge at **40%** (knot bootstrap median 40%, 95% interval 30% to
  40%): below the knot the rate ratio per 10pp is 1.13; above it, 10.7.
  The quadratic term is positive (LR 69.3). **Acceleration is detected.**
* **Main, all 13 levels** (4.7 specification; `phase4_regression_main.json`).
  Linear rate ratio 6.74 (6.21 to 7.32) with Pearson dispersion 63, which
  is the convex curve forced through a straight line rather than
  overdispersion (the hinge model's dispersion is 0.93). Hinge at 40%
  (bootstrap 35% to 40%), rate ratio per 10pp 1.18 before and 11.5
  after, LR 340.6. Same conclusion as the liquid fit.
* **Robustness, liquid levels 0-30%** (40-60% excluded under 4.7). No
  effect: rate ratio 0.87 (0.66 to 1.15), no curvature (quadratic LR 0.8,
  hinge LR 1.1). The robustness sweep turns illiquid at 40%, exactly
  where the main sweep's knot is, so it cannot test the steep part.
* **Reading.** Crash frequency is flat in the trend-follower share up to
  about 40% of the non-noise pool and rises steeply above it: each 10
  percentage points beyond the knot multiplies the rate by about 11. The
  first run's reading ("rises 2.3 to 3.3-fold per 10pp; no threshold") is
  reversed on both counts: there is now a threshold, located to within
  30-40%, and below it there is no measurable effect. One caution for the
  paper: the knot sits where liquidity starts to thin (undefined mid
  0.5% at 40%, 0.8% at 45%, 1.3% at 50%), and the robustness sweep cannot
  separate the two because it is illiquid from 40%.

**Mechanism (main sweep, `phase4_mechanism_main.csv`).**

* 0-40%: crashes are falls in the fundamental passed through. Every
  crash has a fundamental fall of about the same size (log change -0.17
  for both price and fundamental; amplification ratio 1.00 to 1.22), and
  the 6 to 13 crashes per level are largely the same seeds' fundamental
  shocks. Trend-followers sell in every crash (they follow the fall) but
  do not deepen it; fundamentalists are net sellers too, and no crash
  fits the "shock amplified" pattern.
* 45-60%: trend-followers make crashes. The amplification ratio rises to
  2.0, 3.2, 5.8 and 10.9; the fundamental's fall inside the crash window
  shrinks from -0.10 to -0.02 while the price's grows from -0.20 to -0.25;
  the fundamental fell in 94% of crashes at 45% but only 72% at 60%; trend-
  followers are net sellers in 98-100%, fundamentalists net buyers in 14%
  to 41%; the full "fundamental shock amplified by trend-followers"
  pattern holds in 9% to 29%. Episodes shorten from 18 to 11 days.
* Robustness: the same transition at 30-40% (amplification 2.2-2.3), then
  10.6 and 57 at the illiquid 50% and 60%.

**Where the model matches the S&P 500 (4.6; `phase4_stylised_facts_*.csv`).**
No level matches every moment. Volatility matches up to 45% (main);
`ac_r_1` from 25% to 50%; kurtosis from 45%; `ac_abs_1` from 50%;
clustering at lags 5-20 nowhere (the calibrated model has none, 3b.5).
Best: 3 of 7 moments at 45% and at the 50% baseline (50%: kurtosis,
`ac_r_1`, `ac_abs_1`; volatility +4.1 SE).

**Figures (checked by eye).** `phase4_crash_rate_vs_share.png`: flat to
40%, then steep; illiquid levels hollow. `phase4_max_drawdown_vs_share.png`
now has no S&P 500 line (a 36-year maximum drawdown is not comparable with
a 500-day one) and its axis label follows the run length.

**Suggested paper wording.** "Crash frequency is insensitive to the share
of trend-followers up to about 40% of the informed traders (rate ratio
1.13 per ten percentage points) and rises steeply beyond it: a
piecewise-linear Poisson regression places the break at 40% (seed-bootstrap
95% interval 30% to 40%), after which each further ten percentage points
multiplies the crash rate by about 11. Below the break, simulated crashes
are falls in fundamental value passed through to the price; above it, the
price falls two to eleven times as far as the fundamental and
trend-followers are net sellers in almost every crash."

### 4.11 Negative binomial at its boundary (analysis fix, 2026-11-06)

* **Problem.** The rule in 4.4 switches to a negative binomial when the
  linear Poisson fit's Pearson dispersion exceeds 1.5. In the rerun the
  main sweep's linear fit has dispersion 63 because the curve is strongly
  convex, not because counts are overdispersed: the NB2 estimate of
  `alpha` goes to zero. Two failures followed. (1) `exp(-log alpha)`
  overflowed and stopped the sweep's analysis (the simulations were
  already cached); (2) once `log alpha` was bounded, the numerical Hessian
  at the bound gave zero standard errors and a degenerate interval
  (6.74 to 6.74).
* **Fix.** `log alpha` is bounded to [-20, 10] in the NB2 fit; an NB2 fit
  that ends with `alpha` below 1e-6 is the Poisson model, so inference
  uses the Poisson fit and the output records why (`family_note`). Tests:
  `test_negative_binomial_fit_survives_no_overdispersion`,
  `test_regression_uses_poisson_when_nb_alpha_hits_its_bound`.
* **Refitting without rerunning.** `experiments.py --regression-only
  [--liquid-only]` refits the regressions from the saved per-seed CSVs;
  the liquid-only main fit, previously computed by hand, is now produced
  by the same code path (`regression_from_saved`, tested).
* **Alternative not taken.** Choosing the family on the dispersion of the
  best (hinge) model instead of the linear one would avoid the misleading
  trigger; it changes the rule in 4.4, which is Gerald's call (PROGRESS).

---

## Phase 5 specification (approved 2026-11-05; built 2026-11-06, see "Phase 5 build" below): loss-averse trend-followers and circuit breaker

Recorded 2026-11-05 from Gerald's answers. Phase 4 (above) is the
trend-follower share experiment; this section specifies the phase after
it. Nothing here is implemented; items marked *open* still need Gerald's
answer before code is written. Parameter values assume the Phase 3b
calibration once it is final.

### P.0 Gerald's answers to the open items (2026-11-05)

1. **How loss aversion enters the decision: utility choice (P.2 option 3).**
   The loss-averse trend-follower chooses buy, hold or sell by comparing
   the prospect-theory value `v` of the outcome each action leads to,
   using its trend signal as the expected next-day return. Chosen because
   the direction of the crash effect is not assumed: a loss-scaled signal
   (option 1) would build "loss aversion amplifies falls" into the rule,
   and a disposition rule (option 2) would build in the opposite. The
   exact form (what `x` is under each action, how the order price and
   quantity follow) is to be written up at the start of the Phase 5 build
   and shown to Gerald before code.
2. **During a halt: agents may cancel but not submit; expiry keeps
   running.** An agent drawn during a halt cancels its resting order if
   it would otherwise replace it, and submits nothing; resting orders past
   their lifetime are removed as on any other tick. This follows real
   halts (cancellations accepted, no executions) and keeps the book's
   clock unchanged, as P.3 already specified.
3. **Trigger price: the mid-price, checked after every tick.** The same
   series as the daily close (Phase 2 decision 6), defined on almost every
   tick; trade prices are sparse, so triggers would lag. When the mid is
   undefined the breaker does not test that tick.
4. **Phase 4 sweep run before Phase 5.** The 100-seed trend-follower
   share sweep (section 4) is run and recorded first.

### P.1 Treatment: share of loss-averse trend-followers

* **Decision (Gerald).** The share is a share of the trend-follower group,
  not of all agents. The calibrated population (fundamentalists /
  trend-followers / noise traders) is kept fixed; a fraction
  `s in {0, 0.1, ..., 0.5}` of the trend-followers is converted to the
  loss-averse type, chosen at random once per run from the seed.
* **Why.** Holding the number of momentum traders fixed isolates loss
  aversion from "more momentum", which the Phase 4 trend-follower sweep
  already measures.
* **Alternative.** A share of all 200 agents, replacing other types; it
  confounds loss aversion with a change in the calibrated mix.

### P.2 Loss-averse trend-follower (proposal)

* **Value function.** Prospect theory (Kahneman and Tversky 1979):
  `v(x) = x^alpha` for gains, `v(x) = -lambda * (-x)^beta` for losses, with
  `lambda = 2.25` and `alpha = beta = 0.88` (the parameter estimates are
  Tversky and Kahneman 1992). `x` is the unrealised return of the current
  holding against its reference point.
* **Reference point.** Volume-weighted average cost of the current holding
  (Phase 2, DESIGN_LOG 2.10), endowed shares at `f_0` (Phase 3 decision 5).
* **How it enters the decision.** Decided: option 3 (P.0 item 1). The
  candidates considered were:
  1. Loss-scaled signal: the trend signal is multiplied by
     `1 + (lambda - 1) * 1[x < 0]` when it points in the direction that
     reduces the losing position, so selling into a falling market is
     more aggressive when underwater (panic selling).
  2. Disposition rule: when `x < 0` the agent declines to sell unless the
     signal exceeds a threshold scaled by `lambda` (Shefrin and Statman
     1985), which dampens rather than amplifies falls.
  3. Utility-based choice among buy / hold / sell using `v` of the
     expected next-day return; most faithful, hardest to explain.
  The direction of the crash effect depends on this choice (1 amplifies,
  2 dampens), so it must be fixed before the experiment.

### P.3 Circuit breaker (Gerald's specification)

* **Reference price.** The previous trading day's close (last defined mid
  of day `d - 1`); on day 0 the initial fundamental `f_0`.
* **Levels.** Market-wide breaker modelled on the NYSE rule:
  * Level 1: fall of 7% from the reference -> halt 4 ticks (about 15
    minutes of a 100-tick day standing in for 390 minutes).
  * Level 2: fall of 13% -> halt 4 ticks.
  * Level 3: fall of 20% -> halt for the rest of the day.
* **Triggers.** Each level fires at most once per day. Levels 1 and 2 do
  not fire in the last 9 ticks of the day (the NYSE 3:25 pm cut-off,
  35 / 390 of a day); Level 3 can fire at any time.
* **During a halt.** The book is kept (resting orders stay, expiry clock
  keeps running). Decided (P.0 item 2): agents drawn during a halt may
  cancel but not submit; resting orders past their lifetime are removed
  as usual.
* **Price check.** Decided (P.0 item 3): the mid-price after every tick;
  no test on ticks with an undefined mid.
* **Main specification.** Level 1/2 halt of 4 ticks.
* **Robustness.** Level 1/2 halt length in {0, 4, 25, rest of day} (0 = no
  halt at Levels 1 and 2, Level 3 unchanged); breaker threshold and
  `lambda` sweeps as in the original brief.
* **Basis.** NYSE Rule 7.12 market-wide circuit breakers (7% / 13% / 20%
  of the prior close; 15-minute halts; no Level 1 or 2 halt after
  3:25 pm).

### P.4 Tests to write when built

Value function shape and `lambda` asymmetry; reference point after partial
sells and when flat; conversion of exactly `round(s * N_tc)` agents and
reproducibility from the seed; each breaker level firing at its threshold
and not below; one trigger per level per day; no Level 1/2 halt in the
last 9 ticks; no submissions during a halt; book contents identical before
and after a halt apart from expiries; Level 3 halting to the end of the day.

### P.5 Gerald's answers before Phase 6 (2026-11-06)

Gerald approved every recommendation open after the Phase 5 build and the
Phase 4 rerun.

1. **Trend horizon.** `L_max = 1` is accepted (3b.5 option a). The model
   is not recalibrated; the paper calls the trend-followers one-day
   momentum traders (draft Section 4.8).
2. **Loss-averse agents that sell out (5.9).** Option (a): the approved
   rule is kept, `sigma = 0.0114` included. Phase 6 records, per run, the
   loss-averse agents' share of all shares held (mean over the analysed
   days, and at the end) and their share of submitted orders, and reports
   both next to the headcount share, as the wealth share is reported for
   Phase 4. Why: (b) would change an approved specification after seeing
   the smoke runs, and (c) is settled by item 1.
3. **Phase 6 design.**
   * Main: loss-averse share `s in {0, 0.1, ..., 0.5}` x breaker off/on,
     400 seeds per cell; breaker on and off share seeds, so the breaker
     effect is a paired difference.
   * Robustness, all six shares, 200 seeds per cell:
     `lambda in {1, 1.5, 3}` with the breaker off (`lambda = 1`, the
     no-loss-aversion control with the same curvature, at 400 seeds);
     Level 1-2 halt length in {0, 25 ticks, rest of day} with the breaker
     on; threshold sets 5/10/15% and 10/20/30% with the breaker on (the
     main set is 7/13/20%; 10/20/30% were the NYSE levels before 2013).
     Each robustness cell changes one setting from the main specification.
   * Crash thresholds of 10% and 20% are computed from the main runs.
   * Analysis follows 4.4 and 4.7 with the loss-averse share as the
     regressor; liquid levels only for the headline, all levels as the
     check, as confirmed for Phase 4 (item 4).
4. **Phase 4 headline.** The hinge Poisson fit on the liquid main levels
   0-50% (4.10) is the headline; the all-levels fit is the check.
5. **Overdispersion rule.** Unchanged: the Poisson fallback of 4.11 stays,
   and 4.4 is not changed.

---

## 2026-11-06 - Phase 5 build: loss-averse trend-followers and circuit breaker

Built to the specification above (P.0 to P.4) and the decision rule Gerald
approved on 2026-11-06. New files: `circuit_breaker.py`,
`tests/test_loss_averse.py`, `tests/test_circuit_breaker.py`. Changed:
`agents.py` (`prospect_value`, `LossAverseTrendFollower`), `market.py`
(treatment, breaker, halt handling, output), `config.py` and `config.yaml`
(`agents.loss_averse`, `circuit_breaker`, Phase 6 settings). With the
treatment share at 0 and the breaker off, a run is identical tick for tick
to the Phase 4 code (tested), so no earlier result changes.

### 5.1 The decision rule (approved by Gerald, 2026-11-06)

A loss-averse trend-follower forms the same signal as a trend-follower,
`r_hat = g_c ln(p / MA_i)`, and reads it as the expected next-day log
return. It believes

    ln p' ~ N(ln p + r_hat - sigma^2 / 2, sigma^2),

so `E[p'] = p e^{r_hat}`, where `p` is the reference price. It holds `q`
shares at average cost `c` (the reference point, Phase 2 decision 8) and
trades a lot of `n = 10` shares capped by its budget. Each action leads to a
gain or loss `x` measured against the reference point, the trade assumed to
happen at `p`:

| Action | x |
|--------|---|
| hold | `q (p' - c)` |
| sell `n` | `n (p - c) + (q - n)(p' - c)` |
| buy `n` | `q (p' - c) + n (p' - p)` |

The agent takes the action with the largest `E[v(x)]`, with
`v(x) = x^alpha` for gains and `-lambda (-x)^beta` for losses,
`lambda = 2.25`, `alpha = beta = 0.88` (Kahneman and Tversky 1979; the
parameter values are the medians of Tversky and Kahneman 1992). A flat agent
compares hold (`x = 0`) with buy. The expectation is computed by 41-point
Gauss-Hermite quadrature (a check against 400,000 Monte Carlo draws agrees to
within 0.5%).

Order price: a buy or sell that agrees with the signal uses the common rule,
`p_hat (1 -/+ k)` with `p_hat = p e^{r_hat}`; one that goes against the
signal, or is made on a zero signal, is quoted at the current price shaded
the same way, `p (1 -/+ k)`. Otherwise a sell chosen on a rising signal would
be priced above `p_hat` and would almost never fill. Holding submits nothing
(the agent has already cancelled its old order on activation, as every agent
does).

*Why this form.* The direction of the crash effect is not built in (P.0
item 1): which way the agent leans depends on where its position sits
relative to its reference point, through the kink at zero (risk aversion
near the reference point), concavity in gains and convexity in losses.

### 5.2 Decisions inside the approved form

1. **Volatility belief `sigma` = 0.0114, fixed** (Gerald, 2026-11-06): the
   S&P 500 daily return volatility 1990-2025 (Table 2 of the paper). Not
   calibrated. Alternative rejected: each agent's realised volatility over
   its own window, which would add a second mechanism (reaction to
   volatility clustering) that the paper would then have to separate from
   loss aversion.
2. **One account** (Gerald, 2026-11-06): realised and paper gains are added
   into one `x`. Alternative: `v(realised) + E[v(paper)]`, the realisation
   utility that Barberis and Xiong (2009) find predicts the disposition
   effect more reliably. Rejected for simplicity; it would build in a
   stronger reluctance to sell at a loss.
3. **Scale.** Because `alpha = beta`, `v(kx) = k^alpha v(x)`, so the choice
   does not depend on the money unit or on how large the position is
   relative to wealth, only on the shape of the outcomes. `x` is therefore
   left in money units.
4. **Lot used in the decision.** The decision compares lots of
   `min(10, q)` (sell) and `min(10, floor(cash / p))` (buy) shares at `p`;
   the order actually sent is then capped at its own limit price by the
   common budget rule. The two differ only for an agent with almost no cash.
5. **Ties.** On an exact tie the agent holds. Ties occur only in degenerate
   cases (for example a flat agent with a zero signal compares 0 with a
   negative value, which is not a tie).
6. **No cost basis.** Under `endowment_cost_basis: zero` an agent can hold
   shares with no recorded cost; the rule then uses `c = 0`. The baseline
   uses `fundamental`, so this never happens in the experiments.
7. **The `lambda = 1` control** (Gerald, 2026-11-06): the same rule with no
   loss aversion is in the Phase 6 robustness list, so the effect of loss
   aversion can be separated from the effect of switching from the signal
   rule to a utility rule.

### 5.3 What the rule does

At `sigma = 0.0114`, `q = 100`, `n = 10`, `p = 100` (rows: `g = ln(p / c)`;
columns: `r_hat / sigma`; B = buy, S = sell; the test suite checks this
table):

| g | -1 | -0.25 | 0 | +0.25 | +0.5 |
|---|---|---|---|---|---|
| -15% | S | S | B | B | B |
| -1% | S | S | S | B | B |
| 0% | S | S | S | S | B |
| +15% | S | S | S | B | B |

A trend-follower sells whenever `r_hat < 0` and buys whenever `r_hat > 0`.
The loss-averse agent differs in three places: near its reference point it
sells on weak up-signals (the kink makes it risk-averse there); deep in
losses it buys on a flat signal (convexity in losses makes it risk-seeking:
it doubles down); and when flat it buys only if `r_hat > 0.34 sigma`. An
agent with a position almost never chooses "hold", because a one-lot trade
is a small change to a large position and one of the two directions nearly
always raises `E[v(x)]` a little. In smoke runs with the Phase 3 parameters
(6 seeds, 600 days, half the trend-followers converted) loss-averse agents
submitted nothing on about 40% of their activations, mostly while flat after
selling near their cost basis. These runs are a check that the code works,
not results. With the Phase 3b parameters the share is much higher (5.9).

### 5.4 Treatment

`round(s * N_tc)` trend-followers (half up; 5 of 50 at 10%) are converted,
keeping their own horizons `L_i`. Which ones is drawn from a second
generator seeded with `(seed, 1)`, not from the run's main generator. The
main generator therefore draws the same horizons, arrivals and fundamental
path at every share (common random numbers across treatment levels until
behaviour differs), and a share of 0 reproduces the baseline run exactly.
Alternative rejected: drawing the conversion from the main generator, which
would shift every later random number and lose the pairing across shares.

### 5.5 Circuit breaker details not fixed by P.3

1. **Reference when a day has no close.** If day `d - 1` ends with no
   defined mid-price, the previous reference is kept.
2. **Several levels in one tick.** If one tick's mid is below several
   untriggered levels, all of them fire (each is used up for the day) and
   the longest halt applies. On the NYSE a fall past 13% before a Level 1
   halt would trigger Level 2 directly; recording both keeps the
   once-a-day rule simple and changes nothing about the halt.
3. **Testing during a halt.** The mid is tested on halted ticks too. Prices
   can still move then (orders expire and are cancelled), so a Level 3 fall
   during a Level 1 halt starts the Level 3 halt. A new halt that ends later
   extends the current one.
4. **Halts stop at the close.** A halt never carries into the next day
   (matters only for the 25-tick robustness halt started late in the day).
   NYSE Level 1 and 2 halts cannot start after 3:25 p.m., so the real rule
   never needs this.
5. **Halt length 0** records the trigger without halting (the P.3
   robustness value "0 = no halt at Levels 1 and 2").

### 5.6 What agents do during a halt

An agent drawn on a halted tick cancels its resting order, as on every
activation, and submits nothing; its decision rule is not run. Expiry and the
fundamental continue (P.0 item 2). P.4 asked for "book contents identical
before and after a halt apart from expiries"; since P.0 allows cancellations,
the test checks the stronger property that matters: during a halt no order
is added to the book and no order is filled, so the book can only lose
orders, through expiry or cancellation. Because a halted tick does not call
the decision rule, the random-number streams of breaker-on and breaker-off
runs separate at the first halt; Phase 6 pairs them by seed, so the
comparison is like for like up to that point.

### 5.7 Output added

`ticks` gains a `halted` column. `SimulationResult.halts` has one row per
trigger (level, tick, day, mid, reference, first and last halted tick).
`summary` gains `halted_tick_fraction` and, with the breaker on,
`n_halts_level1` to `n_halts_level3`.

### 5.8 Tests (58 new; 246 pass, 2 skip without the S&P 500 file)

Value function points, `lambda` asymmetry, concavity and convexity; the
three outcome formulas against Monte Carlo; the approved choice table;
flat-agent entry threshold; reference point after a purchase, a partial
sale and when flat; order price with and without agreement with the
signal; conversion count, reproducibility, horizons kept, share 0 equal to
the baseline run, cash and shares conserved; each breaker level firing at
its threshold and not above it; several levels at once; halt window; one
trigger per level per day and reset the next day; Level 1 and 2 cut-off in
the last 9 ticks; Level 3 to the end of the day, early and late; halts
stopping at the close; zero-length halts; reference carried over a day
without a close; no orders or trades during a halt; the book only losing
orders through a halt; breaker off equal to no breaker block; config
validation.

### 5.9 Check on the Phase 3b parameters (2026-11-06; no model change)

The code was built before the Phase 3b recalibration landed and was then
applied on top of it. The full suite passes on the new `config.yaml` (246
pass, 2 skip). Smoke runs (6 seeds, 600 days, `scratchpad`, not saved;
checks, not results):

| Loss-averse share | Breaker | Undefined mid | Halts per run | Loss-averse activations with no order |
|---|---|---|---|---|
| 0% | off | 1.0% | 0 | - |
| 0% | on | 1.2% | 1.3 | - |
| 50% | off | 1.1% | 0 | 0.74 |
| 50% | on | 1.0% | 0.7 | 0.78 |

The no-order share rose from about 0.40 to about 0.75. The reason is the
scale of the signal. With `g_c = 0.205` and every trend-follower on a
one-day window (`L_max = 1`, 3b.5), the expected return is small next to
the belief `sigma = 0.0114`: across 3 seeds at 50%, the median of
`|r_hat| / sigma` at a decision is 0.06, the 90th percentile 0.20, and
`r_hat > 0.34 sigma` (the flat agent's entry threshold) occurs on 1.5% of
decisions. So the agents act mainly on their reference point: near or above
cost they sell (the 0% and +15% rows of the 5.3 table at `r_hat` near 0),
and once flat they almost never buy back. The share of loss-averse agents
holding no shares was 0.04-0.64 at day 100 and 0.64-1.00 at day 599. Over a
run the treatment therefore turns into loss-averse agents selling out and
leaving, which is the disposition effect operating, but it also means the
"share" of loss-averse traders falls in effect through the run, in the same
way as the trend-followers' wealth share in 3b.4.

This follows from the approved rule (P.2, `sigma` fixed at 0.0114, not
calibrated) and the calibrated parameters, so nothing was changed. It is
for Gerald to decide before Phase 6 (PROGRESS, flags). Options: (a) keep it
and report the loss-averse agents' share of shares held and of activity
alongside the headcount share, as for wealth in 3b.4; (b) set the belief
`sigma` to the scale of the agents' own signal, for example the standard
deviation of the trend-followers' one-day price change, so that `r_hat /
sigma` is of order one; (c) revisit `L_max = 1` first (3b.5 item 3), since
a longer horizon gives a larger signal.

---

## 2026-11-06 - Phase 6: loss-averse share and circuit-breaker experiment

Built and run to the design Gerald approved in P.5. `experiments.py` gains
a Phase 6 section and `--phase 6 --stage {run,analyse,all}`; no new
script. Changed: `experiments.py`, `config.yaml`
(`experiments.loss_aversion`), `config.py` (validation), `.gitignore`
(`results/cache_phase6/`). New: `tests/test_phase6.py`. The model is not
changed; a share-0, breaker-off run is the Phase 4 run at the baseline
(50% trend-followers), tick for tick (tested, and checked on 20 seeds
against the saved Phase 4 results).

### 6.1 Cells

| Cell | Breaker | lambda | Level 1-2 halt | Thresholds | Seeds | Compared with |
|---|---|---|---|---|---|---|
| `main_off` | off | 2.25 | - | - | 400 | - |
| `main_on` | on | 2.25 | 4 ticks | 7/13/20% | 400 | `main_off` |
| `lambda_1` | off | 1 | - | - | 400 | `main_off` |
| `lambda_1.5`, `lambda_3` | off | 1.5, 3 | - | - | 200 | `main_off` |
| `halt_0`, `halt_25`, `halt_rest_of_day` | on | 2.25 | 0, 25 ticks, rest of day | 7/13/20% | 200 | `main_on` |
| `threshold_5_10_15`, `threshold_10_20_30` | on | 2.25 | 4 ticks | 5/10/15%, 10/20/30% | 200 | `main_on` |

Every cell runs the six shares 0-50% (of the 50 trend-followers, so 0-25
agents). Seed `k` is the same market draw in every cell and share (the
treatment RNG is seeded `(seed, 1)`, P.1), so every comparison is paired by
seed; the 200-seed cells use seeds 0-199 of the 400. Level 3 halts for the
rest of the day in every cell. 600-day runs, the first 100 discarded.

### 6.2 What is recorded per run

Phase 4 outcomes, plus: number of loss-averse agents; their share of all
shares outstanding at the end of the burn-in, at the end of every analysed
day (mean reported) and at the end of the run (P.5 item 2); their share of
submitted orders over the analysed days and the fraction of their
activations that produce an order; their wealth share; halts by level,
days with a halt and the fraction of halted ticks; and the net order flow
of each of the four types, overall and inside crash windows. Total shares
are conserved, so the holdings denominator is fixed (tested).

### 6.3 Running (software)

Runs are cached per seed in `results/cache_phase6/` (not committed), one
JSON file per distinct market, keyed by a hash of the configuration after
removing settings that cannot affect it (lambda when the share is 0; halt
lengths and thresholds when the breaker is off) and a code-version token.
Seeds run in chunks of 40 and each chunk is written atomically, so an
interrupted sweep resumes where it stopped. 15,600 cell-runs needed 14,800
simulations (the share-0 runs of the three lambda cells are the `main_off`
share-0 runs), 2.6 hours on 2 workers. `--stage analyse` reads only the
cache and refuses to run if any seed is missing.

### 6.4 Analysis

As in 4.4, 4.7 and 4.11, with the loss-averse share as the regressor.
Crash counts (15% in 20 days) are regressed on the share; Poisson, or
negative binomial when the Pearson dispersion exceeds 1.5 unless alpha ends
at its bound. The main cells add the quadratic and hinge fits and a
500-resample seed bootstrap of the knot. All levels in all cells are liquid
(mean undefined-mid fraction 0.8-1.3%, limit 2%), so the headline
(liquid levels) and the check (all levels) are the same fit in Phase 6.
The 10% and 20% thresholds are computed from the main runs. Effects of a
setting are paired differences by seed with a 2,000-resample seed
bootstrap; "pooled" averages the six shares within seed first.

Fix during analysis: the robustness cells' linear fits first used the
Poisson model regardless of dispersion. They now use the same rule as the
main cells (`linear_count_fits`); `lambda_3` changed from Poisson (rate
ratio 1.101, 1.025-1.183) to negative binomial (1.090, 0.996-1.193); no
other conclusion changed. Tested.

### 6.5 Results

Crashes per 1,000 trading days (15% in 20 days), mean and 95% CI over 400
seeds:

| Loss-averse share | Breaker off | Breaker on |
|---|---|---|
| 0% | 0.55 (0.45-0.66) | 0.51 (0.41-0.62) |
| 10% | 0.47 (0.38-0.57) | 0.42 (0.32-0.52) |
| 20% | 0.34 (0.25-0.43) | 0.33 (0.25-0.42) |
| 30% | 0.36 (0.26-0.48) | 0.29 (0.21-0.37) |
| 40% | 0.45 (0.34-0.57) | 0.49 (0.37-0.63) |
| 50% | 0.64 (0.48-0.82) | 0.63 (0.48-0.80) |

1. **No linear effect of the share; the curve is U-shaped.** Negative
   binomial (alpha 2.0), breaker off: rate ratio per 10 points 1.02
   (0.97-1.08); breaker on 1.05 (0.99-1.11). The quadratic and the hinge
   both fit far better (likelihood-ratio 17.4 and 17.0 off, 19.3 and 21.4
   on). Hinge knot 30% (bootstrap 20-40% off, 20-30% on); slope before
   -1.7 per unit share, after +3.3 (off). Crashes fall by about 40% from
   0% to 20-30% and return to the baseline level by 50%.
2. **Loss aversion, not the change of rule, does it.** At the same
   headcount, lambda = 2.25 against the lambda = 1 control (same
   prospect-theory rule and curvature): pooled crash ratio 0.78
   (0.70-0.88), difference -0.13 per 1,000 days (-0.19 to -0.07); at 20%
   the ratio is 0.55 (0.40-0.73). Under lambda = 1 the crash rate is flat
   (0.55-0.63), volatility does not move, and the converted agents keep
   their holdings (12.9% of shares at 50% against a 12.5% headcount) and
   send an order on 93% of activations. lambda = 3 behaves like 2.25;
   lambda = 1.5 lies between.
3. **The agents leave the market (5.9 confirmed at scale).** At 50% the
   loss-averse agents are 12.5% of all agents but hold 5.6% of shares at
   the start of the window, 2.5% on average over it and 1.2% at the end,
   and send 3.4% of orders; 24% of their activations produce an order.
4. **Size of the moves.** Volatility falls steadily: ratio to lambda = 1 of
   0.89 (0.87-0.90) at 50%, pooled 0.93 (0.92-0.94); excess kurtosis 0.78
   (0.71-0.85) at 50%. By threshold (breaker off): 10% drawdowns fall
   monotonically, 4.87 to 3.57 per 1,000 days (rate ratio per 10 points
   0.94, 0.92-0.95); 20% crashes rise from 0.08 to 0.27 (negative binomial
   rate ratio 1.30, 1.13-1.49). So loss aversion removes small and
   medium falls and, at 40-50%, makes the largest ones more frequent; the
   15% count sits where the two cancel, which is the U. Mean absolute
   mispricing is unchanged up to 30% and 1.46 times the control at 50%
   (1.08-1.93). In crash windows at 50% the loss-averse agents are net
   sellers (about 15 shares a day) and fundamentalists sell about half as
   much as at 0%. The mechanism of the rise is not identified here.
5. **Circuit breaker: no detectable effect.** Breaker on minus off, pooled
   over shares: -0.023 crashes per 1,000 days (-0.052 to 0.005), ratio
   0.95 (0.89-1.01); maximum drawdown -0.0006 (-0.0018 to 0.0005);
   volatility ratio 1.000. No share level shows a difference whose CI
   excludes zero except 30% (-0.075, -0.155 to -0.010), one of six,
   consistent with chance. Halts are rare: Level 1 fires 0.75 times per
   500-day run at 0% (in half the runs) and 0.23 at 50%, Level 2 twice in
   2,400 runs, Level 3 never; halted ticks are 0.006% of the window.
6. **Robustness.** Each cell's linear rate ratio per 10 points includes 1
   (0.96-1.09); all show the same U (figure `phase6_robustness.png`).
   `halt_0` reproduces the breaker-off markets exactly (difference 0), so
   any breaker effect runs through the halt itself. Against `main_on`,
   pooled crash ratios: `halt_25` 1.13 (1.02-1.24), `halt_rest_of_day`
   1.03 (0.95-1.11), `threshold_5_10_15` 1.14 (0.99-1.30, 3.1 Level 1
   halts per run at 0%), `threshold_10_20_30` 1.05 (0.93-1.18, almost no
   halts). The `halt_25` result is the only one excluding 1, one of eight
   comparisons, unadjusted; it is reported but not interpreted.

Files: `results/phase6_*` (PROGRESS lists them).

### 6.6 What this means for the paper

The headline answers to the research question are (a) loss-averse
trend-followers lower volatility and moderate crashes up to about a third
of the trend-followers, with no further fall and more large crashes beyond
that, and (b) a circuit breaker on the NYSE pattern has no measurable
effect on crash frequency or depth in this model. Because the converted
agents largely exit, the effective treatment is smaller than the headcount
(item 3); the paper reports the holdings share next to the headcount
share, as agreed in P.5. Section 3.9 of the draft was written from 5.1 and
5.9; its numbers are consistent with item 3.

### 6.7 Tests (24 new; 273 pass, 2 skip without the S&P 500 file)

Cells against the approved design, one change per robustness cell; cell
configuration; cache keys shared exactly when the market is the same;
share 0 equal to the baseline run; holdings, order share and halt counts
on synthetic ticks; holdings denominator conserved; cache resume (only
missing seeds run, results equal a fresh run); paired effect and pooling
within seed; holdings and halts tables; fast knot bootstrap equal to the
direct computation; headline and check scopes; the dispersion rule in the
linear-only fits; the whole pipeline on a miniature design; a rerun using
only the cache.

## 2026-11-06 - Phase 7: paper figures, README and final documentation

New: `plots.py`, `tests/test_plots.py`, `figures/` (11 figures as PDF and
PNG, `captions.md`). Changed: `config.yaml` (`plots` block), `config.py`
(its validation), `README.md` (rewritten in full). The model, the
experiments and every saved result are unchanged.

### 7.1 Figures come only from saved results

* **Decision.** `plots.py` reads the CSV and JSON files in `results/` and
  nothing else. It imports no model code (tested by parsing its imports),
  so a figure cannot show a number that is not in a saved table, and all
  eleven figures redraw in about 5 seconds.
* **Alternatives.** (a) Draw the figures inside `experiments.py` from the
  in-memory results, as Phases 4 and 6 already do for quick-look plots;
  (b) rerun a small simulation inside the plotting script for the example
  paths.
* **Why.** A reader or referee can check every plotted point against a
  table, and restyling a figure never needs a rerun of a 2-3 hour
  experiment. The example price paths are already saved by Phase 4
  (`phase4_paths_main.csv`, seed 0), so (b) is not needed.
* **Basis.** Software convention.
* **Consequence.** The quick-look figures that `calibration.py` and
  `experiments.py` write to `results/` are kept, unchanged, for checking a
  run; the paper uses `figures/`. Removing them was considered and rejected
  because it would change tested Phase 4 and 6 code for no gain.

### 7.2 Fitted curves are the stored fits, not new fits

* **Decision.** The hinge curves in Figures 2 and 3 are evaluated from the
  coefficients stored in `phase4_regression_main_liquid_only.json` and
  `phase6_regression.json`. The regressions model the crash count per run
  of `D = 500` analysed days with a log link, so the plotted rate per
  1,000 days is

  `rate(s) = exp(b0 + b1 s + b2 max(s - knot, 0)) * 1000 / D`.

  `D` comes from `analysis.n_days - analysis.burn_in_days`.
* **Alternatives.** Refit in `plots.py`; draw a smoothed line through the
  means.
* **Why.** The curve on the page is then exactly the model reported in
  the text. Checked: the stored Phase 6 hinge (breaker off) gives 0.54,
  0.33 and 0.63 crashes per 1,000 days at shares 0%, 30% and 50%, against
  saved means of 0.55, 0.36 and 0.64; the Phase 4 hinge gives 0.55 at 50%
  against 0.55. A test checks that the fitted rate lies
  inside the saved interval at 50% for both breaker settings.
* **Basis.** Software convention.

### 7.3 Figure design rules

* **One y-axis per panel.** Quantities on different scales (for example
  crash rate and volatility) are separate panels, never a second axis.
* **Colour.** At most three categorical colours in a panel, taken in a
  fixed order (blue, orange, aqua) so that a series keeps its colour
  across figures: blue is the main specification or "breaker off", orange
  the alternative or "breaker on", aqua the λ = 1 control. The three were
  checked with a colour-vision-deficiency validator against a white
  background: every pair stays distinguishable under simulated colour
  blindness. Aqua has low contrast against white, so every series also
  differs by marker shape or line style and is named in a legend or a
  label; no series is identified by colour alone, and the figures remain
  readable in greyscale print. Ordered quantities (holdings at the start,
  average and end of a run, Figure 5) use three steps of one blue rather
  than three unrelated colours.
* **Uncertainty.** Error bars are the 95% seed-bootstrap intervals saved by
  Phases 4 and 6; nothing is re-estimated, except in Figure A5 (7.4).
* **Illiquid levels** (mean undefined mid-price above 2%) are open markers
  in every figure that shows them, matching the `liquid` flag in the
  tables.
* **Scales.** Figures 2(a) and A2(b) use a log y-axis because the Phase 4
  crash rate spans 0.03 to 7.5 per 1,000 days and the amplification ratio
  1 to 11; on a linear axis the flat region below 40%, which is the
  result, would be invisible. Figure A4 uses a log x-axis because a ratio
  of 0.8 and one of 1.25 are the same size of effect. All Phase 6 rate
  axes start at zero.
* **Paired effects** (Figures 4, 6a, A4) show the per-share estimates and
  the pooled estimate (black diamond) separated by a gap, as stored in the
  paired-effect tables.
* **Output.** PDF with embedded TrueType fonts (vector, editable text, what
  journals ask for) and PNG at 300 dpi; widths of 3.5 and 7 inches (single
  and double journal column); 8-point text. All in the `plots` block of
  `config.yaml`. The PDF is byte-for-byte reproducible (creation date
  removed; tested).
* **Basis.** Software and presentation convention.

### 7.4 Figure A5: the one statistic computed in `plots.py`

* **Decision.** Figure A5 averages the net order flow of each agent type
  over the crashes in `phase6_crashes_main.csv` (breaker off) at each
  loss-averse share, with mean ± 1.96 standard errors across crashes.
* **Alternatives.** A seed bootstrap (as in the saved tables); saving the
  summary table from `experiments.py`.
* **Why.** The crash-level table is already saved, so the mean is a direct
  summary of it; adding a table to Phase 6 would change finished code. The
  normal interval is simpler to state and deterministic.
* **Caveat.** Several crashes can come from one seed, so the crashes are not
  fully independent and the interval is somewhat too narrow. The figure
  describes who sells; it is not used for a test.
* **Basis.** Modelling (presentation) choice.

### 7.5 Figure A1 shows gaps where no mid-price exists

* **Decision.** Days that end with one side of the book empty have no
  closing mid-price (Phase 2, item 6) and appear as gaps in the plotted
  price, mostly at 60% trend-followers.
* **Alternative.** Carry the last defined mid forward, as the agents do
  (Phase 2, item 4).
* **Why.** The gaps are the illiquidity that the 2% flag measures; filling
  them would hide it. The caption says what the gaps are.

### 7.6 README and parameter table

`README.md` is rewritten as the public description of the project: the
research question, the main findings, the model in brief, a table of every
parameter with its value and its `config.yaml` key (including the
loss-averse parameters λ, α, β, the belief σ and the quadrature nodes, and
the breaker thresholds, halt lengths and late cut-off, which the PROGRESS
flag said were missing from the paper's Table 1), the full reproduction
pipeline with run times, the figure index, the layout and the references.
The figure captions in `figures/captions.md` are drafts for the paper.

### 7.7 Tests (12 new; 285 pass, 2 skip without the S&P 500 file)

`plots.py` imports no model code; the fitted-rate conversion on known
coefficients for the linear, quadratic and hinge forms; the stored Phase 6
hinge lies inside the saved interval at 50%; the pooled-row helper; the
crash order-flow summary on a synthetic table (mean, interval, other cells
excluded); a missing results file names the command that creates it; an
unknown figure name is refused; every figure is drawn from the saved
results, in both formats, with captions; changing a saved table changes the
figure (nothing is hard-coded); the PDF output is reproducible; every
figure lists its source files and a caption; the `plots` block is
validated.

### 7.8 Figure numbering follows the paper (approved by Gerald, 2026-11-06)

Gerald accepted the recommended split: six figures in the main text and
five in an appendix. Files are named after their number in the paper, as
IJHSR asks: `fig1_calibration_fit` to `fig6_breaker` (main text:
calibration fit, trend-follower share, headline loss-averse result, loss
aversion against the λ = 1 control, holdings, circuit breaker) and
`figA1_example_paths` to `figA5_crash_order_flow` (appendix: example
paths, crash anatomy, crash thresholds, robustness, crash-window order
flow). `captions.md` labels each by its paper number. Figure A1 keeps the
gaps on days with no closing mid-price (7.5).
