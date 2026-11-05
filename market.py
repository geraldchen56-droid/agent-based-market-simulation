"""Simulation loop: fundamental value, time structure, agent activation and
recording of prices.

Phase 2 scope
-------------
* **Time.** One tick is one agent arrival. Each tick, one agent chosen
  uniformly at random (with replacement) is activated. A trading day is
  ``ticks_per_day`` consecutive ticks; day ``d`` covers ticks
  ``[d * T, (d + 1) * T)`` with ``T = ticks_per_day``.
* **Fundamental value.** ``log f`` follows a Gaussian random walk updated
  every tick with standard deviation ``daily_volatility / sqrt(T)``, so the
  variance accumulated over a day equals ``daily_volatility ** 2``.
* **Order of events within a tick t.** (1) the book clock moves to ``t`` and
  expired orders are removed; (2) the fundamental is updated; (3) one agent
  is drawn; (4) it cancels any order it still has on the book; (5) it sees a
  :class:`~agents.MarketView` and may submit one limit order with lifetime
  ``order_lifetime_days * T`` ticks; (6) fills are credited to both parties;
  (7) the mid-price is sampled and recorded (``NaN`` if a side is empty).
* **Reference price.** The last defined mid-price in price units, or the
  initial fundamental value before any mid-price has existed. Agents anchor
  on it when the mid-price is undefined, which refills the empty side.
* **Trend-follower horizons.** Each trend-follower ``i`` draws its window
  ``L_i ~ U{1, ..., max_window_days}`` days once, at initialisation, from the
  run's generator. Its moving average is the mean of the last
  ``L_i * ticks_per_day`` reference prices (fewer at the start of a run).
  The averages are read from a running prefix sum of reference prices, so
  each activation costs O(1) whatever the window.
* **Cost basis.** Endowed shares are given the initial fundamental value as
  their cost basis (``agents.endowment_cost_basis: fundamental``), or none
  (``zero``), see ``agents.Agent``.
* **Daily series.** Open = first defined mid of the day, close = last
  defined mid, high / low over defined mids. Days with no defined mid carry
  ``NaN`` (and the count of such days is reported). ``undefined_mid_ticks``
  per day and the overall fraction are recorded so the "book rarely empties"
  requirement is measured rather than assumed.

Phase 5 additions
-----------------
* **Loss-averse trend-followers.** ``agents.loss_averse.share`` of the
  trend-followers (rounded half up to a whole number of agents) are built as
  :class:`~agents.LossAverseTrendFollower` instead. Which ones is drawn from
  a second generator seeded from ``(seed, 1)``, so the main generator, and
  with it the arrival order and the fundamental path, is the same at every
  share; a share of 0 reproduces the baseline run exactly.
* **Circuit breaker.** With ``circuit_breaker.enabled`` a
  :class:`~circuit_breaker.CircuitBreaker` tests the mid-price after every
  tick against the previous day's close. On a halted tick the drawn agent's
  resting order is cancelled, as on any activation, but it submits nothing;
  expiry and the fundamental carry on as usual. Tick rows carry a
  ``halted`` flag and ``SimulationResult.halts`` lists every trigger.

Everything is driven by one ``numpy.random.Generator`` seeded from the
``seed`` argument, so a run is reproducible from ``(config, seed)``.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from agents import (Agent, Fundamentalist, LossAverseTrendFollower, MarketView, NoiseTrader,
                    TrendFollower)
from circuit_breaker import CircuitBreaker
from config import DEFAULT_CONFIG_PATH, load_config
from orderbook import OrderBook, Side, Trade


@dataclass
class SimulationResult:
    """Output of one run.

    ``ticks``: one row per tick (tick, day, fundamental, mid, best_bid,
    best_ask, n_trades, volume, bid_depth, ask_depth, agent_id, agent_type,
    order_sign, order_quantity, filled_quantity). ``order_sign`` is +1 for a
    buy order submitted at that tick, -1 for a sell and 0 for no order;
    ``order_quantity`` its size and ``filled_quantity`` how much of it traded
    at once (Phase 4 uses these for net demand by agent type).
    ``days``: one row per day (day, open, high, low, close, fundamental_close,
    n_trades, volume, undefined_mid_ticks).
    ``trades``: the book's trade log.
    ``agents``: final state per agent.
    ``summary``: scalar diagnostics (fraction of ticks with no mid-price, ...).
    ``halts``: one row per circuit-breaker trigger (empty without a breaker).
    """

    seed: int
    ticks: pd.DataFrame
    days: pd.DataFrame
    trades: pd.DataFrame
    agents: pd.DataFrame
    summary: Dict[str, float]
    halts: pd.DataFrame = field(default_factory=pd.DataFrame)


def n_loss_averse(share: float, n_trend_followers: int) -> int:
    """Number of trend-followers converted: ``share * n`` rounded half up."""
    if not 0 <= share <= 1:
        raise ValueError("loss-averse share must lie in [0, 1]")
    return int(math.floor(share * n_trend_followers + 0.5))


def build_agents(cfg: Mapping[str, Any], tick_size: float,
                 rng: Optional[np.random.Generator] = None,
                 treatment_rng: Optional[np.random.Generator] = None) -> List[Agent]:
    """Create the agent population from the ``agents`` config block.

    Agent ids are consecutive integers equal to the index in the returned
    list: fundamentalists first, then trend-followers, then noise traders.
    ``rng`` draws the trend-followers' horizons ``L_i`` (a fresh generator
    seeded with 0 is used if none is given, which only matters outside a
    :class:`Market`). ``treatment_rng`` picks which trend-followers become
    loss-averse (Phase 5); it is only used when that share is positive.
    """
    a = cfg["agents"]
    rng = np.random.default_rng(0) if rng is None else rng
    ticks_per_day = int(cfg["time"]["ticks_per_day"])
    basis_rule = a.get("endowment_cost_basis", "fundamental")
    cost_basis = float(cfg["fundamental"]["initial_value"]) if basis_rule == "fundamental" else None
    common = dict(
        cash=a["initial_cash"],
        shares=a["initial_shares"],
        order_size=a["order_size"],
        tick_size=tick_size,
        cost_basis=cost_basis,
    )
    agents: List[Agent] = []
    f = a["fundamentalist"]
    for _ in range(f["count"]):
        agents.append(Fundamentalist(len(agents), reversion_gain=f["reversion_gain"],
                                     spread_k_max=f["spread_k_max"], **common))
    t = a["trend_follower"]
    max_window_days = int(t["max_window_days"])
    # Horizons L_i ~ U{1, ..., max_window_days} days, drawn once per run.
    horizons = rng.integers(1, max_window_days + 1, size=int(t["count"]))
    la = a.get("loss_averse")
    n_la = n_loss_averse(float(la["share"]), int(t["count"])) if la else 0
    converted: set = set()
    if n_la > 0:
        treatment_rng = np.random.default_rng(0) if treatment_rng is None else treatment_rng
        converted = set(int(i) for i in treatment_rng.choice(int(t["count"]), size=n_la, replace=False))
    for j, days in enumerate(horizons):
        if j in converted:
            agents.append(LossAverseTrendFollower(
                len(agents), trend_gain=t["trend_gain"], window_ticks=int(days) * ticks_per_day,
                loss_aversion=la["loss_aversion"], alpha=la["alpha"], beta=la["beta"],
                volatility_belief=la["volatility_belief"], quadrature_nodes=la["quadrature_nodes"],
                spread_k_max=t["spread_k_max"], **common))
        else:
            agents.append(TrendFollower(len(agents), trend_gain=t["trend_gain"],
                                        window_ticks=int(days) * ticks_per_day,
                                        spread_k_max=t["spread_k_max"], **common))
    n = a["noise_trader"]
    for _ in range(n["count"]):
        agents.append(NoiseTrader(len(agents), return_std=n["return_std"],
                                  spread_k_max=n["spread_k_max"], **common))
    return agents


class Market:
    """One simulated market: order book, agents, fundamental value, clock."""

    def __init__(self, cfg: Mapping[str, Any], seed: int) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        mm = cfg["market_mechanics"]
        self.book = OrderBook(tick_size=mm["tick_size"], allow_self_trade=mm["allow_self_trade"])
        self.tick_size = self.book.tick_size

        time = cfg["time"]
        self.ticks_per_day: int = int(time["ticks_per_day"])
        self.order_lifetime_ticks: int = int(time["order_lifetime_days"]) * self.ticks_per_day
        # Noise-trader quotes may live for a shorter, fixed number of ticks
        # (agents.noise_trader.order_lifetime_ticks, Phase 3b); None keeps the
        # market-wide lifetime.
        noise_life = cfg["agents"]["noise_trader"].get("order_lifetime_ticks")
        self.noise_order_lifetime_ticks: int = (
            self.order_lifetime_ticks if noise_life is None else int(noise_life))

        fund = cfg["fundamental"]
        self.log_fundamental = math.log(float(fund["initial_value"]))
        self.fundamental_tick_std = float(fund["daily_volatility"]) / math.sqrt(self.ticks_per_day)

        self.agents = build_agents(cfg, self.tick_size, self.rng,
                                   treatment_rng=np.random.default_rng([self.seed, 1]))
        self.n_agents = len(self.agents)

        cb = cfg.get("circuit_breaker")
        self.breaker: Optional[CircuitBreaker] = (
            CircuitBreaker.from_config(cfg) if cb and cb.get("enabled", False) else None)
        self._day_last_mid: Optional[float] = None  # last defined mid of the current day

        # Prefix sums of reference prices: _ref_cumsum[n] is the sum of the
        # first n recorded reference prices, so the mean of the last w of
        # them is (_ref_cumsum[n] - _ref_cumsum[n - w]) / w.
        self._ref_cumsum: List[float] = [0.0]

        self.reference_price = float(fund["initial_value"])  # last defined mid
        self.tick = 0
        self._tick_rows: List[tuple] = []

    # -- state helpers ----------------------------------------------------

    @property
    def fundamental(self) -> float:
        return math.exp(self.log_fundamental)

    def moving_average(self, window_ticks: int) -> Optional[float]:
        """Mean of the last ``window_ticks`` reference prices (all of them if
        fewer have been recorded); ``None`` before the first tick."""
        n = len(self._ref_cumsum) - 1
        if n == 0:
            return None
        w = min(int(window_ticks), n)
        return (self._ref_cumsum[n] - self._ref_cumsum[n - w]) / w

    def _push_reference(self, price: float) -> None:
        self._ref_cumsum.append(self._ref_cumsum[-1] + price)

    def _view_for(self, agent: Agent, t: int) -> MarketView:
        window = getattr(agent, "window_ticks", None)
        return MarketView(
            tick=t,
            reference_price=self.reference_price,
            fundamental=self.fundamental,
            moving_average=None if window is None else self.moving_average(window),
        )

    def lifetime_for(self, agent: Agent) -> int:
        """Lifetime in ticks of a limit order submitted by ``agent`` now:
        noise traders use ``noise_order_lifetime_ticks``, everyone else the
        market-wide ``order_lifetime_ticks``."""
        if isinstance(agent, NoiseTrader):
            return self.noise_order_lifetime_ticks
        return self.order_lifetime_ticks

    def current_mid(self) -> Optional[float]:
        mid_ticks = self.book.mid_price_ticks()
        return None if mid_ticks is None else mid_ticks * self.tick_size

    # -- one tick ---------------------------------------------------------

    def step(self) -> None:
        """Advance the simulation by one tick (see module docstring)."""
        t = self.tick
        if t > 0 and t % self.ticks_per_day == 0:
            if self.breaker is not None:
                self.breaker.start_day(t // self.ticks_per_day, self._day_last_mid)
            self._day_last_mid = None
        self.book.advance_to(t)
        if t > 0:
            self.log_fundamental += self.fundamental_tick_std * self.rng.standard_normal()

        agent_idx = int(self.rng.integers(self.n_agents))
        agent = self.agents[agent_idx]
        for order in self.book.active_orders_for_agent(agent.agent_id):
            self.book.cancel(order.order_id)

        halted = self.breaker is not None and self.breaker.is_halted(t)
        # The moving average is over reference prices *before* this tick's
        # action, so the signal uses only information already in the market.
        # During a halt the agent has cancelled its order and submits nothing.
        intent = None if halted else agent.decide(self._view_for(agent, t), self.rng)
        trades: tuple = ()
        order_sign, order_qty, filled_qty = 0, 0, 0
        if intent is not None:
            result = self.book.submit_limit(
                agent.agent_id, intent.side, intent.price_ticks, intent.quantity,
                lifetime_ticks=self.lifetime_for(agent),
            )
            agent.n_orders += 1
            trades = result.trades
            self._apply_fills(trades)
            order_sign = 1 if intent.side is Side.BUY else -1
            order_qty = int(intent.quantity)
            filled_qty = int(result.filled_quantity)

        mid = self.current_mid()
        if mid is not None:
            self.reference_price = mid
            self._day_last_mid = mid
        self._push_reference(self.reference_price)
        if self.breaker is not None:
            self.breaker.check(t, mid)

        bb, ba = self.book.best_bid(), self.book.best_ask()
        self._tick_rows.append((
            t, t // self.ticks_per_day, self.fundamental,
            math.nan if mid is None else mid,
            math.nan if bb is None else bb * self.tick_size,
            math.nan if ba is None else ba * self.tick_size,
            len(trades), sum(tr.quantity for tr in trades),
            self.book.bids.total_quantity, self.book.asks.total_quantity,
            agent.agent_id, agent.type_name, order_sign, order_qty, filled_qty, halted,
        ))
        self.tick = t + 1

    def _apply_fills(self, trades: tuple) -> None:
        for tr in trades:
            price = tr.price_ticks * self.tick_size
            self.agents[tr.buyer_agent_id].on_fill(Side.BUY, price, tr.quantity)
            self.agents[tr.seller_agent_id].on_fill(Side.SELL, price, tr.quantity)

    # -- whole run --------------------------------------------------------

    def run(self, n_days: Optional[int] = None) -> SimulationResult:
        n_days = int(self.cfg["time"]["n_days"] if n_days is None else n_days)
        if n_days < 1:
            raise ValueError("n_days must be >= 1")
        for _ in range(n_days * self.ticks_per_day):
            self.step()
        return self.collect()

    def collect(self) -> SimulationResult:
        """Assemble the result tables from everything recorded so far."""
        ticks = pd.DataFrame(self._tick_rows, columns=[
            "tick", "day", "fundamental", "mid", "best_bid", "best_ask",
            "n_trades", "volume", "bid_depth", "ask_depth", "agent_id", "agent_type",
            "order_sign", "order_quantity", "filled_quantity", "halted",
        ])
        days = _daily_table(ticks)
        trades = self.book.trades_to_dataframe()
        last_price = self.reference_price
        agents = pd.DataFrame([
            dict(agent_id=ag.agent_id, agent_type=ag.type_name, cash=ag.cash, shares=ag.shares,
                 avg_cost=ag.avg_cost, wealth=ag.wealth(last_price),
                 n_orders=ag.n_orders, n_fills=ag.n_fills)
            for ag in self.agents
        ])
        n_ticks = len(ticks)
        summary = {
            "n_ticks": float(n_ticks),
            "n_days": float(len(days)),
            "undefined_mid_fraction": float(ticks["mid"].isna().mean()) if n_ticks else math.nan,
            "days_without_close": float(days["close"].isna().sum()) if len(days) else math.nan,
            "n_trades": float(len(trades)),
            "mean_bid_depth": float(ticks["bid_depth"].mean()) if n_ticks else math.nan,
            "mean_ask_depth": float(ticks["ask_depth"].mean()) if n_ticks else math.nan,
            "halted_tick_fraction": float(ticks["halted"].mean()) if n_ticks else math.nan,
        }
        events = [] if self.breaker is None else self.breaker.events
        halts = pd.DataFrame([vars(e) for e in events], columns=[
            "level", "tick", "day", "mid", "reference", "halt_start", "halt_end"])
        if self.breaker is not None:
            for i in range(len(self.breaker.levels)):
                summary[f"n_halts_level{i + 1}"] = float((halts["level"] == i + 1).sum())
        return SimulationResult(self.seed, ticks, days, trades, agents, summary, halts)


def _daily_table(ticks: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tick rows into one row per day."""
    if ticks.empty:
        return pd.DataFrame(columns=["day", "open", "high", "low", "close", "fundamental_close",
                                     "n_trades", "volume", "undefined_mid_ticks"])
    g = ticks.groupby("day", sort=True)
    days = pd.DataFrame({
        "open": g["mid"].first(),  # first non-NaN mid of the day
        "high": g["mid"].max(),
        "low": g["mid"].min(),
        "close": g["mid"].last(),  # last non-NaN mid of the day
        "fundamental_close": g["fundamental"].last(),
        "n_trades": g["n_trades"].sum(),
        "volume": g["volume"].sum(),
        "undefined_mid_ticks": g["mid"].apply(lambda s: int(s.isna().sum())),
    })
    return days.reset_index()


def run_simulation(cfg: Mapping[str, Any], seed: int, n_days: Optional[int] = None) -> SimulationResult:
    """Convenience wrapper: build a market and run it."""
    return Market(cfg, seed).run(n_days)


def plot_price_path(result: SimulationResult, path: Path | str) -> None:
    """Save a two-panel figure: daily close and fundamental; daily volume."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = result.days
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(days["day"], days["close"], lw=0.9, label="Daily close (mid-price)")
    ax1.plot(days["day"], days["fundamental_close"], lw=0.9, ls="--", label="Fundamental value")
    ax1.set_ylabel("Price")
    ax1.legend(loc="best", frameon=False)
    ax1.set_title(f"Sample price path, seed {result.seed} "
                  f"(undefined mid {100 * result.summary['undefined_mid_fraction']:.2f}% of ticks)")
    ax2.bar(days["day"], days["volume"], width=1.0, color="grey")
    ax2.set_ylabel("Volume")
    ax2.set_xlabel("Day")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run one market simulation.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--days", type=int, default=None, help="override time.n_days")
    parser.add_argument("--plot", default=None, help="save a price-path figure to this file")
    parser.add_argument("--csv-dir", default=None, help="write tick/day/trade/agent CSVs here")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    result = run_simulation(cfg, args.seed, args.days)
    for key, value in result.summary.items():
        print(f"{key}: {value:.4f}")
    if args.plot:
        plot_price_path(result, args.plot)
        print(f"figure written to {args.plot}")
    if args.csv_dir:
        out = Path(args.csv_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("ticks", "days", "trades", "agents"):
            getattr(result, name).to_csv(out / f"{name}_seed{result.seed}.csv", index=False)
        print(f"CSVs written to {out}")


if __name__ == "__main__":
    main()
