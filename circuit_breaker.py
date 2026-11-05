"""Market-wide circuit breaker modelled on NYSE Rule 7.12 (Phase 5).

Specification (DESIGN_LOG "Phase 5 specification" P.3 and "Phase 5 build"):

* **Reference price.** The previous trading day's close, the last defined
  mid-price of day ``d - 1``. On day 0 it is the initial fundamental value.
  If a day ends with no defined mid-price, the reference is carried over.
* **Levels.** Each level is a fall ``decline`` below the reference. Level 1
  (7%) and Level 2 (13%) halt trading for ``halt_ticks`` ticks (4 in the main
  specification: a 15-minute halt is 15/390 of a 6.5-hour day, 3.8 ticks of
  a 100-tick day, rounded to 4). Level 3 (20%) halts for the rest of the day.
* **Late-day cut-off.** A level with ``late_cutoff`` (Levels 1 and 2) cannot
  fire in the last ``late_cutoff_ticks`` ticks of the day (9 ticks: the
  NYSE 3:25 p.m. cut-off is 35 minutes before the close, 35/390 of a day).
* **Once a day.** Each level fires at most once per day.
* **Trigger.** The mid-price is tested after every tick, including ticks
  inside a halt; ticks with an undefined mid are not tested. If one tick's
  mid is below several untriggered levels, all of them fire together and the
  longest of their halts applies.
* **Halt.** A level that fires after tick ``t`` halts ticks ``t + 1`` to
  ``t + halt_ticks``. A halt never runs past the end of the day, and a new
  halt that ends later than the current one extends it. ``halt_ticks = 0``
  records the trigger without halting.

The class only keeps the breaker's state; :class:`market.Market` asks it
whether a tick is halted and reports each tick's mid-price to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional


@dataclass(frozen=True)
class BreakerLevel:
    """One level: fire when ``mid <= reference * (1 - decline)``.

    ``halt_ticks`` is the halt length in ticks, or ``None`` for the rest of
    the day. ``late_cutoff`` stops the level firing near the close.
    """

    decline: float
    halt_ticks: Optional[int]
    late_cutoff: bool


@dataclass(frozen=True)
class HaltEvent:
    """A level firing: when, why and which ticks it halts."""

    level: int  # 1-based
    tick: int
    day: int
    mid: float
    reference: float
    halt_start: int  # first halted tick (tick + 1)
    halt_end: int  # last halted tick; halt_end < halt_start means no halt


def levels_from_config(block: Mapping[str, Any]) -> List[BreakerLevel]:
    """Build the levels from the ``circuit_breaker.levels`` config list."""
    levels = []
    for item in block["levels"]:
        halt = item["halt_ticks"]
        levels.append(BreakerLevel(
            decline=float(item["decline"]),
            halt_ticks=None if halt == "rest_of_day" else int(halt),
            late_cutoff=bool(item["late_cutoff"]),
        ))
    return levels


class CircuitBreaker:
    """State of the market-wide breaker over one run."""

    def __init__(self, levels: List[BreakerLevel], ticks_per_day: int,
                 late_cutoff_ticks: int, initial_reference: float) -> None:
        if not levels:
            raise ValueError("at least one breaker level is required")
        declines = [lv.decline for lv in levels]
        if any(not 0 < d < 1 for d in declines) or declines != sorted(declines):
            raise ValueError("breaker declines must lie in (0, 1) and increase by level")
        if ticks_per_day < 1 or not 0 <= late_cutoff_ticks < ticks_per_day:
            raise ValueError("invalid ticks_per_day or late_cutoff_ticks")
        if initial_reference <= 0:
            raise ValueError("initial_reference must be positive")
        self.levels = list(levels)
        self.ticks_per_day = int(ticks_per_day)
        self.late_cutoff_ticks = int(late_cutoff_ticks)
        self.reference = float(initial_reference)
        self.day = 0
        self._fired_today = [False] * len(self.levels)
        self._halt_start = 0  # current or last halt: ticks _halt_start .. _halt_end
        self._halt_end = -1  # -1 = no halt yet
        self.events: List[HaltEvent] = []

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "CircuitBreaker":
        block = cfg["circuit_breaker"]
        return cls(levels_from_config(block), int(cfg["time"]["ticks_per_day"]),
                   int(block["late_cutoff_ticks"]), float(cfg["fundamental"]["initial_value"]))

    def start_day(self, day: int, previous_close: Optional[float]) -> None:
        """Begin day ``day``: the reference becomes ``previous_close`` (kept if
        ``None``) and every level can fire again."""
        self.day = int(day)
        if previous_close is not None and previous_close > 0:
            self.reference = float(previous_close)
        self._fired_today = [False] * len(self.levels)

    def is_halted(self, tick: int) -> bool:
        """True if no orders may be submitted at ``tick``."""
        return self._halt_start <= tick <= self._halt_end

    def check(self, tick: int, mid: Optional[float]) -> List[HaltEvent]:
        """Test the mid-price after ``tick``; return the levels that fired."""
        if mid is None:
            return []
        position = tick % self.ticks_per_day
        day_end = tick - position + self.ticks_per_day - 1
        late = position >= self.ticks_per_day - self.late_cutoff_ticks
        fired: List[HaltEvent] = []
        for i, lv in enumerate(self.levels):
            if self._fired_today[i] or (lv.late_cutoff and late):
                continue
            if mid > self.reference * (1.0 - lv.decline) + 1e-12:
                continue
            self._fired_today[i] = True
            end = day_end if lv.halt_ticks is None else min(tick + lv.halt_ticks, day_end)
            fired.append(HaltEvent(level=i + 1, tick=tick, day=self.day, mid=float(mid),
                                   reference=self.reference, halt_start=tick + 1, halt_end=end))
            if end >= tick + 1:
                if self._halt_end < tick + 1:  # no halt running: a new one starts
                    self._halt_start = tick + 1
                self._halt_end = max(self._halt_end, end)
        self.events.extend(fired)
        return fired
