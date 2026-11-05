"""Loading and validation of ``config.yaml``.

Every model parameter lives in ``config.yaml``; code never hard-codes a
default that the file could hold. This module reads the file into plain
nested dictionaries and checks the entries each phase needs, raising
``ValueError`` with the offending key so a typo in the file is caught before
a simulation starts rather than after it has run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Read a YAML configuration file and validate the Phase 1 and 2 blocks."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{path}: top level must be a mapping")
    cfg = dict(cfg)
    validate_config(cfg)
    return cfg


def _require(block: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in block:
        raise ValueError(f"config: missing key {where}.{key}")
    return block[key]


def _number(block: Mapping[str, Any], key: str, where: str, *, minimum: float | None = None,
            strict: bool = False, integer: bool = False) -> float:
    value = _require(block, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config: {where}.{key} must be a number, got {value!r}")
    if integer and not isinstance(value, int):
        raise ValueError(f"config: {where}.{key} must be an integer, got {value!r}")
    if minimum is not None:
        if strict and value <= minimum:
            raise ValueError(f"config: {where}.{key} must be > {minimum}, got {value!r}")
        if not strict and value < minimum:
            raise ValueError(f"config: {where}.{key} must be >= {minimum}, got {value!r}")
    return value


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Check types and ranges for the blocks used so far. Later phases add
    their own checks here."""
    mm = _require(cfg, "market_mechanics", "")
    _number(mm, "tick_size", "market_mechanics", minimum=0, strict=True)
    if not isinstance(_require(mm, "allow_self_trade", "market_mechanics"), bool):
        raise ValueError("config: market_mechanics.allow_self_trade must be a bool")
    if _require(mm, "market_order_remainder", "market_mechanics") != "cancel":
        raise ValueError("config: only market_order_remainder = cancel is implemented")

    time = _require(cfg, "time", "")
    _number(time, "ticks_per_day", "time", minimum=1, integer=True)
    _number(time, "n_days", "time", minimum=1, integer=True)
    _number(time, "order_lifetime_days", "time", minimum=1, integer=True)

    fund = _require(cfg, "fundamental", "")
    _number(fund, "initial_value", "fundamental", minimum=0, strict=True)
    _number(fund, "daily_volatility", "fundamental", minimum=0)

    agents = _require(cfg, "agents", "")
    _number(agents, "initial_cash", "agents", minimum=0)
    _number(agents, "initial_shares", "agents", minimum=0, integer=True)
    _number(agents, "order_size", "agents", minimum=1, integer=True)
    for name in ("fundamentalist", "trend_follower", "noise_trader"):
        block = _require(agents, name, "agents")
        where = f"agents.{name}"
        _number(block, "count", where, minimum=0, integer=True)
        _number(block, "spread_k_max", where, minimum=0)
    _number(agents["fundamentalist"], "reversion_gain", "agents.fundamentalist", minimum=0)
    _number(agents["trend_follower"], "trend_gain", "agents.trend_follower", minimum=0)
    _number(agents["trend_follower"], "window_ticks", "agents.trend_follower", minimum=1, integer=True)
    _number(agents["noise_trader"], "return_std", "agents.noise_trader", minimum=0)
    total = sum(agents[n]["count"] for n in ("fundamentalist", "trend_follower", "noise_trader"))
    if total < 1:
        raise ValueError("config: at least one agent is required")
