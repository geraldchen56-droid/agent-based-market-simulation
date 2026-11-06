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


def _halt_ticks_ok(value: Any) -> bool:
    return value == "rest_of_day" or (isinstance(value, int) and not isinstance(value, bool) and value >= 0)


def _validate_breaker(cb: Mapping[str, Any], ticks_per_day: int) -> None:
    """Check the ``circuit_breaker`` block (Phase 5)."""
    if not isinstance(_require(cb, "enabled", "circuit_breaker"), bool):
        raise ValueError("config: circuit_breaker.enabled must be true or false")
    cut = _number(cb, "late_cutoff_ticks", "circuit_breaker", minimum=0, integer=True)
    if cut >= ticks_per_day:
        raise ValueError("config: circuit_breaker.late_cutoff_ticks must be < time.ticks_per_day")
    levels = _require(cb, "levels", "circuit_breaker")
    if not isinstance(levels, list) or not levels:
        raise ValueError("config: circuit_breaker.levels must be a non-empty list")
    previous = 0.0
    for i, lv in enumerate(levels):
        where = f"circuit_breaker.levels[{i}]"
        if not isinstance(lv, Mapping):
            raise ValueError(f"config: {where} must be a mapping")
        d = _number(lv, "decline", where, minimum=0, strict=True)
        if d >= 1 or d <= previous:
            raise ValueError("config: circuit_breaker declines must lie in (0, 1) and increase by level")
        previous = d
        if not _halt_ticks_ok(_require(lv, "halt_ticks", where)):
            raise ValueError(f"config: {where}.halt_ticks must be a non-negative integer or rest_of_day")
        if not isinstance(_require(lv, "late_cutoff", where), bool):
            raise ValueError(f"config: {where}.late_cutoff must be true or false")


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
    _number(agents["trend_follower"], "max_window_days", "agents.trend_follower", minimum=1, integer=True)
    if agents.get("endowment_cost_basis", "fundamental") not in ("fundamental", "zero"):
        raise ValueError("config: agents.endowment_cost_basis must be 'fundamental' or 'zero'")
    _number(agents["noise_trader"], "return_std", "agents.noise_trader", minimum=0)
    if agents["noise_trader"].get("order_lifetime_ticks") is not None:
        _number(agents["noise_trader"], "order_lifetime_ticks", "agents.noise_trader", minimum=1, integer=True)
    total = sum(agents[n]["count"] for n in ("fundamentalist", "trend_follower", "noise_trader"))
    if total < 1:
        raise ValueError("config: at least one agent is required")
    if "loss_averse" in agents:
        la = agents["loss_averse"]
        where = "agents.loss_averse"
        share = _number(la, "share", where, minimum=0)
        if share > 1:
            raise ValueError("config: agents.loss_averse.share must be <= 1")
        for key in ("loss_aversion", "alpha", "beta", "volatility_belief"):
            _number(la, key, where, minimum=0, strict=True)
        _number(la, "quadrature_nodes", where, minimum=2, integer=True)

    if "circuit_breaker" in cfg:
        _validate_breaker(cfg["circuit_breaker"], int(time["ticks_per_day"]))

    # Phase 3 blocks are optional for the market itself but validated when present.
    if "analysis" in cfg:
        an = cfg["analysis"]
        n_days = _number(an, "n_days", "analysis", minimum=2, integer=True)
        burn = _number(an, "burn_in_days", "analysis", minimum=0, integer=True)
        if burn >= n_days:
            raise ValueError("config: analysis.burn_in_days must be < analysis.n_days")
        for b in _require(an, "burn_in_check_days", "analysis"):
            if isinstance(b, bool) or not isinstance(b, int) or b < 0 or b >= n_days:
                raise ValueError("config: analysis.burn_in_check_days must be integers in [0, n_days)")
        crash = _require(an, "crash", "analysis")
        thr = _number(crash, "threshold", "analysis.crash", minimum=0, strict=True)
        if thr >= 1:
            raise ValueError("config: analysis.crash.threshold must be < 1")
        _number(crash, "window_days", "analysis.crash", minimum=2, integer=True)
        for t in _require(crash, "robustness_thresholds", "analysis.crash"):
            if not isinstance(t, (int, float)) or not 0 < t < 1:
                raise ValueError("config: analysis.crash.robustness_thresholds must lie in (0, 1)")
        frac = _number(an, "hill_tail_fraction", "analysis", minimum=0, strict=True)
        if frac >= 1:
            raise ValueError("config: analysis.hill_tail_fraction must be < 1")
    if "calibration" in cfg:
        cal = cfg["calibration"]
        _number(cal, "n_seeds", "calibration", minimum=1, integer=True)
        rd = _require(cal, "real_data", "calibration")
        for key in ("path", "start", "end"):
            if not isinstance(_require(rd, key, "calibration.real_data"), str):
                raise ValueError(f"config: calibration.real_data.{key} must be a string")
        bs = _require(cal, "bootstrap", "calibration")
        _number(bs, "block_length", "calibration.bootstrap", minimum=1, integer=True)
        _number(bs, "n_boot", "calibration.bootstrap", minimum=1, integer=True)
        _number(bs, "seed", "calibration.bootstrap", minimum=0, integer=True)
        _number(cal, "max_undefined_mid", "calibration", minimum=0)
        _number(cal, "penalty_scale", "calibration", minimum=0)
        grid = _require(cal, "grid", "calibration")
        for name in ("reversion_gain", "trend_gain", "noise_return_std", "max_window_days"):
            values = _require(grid, name, "calibration.grid")
            if not isinstance(values, list) or not values:
                raise ValueError(f"config: calibration.grid.{name} must be a non-empty list")
            for v in values:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                    raise ValueError(f"config: calibration.grid.{name} values must be positive numbers")
                if name == "max_window_days" and not isinstance(v, int):
                    raise ValueError("config: calibration.grid.max_window_days values must be integers")
        nm = _require(cal, "nelder_mead", "calibration")
        steps = _require(nm, "initial_step", "calibration.nelder_mead")
        if not isinstance(steps, list) or len(steps) != 4:
            raise ValueError("config: calibration.nelder_mead.initial_step must have four entries")
        _number(nm, "max_evaluations", "calibration.nelder_mead", minimum=1, integer=True)
        _number(nm, "xatol", "calibration.nelder_mead", minimum=0, strict=True)
        _number(nm, "fatol", "calibration.nelder_mead", minimum=0, strict=True)
    if "experiments" in cfg and "loss_aversion" in cfg["experiments"]:
        lx = cfg["experiments"]["loss_aversion"]
        where = "experiments.loss_aversion"
        _number(lx, "n_seeds", where, minimum=1, integer=True)
        for v in _require(lx, "shares", where):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ValueError(f"config: {where}.shares must lie in [0, 1]")
        rob = _require(lx, "robustness", where)
        for v in _require(rob, "loss_aversion", f"{where}.robustness"):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f"config: {where}.robustness.loss_aversion values must be positive")
        for v in _require(rob, "halt_ticks", f"{where}.robustness"):
            if not _halt_ticks_ok(v):
                raise ValueError(f"config: {where}.robustness.halt_ticks values must be >= 0 or rest_of_day")
        _number(rob, "n_seeds", f"{where}.robustness", minimum=1, integer=True)
        _number(rob, "control_n_seeds", f"{where}.robustness", minimum=1, integer=True)
        for d in _require(rob, "thresholds", f"{where}.robustness"):
            if (not isinstance(d, list) or not d
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 1 for x in d)
                    or list(d) != sorted(d)):
                raise ValueError(f"config: {where}.robustness.thresholds must be increasing lists in (0, 1)")
        if not isinstance(_require(lx, "breaker", where), list) or not lx["breaker"]:
            raise ValueError(f"config: {where}.breaker must be a non-empty list of booleans")
        _number(lx, "chunk", where, minimum=1, integer=True)
    if "experiments" in cfg:
        ex = _require(cfg["experiments"], "trend_follower_share", "experiments")
        where = "experiments.trend_follower_share"
        _number(ex, "n_seeds", where, minimum=1, integer=True)
        for name in ("main", "robustness"):
            sweep = _require(ex, name, where)
            if _require(sweep, "replace", f"{where}.{name}") not in ("fundamentalist", "noise_trader"):
                raise ValueError(f"config: {where}.{name}.replace must be 'fundamentalist' or 'noise_trader'")
            shares = _require(sweep, "shares", f"{where}.{name}")
            if not isinstance(shares, list) or not shares:
                raise ValueError(f"config: {where}.{name}.shares must be a non-empty list")
            for v in shares:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                    raise ValueError(f"config: {where}.{name}.shares must lie in [0, 1]")
            if "exclude_illiquid" in sweep and not isinstance(sweep["exclude_illiquid"], bool):
                raise ValueError(f"config: {where}.{name}.exclude_illiquid must be true or false")
        bs = _require(ex, "bootstrap", where)
        _number(bs, "n_boot", f"{where}.bootstrap", minimum=1, integer=True)
        _number(bs, "seed", f"{where}.bootstrap", minimum=0, integer=True)
        _number(ex, "knot_bootstrap", where, minimum=1, integer=True)
        _number(ex, "overdispersion_limit", where, minimum=0)
        _number(ex, "stylised_fact_tolerance_se", where, minimum=0)
        _number(ex, "example_seed", where, minimum=0, integer=True)
        if not isinstance(_require(ex, "example_shares", where), list):
            raise ValueError(f"config: {where}.example_shares must be a list")

    if "plots" in cfg:
        pl = cfg["plots"]
        for key in ("results_dir", "output_dir"):
            if not isinstance(_require(pl, key, "plots"), str) or not pl[key]:
                raise ValueError(f"config: plots.{key} must be a folder name")
        fmts = _require(pl, "formats", "plots")
        if (not isinstance(fmts, list) or not fmts
                or any(f not in ("pdf", "png", "svg", "eps") for f in fmts)):
            raise ValueError("config: plots.formats must be a non-empty list of pdf, png, svg, eps")
        _number(pl, "png_dpi", "plots", minimum=72, integer=True)
        _number(pl, "width_single_in", "plots", minimum=0, strict=True)
        _number(pl, "width_double_in", "plots", minimum=0, strict=True)
        _number(pl, "font_size", "plots", minimum=4)
