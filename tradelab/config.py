"""Configuration objects and reproducibility helpers for TradeLab."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def canonical_json(payload: Any) -> str:
    """Stable JSON serialisation used for hashing and report manifests."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint(payload: Any) -> str:
    """SHA-256 of the canonical representation of a configuration payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class CostConfig:
    """Execution frictions applied to every simulated fill."""

    commission_bps: float = 1.0
    slippage_bps: float = 2.0
    latency_bars: int = 1

    def __post_init__(self) -> None:
        if self.commission_bps < 0 or self.slippage_bps < 0:
            raise ValueError("commission_bps and slippage_bps must be >= 0")
        if self.latency_bars < 0:
            raise ValueError("latency_bars must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestConfig:
    """Portfolio-level assumptions for a single simulation."""

    initial_capital: float = 100_000.0
    leverage: float = 1.0
    allow_short: bool = True
    bars_per_year: float = 252.0
    risk_free_rate: float = 0.0
    max_position_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0 < self.leverage <= 10:
            raise ValueError("leverage must be in (0, 10]")
        if not 0 < self.max_position_fraction <= 1:
            raise ValueError("max_position_fraction must be in (0, 1]")
        if self.bars_per_year <= 0:
            raise ValueError("bars_per_year must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "params": dict(self.params)}


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything needed to reproduce one backtest."""

    strategy: StrategyConfig
    costs: CostConfig = field(default_factory=CostConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    data_path: str = ""
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.to_dict(),
            "costs": self.costs.to_dict(),
            "backtest": self.backtest.to_dict(),
            "data_path": self.data_path,
            "seed": self.seed,
        }

    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())


def environment_manifest() -> dict[str, Any]:
    """Runtime details embedded in every report."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "created_at": utc_now(),
    }


def parse_config_dict(payload: dict[str, Any]) -> ExperimentConfig:
    """Build an ExperimentConfig from a JSON-style dictionary."""
    strategy = payload.get("strategy", {})
    if isinstance(strategy, str):
        strategy = {"name": strategy, "params": {}}
    return ExperimentConfig(
        strategy=StrategyConfig(
            name=strategy["name"], params=dict(strategy.get("params", {}))
        ),
        costs=CostConfig(**payload.get("costs", {})),
        backtest=BacktestConfig(**payload.get("backtest", {})),
        data_path=payload.get("data_path", ""),
        seed=int(payload.get("seed", 42)),
    )


def load_config(path: str) -> ExperimentConfig:
    from pathlib import Path

    return parse_config_dict(json.loads(Path(path).read_text()))
