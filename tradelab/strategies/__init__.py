"""Built-in strategy registry."""
from __future__ import annotations

from typing import Any

from .base import Strategy, rolling_mean, rolling_std, simple_returns
from .mean_reversion import MeanReversion
from .momentum import BuyHold, Momentum
from .sma_cross import SmaCross

_STRATEGIES: dict[str, Strategy] = {
    cls.name: cls() for cls in (SmaCross, MeanReversion, Momentum, BuyHold)
}


def get_strategy(name: str) -> Strategy:
    try:
        return _STRATEGIES[name]
    except KeyError as exc:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(_STRATEGIES)}") from exc


def list_strategies() -> list[dict[str, Any]]:
    return [strategy.metadata() for strategy in _STRATEGIES.values()]


__all__ = [
    "Strategy",
    "SmaCross",
    "MeanReversion",
    "Momentum",
    "BuyHold",
    "get_strategy",
    "list_strategies",
    "rolling_mean",
    "rolling_std",
    "simple_returns",
]
