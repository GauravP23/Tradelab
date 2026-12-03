"""Strategy interface.

Signals are *target positions* in {-1, 0, +1} produced for every bar using only
information available up to that bar. The execution engine applies latency, so a
signal computed at bar ``t`` can never fill at bar ``t``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class Strategy(ABC):
    name: str
    description: str = ""
    param_grid: dict[str, list[Any]] = {}
    defaults: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

    @abstractmethod
    def generate_signals(self, frame: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
        """Return a float array of target positions, same length as ``frame``."""

    def resolved_params(self, params: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(self.defaults)
        if params:
            merged.update(params)
        unknown = set(merged) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameters {sorted(unknown)}")
        return merged

    def signals(self, frame: pd.DataFrame, params: dict[str, Any] | None = None) -> np.ndarray:
        resolved = self.resolved_params(params)
        out = np.asarray(self.generate_signals(frame, resolved), dtype=np.float64)
        if len(out) != len(frame):
            raise ValueError(f"{self.name}: signal length {len(out)} != bars {len(frame)}")
        if not np.all(np.isin(out, (-1.0, 0.0, 1.0))):
            raise ValueError(f"{self.name}: signals must be -1, 0 or 1")
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "defaults": dict(self.defaults),
            "param_grid": {k: list(v) for k, v in self.param_grid.items()},
        }


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean with NaN warm-up (reference implementation, no pandas)."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    if window > len(values):
        return out
    cumulative = np.cumsum(values)
    out[window - 1 :] = (
        cumulative[window - 1 :] - np.concatenate(([0.0], cumulative[:-window]))
    ) / window
    return out


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mean = rolling_mean(values, window)
    mean_sq = rolling_mean(values * values, window)
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(variance)


def simple_returns(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    out[1:] = values[1:] / values[:-1] - 1.0
    return out
