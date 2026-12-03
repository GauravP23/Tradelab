from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy


class Momentum(Strategy):
    name = "momentum"
    description = "Trade the sign of trailing returns beyond a dead-zone threshold."
    defaults = {"lookback": 40, "threshold": 0.01}
    param_grid = {
        "lookback": [10, 20, 40, 80],
        "threshold": [0.0, 0.005, 0.01, 0.02],
    }

    def generate_signals(self, frame: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
        lookback = int(params["lookback"])
        threshold = float(params["threshold"])
        if lookback < 1 or threshold < 0:
            raise ValueError("invalid momentum parameters")
        close = frame["close"].to_numpy(dtype=np.float64)
        signals = np.zeros_like(close)
        if lookback >= len(close):
            return signals
        trailing = np.zeros_like(close)
        trailing[lookback:] = close[lookback:] / close[:-lookback] - 1.0
        signals[trailing > threshold] = 1.0
        signals[trailing < -threshold] = -1.0
        return signals


class BuyHold(Strategy):
    name = "buy_hold"
    description = "Always long; benchmark for opportunity-cost comparisons."
    defaults: dict[str, Any] = {}
    param_grid: dict[str, list[Any]] = {}

    def generate_signals(self, frame: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
        return np.ones(len(frame), dtype=np.float64)
