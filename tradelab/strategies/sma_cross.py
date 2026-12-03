from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy, rolling_mean


class SmaCross(Strategy):
    name = "sma_cross"
    description = "Long when fast SMA is above slow SMA, short when below."
    defaults = {"fast": 20, "slow": 60}
    param_grid = {
        "fast": [5, 10, 20, 30],
        "slow": [40, 60, 90, 120],
    }

    def generate_signals(self, frame: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
        fast = int(params["fast"])
        slow = int(params["slow"])
        if fast >= slow:
            raise ValueError("fast window must be smaller than slow window")
        close = frame["close"].to_numpy(dtype=np.float64)
        fast_ma = rolling_mean(close, fast)
        slow_ma = rolling_mean(close, slow)
        signals = np.zeros_like(close)
        valid = ~np.isnan(slow_ma)
        signals[valid & (fast_ma > slow_ma)] = 1.0
        signals[valid & (fast_ma < slow_ma)] = -1.0
        return signals
