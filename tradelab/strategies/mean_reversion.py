from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy, rolling_mean, rolling_std


class MeanReversion(Strategy):
    name = "mean_reversion"
    description = "Fade z-score extremes and exit when price reverts toward the mean."
    defaults = {"lookback": 20, "entry_z": 2.0, "exit_z": 0.5, "allow_short": True}
    param_grid = {
        "lookback": [10, 20, 30, 50],
        "entry_z": [1.25, 1.5, 2.0, 2.5],
        "exit_z": [0.0, 0.25, 0.5, 1.0],
    }

    def generate_signals(self, frame: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
        lookback = int(params["lookback"])
        entry = float(params["entry_z"])
        exit_z = float(params["exit_z"])
        allow_short = bool(params["allow_short"])
        if lookback < 2 or entry <= 0 or exit_z < 0 or exit_z >= entry:
            raise ValueError("invalid mean-reversion parameters")
        close = frame["close"].to_numpy(dtype=np.float64)
        mean = rolling_mean(close, lookback)
        std = rolling_std(close, lookback)
        zscore = np.zeros_like(close)
        valid = (~np.isnan(mean)) & (std > 1e-12)
        zscore[valid] = (close[valid] - mean[valid]) / std[valid]

        signals = np.zeros_like(close)
        position = 0.0
        for i in range(len(close)):
            if not valid[i]:
                position = 0.0
            elif position == 0.0:
                if zscore[i] <= -entry:
                    position = 1.0
                elif allow_short and zscore[i] >= entry:
                    position = -1.0
            elif position > 0.0 and zscore[i] >= -exit_z:
                position = 0.0
            elif position < 0.0 and zscore[i] <= exit_z:
                position = 0.0
            signals[i] = position
        return signals
