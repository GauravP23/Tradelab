"""Parameter sweeps and parallel experiment execution.

Each configuration is independent and deterministic. With ``workers > 1`` runs
are dispatched to a process pool; results are re-ordered by the canonical grid
order so parallel and sequential sweeps are byte-for-byte comparable.
"""
from __future__ import annotations

import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import BacktestConfig, CostConfig
from .data import data_hash, summarize, validate_ohlcv
from .engine import run_backtest
from .metrics import metric_subset
from .strategies import get_strategy

OBJECTIVES = ("sharpe", "sortino", "calmar", "total_return", "cagr")


def iter_grid(grid: dict[str, Iterable[Any]]) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    keys = sorted(grid)
    values = [list(grid[key]) for key in keys]
    if any(len(v) == 0 for v in values):
        raise ValueError("parameter grid contains an empty list")
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def default_workers(requested: int | None = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError("workers must be >= 1")
        return requested
    return max(1, min(8, (os.cpu_count() or 1)))


def _score(metrics: dict[str, Any], objective: str) -> tuple[float, float, float]:
    primary = metrics.get(objective, 0.0)
    if not isinstance(primary, (int, float)) or not math.isfinite(primary):
        primary = -1e18
    drawdown = metrics.get("max_drawdown", -1.0)
    turnover = metrics.get("turnover", 0.0)
    return (float(primary), float(drawdown), -float(turnover))


def rank_runs(runs: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    return sorted(
        runs,
        key=lambda run: _score(run["metrics"], objective),
        reverse=True,
    )


def _worker(payload: dict[str, Any]) -> dict[str, Any]:
    frame = payload["frame"]
    result = run_backtest(
        frame,
        payload["signals"],
        strategy_name=payload["strategy"],
        params=payload["params"],
        costs=payload["costs"],
        backtest=payload["backtest"],
        data_digest=payload["data_hash"],
    )
    return result.to_dict(include_series=False, include_trades=False)


def run_sweep(
    frame: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list[Any]] | None = None,
    *,
    costs: CostConfig | None = None,
    backtest: BacktestConfig | None = None,
    workers: int | None = None,
    objective: str = "sharpe",
    strategy_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every parameter combination under identical market conditions."""
    frame = validate_ohlcv(frame)
    strategy = get_strategy(strategy_name)
    costs = costs or CostConfig()
    backtest = backtest or BacktestConfig()
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    grid = dict(param_grid) if param_grid is not None else dict(strategy.param_grid)
    unknown = set(grid) - set(strategy.defaults)
    if unknown:
        raise ValueError(f"{strategy_name}: grid keys not accepted: {sorted(unknown)}")
    if not grid:
        grid = {}
    combos = iter_grid(grid)
    # Validate every combination once, up front.
    resolved = [strategy.resolved_params({**(strategy_params or {}), **combo}) for combo in combos]
    signals = [strategy.signals(frame, params) for params in resolved]
    digest = data_hash(frame)
    worker_count = default_workers(workers)

    payloads = [
        {
            "frame": frame,
            "signals": signal,
            "strategy": strategy_name,
            "params": params,
            "costs": costs,
            "backtest": backtest,
            "data_hash": digest,
        }
        for signal, params in zip(signals, resolved)
    ]

    if worker_count > 1 and len(payloads) > 1:
        with ProcessPoolExecutor(max_workers=min(worker_count, len(payloads))) as pool:
            runs = list(pool.map(_worker, payloads))
    else:
        runs = [_worker(payload) for payload in payloads]

    ranked = rank_runs(runs, objective)
    best = ranked[0] if ranked else None
    summary = summarize(frame)
    return {
        "kind": "sweep",
        "strategy": strategy_name,
        "objective": objective,
        "grid": {key: list(value) for key, value in grid.items()},
        "runs": ranked,
        "best": best,
        "data": summary.to_dict(),
        "costs": costs.to_dict(),
        "backtest": backtest.to_dict(),
        "workers": worker_count,
        "num_runs": len(runs),
        "metrics_summary": _dispersion(runs, objective),
    }


def _dispersion(runs: list[dict[str, Any]], objective: str) -> dict[str, float]:
    values = np.array(
        [float(run["metrics"].get(objective, np.nan)) for run in runs], dtype=np.float64
    )
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def evaluate(
    frame: pd.DataFrame,
    strategy_name: str,
    params: dict[str, Any] | None = None,
    *,
    costs: CostConfig | None = None,
    backtest: BacktestConfig | None = None,
) -> dict[str, Any]:
    frame = validate_ohlcv(frame)
    strategy = get_strategy(strategy_name)
    resolved = strategy.resolved_params(params)
    result = run_backtest(
        frame,
        strategy.signals(frame, resolved),
        strategy_name=strategy_name,
        params=resolved,
        costs=costs,
        backtest=backtest,
        data_digest=data_hash(frame),
    )
    return result.to_dict()


def top_runs(sweep: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    return [
        {"params": run["params"], "metrics": metric_subset(run["metrics"])}
        for run in sweep.get("runs", [])[:limit]
    ]
