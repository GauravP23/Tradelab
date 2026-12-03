"""Rolling walk-forward validation.

For each fold the parameters are selected *only* on the in-sample window, then
applied unchanged to the next out-of-sample block. Out-of-sample returns are
stitched into a single curve so the headline metrics cannot benefit from
in-sample selection.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import BacktestConfig, CostConfig
from .data import data_hash, summarize, validate_ohlcv
from .engine.backtester import run_backtest
from .experiments import run_sweep
from .metrics import compute_metrics, metric_subset
from .strategies import get_strategy


def run_walkforward(
    frame: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list[Any]] | None = None,
    *,
    train_bars: int = 504,
    test_bars: int = 126,
    step_bars: int | None = None,
    costs: CostConfig | None = None,
    backtest: BacktestConfig | None = None,
    workers: int | None = None,
    objective: str = "sharpe",
) -> dict[str, Any]:
    frame = validate_ohlcv(frame)
    if train_bars < 20 or test_bars < 10:
        raise ValueError("train_bars must be >= 20 and test_bars >= 10")
    step = step_bars if step_bars is not None else test_bars
    if step < 1:
        raise ValueError("step_bars must be >= 1")
    strategy = get_strategy(strategy_name)
    grid_used = dict(param_grid) if param_grid is not None else dict(strategy.param_grid)
    costs = costs or CostConfig()
    backtest = backtest or BacktestConfig()
    n = len(frame)
    if n < train_bars + test_bars:
        raise ValueError(
            f"need at least {train_bars + test_bars} bars, got {n}"
        )

    starts = list(range(0, n - train_bars - test_bars + 1, step))
    if not starts:
        raise ValueError("no walk-forward folds fit in the data")
    folds: list[dict[str, Any]] = []
    oos_returns: list[np.ndarray] = []
    oos_times: list[np.ndarray] = []
    oos_traded: list[np.ndarray] = []
    oos_exposure: list[np.ndarray] = []
    oos_round_trips: list[dict[str, Any]] = []
    oos_executions: list[dict[str, Any]] = []
    benchmark_ratio = 1.0

    for fold_index, start in enumerate(starts):
        train = frame.iloc[start : start + train_bars].reset_index(drop=True)
        test = frame.iloc[start + train_bars : start + train_bars + test_bars].reset_index(drop=True)
        sweep = run_sweep(
            train,
            strategy_name,
            param_grid,
            costs=costs,
            backtest=backtest,
            workers=workers,
            objective=objective,
        )
        best = sweep["best"]
        if best is None:
            continue
        params = best["params"]
        resolved = strategy.resolved_params(params)
        test_result = run_backtest(
            test,
            strategy.signals(test, resolved),
            strategy_name=strategy_name,
            params=resolved,
            costs=costs,
            backtest=backtest,
            data_digest=data_hash(test),
        )
        oos_returns.append(test_result.returns)
        oos_times.append(np.array(test_result.timestamps, dtype=object))
        oos_traded.append(test_result.traded_notional)
        oos_exposure.append(test_result.exposures)
        oos_round_trips.extend(test_result.round_trips)
        oos_executions.extend(test_result.executions)
        benchmark_ratio *= float(test["close"].iloc[-1] / test["close"].iloc[0])

        folds.append(
            {
                "fold": fold_index,
                "train_start": str(train["timestamp"].iloc[0]),
                "train_end": str(train["timestamp"].iloc[-1]),
                "test_start": str(test["timestamp"].iloc[0]),
                "test_end": str(test["timestamp"].iloc[-1]),
                "best_params": resolved,
                "train_metrics": metric_subset(best["metrics"]),
                "test_metrics": metric_subset(test_result.metrics),
                "train_best_score": best["metrics"].get(objective),
                "test_final_equity": test_result.metrics["final_equity"],
                "warnings": test_result.warnings,
            }
        )

    if not oos_returns:
        raise RuntimeError("walk-forward produced no valid folds")

    stitched_returns = np.concatenate([np.asarray(r, dtype=np.float64) for r in oos_returns])
    equity = backtest.initial_capital * np.cumprod(1.0 + stitched_returns)
    traded = np.concatenate(oos_traded)
    exposure = np.concatenate(oos_exposure)
    times = np.concatenate(oos_times)
    oos_metrics = compute_metrics(
        equity,
        stitched_returns,
        traded,
        oos_round_trips,
        exposure,
        bars_per_year=backtest.bars_per_year,
        initial_capital=backtest.initial_capital,
        benchmark_return=float(benchmark_ratio - 1.0),
        num_executions=len(oos_executions),
        risk_free_rate=backtest.risk_free_rate,
    )

    oos_equity = backtest.initial_capital * np.cumprod(1.0 + stitched_returns)
    warnings: list[str] = []
    if len(folds) < 3:
        warnings.append("fewer than 3 folds: out-of-sample evidence is weak")
    train_scores = [
        fold["train_metrics"].get(objective)
        for fold in folds
        if fold["train_metrics"].get(objective) is not None
    ]
    if train_scores and oos_metrics.get(objective, 0.0) < 0.5 * float(np.mean(train_scores)):
        warnings.append("out-of-sample objective is less than half the in-sample mean")

    # Downsample the stitched curve for reports; metrics use the full series.
    idx = np.unique(np.linspace(0, len(equity) - 1, min(800, len(equity))).round().astype(int))
    return {
        "kind": "walkforward",
        "strategy": strategy_name,
        "objective": objective,
        "grid": {key: list(value) for key, value in grid_used.items()},
        "train_bars": train_bars,
        "test_bars": test_bars,
        "step_bars": step,
        "folds": folds,
        "oos_metrics": oos_metrics,
        "oos_series": {
            "timestamp": [str(times[i]) for i in idx],
            "equity": [float(oos_equity[i]) for i in idx],
        },
        "data": summarize(frame).to_dict(),
        "costs": costs.to_dict(),
        "backtest": backtest.to_dict(),
        "warnings": warnings,
        "num_folds": len(folds),
    }
