"""Performance analytics with an optional C++ acceleration kernel.

The Python implementation is the reference. When the compiled extension
``tradelab._tradelab_cpp`` is importable, the core risk statistics are computed
by C++ and the engine is recorded in every report for auditability.
"""
from __future__ import annotations

import math
import os
from typing import Any, Sequence

import numpy as np

try:  # optional compiled accelerator
    from . import _tradelab_cpp as _native
except Exception:  # pragma: no cover - depends on local build
    _native = None


def native_available() -> bool:
    return _native is not None and not os.environ.get("TRADELAB_DISABLE_CPP")


def native_version() -> str | None:
    if _native is None:
        return None
    try:
        return str(_native.version())
    except Exception:
        return "unknown"


def _python_stats(equity: np.ndarray, bars_per_year: float, risk_free_rate: float) -> dict[str, float]:
    n = len(equity)
    if n < 2:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "annualized_volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
        }
    returns = equity[1:] / equity[:-1] - 1.0
    years = (n - 1) / bars_per_year
    ratio = equity[-1] / equity[0]
    total_return = ratio - 1.0
    cagr = ratio ** (1.0 / years) - 1.0 if years > 0 and ratio > 0 else -1.0
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    mean = float(np.mean(returns)) - risk_free_rate / bars_per_year
    annualized_vol = std * math.sqrt(bars_per_year)
    sharpe = mean / std * math.sqrt(bars_per_year) if std > 1e-15 else 0.0
    peaks = np.maximum.accumulate(equity)
    drawdowns = equity / peaks - 1.0
    max_drawdown = float(np.min(drawdowns))
    calmar = cagr / abs(max_drawdown) if max_drawdown < -1e-15 else 0.0
    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annualized_volatility": float(annualized_vol),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown,
        "calmar": float(calmar),
    }


def _round_trip_stats(round_trips: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not round_trips:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_trade_return": 0.0,
            "avg_bars_held": 0.0,
        }
    pnls = np.array([float(t["pnl"]) for t in round_trips], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    if gross_loss > 1e-12:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0
    returns = np.array([float(t["return_pct"]) for t in round_trips], dtype=np.float64)
    bars = np.array([int(t["bars_held"]) for t in round_trips], dtype=np.float64)
    return {
        "win_rate": float(len(wins) / len(pnls)),
        "profit_factor": float(profit_factor),
        "avg_trade_return": float(returns.mean()),
        "avg_bars_held": float(bars.mean()),
    }


def compute_metrics(
    equity: np.ndarray,
    returns: np.ndarray,
    traded_notional: np.ndarray,
    round_trips: Sequence[dict[str, Any]],
    exposure: np.ndarray,
    *,
    bars_per_year: float = 252.0,
    initial_capital: float = 100_000.0,
    benchmark_return: float = 0.0,
    num_executions: int = 0,
    risk_free_rate: float = 0.0,
    use_native: bool | None = None,
) -> dict[str, Any]:
    equity = np.asarray(equity, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    traded_notional = np.asarray(traded_notional, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    use_cpp = native_available() if use_native is None else bool(use_native and native_available())

    stats = _python_stats(equity, bars_per_year, risk_free_rate)
    engine = "python"
    if use_cpp:
        try:
            native_stats = _native.performance_stats(equity, float(bars_per_year), float(risk_free_rate))
            stats.update({k: float(v) for k, v in native_stats.items()})
            engine = "cpp"
        except Exception:  # pragma: no cover - defensive fallback
            pass

    n = len(equity)
    years = max((n - 1) / bars_per_year, 1e-12)
    avg_equity = float(np.mean(equity)) if n else initial_capital
    turnover = float(traded_notional.sum() / max(avg_equity, 1e-9) / years)
    downside = returns[returns < 0]
    downside_dev = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    excess_mean = float(np.mean(returns[1:])) - risk_free_rate / bars_per_year if n > 1 else 0.0
    sortino = excess_mean / downside_dev * math.sqrt(bars_per_year) if downside_dev > 1e-15 else 0.0

    metrics: dict[str, Any] = {
        **stats,
        "sortino": float(sortino),
        "turnover": turnover,
        "average_exposure": float(np.mean(np.abs(exposure))) if n else 0.0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "avg_trade_return": 0.0,
        "avg_bars_held": 0.0,
        "num_executions": int(num_executions),
        "num_round_trips": len(round_trips),
        "final_equity": float(equity[-1]) if n else initial_capital,
        "bars": int(n),
        "years": float(years),
        "benchmark_return": float(benchmark_return),
        "excess_return": float(stats["total_return"] - benchmark_return),
        "math_engine": engine,
    }
    metrics.update(_round_trip_stats(round_trips))
    return metrics


def metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    """The fields used to rank experiments."""
    keys = (
        "sharpe",
        "sortino",
        "cagr",
        "total_return",
        "max_drawdown",
        "calmar",
        "turnover",
        "win_rate",
        "profit_factor",
        "num_round_trips",
        "average_exposure",
    )
    return {key: metrics.get(key) for key in keys}
