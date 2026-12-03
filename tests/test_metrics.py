import math

import numpy as np
import pytest

from tradelab.metrics import (
    _python_stats,
    compute_metrics,
    native_available,
    native_version,
)


def test_total_return_and_drawdown():
    equity = np.array([100.0, 110.0, 90.0, 120.0])
    stats = _python_stats(equity, bars_per_year=252, risk_free_rate=0.0)
    assert stats["total_return"] == pytest.approx(0.2)
    # Peak 110 -> trough 90 = -18.18%; later peak 120, no deeper drop.
    assert stats["max_drawdown"] == pytest.approx(90 / 110 - 1)
    assert stats["cagr"] == pytest.approx((1.2) ** (252 / 3) - 1)


def test_sharpe_matches_manual_formula():
    equity = np.array([100.0, 101.0, 100.5, 102.0, 101.5, 103.0])
    returns = equity[1:] / equity[:-1] - 1
    manual = returns.mean() / returns.std(ddof=1) * math.sqrt(252)
    stats = _python_stats(equity, 252, 0.0)
    assert stats["sharpe"] == pytest.approx(manual)


def test_round_trip_stats():
    equity = np.linspace(100.0, 120.0, 50)
    returns = np.zeros(len(equity))
    returns[1:] = equity[1:] / equity[:-1] - 1
    round_trips = [
        {"pnl": 10.0, "return_pct": 0.10, "bars_held": 5},
        {"pnl": -5.0, "return_pct": -0.05, "bars_held": 3},
        {"pnl": 20.0, "return_pct": 0.20, "bars_held": 8},
    ]
    metrics = compute_metrics(
        equity,
        returns,
        np.zeros(len(equity)),
        round_trips,
        np.ones(len(equity)) * 0.5,
        initial_capital=100.0,
        num_executions=6,
        use_native=False,
    )
    assert metrics["win_rate"] == pytest.approx(2 / 3)
    assert metrics["profit_factor"] == pytest.approx(6.0)
    assert metrics["num_round_trips"] == 3
    assert metrics["num_executions"] == 6
    assert metrics["math_engine"] == "python"


def test_native_kernel_matches_python():
    if not native_available():
        pytest.skip("native kernel not built")
    rng = np.random.default_rng(0)
    equity = 100_000 * np.cumprod(1 + rng.normal(0.0002, 0.01, 500))
    py = _python_stats(equity, 252, 0.01)
    from tradelab import _tradelab_cpp as native

    cpp = native.performance_stats(equity, 252.0, 0.01)
    for key in py:
        assert cpp[key] == pytest.approx(py[key], rel=1e-10, abs=1e-12)
    assert native_version().startswith("tradelab-cpp")


def test_sortino_is_annualised():
    raw = np.array([0.01, -0.005, 0.02, -0.01] * 30)
    equity = np.concatenate(([100.0], 100 * np.cumprod(1 + raw)))
    returns = np.concatenate(([0.0], raw))
    metrics = compute_metrics(
        equity,
        returns,
        np.zeros(len(equity)),
        [],
        np.zeros(len(equity)),
        initial_capital=100.0,
        use_native=False,
    )
    # A 1-2 annualised Sortino is plausible; the old double-annualisation bug
    # would produce a value around 0.05.
    assert 0.1 < metrics["sortino"] < 10
