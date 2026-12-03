import numpy as np
import pytest

from tradelab.config import BacktestConfig, CostConfig
from tradelab.data import generate_synthetic
from tradelab.engine import run_backtest, run_strategy


def test_latency_controls_first_fill(frame):
    signal = np.ones(len(frame))
    immediate = run_backtest(frame, signal, costs=CostConfig(latency_bars=0))
    delayed = run_backtest(frame, signal, costs=CostConfig(latency_bars=3))
    assert immediate.executions[0]["bar"] == 1
    assert delayed.executions[0]["bar"] == 4
    assert immediate.executions[0]["timestamp"].startswith(
        str(frame["timestamp"].iloc[1])[:10]
    )


def test_signal_never_fills_on_same_bar(frame):
    signal = np.ones(len(frame))
    result = run_backtest(frame, signal, costs=CostConfig(latency_bars=1))
    for index, execution in enumerate(result.executions):
        # Every order must fill at least latency+1 bars after the decision.
        assert execution["bar"] >= 2
    assert result.executions


def test_costs_reduce_performance(frame):
    cheap = run_strategy(frame, "sma_cross", {"fast": 10, "slow": 40}, costs=CostConfig(0, 0, 0))
    expensive = run_strategy(
        frame, "sma_cross", {"fast": 10, "slow": 40}, costs=CostConfig(20, 30, 2)
    )
    assert expensive.metrics["total_return"] < cheap.metrics["total_return"]
    assert expensive.metrics["num_executions"] == cheap.metrics["num_executions"]


def test_no_short_when_disabled(frame):
    result = run_strategy(
        frame,
        "momentum",
        {"lookback": 10, "threshold": 0.0},
        backtest=BacktestConfig(allow_short=False),
    )
    assert result.metrics["average_exposure"] >= 0
    assert all(execution["target"] >= 0 for execution in result.executions)
    assert all(execution["qty"] > 0 for execution in result.executions)


def test_buy_hold_tracks_benchmark_minus_costs(frame):
    result = run_strategy(
        frame,
        "buy_hold",
        {},
        costs=CostConfig(0, 0, 0),
        backtest=BacktestConfig(initial_capital=100_000),
    )
    benchmark = frame["close"].iloc[-1] / frame["close"].iloc[0] - 1
    # The engine enters one bar after the first close, so allow a small gap.
    assert result.metrics["total_return"] == pytest.approx(benchmark, abs=0.05)
    assert len(result.round_trips) == 0  # still open at the end


def test_round_trips_are_accounted(frame):
    result = run_strategy(frame, "sma_cross", {"fast": 5, "slow": 20})
    assert result.round_trips
    for trip in result.round_trips:
        assert trip["direction"] in {"long", "short"}
        assert trip["bars_held"] >= 0
        assert np.isfinite(trip["pnl"])
        assert np.isfinite(trip["return_pct"])


def test_equity_starts_at_capital_and_is_positive(frame):
    result = run_strategy(frame, "mean_reversion", {})
    assert result.equity[0] == pytest.approx(100_000)
    assert np.all(result.equity > 0)
    assert result.metrics["math_engine"] in {"python", "cpp"}


def test_signal_length_validation(frame):
    with pytest.raises(ValueError):
        run_backtest(frame, np.ones(len(frame) - 1))
