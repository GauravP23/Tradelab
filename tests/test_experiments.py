import numpy as np
import pytest

from tradelab.config import CostConfig
from tradelab.experiments import evaluate, iter_grid, run_sweep
from tradelab.walkforward import run_walkforward


def test_iter_grid_is_canonical():
    grid = {"b": [2, 1], "a": [10, 20]}
    combos = iter_grid(grid)
    assert combos == [
        {"a": 10, "b": 2},
        {"a": 10, "b": 1},
        {"a": 20, "b": 2},
        {"a": 20, "b": 1},
    ]
    assert iter_grid({}) == [{}]


def test_sweep_structure(frame):
    result = run_sweep(
        frame,
        "sma_cross",
        {"fast": [10, 20], "slow": [40, 80]},
        workers=1,
    )
    assert result["kind"] == "sweep"
    assert result["num_runs"] == 4
    assert len(result["runs"]) == 4
    scores = [run["metrics"]["sharpe"] for run in result["runs"]]
    assert scores == sorted(scores, reverse=True)
    assert result["best"]["metrics"]["sharpe"] == max(scores)
    assert result["data"]["hash"]
    for run in result["runs"]:
        assert run["executions"] == []
        assert run["round_trips"] == []
        assert "math_engine" in run["metrics"]


def test_parallel_matches_sequential(frame):
    grid = {"fast": [10, 20], "slow": [40, 80]}
    sequential = run_sweep(frame, "sma_cross", grid, workers=1)
    parallel = run_sweep(frame, "sma_cross", grid, workers=2)
    assert sequential["num_runs"] == parallel["num_runs"]
    for left, right in zip(sequential["runs"], parallel["runs"]):
        assert left["params"] == right["params"]
        assert left["metrics"] == right["metrics"]


def test_sweep_rejects_unknown_grid_key(frame):
    with pytest.raises(ValueError, match="not accepted"):
        run_sweep(frame, "sma_cross", {"nope": [1, 2]}, workers=1)
    with pytest.raises(ValueError, match="objective"):
        run_sweep(frame, "sma_cross", {"fast": [10]}, objective="magic", workers=1)


def test_evaluate_includes_trades(frame):
    result = evaluate(frame, "sma_cross", {"fast": 10, "slow": 40})
    assert result["metrics"]["num_round_trips"] > 0
    assert result["executions"]
    assert "series" in result


def test_walkforward_stitches_oos(frame):
    result = run_walkforward(
        frame,
        "sma_cross",
        {"fast": [10, 20], "slow": [40, 80]},
        train_bars=400,
        test_bars=150,
        step_bars=150,
        workers=1,
    )
    assert result["kind"] == "walkforward"
    assert result["num_folds"] >= 2
    assert len(result["folds"]) == result["num_folds"]
    assert result["oos_metrics"]["bars"] == result["num_folds"] * 150
    assert result["oos_series"]["equity"]
    for fold in result["folds"]:
        assert fold["train_end"] < fold["test_start"] or fold["test_start"] > fold["train_start"]
        assert set(fold["best_params"]) == {"fast", "slow"}


def test_walkforward_requires_enough_data(frame):
    with pytest.raises(ValueError, match="need at least"):
        run_walkforward(frame, "sma_cross", {"fast": [10], "slow": [20]}, train_bars=10_000, test_bars=100)


def test_sweep_deterministic(frame):
    grid = {"fast": [10, 20], "slow": [40, 80]}
    first = run_sweep(frame, "sma_cross", grid, workers=1)
    second = run_sweep(frame, "sma_cross", grid, workers=1)
    assert first["runs"] == second["runs"]
