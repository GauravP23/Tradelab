import json

import pytest

from tradelab.cli import _run_from_config
from tradelab.config import BacktestConfig, CostConfig
from tradelab.data import generate_synthetic
from tradelab.engine import run_strategy
from tradelab.report import ExperimentStore, _json_safe


def _config(rows: int, seed: int):
    return {
        "kind": "backtest",
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 40},
        "costs": CostConfig().to_dict(),
        "portfolio": BacktestConfig().to_dict(),
        "data_source": {"data_path": None, "rows": rows, "seed": seed},
    }


def test_store_saves_hashes_and_html(tmp_path, frame):
    store = ExperimentStore(tmp_path / "artifacts", tmp_path / "reports")
    result = run_strategy(frame, "sma_cross", {"fast": 10, "slow": 40})
    config = _config(800, 123)
    manifest = store.save(
        result.to_dict(),
        kind="backtest",
        config=config,
        data_hash=result.data_hash,
        reproduction="python -m tradelab backtest --strategy sma_cross",
        title="Test backtest",
    )
    assert manifest["id"].startswith("exp_")
    assert len(manifest["config_hash"]) == 64
    assert manifest["data_hash"] == result.data_hash
    assert len(manifest["result_hash"]) == 64

    payload = store.load(manifest["id"])
    assert payload["record"]["strategy"] == "sma_cross"
    assert payload["manifest"]["reproduction"].startswith("python -m tradelab")

    html = store.render_html(manifest["id"]).read_text()
    assert "Test backtest" in html
    assert "Sharpe" in html
    assert "<svg" in html
    assert manifest["config_hash"][:12] in html

    listed = store.list()
    assert any(item["id"] == manifest["id"] for item in listed)


def test_reproduction_is_exact(tmp_path, frame):
    store = ExperimentStore(tmp_path / "artifacts", tmp_path / "reports")
    config = _config(800, 123)
    result = run_strategy(frame, "sma_cross", config["params"])
    manifest = store.save(
        result.to_dict(),
        kind="backtest",
        config=config,
        data_hash=result.data_hash,
    )
    rerun = _run_from_config(manifest["config"])
    from tradelab.config import fingerprint

    assert fingerprint(_json_safe(rerun)) == manifest["result_hash"]


def test_annotate_preserves_result_hash(tmp_path, frame):
    store = ExperimentStore(tmp_path / "artifacts", tmp_path / "reports")
    result = run_strategy(frame, "sma_cross", {"fast": 10, "slow": 40})
    manifest = store.save(result.to_dict(), kind="backtest", config=_config(800, 123))
    store.annotate(
        manifest["id"],
        summary="reviewed",
        findings=[{"severity": "warn", "code": "x", "message": "test"}],
    )
    payload = store.load(manifest["id"])
    assert payload["manifest"]["result_hash"] == manifest["result_hash"]
    assert payload["summary"] == "reviewed"
    assert "reviewed" in store.render_html(manifest["id"]).read_text()


def test_json_safe_handles_nonfinite():
    assert _json_safe({"x": float("inf"), "y": float("nan")}) == {"x": None, "y": None}


def test_invalid_experiment_id(tmp_path):
    store = ExperimentStore(tmp_path / "artifacts", tmp_path / "reports")
    with pytest.raises(ValueError):
        store.load("../etc/passwd")
    with pytest.raises(FileNotFoundError):
        store.load("exp_missing")
