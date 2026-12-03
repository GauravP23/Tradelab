import pytest
from fastapi.testclient import TestClient

from tradelab.api.app import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(tmp_path / "artifacts", tmp_path / "reports")
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_strategies(client):
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert "sma_cross" in payload["strategies"]
    assert payload["llm"]["configured"] is False

    strategies = client.get("/strategies").json()
    assert {item["name"] for item in strategies} >= {"sma_cross", "mean_reversion"}


def test_synthetic_endpoint(client, tmp_path):
    out = tmp_path / "synthetic.csv"
    response = client.post(
        "/data/synthetic", json={"rows": 300, "seed": 5, "out": str(out)}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 300
    assert out.exists()
    assert len(body["hash"]) == 64


def test_backtest_sweep_walkforward_and_review(client):
    backtest = client.post(
        "/backtest",
        json={
            "strategy": "sma_cross",
            "params": {"fast": 10, "slow": 40},
            "rows": 600,
            "seed": 11,
            "costs": {"commission_bps": 1, "slippage_bps": 2, "latency_bars": 1},
        },
    )
    assert backtest.status_code == 200, backtest.text
    backtest_body = backtest.json()
    assert backtest_body["result"]["metrics"]["num_round_trips"] >= 0
    assert backtest_body["manifest"]["data_hash"]

    sweep = client.post(
        "/sweep",
        json={
            "strategy": "sma_cross",
            "param_grid": {"fast": [10, 20], "slow": [40, 80]},
            "rows": 600,
            "seed": 11,
            "workers": 1,
        },
    )
    assert sweep.status_code == 200, sweep.text
    sweep_body = sweep.json()
    assert sweep_body["result"]["num_runs"] == 4
    assert sweep_body["result"]["best"]["params"]

    walk = client.post(
        "/walkforward",
        json={
            "strategy": "sma_cross",
            "param_grid": {"fast": [10, 20], "slow": [40, 80]},
            "rows": 600,
            "seed": 11,
            "train_bars": 300,
            "test_bars": 100,
            "workers": 1,
        },
    )
    assert walk.status_code == 200, walk.text
    walk_body = walk.json()
    assert walk_body["result"]["num_folds"] >= 1

    listed = client.get("/experiments").json()
    assert len(listed) == 3

    fetched = client.get(f"/experiments/{walk_body['experiment_id']}")
    assert fetched.status_code == 200

    review = client.post(
        "/assistant/review",
        json={"experiment_id": walk_body["experiment_id"]},
    )
    assert review.status_code == 200, review.text
    review_body = review.json()
    assert review_body["guardrail"]
    assert review_body["summary"]
    assert review_body["llm_used"] is False

    report = client.get(f"/reports/{walk_body['experiment_id']}")
    assert report.status_code == 200
    assert "Walk-forward" in report.text
    assert "<svg" in report.text


def test_validation_errors(client):
    assert client.post("/backtest", json={"strategy": "nope", "rows": 300}).status_code == 404
    assert client.post("/sweep", json={"strategy": "sma_cross", "param_grid": {"x": [1]}}).status_code == 400
    assert client.post("/assistant/review", json={"experiment_id": "exp_missing"}).status_code == 404
    assert client.get("/experiments/exp_missing").status_code == 404
