from tradelab.ai import GUARDRAIL, ResearchAssistant
from tradelab.ai.assistant import ResearchAssistant as AssistantClass


def _suspicious_backtest() -> dict:
    steps = 500
    equity = [100_000 + i * 50 for i in range(steps)]
    return {
        "kind": "backtest",
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 40},
        "metrics": {
            "sharpe": 9.0,
            "total_return": 0.25,
            "max_drawdown": -0.0001,
            "turnover": 2.0,
            "win_rate": 0.99,
            "profit_factor": 1.01,
            "num_round_trips": 3,
            "average_exposure": 0.9,
            "bars": steps,
        },
        "series": {"equity": equity},
        "warnings": [],
    }


def test_flags_implausible_backtest():
    review = ResearchAssistant().review(_suspicious_backtest())
    codes = {finding["code"] for finding in review["findings"]}
    assert "implausible_sharpe" in codes
    assert "too_smooth" in codes
    assert "linear_equity" in codes
    assert "small_sample" in codes
    assert "win_rate_fragility" in codes
    assert review["guardrail"] == GUARDRAIL
    assert review["llm_used"] is False


def test_clean_backtest_has_fewer_warnings():
    record = {
        "kind": "backtest",
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 40},
        "metrics": {
            "sharpe": 0.8,
            "total_return": 0.12,
            "max_drawdown": -0.15,
            "turnover": 10.0,
            "win_rate": 0.5,
            "profit_factor": 1.3,
            "num_round_trips": 60,
            "average_exposure": 0.9,
            "bars": 1500,
        },
        "series": {"equity": [100_000, 101_000, 99_000, 103_000]},
    }
    review = ResearchAssistant().review(record)
    assert review["findings"] == []


def test_proposals_are_validation_only():
    record = {
        "kind": "sweep",
        "strategy": "sma_cross",
        "objective": "sharpe",
        "grid": {"fast": [5, 10, 20], "slow": [40, 60, 80]},
        "best": {"params": {"fast": 10, "slow": 60}, "metrics": {"sharpe": 1.2}},
        "runs": [
            {"params": {"fast": 10, "slow": 60}, "metrics": {"sharpe": 1.2}},
            {"params": {"fast": 5, "slow": 60}, "metrics": {"sharpe": 0.9}},
            {"params": {"fast": 20, "slow": 60}, "metrics": {"sharpe": 0.8}},
            {"params": {"fast": 10, "slow": 40}, "metrics": {"sharpe": 0.7}},
        ],
        "num_runs": 9,
    }
    proposals = ResearchAssistant().propose_parameter_variations(record)
    assert proposals
    assert all(proposal["must_validate"] for proposal in proposals)
    assert any(proposal["params"].get("fast") == 5 for proposal in proposals)
    assert all(proposal["params"] != record["best"]["params"] for proposal in proposals)
    assert len(proposals) <= 6


def test_walkforward_degradation_flagged():
    record = {
        "kind": "walkforward",
        "strategy": "sma_cross",
        "oos_metrics": {
            "sharpe": -0.2,
            "total_return": -0.05,
            "max_drawdown": -0.2,
            "turnover": 10,
            "win_rate": 0.4,
            "profit_factor": 0.8,
            "num_round_trips": 40,
            "average_exposure": 0.8,
            "bars": 600,
        },
        "folds": [
            {"train_metrics": {"sharpe": 2.0}, "test_metrics": {"sharpe": -0.5}},
            {"train_metrics": {"sharpe": 1.8}, "test_metrics": {"sharpe": -0.2}},
            {"train_metrics": {"sharpe": 2.2}, "test_metrics": {"sharpe": 0.1}},
        ],
        "grid": {"fast": [10, 20]},
    }
    findings = ResearchAssistant().review(record)["findings"]
    codes = {finding["code"] for finding in findings}
    assert "oos_degradation" in codes
    assert "inconsistent_folds" in codes


def test_assistant_cannot_execute():
    assistant = AssistantClass()
    assert not hasattr(assistant, "run_backtest")
    assert not hasattr(assistant, "execute")
    assert "cannot execute" in assistant.guardrail


def test_llm_disabled_without_configuration(monkeypatch):
    for var in (
        "TRADELAB_LLM_BASE_URL",
        "TRADELAB_LLM_API_KEY",
        "TRADELAB_LLM_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    review = ResearchAssistant().review(_suspicious_backtest(), use_llm=True)
    assert review["llm_used"] is False
    assert review["llm_status"]["configured"] is False
