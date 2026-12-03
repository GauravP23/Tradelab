"""Deterministic AI research assistant — advisory only.

Architectural guarantee: this module never imports the execution engine or
strategies and has no ability to run a backtest or alter market state. It
consumes completed result dictionaries, emits findings and parameter proposals,
and leaves execution to the researcher.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from . import llm

GUARDRAIL = (
    "advisory-only: the assistant reads finished experiment artifacts, "
    "cannot execute backtests, change parameters in a live run, or place orders"
)

_SUGGESTION_NOTE = (
    "Proposals are hypotheses, not results. Every variation must be re-run and "
    "validated out-of-sample before it is trusted."
)


class ResearchAssistant:
    """Rule-based reviewer plus optional narrative model."""

    def __init__(self) -> None:
        self.guardrail = GUARDRAIL

    # ------------------------------------------------------------- summaries
    def summarize(self, record: dict[str, Any]) -> str:
        kind = record.get("kind", "backtest")
        strategy = record.get("strategy", "unknown")
        if kind == "sweep":
            best = record.get("best") or {}
            metrics = best.get("metrics", {})
            distribution = record.get("metrics_summary", {})
            return (
                f"Sweep of {record.get('num_runs', len(record.get('runs', [])))} "
                f"configurations for {strategy}. Best {record.get('objective')} = "
                f"{_num(metrics.get(record.get('objective', 'sharpe')))} at "
                f"{_params(best.get('params', {}))}. Across the grid the objective "
                f"ranged {_num(distribution.get('min'))} to {_num(distribution.get('max'))} "
                f"(std {_num(distribution.get('std'))})."
            )
        if kind == "walkforward":
            oos = record.get("oos_metrics", {})
            folds = record.get("folds", [])
            return (
                f"Walk-forward evaluation of {strategy} over {len(folds)} folds. "
                f"Out-of-sample Sharpe {_num(oos.get('sharpe'))}, return "
                f"{_pct(oos.get('total_return'))}, max drawdown "
                f"{_pct(oos.get('max_drawdown'))}. In-sample selection is excluded "
                f"from the stitched OOS curve."
            )
        metrics = record.get("metrics", {})
        return (
            f"Backtest of {strategy} {_params(record.get('params', {}))}: Sharpe "
            f"{_num(metrics.get('sharpe'))}, return {_pct(metrics.get('total_return'))}, "
            f"max drawdown {_pct(metrics.get('max_drawdown'))}, turnover "
            f"{_num(metrics.get('turnover'))}/yr, {metrics.get('num_round_trips', 0)} "
            f"round trips."
        )

    # --------------------------------------------------------------- review
    def review(self, record: dict[str, Any], *, use_llm: bool = False) -> dict[str, Any]:
        kind = record.get("kind", "backtest")
        findings: list[dict[str, Any]] = []
        if kind == "sweep":
            findings.extend(self._sweep_findings(record))
        elif kind == "walkforward":
            findings.extend(self._walkforward_findings(record))
        else:
            findings.extend(self._backtest_findings(record))
        suggestions = self.propose_parameter_variations(record)
        summary = self.summarize(record)
        used_llm = False
        if use_llm:
            narrative = llm.complete(self._llm_prompt(record, findings, summary))
            if narrative:
                summary = narrative
                used_llm = True
        findings.sort(key=lambda f: {"high": 0, "warn": 1, "info": 2}.get(f["severity"], 3))
        return {
            "summary": summary,
            "findings": findings,
            "suggestions": suggestions,
            "suggestion_note": _SUGGESTION_NOTE,
            "guardrail": GUARDRAIL,
            "llm_used": used_llm,
            "llm_status": llm.config_status(),
        }

    def _backtest_findings(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        metrics = record.get("metrics", {})
        findings: list[dict[str, Any]] = []
        findings.extend(self._metric_checks(metrics))
        if record.get("bankrupt"):
            findings.append(_finding("high", "bankrupt", "The simulated account was depleted; the result is truncated and not investable."))
        for warning in record.get("warnings", []):
            findings.append(_finding("info", "engine_warning", str(warning)))
        series = record.get("series", {}).get("equity")
        findings.extend(self._smoothness_check(series, metrics))
        return findings

    def _sweep_findings(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        runs = record.get("runs", [])
        objective = record.get("objective", "sharpe")
        num_runs = int(record.get("num_runs", len(runs)))
        if num_runs > 30:
            findings.append(
                _finding(
                    "warn",
                    "multiple_testing",
                    f"{num_runs} configurations were ranked on the same sample. "
                    "The best score is selection-biased; confirm with walk-forward.",
                )
            )
        best = record.get("best") or {}
        if best:
            findings.extend(self._metric_checks(best.get("metrics", {})))
        scores = np.array(
            [
                float(run["metrics"].get(objective, np.nan))
                for run in runs
                if isinstance(run.get("metrics", {}).get(objective), (int, float))
            ],
            dtype=np.float64,
        )
        scores = scores[np.isfinite(scores)]
        if len(scores) >= 4:
            best_score = float(scores.max())
            mean, std = float(scores.mean()), float(scores.std(ddof=1))
            if std > 1e-9 and best_score > mean + 2.5 * std:
                findings.append(
                    _finding(
                        "warn",
                        "parameter_cliff",
                        "The best configuration is a statistical outlier versus the rest "
                        "of the grid, a classic sign of parameter overfitting.",
                        f"best={best_score:.3f}, mean={mean:.3f}, std={std:.3f}",
                    )
                )
            top = np.sort(scores)[::-1][:5]
            if len(top) >= 3 and top[0] > 2.0 * max(top[1], 1e-9) and top[0] > 2:
                findings.append(
                    _finding(
                        "info",
                        "narrow_optimum",
                        "Performance drops sharply after the top configuration; the "
                        "edge may be fragile.",
                    )
                )
        return findings

    def _walkforward_findings(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        oos = record.get("oos_metrics", {})
        folds = record.get("folds", [])
        findings.extend(self._metric_checks(oos, label="out-of-sample"))
        if len(folds) < 3:
            findings.append(_finding("warn", "few_folds", "Fewer than three walk-forward folds; OOS evidence is thin."))
        train = [
            float(fold["train_metrics"].get("sharpe"))
            for fold in folds
            if isinstance(fold.get("train_metrics", {}).get("sharpe"), (int, float))
        ]
        oos_sharpe = oos.get("sharpe")
        if train and isinstance(oos_sharpe, (int, float)) and np.mean(train) > 0:
            degradation = 1.0 - float(oos_sharpe) / float(np.mean(train))
            if degradation > 0.5:
                findings.append(
                    _finding(
                        "high",
                        "oos_degradation",
                        "Out-of-sample Sharpe lost more than half of the in-sample "
                        "average, suggesting the parameters do not generalise.",
                        f"train mean={np.mean(train):.2f}, OOS={float(oos_sharpe):.2f}",
                    )
                )
        test_sharpes = [
            fold.get("test_metrics", {}).get("sharpe")
            for fold in folds
            if isinstance(fold.get("test_metrics", {}).get("sharpe"), (int, float))
        ]
        if test_sharpes and sum(1 for s in test_sharpes if s <= 0) / len(test_sharpes) > 0.5:
            findings.append(
                _finding(
                    "warn",
                    "inconsistent_folds",
                    "More than half of OOS folds have non-positive Sharpe.",
                )
            )
        return findings

    def _metric_checks(self, metrics: dict[str, Any], label: str = "") -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        suffix = f" ({label})" if label else ""
        sharpe = metrics.get("sharpe")
        if isinstance(sharpe, (int, float)):
            if sharpe > 6:
                findings.append(
                    _finding("high", "implausible_sharpe", f"Sharpe {sharpe:.2f}{suffix} is implausible for a liquid strategy.", "sharpe > 6")
                )
            elif sharpe > 4:
                findings.append(
                    _finding("warn", "high_sharpe", f"Sharpe {sharpe:.2f}{suffix} is unusually high; verify costs and fills.", "sharpe > 4")
                )
        drawdown = metrics.get("max_drawdown")
        total_return = metrics.get("total_return")
        if (
            isinstance(drawdown, (int, float))
            and isinstance(total_return, (int, float))
            and drawdown > -0.01
            and total_return > 0.2
        ):
            findings.append(
                _finding(
                    "high",
                    "too_smooth",
                    "High return with almost no drawdown is a red flag for look-ahead "
                    "bias or unrealistic fills.",
                    f"return={total_return:.1%}, max_dd={drawdown:.2%}",
                )
            )
        trades = metrics.get("num_round_trips", 0)
        if isinstance(trades, (int, float)) and trades < 10:
            findings.append(
                _finding(
                    "warn",
                    "small_sample",
                    f"Only {int(trades)} round trips; win rate and profit factor are "
                    "statistically fragile.",
                )
            )
        turnover = metrics.get("turnover")
        if isinstance(turnover, (int, float)) and turnover > 500:
            findings.append(
                _finding(
                    "warn",
                    "high_turnover",
                    f"Annualised turnover of {turnover:.0f}x is extreme; small cost "
                    "errors compound quickly.",
                )
            )
        win_rate, profit_factor = metrics.get("win_rate"), metrics.get("profit_factor")
        if isinstance(win_rate, (int, float)) and isinstance(profit_factor, (int, float)):
            if win_rate > 0.9 and profit_factor < 1.2:
                findings.append(
                    _finding(
                        "warn",
                        "win_rate_fragility",
                        "Very high win rate with a low profit factor means a few large "
                        "losses dominate; inspect the tail.",
                    )
                )
        exposure = metrics.get("average_exposure")
        if isinstance(exposure, (int, float)) and exposure > 1.01:
            findings.append(
                _finding("warn", "excess_exposure", f"Average gross exposure {exposure:.2f}x exceeds the configured leverage."))
        if isinstance(metrics.get("bars", 0), (int, float)) and metrics.get("bars", 0) < 250:
            findings.append(
                _finding("warn", "short_history", "Fewer than 250 bars of history; results are not annualisation-safe.")
            )
        excess = metrics.get("excess_return")
        if (
            isinstance(excess, (int, float))
            and isinstance(exposure, (int, float))
            and excess > 1.0
            and exposure < 0.25
        ):
            findings.append(
                _finding(
                    "warn",
                    "unexplained_alpha",
                    "Large excess return with low average exposure is difficult to "
                    "explain; check signal timing and benchmark alignment.",
                )
            )
        return findings

    def _smoothness_check(
        self, equity: Any, metrics: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if not equity or len(equity) < 100:
            return []
        values = np.asarray([float(v) for v in equity if v is not None], dtype=np.float64)
        if len(values) < 100 or np.allclose(values, values[0]):
            return []
        x = np.arange(len(values), dtype=np.float64)
        slope, intercept = np.polyfit(x, values, 1)
        fitted = slope * x + intercept
        ss_res = float(np.sum((values - fitted) ** 2))
        ss_tot = float(np.sum((values - values.mean()) ** 2))
        r_squared = 1.0 - ss_res / max(ss_tot, 1e-12)
        if r_squared > 0.9995 and metrics.get("total_return", 0) > 0.1:
            return [
                _finding(
                    "high",
                    "linear_equity",
                    "The equity curve is almost a straight line (R² > 0.9995), which "
                    "is nearly impossible with real fills and points to look-ahead bias.",
                    f"R²={r_squared:.6f}",
                )
            ]
        return []

    # ---------------------------------------------------------- proposals
    def propose_parameter_variations(
        self, record: dict[str, Any], limit: int = 6
    ) -> list[dict[str, Any]]:
        kind = record.get("kind", "backtest")
        grid: dict[str, list[Any]] = {}
        best_params: dict[str, Any] = {}
        if kind == "sweep":
            grid = record.get("grid", {})
            best_params = (record.get("best") or {}).get("params", {})
        elif kind == "walkforward":
            grid = record.get("grid", {})
            if record.get("folds"):
                best_params = dict(record["folds"][-1].get("best_params", {}))
        else:
            best_params = dict(record.get("params", {}))
            grid = record.get("config", {}).get("grid", {})
        if not best_params:
            return []
        proposals: list[dict[str, Any]] = []
        seen: set[tuple] = set()

        def add(params: dict[str, Any], rationale: str) -> None:
            key = tuple(sorted(params.items()))
            if key in seen or params == best_params:
                return
            seen.add(key)
            proposals.append({"params": params, "rationale": rationale})

        for name, values in sorted(grid.items()):
            if name not in best_params or not values:
                continue
            current = best_params[name]
            try:
                index = list(values).index(current)
            except ValueError:
                continue
            neighbors: list[tuple[Any, str]] = []
            if index > 0:
                neighbors.append((values[index - 1], "lower neighbour"))
            if index < len(values) - 1:
                neighbors.append((values[index + 1], "higher neighbour"))
            for value, label in neighbors:
                candidate = dict(best_params)
                candidate[name] = value
                add(candidate, f"Move {name} to its {label} ({value}).")
            # Midpoint between the best and an admissible neighbour, extending the grid.
            if index + 1 < len(values):
                a, b = values[index], values[index + 1]
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    midpoint = (a + b) / 2
                    if isinstance(a, int) and isinstance(b, int):
                        midpoint = int(round(midpoint))
                    if midpoint not in values and midpoint != current:
                        candidate = dict(best_params)
                        candidate[name] = midpoint
                        add(candidate, f"Probe the midpoint between {a} and {b} for {name}.")
        # Combos of safe single perturbations, if room remains.
        singles = proposals[:]
        for left, right in itertools.combinations(singles, 2):
            if len(proposals) >= limit:
                break
            merged = dict(best_params)
            merged.update(left["params"])
            merged.update(right["params"])
            add(merged, "Jointly nudge two parameters; validate the interaction out-of-sample.")
        for proposal in proposals:
            proposal["must_validate"] = True
        return proposals[:limit]

    # ---------------------------------------------------------------- llm
    def _llm_prompt(
        self,
        record: dict[str, Any],
        findings: list[dict[str, Any]],
        summary: str,
    ) -> str:
        metric_source = record.get("metrics") or record.get("oos_metrics") or {}
        compact = {key: metric_source.get(key) for key in (
            "total_return", "cagr", "sharpe", "sortino", "max_drawdown", "turnover",
            "win_rate", "profit_factor", "num_round_trips", "average_exposure",
            "benchmark_return", "excess_return",
        )}
        return (
            f"Experiment summary: {summary}\n"
            f"Metrics: {compact}\n"
            f"Rule-based findings: {[(f['severity'], f['code']) for f in findings]}\n"
            "Write 3-5 sentences: what the evidence supports, the biggest overfitting "
            "risk, and one concrete next validation step. Do not invent numbers."
        )


def _finding(severity: str, code: str, message: str, evidence: str = "") -> dict[str, Any]:
    return {"severity": severity, "code": code, "message": message, "evidence": evidence}


def _num(value: Any) -> str:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.3f}"
    return "n/a"


def _pct(value: Any) -> str:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value) * 100:.2f}%"
    return "n/a"


def _params(params: dict[str, Any]) -> str:
    if not params:
        return "(defaults)"
    return "(" + ", ".join(f"{k}={v}" for k, v in sorted(params.items())) + ")"
