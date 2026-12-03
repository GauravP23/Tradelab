"""Experiment persistence and self-contained HTML reports.

Every artifact records the configuration hash, data hash, result hash, runtime
environment and the command required to reproduce it.
"""
from __future__ import annotations

import html
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import environment_manifest, fingerprint, utc_now
from .metrics import native_version

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


class ExperimentStore:
    def __init__(self, root: str | Path = "artifacts", reports: str | Path = "reports") -> None:
        self.root = Path(root)
        self.reports = Path(reports)
        self.root.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ save
    def save(
        self,
        record: dict[str, Any],
        *,
        kind: str,
        config: dict[str, Any],
        data_hash: str = "",
        reproduction: str = "",
        title: str = "",
        findings: list[dict[str, Any]] | None = None,
        summary: str = "",
    ) -> dict[str, Any]:
        safe_record = _json_safe(record)
        result_hash = fingerprint(safe_record)
        config_hash = fingerprint(config)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        experiment_id = f"exp_{stamp}_{config_hash[:8]}"
        suffix = 1
        while (self.root / f"{experiment_id}.json").exists():
            suffix += 1
            experiment_id = f"exp_{stamp}_{config_hash[:8]}_{suffix}"

        manifest = {
            "id": experiment_id,
            "kind": kind,
            "title": title or f"{kind}: {record.get('strategy', 'experiment')}",
            "created_at": utc_now(),
            "config_hash": config_hash,
            "data_hash": data_hash or record.get("data_hash", ""),
            "result_hash": result_hash,
            "reproduction": reproduction,
            "config": _json_safe(config),
            "environment": environment_manifest(),
            "math_engine": (record.get("metrics") or record.get("oos_metrics") or {}).get(
                "math_engine", "python"
            ),
            "native_version": native_version(),
            "files": {
                "json": str(self.root / f"{experiment_id}.json"),
                "html": str(self.reports / f"{experiment_id}.html"),
            },
        }
        payload = {"manifest": manifest, "record": safe_record, "summary": summary, "findings": findings or []}
        (self.root / f"{experiment_id}.json").write_text(json.dumps(payload, indent=2))
        self.render_html(experiment_id, findings=findings, summary=summary)
        return manifest

    def annotate(
        self,
        experiment_id: str,
        *,
        summary: str,
        findings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Attach an advisory review without changing the experiment result hash."""
        payload = self.load(experiment_id)
        payload["summary"] = summary
        payload["findings"] = _json_safe(findings)
        (self.root / f"{experiment_id}.json").write_text(json.dumps(payload, indent=2))
        self.render_html(experiment_id)
        return payload["manifest"]

    # ------------------------------------------------------------------ load
    def load(self, experiment_id: str) -> dict[str, Any]:
        path = self._path(experiment_id)
        return json.loads(path.read_text())

    def record(self, experiment_id: str) -> dict[str, Any]:
        return self.load(experiment_id)["record"]

    def manifest(self, experiment_id: str) -> dict[str, Any]:
        return self.load(experiment_id)["manifest"]

    def list(self) -> list[dict[str, Any]]:
        manifests = []
        for path in sorted(self.root.glob("exp_*.json"), reverse=True):
            try:
                manifests.append(json.loads(path.read_text())["manifest"])
            except (json.JSONDecodeError, KeyError):
                continue
        return manifests

    def _path(self, experiment_id: str) -> Path:
        if not experiment_id.startswith("exp_") or "/" in experiment_id or ".." in experiment_id:
            raise ValueError("invalid experiment id")
        path = self.root / f"{experiment_id}.json"
        if not path.exists():
            raise FileNotFoundError(experiment_id)
        return path

    # ------------------------------------------------------------------ html
    def render_html(
        self,
        experiment_id: str,
        *,
        findings: list[dict[str, Any]] | None = None,
        summary: str = "",
    ) -> Path:
        payload = self.load(experiment_id)
        manifest, record = payload["manifest"], payload["record"]
        if findings is None:
            findings = payload.get("findings") or []
        if not summary:
            summary = payload.get("summary", "")
        body = _render_body(record, manifest, findings, summary)
        document = (
            _PAGE.replace("{title}", html.escape(manifest.get("title", experiment_id)))
            .replace("{css}", _CSS)
            .replace("{body}", body)
        )
        path = self.reports / f"{experiment_id}.html"
        path.write_text(document)
        return path


# --------------------------------------------------------------------- render
_CSS = """
:root{--bg:#0e1116;--panel:#161b22;--border:#2d333b;--fg:#e6edf3;--muted:#8b949e;
--green:#3fb950;--red:#f85149;--accent:#58a6ff;--amber:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:36px 24px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 12px;border-bottom:1px solid var(--border);padding-bottom:6px}
.sub{color:var(--muted);margin:0 0 26px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:14px}
.card .label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.card .value{font-size:22px;font-weight:600;margin-top:4px}
.pos{color:var(--green)}.neg{color:var(--red)}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-weight:600;background:#1c2330}th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:none}code{background:#1f2630;padding:1px 5px;border-radius:4px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:8px 22px;background:var(--panel);
border:1px solid var(--border);border-radius:8px;padding:16px}.meta div{overflow-wrap:anywhere}
.k{color:var(--muted);margin-right:6px}.finding{padding:10px 12px;border-left:3px solid var(--amber);
background:var(--panel);margin-bottom:8px;border-radius:0 6px 6px 0}.finding.high{border-color:var(--red)}
.finding.low{border-color:var(--accent)}.badge{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
details{margin-top:14px}summary{cursor:pointer;color:var(--accent)}pre{white-space:pre-wrap;background:var(--panel);
border:1px solid var(--border);border-radius:8px;padding:14px;font-size:12px;max-height:420px;overflow:auto}
svg{width:100%;height:auto;background:var(--panel);border:1px solid var(--border);border-radius:8px}
.footer{margin-top:40px;color:var(--muted);font-size:12px}
"""

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · TradeLab</title><style>{css}</style></head><body><div class="wrap">
{body}<div class="footer">Generated by TradeLab · every number is reproducible from the hashes above.</div>
</div></body></html>"""


def _css() -> str:
    return _CSS


def _fmt(value: Any, kind: str = "auto") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if kind == "pct":
            return f"{value * 100:.2f}%"
        if kind == "money":
            return f"${value:,.0f}"
        if kind == "ratio":
            return f"{value:.2f}"
        if abs(value) >= 1000:
            return f"{value:,.1f}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(value))


def _cards(metrics: dict[str, Any]) -> str:
    fields = [
        ("Total return", metrics.get("total_return"), "pct"),
        ("CAGR", metrics.get("cagr"), "pct"),
        ("Sharpe", metrics.get("sharpe"), "ratio"),
        ("Max drawdown", metrics.get("max_drawdown"), "pct"),
        ("Turnover / yr", metrics.get("turnover"), "ratio"),
        ("Win rate", metrics.get("win_rate"), "pct"),
        ("Trades", metrics.get("num_round_trips"), "auto"),
        ("Final equity", metrics.get("final_equity"), "money"),
    ]
    out = ['<div class="grid">']
    for label, value, kind in fields:
        cls = ""
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if label in ("Total return", "CAGR") and value > 0:
                cls = " pos"
            if label == "Max drawdown":
                cls = " neg"
        out.append(
            f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value{cls}">{_fmt(value, kind)}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


def _metric_table(metrics: dict[str, Any], skip: set[str] | None = None) -> str:
    skip = skip or set()
    rows = []
    for key in sorted(metrics):
        if key in skip:
            continue
        value = metrics[key]
        kind = "pct" if key in {
            "total_return", "cagr", "max_drawdown", "win_rate", "average_exposure",
            "excess_return", "benchmark_return", "annualized_volatility",
        } else "auto"
        rows.append(f"<tr><td>{html.escape(key)}</td><td>{_fmt(value, kind)}</td></tr>")
    return "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def _chart(series: dict[str, Any]) -> str:
    values = [float(v) for v in series.get("equity", []) if v is not None]
    if len(values) < 2:
        return '<p class="muted">No equity series available.</p>'
    width, height, pad = 900, 260, 28
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    step = (width - 2 * pad) / (len(values) - 1)
    points = " ".join(
        f"{pad + i * step:.2f},{height - pad - (v - lo) / span * (height - 2 * pad):.2f}"
        for i, v in enumerate(values)
    )
    color = "#3fb950" if values[-1] >= values[0] else "#f85149"
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Equity curve">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
        f'<text x="{pad}" y="18" fill="#8b949e" font-size="12">'
        f'{values[0]:,.0f} → {values[-1]:,.0f}</text></svg>'
    )


def _run_table(runs: list[dict[str, Any]], limit: int = 10) -> str:
    if not runs:
        return ""
    keys = ["sharpe", "cagr", "total_return", "max_drawdown", "turnover", "win_rate", "num_round_trips"]
    head = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
    rows = []
    for run in runs[:limit]:
        params = ", ".join(f"{k}={v}" for k, v in run.get("params", {}).items())
        cells = "".join(
            f"<td>{_fmt(run.get('metrics', {}).get(k), 'pct' if k in {'cagr','total_return','max_drawdown','win_rate'} else 'auto')}</td>"
            for k in keys
        )
        rows.append(f"<tr><td><code>{html.escape(params)}</code></td>{cells}</tr>")
    return (
        f"<table><thead><tr><th>Parameters</th>{head}</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_body(
    record: dict[str, Any],
    manifest: dict[str, Any],
    findings: list[dict[str, Any]],
    summary: str,
) -> str:
    kind = record.get("kind") or manifest.get("kind", "backtest")
    strategy = record.get("strategy", "—")
    title = manifest.get("title", "Experiment")
    parts = [
        f"<h1>{html.escape(title)}</h1>",
        f'<p class="sub">Strategy <code>{html.escape(str(strategy))}</code> · {html.escape(kind)} · '
        f'config <code>{manifest.get("config_hash", "")[:12]}</code> · data <code>{manifest.get("data_hash", "")[:12]}</code></p>',
    ]
    if summary:
        parts.append(f"<h2>Research summary</h2><p>{html.escape(summary)}</p>")
    if findings:
        parts.append("<h2>Suspicious-backtest review</h2>")
        for finding in findings:
            severity = finding.get("severity", "info")
            parts.append(
                f'<div class="finding {html.escape(severity)}"><span class="badge">{html.escape(severity)}</span> '
                f'<strong>{html.escape(finding.get("code", ""))}</strong> — {html.escape(finding.get("message", ""))}'
                + (f'<div class="muted">{html.escape(str(finding.get("evidence", "")))}</div>' if finding.get("evidence") else "")
                + "</div>"
            )
    metrics = record.get("metrics") or record.get("oos_metrics")
    if metrics:
        parts.append("<h2>Headline metrics</h2>")
        parts.append(_cards(metrics))
        series = record.get("series") or record.get("oos_series")
        if series:
            parts.append("<h2>Equity curve</h2>")
            parts.append(_chart(series))
        parts.append("<h2>All metrics</h2>")
        parts.append(_metric_table(metrics, skip={"math_engine"}))
    if kind == "sweep":
        parts.append("<h2>Top parameter sets</h2>")
        parts.append(_run_table(record.get("runs", [])))
        parts.append('<p class="muted">Ranked on <code>' + html.escape(str(record.get("objective"))) + "</code>. Ranking many configurations inflates selection risk; confirm with walk-forward.</p>")
    if kind == "walkforward":
        parts.append("<h2>Folds</h2>")
        rows = []
        for fold in record.get("folds", []):
            rows.append(
                "<tr>"
                f"<td>{fold.get('fold')}</td><td>{html.escape(str(fold.get('train_start')))} → {html.escape(str(fold.get('test_end')))}</td>"
                f"<td><code>{html.escape(json.dumps(fold.get('best_params', {}), sort_keys=True))}</code></td>"
                f"<td>{_fmt(fold.get('train_metrics', {}).get('sharpe'), 'ratio')}</td>"
                f"<td>{_fmt(fold.get('test_metrics', {}).get('sharpe'), 'ratio')}</td>"
                f"<td>{_fmt(fold.get('test_metrics', {}).get('total_return'), 'pct')}</td>"
                "</tr>"
            )
        parts.append(
            "<table><thead><tr><th>Fold</th><th>Window</th><th>Selected params</th>"
            "<th>Train Sharpe</th><th>Test Sharpe</th><th>Test return</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>"
        )
        if record.get("warnings"):
            parts.append("<ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in record["warnings"]) + "</ul>")
    parts.append("<h2>Reproducibility</h2>")
    meta = [
        ("Experiment", manifest.get("id")),
        ("Created", manifest.get("created_at")),
        ("Config hash", manifest.get("config_hash")),
        ("Data hash", manifest.get("data_hash")),
        ("Result hash", manifest.get("result_hash")),
        ("Math engine", manifest.get("math_engine")),
        ("Python", manifest.get("environment", {}).get("python")),
        ("Platform", manifest.get("environment", {}).get("platform")),
        ("Command", manifest.get("reproduction")),
    ]
    parts.append(
        '<div class="meta">'
        + "".join(
            f'<div><span class="k">{html.escape(k)}</span><code>{html.escape(str(v))}</code></div>'
            for k, v in meta if v
        )
        + "</div>"
    )
    parts.append(
        "<details><summary>Full configuration &amp; result JSON</summary><pre>"
        + html.escape(json.dumps({"config": manifest.get("config"), "record": record}, indent=2)[:200_000])
        + "</pre></details>"
    )
    return "".join(parts)


def build_store(root: str | Path | None = None) -> ExperimentStore:
    return ExperimentStore(root or os.environ.get("TRADELAB_ARTIFACTS", "artifacts"))
