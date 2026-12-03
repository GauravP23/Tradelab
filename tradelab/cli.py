"""TradeLab command line interface."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from typing import Any

from .ai import ResearchAssistant
from .config import BacktestConfig, CostConfig, fingerprint
from .data import generate_synthetic, load_csv, save_csv
from .engine import run_strategy
from .experiments import run_sweep
from .metrics import native_version
from .report import ExperimentStore, _json_safe
from .strategies import list_strategies
from .walkforward import run_walkforward


# ------------------------------------------------------------------ helpers
def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifacts", default="artifacts", help="artifact directory")
    parser.add_argument("--reports", default="reports", help="HTML report directory")


def _data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default=None, help="OHLCV CSV path (default: synthetic)")
    parser.add_argument("--rows", type=int, default=3_000, help="synthetic rows")
    parser.add_argument("--seed", type=int, default=42, help="synthetic data seed")
    parser.add_argument("--commission", type=float, default=1.0, help="commission bps")
    parser.add_argument("--slippage", type=float, default=2.0, help="slippage bps")
    parser.add_argument("--latency", type=int, default=1, help="execution latency in bars")


def _frame(args: argparse.Namespace):
    if args.data:
        return load_csv(args.data)
    return generate_synthetic(rows=args.rows, seed=args.seed)


def _costs(args: argparse.Namespace) -> CostConfig:
    return CostConfig(
        commission_bps=args.commission,
        slippage_bps=args.slippage,
        latency_bars=args.latency,
    )


def _portfolio() -> BacktestConfig:
    return BacktestConfig()


def _parse_json(value: str | None, default: Any) -> Any:
    if value is None:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid JSON: {exc}") from exc


def _data_source(args: argparse.Namespace) -> dict[str, Any]:
    return {"data_path": args.data, "rows": args.rows, "seed": args.seed}


def _print_table(headers: list[str], rows: list[list[str]], indent: str = "") -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = indent + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print(indent + "  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print(indent + "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))


def _fmt(value: Any, pct: bool = False, money: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if pct:
            return f"{value * 100:6.2f}%"
        if money:
            return f"${value:,.0f}"
        return f"{value:7.3f}"
    return str(value)


def _print_metrics(metrics: dict[str, Any], title: str = "Metrics") -> None:
    print(f"\n{title}")
    rows = [
        ["Total return", _fmt(metrics.get("total_return"), pct=True)],
        ["CAGR", _fmt(metrics.get("cagr"), pct=True)],
        ["Sharpe", _fmt(metrics.get("sharpe"))],
        ["Sortino", _fmt(metrics.get("sortino"))],
        ["Max drawdown", _fmt(metrics.get("max_drawdown"), pct=True)],
        ["Calmar", _fmt(metrics.get("calmar"))],
        ["Turnover / yr", _fmt(metrics.get("turnover"))],
        ["Win rate", _fmt(metrics.get("win_rate"), pct=True)],
        ["Profit factor", _fmt(metrics.get("profit_factor"))],
        ["Round trips", str(metrics.get("num_round_trips", 0))],
        ["Final equity", _fmt(metrics.get("final_equity"), money=True)],
        ["Benchmark", _fmt(metrics.get("benchmark_return"), pct=True)],
        ["Math engine", str(metrics.get("math_engine"))],
    ]
    _print_table(["Field", "Value"], rows, indent="  ")


def _save_backtest(store: ExperimentStore, record: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    reproduction = _reproduction_backtest(args, record)
    return store.save(
        record,
        kind="backtest",
        config=config,
        data_hash=record.get("data_hash", ""),
        reproduction=reproduction,
        title=f"Backtest · {record.get('strategy')}",
    )


def _reproduction_backtest(args: argparse.Namespace, record: dict[str, Any]) -> str:
    params = json.dumps(record.get("params", {}), separators=(",", ":"))
    bits = [
        "python -m tradelab backtest",
        f"--strategy {record.get('strategy')}",
        f"--params '{params}'",
    ]
    bits.extend(_common_bits(args))
    return " ".join(bits)


def _common_bits(args: argparse.Namespace) -> list[str]:
    bits = [f"--rows {args.rows}", f"--seed {args.seed}", f"--commission {args.commission}", f"--slippage {args.slippage}", f"--latency {args.latency}"]
    if getattr(args, "data", None):
        bits.append(f"--data {args.data}")
    return bits


def _load_source(config: dict[str, Any]):
    source = config.get("data_source", {})
    if source.get("data_path"):
        return load_csv(source["data_path"])
    return generate_synthetic(rows=int(source.get("rows", 3_000)), seed=int(source.get("seed", 42)))


def _run_from_config(config: dict[str, Any]) -> dict[str, Any]:
    frame = _load_source(config)
    costs = CostConfig(**config["costs"])
    portfolio = BacktestConfig(**config["portfolio"])
    kind = config.get("kind", "backtest")
    if kind == "backtest":
        result = run_strategy(
            frame,
            config["strategy"],
            config.get("params", {}),
            costs=costs,
            backtest=portfolio,
        )
        return result.to_dict()
    if kind == "sweep":
        return run_sweep(
            frame,
            config["strategy"],
            config.get("param_grid"),
            costs=costs,
            backtest=portfolio,
            workers=config.get("workers"),
            objective=config.get("objective", "sharpe"),
            strategy_params=config.get("strategy_params") or {},
        )
    if kind == "walkforward":
        return run_walkforward(
            frame,
            config["strategy"],
            config.get("param_grid"),
            train_bars=int(config.get("train_bars", 504)),
            test_bars=int(config.get("test_bars", 126)),
            step_bars=config.get("step_bars"),
            costs=costs,
            backtest=portfolio,
            workers=config.get("workers"),
            objective=config.get("objective", "sharpe"),
        )
    raise ValueError(f"unknown experiment kind {kind!r}")


# ------------------------------------------------------------------ commands
def cmd_generate(args: argparse.Namespace) -> int:
    frame = generate_synthetic(rows=args.rows, seed=args.seed)
    summary = save_csv(frame, args.out)
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    frame = _frame(args)
    params = _parse_json(args.params, {})
    costs = _costs(args)
    result = run_strategy(frame, args.strategy, params, costs=costs, backtest=_portfolio())
    record = result.to_dict()
    _print_metrics(record["metrics"], f"Backtest · {args.strategy}")
    if args.no_save:
        return 0
    store = ExperimentStore(args.artifacts, args.reports)
    config = {
        "kind": "backtest",
        "strategy": args.strategy,
        "params": result.params,
        "costs": costs.to_dict(),
        "portfolio": _portfolio().to_dict(),
        "data_source": _data_source(args),
    }
    manifest = _save_backtest(store, record, config, args)
    print(f"\nExperiment: {manifest['id']}")
    print(f"Report:     {manifest['files']['html']}")
    print(f"Reproduce:  {manifest['reproduction']}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    frame = _frame(args)
    grid = _parse_json(args.grid, None)
    strategy_params = _parse_json(args.strategy_params, {})
    costs = _costs(args)
    started = time.perf_counter()
    result = run_sweep(
        frame,
        args.strategy,
        grid,
        costs=costs,
        backtest=_portfolio(),
        workers=args.workers,
        objective=args.objective,
        strategy_params=strategy_params,
    )
    elapsed = time.perf_counter() - started
    best = result["best"] or {}
    rows = []
    for run in result["runs"][:10]:
        metrics = run["metrics"]
        rows.append(
            [
                json.dumps(run["params"], separators=(",", ":")),
                _fmt(metrics.get("sharpe")),
                _fmt(metrics.get("cagr"), pct=True),
                _fmt(metrics.get("max_drawdown"), pct=True),
                _fmt(metrics.get("turnover")),
                _fmt(metrics.get("win_rate"), pct=True),
                str(metrics.get("num_round_trips", 0)),
            ]
        )
    print(f"\nSweep · {args.strategy} · {result['num_runs']} runs in {elapsed:.2f}s "
          f"(workers={result['workers']}, objective={args.objective})")
    _print_table(["Params", "Sharpe", "CAGR", "MaxDD", "Turnover", "Win", "Trades"], rows, indent="  ")
    if best:
        print("\nBest configuration:")
        print(f"  {json.dumps(best['params'], indent=2)}")
        _print_metrics(best["metrics"], "Best metrics")
    if args.no_save:
        return 0
    store = ExperimentStore(args.artifacts, args.reports)
    config = {
        "kind": "sweep",
        "strategy": args.strategy,
        "param_grid": grid,
        "strategy_params": strategy_params,
        "costs": costs.to_dict(),
        "portfolio": _portfolio().to_dict(),
        "objective": args.objective,
        "workers": args.workers,
        "data_source": _data_source(args),
    }
    reproduction = (
        f"python -m tradelab sweep --strategy {args.strategy} "
        f"--grid '{json.dumps(grid, separators=(',', ':'))}' --objective {args.objective} "
        + " ".join(_common_bits(args))
        + (f" --workers {args.workers}" if args.workers else "")
        + (
            f" --strategy-params '{json.dumps(strategy_params, separators=(',', ':'))}'"
            if strategy_params
            else ""
        )
    )
    manifest = store.save(
        result,
        kind="sweep",
        config=config,
        data_hash=result["data"]["hash"],
        reproduction=reproduction,
        title=f"Sweep · {args.strategy}",
    )
    print(f"\nExperiment: {manifest['id']}")
    print(f"Report:     {manifest['files']['html']}")
    return 0


def cmd_walkforward(args: argparse.Namespace) -> int:
    frame = _frame(args)
    grid = _parse_json(args.grid, None)
    costs = _costs(args)
    started = time.perf_counter()
    result = run_walkforward(
        frame,
        args.strategy,
        grid,
        train_bars=args.train,
        test_bars=args.test,
        step_bars=args.step,
        costs=costs,
        backtest=_portfolio(),
        workers=args.workers,
        objective=args.objective,
    )
    elapsed = time.perf_counter() - started
    rows = []
    for fold in result["folds"]:
        rows.append(
            [
                str(fold["fold"]),
                fold["train_start"][:10] + "→" + fold["test_end"][:10],
                json.dumps(fold["best_params"], separators=(",", ":")),
                _fmt(fold["train_metrics"].get("sharpe")),
                _fmt(fold["test_metrics"].get("sharpe")),
                _fmt(fold["test_metrics"].get("total_return"), pct=True),
            ]
        )
    print(f"\nWalk-forward · {args.strategy} · {result['num_folds']} folds in {elapsed:.2f}s")
    _print_table(["Fold", "Window", "Params", "Train", "Test", "Test ret"], rows, indent="  ")
    _print_metrics(result["oos_metrics"], "Stitched out-of-sample metrics")
    for warning in result["warnings"]:
        print(f"  ! {warning}")
    if args.no_save:
        return 0
    store = ExperimentStore(args.artifacts, args.reports)
    config = {
        "kind": "walkforward",
        "strategy": args.strategy,
        "param_grid": grid,
        "costs": costs.to_dict(),
        "portfolio": _portfolio().to_dict(),
        "objective": args.objective,
        "workers": args.workers,
        "train_bars": args.train,
        "test_bars": args.test,
        "step_bars": args.step,
        "data_source": _data_source(args),
    }
    reproduction = (
        f"python -m tradelab walkforward --strategy {args.strategy} "
        f"--grid '{json.dumps(grid, separators=(',', ':'))}' "
        f"--train {args.train} --test {args.test}"
        + (f" --step {args.step}" if args.step else "")
        + " ".join([" "] + _common_bits(args))
    )
    manifest = store.save(
        result,
        kind="walkforward",
        config=config,
        data_hash=result["data"]["hash"],
        reproduction=reproduction,
        title=f"Walk-forward · {args.strategy}",
    )
    print(f"\nExperiment: {manifest['id']}")
    print(f"Report:     {manifest['files']['html']}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    rows = args.rows or 1_800
    frame = generate_synthetic(rows=rows, seed=args.seed)
    print(f"TradeLab demo · {len(frame)} synthetic bars · seed {args.seed} · "
          f"native={native_version() or 'python fallback'}")
    costs = CostConfig()
    strategies = [
        ("sma_cross", {"fast": 20, "slow": 60}),
        ("mean_reversion", {}),
        ("momentum", {}),
        ("buy_hold", {}),
    ]
    rows_out = []
    store = ExperimentStore(args.artifacts, args.reports)
    for name, params in strategies:
        result = run_strategy(frame, name, params, costs=costs)
        metrics = result.metrics
        rows_out.append(
            [
                name,
                json.dumps(params, separators=(",", ":")),
                _fmt(metrics.get("sharpe")),
                _fmt(metrics.get("cagr"), pct=True),
                _fmt(metrics.get("max_drawdown"), pct=True),
                _fmt(metrics.get("turnover")),
                _fmt(metrics.get("win_rate"), pct=True),
            ]
        )
        config = {
            "kind": "backtest",
            "strategy": name,
            "params": result.params,
            "costs": costs.to_dict(),
            "portfolio": _portfolio().to_dict(),
            "data_source": {"data_path": None, "rows": rows, "seed": args.seed},
        }
        store.save(
            result.to_dict(),
            kind="backtest",
            config=config,
            data_hash=result.data_hash,
            reproduction=f"python -m tradelab demo --rows {rows} --seed {args.seed}",
            title=f"Backtest · {name}",
        )
    _print_table(["Strategy", "Params", "Sharpe", "CAGR", "MaxDD", "Turnover", "Win"], rows_out, indent="  ")

    print("\nRunning a small parameter sweep (parallel)...")
    sweep = run_sweep(
        frame,
        "sma_cross",
        {"fast": [10, 20], "slow": [40, 80]},
        costs=costs,
        workers=args.workers,
        objective="sharpe",
    )
    best = sweep["best"]
    if best:
        print(f"Best sweep params: {best['params']} · Sharpe {best['metrics']['sharpe']:.3f}")
    sweep_config = {
        "kind": "sweep",
        "strategy": "sma_cross",
        "param_grid": {"fast": [10, 20], "slow": [40, 80]},
        "costs": costs.to_dict(),
        "portfolio": _portfolio().to_dict(),
        "objective": "sharpe",
        "workers": args.workers,
        "data_source": {"data_path": None, "rows": rows, "seed": args.seed},
    }
    sweep_manifest = store.save(
        sweep,
        kind="sweep",
        config=sweep_config,
        data_hash=sweep["data"]["hash"],
        reproduction=f"python -m tradelab demo --rows {rows} --seed {args.seed}",
        title="Sweep · sma_cross",
    )

    print("\nRunning walk-forward validation (parallel sweeps per fold)...")
    walk = run_walkforward(
        frame,
        "sma_cross",
        {"fast": [10, 20], "slow": [40, 80]},
        train_bars=350,
        test_bars=150,
        step_bars=150,
        costs=costs,
        workers=args.workers,
        objective="sharpe",
    )
    print(f"OOS Sharpe {walk['oos_metrics']['sharpe']:.3f} · "
          f"OOS return {walk['oos_metrics']['total_return'] * 100:.2f}% · "
          f"{walk['num_folds']} folds")
    walk_config = {
        "kind": "walkforward",
        "strategy": "sma_cross",
        "param_grid": {"fast": [10, 20], "slow": [40, 80]},
        "costs": costs.to_dict(),
        "portfolio": _portfolio().to_dict(),
        "objective": "sharpe",
        "workers": args.workers,
        "train_bars": 350,
        "test_bars": 150,
        "step_bars": 150,
        "data_source": {"data_path": None, "rows": rows, "seed": args.seed},
    }
    walk_manifest = store.save(
        walk,
        kind="walkforward",
        config=walk_config,
        data_hash=walk["data"]["hash"],
        reproduction=f"python -m tradelab demo --rows {rows} --seed {args.seed}",
        title="Walk-forward · sma_cross",
    )

    assistant = ResearchAssistant()
    review = assistant.review(walk)
    store.annotate(walk_manifest["id"], summary=review["summary"], findings=review["findings"])
    print("\nAI research review (advisory only):")
    print(textwrap.fill(review["summary"], width=96, initial_indent="  ", subsequent_indent="  "))
    if review["findings"]:
        for finding in review["findings"]:
            print(f"  [{finding['severity']}] {finding['code']}: {finding['message']}")
    else:
        print("  no suspicious patterns flagged")
    if review["suggestions"]:
        print("\nProposed parameter variations (must be validated):")
        for proposal in review["suggestions"][:3]:
            print(f"  - {proposal['params']} · {proposal['rationale']}")
    print(f"\nSweep report:         {sweep_manifest['files']['html']}")
    print(f"Walk-forward report:  {walk_manifest['files']['html']}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.artifacts, args.reports)
    manifests = store.list()
    if not manifests:
        print("No experiments yet. Try: python -m tradelab demo")
        return 0
    rows = [
        [m["id"], m["kind"], str(m.get("title", ""))[:38], m.get("created_at", "")]
        for m in manifests[:50]
    ]
    _print_table(["Experiment ID", "Kind", "Title", "Created"], rows)
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.artifacts, args.reports)
    record = store.record(args.id)
    assistant = ResearchAssistant()
    review = assistant.review(record, use_llm=args.llm)
    store.annotate(args.id, summary=review["summary"], findings=review["findings"])
    print(textwrap.fill(review["summary"], width=96))
    if review["findings"]:
        print("\nFindings:")
        for finding in review["findings"]:
            print(f"  [{finding['severity']}] {finding['code']}: {finding['message']}")
            if finding.get("evidence"):
                print(f"        {finding['evidence']}")
    else:
        print("\nNo suspicious patterns detected by the rule set.")
    if review["suggestions"]:
        print("\nSuggested parameter variations (hypotheses only):")
        for proposal in review["suggestions"]:
            print(f"  - {proposal['params']} · {proposal['rationale']}")
    print(f"\nGuardrail: {review['guardrail']}")
    print(f"LLM used: {review['llm_used']} · report annotated.")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.artifacts, args.reports)
    payload = store.load(args.id)
    manifest, saved = payload["manifest"], payload["record"]
    config = manifest["config"]
    print(f"Re-running {args.id} from recorded configuration...")
    rerun = _run_from_config(config)
    saved_hash = manifest["result_hash"]
    rerun_hash = fingerprint(_json_safe(rerun))
    data_hash_ok = not manifest.get("data_hash") or manifest["data_hash"] == (
        rerun.get("data_hash") or rerun.get("data", {}).get("hash")
    )
    print(f"  data hash match:   {data_hash_ok}")
    print(f"  result hash match: {saved_hash == rerun_hash}")
    print(f"  saved:  {saved_hash[:16]}…")
    print(f"  rerun:  {rerun_hash[:16]}…")
    if saved_hash != rerun_hash:
        print("  ! Results differ. Check dependency versions, native kernel and input data.")
        return 1
    print("  Reproduced exactly.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.artifacts, args.reports)
    try:
        payload = store.load(args.id)
    except (FileNotFoundError, ValueError):
        print(f"experiment not found: {args.id}", file=sys.stderr)
        return 1
    path = store.render_html(args.id, findings=payload.get("findings"), summary=payload.get("summary", ""))
    print(path.resolve())
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.app import create_app

    application = create_app(artifacts=args.artifacts, reports=args.reports)
    print(f"TradeLab API on http://{args.host}:{args.port}/docs")
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def cmd_strategies(args: argparse.Namespace) -> int:
    print(json.dumps(list_strategies(), indent=2))
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tradelab",
        description="TradeLab — reproducible strategy research harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="end-to-end tour: comparison, sweep, walk-forward, AI review")
    _common(p)
    p.add_argument("--rows", type=int, default=1_800)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("generate-data", help="write deterministic synthetic OHLCV CSV")
    p.add_argument("--rows", type=int, default=3_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/synthetic.csv")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("backtest", help="run one strategy configuration")
    _common(p)
    _data_args(p)
    p.add_argument("--strategy", default="sma_cross")
    p.add_argument("--params", default=None, help="JSON object, e.g. '{\"fast\":10,\"slow\":40}'")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("sweep", help="parallel parameter sweep")
    _common(p)
    _data_args(p)
    p.add_argument("--strategy", default="sma_cross")
    p.add_argument("--grid", default=None, help="JSON object mapping params to value lists")
    p.add_argument("--strategy-params", default=None, help="fixed overrides (JSON)")
    p.add_argument("--objective", default="sharpe", choices=["sharpe", "sortino", "calmar", "total_return", "cagr"])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("walkforward", help="rolling out-of-sample validation")
    _common(p)
    _data_args(p)
    p.add_argument("--strategy", default="sma_cross")
    p.add_argument("--grid", default=None)
    p.add_argument("--objective", default="sharpe", choices=["sharpe", "sortino", "calmar", "total_return", "cagr"])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--train", type=int, default=504)
    p.add_argument("--test", type=int, default=126)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_walkforward)

    p = sub.add_parser("list", help="list stored experiments")
    _common(p)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("review", help="AI research review of a stored experiment")
    _common(p)
    p.add_argument("--id", required=True)
    p.add_argument("--llm", action="store_true", help="use configured LLM for narrative (never executes)")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("verify", help="re-run an experiment and compare result hashes")
    _common(p)
    p.add_argument("--id", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("report", help="(re)generate an HTML report")
    _common(p)
    p.add_argument("--id", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("strategies", help="list built-in strategies and grids")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("serve", help="start the FastAPI service")
    _common(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
