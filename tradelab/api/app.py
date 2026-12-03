"""FastAPI service for running and reviewing experiments.

Research execution stays synchronous and in-process; the AI review endpoint is a
separate, read-only surface. For long production sweeps, put this behind a job
queue (the experiment store is already append-only and hash-addressed).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ..ai import ResearchAssistant, llm
from ..config import BacktestConfig, CostConfig
from ..data import generate_synthetic, load_csv, save_csv
from ..engine import run_strategy
from ..experiments import run_sweep
from ..metrics import native_available, native_version
from ..report import ExperimentStore
from ..strategies import list_strategies
from ..walkforward import run_walkforward

ARTIFACTS = os.environ.get("TRADELAB_ARTIFACTS", "artifacts")
REPORTS = os.environ.get("TRADELAB_REPORTS", "reports")
DEFAULT_ROWS = 2_000


class CostIn(BaseModel):
    commission_bps: float = Field(1.0, ge=0, le=500)
    slippage_bps: float = Field(2.0, ge=0, le=500)
    latency_bars: int = Field(1, ge=0, le=100)

    def to_config(self) -> CostConfig:
        return CostConfig(**self.model_dump())


class PortfolioIn(BaseModel):
    initial_capital: float = Field(100_000.0, gt=0)
    leverage: float = Field(1.0, gt=0, le=10)
    allow_short: bool = True
    bars_per_year: float = Field(252.0, gt=0)
    risk_free_rate: float = 0.0
    max_position_fraction: float = Field(1.0, gt=0, le=1)

    def to_config(self) -> BacktestConfig:
        return BacktestConfig(**self.model_dump())


class DataIn(BaseModel):
    data_path: str | None = None
    rows: int = Field(DEFAULT_ROWS, ge=50, le=200_000)
    seed: int = 42


class BacktestIn(DataIn):
    strategy: str = "sma_cross"
    params: dict[str, Any] = Field(default_factory=dict)
    costs: CostIn = Field(default_factory=CostIn)
    portfolio: PortfolioIn = Field(default_factory=PortfolioIn)


class SweepIn(DataIn):
    strategy: str = "sma_cross"
    param_grid: dict[str, list[Any]] | None = None
    strategy_params: dict[str, Any] = Field(default_factory=dict)
    costs: CostIn = Field(default_factory=CostIn)
    portfolio: PortfolioIn = Field(default_factory=PortfolioIn)
    objective: str = "sharpe"
    workers: int | None = Field(None, ge=1, le=32)


class WalkforwardIn(SweepIn):
    train_bars: int = Field(504, ge=20)
    test_bars: int = Field(126, ge=10)
    step_bars: int | None = Field(None, ge=1)


class ReviewIn(BaseModel):
    experiment_id: str
    use_llm: bool = False


class SyntheticIn(BaseModel):
    rows: int = Field(3_000, ge=50, le=200_000)
    seed: int = 42
    out: str = "data/synthetic.csv"


def _load_frame(request: DataIn):
    try:
        if request.data_path:
            return load_csv(request.data_path)
        return generate_synthetic(rows=request.rows, seed=request.seed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"data error: {exc}") from exc


def _data_source(request: DataIn) -> dict[str, Any]:
    return {
        "data_path": request.data_path,
        "rows": request.rows,
        "seed": request.seed,
    }


def create_app(
    artifacts: str | Path | None = None,
    reports: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="TradeLab API",
        version="1.0.0",
        description="Automated strategy research and backtesting harness.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    store = ExperimentStore(artifacts or ARTIFACTS, reports or REPORTS)
    assistant = ResearchAssistant()
    app.state.store = store
    app.state.assistant = assistant

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "native": native_available(),
            "native_version": native_version(),
            "strategies": [s["name"] for s in list_strategies()],
            "llm": llm.config_status(),
        }

    @app.get("/strategies")
    def strategies() -> list[dict[str, Any]]:
        return list_strategies()

    @app.post("/data/synthetic")
    def synthetic(payload: SyntheticIn) -> dict[str, Any]:
        try:
            frame = generate_synthetic(rows=payload.rows, seed=payload.seed)
            return save_csv(frame, payload.out).to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/backtest")
    def backtest(payload: BacktestIn) -> dict[str, Any]:
        frame = _load_frame(payload)
        if payload.strategy not in {s["name"] for s in list_strategies()}:
            raise HTTPException(status_code=404, detail=f"unknown strategy {payload.strategy}")
        costs, portfolio = payload.costs.to_config(), payload.portfolio.to_config()
        try:
            result = run_strategy(
                frame,
                payload.strategy,
                payload.params,
                costs=costs,
                backtest=portfolio,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        record = result.to_dict()
        config = {
            "kind": "backtest",
            "strategy": payload.strategy,
            "params": result.params,
            "costs": costs.to_dict(),
            "portfolio": portfolio.to_dict(),
            "data_source": _data_source(payload),
        }
        manifest = store.save(
            record,
            kind="backtest",
            config=config,
            data_hash=result.data_hash,
            reproduction=f"python -m tradelab backtest --strategy {payload.strategy} --params '{result.params}'",
            title=f"Backtest · {payload.strategy}",
        )
        return {
            "experiment_id": manifest["id"],
            "report_url": f"/reports/{manifest['id']}",
            "manifest": manifest,
            "result": record,
        }

    @app.post("/sweep")
    def sweep(payload: SweepIn) -> dict[str, Any]:
        frame = _load_frame(payload)
        costs, portfolio = payload.costs.to_config(), payload.portfolio.to_config()
        try:
            result = run_sweep(
                frame,
                payload.strategy,
                payload.param_grid,
                costs=costs,
                backtest=portfolio,
                workers=payload.workers,
                objective=payload.objective,
                strategy_params=payload.strategy_params,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        config = {
            "kind": "sweep",
            "strategy": payload.strategy,
            "param_grid": payload.param_grid,
            "strategy_params": payload.strategy_params,
            "costs": costs.to_dict(),
            "portfolio": portfolio.to_dict(),
            "objective": payload.objective,
            "workers": payload.workers,
            "data_source": _data_source(payload),
        }
        manifest = store.save(
            result,
            kind="sweep",
            config=config,
            data_hash=result["data"]["hash"],
            reproduction=f"python -m tradelab sweep --strategy {payload.strategy} --objective {payload.objective}",
            title=f"Sweep · {payload.strategy}",
        )
        return {
            "experiment_id": manifest["id"],
            "report_url": f"/reports/{manifest['id']}",
            "manifest": manifest,
            "result": result,
        }

    @app.post("/walkforward")
    def walkforward(payload: WalkforwardIn) -> dict[str, Any]:
        frame = _load_frame(payload)
        costs, portfolio = payload.costs.to_config(), payload.portfolio.to_config()
        try:
            result = run_walkforward(
                frame,
                payload.strategy,
                payload.param_grid,
                train_bars=payload.train_bars,
                test_bars=payload.test_bars,
                step_bars=payload.step_bars,
                costs=costs,
                backtest=portfolio,
                workers=payload.workers,
                objective=payload.objective,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        config = {
            "kind": "walkforward",
            "strategy": payload.strategy,
            "param_grid": payload.param_grid,
            "strategy_params": payload.strategy_params,
            "costs": costs.to_dict(),
            "portfolio": portfolio.to_dict(),
            "objective": payload.objective,
            "workers": payload.workers,
            "train_bars": payload.train_bars,
            "test_bars": payload.test_bars,
            "step_bars": payload.step_bars,
            "data_source": _data_source(payload),
        }
        manifest = store.save(
            result,
            kind="walkforward",
            config=config,
            data_hash=result["data"]["hash"],
            reproduction=f"python -m tradelab walkforward --strategy {payload.strategy}",
            title=f"Walk-forward · {payload.strategy}",
        )
        return {
            "experiment_id": manifest["id"],
            "report_url": f"/reports/{manifest['id']}",
            "manifest": manifest,
            "result": result,
        }

    @app.get("/experiments")
    def experiments() -> list[dict[str, Any]]:
        return store.list()

    @app.get("/experiments/{experiment_id}")
    def experiment(experiment_id: str) -> dict[str, Any]:
        try:
            return store.load(experiment_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="experiment not found") from exc

    @app.post("/assistant/review")
    def assistant_review(payload: ReviewIn) -> dict[str, Any]:
        try:
            record = store.record(payload.experiment_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="experiment not found") from exc
        review = assistant.review(record, use_llm=payload.use_llm)
        store.annotate(
            payload.experiment_id,
            summary=review["summary"],
            findings=review["findings"],
        )
        review["experiment_id"] = payload.experiment_id
        review["report_url"] = f"/reports/{payload.experiment_id}"
        return review

    @app.get("/reports/{experiment_id}", response_class=HTMLResponse)
    def report(experiment_id: str) -> HTMLResponse:
        try:
            store.manifest(experiment_id)
            path = store.render_html(
                experiment_id,
                findings=store.load(experiment_id).get("findings"),
                summary=store.load(experiment_id).get("summary", ""),
            )
            return HTMLResponse(path.read_text())
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="experiment not found") from exc

    return app


app = create_app()
