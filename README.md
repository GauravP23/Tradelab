# TradeLab

**An automated strategy research and backtesting harness.**

TradeLab is not another trading strategy. It is a lab for testing whether a
strategy is genuinely good or just lucky — with realistic costs, parallel
experiments, walk-forward validation, reproducible reports, and an AI reviewer
that cannot execute trades.

`Python 3.12 · NumPy · Pandas · FastAPI · pybind11/C++20`

---

## What it does

- **Loads market data** — OHLCV CSV files or deterministic synthetic data.
- **Runs multiple strategies** under identical data, costs and timing.
- **Models real execution** — commission, slippage and latency in bars.
- **Sweeps parameters** in parallel across all CPU cores.
- **Validates out-of-sample** with rolling walk-forward folds.
- **Scores results** — Sharpe, Sortino, max drawdown, turnover, win rate, Calmar.
- **Writes reproducible reports** — config/data/result hashes + HTML.
- **Reviews suspicious results** — an advisory AI assistant flags overfitting risks.

---

## Quick start

```bash
cd tradelab

# Python dependencies
python3 -m pip install --user -r requirements.txt

# Optional C++ acceleration
bash scripts/build_cpp.sh

# Tests
python3 -m pytest

# Full demo: comparison → sweep → walk-forward → AI review
python3 -m tradelab demo

# API + interactive docs
python3 -m tradelab serve --port 8000
# http://127.0.0.1:8000/docs
```

The demo writes JSON artifacts to `artifacts/` and HTML reports to `reports/`.

---

## Why walk-forward matters

Anyone can try 100 settings, pick the best backtest, and look like a genius.
That is usually **overfitting**.

TradeLab uses **walk-forward validation**:

1. Tune parameters on an old window.
2. Test them on the next, unseen window.
3. Roll forward and repeat.
4. Judge the strategy only on the stitched out-of-sample results.

The included demo deliberately **rejects** a strategy that looks acceptable
in-sample but collapses out-of-sample.

---

## How it works

```
Market data
   ↓
Strategy signals {-1, 0, +1}
   ↓
Execution engine (latency, slippage, commission)
   ↓
Equity curve + trades
   ↓
Metrics / sweeps / walk-forward
   ↓
Reports + AI review
```

A signal on bar `t` fills at the open of bar `t + 1 + latency`. It can never
fill on the bar that produced it, so look-ahead is impossible by construction.

---

## Built-in strategies

| Name | Idea |
|---|---|
| `sma_cross` | Long above the slow SMA, short below |
| `mean_reversion` | Fade price extremes, exit on reversion |
| `momentum` | Trade the sign of trailing returns |
| `buy_hold` | Always long; benchmark |

---

## AI assistant (advisory only)

The assistant:

- summarises experiment results,
- proposes parameter variations (hypotheses to re-test),
- flags suspicious backtests — implausible Sharpe, near-linear equity, too few
  trades, parameter cliffs, out-of-sample collapse.

**Guardrail:** it reads finished results only. It has no access to the engine,
cannot run a backtest, and cannot place orders.

An optional OpenAI-compatible LLM can add narrative; deterministic rules work
fully offline.

```bash
export TRADELAB_LLM_BASE_URL=...   # optional
export TRADELAB_LLM_API_KEY=...
export TRADELAB_LLM_MODEL=...
python3 -m tradelab review --id exp_... --llm
```

---

## Reproducibility

Every experiment stores a config hash, data hash, result hash and environment
details. Verify that a run can be reproduced exactly:

```bash
python3 -m tradelab list
python3 -m tradelab verify --id exp_...
```

```
data hash match:   True
result hash match: True
Reproduced exactly.
```

---

## CLI

```bash
python3 -m tradelab demo
python3 -m tradelab generate-data --rows 3000 --seed 42 --out data/synthetic.csv
python3 -m tradelab backtest --strategy sma_cross --params '{"fast":20,"slow":60}'
python3 -m tradelab sweep --strategy sma_cross --grid '{"fast":[5,10,20],"slow":[40,60,90]}'
python3 -m tradelab walkforward --strategy sma_cross --train 504 --test 126
python3 -m tradelab review --id exp_...
python3 -m tradelab serve --port 8000
```

Useful options: `--data FILE`, `--workers N`, `--commission`, `--slippage`,
`--latency`, `--objective`, `--no-save`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and native kernel status |
| GET | `/strategies` | Strategies and parameter grids |
| POST | `/backtest` | Single backtest |
| POST | `/sweep` | Parallel parameter sweep |
| POST | `/walkforward` | Walk-forward validation |
| GET | `/experiments` | List experiments |
| POST | `/assistant/review` | Advisory review |
| GET | `/reports/{id}` | HTML report |

Example:

```bash
curl -X POST http://127.0.0.1:8000/sweep \
  -H 'Content-Type: application/json' \
  -d '{"strategy":"sma_cross","param_grid":{"fast":[5,10,20],"slow":[40,60]},"workers":4}'
```

---

## Project layout

```
tradelab/
├── tradelab/
│   ├── data.py, config.py, metrics.py
│   ├── experiments.py, walkforward.py, report.py
│   ├── strategies/          # SMA, mean reversion, momentum, buy & hold
│   ├── engine/backtester.py # latency, costs, fills, round trips
│   ├── ai/                  # advisory review + optional LLM
│   ├── api/app.py           # FastAPI
│   └── cli.py
├── cpp/metrics.cpp          # pybind11 performance kernel
├── tests/                   # 49 tests
├── configs/
├── scripts/build_cpp.sh
├── requirements.txt
└── README.md
```

---

## Status and limits

- **49/49 tests passing**, demo and API verified, experiments reproduce exactly.
- Native C++ kernel is optional; Python fallback always works.
- Fills are simulated at the next open; no limit/stop matching or live trading.
- No borrow/financing costs, database or job queue yet.
- Synthetic data is for demonstration — use real OHLCV data for conclusions.
