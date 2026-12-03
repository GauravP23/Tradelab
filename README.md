# TradeLab

**An automated strategy research and backtesting harness.**

Not another trading strategy — a lab for testing whether a strategy is real or
just lucky. It adds realistic costs, parallel experiments, out-of-sample
validation, reproducible reports and an advisory AI reviewer.

`Python · NumPy · Pandas · FastAPI · C++`

---

## Features

- Load OHLCV CSV data or generate deterministic synthetic data.
- Run multiple strategies under identical market conditions.
- Model commission, slippage and execution latency.
- Run parallel parameter sweeps across CPU cores.
- Validate with rolling walk-forward folds.
- Score Sharpe, Sortino, drawdown, turnover, win rate and Calmar.
- Generate reproducible JSON and HTML reports with content hashes.
- Get an AI review that flags overfitting and suspicious backtests.

---

## Quick start

```bash
python3 -m pip install --user -r requirements.txt
bash scripts/build_cpp.sh          # optional C++ acceleration
python3 -m pytest                  # 49 tests
python3 -m tradelab demo           # comparison → sweep → walk-forward → AI review
python3 -m tradelab serve          # API at http://127.0.0.1:8000/docs
```

Reports go to `reports/`, experiment artifacts to `artifacts/`.

---

## How it works

```
Data → strategy signals → execution engine → equity/trades → metrics → report
```

A signal on bar `t` fills at the open of bar `t + 1 + latency`, so it can never
trade on the bar that produced it. Every fill pays commission and adverse
slippage.

**Walk-forward validation** tunes parameters on an old window, tests them on the
next unseen window, then rolls forward. Only stitched out-of-sample results are
judged. The included demo correctly rejects a strategy that looks fine in-sample
but collapses out-of-sample.

Built-in strategies: `sma_cross`, `mean_reversion`, `momentum`, `buy_hold`.

---

## AI reviewer (advisory only)

It summarises results, suggests parameter variations to re-test, and flags
problems such as:

- implausible Sharpe or near-linear equity curves,
- too few trades or extreme turnover,
- parameter cliffs and multiple-testing risk,
- out-of-sample degradation.

**Guardrail:** the assistant reads completed results only. It cannot run a
backtest, change a live run, or place orders. Optional LLM narrative is disabled
by default and configured with `TRADELAB_LLM_BASE_URL`, `TRADELAB_LLM_API_KEY`
and `TRADELAB_LLM_MODEL`.

---

## Reproducibility

Each experiment stores a config hash, data hash, result hash and environment
details. Confirm a run reproduces exactly:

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
python3 -m tradelab backtest --strategy sma_cross --params '{"fast":20,"slow":60}'
python3 -m tradelab sweep --strategy sma_cross --grid '{"fast":[5,10,20],"slow":[40,60]}'
python3 -m tradelab walkforward --strategy sma_cross --train 504 --test 126
python3 -m tradelab review --id exp_...
python3 -m tradelab serve --port 8000
```

Useful options: `--data FILE`, `--rows`, `--seed`, `--workers`, `--commission`,
`--slippage`, `--latency`, `--objective`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and kernel status |
| POST | `/backtest` | Single backtest |
| POST | `/sweep` | Parallel sweep |
| POST | `/walkforward` | Walk-forward validation |
| POST | `/assistant/review` | Advisory review |
| GET | `/reports/{id}` | HTML report |

Interactive docs: `http://127.0.0.1:8000/docs`

---

## Project layout

```
tradelab/
├── tradelab/            # data, engine, strategies, metrics, sweeps, reports, AI, API
│   ├── strategies/      # sma_cross, mean_reversion, momentum, buy_hold
│   ├── engine/          # latency, costs, fills, round trips
│   └── ai/              # advisory review + optional LLM
├── cpp/metrics.cpp      # optional pybind11 performance kernel
├── tests/               # 49 tests
└── scripts/build_cpp.sh
```

---

## Status and limits

- 49/49 tests passing; demo, API and exact reproduction verified.
- Native C++ kernel is optional; Python fallback always works.
- Fills use the next open; no limit/stop matching or live trading.
- No borrow/financing costs, database or job queue yet.
- Use real OHLCV data for conclusions; synthetic data is for demonstration.
