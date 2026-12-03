# TradeLab — Automated Strategy Research & Backtesting Harness

TradeLab is not another trading strategy. It is a **research harness** for testing
strategy families under identical market conditions: deterministic data, explicit
execution costs, parallel parameter sweeps, walk-forward validation, reproducible
reports, and an advisory AI reviewer that can never enter the execution loop.

```
Python 3.12 · NumPy · Pandas · FastAPI · pybind11/C++20
```

---

## Feature map

| Requirement | Implementation |
|---|---|
| Load historical market data | OHLCV CSV loader with validation, plus a seeded synthetic generator with volatility regimes |
| Run multiple strategies under the same conditions | Shared `run_strategy` engine, identical costs/latency/data hash for every strategy |
| Transaction costs, slippage, latency | `CostConfig` charged on every fill; latency scheduled in bars; fills at the next available open |
| Parameter sweeps | Cartesian grid search with stable ordering and process-pool parallelism |
| Walk-forward validation | Rolling train/test folds; parameters selected only in-sample, OOS returns stitched for headline metrics |
| Sharpe, drawdown, turnover, win rate | Full metrics module with Sortino, Calmar, profit factor, exposure, benchmark comparison |
| Parallel experiments | `ProcessPoolExecutor`, deterministic result ordering, parallel == sequential verified by tests |
| Reproducible reports | Config/data/result SHA-256 hashes, environment manifest, self-contained HTML, `tradelab verify` re-runs and compares hashes |
| AI research assistant | Deterministic review rules + parameter proposals; optional external LLM for narrative only; no execution capability |
| Keep AI outside execution loop | `tradelab/ai/` imports no engine code and has no method that can run a backtest or place an order |

---

## Quickstart

```bash
# 1. Python dependencies (already installed in this environment)
python3 -m pip install --user -r requirements.txt

# 2. Optional C++ acceleration kernel
bash scripts/build_cpp.sh          # or: make native

# 3. Tests
python3 -m pytest                  # 49 tests

# 4. End-to-end demo: comparison, sweep, walk-forward, AI review
python3 -m tradelab demo

# 5. API + interactive docs
python3 -m tradelab serve --port 8000
# open http://127.0.0.1:8000/docs
```

The demo writes experiment artifacts to `artifacts/` and HTML reports to `reports/`.

### Demo output (synthetic data, seed 7)

```
Strategy        Params                 Sharpe   CAGR     MaxDD    Turnover  Win
sma_cross       {"fast":20,"slow":60}   -0.217   -7.31%  -67.17%   10.632    39.47%
mean_reversion  {}                      -0.025   -1.82%  -35.96%   20.930    58.11%
momentum        {}                       0.429    7.21%  -30.19%   35.707    51.16%
buy_hold        {}                       0.906   19.81%  -22.45%    0.063     0.00%

Best sweep params: {'fast': 20, 'slow': 80} · Sharpe -0.010
OOS Sharpe -0.321 · OOS return -28.72% · 9 folds
[high] oos_degradation: Out-of-sample Sharpe lost more than half of the
       in-sample average, suggesting the parameters do not generalise.
```

The harness is doing its job here: it **rejects** a strategy family that looks
acceptable in-sample but fails out-of-sample, instead of quietly reporting the
best backtest.

---

## Architecture

```
                       ┌──────────────────────────────┐
                       │  data.py                     │
                       │  CSV loader / seeded synth   │
                       │  OHLCV validation + hash     │
                       └──────────────┬───────────────┘
                                      │ DataFrame
                       ┌──────────────▼───────────────┐
                       │  strategies/                 │
                       │  sma_cross                   │
                       │  mean_reversion              │
                       │  momentum / buy_hold         │
                       │  target positions {-1,0,1}   │
                       └──────────────┬───────────────┘
                                      │ signals
      ┌───────────────────────────────▼───────────────────────────────┐
      │  engine/backtester.py                                         │
      │  order scheduling (latency) → open fills + slippage →         │
      │  commission → inventory ledger → round trips → equity curve   │
      └───────────────┬───────────────────────────────┬───────────────┘
                      │ metrics                        │ executions
      ┌───────────────▼───────────────┐   ┌────────────▼─────────────┐
      │ metrics.py                    │   │ experiments.py           │
      │ Python reference + C++ kernel │   │ grid sweep, process pool │
      └───────────────┬───────────────┘   └────────────┬─────────────┘
                      │                                │
      ┌───────────────▼───────────────┐   ┌────────────▼─────────────┐
      │ report.py                     │   │ walkforward.py           │
      │ hashes, JSON, HTML, store     │   │ rolling train/test        │
      └───────────────┬───────────────┘   └────────────┬─────────────┘
                      │                                │
      ┌───────────────▼────────────────────────────────▼─────────────┐
      │ FastAPI (api/app.py)          CLI (cli.py)                   │
      └───────────────────────────────┬──────────────────────────────┘
                                      │ finished artifacts only
                       ┌──────────────▼───────────────┐
                       │ ai/assistant.py              │
                       │ findings · summary · ideas   │
                       │ NO execution capability      │
                       └──────────────────────────────┘
```

### Module map

| Path | Responsibility |
|---|---|
| `tradelab/data.py` | Synthetic generator, CSV load/save, OHLCV validation, content hash |
| `tradelab/strategies/` | Strategy interface, SMA crossover, mean reversion, momentum, buy & hold |
| `tradelab/engine/backtester.py` | Event-driven fills, costs, latency, inventory ledger, round trips |
| `tradelab/metrics.py` | Risk/return analytics; optional C++ acceleration |
| `tradelab/experiments.py` | Grid generation, parallel sweeps, ranking |
| `tradelab/walkforward.py` | Rolling out-of-sample validation |
| `tradelab/report.py` | Artifact store, hashes, HTML reports |
| `tradelab/ai/` | Advisory reviewer, parameter proposals, optional LLM client |
| `tradelab/api/app.py` | FastAPI endpoints |
| `tradelab/cli.py` | `python -m tradelab ...` |
| `cpp/metrics.cpp` | pybind11 performance kernel |
| `tests/` | 49 unit/integration tests |

---

## Execution model

A signal produced on bar `t` is an order for bar `t + 1 + latency_bars`:

```
bar t        decide target position using close[t] (and earlier data)
bar t+1..    wait (latency)
bar t+1+L    fill at open[t+1+L] adjusted for slippage
             commission = traded_notional × commission_bps / 10_000
             inventory updated; equity marked at close[t+1+L]
```

Consequences:

- **No look-ahead**: a signal can never fill on the bar that produced it.
- **Latency is explicit** and identical for every strategy in a comparison.
- **Slippage is adverse** to the trade direction; commissions are charged on all
  traded notional, including position flips.
- Position changes are sized from mark-to-market equity at the fill bar:
  `target_units = target_signal × leverage × max_position_fraction × equity / fill_price`.
- Round trips use average entry cost and allocate entry/exit fees, so win rate and
  profit factor are net of costs.

Tests verify the fill-bar arithmetic, latency, cost drag, shorting restrictions,
and round-trip accounting.

---

## Metrics

| Metric | Definition |
|---|---|
| `total_return`, `cagr` | Compounded equity return, annualised |
| `annualized_volatility` | Sample std of bar returns × √bars-per-year |
| `sharpe` | Excess mean return / std × √bars-per-year |
| `sortino` | Excess mean / downside deviation × √bars-per-year |
| `max_drawdown` | Worst peak-to-trough equity decline |
| `calmar` | CAGR / \|max drawdown\| |
| `turnover` | Annualised traded notional / average equity |
| `win_rate` | Profitable round trips / all closed round trips |
| `profit_factor` | Gross profits / gross losses |
| `average_exposure` | Mean \|position value\| / equity |
| `benchmark_return`, `excess_return` | Buy-and-hold comparison over the same bars |

The Python implementation is the reference. When the C++ extension is present,
core risk statistics are computed natively and `math_engine: "cpp"` is recorded in
the report. `TRADELAB_DISABLE_CPP=1` forces the Python path.

---

## Reproducibility

Each artifact stores:

- `config_hash` — canonical JSON of strategy, parameters, costs and portfolio
- `data_hash` — SHA-256 of the canonical OHLCV content
- `result_hash` — SHA-256 of the complete result record
- runtime environment, native kernel version, and a reproduction command

```bash
python3 -m tradelab list
python3 -m tradelab verify --id exp_...
```

`verify` reconstructs the data from the recorded source, re-runs the experiment,
and compares the hashes:

```
Re-running exp_20261203_172420_e94cdcfb from recorded configuration...
  data hash match:   True
  result hash match: True
  Reproduced exactly.
```

Synthetic data is generated only from a seeded PCG64 stream, so `(rows, seed)`
fully determines the bars.

---

## AI research assistant (advisory only)

```python
from tradelab.ai import ResearchAssistant

review = ResearchAssistant().review(record, use_llm=False)
review["summary"]        # plain-language summary
review["findings"]       # suspicious-backtest flags
review["suggestions"]    # parameter hypotheses (must_validate=True)
review["guardrail"]      # advisory-only contract
```

**Deterministic checks** include:

- implausible Sharpe (> 6) or unusually high Sharpe (> 4)
- high return with near-zero drawdown, or an almost linear equity curve (R² > 0.9995)
- too few round trips, extreme turnover, high win rate with weak profit factor
- multiple-testing / parameter-cliff risk in large sweeps
- out-of-sample degradation and inconsistent walk-forward folds
- exposure that is inconsistent with the configured leverage

**Parameter proposals** are neighbours, midpoints and joint nudges around the
best configuration. They are explicitly hypotheses: running them requires a new
sweep and a fresh walk-forward.

**Guardrails**

- `tradelab/ai/assistant.py` never imports the engine or strategies.
- It accepts only plain result dictionaries; no callables, no order hooks.
- The optional LLM is used for narrative only. It receives a compact numeric
  summary and returns prose.
- Enable it only via environment variables:

```bash
export TRADELAB_LLM_BASE_URL=https://your-openai-compatible-host/v1
export TRADELAB_LLM_API_KEY=...
export TRADELAB_LLM_MODEL=...
python3 -m tradelab review --id exp_... --llm
```

Without configuration, the assistant works fully offline with deterministic rules.

---

## API

Start the service:

```bash
python3 -m tradelab serve --port 8000
```

Interactive docs: `http://127.0.0.1:8000/docs`

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, native kernel, strategy list, LLM status |
| GET | `/strategies` | Strategies, defaults, parameter grids |
| POST | `/data/synthetic` | Generate and save reproducible OHLCV data |
| POST | `/backtest` | Run one strategy configuration |
| POST | `/sweep` | Run a parallel parameter sweep |
| POST | `/walkforward` | Run rolling walk-forward validation |
| GET | `/experiments` | List experiment manifests |
| GET | `/experiments/{id}` | Full artifact |
| POST | `/assistant/review` | Advisory review of an artifact |
| GET | `/reports/{id}` | Rendered HTML report |

Example:

```bash
curl -X POST http://127.0.0.1:8000/sweep \
  -H 'Content-Type: application/json' \
  -d '{
    "strategy": "sma_cross",
    "param_grid": {"fast": [5, 10, 20], "slow": [40, 60, 90]},
    "rows": 3000,
    "seed": 42,
    "workers": 4,
    "objective": "sharpe"
  }'

curl -X POST http://127.0.0.1:8000/assistant/review \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id": "exp_..."}'
```

---

## CLI

```bash
python3 -m tradelab demo
python3 -m tradelab generate-data --rows 5000 --seed 42 --out data/synthetic.csv
python3 -m tradelab backtest --strategy sma_cross --params '{"fast":20,"slow":60}'
python3 -m tradelab sweep --strategy sma_cross \
  --grid '{"fast":[5,10,20],"slow":[40,60,90]}' --workers 8
python3 -m tradelab walkforward --strategy sma_cross \
  --grid '{"fast":[5,10,20],"slow":[40,60,90]}' --train 504 --test 126
python3 -m tradelab list
python3 -m tradelab review --id exp_...
python3 -m tradelab verify --id exp_...
python3 -m tradelab report --id exp_...
python3 -m tradelab strategies
python3 -m tradelab serve --port 8000
```

Costs and data are configurable on every run:

```bash
python3 -m tradelab backtest --strategy momentum \
  --commission 2 --slippage 5 --latency 2 --rows 3000 --seed 42
```

Common options: `--artifacts DIR`, `--reports DIR`, `--data FILE`, `--no-save`.

---

## Data format

Any CSV with these columns works:

```csv
timestamp,open,high,low,close,volume
2024-01-02,100.0,101.2,99.4,100.8,120000
...
```

Validation enforces parsable timestamps, positive prices, `low <= open/close <= high`,
non-negative volume and sorted rows. Duplicate/missing rows are dropped before use.

Generate a deterministic sample:

```bash
python3 -m tradelab generate-data --rows 3000 --seed 42 --out data/synthetic.csv
```

---

## C++ kernel

The project uses C++ where it matters for a research loop: the hot risk-statistics
path. `cpp/metrics.cpp` exposes `performance_stats(equity, bars_per_year,
risk_free_rate)` via pybind11.

```bash
bash scripts/build_cpp.sh
python3 -c "from tradelab.metrics import native_version; print(native_version())"
```

The shared object is written into `tradelab/`. Tests compare the native kernel
against the Python reference to 1e-10 relative tolerance. If the build is absent,
everything still works with the Python fallback.

---

## Tests

```bash
python3 -m pytest
# 49 passed
```

Coverage highlights:

- deterministic data generation and OHLC invariants
- no look-ahead in strategy signals (perturbing the future leaves the past unchanged)
- latency/fill-timing arithmetic, cost drag, no-short mode, round-trip accounting
- metrics formulas and C++/Python equivalence
- parallel sweep == sequential sweep
- walk-forward fold construction and stitched OOS curve
- report hashes, exact re-run reproduction, HTML rendering
- AI suspicious-backtest detection, proposal guardrails, no LLM by default
- FastAPI endpoints including validation errors and report rendering

---

## Design decisions & limitations

- **Deterministic first.** Synthetic data + seeded process pools mean the same
  command reproduces the same result on the same platform. Different CPU counts
  never change result ordering.
- **Fills at open, not close.** Avoids the most common accidental look-ahead in
  vectorised backtests. A future extension could model limit/stop orders.
- **One position per strategy** (long/flat/short). The harness is intentionally
  about comparing research workflows, not portfolio optimisation.
- **Synthetic data is not a market.** It is adversarial enough to expose
  overfitting, but conclusions require real OHLCV input.
- **No shorting costs/borrow yet.** Commission and slippage are modelled;
  financing and borrow fees are listed as future work.
- **The AI is a reviewer, not an optimiser.** It proposes hypotheses and flags
  red flags. Every proposal must be validated by a new sweep and walk-forward.
- **Long sweeps are synchronous over HTTP.** The store is append-only and
  hash-addressed, so a job queue can be added without changing artifacts.

### Ideas for next iterations

- Limit/stop order simulation and partial fills
- Borrow/financing costs and corporate actions
- Bayesian or successive-halving search instead of full grids
- Purged/embargoed walk-forward folds for overlapping labels
- Experiment lineage graph (sweep → walk-forward → review)
- Artifact backend (SQLite/S3) and a job queue for long sweeps

---

## Project structure

```
tradelab/
├── tradelab/
│   ├── data.py                 # data generation, loading, hashing
│   ├── config.py               # config objects, canonical hashing
│   ├── metrics.py              # metrics + optional C++ bridge
│   ├── experiments.py          # parallel grid sweeps
│   ├── walkforward.py          # rolling OOS validation
│   ├── report.py               # artifact store + HTML reports
│   ├── cli.py                  # python -m tradelab
│   ├── strategies/
│   │   ├── base.py
│   │   ├── sma_cross.py
│   │   ├── mean_reversion.py
│   │   └── momentum.py
│   ├── engine/
│   │   └── backtester.py
│   ├── ai/
│   │   ├── assistant.py        # advisory review only
│   │   └── llm.py              # optional narrative client
│   └── api/
│       └── app.py              # FastAPI
├── cpp/
│   ├── CMakeLists.txt
│   └── metrics.cpp
├── tests/                      # 49 tests
├── configs/                    # example JSON configs
├── scripts/build_cpp.sh
├── requirements.txt
├── pyproject.toml
├── Makefile
└── README.md
```

---

## Status

- [x] Deterministic data loading and generation
- [x] Multiple strategies under identical conditions
- [x] Transaction costs, slippage, execution latency
- [x] Parameter sweeps and walk-forward validation
- [x] Sharpe, drawdown, turnover, win rate (+ Sortino, Calmar, profit factor)
- [x] Parallel experiment execution
- [x] Reproducible JSON/HTML reports with hash verification
- [x] Advisory AI assistant with a hard execution guardrail
- [x] FastAPI service and CLI
- [x] C++ performance kernel with Python fallback
- [x] 49 passing tests
