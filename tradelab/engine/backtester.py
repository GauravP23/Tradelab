"""Event-driven execution simulator.

Timeline for a signal produced on bar ``t``:

1. The strategy observes data up to and including the close of bar ``t``.
2. An order is queued for bar ``t + 1 + latency_bars``.
3. The fill occurs at that bar's open, adjusted by slippage.
4. Commission is charged on traded notional; cash and inventory are updated.
5. Equity is marked at the close of every bar.

This makes look-ahead impossible: a signal can never be filled on the bar that
produced it, and latency is explicit and identical for every strategy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..config import BacktestConfig, CostConfig
from ..data import data_hash
from ..metrics import compute_metrics


@dataclass
class BacktestResult:
    strategy: str
    params: dict[str, Any]
    timestamps: list[str]
    equity: np.ndarray
    returns: np.ndarray
    signals: np.ndarray
    traded_notional: np.ndarray
    exposures: np.ndarray
    executions: list[dict[str, Any]]
    round_trips: list[dict[str, Any]]
    metrics: dict[str, Any]
    config: dict[str, Any]
    data_hash: str = ""
    bankrupt: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(
        self,
        *,
        include_series: bool = True,
        include_trades: bool = True,
        max_points: int = 800,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "strategy": self.strategy,
            "params": dict(self.params),
            "metrics": dict(self.metrics),
            "config": self.config,
            "data_hash": self.data_hash,
            "bankrupt": self.bankrupt,
            "warnings": list(self.warnings),
            "executions": list(self.executions) if include_trades else [],
            "round_trips": list(self.round_trips) if include_trades else [],
        }
        if include_series:
            idx = _downsample_indices(len(self.equity), max_points)
            payload["series"] = {
                "timestamp": [self.timestamps[i] for i in idx],
                "equity": [float(self.equity[i]) for i in idx],
                "signal": [float(self.signals[i]) for i in idx],
                "exposure": [float(self.exposures[i]) for i in idx],
            }
        return payload


def _downsample_indices(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    idx = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    return idx


class _Ledger:
    """Inventory, average entry price and round-trip attribution."""

    def __init__(self) -> None:
        self.units = 0.0
        self.avg_entry = 0.0
        self.entry_fee = 0.0
        self.entry_time: str | None = None
        self.entry_bar: int | None = None
        self.round_trips: list[dict[str, Any]] = []

    def apply(
        self,
        delta: float,
        fill_price: float,
        fee: float,
        timestamp: str,
        bar: int,
    ) -> None:
        if abs(delta) < 1e-15:
            return
        if self.units == 0.0:
            self._open(delta, fill_price, fee, timestamp, bar)
            return

        if self.units * delta > 0:  # adding in the same direction
            total = abs(self.units) + abs(delta)
            self.avg_entry = (
                self.avg_entry * abs(self.units) + fill_price * abs(delta)
            ) / total
            self.entry_fee += fee
            self.units += delta
            return

        direction = float(np.sign(self.units))
        closing = min(abs(delta), abs(self.units))
        fee_close = fee * closing / abs(delta)
        fee_open = fee - fee_close
        self._close(closing, fill_price, fee_close, timestamp, bar)
        remainder = delta + direction * closing  # delta is opposite-signed
        if abs(remainder) > 1e-15:
            self._open(remainder, fill_price, fee_open, timestamp, bar)

    def _open(self, delta: float, fill_price: float, fee: float, timestamp: str, bar: int) -> None:
        self.units = delta
        self.avg_entry = fill_price
        self.entry_fee = fee
        self.entry_time = timestamp
        self.entry_bar = bar

    def _close(self, closed: float, fill_price: float, fee: float, timestamp: str, bar: int) -> None:
        direction = float(np.sign(self.units))
        portion = closed / max(abs(self.units), 1e-15)
        entry_fee_alloc = self.entry_fee * portion
        gross = (fill_price - self.avg_entry) * direction * closed
        net = gross - entry_fee_alloc - fee
        basis = self.avg_entry * closed
        self.round_trips.append(
            {
                "direction": "long" if direction > 0 else "short",
                "qty": float(closed),
                "entry_price": float(self.avg_entry),
                "exit_price": float(fill_price),
                "entry_time": self.entry_time or timestamp,
                "exit_time": timestamp,
                "pnl": float(net),
                "gross_pnl": float(gross),
                "return_pct": float(net / basis) if basis > 0 else 0.0,
                "bars_held": int(bar - (self.entry_bar if self.entry_bar is not None else bar)),
            }
        )
        self.entry_fee -= entry_fee_alloc
        self.units -= direction * closed
        if abs(self.units) < 1e-12:
            self.units = 0.0
            self.avg_entry = 0.0
            self.entry_fee = 0.0
            self.entry_time = None
            self.entry_bar = None


def run_backtest(
    frame: pd.DataFrame,
    signals: np.ndarray,
    *,
    strategy_name: str = "custom",
    params: dict[str, Any] | None = None,
    costs: CostConfig | None = None,
    backtest: BacktestConfig | None = None,
    data_digest: str | None = None,
) -> BacktestResult:
    costs = costs or CostConfig()
    backtest = backtest or BacktestConfig()
    prices_open = frame["open"].to_numpy(dtype=np.float64)
    prices_close = frame["close"].to_numpy(dtype=np.float64)
    timestamps = frame["timestamp"].astype(str).to_numpy()
    signals = np.asarray(signals, dtype=np.float64)
    n = len(frame)
    if len(signals) != n:
        raise ValueError("signals length must match frame length")
    if not np.all(np.isfinite(signals)):
        raise ValueError("signals contain non-finite values")
    if not np.all((prices_open > 0) & (prices_close > 0)):
        raise ValueError("prices must be positive")

    cash = float(backtest.initial_capital)
    ledger = _Ledger()
    equity = np.zeros(n)
    traded_notional_arr = np.zeros(n)
    exposure = np.zeros(n)
    executions: list[dict[str, Any]] = []
    pending: dict[int, float] = {}
    last_scheduled = 0.0
    warnings: list[str] = []
    bankrupt = False

    for t in range(n):
        target = pending.pop(t, None)
        if target is not None:
            target = float(target)
            if not backtest.allow_short:
                target = max(target, 0.0)
            equity_at_open = cash + ledger.units * prices_open[t]
            if equity_at_open > 0:
                notional_target = (
                    target * backtest.leverage * backtest.max_position_fraction * equity_at_open
                )
                side = 1.0 if notional_target > ledger.units * prices_open[t] else -1.0
                slip = costs.slippage_bps / 10_000.0
                fill = prices_open[t] * (1.0 + side * slip)
                target_units = notional_target / fill
                delta = target_units - ledger.units
                if abs(delta) * fill > 1.0:
                    fee = abs(delta) * fill * costs.commission_bps / 10_000.0
                    cash -= delta * fill + fee
                    ledger.apply(delta, fill, fee, str(timestamps[t]), t)
                    traded_notional_arr[t] += abs(delta) * fill
                    executions.append(
                        {
                            "bar": int(t),
                            "timestamp": str(timestamps[t]),
                            "side": "buy" if delta > 0 else "sell",
                            "qty": float(abs(delta)),
                            "price": float(fill),
                            "notional": float(abs(delta) * fill),
                            "commission": float(fee),
                            "target": float(target),
                        }
                    )

        if signals[t] != last_scheduled:
            exec_bar = t + 1 + costs.latency_bars
            if exec_bar < n:
                pending[exec_bar] = signals[t]
            else:
                warnings.append(f"order at bar {t} dropped: beyond data end")
            last_scheduled = signals[t]

        equity[t] = cash + ledger.units * prices_close[t]
        if equity[t] <= 0:
            bankrupt = True
            warnings.append("account equity depleted; simulation truncated")
            n = t + 1
            equity = equity[:n]
            traded_notional_arr = traded_notional_arr[:n]
            exposure = exposure[:n]
            timestamps = timestamps[:n]
            signals = signals[:n]
            prices_close = prices_close[:n]
            break
        exposure[t] = abs(ledger.units * prices_close[t]) / equity[t]

    returns = np.zeros(n)
    if n > 1:
        positive = equity[:-1] > 0
        returns[1:][positive] = equity[1:][positive] / equity[:-1][positive] - 1.0
    benchmark_return = float(prices_close[-1] / prices_close[0] - 1.0) if n else 0.0
    metrics = compute_metrics(
        equity,
        returns,
        traded_notional_arr,
        ledger.round_trips,
        exposure,
        bars_per_year=backtest.bars_per_year,
        initial_capital=backtest.initial_capital,
        benchmark_return=benchmark_return,
        num_executions=len(executions),
        risk_free_rate=backtest.risk_free_rate,
    )

    digest = data_digest if data_digest is not None else data_hash(frame)
    config = {
        "costs": costs.to_dict(),
        "backtest": backtest.to_dict(),
        "strategy": strategy_name,
        "params": dict(params or {}),
    }
    return BacktestResult(
        strategy=strategy_name,
        params=dict(params or {}),
        timestamps=[str(x) for x in timestamps],
        equity=equity,
        returns=returns,
        signals=signals,
        traded_notional=traded_notional_arr,
        exposures=exposure,
        executions=executions,
        round_trips=ledger.round_trips,
        metrics=metrics,
        config=config,
        data_hash=digest,
        bankrupt=bankrupt,
        warnings=warnings,
    )


def run_strategy(
    frame: pd.DataFrame,
    strategy_name: str,
    params: dict[str, Any] | None = None,
    *,
    costs: CostConfig | None = None,
    backtest: BacktestConfig | None = None,
    data_digest: str | None = None,
) -> BacktestResult:
    from ..strategies import get_strategy

    strategy = get_strategy(strategy_name)
    resolved = strategy.resolved_params(params)
    signals = strategy.signals(frame, resolved)
    return run_backtest(
        frame,
        signals,
        strategy_name=strategy_name,
        params=resolved,
        costs=costs,
        backtest=backtest,
        data_digest=data_digest,
    )
