"""Market data generation, loading and integrity checks.

TradeLab ships with a deterministic synthetic generator so every experiment is
reproducible without a vendor feed. Real OHLCV CSVs with the same columns can be
loaded with :func:`load_csv`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class DataSummary:
    rows: int
    start: str
    end: str
    hash: str
    path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "start": self.start,
            "end": self.end,
            "hash": self.hash,
            "path": self.path,
        }


def _regime_path(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Markov regime path with calm / bull-volatile / bear states."""
    drifts = np.array([0.00045, 0.0011, -0.00075])
    vols = np.array([0.0075, 0.017, 0.020])
    regimes = np.empty(n, dtype=np.int8)
    current = 0
    for i in range(n):
        if rng.random() < 0.012:
            current = int(rng.choice([0, 1, 2], p=[0.55, 0.25, 0.20]))
        regimes[i] = current
    return drifts[regimes], vols[regimes]


def generate_synthetic(
    rows: int = 3_000,
    seed: int = 42,
    start_price: float = 100.0,
    start: str = "2018-01-01",
    timeframe: str = "1d",
) -> pd.DataFrame:
    """Generate a reproducible OHLCV series with volatility clustering.

    The generator uses a seeded NumPy PCG64 stream only, so identical arguments
    always produce byte-identical data.
    """
    if rows < 50:
        raise ValueError("rows must be >= 50")
    rng = np.random.default_rng(seed)
    drift, base_vol = _regime_path(rng, rows)
    # AR(1) volatility clustering on top of the regime level.
    shocks = rng.standard_normal(rows)
    log_vol = np.empty(rows)
    log_vol[0] = np.log(base_vol[0])
    for i in range(1, rows):
        log_vol[i] = 0.92 * log_vol[i - 1] + 0.08 * np.log(base_vol[i]) + 0.05 * shocks[i - 1]
    vol = np.exp(log_vol)

    close = np.empty(rows)
    close[0] = start_price
    for i in range(1, rows):
        close[i] = close[i - 1] * np.exp(drift[i] - 0.5 * vol[i] ** 2 + vol[i] * shocks[i])

    gap = rng.normal(0.0, vol * 0.25)
    open_ = np.empty(rows)
    open_[0] = close[0] * (1.0 - 0.002)
    open_[1:] = close[:-1] * np.exp(gap[1:])

    intraday = np.abs(rng.normal(0.6, 0.25, rows)) * vol
    high = np.maximum(open_, close) * (1.0 + intraday)
    low = np.minimum(open_, close) * (1.0 - intraday)
    low = np.minimum(low, np.minimum(open_, close))
    high = np.maximum(high, np.maximum(open_, close))

    volume = np.exp(rng.normal(13.0, 0.5, rows)) * (1.0 + 8.0 * vol)
    timestamps = pd.date_range(start, periods=rows, freq="B" if timeframe == "1d" else timeframe)

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.round(volume).astype(np.int64),
        }
    )
    return validate_ohlcv(frame)


def validate_ohlcv(frame: pd.DataFrame, require_ordered: bool = True) -> pd.DataFrame:
    """Validate columns, OHLC relationships and ordering; return clean copy."""
    missing = set(OHLCV_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing OHLCV columns: {sorted(missing)}")
    out = frame.loc[:, OHLCV_COLUMNS].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=False)
    out = out.dropna().sort_values("timestamp").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna().reset_index(drop=True)
    bad = (
        (out["open"] <= 0)
        | (out["high"] < out[["open", "close"]].max(axis=1))
        | (out["low"] > out[["open", "close"]].min(axis=1))
        | (out["volume"] < 0)
    )
    if bad.any():
        raise ValueError(f"invalid OHLCV rows at indices {np.flatnonzero(bad)[:5].tolist()}")
    if require_ordered and not out["timestamp"].is_monotonic_increasing:
        raise ValueError("timestamps must be strictly increasing")
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_ohlcv(pd.read_csv(path))


def save_csv(frame: pd.DataFrame, path: str | Path) -> DataSummary:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned = validate_ohlcv(frame)
    cleaned.to_csv(out, index=False)
    return summarize(cleaned, out)


def summarize(frame: pd.DataFrame, path: str | Path | None = None) -> DataSummary:
    return DataSummary(
        rows=len(frame),
        start=str(frame["timestamp"].iloc[0]),
        end=str(frame["timestamp"].iloc[-1]),
        hash=data_hash(frame),
        path=str(path) if path is not None else None,
    )


def data_hash(frame: pd.DataFrame) -> str:
    """Content hash over the canonical OHLCV columns."""
    cleaned = frame.loc[:, OHLCV_COLUMNS]
    raw = cleaned.to_csv(index=False, float_format="%.10g").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def to_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    cleaned = validate_ohlcv(frame)
    arrays: dict[str, np.ndarray] = {
        "timestamp": cleaned["timestamp"].astype(str).to_numpy(),
        "open": cleaned["open"].to_numpy(dtype=np.float64),
        "high": cleaned["high"].to_numpy(dtype=np.float64),
        "low": cleaned["low"].to_numpy(dtype=np.float64),
        "close": cleaned["close"].to_numpy(dtype=np.float64),
        "volume": cleaned["volume"].to_numpy(dtype=np.float64),
    }
    return arrays


def load_data(path: str | Path | None, rows: int = 3_000, seed: int = 42) -> pd.DataFrame:
    """Load a CSV or generate deterministic synthetic data when path is empty."""
    if path:
        return load_csv(path)
    return generate_synthetic(rows=rows, seed=seed)
