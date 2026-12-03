import numpy as np
import pandas as pd
import pytest

from tradelab.data import (
    OHLCV_COLUMNS,
    data_hash,
    generate_synthetic,
    load_csv,
    save_csv,
    summarize,
    validate_ohlcv,
)


def test_generation_is_deterministic():
    a = generate_synthetic(rows=300, seed=42)
    b = generate_synthetic(rows=300, seed=42)
    c = generate_synthetic(rows=300, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])
    assert data_hash(a) == data_hash(b)
    assert data_hash(a) != data_hash(c)


def test_ohlc_invariants(frame):
    assert list(frame.columns) == OHLCV_COLUMNS
    assert (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
    assert (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
    assert (frame["volume"] >= 0).all()
    assert frame["timestamp"].is_monotonic_increasing
    assert np.isfinite(frame[["open", "high", "low", "close"]].to_numpy()).all()


def test_csv_roundtrip(tmp_path, frame):
    path = tmp_path / "data.csv"
    summary = save_csv(frame, path)
    loaded = load_csv(path)
    pd.testing.assert_frame_equal(loaded, frame)
    assert summary.rows == len(frame)
    assert summary.hash == data_hash(frame)
    assert summarize(loaded).hash == summary.hash


def test_validation_rejects_bad_rows(frame):
    bad = frame.copy()
    bad.loc[5, "high"] = bad.loc[5, "low"] - 1
    with pytest.raises(ValueError, match="invalid OHLCV"):
        validate_ohlcv(bad)
    with pytest.raises(ValueError, match="missing OHLCV"):
        validate_ohlcv(frame.drop(columns=["volume"]))


def test_generation_requires_enough_rows():
    with pytest.raises(ValueError):
        generate_synthetic(rows=10)
