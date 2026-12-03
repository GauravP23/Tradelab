import numpy as np
import pytest

from tradelab.strategies import get_strategy, list_strategies


@pytest.mark.parametrize("name", ["sma_cross", "mean_reversion", "momentum", "buy_hold"])
def test_signals_are_bounded(frame, name):
    strategy = get_strategy(name)
    signals = strategy.signals(frame, {})
    assert len(signals) == len(frame)
    assert set(np.unique(signals)) <= {-1.0, 0.0, 1.0}
    assert np.isfinite(signals).all()


def test_no_lookahead_in_signals(long_frame):
    """Perturbing the future must not change past signals."""
    perturbed = long_frame.copy()
    cutoff = 700
    perturbed.loc[cutoff:, "close"] *= 3.0
    for name in ("sma_cross", "mean_reversion", "momentum"):
        strategy = get_strategy(name)
        base = strategy.signals(long_frame, {})
        alt = strategy.signals(perturbed, {})
        np.testing.assert_array_equal(base[:cutoff], alt[:cutoff], err_msg=name)


def test_buy_hold_is_always_long(frame):
    np.testing.assert_array_equal(get_strategy("buy_hold").signals(frame, {}), 1.0)


def test_parameter_validation(frame):
    strategy = get_strategy("sma_cross")
    with pytest.raises(ValueError, match="fast window"):
        strategy.generate_signals(frame, {"fast": 80, "slow": 20})
    with pytest.raises(ValueError, match="invalid mean-reversion"):
        get_strategy("mean_reversion").generate_signals(
            frame,
            {"lookback": 20, "entry_z": 1.0, "exit_z": 2.0, "allow_short": True},
        )


def test_registry_metadata():
    names = {item["name"] for item in list_strategies()}
    assert names == {"sma_cross", "mean_reversion", "momentum", "buy_hold"}
    with pytest.raises(KeyError):
        get_strategy("does_not_exist")
