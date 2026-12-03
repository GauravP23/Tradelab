"""TradeLab — automated strategy research and backtesting harness."""

__version__ = "1.0.0"

from .config import BacktestConfig, CostConfig, ExperimentConfig, StrategyConfig
from .engine import BacktestResult, run_backtest, run_strategy
from .experiments import run_sweep
from .walkforward import run_walkforward

__all__ = [
    "__version__",
    "BacktestConfig",
    "CostConfig",
    "ExperimentConfig",
    "StrategyConfig",
    "BacktestResult",
    "run_backtest",
    "run_strategy",
    "run_sweep",
    "run_walkforward",
]
