"""
bcfl-optimizer
==============

Energy-efficient and latency-aware device selection for
Blockchain-Enabled Federated Learning in edge networks.

Reference implementation of:
    D. Kushwaha, M. Kalavadia, V. Hegde and O. J. Pandey, "Energy-Efficient and
    Latency-Aware Blockchain-Enabled Federated Learning for Edge Networks,"
    IEEE TCAS-II, vol. 71, no. 3, pp. 1126-1130, 2024.

Quick Start
-----------
>>> from bcfl import DevicePool, MinerPool, optimize
>>> devices = DevicePool.random(n=50, num_miners=15, seed=0)
>>> miners = MinerPool.random(m=15, seed=0)
>>> result = optimize(devices, miners, s_d=30, beta=0.5)
"""

__version__ = "0.3.0"

from .devices import DevicePool, shannon_rate
from .miners import MinerPool
from .consensus import forking_probability, forking_multiplier
from .optimizer import optimize, sweep, round_cost, OptimizationResult

__all__ = [
    "DevicePool",
    "MinerPool",
    "shannon_rate",
    "forking_probability",
    "forking_multiplier",
    "optimize",
    "sweep",
    "round_cost",
    "OptimizationResult",
]
