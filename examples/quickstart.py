"""
Quickstart example for bcfl-optimizer.

Selects 30 of 50 devices (and the miners they are associated with) in a random
blockchain-enabled FL network.
"""

from bcfl import DevicePool, MinerPool, optimize

# 1. A random network drawn from the paper's Table I ranges.
devices = DevicePool.random(n=50, num_miners=15, seed=42)
miners = MinerPool.random(m=15, seed=42)

# 2. Select 30 devices, balancing latency and energy (beta = 0.5).
result = optimize(devices, miners, s_d=30, beta=0.5)

# 3. Print the result
print(result)
print(f"\nSelected device indices: {result.selected_devices}")
print(f"Selected miner indices:  {result.selected_miners}")
