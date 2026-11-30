"""Algorithm 1 checked against exhaustive search, and against the paper's simulation."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from bcfl import DevicePool, MinerPool, forking_multiplier, optimize, round_cost

REPRODUCE = Path(__file__).parents[1] / "reproduce"


def brute_force(devices, miners, s_d, beta):
    """Algorithm 1 by enumeration: min-A_fork miner sets, then every device subset."""
    count = np.bincount(devices.miner, minlength=miners.m)
    a_min, candidates = np.inf, []
    for size in range(2, min(miners.m, s_d) + 1):
        sets = [c for c in combinations(range(miners.m), size) if count[list(c)].sum() >= s_d]
        if not sets:
            continue
        a = [forking_multiplier(miners.block_time(c), miners.mining_rate) for c in sets]
        if min(a) > a_min:
            break
        a_min = min(a)
        candidates += [c for c, ai in zip(sets, a) if ai == a_min]

    t_all, e_all = round_cost(devices, miners, np.arange(devices.n), np.unique(devices.miner))
    best = np.inf
    for x in candidates:
        hosted = np.flatnonzero(np.isin(devices.miner, x))
        for s in combinations(hosted, s_d):
            if set(devices.miner[list(s)]) != set(x):
                continue  # every selected miner hosts a selected device
            t, e = round_cost(devices, miners, list(s), x)
            best = min(best, beta * (t / t_all) ** 2 + (1 - beta) * (e / e_all) ** 2)
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_branch_and_bound_is_exact(seed, beta):
    devices = DevicePool.random(9, num_miners=4, seed=seed)
    miners = MinerPool.random(4, seed=seed)
    for s_d in (3, 5, 7):
        result = optimize(devices, miners, s_d, beta)
        assert result.fitness == pytest.approx(brute_force(devices, miners, s_d, beta), rel=1e-12)
        assert len(result.selected_devices) == s_d
        assert set(devices.miner[result.selected_devices]) == set(result.selected_miners)
        t, e = round_cost(devices, miners, result.selected_devices, result.selected_miners)
        assert (t, e) == pytest.approx((result.latency, result.energy))


def test_rejects_invalid_s_d():
    devices = DevicePool.random(10, num_miners=3, seed=0)
    miners = MinerPool.random(3, seed=0)
    with pytest.raises(ValueError):
        optimize(devices, miners, 11)


@pytest.mark.parametrize("num_miners", [15, 20, 25])
def test_matches_paper_simulation(num_miners):
    """|S_M| and A_fork equal those recorded by the simulation behind Fig. 3."""
    sys.path.insert(0, str(REPRODUCE))
    from reproduce import load_network

    devices, miners = load_network(num_miners)
    original = json.loads((REPRODUCE / "original_selections.json").read_text())[str(num_miners)]
    for row in original:
        if row["s_d"] not in (20, 40, 50):  # a fast subset; reproduce.py runs all
            continue
        result = optimize(devices, miners, row["s_d"])
        assert len(result.selected_miners) == len(row["miners"])
        assert result.a_fork == row["a_fork"]
