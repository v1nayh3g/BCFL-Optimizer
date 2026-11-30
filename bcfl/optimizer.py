"""
Joint latency-energy device and miner selection for BC-FL.

Implements Eqs. (4)-(11) and Algorithm 1 of:
    "Energy-Efficient and Latency-Aware Blockchain-Enabled FL for Edge Networks"
"""

from dataclasses import dataclass
from itertools import combinations, islice

import numpy as np

from .consensus import forking_multiplier


@dataclass
class OptimizationResult:
    """Selected devices S_D and miners S_M with their round cost (Eq. 9, 11)."""

    selected_devices: np.ndarray
    selected_miners: np.ndarray
    latency: float
    energy: float
    fitness: float
    a_fork: int
    beta: float


@dataclass
class _MinerSetCost:
    """Terms of Eq. (9) that depend only on the participating miner set."""

    a_fork: int
    t_chain: float  # E[t_bg] + t_bp
    e_chain: float  # E[e_bg] + e_bp
    comm_energy: np.ndarray  # per-device share of miner-to-miner energy (Eq. 4)


def _miner_set_cost(devices, miners, miner_set):
    x = np.asarray(miner_set)
    block_time = miners.block_time(x)
    a_fork = forking_multiplier(block_time, miners.mining_rate)

    # E[t_bg] for the first of |S_M| miners, each mining at rate lambda.
    t_bg = 1.0 / (miners.mining_rate * len(x))
    # Eq. (7): the fastest verifier starts PoW first and propagates its block.
    star = int(np.argmin(miners.verify_time[x]))
    t_bp = block_time[star].max()
    e_bp = miners.comm_power[x[star]] * block_time[star].sum()

    # Eq. (4) energy term: miner m forwards each of its devices' updates to every
    # other selected miner, at power P_m^comm.
    inv_rate = 1.0 / miners.link_rate[np.ix_(x, x)]
    np.fill_diagonal(inv_rate, 0.0)
    per_bit = np.zeros(miners.m)
    per_bit[x] = miners.comm_power[x] * inv_rate.sum(axis=1)
    comm_energy = devices.model_bits * per_bit[devices.miner]

    return _MinerSetCost(a_fork, t_bg + t_bp, miners.block_power * t_bg + e_bp, comm_energy)


def _verification_time(devices, miners, selected, miner_set):
    """Eqs. (4)-(5): time for each miner to verify all |S_D| updates.

    Each miner first verifies its own devices' updates, then those forwarded by
    the other miners in order of arrival, idling whenever the next batch has not
    arrived yet. The finishing time equals |S_D| tau^comp plus the idle time.
    """
    x = np.asarray(miner_set)
    count = np.bincount(devices.miner[selected], minlength=miners.m)
    bits = np.bincount(devices.miner[selected], weights=devices.model_bits[selected], minlength=miners.m)
    t_ver = np.empty(len(x))
    for i, m in enumerate(x):
        tau = miners.verify_time[m]
        t = count[m] * tau
        others = [j for j in x if j != m and count[j] > 0]
        for j in sorted(others, key=lambda j: bits[j] / miners.link_rate[j, m]):
            t = max(t, bits[j] / miners.link_rate[j, m]) + count[j] * tau
        t_ver[i] = t
    return t_ver


def round_cost(devices, miners, selected_devices, selected_miners):
    """Eq. (9): latency T and energy E of one round for a given selection."""
    s = np.asarray(selected_devices)
    x = np.asarray(selected_miners)
    chain = _miner_set_cost(devices, miners, x)
    t_comp, e_comp = devices.computation_cost()
    t_up, e_up = devices.upload_cost()
    t_dn, e_dn = devices.download_cost(miners.block_bits)
    t_ver = _verification_time(devices, miners, s, x)
    e_ver = len(s) * (miners.verify_power[x] * miners.verify_time[x]).sum() + chain.comm_energy[s].sum()

    latency = chain.a_fork * ((t_comp + t_up)[s].max() + t_ver.max() + chain.t_chain) + t_dn[s].max()
    energy = chain.a_fork * ((e_comp + e_up)[s].sum() + e_ver + chain.e_chain) + e_dn[s].sum()
    return latency, energy


def _feasible_sets(count, size, s_d, chunk=20_000):
    """All `size`-miner sets hosting at least s_d devices, in chunks."""
    sets = combinations(range(len(count)), size)
    while True:
        block = np.fromiter(islice(sets, chunk), dtype=(int, size))
        if len(block) == 0:
            return
        yield block[count[block].sum(axis=1) >= s_d]


def _candidate_miner_sets(devices, miners, s_d):
    """Algorithm 1, lines 1-11: miner sets with minimum A_fork that can host S_D devices."""
    count = np.bincount(devices.miner, minlength=miners.m)
    tau = miners.block_time(np.arange(miners.m))
    a_min, candidates = np.inf, []
    for size in range(2, min(miners.m, s_d) + 1):
        if np.sort(count)[::-1][:size].sum() < s_d:
            continue  # no set of this size has enough devices
        sets, a_fork = [], []
        for block in _feasible_sets(count, size, s_d):
            # Eq. (10) for every set at once (same arithmetic as forking_multiplier).
            s = tau[block[:, :, None], block[:, None, :]].sum(axis=2)
            p_fork = 1.0 - np.mean(np.exp(-s / miners.mining_rate), axis=1)
            sets.append(block)
            a_fork.append(np.ceil(1.0 / (1.0 - p_fork)))
        sets, a_fork = np.concatenate(sets), np.concatenate(a_fork)
        if a_fork.min() > a_min:
            break
        a_min = a_fork.min()
        candidates.extend(sets[a_fork == a_min])
    if not candidates:
        raise ValueError(f"no set of at least 2 miners can host s_d={s_d} devices")
    return candidates


def optimize(devices, miners, s_d, beta=0.5):
    """Select S_D devices and their miners minimizing Eq. (11) (Algorithm 1).

    F = beta * (T / T_all)^2 + (1 - beta) * (E / E_all)^2, where T_all, E_all are
    the round latency and energy when every device and miner participates.

    Phase 2 is an exact branch-and-bound search: T and E never decrease when a
    device is added, so the cost of a partial selection (plus the energy of the
    cheapest devices still needed) bounds every completion of it. Every miner in
    the chosen set hosts at least one selected device, so S_M is exactly the set
    of miners associated with S_D.
    """
    if not 2 <= s_d <= devices.n:
        raise ValueError(f"s_d must be between 2 and {devices.n}")
    all_devices = np.arange(devices.n)
    t_all, e_all = round_cost(devices, miners, all_devices, np.unique(devices.miner))

    t_comp, e_comp = devices.computation_cost()
    t_up, e_up = devices.upload_cost()
    t_dn, e_dn = devices.download_cost(miners.block_bits)
    t_dev = t_comp + t_up
    verify_work = miners.verify_power * miners.verify_time
    fastest_dev = np.array([t_dev[devices.miner == m].min(initial=np.inf) for m in range(miners.m)])
    fastest_dn = np.array([t_dn[devices.miner == m].min(initial=np.inf) for m in range(miners.m)])

    def fitness(t, e):
        return beta * (t / t_all) ** 2 + (1 - beta) * (e / e_all) ** 2

    best = {"f": np.inf}

    def search(x, chain, order, eps, e_fixed, t_ver_floor):
        selected = []
        need = {int(m) for m in x}  # miners not yet hosting a selected device
        remaining_of = np.bincount(devices.miner[order], minlength=miners.m)

        def visit(i, t_max, tdn_max, e_sum):
            k = len(selected)
            # Lower bound: cost so far + cheapest energies still needed, and every
            # miner still without a device will add at least its fastest one.
            e_lb = e_fixed + e_sum + eps[order[i:i + s_d - k]].sum()
            t_bound, tdn_bound = t_max, tdn_max
            if need:
                uncovered = list(need)
                t_bound = max(t_max, fastest_dev[uncovered].max())
                tdn_bound = max(tdn_max, fastest_dn[uncovered].max())
            t_lb = chain.a_fork * (t_bound + t_ver_floor + chain.t_chain) + tdn_bound
            if fitness(t_lb, e_lb) >= best["f"]:
                return
            # The verification queue only grows as devices are added (Eqs. 4-5).
            if k > 0:
                t_ver = max(t_ver_floor, _verification_time(devices, miners, selected, x).max())
                t_lb = chain.a_fork * (t_bound + t_ver + chain.t_chain) + tdn_bound
                if fitness(t_lb, e_lb) >= best["f"]:
                    return
            if k == s_d:
                if need:
                    return
                s = np.array(selected)
                t = chain.a_fork * (t_max + _verification_time(devices, miners, s, x).max() + chain.t_chain) + tdn_max
                f = fitness(t, e_lb)
                if f < best["f"]:
                    best.update(f=f, s=s, x=x, t=t, e=e_lb, a=chain.a_fork)
                return
            if len(order) - i < s_d - k or len(need) > s_d - k:
                return
            n = order[i]
            m = devices.miner[n]
            remaining_of[m] -= 1
            # Include n.
            selected.append(n)
            added = m in need
            need.discard(m)
            visit(i + 1, max(t_max, t_dev[n]), max(tdn_max, t_dn[n]), e_sum + eps[n])
            if added:
                need.add(m)
            selected.pop()
            # Exclude n, unless it is the last device able to cover its miner.
            if not (m in need and remaining_of[m] == 0):
                visit(i + 1, t_max, tdn_max, e_sum)
            remaining_of[m] += 1

        visit(0, 0.0, 0.0, 0.0)

    problems = []
    for x in _candidate_miner_sets(devices, miners, s_d):
        chain = _miner_set_cost(devices, miners, x)
        hosted = all_devices[np.isin(devices.miner, x)]
        # Per-device energy share of Eq. (9) and the part fixed by |S_D| and S_M.
        eps = chain.a_fork * (e_comp + e_up + chain.comm_energy) + e_dn
        e_fixed = chain.a_fork * (s_d * verify_work[x].sum() + chain.e_chain)
        # Every miner verifies all S_D updates and must receive at least the
        # smallest update hosted by each other miner.
        smallest = []
        for m in x:
            own = hosted[devices.miner[hosted] == m]
            smallest.append(own[np.argmin(devices.model_bits[own])])
        t_ver_floor = max(
            s_d * miners.verify_time[x].max(),
            _verification_time(devices, miners, np.array(smallest), x).max(),
        )
        order = hosted[np.argsort(eps[hosted], kind="stable")]
        # Bound for the whole miner set: every miner needs at least one device.
        bound = fitness(
            chain.a_fork * (fastest_dev[x].max() + t_ver_floor + chain.t_chain) + fastest_dn[x].max(),
            e_fixed + eps[order[:s_d]].sum(),
        )
        problems.append((bound, x, chain, order, eps, e_fixed, t_ver_floor))

    # Visit the most promising miner sets first; stop once none can do better.
    for bound, x, *rest in sorted(problems, key=lambda p: p[0]):
        if bound >= best["f"]:
            break
        search(x, *rest)

    return OptimizationResult(
        selected_devices=np.sort(best["s"]),
        selected_miners=np.asarray(best["x"]),
        latency=float(best["t"]),
        energy=float(best["e"]),
        fitness=float(best["f"]),
        a_fork=int(best["a"]),
        beta=beta,
    )


def sweep(devices, miners, beta=0.5, s_d_range=None):
    """Run `optimize` for several S_D values (default 5, 10, ..., N_D)."""
    if s_d_range is None:
        s_d_range = range(5, devices.n + 1, 5)
    return [optimize(devices, miners, s_d, beta) for s_d in s_d_range]
