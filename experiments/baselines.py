"""Baseline device-selection strategies (Section IV-C) and round-cost anatomy.

All strategies return (selected_devices, selected_miners) where participating
miners are the miners associated with the selected devices, evaluated with the
exact same `bcfl.round_cost` physical model.
"""

from __future__ import annotations

import numpy as np

from bcfl import DevicePool, MinerPool, optimize
from bcfl.optimizer import _miner_set_cost, _verification_time


def _miners_of(devices: DevicePool, selected: np.ndarray) -> np.ndarray:
    return np.unique(devices.miner[selected])


def _ensure_two_miners(devices: DevicePool, ranked: np.ndarray, s_d: int) -> np.ndarray:
    """Take top-s_d devices, swapping the last slot if all fall under one miner."""
    chosen = list(ranked[:s_d])
    if len(np.unique(devices.miner[chosen])) >= 2:
        return np.sort(np.array(chosen, dtype=int))
    first_miner = devices.miner[chosen[0]]
    for cand in ranked[s_d:]:
        if devices.miner[cand] != first_miner:
            chosen[-1] = int(cand)
            break
    return np.sort(np.array(chosen, dtype=int))


def select_proposed(
    devices: DevicePool, miners: MinerPool, s_d: int, beta: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Proposed joint latency-energy & fork-aware optimizer (Algorithm 1)."""
    res = optimize(devices, miners, s_d=s_d, beta=beta)
    return res.selected_devices, res.selected_miners


def select_random(
    devices: DevicePool, miners: MinerPool, s_d: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random subset of S_D devices (with >=2 participating miners)."""
    perm = rng.permutation(devices.n)
    sel = _ensure_two_miners(devices, perm, s_d)
    return sel, _miners_of(devices, sel)


def select_data_size(
    devices: DevicePool, miners: MinerPool, s_d: int
) -> tuple[np.ndarray, np.ndarray]:
    """Ref. [18] (Kim & Hong): prioritize edge devices with the most data samples."""
    ranked = np.argsort(-devices.data_size, kind="stable")
    sel = _ensure_two_miners(devices, ranked, s_d)
    return sel, _miners_of(devices, sel)


def select_loss_latency(
    devices: DevicePool,
    miners: MinerPool,
    s_d: int,
    client_losses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refs. [8, 14] (Lu et al.): minimize local loss and device compute+upload time."""
    t_comp, _ = devices.computation_cost()
    t_up, _ = devices.upload_cost()
    t_dev = t_comp + t_up
    score = (client_losses / (client_losses.max() + 1e-12)) + (t_dev / (t_dev.max() + 1e-12))
    ranked = np.argsort(score, kind="stable")
    sel = _ensure_two_miners(devices, ranked, s_d)
    return sel, _miners_of(devices, sel)


def select_utility(
    devices: DevicePool,
    miners: MinerPool,
    s_d: int,
    client_losses: np.ndarray,
    label_entropy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ref. [17] (Fan et al.): utility combining data quantity, quality & device speed."""
    t_comp, _ = devices.computation_cost()
    t_up, _ = devices.upload_cost()
    t_dev = t_comp + t_up
    qty = devices.data_size / (devices.data_size.max() + 1e-12)
    quality = 0.5 * label_entropy + 0.5 * (1.0 - client_losses / (client_losses.max() + 1e-12))
    speed = 1.0 - (t_dev / (t_dev.max() + 1e-12))
    utility = 0.45 * qty + 0.30 * quality + 0.25 * speed
    ranked = np.argsort(-utility, kind="stable")
    sel = _ensure_two_miners(devices, ranked, s_d)
    return sel, _miners_of(devices, sel)


def round_anatomy(
    devices: DevicePool,
    miners: MinerPool,
    selected_devices: np.ndarray,
    selected_miners: np.ndarray,
) -> dict[str, float]:
    """Decompose Eq. (9) round latency (s) and energy (J) into physical phases.

    Separates single-attempt FL & blockchain work from the extra wasted rework
    induced by accidental forking ((A_fork - 1) x attempt cost).
    """
    s = np.asarray(selected_devices, dtype=int)
    x = np.asarray(selected_miners, dtype=int)
    chain = _miner_set_cost(devices, miners, x)
    t_comp, e_comp = devices.computation_cost()
    t_up, e_up = devices.upload_cost()
    t_dn, e_dn = devices.download_cost(miners.block_bits)
    t_ver = _verification_time(devices, miners, s, x)

    # Single-attempt latency components.
    t_fl_1 = float((t_comp + t_up)[s].max())
    t_ver_1 = float(t_ver.max())
    t_chain_1 = float(chain.t_chain)
    t_attempt = t_fl_1 + t_ver_1 + t_chain_1
    t_fork_waste = float((chain.a_fork - 1) * t_attempt)
    t_download = float(t_dn[s].max())
    t_total = chain.a_fork * t_attempt + t_download

    # Single-attempt energy components.
    e_fl_1 = float((e_comp + e_up)[s].sum())
    e_ver_1 = float(
        len(s) * (miners.verify_power[x] * miners.verify_time[x]).sum()
        + chain.comm_energy[s].sum()
    )
    e_chain_1 = float(chain.e_chain)
    e_attempt = e_fl_1 + e_ver_1 + e_chain_1
    e_fork_waste = float((chain.a_fork - 1) * e_attempt)
    e_download = float(e_dn[s].sum())
    e_total = chain.a_fork * e_attempt + e_download

    return {
        "a_fork": int(chain.a_fork),
        "num_miners": int(len(x)),
        "t_fl": t_fl_1,
        "t_verify": t_ver_1,
        "t_pow_prop": t_chain_1,
        "t_fork_waste": t_fork_waste,
        "t_download": t_download,
        "t_total": float(t_total),
        "e_fl": e_fl_1,
        "e_verify": e_ver_1,
        "e_pow_prop": e_chain_1,
        "e_fork_waste": e_fork_waste,
        "e_download": e_download,
        "e_total": float(e_total),
    }
