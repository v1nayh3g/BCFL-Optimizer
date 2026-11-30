"""Each equation of the cost model checked against a hand calculation."""

import math

import numpy as np
import pytest

from bcfl import DevicePool, MinerPool, forking_multiplier, forking_probability, round_cost, shannon_rate
from bcfl.optimizer import _verification_time


def two_by_two():
    """Two miners, one device each, with round numbers."""
    devices = DevicePool(
        data_size=[100, 200],
        cycles=1e5,
        capacitance=1e-28,
        cpu_freq=[1e9, 2e9],
        model_bits=[1e6, 2e6],
        ul_rate=[1e6, 1e6],
        ul_power=[0.1, 0.2],
        dl_rate=[2e6, 1e6],
        dl_power=[0.3, 0.3],
        miner=[0, 1],
    )
    miners = MinerPool(
        verify_time=[0.01, 0.02],
        verify_power=[0.5, 0.5],
        comm_power=[1.0, 2.0],
        link_rate=[[1, 4e6], [2e6, 1]],
        block_bits=1e6,
        mining_rate=0.5,
        block_power=1.0,
    )
    return devices, miners


def test_computation_cost_eq2():
    devices, _ = two_by_two()
    t, e = devices.computation_cost()
    np.testing.assert_allclose(t, [1e7 / 1e9, 2e7 / 2e9])  # I C D / f
    np.testing.assert_allclose(e, [1e-28 * 1e7 * 1e18, 1e-28 * 2e7 * 4e18])  # alpha I C D f^2


def test_upload_and_download_eq3_eq8():
    devices, _ = two_by_two()
    t_up, e_up = devices.upload_cost()
    np.testing.assert_allclose(t_up, [1.0, 2.0])
    np.testing.assert_allclose(e_up, [0.1, 0.4])
    t_dn, e_dn = devices.download_cost(1e6)
    np.testing.assert_allclose(t_dn, [0.5, 1.0])
    np.testing.assert_allclose(e_dn, [0.15, 0.3])


def test_shannon_rate():
    assert shannon_rate(1e5, 3) == pytest.approx(2e5)


def test_forking_eq10():
    tau = np.array([[0.0, 0.1], [0.3, 0.0]])
    p = 1 - (math.exp(-0.1 / 0.2) + math.exp(-0.3 / 0.2)) / 2
    assert forking_probability(tau, 0.2) == pytest.approx(p)
    assert forking_multiplier(tau, 0.2) == math.ceil(1 / (1 - p))


def test_verification_queue_eq4_eq5():
    devices, miners = two_by_two()
    # Miner 0 verifies its own update (0.01 s), then waits for miner 1's 2e6-bit
    # update, which arrives at 2e6 / 2e6 = 1 s, and verifies it (0.01 s).
    # Miner 1 verifies its own (0.02 s); miner 0's update arrives at 1e6 / 4e6.
    t = _verification_time(devices, miners, np.array([0, 1]), np.array([0, 1]))
    np.testing.assert_allclose(t, [1.01, 0.25 + 0.02])


def test_round_cost_eq9():
    devices, miners = two_by_two()
    latency, energy = round_cost(devices, miners, [0, 1], [0, 1])

    tau_block = np.array([[0, 1e6 / 4e6], [1e6 / 2e6, 0]])
    a_fork = math.ceil(1 / (np.mean(np.exp(-tau_block.sum(axis=1) / 0.5))))
    t_bg = 1 / (0.5 * 2)  # first of two miners
    # Miner 0 verifies fastest, so it propagates: t_bp = 0.25 s at 1 W.
    t_bp, e_bp = 0.25, 1.0 * 0.25
    t_dev = max(0.01 + 1.0, 0.01 + 2.0)
    t_ver = 1.01
    t_dn = 1.0
    assert latency == pytest.approx(a_fork * (t_dev + t_ver + t_bg + t_bp) + t_dn)

    e_dev = (0.001 + 0.1) + (0.008 + 0.4)
    e_verify = 2 * (0.5 * 0.01 + 0.5 * 0.02)  # |S_D| P_ver tau_comp per miner
    e_forward = 1e6 * 1.0 / 4e6 + 2e6 * 2.0 / 2e6  # each update sent to the other miner
    e_dn = 0.15 + 0.3
    expected = a_fork * (e_dev + e_verify + e_forward + 1.0 * t_bg + e_bp) + e_dn
    assert energy == pytest.approx(expected)


def test_random_pool_assigns_every_miner():
    devices = DevicePool.random(30, num_miners=10, seed=0)
    assert set(devices.miner) == set(range(10))
    assert np.all(devices.data_size >= 20) and np.all(devices.data_size <= 650)


def test_rejects_non_positive_values():
    with pytest.raises(ValueError, match="cpu_freq"):
        DevicePool(
            data_size=[1], cycles=1, capacitance=1, cpu_freq=[-1], model_bits=1,
            ul_rate=1, ul_power=1, dl_rate=1, dl_power=1, miner=[0],
        )
