"""Smoke and mathematical consistency tests for the experiments/ suite."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from bcfl import DevicePool, MinerPool, round_cost
from experiments.baselines import (
    round_anatomy,
    select_data_size,
    select_loss_latency,
    select_proposed,
    select_random,
    select_utility,
)
from experiments.data import KEYWORDS, load_gkws_federated
from experiments.model import SpeechCNN, make_initial_state, train_federated
from experiments.style import apply_style, check_figure


def test_round_anatomy_matches_round_cost_exactly():
    devices = DevicePool.random(20, num_miners=6, seed=7)
    miners = MinerPool.random(6, seed=7)
    sel_d, sel_m = select_proposed(devices, miners, s_d=12, beta=0.5)
    t_ref, e_ref = round_cost(devices, miners, sel_d, sel_m)
    anat = round_anatomy(devices, miners, sel_d, sel_m)

    t_sum = anat["t_fl"] + anat["t_verify"] + anat["t_pow_prop"] + anat["t_fork_waste"] + anat["t_download"]
    e_sum = anat["e_fl"] + anat["e_verify"] + anat["e_pow_prop"] + anat["e_fork_waste"] + anat["e_download"]
    assert anat["t_total"] == pytest.approx(t_ref, rel=1e-12)
    assert anat["e_total"] == pytest.approx(e_ref, rel=1e-12)
    assert t_sum == pytest.approx(t_ref, rel=1e-12)
    assert e_sum == pytest.approx(e_ref, rel=1e-12)


def test_all_baseline_selectors_respect_constraints():
    devices = DevicePool.random(20, num_miners=6, seed=11)
    miners = MinerPool.random(6, seed=11)
    rng = np.random.default_rng(0)
    losses = rng.uniform(0.5, 2.0, devices.n)
    entropy = rng.uniform(0.2, 1.0, devices.n)

    for sel_d, sel_m in [
        select_proposed(devices, miners, 10),
        select_random(devices, miners, 10, rng),
        select_data_size(devices, miners, 10),
        select_loss_latency(devices, miners, 10, losses),
        select_utility(devices, miners, 10, losses, entropy),
    ]:
        assert len(sel_d) == 10
        assert len(np.unique(sel_d)) == 10
        assert len(sel_m) >= 2
        assert set(devices.miner[sel_d]) == set(sel_m)


def test_synthetic_federated_dataset_and_fedavg_step():
    ds = load_gkws_federated(source="synthetic", num_clients=50, seed=42)
    assert ds.num_clients == 50
    assert ds.x_train.shape[1:] == (1, 32, 32)
    assert np.all(ds.client_sizes >= 20)
    assert ds.client_sizes.sum() == len(ds.y_train)
    assert set(np.unique(ds.y_train)).issubset(set(range(len(KEYWORDS))))

    # Quick 2-round FedAvg smoke test on CPU for deterministic CI speed.
    init_state = make_initial_state(seed=42)
    model = SpeechCNN()
    assert model(torch.randn(4, 1, 32, 32)).shape == (4, 8)

    metrics = train_federated(
        selected_devices=np.arange(5),
        init_state=init_state,
        x_train=torch.from_numpy(ds.x_train),
        y_train=torch.from_numpy(ds.y_train),
        x_test=torch.from_numpy(ds.x_test),
        y_test=torch.from_numpy(ds.y_test),
        client_indices=ds.client_indices,
        rounds=2,
        local_epochs=1,
        lr=0.003,
        seed=42,
        device=torch.device("cpu"),
    )
    assert 0.0 <= metrics.accuracy <= 100.0
    assert 0.0 <= metrics.macro_f1 <= 1.0
    assert len(metrics.history_acc) == 2


def test_style_visual_linter_flags_clipping():
    apply_style()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    assert check_figure(fig) == []
    ax.text(1.5, 0.5, "Way outside figure bounds!", transform=ax.transAxes)
    assert any("CLIPPED" in msg for msg in check_figure(fig))
    plt.close(fig)
