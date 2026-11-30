"""
Reproduce the resource results of Kushwaha et al., IEEE TCAS-II 71(3), 2024.

Uses the exact simulation parameters behind the paper's figures
(`parameters.json`) and compares the selection of `bcfl.optimize` with the one
recorded by the original simulation (`original_selections.json`).

    python reproduce/reproduce.py            # table for N_M = 15, 20, 25
    python reproduce/reproduce.py --plot     # also save fig3.png
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bcfl import DevicePool, MinerPool, optimize, round_cost, shannon_rate

HERE = Path(__file__).parent


def load_network(num_miners):
    """Build the N_D = 50 device / `num_miners` miner network used in the paper."""
    p = json.loads((HERE / "parameters.json").read_text())
    counts = p["devices_per_miner"][str(num_miners)]
    devices = DevicePool(
        data_size=p["D_n"],
        cycles=p["C_n"],
        capacitance=p["alpha_n"],
        cpu_freq=p["f_n"],
        model_bits=p["w_n"],
        ul_rate=shannon_rate(p["B_up"], 10 ** (np.array(p["snr_up_db"]) / 10)),
        ul_power=p["P_up"],
        dl_rate=shannon_rate(p["B_dn"], 10 ** (np.array(p["snr_dn_db"]) / 10)),
        dl_power=p["P_dn"],
        miner=np.repeat(np.arange(num_miners), counts),  # devices are numbered miner by miner
        epochs=p["epochs"],
    )
    m = num_miners
    miners = MinerPool(
        verify_time=p["tau_comp"][:m],
        verify_power=p["P_ver"][:m],
        comm_power=p["P_comm"][:m],
        link_rate=p["w_global"] / np.array(p["tau_block"])[:m, :m],
        block_bits=p["w_global"],
        mining_rate=p["lambda"],
        block_power=p["P_bg"],
    )
    return devices, miners


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    original = json.loads((HERE / "original_selections.json").read_text())

    results = {}
    for num_miners in (15, 20, 25):
        devices, miners = load_network(num_miners)
        t_all, e_all = round_cost(devices, miners, np.arange(devices.n), np.arange(num_miners))
        print(f"\nN_M = {num_miners}   (all devices: T = {t_all:.2f} s, E = {e_all:.1f} J)")
        print(" S_D | |S_M| ours/orig | A_fork ours/orig |  T (s) ours/orig  |   E (J) ours/orig")
        rows = []
        for orig in original[str(num_miners)]:
            r = optimize(devices, miners, orig["s_d"], beta=0.5)
            rows.append(r)
            print(
                f" {orig['s_d']:3d} | {len(r.selected_miners):5d} / {len(orig['miners']):<5d}"
                f" | {r.a_fork:6d} / {orig['a_fork']:<6d}"
                f" | {r.latency:8.3f} / {orig['latency']:<8.3f}"
                f" | {r.energy:9.2f} / {orig['energy']:<9.2f}"
            )
        results[num_miners] = rows

    # Headline numbers of Sec. V: N_M = 15, 80% of devices vs. all devices.
    devices, miners = load_network(15)
    t_all, e_all = round_cost(devices, miners, np.arange(50), np.arange(15))
    a_all = optimize(devices, miners, 50).a_fork
    r = next(r for r in results[15] if len(r.selected_devices) == 40)
    print(
        f"\nN_M = 15, S_D = 40 vs. all devices: forks -{100 * (1 - r.a_fork / a_all):.2f}%,"
        f" latency -{100 * (1 - r.latency / t_all):.2f}%, energy -{100 * (1 - r.energy / e_all):.2f}%"
        "   (paper: -66.67%, -66.30%, -82.19%)"
    )

    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for num_miners, rows in results.items():
            s_d = [len(r.selected_devices) for r in rows]
            axes[0].semilogy(s_d, [r.latency for r in rows], "o-", label=f"$N_M$={num_miners}")
            axes[1].semilogy(s_d, [r.energy for r in rows], "s--", label=f"$N_M$={num_miners}")
            axes[2].plot(s_d, [len(r.selected_miners) for r in rows], "^-", label=f"$N_M$={num_miners}")
        for ax, label in zip(axes, ["Latency T (s)", "Energy E (J)", "Selected miners |S_M|"]):
            ax.set(xlabel="$S_D$", ylabel=label)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(HERE / "fig3.png", dpi=150)
        print(f"saved {HERE / 'fig3.png'}")


if __name__ == "__main__":
    main()
