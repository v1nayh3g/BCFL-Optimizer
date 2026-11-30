"""Single CLI entry point for all BC-FL experiments.

Usage:
    python experiments/run.py --exp all --fast        # ~30s smoke test (CI)
    python experiments/run.py --exp all               # full GKWS benchmark + stress tests
    python experiments/run.py --exp pareto consensus  # ~15s CPU-only systems sweeps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bcfl
from bcfl import DevicePool, MinerPool, optimize, round_cost, shannon_rate
from experiments.baselines import (
    round_anatomy,
    select_data_size,
    select_loss_latency,
    select_proposed,
    select_random,
    select_utility,
)
from experiments.data import export_hf_bundle, load_gkws_federated
from experiments.model import (
    compute_client_losses,
    get_device,
    make_initial_state,
    train_federated,
)

PARAMS_PATH = ROOT / "reproduce" / "parameters.json"
DEFAULT_OUT = ROOT / "experiments" / "results" / "results.json"


def build_paper_network(
    num_miners: int,
    data_sizes: np.ndarray | None = None,
    mining_rate: float | None = None,
) -> tuple[DevicePool, MinerPool]:
    """Load the paper's 50-device / `num_miners`-miner network from parameters.json."""
    p = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    counts = p["devices_per_miner"][str(num_miners)]
    d_n = np.asarray(data_sizes, dtype=float) if data_sizes is not None else np.asarray(p["D_n"], dtype=float)
    devices = DevicePool(
        data_size=d_n,
        cycles=p["C_n"],
        capacitance=p["alpha_n"],
        cpu_freq=p["f_n"],
        model_bits=p["w_n"],
        ul_rate=shannon_rate(p["B_up"], 10 ** (np.array(p["snr_up_db"]) / 10)),
        ul_power=p["P_up"],
        dl_rate=shannon_rate(p["B_dn"], 10 ** (np.array(p["snr_dn_db"]) / 10)),
        dl_power=p["P_dn"],
        miner=np.repeat(np.arange(num_miners), counts),
        epochs=p["epochs"],
    )
    m = num_miners
    miners = MinerPool(
        verify_time=p["tau_comp"][:m],
        verify_power=p["P_ver"][:m],
        comm_power=p["P_comm"][:m],
        link_rate=p["w_global"] / np.array(p["tau_block"])[:m, :m],
        block_bits=p["w_global"],
        mining_rate=mining_rate if mining_rate is not None else p["lambda"],
        block_power=p["P_bg"],
    )
    return devices, miners


def run_pareto(data_sizes: np.ndarray, num_miners: int = 15, s_d: int = 35) -> dict:
    """Exp 3: Sweep beta in [0, 1] and sample feasible subsets for the Pareto cloud."""
    devices, miners = build_paper_network(num_miners, data_sizes=data_sizes)
    betas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.5, 0.7, 0.85, 1.0]
    points = []
    for beta in betas:
        res = optimize(devices, miners, s_d=s_d, beta=float(beta))
        points.append(
            {
                "beta": float(beta),
                "latency": res.latency,
                "energy": res.energy,
                "a_fork": res.a_fork,
                "num_miners": int(len(res.selected_miners)),
                "devices": res.selected_devices.tolist(),
            }
        )

    # Sample random feasible selections inside the optimal miner set to show the feasible cloud.
    opt_miners = optimize(devices, miners, s_d=s_d, beta=0.5).selected_miners
    hosted = np.flatnonzero(np.isin(devices.miner, opt_miners))
    rng = np.random.default_rng(42)
    cloud = []
    for _ in range(150):
        cand = np.sort(rng.choice(hosted, size=s_d, replace=False))
        if set(devices.miner[cand]) != set(opt_miners):
            continue
        t_c, e_c = round_cost(devices, miners, cand, opt_miners)
        cloud.append({"latency": float(t_c), "energy": float(e_c)})

    return {"num_miners": num_miners, "s_d": s_d, "points": points, "feasible_cloud": cloud}


def run_consensus_stress(data_sizes: np.ndarray, num_miners: int = 15) -> dict:
    """Exp 4: PoW difficulty (lambda) stress test + 5-phase round anatomy."""
    lambdas = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
    s_d_values = [20, 30, 40, 50]
    grid = []
    for lam in lambdas:
        devices, miners = build_paper_network(num_miners, data_sizes=data_sizes, mining_rate=lam)
        for s_d in s_d_values:
            res = optimize(devices, miners, s_d=s_d, beta=0.5)
            grid.append(
                {
                    "lambda": lam,
                    "s_d": s_d,
                    "latency": res.latency,
                    "energy": res.energy,
                    "a_fork": res.a_fork,
                    "num_miners": int(len(res.selected_miners)),
                }
            )

    # Round anatomy at paper default (N_M = 15, lambda = 0.2): All 50 vs Random 40 vs Proposed 40.
    devices, miners = build_paper_network(num_miners, data_sizes=data_sizes)
    rng = np.random.default_rng(42)
    s_all = np.arange(devices.n)
    m_all = np.arange(num_miners)
    s_prop, m_prop = select_proposed(devices, miners, s_d=40, beta=0.5)
    s_rand, m_rand = select_random(devices, miners, s_d=40, rng=rng)
    s_data, m_data = select_data_size(devices, miners, s_d=40)

    anatomy = {
        "All 50 devices": round_anatomy(devices, miners, s_all, m_all),
        "Random (40)": round_anatomy(devices, miners, s_rand, m_rand),
        "Data-Size [18] (40)": round_anatomy(devices, miners, s_data, m_data),
        "Proposed BC-FL (40)": round_anatomy(devices, miners, s_prop, m_prop),
    }
    return {"num_miners": num_miners, "lambda_grid": grid, "anatomy": anatomy}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BC-FL experiments.")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["all"],
        choices=["all", "fig3", "fig4", "pareto", "consensus"],
    )
    parser.add_argument("--source", default="full", choices=["full", "mini", "synthetic"])
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="30-second smoke test.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--export-hf", type=Path, default=None)
    args = parser.parse_args()

    exps = set(args.exp)
    if "all" in exps:
        exps = {"fig3", "fig4", "pareto", "consensus"}

    t0 = time.perf_counter()
    source = "synthetic" if args.fast and args.source == "full" else args.source
    rounds = 3 if args.fast else args.rounds
    nm_list = [15] if args.fast else [15, 20, 25]
    sd_list = [10, 30, 50] if args.fast else list(range(5, 51, 5))
    random_seeds = [0] if args.fast else [0, 1, 2]

    print(f"[run] Starting experiments={sorted(exps)} source={source} fast={args.fast} rounds={rounds}")
    dataset = load_gkws_federated(source=source, num_clients=50, seed=args.seed)
    data_sizes = dataset.client_sizes
    label_entropy = dataset.client_label_entropy()

    if args.export_hf is not None:
        export_hf_bundle(dataset, args.export_hf)
        print(f"[run] Exported Hugging Face dataset bundle to {args.export_hf}")

    device = get_device()
    print(
        f"[run] Dataset loaded: {len(dataset.y_train)} train / {len(dataset.y_test)} test "
        f"(client D_n in [{data_sizes.min()}, {data_sizes.max()}]), device={device}"
    )

    results: dict = {
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "bcfl_version": bcfl.__version__,
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dataset_source": dataset.source,
            "train_samples": int(len(dataset.y_train)),
            "test_samples": int(len(dataset.y_test)),
            "client_sizes": data_sizes.tolist(),
            "rounds": rounds,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "seed": args.seed,
            "fast": args.fast,
        }
    }

    # Shared GPU tensors & identical initial weights across every single FL run.
    need_fl = bool({"fig3", "fig4"} & exps)
    train_cache: dict[tuple[int, ...], dict[str, float]] = {}

    if need_fl:
        init_state = make_initial_state(seed=args.seed)
        x_tr_t = torch.from_numpy(dataset.x_train).to(device)
        y_tr_t = torch.from_numpy(dataset.y_train).to(device)
        x_te_t = torch.from_numpy(dataset.x_test).to(device)
        y_te_t = torch.from_numpy(dataset.y_test).to(device)
        client_losses = compute_client_losses(
            init_state, x_tr_t, y_tr_t, dataset.client_indices, device
        )

        def eval_subset(sel_devices: np.ndarray) -> dict[str, float]:
            key = tuple(int(d) for d in np.sort(sel_devices))
            if key not in train_cache:
                m = train_federated(
                    sel_devices,
                    init_state,
                    x_tr_t,
                    y_tr_t,
                    x_te_t,
                    y_te_t,
                    dataset.client_indices,
                    rounds=rounds,
                    local_epochs=args.local_epochs,
                    lr=args.lr,
                    seed=args.seed,
                    device=device,
                )
                train_cache[key] = {
                    "accuracy": round(m.accuracy, 3),
                    "macro_f1": round(m.macro_f1, 4),
                    "loss": round(m.loss, 4),
                }
            return train_cache[key]

    # --- Experiment 1: Fig. 3 (Sweep N_M x S_D) ---
    if "fig3" in exps:
        print("[run] Running Experiment 1 (Fig. 3: Fork Cliff & Learning Curve) ...")
        fig3: dict[str, list[dict]] = {}
        for nm in nm_list:
            devices, miners = build_paper_network(nm, data_sizes=data_sizes)
            rows = []
            for s_d in sd_list:
                res = optimize(devices, miners, s_d=s_d, beta=0.5)
                ml = eval_subset(res.selected_devices)
                row = {
                    "s_d": s_d,
                    "latency": res.latency,
                    "energy": res.energy,
                    "a_fork": res.a_fork,
                    "num_miners": int(len(res.selected_miners)),
                    "selected_miners": res.selected_miners.tolist(),
                    "selected_devices": res.selected_devices.tolist(),
                    **ml,
                }
                rows.append(row)
                print(
                    f"  N_M={nm:2d} S_D={s_d:2d} | |S_M|={row['num_miners']:2d} "
                    f"A_fork={row['a_fork']:3d} T={row['latency']:6.2f}s E={row['energy']:7.1f}J "
                    f"| Acc={row['accuracy']:5.2f}% F1={row['macro_f1']:.3f}"
                )
            fig3[str(nm)] = rows
        results["fig3"] = fig3

    # --- Experiment 2: Fig. 4 (Baseline Battle) ---
    if "fig4" in exps:
        print("[run] Running Experiment 2 (Fig. 4: Baseline Comparison) ...")
        methods = ["Proposed", "Random", "Data-Size [18]", "Loss+Latency [8,14]", "Utility [17]"]
        acc_rel: dict[str, dict[str, list[float]]] = {
            m: {"latency": [], "energy": [], "accuracy": [], "macro_f1": [], "a_fork": []}
            for m in methods
        }

        for nm in nm_list:
            devices, miners = build_paper_network(nm, data_sizes=data_sizes)
            all_dev = np.arange(devices.n)
            all_min = np.arange(nm)
            t_all, e_all = round_cost(devices, miners, all_dev, all_min)
            ml_all = eval_subset(all_dev)

            for s_d in sd_list:
                # 1. Proposed
                s_p, m_p = select_proposed(devices, miners, s_d=s_d, beta=0.5)
                t_p, e_p = round_cost(devices, miners, s_p, m_p)
                a_p = round_anatomy(devices, miners, s_p, m_p)["a_fork"]
                ml_p = eval_subset(s_p)
                acc_rel["Proposed"]["latency"].append(100.0 * t_p / t_all)
                acc_rel["Proposed"]["energy"].append(100.0 * e_p / e_all)
                acc_rel["Proposed"]["accuracy"].append(100.0 * ml_p["accuracy"] / ml_all["accuracy"])
                acc_rel["Proposed"]["macro_f1"].append(100.0 * ml_p["macro_f1"] / ml_all["macro_f1"])
                acc_rel["Proposed"]["a_fork"].append(float(a_p))

                # 2. Random (averaged across random_seeds)
                r_lat, r_eng, r_acc, r_f1, r_af = [], [], [], [], []
                for rs in random_seeds:
                    rng = np.random.default_rng(1000 * nm + 10 * s_d + rs)
                    s_r, m_r = select_random(devices, miners, s_d=s_d, rng=rng)
                    t_r, e_r = round_cost(devices, miners, s_r, m_r)
                    a_r = round_anatomy(devices, miners, s_r, m_r)["a_fork"]
                    ml_r = eval_subset(s_r)
                    r_lat.append(100.0 * t_r / t_all)
                    r_eng.append(100.0 * e_r / e_all)
                    r_acc.append(100.0 * ml_r["accuracy"] / ml_all["accuracy"])
                    r_f1.append(100.0 * ml_r["macro_f1"] / ml_all["macro_f1"])
                    r_af.append(float(a_r))
                acc_rel["Random"]["latency"].append(float(np.mean(r_lat)))
                acc_rel["Random"]["energy"].append(float(np.mean(r_eng)))
                acc_rel["Random"]["accuracy"].append(float(np.mean(r_acc)))
                acc_rel["Random"]["macro_f1"].append(float(np.mean(r_f1)))
                acc_rel["Random"]["a_fork"].append(float(np.mean(r_af)))

                # 3. Data-Size [18], 4. Loss+Latency [8,14], 5. Utility [17]
                for name, (sel_d, sel_m) in [
                    ("Data-Size [18]", select_data_size(devices, miners, s_d)),
                    ("Loss+Latency [8,14]", select_loss_latency(devices, miners, s_d, client_losses)),
                    ("Utility [17]", select_utility(devices, miners, s_d, client_losses, label_entropy)),
                ]:
                    t_b, e_b = round_cost(devices, miners, sel_d, sel_m)
                    a_b = round_anatomy(devices, miners, sel_d, sel_m)["a_fork"]
                    ml_b = eval_subset(sel_d)
                    acc_rel[name]["latency"].append(100.0 * t_b / t_all)
                    acc_rel[name]["energy"].append(100.0 * e_b / e_all)
                    acc_rel[name]["accuracy"].append(100.0 * ml_b["accuracy"] / ml_all["accuracy"])
                    acc_rel[name]["macro_f1"].append(100.0 * ml_b["macro_f1"] / ml_all["macro_f1"])
                    acc_rel[name]["a_fork"].append(float(a_b))

        summary = {}
        for m in methods:
            summary[m] = {
                "rel_latency_pct": round(float(np.mean(acc_rel[m]["latency"])), 2),
                "rel_energy_pct": round(float(np.mean(acc_rel[m]["energy"])), 2),
                "rel_accuracy_pct": round(float(np.mean(acc_rel[m]["accuracy"])), 2),
                "rel_f1_pct": round(float(np.mean(acc_rel[m]["macro_f1"])), 2),
                "mean_a_fork": round(float(np.mean(acc_rel[m]["a_fork"])), 2),
            }
            s = summary[m]
            print(
                f"  {m:20s} | Lat={s['rel_latency_pct']:5.1f}% Eng={s['rel_energy_pct']:5.1f}% "
                f"| Acc={s['rel_accuracy_pct']:5.1f}% F1={s['rel_f1_pct']:5.1f}% | Mean A_fork={s['mean_a_fork']:.1f}"
            )
        results["fig4"] = {"methods": summary, "unique_fl_runs": len(train_cache)}

    # --- Experiment 3: Beta Pareto Frontier ---
    if "pareto" in exps:
        print("[run] Running Experiment 3 (Beta Pareto Frontier) ...")
        results["pareto"] = run_pareto(data_sizes=data_sizes, num_miners=15, s_d=35)

    # --- Experiment 4: Consensus Stress & Round Anatomy ---
    if "consensus" in exps:
        print("[run] Running Experiment 4 (PoW Lambda Stress & Round Anatomy) ...")
        results["consensus"] = run_consensus_stress(data_sizes=data_sizes, num_miners=15)

    results["provenance"]["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[run] Saved {args.output} in {results['provenance']['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
