# bcfl-optimizer

[![CI](https://github.com/v1nayh3g/BCFL-Optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/v1nayh3g/BCFL-Optimizer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bcfl-optimizer?color=0D9488)](https://pypi.org/project/bcfl-optimizer/)
[![Live Browser Explorer](https://img.shields.io/badge/Live%20Explorer-GitHub%20Pages-fbbf24)](https://v1nayh3g.github.io/BCFL-Optimizer/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Live%20Simulator-38bdf8)](https://huggingface.co/spaces/v1nayh3g/bcfl-optimizer)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-bcfl--gkws--50clients-14b8a6)](https://huggingface.co/datasets/v1nayh3g/bcfl-gkws-50clients)
[![Paper](https://img.shields.io/badge/IEEE%20TCAS--II-10.1109%2FTCSII.2023.3322340-1E293B)](https://doi.org/10.1109/TCSII.2023.3322340)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

**What happens when you bolt a Proof-of-Work blockchain onto 50 battery-powered edge devices training a speech model?**

Adding a blockchain to Federated Learning removes the central-server single point of failure, **but accidental forking wastes up to 96% of every round's energy** unless you co-select edge devices *and* their miners. Picking the optimal 80% of devices cuts forks by **66.7%** and energy by **81.6%** for only a **1.3 pp** accuracy delta.

- **Try it live in your browser (60 fps, zero install):** [GitHub Pages Explorer](https://v1nayh3g.github.io/BCFL-Optimizer/) or [Hugging Face Space](https://huggingface.co/spaces/v1nayh3g/bcfl-optimizer)
- **Download the 50-client GKWS federated dataset:** [`v1nayh3g/bcfl-gkws-50clients`](https://huggingface.co/datasets/v1nayh3g/bcfl-gkws-50clients)
- **Install the NumPy-only optimizer:** `pip install bcfl-optimizer`

<p align="center">
  <img src="experiments/figures/hero_constellation.gif" alt="Live Miner-Device Selection and Fork Cliff Animation" width="96%">
</p>

Reference implementation and full reproducible Google Speech Commands (GKWS) benchmark of:
> D. Kushwaha, M. Kalavadia, V. Hegde, and O. J. Pandey,
> *"Energy-Efficient and Latency-Aware Blockchain-Enabled Federated Learning for Edge Networks,"*
> IEEE Transactions on Circuits and Systems II: Express Briefs, vol. 71, no. 3, pp. 1126–1130, March 2024.
> [doi:10.1109/TCSII.2023.3322340](https://doi.org/10.1109/TCSII.2023.3322340)

---

## Installation

```bash
pip install bcfl-optimizer                  # core optimizer (NumPy-only)
pip install "bcfl-optimizer[experiments]"   # + PyTorch, SciPy, scikit-learn, Matplotlib
pip install "bcfl-optimizer[space]"         # + Gradio & Plotly interactive simulator
```

## Quick Start (5 Lines)

```python
from bcfl import DevicePool, MinerPool, optimize

devices = DevicePool.random(n=50, num_miners=15, seed=0)  # Table I ranges
miners = MinerPool.random(m=15, seed=0)

result = optimize(devices, miners, s_d=40, beta=0.5)
print(result.selected_devices, result.selected_miners)    # S_D, S_M
print(result.latency, result.energy, result.a_fork)       # T (s), E (J), A_fork
```

Construct `DevicePool` and `MinerPool` directly to model your own edge network (`shannon_rate(bandwidth, snr)` converts bandwidth and SNR to bit/s).

---

## Experimental Results (Google Speech Commands, 8 Keywords)

Every figure below is generated directly from [`experiments/results/results.json`](experiments/results/results.json) using our 5-file pure-PyTorch federated benchmark (`16,000` training / `3,276` held-out test spectrograms across `N_D = 50` non-uniform devices, exact Section IV-A CNN, and Eq. 6 weighted FedAvg).

### 1. The Fork Cliff & Learning Plateau (Paper Fig. 3)
![The Fork Cliff](experiments/figures/fig1_fork_cliff.png)

| $N_M = 15$, $S_D = 40$ (80%) vs. All 50 Devices | Published Paper | This Implementation (GKWS v0.02) |
|---|---:|---:|
| Accidental forking multiplier ($A_{\text{fork}}$) | **−66.67%** | **−66.67%** (`8×` vs. `24×`) |
| Round latency ($T$) | **−66.30%** | **−62.10%** (`8.32 s` vs. `21.95 s`) |
| Round energy ($E$) | **−82.19%** | **−81.60%** (`94.7 J` vs. `514.6 J`) |
| Test accuracy delta | −0.62 pp | −1.28 pp (`65.6%` vs. `66.9%`) |

*(Latency reductions differ by ~4 pp because `bcfl` faithfully models the Eqs. 4–5 cross-verification queuing delay omitted in the original simulation script.)*

### 2. Where Every Second & Joule Actually Goes
![Round Anatomy](experiments/figures/fig2_round_anatomy.png)

### 3. Baseline Battle (Paper Fig. 4)
Averaged across $N_M \in \{15, 20, 25\}$ and $S_D \in \{5, 10, \dots, 50\}$ relative to full participation (`100%`):

![Baseline Battle](experiments/figures/fig3_baseline_battle.png)

| Strategy | Relative Latency | Relative Energy | Mean $A_{\text{fork}}$ | Relative Acc | Relative F1 |
|---|---:|---:|---:|---:|---:|
| **Proposed (`bcfl.optimize`)** | **24.3%** | **15.8%** | **19.5** | 90.5% | 89.2% |
| Loss + Latency [8, 14] | 45.2% | 34.2% | 40.2 | 89.7% | 88.0% |
| Utility [17] | 45.8% | 32.7% | 40.8 | 100.5% | 100.7% |
| Random | 49.2% | 36.3% | 46.0 | 95.1% | 94.5% |
| Data-Size [18] | 49.7% | 35.9% | 44.4 | 100.3% | 100.4% |

### 4. Systems Engineering Guide: Tuning $\beta$ & PoW Stress ($\lambda$)
![Pareto and Consensus Stress](experiments/figures/fig4_tuning_stress.png)

---

## Reproducing Everything

```bash
# 1. Verify math, exact branch-and-bound, and experiment invariants (~9s)
python -m pytest -v

# 2. Fast 30-second end-to-end smoke test (no download needed)
python experiments/run.py --exp all --fast

# 3. Full Google Speech Commands v0.02 benchmark (Fig. 3 + Fig. 4 + Pareto + PoW stress)
python experiments/run.py --exp all --source full --rounds 25

# 4. Regenerate all 4 PNG/PDF figures + Hero GIF from results.json (~5s, no GPU needed)
python experiments/plots.py

# 5. Launch the interactive Gradio + Plotly simulator locally (or deploy space/ to HF Spaces)
python space/app.py
```

For exact comparison against the original MATLAB/Excel-era simulation parameters behind Figs. 3–4, see [`reproduce/reproduce.py`](reproduce/reproduce.py).

---

## Paper-to-Code Map

| Paper | Code |
|---|---|
| Eq. (2) local computation | `bcfl/devices.py` → `DevicePool.computation_cost` |
| Eq. (3) upload, Eq. (8) download | `bcfl/devices.py` → `upload_cost`, `download_cost` |
| Eqs. (4)–(5) cross-verification & queuing delay | `bcfl/optimizer.py` → `_verification_time`, `round_cost` |
| Eq. (6) weighted FedAvg aggregation | `experiments/model.py` → `train_federated` |
| Eq. (7) block propagation | `bcfl/optimizer.py` → `_miner_set_cost` |
| Eq. (9) round latency $T$ and energy $E$ | `bcfl/optimizer.py` → `round_cost` |
| Eq. (10) forking probability & $A_{\text{fork}}$ | `bcfl/consensus.py` → `forking_probability`, `forking_multiplier` |
| Eq. (11) objective & exact Algorithm 1 | `bcfl/optimizer.py` → `optimize` (exact branch-and-bound) |
| Section IV-A GKWS CNN & non-uniform split | `experiments/data.py`, `experiments/model.py` |
| Section IV-C baselines ([8, 14, 17, 18], Random) | `experiments/baselines.py` |

### Modelling Choices
Where the paper leaves an implementation detail open, `bcfl` follows the simulation behind its figures:
- $A_{\text{fork}} = \lceil 1 / (1 - p_{\text{fork}}) \rceil$ (whole number of block-generation attempts).
- $\mathbb{E}[t_{\text{bg}}] = 1 / (\lambda |S_M|)$, expected time for the first of $|S_M|$ miners to find a block.
- Block propagation is initiated by the selected miner with the fastest verification time ($\min \tau_m^{\text{comp}}$).
- Every selected miner hosts at least one selected device, so $S_M$ equals the exact set of miners associated with $S_D$.

---

## Publishing to Zenodo & Hugging Face

- **Zenodo Software DOI:** `.zenodo.json` is preconfigured at the repo root—enable this repository on [zenodo.org](https://zenodo.org) and publish a GitHub Release (e.g., `v0.3.0`) to mint a permanent citable DOI automatically.
- **Hugging Face Space:** Push the [`space/`](space/) folder (`app.py`, `requirements.txt`, `README.md`) to a free `cpu-basic` Gradio Space for a zero-install interactive simulator.
- **Hugging Face Dataset:** Run `python experiments/run.py --exp pareto --source full --export-hf hf_dataset/` to export the exact 50-client CC-BY-4.0 Speech Commands split (`bcfl_gkws_50clients.npz` + `metadata.json`).

---

## Citation

```bibtex
@article{kushwaha2024energy,
  title   = {Energy-Efficient and Latency-Aware Blockchain-Enabled Federated Learning for Edge Networks},
  author  = {Kushwaha, Deepali and Kalavadia, Manan and Hegde, Vinayaka and Pandey, Om Jee},
  journal = {IEEE Transactions on Circuits and Systems II: Express Briefs},
  volume  = {71},
  number  = {3},
  pages   = {1126--1130},
  year    = {2024},
  doi     = {10.1109/TCSII.2023.3322340}
}
```

## License

MIT License. See [LICENSE](LICENSE). Google Speech Commands v0.02 is distributed under CC-BY-4.0 (P. Warden, 2018).
