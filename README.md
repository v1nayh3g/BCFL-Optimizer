# bcfl-optimizer

[![CI](https://github.com/v1nayh3g/BCFL-Optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/v1nayh3g/BCFL-Optimizer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bcfl-optimizer?color=0D9488)](https://pypi.org/project/bcfl-optimizer/)
[![Live Browser Explorer](https://img.shields.io/badge/Live%20Explorer-GitHub%20Pages-fbbf24)](https://v1nayh3g.github.io/BCFL-Optimizer/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Live%20Simulator-38bdf8)](https://huggingface.co/spaces/v1nayh3g/bcfl-optimizer)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-bcfl--gkws--50clients-14b8a6)](https://huggingface.co/datasets/v1nayh3g/bcfl-gkws-50clients)
[![Paper](https://img.shields.io/badge/IEEE%20TCAS--II-10.1109%2FTCSII.2023.3322340-1E293B)](https://doi.org/10.1109/TCSII.2023.3322340)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

Federated learning over a proof-of-work blockchain has no central server to fail, but blockchain forks can waste up to 96% of each round's energy. This repo chooses which edge devices and which miners take part in each round. In our 50-device speech benchmark, selecting the best 80% of devices cuts forks by 66.7% and energy by 81.6%, and changes accuracy by 1.3 percentage points.

- Interactive simulator in the browser: [GitHub Pages Explorer](https://v1nayh3g.github.io/BCFL-Optimizer/) or [Hugging Face Space](https://huggingface.co/spaces/v1nayh3g/bcfl-optimizer)
- 50-client Speech Commands dataset: [`v1nayh3g/bcfl-gkws-50clients`](https://huggingface.co/datasets/v1nayh3g/bcfl-gkws-50clients)
- Optimizer (NumPy only): `pip install bcfl-optimizer`

<p align="center">
  <img src="experiments/figures/hero_constellation.gif" alt="Live Miner-Device Selection and Fork Cliff Animation" width="96%">
</p>

Reference implementation, with a reproducible Google Speech Commands (GKWS) benchmark, of:
> D. Kushwaha, M. Kalavadia, V. Hegde, and O. J. Pandey,
> *"Energy-Efficient and Latency-Aware Blockchain-Enabled Federated Learning for Edge Networks,"*
> IEEE Transactions on Circuits and Systems II: Express Briefs, vol. 71, no. 3, pp. 1126–1130, March 2024.
> [doi:10.1109/TCSII.2023.3322340](https://doi.org/10.1109/TCSII.2023.3322340)


## Installation

```bash
pip install bcfl-optimizer                  # core optimizer (NumPy-only)
pip install "bcfl-optimizer[experiments]"   # + PyTorch, SciPy, scikit-learn, Matplotlib
pip install "bcfl-optimizer[space]"         # + Gradio & Plotly interactive simulator
```

## Quick start

```python
from bcfl import DevicePool, MinerPool, optimize

devices = DevicePool.random(n=50, num_miners=15, seed=0)  # Table I ranges
miners = MinerPool.random(m=15, seed=0)

result = optimize(devices, miners, s_d=40, beta=0.5)
print(result.selected_devices, result.selected_miners)    # S_D, S_M
print(result.latency, result.energy, result.a_fork)       # T (s), E (J), A_fork
```

Construct `DevicePool` and `MinerPool` directly to model your own edge network (`shannon_rate(bandwidth, snr)` converts bandwidth and SNR to bit/s).


## Results (Google Speech Commands, 8 keywords)

The figures are generated from [`experiments/results/results.json`](experiments/results/results.json) by our 5-file PyTorch federated benchmark (`16,000` training / `3,276` held-out test spectrograms across `N_D = 50` non-uniform devices, the CNN from Section IV-A, and Eq. 6 weighted FedAvg).

### 1. Forks and accuracy vs number of devices (paper Fig. 3)
![The Fork Cliff](experiments/figures/fig1_fork_cliff.png)

| $N_M = 15$, $S_D = 40$ (80%) vs. All 50 Devices | Published Paper | This Implementation (GKWS v0.02) |
|---|---:|---:|
| Accidental forking multiplier ($A_{\text{fork}}$) | **−66.67%** | **−66.67%** (`8×` vs. `24×`) |
| Round latency ($T$) | **−66.30%** | **−62.10%** (`8.32 s` vs. `21.95 s`) |
| Round energy ($E$) | **−82.19%** | **−81.60%** (`94.7 J` vs. `514.6 J`) |
| Test accuracy delta | −0.62 pp | −1.28 pp (`65.6%` vs. `66.9%`) |

*(Latency reductions differ by ~4 pp because `bcfl` includes the cross-verification queuing delay of Eqs. 4–5, which the original simulation script left out.)*

### 2. Where the time and energy go
![Round Anatomy](experiments/figures/fig2_round_anatomy.png)

### 3. Comparison with baselines (paper Fig. 4)
Averaged across $N_M \in \{15, 20, 25\}$ and $S_D \in \{5, 10, \dots, 50\}$ relative to full participation (`100%`):

![Baseline Battle](experiments/figures/fig3_baseline_battle.png)

| Strategy | Relative Latency | Relative Energy | Mean $A_{\text{fork}}$ | Relative Acc | Relative F1 |
|---|---:|---:|---:|---:|---:|
| **Proposed (`bcfl.optimize`)** | **24.3%** | **15.8%** | **19.5** | 90.5% | 89.2% |
| Loss + Latency [8, 14] | 45.2% | 34.2% | 40.2 | 89.7% | 88.0% |
| Utility [17] | 45.8% | 32.7% | 40.8 | 100.5% | 100.7% |
| Random | 49.2% | 36.3% | 46.0 | 95.1% | 94.5% |
| Data-Size [18] | 49.7% | 35.9% | 44.4 | 100.3% | 100.4% |

### 4. Tuning $\beta$ and proof-of-work difficulty ($\lambda$)
![Pareto and Consensus Stress](experiments/figures/fig4_tuning_stress.png)


## Reproducing

```bash
# Tests: math, exact branch-and-bound, experiment invariants (~9 s)
python -m pytest -v

# 30-second end-to-end smoke test, no download
python experiments/run.py --exp all --fast

# Full Google Speech Commands v0.02 benchmark (Fig. 3 + Fig. 4 + Pareto + PoW stress)
python experiments/run.py --exp all --source full --rounds 25

# Rebuild the 4 figures and hero GIF from results.json (~5 s, CPU)
python experiments/plots.py

# Gradio + Plotly simulator, locally
python space/app.py
```

To compare against the original MATLAB/Excel-era simulation parameters behind Figs. 3–4, see [`reproduce/reproduce.py`](reproduce/reproduce.py).


## Paper-to-code map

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

### Modeling choices
Where the paper leaves an implementation detail open, `bcfl` follows the simulation behind its figures:
- $A_{\text{fork}} = \lceil 1 / (1 - p_{\text{fork}}) \rceil$ (whole number of block-generation attempts).
- $\mathbb{E}[t_{\text{bg}}] = 1 / (\lambda |S_M|)$, expected time for the first of $|S_M|$ miners to find a block.
- Block propagation is initiated by the selected miner with the fastest verification time ($\min \tau_m^{\text{comp}}$).
- Every selected miner hosts at least one selected device, so $S_M$ equals the exact set of miners associated with $S_D$.


## Publishing to Zenodo and Hugging Face

- Zenodo DOI: `.zenodo.json` is in the repo root. Enable the repo on [zenodo.org](https://zenodo.org) and publish a GitHub Release (e.g. `v0.3.0`) to get a DOI.
- Hugging Face Space: push the [`space/`](space/) folder (`app.py`, `requirements.txt`, `README.md`) to a free `cpu-basic` Gradio Space.
- Hugging Face dataset: run `python experiments/run.py --exp pareto --source full --export-hf hf_dataset/` to export the 50-client CC-BY-4.0 Speech Commands split (`bcfl_gkws_50clients.npz` + `metadata.json`).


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
