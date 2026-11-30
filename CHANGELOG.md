# Changelog

## 0.3.0

Full reproducible Google Speech Commands (GKWS) federated benchmark, publication visualization suite, and interactive browser & Hugging Face Space explorers.

### Added
- `experiments/`: minimal pure-PyTorch federated benchmark on Google Speech Commands v0.02 (8 keywords, 16,000 train / 3,276 test, 50 non-uniform edge devices, exact Section IV-A CNN + Eq. 6 weighted FedAvg).
- All four paper baselines (Random, Data-Size [18], Loss+Latency [8, 14], Utility [17]) plus 5-phase round-cost anatomy decomposition.
- Systems engineering stress tests: latency–energy Pareto frontier ($\beta$ sweep over feasible cloud) and Proof-of-Work block rate ($\lambda$) fork-collapse analysis.
- Tufte-inspired publication visualization suite (`experiments/style.py`, `experiments/plots.py`) exporting 300 DPI PNG + vector PDF figures, automated label-collision QA (`check_figure`), and the looping `hero_constellation.gif`.
- Live interactive 60-fps in-browser explorer (`docs/index.html` for GitHub Pages) and self-contained Hugging Face Space (`space/`).
- GitHub Actions CI (`.github/workflows/ci.yml`), `.zenodo.json`, `CONTRIBUTING.md`, `AGENTS.md`, and `.claude/skills/bcfl-viz/SKILL.md`.

## 0.2.0

Rewrite of the cost model and optimizer to follow the paper. This release is not
backward compatible with 0.1.x.

### Changed
- `DevicePool` and `MinerPool` now take every quantity of Table I. Each device has an
  associated miner, and links are given as rates in bit/s.
- Forking (Eq. 10) depends on the transmission times between the selected miners, not only on
  how many there are.
- Verification (Eqs. 4–5) includes the queuing delay and the miner-to-miner communication energy.
- Block propagation (Eq. 7) and download (Eq. 8) follow the paper.
- `optimize` implements Algorithm 1 exactly: Phase 1 enumerates the minimum-A_fork miner
  sets, and Phase 2 is an exact branch-and-bound over devices with the objective of Eq. (11).

### Added
- `reproduce/`: the original simulation parameters and a script that reproduces Fig. 3 and
  the headline numbers of Sec. V.
- `round_cost`, `shannon_rate`.
- Tests that check each equation by hand and Algorithm 1 against exhaustive search.

### Removed
- The Flower strategy (`bcfl.flower`) and its examples, which used Flower's deprecated
  strategy API. Flower support is being proposed as a Flower baseline instead.
- `from_csv` / `from_json` loaders and the `csv`, `flower` and `all` extras.
