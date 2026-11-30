# Agent & Contributor Guide (`bcfl-optimizer`)

This repository is the reference implementation and reproducible benchmark suite for:
> Kushwaha et al., *"Energy-Efficient and Latency-Aware Blockchain-Enabled Federated Learning for Edge Networks,"* IEEE TCAS-II, 2024.

## Architecture (Contract of Three)
- `bcfl/` — **Core optimizer library (NumPy-only).** Never add PyTorch, plotting, or UI dependencies here. Every formula corresponds directly to Eqs. (2)–(11) and Algorithm 1 of the paper.
- `experiments/data.py` — **Immutable data & partition judge.** Downloads Google Speech Commands (8 keywords), computes spectrograms, and builds deterministic non-uniform 50-device splits. Do not alter splits mid-benchmark.
- `experiments/run.py` — **Single experiment entry point.** Writes one flat, self-contained `experiments/results/results.json` with hardware, seed, and version provenance. `experiments/plots.py` reads only from that JSON.

## Non-Negotiable Guardrails
1. **Zero bloat:** No Hydra configs, no heavy FL orchestration frameworks, no unnecessary abstractions. Every file in `experiments/` must remain readable top-to-bottom in under 5 minutes.
2. **Determinism & fair comparisons:** Fix `seed` everywhere (`random`, `numpy`, `torch`). Every device-selection strategy and $(N_M, S_D)$ run must start from the exact same initial weights (`init_weights.pt`) and evaluate on the exact same held-out test split (zero leakage).
3. **Honest reporting:** Never hide or massage deltas against the original paper simulation (e.g., Eqs. 4–5 verification queuing delay is modeled faithfully here, unlike the original script).
4. **Artifact hygiene:** Never commit raw audio tarballs, `.wav` files, `.npz` caches, or large `.pt` checkpoints. Only commit lightweight `results.json` and curated figures.
5. **Visual standards:** Any figure or GIF must follow `.claude/skills/bcfl-viz/SKILL.md` and pass `style.check_figure(fig)` with zero clipped or overlapping labels.

## Required Verification Before Finishing Any Change
```bash
python -m pytest -v
python experiments/run.py --exp all --fast
```
Never launch a full GPU sweep until `--fast` passes cleanly.
