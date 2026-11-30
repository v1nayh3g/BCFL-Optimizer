# Contributing to `bcfl-optimizer`

Contributions, bug reports, new baselines, and federated-training integrations are welcome!

## Principles
- **Keep `bcfl/` featherweight:** The core library must stay NumPy-only. Heavy ML, plotting, or UI dependencies belong strictly in optional extras (`pyproject.toml`).
- **Keep `experiments/` readable:** No framework sprawl or hidden config magic—every script should be understandable top-to-bottom in a few minutes.
- **Keep results honest:** Never alter fixed splits in `experiments/data.py` mid-comparison, always start every strategy from identical initial weights, and report full provenance.
- **Follow the visual identity:** Any new figures should follow [`.claude/skills/bcfl-viz/SKILL.md`](.claude/skills/bcfl-viz/SKILL.md) and pass `experiments/style.py:check_figure(fig)` with zero warnings.

## Before Opening a Pull Request
```bash
pip install -e ".[experiments,test]"
python -m pytest -v
python experiments/run.py --exp all --fast
```

See [`AGENTS.md`](AGENTS.md) for the complete repository invariants.
