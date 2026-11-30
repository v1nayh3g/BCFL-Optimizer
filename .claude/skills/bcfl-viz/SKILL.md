---
name: bcfl-viz
description: Visual identity, Tufte layout rules, colorblind-safe palette, and automated QA checks for all BC-FL figures, animations, and interactive plots.
---

# BC-FL Visualization Standard

Every chart in this repository must connect with a human in **under 5 seconds** while meeting publication standards (IEEE / Nature-grade clarity).

## 1. Unified Palette (Colorblind-Safe, High-Contrast)
Never use default Matplotlib or Plotly colors. Always import constants from `experiments/style.py`:

| Token | Hex | Role |
|---|---|---|
| `TEAL` | `#0D9488` | **Proposed (`bcfl.optimize`)** — primary hero series |
| `CORAL` | `#EA580C` | **Forking risk / collapse / high-$N_M$ stress** |
| `INDIGO` | `#4F46E5` | **Secondary series ($N_M = 20$) / PoW computation** |
| `SLATE` | `#1E293B` | **Primary text, titles, structure, baselines emphasis** |
| `MUTED` | `#64748B` | **Secondary text, subtitles, baseline markers** |
| `MIST` | `#CBD5E1` | **Dropped devices, inactive links, subtle structural lines** |
| `SAND` | `#FEF3C7` | **Sweet-spot shaded bands ONLY** *(low contrast: never use for thin lines, markers, or text)* |
| `CORAL_TINT` | `#FFEDD5` | **Danger-zone shaded bands ONLY** *(never for lines/text)* |

## 2. Tufte & Storytelling Layout Rules
- **Despine:** Always remove top and right spines (`spines['top'].set_visible(False)`, `spines['right'].set_visible(False)`). Soften remaining spines to `#94A3B8` (`0.8pt`).
- **Gridlines:** Horizontal faint gridlines only (`alpha=0.12`, `linewidth=0.7`, `color='#64748B'`). Never draw vertical gridlines on standard charts.
- **Direct labeling:** Label curves and key points directly inline wherever possible instead of forcing eyes to bounce to a legend box. If a legend is required, place it horizontally above the axes with `frameon=False`.
- **Redundant encoding:** Differentiate multi-series curves by **both** color and marker/linestyle so figures remain clear in grayscale print.
- **Insight-first titles:** Use a bold takeaway title (e.g., *"The Fork Cliff: Dropping the Last 20% of Devices Cuts Forks by 67%"*) paired with a muted subtitle stating exact conditions ($N_D=50$, GKWS 8-keyword CNN, $\beta=0.5$).
- **Physical units & honest axes:** Always display explicit units (`s`, `J`, `%`, `rounds`), never distort scales to exaggerate gains, and document exact data provenance in a quiet footer note.

## 3. Export & Automated Visual QA
- Export every publication figure as **both** crisp raster (`300 DPI PNG`, `facecolor="white"`) and **vector** (`PDF`).
- Run `style.check_figure(fig)` before saving to flag clipped or colliding text bounding boxes.
- Visually inspect every generated `.png` image after rendering to verify balance, whitespace, and legibility.
