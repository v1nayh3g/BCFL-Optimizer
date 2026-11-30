"""Unified Tufte-inspired visual identity and automated QA linter for BC-FL figures.

Implements the rules defined in `.claude/skills/bcfl-viz/SKILL.md`:
- Colorblind-safe, high-contrast palette (low-contrast tints for fills only)
- Despined axes with faint horizontal-only gridlines
- Insight-first narrative headers and quiet provenance footers
- Automated text-clipping and label-collision linter (`check_figure`)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- Colorblind-Safe Palette (never use default Matplotlib colors) ---
TEAL = "#0D9488"         # Hero series: Proposed BC-FL / N_M = 15
TEAL_LIGHT = "#14B8A6"   # Dark-mode hero accent
TEAL_TINT = "#CCFBF1"    # Soft fill ONLY (never thin lines or text)
INDIGO = "#4F46E5"       # Secondary series (N_M = 20) / Cross-verification
CORAL = "#EA580C"        # Forking risk / N_M = 25 stress / fork waste
CORAL_TINT = "#FFEDD5"   # Danger-zone fill ONLY
AMBER = "#D97706"        # Accent / PoW warning
SAND = "#FEF3C7"         # Sweet-spot shaded band ONLY
SLATE = "#1E293B"        # Primary titles, labels, emphasis
MUTED = "#64748B"        # Subtitles, secondary text, baselines
MIST = "#CBD5E1"         # Inactive nodes, subtle dividers
SPINE = "#94A3B8"        # Soft axis spines
BG_DARK = "#0F172A"      # Dark card canvas for Hero GIF
CARD_DARK = "#1E293B"

NM_COLORS = {15: TEAL, 20: INDIGO, 25: CORAL}
NM_MARKERS = {15: "o", 20: "s", 25: "^"}
NM_STYLES = {15: "-", 20: "--", 25: ":"}


def apply_style() -> None:
    """Apply repository-wide Tufte publication typography and defaults."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": SLATE,
            "axes.labelsize": 10,
            "axes.labelcolor": SLATE,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def polish_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Despine an axis and apply whisper-quiet gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=MUTED, alpha=0.13, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def add_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    """Place an insight-first bold title and muted condition subtitle cleanly at top."""
    fig.text(
        0.04,
        0.965,
        title,
        fontsize=14.5,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.922,
        subtitle,
        fontsize=10.0,
        color=MUTED,
        ha="left",
        va="top",
    )


def add_footer(fig: plt.Figure, note: str) -> None:
    """Quiet bottom provenance note (Tufte / Atlassian style)."""
    fig.text(
        0.97,
        0.014,
        note,
        fontsize=8.2,
        color=MUTED,
        ha="right",
        va="bottom",
        style="italic",
    )


def check_figure(fig: plt.Figure) -> list[str]:
    """Programmatically flag clipped or colliding text elements before saving."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    warnings: list[str] = []

    tick_texts = set()
    for ax in fig.axes:
        tick_texts.update(ax.get_xticklabels(which="both"))
        tick_texts.update(ax.get_yticklabels(which="both"))

    text_boxes = []
    for text in fig.findobj(mpl.text.Text):
        if text in tick_texts or not text.get_visible() or not text.get_text().strip():
            continue
        bb = text.get_window_extent(renderer=renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        # Ignore tick labels (checked by Matplotlib layout) and check annotations/titles.
        if bb.x0 < fig_bbox.x0 - 2 or bb.x1 > fig_bbox.x1 + 2 or bb.y0 < fig_bbox.y0 - 2 or bb.y1 > fig_bbox.y1 + 2:
            warnings.append(f"CLIPPED text: {text.get_text()!r}")
        if text.get_fontsize() >= 8.5 and len(text.get_text().strip()) > 3:
            text_boxes.append((text.get_text().strip()[:32], bb))

    for i in range(len(text_boxes)):
        t1, b1 = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            t2, b2 = text_boxes[j]
            if b1.overlaps(b2):
                # Compute intersection area ratio to ignore harmless 1px grazing.
                ix = max(0.0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0))
                iy = max(0.0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
                area = ix * iy
                min_area = min(b1.width * b1.height, b2.width * b2.height)
                if min_area > 0 and area / min_area > 0.15:
                    warnings.append(f"OVERLAP ({100*area/min_area:.0f}%): {t1!r} <-> {t2!r}")
    return warnings


def save_figure(fig: plt.Figure, out_stem: Path) -> list[str]:
    """Run visual QA checks and export crisp 300 DPI PNG + vector PDF."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    issues = check_figure(fig)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    plt.close(fig)
    return issues
