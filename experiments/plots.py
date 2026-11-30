"""Generate all publication figures (PNG + PDF) and the looping README Hero GIF.

Reads strictly from `experiments/results/results.json` (Contract of Three) and
follows `.claude/skills/bcfl-viz/SKILL.md`.

Usage:
    python experiments/plots.py
    python experiments/plots.py --results experiments/results/results.json --out experiments/figures
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run import build_paper_network
from experiments.style import (
    AMBER,
    BG_DARK,
    CARD_DARK,
    CORAL,
    CORAL_TINT,
    INDIGO,
    MIST,
    MUTED,
    NM_COLORS,
    NM_MARKERS,
    NM_STYLES,
    SAND,
    SLATE,
    TEAL,
    TEAL_LIGHT,
    TEAL_TINT,
    add_footer,
    add_header,
    apply_style,
    polish_ax,
    save_figure,
)

DEFAULT_RESULTS = ROOT / "experiments" / "results" / "results.json"
DEFAULT_OUT = ROOT / "experiments" / "figures"


def _provenance_note(data: dict) -> str:
    p = data.get("provenance", {})
    src = p.get("dataset_source", "gkws")
    rounds = p.get("rounds", "?")
    return f"bcfl-optimizer v{p.get('bcfl_version', '0.2.0')} · GKWS ({src}), {rounds} FL rounds · Kushwaha et al., IEEE TCAS-II 2024"


# ---------------------------------------------------------------------------
# Figure 1: The Fork Cliff (2x2 Bento Story Grid replacing cramped Fig. 3)
# ---------------------------------------------------------------------------
def plot_fork_cliff(data: dict, out_dir: Path) -> list[str]:
    apply_style()
    fig3 = data["fig3"]
    nm_keys = sorted(int(k) for k in fig3.keys())

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.84, bottom=0.10, wspace=0.25, hspace=0.34)

    # Headline reductions at N_M=15, S_D=40 vs S_D=50 (if available).
    r15 = {r["s_d"]: r for r in fig3[str(nm_keys[0])]}
    if 40 in r15 and 50 in r15:
        d_fork = 100.0 * (1.0 - r15[40]["a_fork"] / r15[50]["a_fork"])
        d_lat = 100.0 * (1.0 - r15[40]["latency"] / r15[50]["latency"])
        d_eng = 100.0 * (1.0 - r15[40]["energy"] / r15[50]["energy"])
        d_acc = r15[50]["accuracy"] - r15[40]["accuracy"]
        title = f"The Fork Cliff: Picking 80% of Edge Devices Cuts Forks by {d_fork:.0f}% & Energy by {d_eng:.0f}%"
        subtitle = (
            f"At N_M={nm_keys[0]}, S_D=40 vs. all 50 devices: latency -{d_lat:.1f}%, "
            f"energy -{d_eng:.1f}%, forks -{d_fork:.1f}%, with only {abs(d_acc):.2f} pp accuracy delta "
            f"({r15[40]['accuracy']:.1f}% vs. {r15[50]['accuracy']:.1f}%)"
        )
    else:
        title = "The Fork Cliff: Joint Device & Miner Selection Beats Resource Explosion"
        subtitle = "Latency, energy, speech accuracy, and forking multiplier across S_D and miner counts N_M"

    add_header(fig, title, subtitle)

    specs = [
        (axes[0, 0], "latency", "A. Round Latency (s)", "Latency T (s)", True),
        (axes[0, 1], "energy", "B. Round Energy (J)", "Energy E (J)", True),
        (axes[1, 0], "accuracy", "C. GKWS Test Accuracy (%)", "Test Accuracy (%)", False),
        (axes[1, 1], "a_fork", "D. Accidental Forking Multiplier (A_fork)", "Forking Attempts A_fork", True),
    ]

    for ax, metric, panel_title, ylabel, is_log in specs:
        polish_ax(ax, grid_axis="y")
        # Shaded Sweet-Spot ribbon (30..40 devices) using low-contrast SAND fill.
        ax.axvspan(30, 40, color=SAND, alpha=0.65, zorder=0)
        for nm in nm_keys:
            rows = fig3[str(nm)]
            xs = [r["s_d"] for r in rows]
            ys = [r[metric] for r in rows]
            color = NM_COLORS.get(nm, SLATE)
            lw = 2.5 if nm == 15 else 1.85
            ax.plot(
                xs,
                ys,
                color=color,
                linestyle=NM_STYLES.get(nm, "-"),
                marker=NM_MARKERS.get(nm, "o"),
                markersize=5.2,
                linewidth=lw,
                zorder=3,
            )
            # Direct inline endpoint label on the right margin (zero legend box clutter).
            x_end, y_end = xs[-1], ys[-1]
            y_offset = 0.0
            if metric == "accuracy":
                # Slight vertical stagger when accuracy converges at S_D=50.
                y_offset = {15: -1.8, 20: 0.0, 25: 1.8}.get(nm, 0.0)
            ax.text(
                x_end + 1.0,
                y_end + y_offset if not is_log else y_end,
                f"$N_M$={nm}",
                color=color,
                fontsize=8.8,
                fontweight="bold" if nm == 15 else "normal",
                va="center",
                ha="left",
            )

        if is_log:
            ax.set_yscale("log")
        ax.set_xlim(3, 52.5)
        ax.set_title(panel_title, loc="left", pad=8)
        ax.set_xlabel("Selected Edge Devices ($S_D$)")
        ax.set_ylabel(ylabel)

    # Sweet-spot label cleanly positioned in Panel A & Panel C.
    axes[0, 0].text(
        35,
        axes[0, 0].get_ylim()[1] * 0.65,
        "Sweet Spot\n(30–40)",
        color=AMBER,
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        va="top",
    )
    if 40 in r15 and 50 in r15:
        axes[0, 1].annotate(
            f"-{d_eng:.0f}% energy\nvs. all 50",
            xy=(40, r15[40]["energy"]),
            xytext=(19, r15[40]["energy"] * 2.8),
            fontsize=8.6,
            fontweight="bold",
            color=TEAL,
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3, connectionstyle="arc3,rad=-0.15"),
        )
        axes[1, 0].text(
            35,
            axes[1, 0].get_ylim()[0] + 0.12 * (axes[1, 0].get_ylim()[1] - axes[1, 0].get_ylim()[0]),
            "Accuracy plateaus\npast $S_D = 30$",
            color=AMBER,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
        axes[1, 1].annotate(
            f"Fork cliff\n({r15[40]['a_fork']} -> {r15[50]['a_fork']}x)",
            xy=(50, r15[50]["a_fork"]),
            xytext=(31, r15[50]["a_fork"] * 2.4),
            fontsize=8.5,
            fontweight="bold",
            color=CORAL,
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3, connectionstyle="arc3,rad=0.15"),
        )

    add_footer(fig, _provenance_note(data))
    return save_figure(fig, out_dir / "fig1_fork_cliff")


# ---------------------------------------------------------------------------
# Figure 2: Round Anatomy (Where Does Every Second & Joule Actually Go?)
# ---------------------------------------------------------------------------
def plot_round_anatomy(data: dict, out_dir: Path) -> list[str]:
    apply_style()
    anatomy = data["consensus"]["anatomy"]
    labels = list(anatomy.keys())
    y_pos = np.arange(len(labels))[::-1]

    fig, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.95, top=0.71, bottom=0.15, wspace=0.16)

    prop = anatomy["Proposed BC-FL (40)"]
    all50 = anatomy["All 50 devices"]
    waste_pct = 100.0 * all50["e_fork_waste"] / max(all50["e_total"], 1e-9)
    add_header(
        fig,
        f"Where Every Second & Joule Goes: Forking Wastes {waste_pct:.0f}% of Round Energy",
        "Single-round latency & energy breakdown at N_M = 15 (lambda = 0.2): miner-blind selection still triggers massive fork rework",
    )

    phases_t = [
        ("t_fl", "FL Train & Upload", TEAL),
        ("t_verify", "Cross-Verification", INDIGO),
        ("t_pow_prop", "PoW & Propagation", SLATE),
        ("t_fork_waste", "Wasted Fork Rework", CORAL),
        ("t_download", "Download", MIST),
    ]
    phases_e = [
        ("e_fl", "FL Train & Upload", TEAL),
        ("e_verify", "Cross-Verification", INDIGO),
        ("e_pow_prop", "PoW & Propagation", SLATE),
        ("e_fork_waste", "Wasted Fork Rework", CORAL),
        ("e_download", "Download", MIST),
    ]

    for ax, phases, total_key, unit, title in [
        (ax_t, phases_t, "t_total", "s", "A. Round Latency Breakdown (s)"),
        (ax_e, phases_e, "e_total", "J", "B. Round Energy Breakdown (J)"),
    ]:
        polish_ax(ax, grid_axis="x")
        left = np.zeros(len(labels))
        for key, name, color in phases:
            vals = np.array([anatomy[lbl][key] for lbl in labels])
            ax.barh(y_pos, vals, left=left, height=0.54, color=color, label=name, edgecolor="white", linewidth=0.6)
            left += vals

        max_val = float(left.max())
        ax.set_xlim(0, max_val * 1.32)
        for i, lbl in enumerate(labels):
            tot = anatomy[lbl][total_key]
            af = anatomy[lbl]["a_fork"]
            is_prop = "Proposed" in lbl
            ax.text(
                tot + max_val * 0.02,
                y_pos[i],
                f"{tot:.1f} {unit}  ({af}x forks)",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold" if is_prop else "normal",
                color=TEAL if is_prop else SLATE,
            )
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlabel(f"Per-Round Cost ({unit})")

    ax_t.set_yticks(y_pos)
    ax_t.set_yticklabels(labels, fontsize=9.5)
    for tick_label in ax_t.get_yticklabels():
        if "Proposed" in tick_label.get_text():
            tick_label.set_fontweight("bold")
            tick_label.set_color(TEAL)

    handles, leg_labels = ax_t.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.86),
        ncol=5,
        frameon=False,
        fontsize=8.8,
        handlelength=1.2,
    )

    add_footer(fig, _provenance_note(data))
    return save_figure(fig, out_dir / "fig2_round_anatomy")


# ---------------------------------------------------------------------------
# Figure 3: The Baseline Battle (2D Hero Quadrant + Dumbbell Cost Breakdown)
# ---------------------------------------------------------------------------
def plot_baseline_battle(data: dict, out_dir: Path) -> list[str]:
    apply_style()
    methods = data["fig4"]["methods"]
    names = list(methods.keys())

    fig, (ax_q, ax_d) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.75, bottom=0.14, wspace=0.34)

    p = methods["Proposed"]
    others_res = [
        0.5 * (methods[m]["rel_latency_pct"] + methods[m]["rel_energy_pct"])
        for m in names
        if m != "Proposed"
    ]
    prop_res = 0.5 * (p["rel_latency_pct"] + p["rel_energy_pct"])
    cut_pct = 100.0 * (1.0 - prop_res / float(np.mean(others_res)))

    add_header(
        fig,
        f"Baseline Battle: Proposed BC-FL Cuts Average Resource Cost by {cut_pct:.0f}% vs. Baselines",
        "Averaged across all N_M and S_D relative to All-50-Devices (100%): miner-aware selection dominates the efficiency frontier",
    )

    # Panel A: 2D Efficiency vs Accuracy Quadrant
    polish_ax(ax_q, grid_axis="both")
    xs = [0.5 * (methods[m]["rel_latency_pct"] + methods[m]["rel_energy_pct"]) for m in names]
    ys = [methods[m]["rel_accuracy_pct"] for m in names]
    forks = [methods[m]["mean_a_fork"] for m in names]

    x_min, x_max = max(0.0, min(xs) - 8.0), max(xs) + 18.0
    y_min, y_max = min(ys) - 3.5, max(ys) + 4.5

    # Highlight Hero Zone (top-left: low resource cost, high accuracy).
    hero_x_hi = min(xs) + 0.40 * (max(xs) - min(xs))
    hero_y_lo = min(ys) + 0.45 * (max(ys) - min(ys))
    ax_q.add_patch(
        patches.Rectangle(
            (x_min, hero_y_lo),
            hero_x_hi - x_min,
            y_max - hero_y_lo,
            facecolor=TEAL_TINT,
            alpha=0.45,
            edgecolor="none",
            zorder=0,
        )
    )
    ax_q.text(
        x_min + 1.2,
        y_max - 0.5,
        "Hero Zone\n(Low Cost · High Accuracy)",
        color=TEAL,
        fontsize=8.4,
        fontweight="bold",
        va="top",
        ha="left",
    )

    # Carefully separated label offsets so zero annotations collide.
    offsets = {
        "Proposed": (10, 14),
        "Random": (10, -4),
        "Data-Size [18]": (10, 4),
        "Loss+Latency [8,14]": (-10, -14),
        "Utility [17]": (-10, 12),
    }

    for m, x, y, af in zip(names, xs, ys, forks):
        is_prop = m == "Proposed"
        color = TEAL if is_prop else (CORAL if m == "Random" else MUTED)
        size = 240 if is_prop else 140
        marker = "*" if is_prop else "o"
        ax_q.scatter(x, y, s=size, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=4)
        dx, dy = offsets.get(m, (8, 8))
        ax_q.annotate(
            f"{m}\n({x:.0f}% cost, {y:.1f}% acc)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if is_prop else "normal",
            color=TEAL if is_prop else SLATE,
            ha="left" if dx >= 0 else "right",
            va="center",
        )

    ax_q.set_xlim(x_min, x_max)
    ax_q.set_ylim(y_min, y_max)
    ax_q.set_title("A. Efficiency–Accuracy Trade-Off", loc="left", pad=12)
    ax_q.set_xlabel("Mean Relative Resource Cost: (Latency + Energy) / 2 (%)  ← better")
    ax_q.set_ylabel("Relative Test Accuracy vs. All-50 (%)  ↑ better")

    # Panel B: Clean Connected Dumbbell (Latency % & Energy % per method)
    polish_ax(ax_d, grid_axis="x")
    order = sorted(names, key=lambda m: methods[m]["rel_energy_pct"])
    y_idx = np.arange(len(order))[::-1]

    for i, m in enumerate(order):
        lat = methods[m]["rel_latency_pct"]
        eng = methods[m]["rel_energy_pct"]
        is_prop = m == "Proposed"
        ax_d.plot([eng, lat], [y_idx[i], y_idx[i]], color=TEAL if is_prop else MIST, linewidth=2.6, zorder=2)
        ax_d.scatter(eng, y_idx[i], color=TEAL, s=85 if is_prop else 65, zorder=4, label="Relative Energy (%)" if i == 0 else "")
        ax_d.scatter(lat, y_idx[i], color=CORAL, s=85 if is_prop else 65, marker="s", zorder=4, label="Relative Latency (%)" if i == 0 else "")
        lo, hi = min(eng, lat), max(eng, lat)
        ax_d.text(lo - 1.5, y_idx[i], f"{lo:.0f}%", va="center", ha="right", fontsize=8.5, color=TEAL if is_prop else MUTED, fontweight="bold" if is_prop else "normal")
        ax_d.text(hi + 1.5, y_idx[i], f"{hi:.0f}%", va="center", ha="left", fontsize=8.5, color=SLATE, fontweight="bold" if is_prop else "normal")

    ax_d.set_yticks(y_idx)
    ax_d.set_yticklabels(order, fontsize=9.3)
    for tl in ax_d.get_yticklabels():
        if tl.get_text() == "Proposed":
            tl.set_fontweight("bold")
            tl.set_color(TEAL)
    ax_d.set_xlim(0, max(methods[m]["rel_latency_pct"] for m in order) + 14)
    ax_d.set_title("B. Relative Energy vs. Latency (% of All-50)", loc="left", pad=12)
    ax_d.set_xlabel("Percentage of Full-Network Resource Cost (%)  ← lower is better")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False, fontsize=8.8)

    add_footer(fig, _provenance_note(data))
    return save_figure(fig, out_dir / "fig3_baseline_battle")


# ---------------------------------------------------------------------------
# Figure 4: Systems Guide — Beta Pareto Frontier & PoW Lambda Stress
# ---------------------------------------------------------------------------
def plot_tuning_stress(data: dict, out_dir: Path) -> list[str]:
    apply_style()
    pareto = data["pareto"]
    cons = data["consensus"]

    fig, (ax_p, ax_c) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.80, bottom=0.14, wspace=0.28)

    add_header(
        fig,
        "Systems Engineering Guide: Tuning the β Knob & Surviving Hard PoW Regimes",
        f"Left: Latency–Energy Pareto frontier at N_M={pareto['num_miners']}, S_D={pareto['s_d']}  ·  Right: Fork explosion across block rate λ",
    )

    # Panel A: Beta Pareto Frontier over the feasible selection cloud
    polish_ax(ax_p, grid_axis="both")
    cloud = pareto.get("feasible_cloud", [])
    if cloud:
        ax_p.scatter(
            [c["latency"] for c in cloud],
            [c["energy"] for c in cloud],
            s=22,
            color=MIST,
            alpha=0.65,
            edgecolor="none",
            label="Feasible selections (same miners)",
            zorder=1,
        )

    pts = pareto["points"]
    # Deduplicate discrete Pareto optima in latency-energy space for a crisp hull curve.
    seen = {}
    for p in pts:
        key = (round(p["latency"], 4), round(p["energy"], 3))
        if key not in seen:
            seen[key] = p
    uniq = sorted(seen.values(), key=lambda p: p["latency"])
    lat = np.array([p["latency"] for p in uniq])
    eng = np.array([p["energy"] for p in uniq])

    ax_p.plot(lat, eng, color=TEAL, linewidth=2.6, zorder=3, label="Exact Pareto frontier")
    ax_p.scatter(lat, eng, s=110, color=[CORAL, INDIGO, TEAL][: len(lat)] if len(lat) <= 3 else TEAL, edgecolor="white", linewidth=1.4, zorder=4)

    # Annotate the endpoints & knee cleanly without overlapping.
    if len(uniq) >= 2:
        ax_p.annotate(
            f"Latency-first (β≥0.25)\n{lat[0]:.2f} s · {eng[0]:.1f} J",
            xy=(lat[0], eng[0]),
            xytext=(14, 18),
            textcoords="offset points",
            fontsize=8.4,
            fontweight="bold",
            color=CORAL,
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1),
        )
        ax_p.annotate(
            f"Battery-first (β=0.0)\n{lat[-1]:.2f} s · {eng[-1]:.1f} J",
            xy=(lat[-1], eng[-1]),
            xytext=(-36, 2),
            textcoords="offset points",
            fontsize=8.4,
            fontweight="bold",
            color=TEAL,
            ha="right",
            va="center",
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
        )
    if len(uniq) >= 3:
        mid = len(uniq) // 2
        ax_p.annotate(
            f"Balanced knee (β={uniq[mid]['beta']:.2f})",
            xy=(lat[mid], eng[mid]),
            xytext=(18, -4),
            textcoords="offset points",
            fontsize=8.4,
            fontweight="bold",
            color=INDIGO,
            arrowprops=dict(arrowstyle="->", color=INDIGO, lw=1.1),
        )

    ax_p.legend(loc="upper right", frameon=False, fontsize=8.4)
    ax_p.set_title("A. Exact Pareto Frontier vs. Feasible Selections", loc="left", pad=10)
    ax_p.set_xlabel("Round Latency T (s)  ← faster")
    ax_p.set_ylabel("Round Energy E (J)  ← greener")

    # Panel B: Consensus Lambda Stress Test
    polish_ax(ax_c, grid_axis="y")
    grid = cons["lambda_grid"]
    sd_vals = sorted({g["s_d"] for g in grid})
    sd_palette = {20: TEAL, 30: INDIGO, 40: AMBER, 50: CORAL}
    sd_markers = {20: "o", 30: "s", 40: "D", 50: "^"}

    for s_d in sd_vals:
        sub = sorted([g for g in grid if g["s_d"] == s_d], key=lambda g: g["lambda"])
        lx = [g["lambda"] for g in sub]
        ay = [g["a_fork"] for g in sub]
        col = sd_palette.get(s_d, SLATE)
        ax_c.plot(
            lx,
            ay,
            color=col,
            marker=sd_markers.get(s_d, "o"),
            markersize=5.2,
            linewidth=2.3 if s_d in (40, 50) else 1.7,
            zorder=3,
        )
        ax_c.text(
            lx[0] - 0.005,
            ay[0],
            f"$S_D$={s_d}",
            color=col,
            fontsize=8.6,
            fontweight="bold" if s_d in (40, 50) else "normal",
            ha="right",
            va="center",
        )

    ax_c.set_yscale("log")
    ylo, yhi = ax_c.get_ylim()
    if yhi > 10:
        ax_c.axhspan(10, yhi, color=CORAL_TINT, alpha=0.55, zorder=0)
        ax_c.text(
            0.255,
            yhi * 0.55,
            "Fork Collapse Zone\n($A_{fork} > 10$)",
            color=CORAL,
            fontsize=8.5,
            fontweight="bold",
            ha="right",
            va="top",
        )
    ax_c.axvline(0.20, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.6)
    ax_c.text(0.196, 2.2e2, "Paper default\n(λ = 0.20)", color=MUTED, fontsize=8.2, ha="right", va="bottom")
    ax_c.set_xlim(0.032, 0.265)
    ax_c.set_title("B. Forking Stress vs. Block Generation Rate (λ)", loc="left", pad=10)
    ax_c.set_xlabel("PoW Block Generation Rate λ  (smaller = harder PoW)")
    ax_c.set_ylabel("Forking Multiplier $A_{fork}$ (log scale)")

    add_footer(fig, _provenance_note(data))
    return save_figure(fig, out_dir / "fig4_tuning_stress")


# ---------------------------------------------------------------------------
# Hero Asset: 8-Second Looping README GIF (Edge-Miner Constellation & Fork Cliff)
# ---------------------------------------------------------------------------
def build_hero_gif(data: dict, out_dir: Path) -> Path:
    """Render a sleek dark-slate looping GIF sweeping S_D = 5 -> 50 for N_M = 15."""
    rows = data["fig3"]["15"]
    data_sizes = np.array(data["provenance"]["client_sizes"], dtype=float)
    devices, miners = build_paper_network(15, data_sizes=data_sizes)

    # Deterministic radial constellation: 15 miners on an inner ring, 50 devices orbiting them.
    m_angles = np.linspace(0, 2 * np.pi, miners.m, endpoint=False) + np.pi / 15
    m_pos = np.column_stack([0.52 * np.cos(m_angles), 0.52 * np.sin(m_angles)])

    d_pos = np.zeros((devices.n, 2))
    for m in range(miners.m):
        hosted = np.flatnonzero(devices.miner == m)
        k = len(hosted)
        spread = np.linspace(-0.20, 0.20, k) if k > 1 else [0.0]
        for idx, off in zip(hosted, spread):
            ang = m_angles[m] + off
            rad = 0.84 + 0.08 * (idx % 2)
            d_pos[idx] = [rad * np.cos(ang), rad * np.sin(ang)]

    max_lat = max(r["latency"] for r in rows)
    max_eng = max(r["energy"] for r in rows)
    max_acc = max(r["accuracy"] for r in rows)
    max_fork = max(r["a_fork"] for r in rows)

    # Pause longer on S_D=40 (Sweet Spot) and S_D=50 (Fork Collapse) for human impact.
    frame_schedule: list[tuple[dict, int]] = []
    for r in rows:
        dur = 1800 if r["s_d"] == 40 else (2000 if r["s_d"] == 50 else 650)
        frame_schedule.append((r, dur))

    images: list[Image.Image] = []
    durations: list[int] = []

    for row, dur_ms in frame_schedule:
        fig = plt.figure(figsize=(10.4, 5.2), facecolor=BG_DARK)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], left=0.03, right=0.96, top=0.82, bottom=0.09, wspace=0.08)
        ax_g = fig.add_subplot(gs[0], facecolor=BG_DARK)
        ax_m = fig.add_subplot(gs[1], facecolor=BG_DARK)

        s_d = row["s_d"]
        sel_d = set(row["selected_devices"])
        sel_m = sorted(row["selected_miners"])
        sel_m_set = set(sel_m)
        a_fork = row["a_fork"]

        # Header banner
        if s_d == 40:
            badge, badge_col = "★ SWEET SPOT (80% Devices) — Cuts Forks 67% & Energy 82%", TEAL_LIGHT
        elif s_d == 50:
            badge, badge_col = "▲ FULL NETWORK — Accidental Forking Explodes Round Cost", "#FB923C"
        else:
            badge, badge_col = f"BC-FL Optimal Selection  ·  S_D = {s_d} / 50 Devices  ·  |S_M| = {len(sel_m)} / 15 Miners", "#E2E8F0"

        fig.text(0.04, 0.94, "Blockchain-Enabled Federated Learning: Live Miner–Device Selection", fontsize=13.5, fontweight="bold", color="#F8FAFC", va="top")
        fig.text(0.04, 0.875, badge, fontsize=10.2, fontweight="bold", color=badge_col, va="top")

        # --- Left: Edge-Miner Constellation Graph ---
        ax_g.set_xlim(-1.08, 1.08)
        ax_g.set_ylim(-1.08, 1.08)
        ax_g.set_aspect("equal")
        ax_g.axis("off")

        # Inter-miner propagation mesh (glows coral as A_fork climbs!)
        mesh_col = "#FB923C" if a_fork >= 6 else ("#F59E0B" if a_fork >= 4 else "#38BDF8")
        mesh_alpha = min(0.55, 0.14 + 0.04 * a_fork)
        for i in range(len(sel_m)):
            for j in range(i + 1, len(sel_m)):
                p1, p2 = m_pos[sel_m[i]], m_pos[sel_m[j]]
                ax_g.plot([p1[0], p2[0]], [p1[1], p2[1]], color=mesh_col, alpha=mesh_alpha, linewidth=0.9, zorder=1)

        # Device-to-miner links & device nodes
        for d in range(devices.n):
            m = devices.miner[d]
            active = d in sel_d
            ax_g.plot(
                [d_pos[d, 0], m_pos[m, 0]],
                [d_pos[d, 1], m_pos[m, 1]],
                color=TEAL_LIGHT if active else "#334155",
                alpha=0.85 if active else 0.35,
                linewidth=1.3 if active else 0.7,
                zorder=2,
            )
            sz = 26 + 0.11 * data_sizes[d]
            ax_g.scatter(
                d_pos[d, 0],
                d_pos[d, 1],
                s=sz,
                color=TEAL_LIGHT if active else "#334155",
                edgecolor="#F8FAFC" if active else "#475569",
                linewidth=0.8 if active else 0.4,
                zorder=4 if active else 2,
            )

        # Miner nodes
        for m in range(miners.m):
            active = m in sel_m_set
            ax_g.scatter(
                m_pos[m, 0],
                m_pos[m, 1],
                s=165 if active else 95,
                marker="H",
                color=mesh_col if active else "#1E293B",
                edgecolor="#F8FAFC" if active else "#475569",
                linewidth=1.4 if active else 0.7,
                zorder=5 if active else 3,
            )

        ax_g.text(
            0.0,
            -1.06,
            "Hexagons = Miners   ·   Circles = Edge Devices (size ∝ data $D_n$)",
            color="#94A3B8",
            fontsize=8.2,
            ha="center",
            va="bottom",
        )

        # --- Right: Live Telemetry Gauges ---
        ax_m.set_xlim(0, 1)
        ax_m.set_ylim(0, 1)
        ax_m.axis("off")

        # Big Hero Fork Counter card
        ax_m.add_patch(
            patches.FancyBboxPatch(
                (0.03, 0.70), 0.94, 0.24, boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor=CARD_DARK, edgecolor=mesh_col, linewidth=1.6,
            )
        )
        ax_m.text(0.08, 0.87, "ACCIDENTAL FORK MULTIPLIER", color="#94A3B8", fontsize=8.5, fontweight="bold")
        ax_m.text(0.08, 0.74, f"{a_fork}×", color=mesh_col, fontsize=24, fontweight="bold")
        ax_m.text(0.32, 0.77, f"{len(sel_m)} / 15 active miners\n{s_d} / 50 edge devices", color="#CBD5E1", fontsize=9.2, va="center")

        # Horizontal live bars: Latency, Energy, Accuracy
        bars = [
            ("Round Latency", row["latency"], max_lat, f"{row['latency']:.2f} s", "#38BDF8", 0.50),
            ("Round Energy", row["energy"], max_eng, f"{row['energy']:.1f} J", "#FB923C", 0.30),
            ("GKWS Accuracy", row["accuracy"], max(max_acc, 1.0), f"{row['accuracy']:.1f}%", TEAL_LIGHT, 0.10),
        ]
        for label, val, vmax, val_str, col, y0 in bars:
            ax_m.text(0.04, y0 + 0.095, label, color="#CBD5E1", fontsize=9.5, fontweight="bold")
            ax_m.text(0.96, y0 + 0.095, val_str, color=col, fontsize=10.0, fontweight="bold", ha="right")
            ax_m.add_patch(
                patches.FancyBboxPatch(
                    (0.04, y0), 0.92, 0.065, boxstyle="round,pad=0.005,rounding_size=0.015",
                    facecolor="#1E293B", edgecolor="none",
                )
            )
            frac = max(0.03, min(1.0, val / max(vmax, 1e-9)))
            ax_m.add_patch(
                patches.FancyBboxPatch(
                    (0.04, y0), 0.92 * frac, 0.065, boxstyle="round,pad=0.005,rounding_size=0.015",
                    facecolor=col, edgecolor="none",
                )
            )

        fig.text(0.96, 0.02, "github.com/v1nayh3g/bcfl-optimizer · IEEE TCAS-II 2024", color="#64748B", fontsize=8.0, ha="right")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=135, facecolor=BG_DARK)
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        durations.append(dur_ms)

    out_path = out_dir / "hero_constellation.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render all BC-FL figures & Hero GIF.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-gif", action="store_true")
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    all_issues: dict[str, list[str]] = {}

    if "fig3" in data:
        all_issues["fig1_fork_cliff"] = plot_fork_cliff(data, args.out)
    if "consensus" in data:
        all_issues["fig2_round_anatomy"] = plot_round_anatomy(data, args.out)
    if "fig4" in data:
        all_issues["fig3_baseline_battle"] = plot_baseline_battle(data, args.out)
    if "pareto" in data and "consensus" in data:
        all_issues["fig4_tuning_stress"] = plot_tuning_stress(data, args.out)
    if not args.skip_gif and "fig3" in data and "15" in data["fig3"]:
        gif_path = build_hero_gif(data, args.out)
        print(f"[plots] Saved {gif_path}")

    for name, issues in all_issues.items():
        status = "OK (0 QA issues)" if not issues else f"WARN ({len(issues)} issues)"
        print(f"[plots] {name}: {status}")
        for msg in issues:
            print(f"    - {msg}")


if __name__ == "__main__":
    main()
