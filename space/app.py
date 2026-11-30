"""Interactive Hugging Face Space for bcfl-optimizer (Gradio + Plotly).

Run locally:
    pip install "bcfl-optimizer[space]"
    python space/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bcfl import DevicePool, MinerPool, optimize, round_cost, shannon_rate
from bcfl.optimizer import _miner_set_cost, _verification_time

LOCAL_PARAMS = Path(__file__).resolve().parent / "parameters.json"
PARAMS_PATH = LOCAL_PARAMS if LOCAL_PARAMS.exists() else ROOT / "reproduce" / "parameters.json"

TEAL = "#0D9488"
CORAL = "#EA580C"
INDIGO = "#4F46E5"
SLATE = "#1E293B"
MUTED = "#64748B"
MIST = "#CBD5E1"


def load_network(num_miners: int, mining_rate: float) -> tuple[DevicePool, MinerPool]:
    if PARAMS_PATH.exists():
        p = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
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
            mining_rate=mining_rate,
            block_power=p["P_bg"],
        )
        return devices, miners
    return (
        DevicePool.random(50, num_miners=num_miners, seed=42),
        MinerPool.random(num_miners, seed=42, mining_rate=mining_rate),
    )


def decompose(devices: DevicePool, miners: MinerPool, sel_d: np.ndarray, sel_m: np.ndarray) -> dict:
    chain = _miner_set_cost(devices, miners, sel_m)
    t_comp, e_comp = devices.computation_cost()
    t_up, e_up = devices.upload_cost()
    t_dn, e_dn = devices.download_cost(miners.block_bits)
    t_ver = _verification_time(devices, miners, sel_d, sel_m)

    t_fl = float((t_comp + t_up)[sel_d].max())
    t_v = float(t_ver.max())
    t_c = float(chain.t_chain)
    t_waste = float((chain.a_fork - 1) * (t_fl + t_v + t_c))
    t_d = float(t_dn[sel_d].max())

    e_fl = float((e_comp + e_up)[sel_d].sum())
    e_v = float(len(sel_d) * (miners.verify_power[sel_m] * miners.verify_time[sel_m]).sum() + chain.comm_energy[sel_d].sum())
    e_c = float(chain.e_chain)
    e_waste = float((chain.a_fork - 1) * (e_fl + e_v + e_c))
    e_d = float(e_dn[sel_d].sum())
    return {
        "a_fork": chain.a_fork,
        "t": [t_fl, t_v, t_c, t_waste, t_d],
        "e": [e_fl, e_v, e_c, e_waste, e_d],
    }


def make_constellation_fig(devices: DevicePool, miners: MinerPool, sel_d: np.ndarray, sel_m: np.ndarray, a_fork: int) -> go.Figure:
    sel_d_set = set(int(i) for i in sel_d)
    sel_m_list = sorted(int(i) for i in sel_m)
    sel_m_set = set(sel_m_list)

    m_angles = np.linspace(0, 2 * np.pi, miners.m, endpoint=False) + np.pi / miners.m
    m_pos = np.column_stack([0.52 * np.cos(m_angles), 0.52 * np.sin(m_angles)])
    d_pos = np.zeros((devices.n, 2))
    for m in range(miners.m):
        hosted = np.flatnonzero(devices.miner == m)
        spread = np.linspace(-0.20, 0.20, len(hosted)) if len(hosted) > 1 else [0.0]
        for idx, off in zip(hosted, spread):
            ang = m_angles[m] + off
            rad = 0.84 + 0.08 * (idx % 2)
            d_pos[idx] = [rad * np.cos(ang), rad * np.sin(ang)]

    mesh_col = CORAL if a_fork >= 6 else ("#D97706" if a_fork >= 4 else TEAL)
    fig = go.Figure()

    # Inter-miner propagation mesh
    mx, my = [], []
    for i in range(len(sel_m_list)):
        for j in range(i + 1, len(sel_m_list)):
            p1, p2 = m_pos[sel_m_list[i]], m_pos[sel_m_list[j]]
            mx += [p1[0], p2[0], None]
            my += [p1[1], p2[1], None]
    fig.add_trace(go.Scatter(x=mx, y=my, mode="lines", line=dict(color=mesh_col, width=1), opacity=0.35, hoverinfo="skip", showlegend=False))

    # Device-miner links
    for active, col, w, op in [(False, MIST, 0.8, 0.45), (True, TEAL, 1.4, 0.75)]:
        lx, ly = [], []
        for d in range(devices.n):
            if (d in sel_d_set) == active:
                m = devices.miner[d]
                lx += [d_pos[d, 0], m_pos[m, 0], None]
                ly += [d_pos[d, 1], m_pos[m, 1], None]
        fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=col, width=w), opacity=op, hoverinfo="skip", showlegend=False))

    # Edge device nodes
    for active, name, col in [(True, "Selected Devices", TEAL), (False, "Dropped Devices", MIST)]:
        idxs = [d for d in range(devices.n) if (d in sel_d_set) == active]
        fig.add_trace(
            go.Scatter(
                x=d_pos[idxs, 0],
                y=d_pos[idxs, 1],
                mode="markers",
                name=name,
                marker=dict(size=[8 + 0.06 * devices.data_size[d] for d in idxs], color=col, line=dict(color="white", width=1)),
                text=[
                    f"Device #{d}<br>Miner: {devices.miner[d]}<br>Samples D_n: {int(devices.data_size[d])}<br>CPU: {devices.cpu_freq[d]/1e9:.2f} GHz"
                    for d in idxs
                ],
                hoverinfo="text",
            )
        )

    # Miner nodes
    for active, name, col in [(True, "Active Miners", mesh_col), (False, "Idle Miners", "#94A3B8")]:
        idxs = [m for m in range(miners.m) if (m in sel_m_set) == active]
        fig.add_trace(
            go.Scatter(
                x=m_pos[idxs, 0],
                y=m_pos[idxs, 1],
                mode="markers",
                name=name,
                marker=dict(symbol="hexagon", size=16 if active else 11, color=col, line=dict(color="white", width=1.4)),
                text=[
                    f"Miner #{m}<br>Verify τ: {miners.verify_time[m]*1e3:.2f} ms<br>Hosted devices: {int((devices.miner == m).sum())}"
                    for m in idxs
                ],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=dict(text="Edge–Miner Constellation (Hover Any Node)", font=dict(size=14, color=SLATE)),
        xaxis=dict(visible=False, range=[-1.1, 1.1]),
        yaxis=dict(visible=False, range=[-1.1, 1.1], scaleanchor="x"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="center", x=0.5),
        height=430,
    )
    return fig


def make_anatomy_fig(prop_dec: dict, all_dec: dict, s_d: int) -> go.Figure:
    phases = ["FL Train & Upload", "Cross-Verification", "PoW & Prop", "Wasted Fork Rework", "Download"]
    colors = [TEAL, INDIGO, SLATE, CORAL, MIST]
    categories = [f"Proposed ({s_d})", "All 50 Devices"]

    fig = go.Figure()
    for i, (name, col) in enumerate(zip(phases, colors)):
        fig.add_trace(
            go.Bar(
                y=categories,
                x=[prop_dec["e"][i], all_dec["e"][i]],
                name=name,
                orientation="h",
                marker_color=col,
            )
        )
    fig.update_layout(
        barmode="stack",
        title=dict(text="Round Energy Anatomy (J) — Watch Fork Waste Collapse", font=dict(size=14, color=SLATE)),
        xaxis=dict(title="Energy per Round (J)", showgrid=True, gridcolor="rgba(100,116,139,0.12)"),
        yaxis=dict(showgrid=False),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=110, r=20, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=260,
    )
    return fig


def simulate(num_miners: int, s_d: int, beta: float, mining_rate: float):
    devices, miners = load_network(int(num_miners), float(mining_rate))
    res = optimize(devices, miners, s_d=int(s_d), beta=float(beta))
    all_d, all_m = np.arange(devices.n), np.arange(miners.m)
    t_all, e_all = round_cost(devices, miners, all_d, all_m)
    prop_dec = decompose(devices, miners, res.selected_devices, res.selected_miners)
    all_dec = decompose(devices, miners, all_d, all_m)

    d_lat = 100.0 * (1.0 - res.latency / t_all)
    d_eng = 100.0 * (1.0 - res.energy / e_all)
    d_fork = 100.0 * (1.0 - res.a_fork / all_dec["a_fork"])

    summary = (
        f"### Live Round Telemetry ($N_M={num_miners},\\ S_D={s_d},\\ \\beta={beta:.2f},\\ \\lambda={mining_rate:.2f}$)\n\n"
        f"| Metric | Proposed BC-FL | All 50 Devices | Reduction |\n"
        f"|---|---:|---:|---:|\n"
        f"| **Forking Multiplier ($A_{{\\text{{fork}}}}$)** | **{res.a_fork}×** | {all_dec['a_fork']}× | **−{d_fork:.1f}%** |\n"
        f"| **Round Latency ($T$)** | **{res.latency:.2f} s** | {t_all:.2f} s | **−{d_lat:.1f}%** |\n"
        f"| **Round Energy ($E$)** | **{res.energy:.1f} J** | {e_all:.1f} J | **−{d_eng:.1f}%** |\n"
        f"| **Active Miners ($|S_M|$)** | **{len(res.selected_miners)} / {num_miners}** | {num_miners} / {num_miners} | — |\n"
    )
    return (
        summary,
        make_constellation_fig(devices, miners, res.selected_devices, res.selected_miners, res.a_fork),
        make_anatomy_fig(prop_dec, all_dec, int(s_d)),
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="BC-FL Fork Cliff Simulator", theme=gr.themes.Soft(primary_hue="teal")) as demo:
        gr.Markdown(
            "# ⛓️ BC-FL Fork Cliff & Miner Constellation Simulator\n"
            "Drag **Selected Devices ($S_D$)** down from 50 to 40 to watch accidental Proof-of-Work forking collapse while keeping 80% of edge devices active."
        )
        with gr.Row():
            nm = gr.Radio([15, 20, 25], value=15, label="Available Miners (N_M)")
            sd = gr.Slider(5, 50, value=40, step=5, label="Selected Edge Devices (S_D)")
            beta = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Latency vs. Energy Weight (β)")
            lam = gr.Slider(0.06, 0.25, value=0.20, step=0.01, label="PoW Block Rate (λ)")

        with gr.Row():
            with gr.Column(scale=1):
                kpis = gr.Markdown()
                anatomy_plot = gr.Plot()
            with gr.Column(scale=1):
                constellation_plot = gr.Plot()

        inputs = [nm, sd, beta, lam]
        outputs = [kpis, constellation_plot, anatomy_plot]
        for ctrl in inputs:
            ctrl.change(simulate, inputs=inputs, outputs=outputs)
        demo.load(simulate, inputs=inputs, outputs=outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch()
