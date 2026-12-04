# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Publication-grade dynamical-systems and driving-force plotting suite for ``larshNeuron``.

Styling conventions:
  - White canvas (#FFFFFF), #111111 black ink
  - Restrained scientific ink palette (steel blue, slate blue, forest green, rust ochre)
  - Desaturated steel-blue heatmap colormap (``cmapSurf``)
  - Open L-shaped 2D axes (top and right spines hidden, outward ticks)
  - Stacked-tail and overlap shoot-through terminology throughout
  - 600 DPI PNG and vector PDF (``fonttype=42``)
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from ..core import dynamics as dyn

# Restrained scientific ink palette
cInk = "#111111"
cMuted = "#555555"
cGray = "#8C8C8C"
cGrid = "#DCDCDC"
cSigBlue = "#1F5A8A"
cSigBlue2 = "#4C82B0"
cSigGreen = "#2A6B4A"
cSigRust = "#B84A1E"

cmapSurf = LinearSegmentedColormap.from_list(
    "restrained_dyn_surface",
    ["#F7F7F5", "#E2ECF2", "#A9C6DA", "#5C8FB5", "#2B5B84"],
)

cmapDiv = LinearSegmentedColormap.from_list(
    "restrained_div_stability",
    ["#2A6B4A", "#A8C9B8", "#F7F7F5", "#E8B9A3", "#B84A1E"],
)


def applyPublicationStyle() -> None:
    """Apply default publication matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": cInk,
        "axes.linewidth": 0.72,
        "xtick.color": cInk,
        "ytick.color": cInk,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.major.width": 0.66,
        "ytick.major.width": 0.66,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.4,
        "axes.titleweight": "bold",
        "text.color": cInk,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def _styleAx(ax, keepRight: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keepRight:
        ax.spines["right"].set_visible(False)
    ax.grid(True, color=cGrid, linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)


def _panelTag(ax, tag: str, x: float = -0.15, y: float = 1.09) -> None:
    ax.text(
        x, y, tag, transform=ax.transAxes,
        fontsize=10.8, fontweight="bold", color=cInk,
        va="bottom", ha="left",
    )


def _clarityBox(ax, x: float, y: float, text: str, ha: str = "left", va: str = "top", fontsize: float = 5.2) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes,
        fontsize=fontsize, color=cInk, ha=ha, va=va,
        bbox=dict(boxstyle="square,pad=0.28", facecolor="#FFFFFF", edgecolor=cGrid, linewidth=0.55),
        zorder=10,
    )


def _saveFig(fig, saveBase: Optional[str]) -> None:
    if not saveBase:
        return
    os.makedirs(os.path.dirname(saveBase), exist_ok=True)
    fig.savefig(f"{saveBase}.png", dpi=600, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(f"{saveBase}.pdf", bbox_inches="tight", facecolor="#FFFFFF")


def plotCat3DrivingCurrents(
    dfNom: pd.DataFrame,
    dfVb40: pd.DataFrame,
    dfVb50: pd.DataFrame,
    dfVb60: pd.DataFrame,
    dfSummary: pd.DataFrame,
    saveBase: Optional[str] = None,
):
    """Plot Stage-1 transistor driving currents, M6/M7 overlap shoot-through, and live C_eff."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    t = dfNom["time"].values
    v1 = dfNom["net1"].values
    vOut = dfNom["net26"].values
    iM0 = -dfNom["M0:d"].values * 1e6
    iM1 = dfNom["M1:d"].values * 1e6
    iM6 = -dfNom["M6:d"].values * 1e6
    iM7 = dfNom["M7:d"].values * 1e6

    # (a) Stage 1 driving currents vs gate net1
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    sl = slice(-900, -100)  # ~2.6 full cycles at 0.05 ps step
    ax.plot(v1[sl], iM0[sl], color=cSigBlue, lw=1.25, label="PMOS pull-up $I_{M0}$")
    ax.plot(v1[sl], iM1[sl], color=cSigRust, lw=1.25, label="NMOS pull-down $I_{M1}$")
    ax.plot(v1[sl], (iM0 - iM1)[sl], color=cInk, lw=0.9, ls="--", alpha=0.85, label="Net $I_{M0}-I_{M1}$")
    ax.axhline(0.0, color=cMuted, lw=0.55, ls=":")
    ax.set_xlabel("Driving Gate Voltage $V(\\mathrm{net1})$ (V)")
    ax.set_ylabel("Drain Current ($\\mu$A)")
    ax.set_title("Stage 1 Physical Driving Forces (16 nm Spectre)")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=5.2, ncol=1)
    _clarityBox(ax, 0.04, 0.17, "Dynamic hysteresis loop from\nMiller $C_{gd}$ & $V_{\\mathrm{vgnd}}$ ripple", va="bottom")
    _panelTag(ax, "a")

    # (b) Output buffer M6/M7 120-deg overlap currents over 2 cycles at vbias = 0.50 V
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax, keepRight=True)
    mid1 = 0.5 * (v1.max() + v1.min())
    cr = [k for k in range(1, len(v1)) if v1[k - 1] < mid1 <= v1[k]]
    k0, k1 = cr[-4], cr[-2]
    tc = (t[k0:k1] - t[k0]) * 1e12
    iSh = np.minimum(np.maximum(iM6[k0:k1], 0.0), np.maximum(iM7[k0:k1], 0.0))
    ax.plot(tc, iM6[k0:k1], color=cSigBlue, lw=1.2, label="$I_{M6}$ (PMOS, gate net9)")
    ax.plot(tc, iM7[k0:k1], color=cSigRust, lw=1.2, label="$I_{M7}$ (NMOS, gate net1)")
    ax.fill_between(tc, 0.0, iSh, color=cSigRust, alpha=0.22, label="Overlap shoot-through $\\min(I_{M6},I_{M7})$")
    ax.set_xlabel("Cycle Time (ps)")
    ax.set_ylabel("Buffer Current ($\\mu$A)")
    ax.set_title("Output $120^\\circ$ Overlap ($V_{\\mathrm{bias}}=0.50$ V)", pad=7)
    ax.set_ylim(-5, 36)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(tc, vOut[k0:k1], color=cInk, lw=0.95, ls=":", label="$V_{\\mathrm{out}}$")
    ax2.set_ylabel("$V_{\\mathrm{out}}$ (V)", color=cInk)
    ax2.set_ylim(-0.1, 1.25)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.8)
    _panelTag(ax, "b", x=-0.16, y=1.08)

    # (c) Output overlap shoot-through and trough folding vs vbias (0.40, 0.50, 0.60 V)
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax)
    for dfB, lbl, col, ls in [
        (dfVb40, "$V_{\\mathrm{bias}}=0.40$ V (elevated trough)", cSigBlue2, "--"),
        (dfVb50, "$V_{\\mathrm{bias}}=0.50$ V (0 V trough basin)", cInk, "-"),
        (dfVb60, "$V_{\\mathrm{bias}}=0.60$ V (overlap shoot-through foldover)", cSigRust, "-."),
    ]:
        tb = dfB["time"].values
        vb1 = dfB["net1"].values
        midB = 0.5 * (vb1.max() + vb1.min())
        crossB = [k for k in range(1, len(vb1)) if vb1[k - 1] < midB <= vb1[k]]
        a0, a1 = crossB[-3], crossB[-1]
        tRel = (tb[a0:a1] - tb[a0]) * 1e12
        ax.plot(tRel, dfB["net26"].values[a0:a1], color=col, lw=1.25, ls=ls, label=lbl)
    ax.axhline(0.0, color=cMuted, lw=0.55, ls=":")
    ax.set_xlabel("Cycle Time (ps)")
    ax.set_ylabel("Output Spike $V_{\\mathrm{out}}$ (V)")
    ax.set_title("AM Trough Breathing & Overlap Shoot-Through Foldover", pad=7)
    ax.set_ylim(-0.32, 1.18)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.7)
    _clarityBox(ax, 0.03, 0.97, "M6/M7 overlap shoot-through rises 2.52x (5.13 -> 8.43 -> 12.93 $\\mu$W)", va="top", fontsize=4.8)
    _panelTag(ax, "c", x=-0.16, y=1.08)

    # (d) Live dynamic C_eff(net2) and power budget across operating regimes
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax, keepRight=True)
    subOrder = [
        ("v90_s0p34_w0p90_vb0p50", "0.34 V\n(dark)"),
        ("v90_s0p42_w0p90_vb0p50", "0.42 V\n(knee)"),
        ("v60_s0p60_w0p60_vb0p333", "0.60 V\n(edge)"),
        ("v90_s0p65_w0p65_vb0p50", "0.65 V\n(FM)"),
        ("v90_s0p90_w0p90_vb0p50", "0.90 V\n(0.50vb)"),
        ("v90_s0p90_w0p90_vb0p60", "0.90 V\n(0.60vb)"),
    ]
    xPos = np.arange(len(subOrder))
    cEffs, pTots, pShoots = [], [], []
    for key, _ in subOrder:
        row = dfSummary[dfSummary["label"] == key].iloc[0]
        cEffs.append(float(row["c_eff_net2_fF"]))
        pTots.append(float(row["p_total_uW"]))
        pShoots.append(float(row["p_shoot_out_uW"]))
    barW = 0.34
    ax.bar(xPos - barW / 2, pTots, width=barW, color=cSigBlue2, edgecolor=cInk, lw=0.5, label="Total $P_{\\mathrm{VDD}}$ ($\\mu$W)")
    ax.bar(xPos + barW / 2, pShoots, width=barW, color=cSigRust, edgecolor=cInk, lw=0.5, label="M6/M7 shoot ($\\mu$W)")
    ax.set_xticks(xPos)
    ax.set_xticklabels([x[1] for x in subOrder], fontsize=5.3)
    ax.set_ylabel("Average Power ($\\mu$W)")
    ax.set_title("Power Budget & Live FinFET Inversion $C_{\\mathrm{eff}}$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xPos, cEffs, color=cSigGreen, marker="o", ms=3.8, lw=1.4, label="Median $C_{\\mathrm{eff}}$ (fF)")
    ax2.set_ylabel("Effective $C_{\\mathrm{eff}}(\\mathrm{net2})$ (fF)", color=cSigGreen)
    ax2.set_ylim(0.0, 0.26)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.7)
    _panelTag(ax, "d")

    _saveFig(fig, saveBase)
    return fig


def plotCat3PhasePortraits(
    dfNom: pd.DataFrame,
    dfFm: pd.DataFrame,
    dfKnee: pd.DataFrame,
    dfEdge: pd.DataFrame,
    odeNomTraces: Dict[str, np.ndarray],
    saveBase: Optional[str] = None,
):
    """Plot regularized phase portraits (V_i vs dV_i/dt) and 8-node ODE parity."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.46, wspace=0.42)

    def _getPhase(df, col, sgW=17):
        t = df["time"].values
        y = df[col].values
        dy = dyn.regularizedDerivative(t, y, 1, sgWindow=sgW, sgPoly=3) * 1e-9  # V/ns
        return y[30:-30], dy[30:-30]

    # (a) Ring stages 1, 2, 3 overlaid at 0.90 V (Z_3 symmetry)
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    for col, lbl, c in [("net1", "Stage 3 (net1)", cSigGreen), ("net2", "Stage 1 (net2)", cSigBlue), ("net9", "Stage 2 (net9)", cSigBlue2)]:
        yv, dyv = _getPhase(dfNom, col)
        ax.plot(yv[-700:], dyv[-700:], color=c, lw=1.05, alpha=0.9, label=lbl)
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("Node Voltage $V_i$ (V)")
    ax.set_ylabel("$dV_i/dt$ (V/ns)")
    ax.set_title("Ring $Z_3$ Portraits (0.90 V)", fontsize=6.6, pad=7)
    ax.legend(loc="lower center", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "a", x=-0.24, y=1.08)

    # (b) Output node V_out vs dV_out/dt across regimes
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax)
    for dfR, lbl, c, ls in [
        (dfNom, "0.90 V (65.8 GHz)", cInk, "-"),
        (dfFm, "0.65 V (47.2 GHz)", cSigBlue, "-"),
        (dfEdge, "0.60 V edge (24.4 GHz)", cSigGreen, "--"),
        (dfKnee, "0.42 V knee (14.5 GHz)", cSigRust, "-."),
    ]:
        yv, dyv = _getPhase(dfR, "net26")
        ax.plot(yv[-1400:], dyv[-1400:], color=c, lw=1.05, ls=ls, label=lbl)
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("$V_{\\mathrm{out}}$ (V)")
    ax.set_ylabel("$dV_{\\mathrm{out}}/dt$ (V/ns)")
    ax.set_title("Output Buffer Regimes", fontsize=6.6, pad=7)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.4)
    _panelTag(ax, "b", x=-0.24, y=1.08)

    # (c) Virtual ground net8 and series-stacked tail mid-node net10 phase portraits (3*f_0 pumping)
    ax = fig.add_subplot(gs[0, 2])
    _styleAx(ax)
    y8, dy8 = _getPhase(dfNom, "net8")
    y10, dy10 = _getPhase(dfNom, "net10")
    ax.plot(y8[-700:] * 1e3, dy8[-700:], color=cSigBlue, lw=1.1, label="$V_{\\mathrm{vgnd}}$ (net8)")
    ax.plot(y10[-700:] * 1e3, dy10[-700:], color=cSigRust, lw=1.1, label="$V_{\\mathrm{tail}}$ (net10)")
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("Tail Node Voltage (mV)")
    ax.set_ylabel("$dV/dt$ (V/ns)")
    ax.set_title("Stacked-Tail $3f_0$ Portrait", fontsize=6.6, pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _clarityBox(ax, 0.04, 0.14, "3-lobe tail ripple\ndrives $3f_0$ resonance", va="bottom", fontsize=4.5)
    _panelTag(ax, "c", x=-0.24, y=1.08)

    # (d) Combined 4-state phase portrait (Spectre)
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax)
    for col, lbl, c in [
        ("net2", "net2 (S1)", cSigBlue),
        ("net9", "net9 (S2)", cSigBlue2),
        ("net1", "net1 (S3)", cSigGreen),
        ("net26", "net26 (Out)", cSigRust),
    ]:
        yv, dyv = _getPhase(dfNom, col)
        ax.plot(yv[-700:], dyv[-700:], color=c, lw=1.0, label=lbl)
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("Node Voltage $V$ (V)")
    ax.set_ylabel("$dV/dt$ (V/ns)")
    ax.set_title("Combined 4-State (Spectre)", fontsize=6.6, pad=7)
    ax.legend(loc="lower center", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.4, ncol=2)
    _panelTag(ax, "d", x=-0.24, y=1.08)

    # (e) Spectre vs Python 8-node ODE parity: ring stage 1 (net2)
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax)
    ys, dys = _getPhase(dfNom, "net2")
    tOde = odeNomTraces["t"]
    yOde = odeNomTraces["v2"]
    dyOde = dyn.regularizedDerivative(tOde, yOde, 1, sgWindow=17, sgPoly=3) * 1e-9
    ax.plot(ys[-700:], dys[-700:], color=cInk, lw=1.4, label="16 nm Spectre")
    ax.plot(yOde[-900:-50], dyOde[-900:-50], color=cSigBlue, lw=1.2, ls="--", label="Python 8-Node ODE")
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("Ring Node $V(\\mathrm{net2})$ (V)")
    ax.set_ylabel("$dV(\\mathrm{net2})/dt$ (V/ns)")
    ax.set_title("Ring Portrait Parity", fontsize=6.6, pad=7)
    ax.legend(loc="lower center", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "e", x=-0.24, y=1.08)

    # (f) Spectre vs Python 8-node ODE parity: output buffer (net26)
    ax = fig.add_subplot(gs[1, 2])
    _styleAx(ax)
    yo, dyo = _getPhase(dfNom, "net26")
    yOdeO = odeNomTraces["vOut"]
    dyOdeO = dyn.regularizedDerivative(tOde, yOdeO, 1, sgWindow=17, sgPoly=3) * 1e-9
    ax.plot(yo[-700:], dyo[-700:], color=cInk, lw=1.4, label="16 nm Spectre")
    ax.plot(yOdeO[-900:-50], dyOdeO[-900:-50], color=cSigRust, lw=1.2, ls="--", label="Python 8-Node ODE")
    ax.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax.set_xlabel("Output $V_{\\mathrm{out}}$ (V)")
    ax.set_ylabel("$dV_{\\mathrm{out}}/dt$ (V/ns)")
    ax.set_title("Output Portrait Parity", fontsize=6.6, pad=7)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "f", x=-0.24, y=1.08)

    _saveFig(fig, saveBase)
    return fig


def plotCat3ClarkeAndCylindrical(
    dfNom: pd.DataFrame,
    dfStartup: pd.DataFrame,
    saveBase: Optional[str] = None,
):
    """Plot Clarke Z_3 attractor, cylindrical embedding, Frenet-Serret curvature/torsion, and landmarks."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.48)

    # (a) 3D Z_3 Clarke attractor and startup spiral (standby -> limit cycle)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    clkSt = dyn.computeClarke3Phase(
        dfStartup["net1"].values, dfStartup["net2"].values, dfStartup["net9"].values
    )
    tSt = (dfStartup["time"].values - 2.0e-9) * 1e12  # ps relative to stim onset
    mSp = (tSt >= -5.0) & (tSt <= 110.0)
    ax.plot(clkSt["uAlpha"][mSp], clkSt["uBeta"][mSp], clkSt["u0"][mSp],
            color=cSigBlue2, lw=0.85, alpha=0.85, label="Startup spiral")
    clkSs = dyn.computeClarke3Phase(
        dfNom["net1"].values[-600:], dfNom["net2"].values[-600:], dfNom["net9"].values[-600:]
    )
    ax.plot(clkSs["uAlpha"], clkSs["uBeta"], clkSs["u0"],
            color=cInk, lw=1.4, label="Steady limit cycle")
    ax.scatter([clkSt["uAlpha"][mSp][0]], [clkSt["uBeta"][mSp][0]], [clkSt["u0"][mSp][0]],
               color=cSigRust, s=22, zorder=8, label="Idle standby")
    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.set_xlabel("$u_\\alpha$ (V)", fontsize=6.0, labelpad=2)
    ax.set_ylabel("$u_\\beta$ (V)", fontsize=6.0, labelpad=2)
    ax.set_zlabel("$u_0$ (V)", fontsize=6.0, labelpad=1)
    ax.set_title("a   $Z_3$ Clarke 3-Phase Attractor & Spiral", loc="left", fontsize=7.2, fontweight="bold")
    ax.tick_params(labelsize=5.0, pad=1)
    ax.legend(loc="upper right", fontsize=4.6, frameon=True, facecolor="#FFFFFF", edgecolor=cGrid)
    ax.view_init(elev=24, azim=-52)

    # (b) Cylindrical phase embedding
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    t = dfNom["time"].values
    v1, v2, v3, vout = dfNom["net1"].values, dfNom["net2"].values, dfNom["net9"].values, dfNom["net26"].values
    in1 = (-dfNom["M0:d"].values - dfNom["M1:d"].values) * 1e6
    in2 = (-dfNom["M3:d"].values - dfNom["M2:d"].values) * 1e6
    in3 = (-dfNom["M4:d"].values - dfNom["M5:d"].values) * 1e6
    sc = max(np.max(np.abs(in1)), np.max(np.abs(in2)), np.max(np.abs(in3))) + 1e-12
    zStages = [0.5 + 0.5 * in1 / sc, 0.5 + 0.5 * in2 / sc, 0.5 + 0.5 * in3 / sc]
    cyl = dyn.computeCylindricalEmbedding(v1, v2, v3, vout, zStages, phaseMode="clarke")
    sl = slice(-400, -50)  # ~1.15 cycles
    ax.plot(cyl["s1X"][sl], cyl["s1Y"][sl], cyl["s1Z"][sl], color=cSigBlue, lw=1.05, label="S1 ($r=v_1, z=\\hat{I}_{\\mathrm{net},1}$)")
    ax.plot(cyl["s2X"][sl], cyl["s2Y"][sl], cyl["s2Z"][sl], color=cSigBlue2, lw=0.95, alpha=0.8, label="S2 ($r=v_2, z=\\hat{I}_{\\mathrm{net},2}$)")
    ax.plot(cyl["s3X"][sl], cyl["s3Y"][sl], cyl["s3Z"][sl], color=cSigGreen, lw=0.95, alpha=0.8, label="S3 ($r=v_3, z=\\hat{I}_{\\mathrm{net},3}$)")
    ax.plot(cyl["outX"][sl], cyl["outY"][sl], cyl["outZ"][sl], color=cSigRust, lw=1.6, label="Output ($r=r_{\\mathrm{clk}}, z=V_{\\mathrm{out}}$)")
    ax.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax.set_xlabel("$r \\cos(\\phi)$ (V)", fontsize=6.0, labelpad=2)
    ax.set_ylabel("$r \\sin(\\phi)$ (V)", fontsize=6.0, labelpad=2)
    ax.set_zlabel("Normalized Force / $V_{\\mathrm{out}}$", fontsize=5.8, labelpad=1)
    ax.set_title("b   Corrected Cylindrical Phase Embedding", loc="left", fontsize=7.2, fontweight="bold")
    ax.tick_params(labelsize=5.0, pad=1)
    ax.legend(loc="upper right", fontsize=4.3, frameon=True, facecolor="#FFFFFF", edgecolor=cGrid)
    ax.view_init(elev=22, azim=-45)

    # (c) Regularized Frenet-Serret curvature and masked torsion of 3D ring curve (v1, v2, v3)
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax, keepRight=True)
    lmInfo = dyn.extractPhysicalCycleLandmarks(
        t, v1, v2, v3, vout,
        -dfNom["M0:d"].values, dfNom["M1:d"].values,
        -dfNom["M6:d"].values, dfNom["M7:d"].values,
    )
    i0, i1 = lmInfo["slice"]
    fs = dyn.computeFrenetSerretGeometry(t, v1, v2, v3, sgWindow=21, sgPoly=4, crossFloorFrac=0.08)
    phi = lmInfo["phiDeg"]
    kap = fs["curvature"][i0 : i1 + 1]
    tau = fs["torsion"][i0 : i1 + 1]
    ax.plot(phi, kap, color=cSigBlue, lw=1.25, label="Curvature $\\kappa(\\phi)$ (1/V)")
    ax.set_xlabel("Ring Limit-Cycle Phase $\\phi$ (deg)")
    ax.set_ylabel("Frenet Curvature $\\kappa$ ($\\mathrm{V}^{-1}$)", color=cSigBlue)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 8.8)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_title("Frenet-Serret Curvature & Torsion", pad=7)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(phi, tau, color=cSigRust, lw=1.0, ls="--", alpha=0.85, label="Masked torsion $\\tau(\\phi)$ (1/V)")
    ax2.axhline(0, color=cMuted, lw=0.45, ls=":")
    ax2.set_ylabel("Torsion $\\tau$ ($\\mathrm{V}^{-1}$)", color=cSigRust)
    ax2.set_ylim(-18, 22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.5)
    _clarityBox(ax, 0.03, 0.97, "6 symmetric $\\kappa$ peaks/cycle\n(2 switches x 3 $Z_3$ stages)", fontsize=4.6)
    _panelTag(ax, "c", x=-0.18, y=1.08)

    # (d) Physical cycle landmarks mapped onto V_out(phi)
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax)
    voCyc = vout[i0 : i1 + 1]
    ax.plot(phi, voCyc, color=cInk, lw=1.5, label="$V_{\\mathrm{out}}(\\phi)$ (16 nm Spectre)")
    ax.plot(phi, v3[i0 : i1 + 1], color=cSigBlue2, lw=0.85, ls="--", alpha=0.7, label="$V(\\mathrm{net9}) \\to M6$")
    ax.plot(phi, v1[i0 : i1 + 1], color=cSigGreen, lw=0.85, ls=":", alpha=0.8, label="$V(\\mathrm{net1}) \\to M7$")
    shortNames = {
        "s1PeakCharge": "1: S1 chg",
        "s1PeakDischarge": "2: S1 dis",
        "outMaxRiseSlew": "3: max rise",
        "outSpikePeak": "4: peak",
        "outShootPeak": "5: M6/M7",
        "outMaxFallSlew": "6: max fall",
        "outSpikeTrough": "7: trough",
    }
    offsets = {
        "s1PeakCharge": (-6, 15),
        "s1PeakDischarge": (6, 13),
        "outMaxRiseSlew": (-42, 4),
        "outSpikePeak": (-32, 9),
        "outShootPeak": (-4, -18),
        "outMaxFallSlew": (12, -4),
        "outSpikeTrough": (-38, -2),
    }
    for lm in lmInfo["landmarks"]:
        px, py = lm["phiDeg"], lm["vOutV"]
        ax.scatter([px], [py], color=cSigRust, edgecolor=cInk, s=24, lw=0.6, zorder=8)
        dxO, dyO = offsets.get(lm["name"], (4, 8))
        ax.annotate(
            shortNames.get(lm["name"], lm["name"]),
            xy=(px, py), xytext=(dxO, dyO), textcoords="offset points",
            fontsize=4.6, fontweight="bold", color=cInk,
            arrowprops=dict(arrowstyle="-", color=cMuted, lw=0.45),
            zorder=9,
        )
    ax.set_xlabel("Ring Limit-Cycle Phase $\\phi$ (deg)")
    ax.set_ylabel("Voltage (V)")
    ax.set_xlim(0, 368)
    ax.set_ylim(-0.10, 1.12)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_title(f"Physical Cycle Landmarks ($T={lmInfo['tPs']:.2f}$ ps)", pad=7)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.5)
    _panelTag(ax, "d", x=-0.18, y=1.08)

    _saveFig(fig, saveBase)
    return fig


def plotCat4_1dContinuationAndExcitability(
    dfD1b: pd.DataFrame,
    dfHopf: pd.DataFrame,
    dfNomStep: pd.DataFrame,
    dfRamp: pd.DataFrame,
    odeVddCont: Dict[str, np.ndarray],
    saveBase: Optional[str] = None,
):
    """Plot 1D continuation, supercritical Andronov-Hopf scaling, and hysteresis audit."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.7))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.44)

    # (a) Supercritical Andronov-Hopf bifurcation at VDD_H = 0.0825 V
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax, keepRight=True)
    piv = dfHopf.pivot(index="vdd_V", columns="ic_mode", values=["ring_pp_V", "f_ring_Hz"]).sort_index()
    vs = piv.index.values
    ppQ = piv[("ring_pp_V", "quiet")].values * 1e3
    ppP = piv[("ring_pp_V", "perturbed")].values * 1e3
    fq = piv[("f_ring_Hz", "quiet")].values * 1e-6
    ax.plot(vs * 1e3, ppQ, color=cInk, lw=1.4, label="Quiet IC $A_{\\mathrm{ring}}$ (mV)")
    ax.plot(vs * 1e3, ppP, color=cSigRust, lw=1.1, ls="--", label="Perturbed IC $A_{\\mathrm{ring}}$ (mV)")
    mFit = (vs >= 0.085) & (vs <= 0.110)
    vHEst = 0.0825
    cFit = np.mean(ppQ[mFit] / np.sqrt(vs[mFit] - vHEst))
    vGrid = np.linspace(vHEst, 0.14, 200)
    ax.plot(vGrid * 1e3, cFit * np.sqrt(vGrid - vHEst), color=cSigBlue, lw=0.95, ls=":", label="$c\\sqrt{V_{DD}-V_H}$ law")
    ax.axvline(vHEst * 1e3, color=cMuted, lw=0.75, ls="-.")
    ax.set_xlabel("Supply Voltage $V_{DD}$ (mV) [$V_{\\mathrm{stim}}=V_{\\mathrm{dram}}=V_{DD}$]")
    ax.set_ylabel("Ring Swing $A_{\\mathrm{ring}}$ (mV)")
    ax.set_xlim(65, 145)
    ax.set_title("Supercritical Andronov-Hopf Proof (Class 2 Core)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    mF = fq > 0.1
    ax2.plot(vs[mF] * 1e3, fq[mF], color=cSigGreen, lw=1.15, marker=".", ms=2.8, label="Onset freq $f_{\\mathrm{ring}}$ (MHz)")
    ax2.set_ylabel("Frequency $f_{\\mathrm{ring}}$ (MHz)", color=cSigGreen)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.5)
    _clarityBox(ax, 0.42, 0.30, "$V_H \\approx 82.5$ mV\n$f_H \\approx 0.95$ MHz\nZero hysteresis", va="bottom", fontsize=4.8)
    _panelTag(ax, "a", x=-0.16, y=1.08)

    # (b) 1D QZ pole crossing across VDD (Spectre pz vs Python 8-node ODE)
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax, keepRight=True)
    subB = dfD1b[np.isclose(dfD1b["v_stim_V"], 0.90)].sort_values("vdd_V")
    mLo = subB["vdd_V"] <= 0.16
    ax.plot(subB.loc[mLo, "vdd_V"] * 1e3, subB.loc[mLo, "alpha_dom_Hz"] * 1e-6,
            color=cInk, lw=1.4, label="Spectre QZ $\\alpha_{\\mathrm{dom}}$ (MHz)")
    ax.plot(odeVddCont["paramValues"] * 1e3, odeVddCont["alphaDomHz"] * 1e-6,
            color=cSigRust, lw=1.2, ls="--", label="Python ODE $\\alpha_{\\mathrm{dom}}$ (MHz)")
    ax.axhline(0.0, color=cInk, lw=0.7, ls=":")
    ax.axvspan(40, 77, color="#F3F3F3", zorder=0)
    ax.set_xlabel("Supply Voltage $V_{DD}$ (mV)")
    ax.set_ylabel("Growth Rate $\\mathrm{Re}(\\lambda_{\\mathrm{dom}})$ (MHz)")
    ax.set_xlim(40, 160)
    ax.set_title("QZ Eigenvalue Crossing & Resonator $Q$-Factor")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(subB.loc[mLo, "vdd_V"] * 1e3, subB.loc[mLo, "omega_dom_Hz"] * 1e-6,
             color=cSigBlue, lw=1.1, ls="-.", label="Spectre $\\mathrm{Im}(\\lambda_{\\mathrm{dom}})$")
    ax2.set_ylabel("Oscillation Freq $\\mathrm{Im}(\\lambda)$ (MHz)", color=cSigBlue)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "b")

    # (c) Two-threshold architecture at nominal VDD = 0.90 V
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax, keepRight=True)
    s90 = dfNomStep[(dfNomStep["tag"] == "vdd0p90_w0p90") & (dfNomStep["ic_mode"] == "quiet")].sort_values("v_stim_V")
    s90H = dfNomStep[(dfNomStep["tag"] == "vdd0p90_w0p90") & (dfNomStep["ic_mode"] == "from_high")].sort_values("v_stim_V")
    ax.axvspan(0.15, 0.36, color="#EEF3F7", alpha=0.8, zorder=0)
    ax.plot(s90["v_stim_V"], s90["ring_pp_V"], color=cSigBlue, lw=1.35, label="Internal ring swing (V)")
    ax.plot(s90["v_stim_V"], s90["out_pp_V"], color=cInk, lw=1.4, label="Output $V_{\\mathrm{out}}$ swing (quiet IC)")
    ax.plot(s90H["v_stim_V"], s90H["out_pp_V"], color=cSigRust, lw=1.1, ls="--", label="Output $V_{\\mathrm{out}}$ (from-high IC)")
    ax.set_xlabel("Stimulus Voltage $V_{\\mathrm{stim}}$ (V) [$V_{DD}=V_{\\mathrm{dram}}=0.90$ V]")
    ax.set_ylabel("Peak-to-Peak Swing (V)")
    ax.set_xlim(0.15, 0.70)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Two-Threshold Architecture & Zero Hysteresis")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(s90["v_stim_V"], s90["f_ring_GHz"], color=cSigGreen, lw=1.15, ls=":", label="$f_{\\mathrm{ring}}$ (GHz)")
    ax2.set_ylabel("Ring Frequency (GHz)", color=cSigGreen)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.4)
    _clarityBox(ax, 0.03, 0.96, "Hidden subthreshold\nring ('dark oscillator')\nbefore M6 threshold", fontsize=4.6)
    _panelTag(ax, "c")

    # (d) Continuous 80 ns bidirectional quasi-static ramp
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax, keepRight=True)
    up = dfRamp[dfRamp["direction"] == "up"].sort_values("v_stim_mean_V")
    dn = dfRamp[dfRamp["direction"] == "down"].sort_values("v_stim_mean_V")
    ax.plot(up["v_stim_mean_V"], up["f_ring_GHz"], color=cInk, lw=1.4, label="Up-ramp $f_{\\mathrm{ring}}$ (GHz)")
    ax.plot(dn["v_stim_mean_V"], dn["f_ring_GHz"], color=cSigRust, lw=1.15, ls="--", label="Down-ramp $f_{\\mathrm{ring}}$ (GHz)")
    ax.set_xlabel("Quasi-Static $V_{\\mathrm{stim}}$ Ramp (V)")
    ax.set_ylabel("Instantaneous Frequency (GHz)")
    ax.set_xlim(0.15, 0.75)
    ax.set_title("80 ns Bidirectional Ramp Hysteresis Audit")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(up["v_stim_mean_V"], up["out_pp_V"], color=cSigBlue, lw=1.1, label="Up $V_{\\mathrm{out}}$ pp")
    ax2.plot(dn["v_stim_mean_V"], dn["out_pp_V"], color=cSigGreen, lw=1.0, ls=":", label="Down $V_{\\mathrm{out}}$ pp")
    ax2.set_ylabel("Output Swing (V)", color=cSigBlue)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _clarityBox(ax, 0.56, 0.16, "Max step diff: 0.34 mV\nStrictly monostable\n(no fold bistability)", va="bottom", fontsize=4.7)
    _panelTag(ax, "d")

    _saveFig(fig, saveBase)
    return fig


def plotCat4_2dVstimVdram(
    dfD1a15: pd.DataFrame,
    dfD1a90: pd.DataFrame,
    dfFull3d90: pd.DataFrame,
    odeGrid90: Dict[str, np.ndarray],
    odeGrid15: Dict[str, np.ndarray],
    saveBase: Optional[str] = None,
):
    """Plot 2D (V_stim, V_dram) bifurcation and series-stacked tail headroom landscapes."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.34)

    def _piv(df, col):
        p = df.pivot(index="v_dram_V", columns="v_stim_V", values=col)
        return p.columns.values, p.index.values, p.values

    # (a) VDD = 0.15 V: 2D stacked-tail Andronov-Hopf boundary Re(p_dom) = 0
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    xs, ys, a15 = _piv(dfD1a15, "alpha_dom_Hz")
    im = ax.pcolormesh(xs * 1e3, ys * 1e3, a15 * 1e-6, cmap=cmapDiv, vmin=-0.6, vmax=2.0, shading="auto")
    ax.contour(xs * 1e3, ys * 1e3, a15, levels=[0.0], colors=[cInk], linewidths=1.8)
    ax.contour(
        odeGrid15["xValues"] * 1e3, odeGrid15["yValues"] * 1e3,
        odeGrid15["alphaDomHz"], levels=[0.0],
        colors=[cSigBlue], linewidths=1.3, linestyles="--",
    )
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cb.set_label("$\\mathrm{Re}(\\lambda_{\\mathrm{dom}})$ (MHz)", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("$V_{\\mathrm{stim}}$ (mV)")
    ax.set_ylabel("eDRAM Weight $V_{\\mathrm{dram}}$ (mV)")
    ax.set_title("2D Stacked-Tail Hopf Curve ($V_{DD}=0.15$ V)", pad=7)
    _clarityBox(ax, 0.04, 0.96, "Solid black: Spectre $\\alpha=0$\nDashed blue: ODE $\\alpha=0$\n539 stable / 422 unstable", fontsize=4.6)
    _panelTag(ax, "a", x=-0.17, y=1.09)

    # (b) VDD = 0.90 V: 5.3-decade QZ instability rate log10(alpha_dom) with ODE contours
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax)
    xs9, ys9, a90 = _piv(dfD1a90, "alpha_dom_Hz")
    logA = np.log10(np.maximum(a90, 1.0))
    im2 = ax.pcolormesh(xs9, ys9, logA, cmap=cmapSurf, vmin=5.4, vmax=10.8, shading="auto")
    csSp = ax.contour(xs9, ys9, logA, levels=[6, 7, 8, 9, 10], colors=[cInk], linewidths=0.85)
    ax.clabel(csSp, fmt="10^%.0f", fontsize=4.8, inline=True)
    logAOde = np.log10(np.maximum(odeGrid90["alphaDomHz"], 1.0))
    ax.contour(odeGrid90["xValues"], odeGrid90["yValues"], logAOde, levels=[7, 8, 9, 10],
               colors=[cSigRust], linewidths=0.9, linestyles="--")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, shrink=0.92)
    cb2.set_label("$\\log_{10}(\\alpha_{\\mathrm{dom}}\\ [\\mathrm{Hz}])$", fontsize=5.8)
    cb2.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("$V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("eDRAM Weight $V_{\\mathrm{dram}}$ (V)")
    ax.set_title("2D Core Instability Rate ($V_{DD}=0.90$ V)")
    _clarityBox(ax, 0.04, 0.16, "L-shaped stacked-tail knees\n(series-stacked soft-min)", va="bottom", fontsize=4.6)
    _panelTag(ax, "b")

    # (c) VDD = 0.90 V: operating regimes partition and M6 emission boundary
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax)
    pSw = dfFull3d90.pivot(index="v_dram_bl_V", columns="v_stim_V", values="v_out_swing_V")
    pFr = dfFull3d90.pivot(index="v_dram_bl_V", columns="v_stim_V", values="freq_isi_GHz")
    x3, y3 = pSw.columns.values, pSw.index.values
    im3 = ax.pcolormesh(x3, y3, pFr.values, cmap=cmapSurf, vmin=0, vmax=66, shading="auto")
    ax.contour(x3, y3, pSw.values, levels=[0.10, 0.50], colors=[cSigRust, cInk], linewidths=[1.5, 1.1], linestyles=["-", "--"])
    ax.contour(x3, y3, pFr.values, levels=[20, 40, 60], colors=[cInk], linewidths=0.65, alpha=0.8)
    cb3 = fig.colorbar(im3, ax=ax, pad=0.02, shrink=0.92)
    cb3.set_label("Active Output Freq (GHz)", fontsize=5.8)
    cb3.ax.tick_params(labelsize=5.4)
    ax.set_xlim(0.0, 0.90)
    ax.set_ylim(0.0, 0.90)
    ax.fill_between([0.0, 0.30], 0.0, 0.90, color="#F3F3F3", zorder=1)
    ax.fill_between([0.30, 0.90], 0.0, 0.30, color="#F3F3F3", zorder=1)
    ax.text(0.14, 0.55, "Regime I\nQuiescent\nStandby\n(~7 nW)", fontsize=5.0, ha="center", color=cMuted, fontweight="bold")
    ax.text(0.67, 0.405, "Regime II (Knee)", fontsize=4.6, ha="center", va="center", color=cSigRust, fontweight="bold")
    ax.text(0.68, 0.68, "Regime IV\nLinear FM\n& GHz Spiking", fontsize=5.0, ha="center", color="#FFFFFF", fontweight="bold")
    ax.set_xlabel("$V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("eDRAM Weight $V_{\\mathrm{dram}}$ (V)")
    ax.set_title("Regimes & $M6$ Emission Boundary", pad=7)
    _panelTag(ax, "c", x=-0.17, y=1.09)

    # (d) Virtual ground headroom (VDD - net8_eq) showing stacked-tail soft-min and asymmetry
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax)
    _, _, h90 = _piv(dfD1a90, "v_headroom_V")
    im4 = ax.pcolormesh(xs9, ys9, h90 * 1e3, cmap=cmapSurf, vmin=80, vmax=860, shading="auto")
    cs4 = ax.contour(xs9, ys9, h90 * 1e3, levels=[150, 300, 500, 700, 800], colors=[cInk], linewidths=0.8)
    ax.clabel(cs4, fmt="%.0f mV", fontsize=4.7, inline=True)
    ax.plot([0, 0.90], [0, 0.90], color=cSigRust, lw=0.85, ls=":", label="$V_{\\mathrm{stim}}=V_{\\mathrm{dram}}$")
    cb4 = fig.colorbar(im4, ax=ax, pad=0.02, shrink=0.92)
    cb4.set_label("$V_{DD} - V_{\\mathrm{vgnd,eq}}$ (mV)", fontsize=5.8)
    cb4.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("$V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("eDRAM Weight $V_{\\mathrm{dram}}$ (V)")
    ax.set_title("Ring Headroom & Stack Asymmetry", pad=7)
    _clarityBox(ax, 0.96, 0.05, "M10 (top) throttles ~11% harder\nthan M12 (bottom) via body effect", ha="right", va="bottom", fontsize=4.5)
    _panelTag(ax, "d", x=-0.17, y=1.09)

    _saveFig(fig, saveBase)
    return fig


def plotCat4_2dVstimVdd(
    dfD1b: pd.DataFrame,
    dfFull3d: pd.DataFrame,
    odeVddGrid: Dict[str, np.ndarray],
    saveBase: Optional[str] = None,
):
    """Plot global 2D (V_stim, VDD) thermodynamic Hopf and low-VDD resonator map."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 4.9))
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

    pA = dfD1b.pivot(index="vdd_V", columns="v_stim_V", values="alpha_dom_Hz")
    xArr, yArr = pA.columns.values, pA.index.values
    aMat = pA.values

    # (a) Full (V_stim, VDD) stability map (0.04..0.90 V)
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    signedLog = np.sign(aMat) * np.log10(1.0 + np.abs(aMat) / 1e4)
    im = ax.pcolormesh(xArr, yArr, signedLog, cmap=cmapDiv, vmin=-2.5, vmax=6.8, shading="auto")
    ax.contour(xArr, yArr, aMat, levels=[0.0], colors=[cInk], linewidths=1.8)
    ax.contour(odeVddGrid["xValues"], odeVddGrid["yValues"], odeVddGrid["alphaDomHz"],
               levels=[0.0], colors=[cSigBlue], linewidths=1.3, linestyles="--")

    subDiag = dfFull3d[np.isclose(dfFull3d["v_dram_bl_V"], dfFull3d["vdd_V"], atol=0.006)].copy()
    if len(subDiag) > 100:
        subDiag["sw_norm"] = subDiag["v_out_swing_V"] / subDiag["vdd_V"]
        pSw = subDiag.pivot_table(index="vdd_V", columns="v_stim_V", values="sw_norm", aggfunc="mean")
        ax.contour(pSw.columns.values, pSw.index.values, pSw.values, levels=[0.15],
                   colors=[cSigRust], linewidths=1.5, linestyles="-.")
    ax.axhline(0.60, color=cSigGreen, lw=0.95, ls=":")
    ax.text(0.88, 0.615, "0.60 V Edge Mode (0.30 fJ)", fontsize=4.8, color=cSigGreen, ha="right", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cb.set_label("$\\mathrm{sgn}(\\alpha)\\log_{10}(1+|\\alpha|/10^4\\,\\mathrm{Hz})$", fontsize=5.6)
    cb.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("Stimulus Voltage $V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("Supply Voltage $V_{DD}$ (V)")
    ax.set_title("Global $(V_{\\mathrm{stim}}, V_{DD})$ Bifurcation Phase Diagram")
    _clarityBox(ax, 0.36, 0.25, "Black: Spectre Hopf ($\\alpha=0$)\nBlue dash: ODE Hopf ($\\alpha=0$)\nRust dot-dash: M6 spike onset", va="bottom", fontsize=4.6)
    _panelTag(ax, "a")

    # (b) Zoom on low-VDD thermodynamic Hopf and subthreshold resonator band (0.04..0.22 V)
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax)
    mZ = yArr <= 0.22
    yZ = yArr[mZ]
    aZ = aMat[mZ, :]
    im2 = ax.pcolormesh(xArr, yZ * 1e3, aZ * 1e-6, cmap=cmapDiv, vmin=-0.6, vmax=2.5, shading="auto")
    ax.contour(xArr, yZ * 1e3, aZ, levels=[0.0], colors=[cInk], linewidths=1.9)
    mOz = odeVddGrid["yValues"] <= 0.22
    ax.contour(odeVddGrid["xValues"], odeVddGrid["yValues"][mOz] * 1e3,
               odeVddGrid["alphaDomHz"][mOz, :], levels=[0.0],
               colors=[cSigBlue], linewidths=1.4, linestyles="--")
    pQ = dfD1b.pivot(index="vdd_V", columns="v_stim_V", values="q_dom").values[mZ, :]
    qPos = np.where((aZ < 0) & (pQ > 0), pQ, np.nan)
    ax.contour(xArr, yZ * 1e3, np.nan_to_num(qPos, nan=0.0), levels=[1.0, 3.0],
               colors=[cSigGreen], linewidths=0.85, linestyles=":")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, shrink=0.92)
    cb2.set_label("$\\mathrm{Re}(\\lambda_{\\mathrm{dom}})$ (MHz)", fontsize=5.8)
    cb2.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("Stimulus Voltage $V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("Supply Voltage $V_{DD}$ (mV)")
    ax.set_ylim(40, 220)
    ax.set_title("Zoom: Thermodynamic Hopf & Resonator Band")
    ax.text(0.50, 56, "STABLE RESONATOR ($\\alpha < 0, Q > 0.5$)", fontsize=4.9, ha="center", color=cInk, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.20", facecolor="#FFFFFF", edgecolor=cGrid, linewidth=0.5, alpha=0.90))
    ax.text(0.50, 178, "SELF-SUSTAINED LIMIT CYCLE ($\\alpha > 0$)", fontsize=4.9, ha="center", color="#FFFFFF", fontweight="bold")
    _panelTag(ax, "b")

    _saveFig(fig, saveBase)
    return fig


def plotCat4FloquetIprcNullclines(
    dfFlqSummary: pd.DataFrame,
    flqTraces: Dict[str, pd.DataFrame],
    odeFlqResults: Dict[str, Dict],
    dfVtc: pd.DataFrame,
    saveBase: Optional[str] = None,
):
    """Plot Floquet radial decay, adjoint iPRC (Type-I/II), VTC nullclines, and quasi-potential."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.7))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.33)

    # (a) Spectre sub-cycle Floquet radial decay traces (log scale)
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    for lbl, name, col in [
        ("v90_s0p90_w0p90", "0.90 V ($\\tau_\\perp=0.50$ ps)", cInk),
        ("v90_s0p65_w0p65", "0.65 V ($\\tau_\\perp=2.18$ ps)", cSigBlue),
        ("v60_s0p60_w0p60", "0.60 V edge ($\\tau_\\perp=3.65$ ps)", cSigGreen),
        ("v90_s0p35_w0p90", "0.35 V knee ($\\tau_\\perp=14.2$ ps)", cSigRust),
    ]:
        tr = flqTraces[lbl]
        tPs = tr["t_after_kick_ps"].values
        dNorm = tr["radial_dist_V"].values / tr["radial_dist_V"].values[0]
        mask = tPs <= 60.0
        ax.semilogy(tPs[mask], np.maximum(dNorm[mask], 1e-4), color=col, lw=1.25, label=name)
    ax.set_xlabel("Time After Radial Perturbation (ps)")
    ax.set_ylabel("Normalized Transverse Error $\\|\\delta V_\\perp\\|/d_0$")
    ax.set_xlim(0, 60)
    ax.set_ylim(3e-4, 1.5)
    ax.set_title("Spectre Empirical Floquet Orbital Contraction")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _clarityBox(ax, 0.04, 0.14, "Universal hyper-attraction:\n$\\tau_\\perp / T \\approx 0.03$-$0.17$ cycles", va="bottom", fontsize=4.7)
    _panelTag(ax, "a")

    # (b) Adjoint infinitesimal PRC Z(phi): simultaneous Type-I (stim/VDD) and Type-II (V_out)
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax, keepRight=True)
    flq90 = odeFlqResults["v90_s0p90_w0p90"]
    phi = flq90["phiDeg"]
    ax.plot(phi, flq90["prcVstimDegPerVPs"], color=cSigBlue, lw=1.35, label="$Z_{\\mathrm{stim}}$ (Type-I, 3-lobe)")
    ax.plot(phi, flq90["prcVddDegPerVPs"] / 5.0, color=cSigGreen, lw=1.15, ls="--", label="$Z_{VDD}/5$ (Type-I, 3-lobe)")
    ax.axhline(0.0, color=cMuted, lw=0.55, ls=":")
    ax.set_xlabel("Limit-Cycle Phase $\\phi$ (deg)")
    ax.set_ylabel("Port iPRC (deg / V$\\cdot$ps)", color=cSigBlue)
    ax.set_xlim(0, 360)
    ax.set_ylim(-0.8, 15.2)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_title("Adjoint iPRC: Dual Type-I & Type-II", pad=7)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(phi, flq90["prcVoutDegPerV"], color=cSigRust, lw=1.3, ls="-.", label="$Z_{\\mathrm{out}}$ (Type-II bipolar)")
    ax2.set_ylabel("Output Kick $Z_{\\mathrm{out}}$ (deg/V)", color=cSigRust)
    ax2.set_ylim(-15.5, 13.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.4, ncol=2)
    _panelTag(ax, "b", x=-0.16, y=1.08)

    # (c) Open-loop 16 nm Spectre VTC nullclines and |A_v| = 2 criterion
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax)
    for key, lbl, col, ls in [
        ("vdd0p06_subHopf", "$V_{DD}=0.06$ V ($|A_v|=1.11<2$, stable)", cSigGreen, ":"),
        ("vdd0p085_nearHopf", "$V_{DD}=0.085$ V ($|A_v|=2.73>2$, Hopf)", cSigRust, "--"),
        ("vdd0p12_supHopf", "$V_{DD}=0.12$ V ($|A_v|=6.78>2$, unstable)", cSigBlue2, "-."),
        ("vdd0p90_s0p90", "$V_{DD}=0.90$ V ($|A_v|=25.5$, nominal)", cInk, "-"),
    ]:
        sub = dfVtc[dfVtc["label"] == key]
        vddK = float(sub["vdd_V"].iloc[0])
        ax.plot(sub["vin_V"] / vddK, sub["vout_vtc_V"] / vddK, color=col, lw=1.25, ls=ls, label=lbl)
    ax.plot([0, 1], [0, 1], color=cGray, lw=0.75, ls="-", label="$V_{\\mathrm{out}}=V_{\\mathrm{in}}$ diagonal")
    ax.set_xlabel("Normalized Gate Voltage $V_{\\mathrm{in}} / V_{DD}$")
    ax.set_ylabel("Normalized Stage VTC $V_{\\mathrm{out}} / V_{DD}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("16 nm Spectre VTC Nullclines ($|A_v|=2$ Law)", pad=7)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.3)
    _panelTag(ax, "c", x=-0.16, y=1.08)

    # (d) 1D symmetric quasi-potential wells E(V) = -integral I_net(V) dV
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax)
    for key, lbl, col, ls in [
        ("vdd0p90_s0p35", "$V_{\\mathrm{stim}}=0.35$ V (sub-emission)", cSigGreen, ":"),
        ("vdd0p90_s0p50", "$V_{\\mathrm{stim}}=0.50$ V (active)", cSigBlue2, "-."),
        ("vdd0p90_s0p65", "$V_{\\mathrm{stim}}=0.65$ V (FM sweet spot)", cSigBlue, "--"),
        ("vdd0p90_s0p90", "$V_{\\mathrm{stim}}=0.90$ V (max speed)", cInk, "-"),
    ]:
        sub = dfVtc[dfVtc["label"] == key]
        ax.plot(sub["vin_V"], sub["quasi_potential_uW"], color=col, lw=1.3, ls=ls, label=lbl)
    ax.set_xlabel("Symmetric Ring Potential $V$ (V)")
    ax.set_ylabel("Quasi-Potential $E(V)=-\\int I_{\\mathrm{net}}\\,dV$ ($\\mu$W)")
    ax.set_xlim(0, 0.90)
    ax.set_title("True 1D Symmetric Quasi-Potential $E(V)$")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _clarityBox(ax, 0.04, 0.96, "Well minimum tracks $V_{\\mathrm{eq}}(V_{\\mathrm{stim}})$\n(stable in 1D diag, Hopf-unstable\nin 3D cyclic $Z_3$ subspace)", fontsize=4.5)
    _panelTag(ax, "d")

    _saveFig(fig, saveBase)
    return fig


def plotCat4SpectreVsOdeParity(
    dfD1a90: pd.DataFrame,
    ode1dStim: Dict[str, np.ndarray],
    dfVtc90: pd.DataFrame,
    odeVtc90: Dict[str, np.ndarray],
    dfNomCat3: pd.DataFrame,
    odeNomTraces: Dict[str, np.ndarray],
    odeNomCurrents: Dict[str, np.ndarray],
    dfFlqSummary: pd.DataFrame,
    odeFlqResults: Dict[str, Dict],
    saveBase: Optional[str] = None,
):
    """Plot Spectre vs Python 8-node ODE parity for equilibria, poles, branch currents, and Floquet decay."""
    applyPublicationStyle()
    fig = plt.figure(figsize=(7.5, 5.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.33)

    # (a) DC equilibrium branch parity (VDD = 0.90 V, Vdram = 0.90 V)
    ax = fig.add_subplot(gs[0, 0])
    _styleAx(ax)
    sp = dfD1a90[np.isclose(dfD1a90["v_dram_V"], 0.90)].sort_values("v_stim_V")
    vsSp = sp["v_stim_V"].values
    vsOd = ode1dStim["paramValues"]
    ax.plot(vsSp, sp["net1_eq_V"], color=cInk, lw=1.4, label="Spectre $V(\\mathrm{net1})_{\\mathrm{eq}}$")
    ax.plot(vsOd, ode1dStim["yEq"][:, 0], color=cSigBlue, lw=1.2, ls="--", label="ODE $V(\\mathrm{net1})_{\\mathrm{eq}}$")
    ax.plot(vsSp, sp["net8_eq_V"], color=cMuted, lw=1.4, label="Spectre $V_{\\mathrm{vgnd,eq}}$")
    ax.plot(vsOd, ode1dStim["yEq"][:, 3], color=cSigRust, lw=1.2, ls="--", label="ODE $V_{\\mathrm{vgnd,eq}}$")
    ax.set_xlabel("Stimulus Voltage $V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("DC Equilibrium Voltage (V)")
    ax.set_xlim(0, 0.90)
    ax.set_ylim(0, 0.92)
    ax.set_title("DC Equilibrium Continuation Parity")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "a")

    # (b) Dominant complex pole spectrum parity over 5 decades
    ax = fig.add_subplot(gs[0, 1])
    _styleAx(ax)
    ax.semilogy(vsSp, sp["alpha_dom_Hz"], color=cInk, lw=1.4, label="Spectre $\\alpha_{\\mathrm{dom}}$ (Hz)")
    ax.semilogy(vsOd, np.maximum(ode1dStim["alphaDomHz"], 1.0), color=cSigRust, lw=1.2, ls="--", label="ODE $\\alpha_{\\mathrm{dom}}$ (Hz)")
    ax.semilogy(vsSp, sp["omega_dom_Hz"], color=cSigBlue, lw=1.3, label="Spectre $\\mathrm{Im}(\\lambda)$ (Hz)")
    ax.semilogy(vsOd, np.maximum(ode1dStim["omegaDomHz"], 1.0), color=cSigGreen, lw=1.15, ls=":", label="ODE $\\mathrm{Im}(\\lambda)$ (Hz)")
    ax.set_xlabel("Stimulus Voltage $V_{\\mathrm{stim}}$ (V)")
    ax.set_ylabel("Linearized Eigenvalue (Hz)")
    ax.set_xlim(0, 0.90)
    ax.set_ylim(1e5, 2e11)
    ax.set_title("5-Decade Linearized Pole Spectrum Parity")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6)
    _panelTag(ax, "b")

    # (c) Single-cycle physical branch current waveforms at 0.90 V
    ax = fig.add_subplot(gs[1, 0])
    _styleAx(ax)
    tS = dfNomCat3["time"].values
    v1S = dfNomCat3["net1"].values
    mS = 0.5 * (v1S.max() + v1S.min())
    cs = [k for k in range(1, len(v1S)) if v1S[k - 1] < mS <= v1S[k]]
    ks0, ks1 = cs[-3], cs[-1]
    tsRel = (tS[ks0:ks1] - tS[ks0]) * 1e12

    tO = odeNomTraces["t"]
    v1O = odeNomTraces["v1"]
    mO = 0.5 * (v1O.max() + v1O.min())
    co = [k for k in range(1, len(v1O)) if v1O[k - 1] < mO <= v1O[k]]
    ko0, ko1 = co[-3], co[-1]
    toRel = (tO[ko0:ko1] - tO[ko0]) * 1e12

    ax.plot(tsRel, -dfNomCat3["M0:d"].values[ks0:ks1] * 1e6, color=cInk, lw=1.35, label="Spectre $I_{M0}$ (PMOS)")
    ax.plot(toRel, odeNomCurrents["iM0"][ko0:ko1] * 1e6, color=cSigBlue, lw=1.15, ls="--", label="ODE $I_{M0}$")
    ax.plot(tsRel, dfNomCat3["M1:d"].values[ks0:ks1] * 1e6, color=cMuted, lw=1.35, label="Spectre $I_{M1}$ (NMOS)")
    ax.plot(toRel, odeNomCurrents["iM1"][ko0:ko1] * 1e6, color=cSigRust, lw=1.15, ls="--", label="ODE $I_{M1}$")
    ax.set_xlabel("Cycle Time (ps)")
    ax.set_ylabel("Stage 1 Branch Current ($\\mu$A)")
    ax.set_xlim(0, 30)
    ax.set_ylim(-8, 79)
    ax.set_title("Stage 1 Transistor Current Parity ($V_{DD}=0.90$ V)", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.6, ncol=2)
    _panelTag(ax, "c", x=-0.16, y=1.08)

    # (d) Floquet contraction time constant tau_perp vs frequency
    ax = fig.add_subplot(gs[1, 1])
    _styleAx(ax)
    m90 = dfFlqSummary["vdd_V"].values > 0.70
    spF90 = dfFlqSummary.loc[m90, "freq_GHz"].values
    spT90 = dfFlqSummary.loc[m90, "tau_perp_ps"].values
    ordS = np.argsort(spF90)
    ax.loglog(spF90[ordS], spT90[ordS], color=cInk, marker="o", ms=4.3, lw=1.3, label="Spectre $\\tau_\\perp$ ($V_{DD}=0.90$ V)")
    spF60 = dfFlqSummary.loc[~m90, "freq_GHz"].values
    spT60 = dfFlqSummary.loc[~m90, "tau_perp_ps"].values
    ax.loglog(spF60, spT60, color=cSigGreen, marker="D", ms=4.8, ls="none", label="Spectre $\\tau_\\perp$ ($V_{DD}=0.60$ V)")
    odeF = [v["freqGhz"] for k, v in odeFlqResults.items() if "v90" in k]
    odeTau = [v["tauPerpPs"] for k, v in odeFlqResults.items() if "v90" in k]
    ordO = np.argsort(odeF)
    ax.loglog(np.array(odeF)[ordO], np.array(odeTau)[ordO], color=cSigRust, marker="s", ms=4.0, lw=1.2, ls="--", label="Python ODE $\\tau_\\perp$ ($0.90$ V)")
    fg = np.logspace(np.log10(1.5), np.log10(80), 50)
    ax.loglog(fg, 100.0 / fg, color=cSigBlue2, lw=0.95, ls=":", label="Ref: $\\tau_\\perp = 0.10\\,T$")
    ax.set_xlabel("Oscillation Frequency $f_{\\mathrm{ring}}$ (GHz)")
    ax.set_ylabel("Transverse Contraction Time $\\tau_\\perp$ (ps)")
    ax.set_title("Floquet Orbital Contraction Scaling ($\\tau_\\perp \\propto T$)", pad=7)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=cGrid, fontsize=4.5)
    _panelTag(ax, "d", x=-0.16, y=1.08)

    _saveFig(fig, saveBase)
    return fig
