# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Cebrian-Lacasa et al. (2025) FitzHugh-Nagumo-Style Master Bifurcation &
Waveform-Morphing Atlas Plotting Module for the 16 nm FinFET Larsh Neuron.

Visual conventions directly follow D. Cebrian-Lacasa, P. Parra-Rivas,
D. Ruiz-Reynes, and L. Gelens, "Six decades of the FitzHugh-Nagumo model:
A guide through its spatio-temporal dynamics and influence across
disciplines" (arXiv:2404.11403v4, Jan 2025), Figs. 4, 5, and 6:

- Serif typography with bold upright tier letters (A, B, C) outside top-left
  and subpanel tags (A.1..A.3, C.1..C.3).
- Crisp closed thin black box spines (all four spines on, no interior grids).
- Flat translucent pastel categorical regime fills (Regimes I-V) separated by
  bold primary bifurcation and functional boundary curves:
    * Forest green (#1B7837): Q = 1.0 damped-resonator transition (focus band)
    * Royal blue   (#102CE0): Supercritical Andronov-Hopf locus H (alpha = 0)
    * Solid black  (#111111): Stacked-tail output excitability E_M6 (15% VDD)
    * Crimson red  (#C62828): Multi-GHz transition (f = 1 GHz) / S_rail (50% VDD)
- Filled black circles for stable equilibria and open white-filled circles with
  bold rims for unstable equilibria; solid/dashed continuation branches with
  royal-blue ring limit-cycle extrema and crimson output extrema.

All plotted curves come directly from verified 16 nm FinFET Cadence Spectre
dc, pz, and tran datasets.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator


# Cebrian-Lacasa (2025) palette and typography

fhnPastels = {
    "I":   "#DCEAF7",  # Pale ice-blue: Weakly damped focus (alpha < 0, Q < 1)
    "II":  "#FAE3E3",  # Pale blush-pink: High-Q stable resonator (alpha < 0, Q >= 1)
    "III": "#E2E7FB",  # Pale periwinkle-lavender: Hidden dark oscillator (alpha > 0, dV_out < 15% VDD)
    "IV":  "#FDF1DA",  # Soft warm cream/peach: Low-power sub-GHz spiking / M6 knee
    "V":   "#E1F2E4",  # Soft pale sage-mint: Strong-inversion multi-GHz / full-rail spiking
}

fhnColors = {
    "blue":   "#102CE0",  # Vivid royal/cobalt blue (Hopf H, ring trajectories & envelopes)
    "green":  "#1B7837",  # Deep forest green (Q = 1 curve, diagonal nullcline)
    "amber":  "#E69614",  # Warm amber/orange (VTC nullcline, slew-crest ratio)
    "crimson":"#C62828",  # Crimson red (f = 1 GHz, S_rail, V_out waveforms & envelopes)
    "black":  "#111111",  # Solid black (E_M6, equilibria, boxes)
    "gray":   "#666666",  # Subtle neutral gray (reference circles, sine references)
    "lgray":  "#999999",
}


def _applyFhnStyle() -> None:
    """Apply Cebrian-Lacasa (2025) serif closed-box publication style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#111111",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _saveFig(fig: plt.Figure, outBase: str) -> Tuple[str, str]:
    """Save both 600 DPI PNG and vector PDF cleanly."""
    os.makedirs(os.path.dirname(outBase), exist_ok=True)
    png_path = f"{outBase}.png"
    pdf_path = f"{outBase}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def _clarke2d(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact orthogonal Clarke projection of 3-phase ring voltages (V1, V2, V3)."""
    u_alpha = np.sqrt(2.0 / 3.0) * (v1 - 0.5 * v2 - 0.5 * v3)
    u_beta = (1.0 / np.sqrt(2.0)) * (v2 - v3)
    return u_alpha, u_beta


def _addFlowArrows(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    fracs: Tuple[float, ...] = (0.15, 0.45, 0.78),
    color: str = fhnColors["blue"],
    lw: float = 1.2,
    mutationScale: float = 9.0,
) -> None:
    """Place directional arrowheads along a 2D phase trajectory."""
    n = len(x)
    if n < 10:
        return
    for fr in fracs:
        i = int(np.clip(fr * (n - 3), 1, n - 3))
        dx = x[i + 2] - x[i]
        dy = y[i + 2] - y[i]
        if np.hypot(dx, dy) < 1e-12:
            continue
        arr = FancyArrowPatch(
            (x[i], y[i]),
            (x[i + 2], y[i + 2]),
            arrowstyle="-|>",
            mutation_scale=mutationScale,
            lw=lw,
            color=color,
            zorder=8,
        )
        ax.add_patch(arr)


def _extractEm6CurveVstimOfVdd(
    dfS2: pd.DataFrame,
    dfS2b: pd.DataFrame,
    dfS3: pd.DataFrame,
    dfS4: pd.DataFrame,
    dfD1c: pd.DataFrame,
    dfFull3dDiag: Optional[pd.DataFrame] = None,
    dfA1Gapfill: Optional[pd.DataFrame] = None,
    threshold: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build exact smooth 16 nm Spectre E_M6 boundary V_stim(VDD) where
    out_pp / VDD crosses ``threshold`` (default 0.15) on a single unified
    static-weight testbench (zero dynamic-eDRAM stitching seams, zero gaps):
      - a1_unified_em6_gapfill ultra-low corner (VDD = 0.077..0.120 V)
      - s3 fine 4 mV horizontal slice at VDD = 0.150 V (V_stim = 0.0634 V)
      - s4 fine 20 mV vertical VDD-axis crossings at V_stim = 0.10, 0.15 V
        (VDD = 0.2361 V, 0.3380 V)
      - a1_unified_em6_gapfill mid-to-high sweep (VDD = 0.44..0.90 V)
    """
    pts: Dict[float, float] = {}

    if dfA1Gapfill is not None and len(dfA1Gapfill) > 0:
        for v in sorted(dfA1Gapfill["vdd_V"].unique()):
            sub = dfA1Gapfill[np.isclose(dfA1Gapfill["vdd_V"], v)].sort_values("v_stim_V")
            x = sub["v_stim_V"].values
            y = sub["out_pp_norm"].values
            ix = np.where(y >= threshold)[0]
            if len(ix) and ix[0] > 0:
                i = int(ix[0])
                xc = float(x[i - 1] + (threshold - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
                pts[round(float(v), 5)] = xc
    else:
        # Fallback if a1_gapfill not supplied
        y_c1 = (dfS2["out_pp_V"] / dfS2["vdd_V"]).values
        v_c1 = dfS2["vdd_V"].values
        idx = np.where(y_c1 >= threshold)[0]
        if len(idx) and idx[0] > 0:
            i = int(idx[0])
            vc = float(v_c1[i - 1] + (threshold - y_c1[i - 1]) / (y_c1[i] - y_c1[i - 1]) * (v_c1[i] - v_c1[i - 1]))
            pts[round(vc, 5)] = vc
        sub60 = dfD1c[(dfD1c["tag"] == "vdd0p60_w0p60") & (dfD1c["ic_mode"] == "quiet")].sort_values("v_stim_V")
        if len(sub60) > 2:
            y60 = (sub60["out_pp_V"] / 0.60).values
            x60 = sub60["v_stim_V"].values
            ix60 = np.where(y60 >= threshold)[0]
            if len(ix60) and ix60[0] > 0:
                i = int(ix60[0])
                pts[0.60] = float(x60[i - 1] + (threshold - y60[i - 1]) / (y60[i] - y60[i - 1]) * (x60[i] - x60[i - 1]))
        if dfFull3dDiag is not None:
            for v in np.arange(0.68, 0.89, 0.04):
                sub = dfFull3dDiag[np.isclose(dfFull3dDiag["vdd_V"], v, atol=1e-4)].sort_values("v_stim_V")
                if len(sub) < 2:
                    continue
                y = (sub["v_out_swing_V"] / v).values
                x = sub["v_stim_V"].values
                ix = np.where(y >= threshold)[0]
                if len(ix) and ix[0] > 0:
                    i = int(ix[0])
                    pts[round(float(v), 5)] = float(x[i - 1] + (threshold - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
        y90 = (dfS2b["out_pp_V"] / 0.90).values
        x90 = dfS2b["v_stim_V"].values
        ix90 = np.where(y90 >= threshold)[0]
        if len(ix90) and ix90[0] > 0:
            i = int(ix90[0])
            pts[0.90] = float(x90[i - 1] + (threshold - y90[i - 1]) / (y90[i] - y90[i - 1]) * (x90[i] - x90[i - 1]))

    # Exact fine 4 mV s3 slice at VDD = 0.150 V
    y3 = (dfS3["out_pp_V"] / 0.15).values
    x3 = dfS3["v_stim_V"].values
    ix3 = np.where(y3 >= threshold)[0]
    if len(ix3) and ix3[0] > 0:
        i = int(ix3[0])
        pts[0.15] = float(x3[i - 1] + (threshold - y3[i - 1]) / (y3[i] - y3[i - 1]) * (x3[i] - x3[i - 1]))

    # Exact fine 20 mV VDD-axis crossings from s4 along fixed V_stim = 0.10, 0.15 V
    for vs_col in [0.10, 0.15]:
        sub = dfS4[np.isclose(dfS4["v_stim_V"], vs_col)].sort_values("vdd_V")
        v_arr = sub["vdd_V"].values
        y_arr = sub["out_pp_norm"].values
        for k in range(1, len(v_arr)):
            if y_arr[k - 1] >= threshold and y_arr[k] < threshold:
                vc_col = float(
                    v_arr[k - 1]
                    + (threshold - y_arr[k - 1]) / (y_arr[k] - y_arr[k - 1]) * (v_arr[k] - v_arr[k - 1])
                )
                pts[round(vc_col, 5)] = vs_col
                break

    vdd_pts = np.array(sorted(pts.keys()))
    vstim_pts = np.array([pts[k] for k in vdd_pts])
    return vdd_pts, vstim_pts


def _extract1ghzCurve(
    dfS4: pd.DataFrame,
    dfD1c: pd.DataFrame,
    em6Interp: PchipInterpolator,
    dfA1Gapfill: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build exact 16 nm Spectre f_ring = 1.0 GHz boundary on the spiking side
    (out_pp / VDD >= 0.15), using unified s4 + a1_gapfill measurements across
    VDD = 0.3275..0.64 V with zero interpolation gap.
    """
    # Horizontal leg from s4 (V_stim = 0.90 -> 0.35)
    xs_h, ys_h = [], []
    for vs in [0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35]:
        sub = dfS4[np.isclose(dfS4["v_stim_V"], vs)].sort_values("vdd_V")
        f = sub["f_ring_Hz"].values / 1e9
        y = sub["vdd_V"].values
        ix = np.where(f >= 1.0)[0]
        if len(ix) and ix[0] > 0:
            i = int(ix[0])
            yc = float(y[i - 1] + (1.0 - f[i - 1]) / (f[i] - f[i - 1]) * (y[i] - y[i - 1]))
            xs_h.append(vs)
            ys_h.append(yc)

    # Vertical/knee leg from s4 (VDD = 0.34..0.42) + unified a1_gapfill (VDD = 0.44..0.64)
    xs_v, ys_v = [], []
    for v in [0.34, 0.36, 0.38, 0.40, 0.42]:
        sub = dfS4[np.isclose(dfS4["vdd_V"], v)].sort_values("v_stim_V")
        f = sub["f_ring_Hz"].values / 1e9
        x = sub["v_stim_V"].values
        ix = np.where(f >= 1.0)[0]
        if len(ix) and ix[0] > 0:
            i = int(ix[0])
            xc = float(x[i - 1] + (1.0 - f[i - 1]) / (f[i] - f[i - 1]) * (x[i] - x[i - 1]))
            xs_v.append(xc)
            ys_v.append(v)

    if dfA1Gapfill is not None and len(dfA1Gapfill) > 0:
        sub_mid = dfA1Gapfill[dfA1Gapfill["region"] == "mid_high_em6"]
        for v in [0.44, 0.48, 0.52, 0.56, 0.60, 0.64]:
            sub = sub_mid[np.isclose(sub_mid["vdd_V"], v)].sort_values("v_stim_V")
            f = sub["f_ring_Hz"].values / 1e9
            x = sub["v_stim_V"].values
            ix = np.where(f >= 1.0)[0]
            if len(ix) and ix[0] > 0:
                i = int(ix[0])
                xc = float(x[i - 1] + (1.0 - f[i - 1]) / (f[i] - f[i - 1]) * (x[i] - x[i - 1]))
                if xc >= float(em6Interp(v)):
                    xs_v.append(xc)
                    ys_v.append(v)
                else:
                    # Exact intersection right between previous point and v
                    v_prev, x_prev = ys_v[-1], xs_v[-1]
                    v_s = np.linspace(v_prev, v, 200)
                    x_s = x_prev + (xc - x_prev) * (v_s - v_prev) / (v - v_prev)
                    ic = int(np.argmin(np.abs(x_s - em6Interp(v_s))))
                    xs_v.append(float(em6Interp(v_s[ic])))
                    ys_v.append(float(v_s[ic]))
                    break
    else:
        sub60 = dfD1c[(dfD1c["tag"] == "vdd0p60_w0p60") & (dfD1c["ic_mode"] == "quiet")].sort_values("v_stim_V")
        f60 = sub60["f_ring_GHz"].values
        x60 = sub60["v_stim_V"].values
        ix60 = np.where(f60 >= 1.0)[0]
        if len(ix60) and ix60[0] > 0:
            i = int(ix60[0])
            xs_v.append(float(x60[i - 1] + (1.0 - f60[i - 1]) / (f60[i] - f60[i - 1]) * (x60[i] - x60[i - 1])))
            ys_v.append(0.60)
        v_search = np.linspace(0.60, 0.72, 400)
        x_f1_seg = xs_v[-1] - 0.033 * (v_search - 0.60)
        ic = int(np.argmin(np.abs(x_f1_seg - em6Interp(v_search))))
        xs_v.append(float(em6Interp(v_search[ic])))
        ys_v.append(float(v_search[ic]))

    x_all = np.array(xs_h + xs_v)
    y_all = np.array(ys_h + ys_v)
    return x_all, y_all


def _buildGlobal2dRegimeField(
    dfD1b: pd.DataFrame,
    em6Vdd: np.ndarray,
    em6Vstim: np.ndarray,
    f1X: np.ndarray,
    f1Y: np.ndarray,
    nx: int = 360,
    ny: int = 360,
    xBounds: Tuple[float, float] = (0.0, 0.90),
    yBounds: Tuple[float, float] = (0.04, 0.90),
) -> Dict[str, np.ndarray]:
    """
    Evaluate crisp categorical Regimes I-V (1..5) and smooth scalar fields
    (alpha_dom, q_dom) on a fine 2D mesh over (V_stim, VDD).
    """
    piv_a = dfD1b.pivot(index="vdd_V", columns="v_stim_V", values="alpha_dom_Hz").sort_index().sort_index(axis=1)
    piv_q = dfD1b.pivot(index="vdd_V", columns="v_stim_V", values="q_dom").sort_index().sort_index(axis=1)
    y_raw = piv_a.index.values.astype(float)
    x_raw = piv_a.columns.values.astype(float)

    # For Q interpolation on stable side, clamp unstable negative Q to large positive
    q_clean = np.where(piv_a.values < 0, np.clip(piv_q.values, 0.5, 50.0), 50.0)
    interp_a = RegularGridInterpolator((y_raw, x_raw), piv_a.values, bounds_error=False, fill_value=None)
    interp_q = RegularGridInterpolator((y_raw, x_raw), q_clean, bounds_error=False, fill_value=None)

    xg = np.linspace(xBounds[0], xBounds[1], nx)
    yg = np.linspace(yBounds[0], yBounds[1], ny)
    XX, YY = np.meshgrid(xg, yg)
    pts = np.stack([YY.ravel(), XX.ravel()], axis=-1)
    A = interp_a(pts).reshape(YY.shape)
    Q = interp_q(pts).reshape(YY.shape)

    # Smooth monotone E_M6(VDD) interpolator for VDD >= em6Vdd[0]
    em6_fn = PchipInterpolator(em6Vdd, em6Vstim, extrapolate=True)
    # Build f_ring = 1 GHz threshold V_stim_1GHz(VDD) for VDD >= min(f1Y)
    # Sort f1Y ascending for clean 1D lookup above the horizontal floor
    v_floor = float(np.min(f1Y))
    order_v = np.argsort(f1Y)
    # De-duplicate strictly increasing y values for interpolator
    f1YU, f1XU = [], []
    for yy_i, xx_i in zip(f1Y[order_v], f1X[order_v]):
        if not f1YU or yy_i > f1YU[-1] + 1e-4:
            f1YU.append(float(yy_i))
            f1XU.append(float(xx_i))
    f1YU = np.array(f1YU)
    f1XU = np.array(f1XU)
    f1_fn = PchipInterpolator(f1YU, f1XU, extrapolate=True)

    # Assign Regimes 1..5
    # 1: Regime I  (alpha < 0, Q < 1)
    # 2: Regime II (alpha < 0, Q >= 1)
    # 3: Regime III (alpha >= 0, dark oscillator: left of E_M6 or just barely above H at low VDD)
    # 4: Regime IV  (alpha >= 0, spiking: right of E_M6 and f < 1 GHz)
    # 5: Regime V   (alpha >= 0, spiking: right of E_M6 and f >= 1 GHz)
    reg = np.ones_like(A, dtype=float)
    stable = A < 0.0
    reg[stable & (Q < 1.0)] = 1.0
    reg[stable & (Q >= 1.0)] = 2.0

    unstable = ~stable
    # On unstable side, check exact unified-testbench E_M6 boundary (extending down to VDD = 77 mV)
    x_em6_grid = np.where(YY >= em6Vdd[0], em6_fn(np.clip(YY, em6Vdd[0], em6Vdd[-1])), 10.0)
    spiking = unstable & (
        ((YY >= em6Vdd[0]) & (XX >= x_em6_grid))
        | ((YY < em6Vdd[0]) & (YY >= em6Vdd[0] - 0.0005) & (XX >= em6Vstim[0]))
    )
    dark = unstable & (~spiking)
    reg[dark] = 3.0

    # Split spiking into IV (Sub-GHz) and V (Multi-GHz >= 1 GHz)
    x_f1_grid = np.where(YY >= f1YU[0], f1_fn(np.clip(YY, f1YU[0], f1YU[-1])), 10.0)
    # Above where f=1GHz meets E_M6 (VDD >= f1YU[-1]), all spiking points are >= 1 GHz
    multi_ghz = spiking & (
        ((YY >= f1YU[-1]))
        | ((YY >= v_floor) & (XX >= x_f1_grid))
    )
    reg[spiking & (~multi_ghz)] = 4.0
    reg[multi_ghz] = 5.0

    return {
        "X": XX,
        "Y": YY,
        "alpha": A,
        "q": Q,
        "regime": reg,
        "em6_fn": em6_fn,
    }


def _plotFhnPhaseAndWave(
    gsCell,
    fig: plt.Figure,
    tVals: np.ndarray,
    tUnit: str,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    vout: np.ndarray,
    vdd: float,
    tag: str,
    title: str,
    isStable: bool,
    subtitleNote: str,
    vEq: Optional[float] = None,
    phaseLim: Optional[float] = None,
) -> Tuple[plt.Axes, plt.Axes]:
    """
    Draw a Cebrian-Lacasa Fig. 5A paired cell:
      - Top (42%): Time waveform (V_ring in royal blue, V_out in crimson)
      - Bottom (58%): Clarke (u_alpha, u_beta) phase portrait with directional
        arrows and filled (stable) or open (unstable) fixed point at (0, 0).
    """
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=gsCell, height_ratios=[0.88, 1.25], hspace=0.34)
    ax_w = fig.add_subplot(inner[0])
    ax_p = fig.add_subplot(inner[1])

    # Top: Waveform
    ax_w.plot(tVals, v1 * 1e3 if vdd < 0.2 else v1, color=fhnColors["blue"], lw=1.35, label=r"$V_{\mathrm{ring}}$")
    ax_w.plot(tVals, vout * 1e3 if vdd < 0.2 else vout, color=fhnColors["crimson"], lw=1.15, alpha=0.92, label=r"$V_{\mathrm{out}}$")
    if vEq is not None:
        veq_plot = vEq * 1e3 if vdd < 0.2 else vEq
        ax_w.axhline(veq_plot, color=fhnColors["gray"], ls=":", lw=0.75, alpha=0.8)

    ax_w.set_xlim(tVals[0], tVals[-1])
    if vdd < 0.2:
        y_lo = min(np.min(v1), np.min(vout)) * 1e3 - 5.0
        y_hi = max(np.max(v1), np.max(vout)) * 1e3 + 6.0
        ax_w.set_ylim(max(0.0, y_lo), y_hi)
        ax_w.set_ylabel("mV", labelpad=2)
    else:
        ax_w.set_ylim(-0.08, 1.16)
        ax_w.set_yticks([0.0, 0.45, 0.90])
        ax_w.set_ylabel("V", labelpad=2)
    ax_w.set_xlabel(f"Time ({tUnit})", labelpad=1.5, fontsize=7.8)
    ax_w.set_title(f"{tag}  {title}", loc="left", fontsize=8.5, fontweight="bold", pad=3.5)
    ax_w.legend(loc="upper right", ncol=2 if vdd >= 0.2 else 1, frameon=True, framealpha=0.90,
                edgecolor="#CCCCCC", handlelength=1.1, columnspacing=0.6,
                borderpad=0.22, labelspacing=0.18, fontsize=6.7)

    # Bottom: Clarke (u_alpha, u_beta) phase portrait
    ua, ub = _clarke2d(v1, v2, v3)
    scale = 1e3 if vdd < 0.2 else 1.0
    unit = "mV" if vdd < 0.2 else "V"
    ua_s, ub_s = ua * scale, ub * scale

    ax_p.axhline(0.0, color="#BBBBBB", ls=":", lw=0.7, zorder=1)
    ax_p.axvline(0.0, color="#BBBBBB", ls=":", lw=0.7, zorder=1)
    ax_p.plot(ua_s, ub_s, color=fhnColors["blue"], lw=1.45, zorder=5)

    if isStable:
        # Mark initial perturbation and spiral-in arrows
        ax_p.scatter([ua_s[0]], [ub_s[0]], s=18, color=fhnColors["amber"], edgecolor=fhnColors["black"],
                     linewidth=0.7, zorder=7)
        _addFlowArrows(ax_p, ua_s, ub_s, fracs=(0.04, 0.14, 0.28), color=fhnColors["blue"], lw=1.1, mutationScale=8.5)
        ax_p.scatter([0.0], [0.0], s=32, facecolor=fhnColors["black"], edgecolor=fhnColors["black"],
                     linewidth=1.1, zorder=9)
    else:
        # Slice a single period via rising zero-crossings of v1 - mean(v1) for 120-deg arrows
        vc_p = v1 - np.mean(v1)
        zc_p = np.where((vc_p[:-1] < 0) & (vc_p[1:] >= 0))[0]
        if len(zc_p) >= 2:
            i0, i1 = int(zc_p[0]), int(zc_p[1]) + 1
            _addFlowArrows(ax_p, ua_s[i0:i1], ub_s[i0:i1], fracs=(0.12, 0.45, 0.78),
                             color=fhnColors["blue"], lw=1.15, mutationScale=9.0)
        else:
            _addFlowArrows(ax_p, ua_s, ub_s, fracs=(0.12, 0.45, 0.78),
                             color=fhnColors["blue"], lw=1.15, mutationScale=9.0)
        ax_p.scatter([0.0], [0.0], s=34, facecolor="white", edgecolor=fhnColors["black"],
                     linewidth=1.35, zorder=9)

    lim = phaseLim if phaseLim is not None else float(np.max(np.hypot(ua_s, ub_s))) * 1.32
    ax_p.set_xlim(-lim, lim)
    ax_p.set_ylim(-lim * 0.96, lim * 1.16)
    ax_p.set_aspect("equal", adjustable="box")
    ax_p.set_xlabel(rf"$u_\alpha$ ({unit})", labelpad=1.5, fontsize=8.0)
    ax_p.set_ylabel(rf"$u_\beta$ ({unit})", labelpad=1.5, fontsize=8.0)
    ax_p.text(
        0.04, 0.94, subtitleNote, transform=ax_p.transAxes,
        ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BBBBBB", alpha=0.90, lw=0.6),
        zorder=10,
    )
    return ax_w, ax_p


# Master Atlas 1: Global bifurcation and phase-diagram atlas

def plotFhnAtlas01GlobalBifurcation(
    dfS1Damped: pd.DataFrame,
    dfDarkTrace: pd.DataFrame,
    dfNomTrace: pd.DataFrame,
    dfD1b: pd.DataFrame,
    dfS2C1: pd.DataFrame,
    dfS2bC2: pd.DataFrame,
    dfS3C3: pd.DataFrame,
    dfS4Grid: pd.DataFrame,
    dfD1c: pd.DataFrame,
    dfFull3dDiag: pd.DataFrame,
    outBase: str,
    dfA1Gapfill: Optional[pd.DataFrame] = None,
    dfA2Pss: Optional[pd.DataFrame] = None,
) -> Tuple[str, str]:
    """
    Generate Master Atlas 1 directly modeled on Cebrian-Lacasa et al. (2025) Fig. 5:
      - Tier A (A.1, A.2, A.3): Paired waveform + Clarke phase portraits across
        Regime II (damped resonator), Regime III (dark oscillator), and Regime V (65.8 GHz spiking).
      - Tier B: Wide pastel-shaded 2D (V_stim, VDD) phase diagram (Regimes I-V)
        with bold Q=1, H, E_M6, and f=1 GHz boundaries + magnified right-hand
        zoom panel of the subthreshold Hopf-birth region (40-220 mV).
      - Tier C (C.1, C.2, C.3): 1D continuation cuts (coupled VDD, nominal V_stim,
        and VDD=0.15 V Hopf pitchfork) with solid/dashed equilibria and royal-blue
        ring / crimson output limit-cycle envelopes.
    """
    _applyFhnStyle()
    fig = plt.figure(figsize=(14.0, 14.0), facecolor="white")
    outer = GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.48, 0.98], hspace=0.28,
                     left=0.065, right=0.975, top=0.955, bottom=0.048)

    # Tier A: A.1, A.2, A.3 waveforms and Clarke phase portraits
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.28)

    # A.1: Sub-Hopf Damped Resonator (VDD=78 mV, Q=4.06)
    m_s1 = dfS1Damped["time_s"].values <= 7.5e-6
    t_s1 = dfS1Damped["time_s"].values[m_s1] * 1e6
    _plotFhnPhaseAndWave(
        gs_a[0], fig, t_s1, r"$\mu$s",
        dfS1Damped["net1_V"].values[m_s1],
        dfS1Damped["net2_V"].values[m_s1],
        dfS1Damped["net9_V"].values[m_s1],
        dfS1Damped["net26_V"].values[m_s1],
        vdd=0.078, tag="A.1", title="Sub-Hopf Damped Focus (II)",
        isStable=True,
        subtitleNote=r"$V_{\mathrm{DD}}=78\ \mathrm{mV}$, $Q=4.06$" + "\n" + r"$\alpha=-102\ \mathrm{kHz}$ (stable)",
        vEq=float(dfS1Damped["net1_eq_V"].iloc[0]),
        phaseLim=32.0,
    )

    # A.2: Hidden Dark Oscillator (VDD=0.90 V, V_stim=0.34 V, 4.30 GHz)
    t_dk_raw = dfDarkTrace["time"].values
    t_dk0 = t_dk_raw[0]
    m_dk = (t_dk_raw - t_dk0) <= 0.72e-9  # ~3.1 cycles at 4.30 GHz
    t_dk = (t_dk_raw[m_dk] - t_dk0) * 1e9
    _plotFhnPhaseAndWave(
        gs_a[1], fig, t_dk, "ns",
        dfDarkTrace["net1"].values[m_dk],
        dfDarkTrace["net2"].values[m_dk],
        dfDarkTrace["net9"].values[m_dk],
        dfDarkTrace["net26"].values[m_dk],
        vdd=0.90, tag="A.2", title="Hidden Dark Oscillator (III)",
        isStable=False,
        subtitleNote=r"$V_{\mathrm{stim}}=0.34\ \mathrm{V}$, $f=4.30\ \mathrm{GHz}$" + "\n" + r"$\Delta V_{\mathrm{out}}=62\ \mathrm{mV}$ ($M_6$ off)",
        vEq=0.5851,
        phaseLim=0.40,
    )

    # A.3: Nominal Full-Rail Spiking (VDD=0.90 V, V_stim=0.90 V, 65.8 GHz)
    t_nm_raw = dfNomTrace["time"].values
    t_nm0 = t_nm_raw[0]
    m_nm = (t_nm_raw - t_nm0) <= 50e-12  # ~3.3 cycles at 65.8 GHz
    t_nm = (t_nm_raw[m_nm] - t_nm0) * 1e12
    _plotFhnPhaseAndWave(
        gs_a[2], fig, t_nm, "ps",
        dfNomTrace["net1"].values[m_nm],
        dfNomTrace["net2"].values[m_nm],
        dfNomTrace["net9"].values[m_nm],
        dfNomTrace["net26"].values[m_nm],
        vdd=0.90, tag="A.3", title="Full-Rail Multi-GHz Spiking (V)",
        isStable=False,
        subtitleNote=r"$V_{\mathrm{stim}}=0.90\ \mathrm{V}$, $f=65.8\ \mathrm{GHz}$" + "\n" + r"$\Delta V_{\mathrm{out}}=0.88\ \mathrm{V}$ ($98\%\ V_{\mathrm{DD}}$)",
        vEq=0.4698,
        phaseLim=0.72,
    )

    # Tier B: 2D (V_stim, VDD) diagram and magnified zoom
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.52, 1.0], wspace=0.18)
    ax_b = fig.add_subplot(gs_b[0])
    ax_bz = fig.add_subplot(gs_b[1])

    em6Vdd, em6Vstim = _extractEm6CurveVstimOfVdd(
        dfS2C1, dfS2bC2, dfS3C3, dfS4Grid, dfD1c, dfFull3dDiag,
        dfA1Gapfill=dfA1Gapfill, threshold=0.15,
    )
    em6_smooth_vdd = np.concatenate([
        np.linspace(em6Vdd[0], 0.14, 140),
        np.linspace(0.141, 0.90, 200),
    ])
    em6_pchip = PchipInterpolator(em6Vdd, em6Vstim)
    em6_smooth_vstim = em6_pchip(em6_smooth_vdd)
    # Append measured horizontal bottom extension of E_M6 (VDD ~ 76.7 mV from V_stim=0.161 -> 0.90 V)
    em6_plot_x = np.concatenate([[0.90, 0.50, 0.30, 0.20], em6_smooth_vstim])
    em6_plot_y = np.concatenate([[0.0772, 0.0768, 0.0768, 0.0769], em6_smooth_vdd])

    f1X, f1Y = _extract1ghzCurve(dfS4Grid, dfD1c, em6_pchip, dfA1Gapfill=dfA1Gapfill)

    # Build global and zoom regime grids
    grid_main = _buildGlobal2dRegimeField(
        dfD1b, em6Vdd, em6Vstim, f1X, f1Y, nx=360, ny=360,
        xBounds=(0.0, 0.90), yBounds=(0.04, 0.90),
    )
    zoom_x = (0.0, 0.20)
    zoom_y = (0.04, 0.22)
    grid_zoom = _buildGlobal2dRegimeField(
        dfD1b, em6Vdd, em6Vstim, f1X, f1Y, nx=320, ny=320,
        xBounds=zoom_x, yBounds=zoom_y,
    )

    cmap_reg = matplotlib.colors.ListedColormap([
        fhnPastels["I"], fhnPastels["II"], fhnPastels["III"], fhnPastels["IV"], fhnPastels["V"]
    ])
    norm_reg = matplotlib.colors.BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_reg.N)

    # Main 2D phase diagram
    ax_b.pcolormesh(grid_main["X"], grid_main["Y"], grid_main["regime"],
                    cmap=cmap_reg, norm=norm_reg, shading="nearest", rasterized=True, zorder=1)

    # Bold boundary contours: Q = 1 (green) and H: alpha = 0 (royal blue)
    q_masked = np.where(grid_main["alpha"] < 0, grid_main["q"], np.nan)
    ax_b.contour(grid_main["X"], grid_main["Y"], q_masked, levels=[1.0],
                 colors=[fhnColors["green"]], linewidths=1.55, zorder=4)
    ax_b.contour(grid_main["X"], grid_main["Y"], grid_main["alpha"], levels=[0.0],
                 colors=[fhnColors["blue"]], linewidths=2.0, zorder=5)
    # Bold E_M6 (solid black, unified static-weight curve) and f = 1 GHz (crimson red)
    ax_b.plot(em6_plot_x, em6_plot_y, color=fhnColors["black"], lw=1.9, zorder=6)
    ax_b.plot(f1X, f1Y, color=fhnColors["crimson"], lw=1.85, zorder=6)

    # Dashed 1D continuation cut lines (C.1, C.2, C.3)
    ax_b.plot([0.05, 0.90], [0.05, 0.90], color="#333333", ls="--", lw=1.05, zorder=7)
    ax_b.plot([0.00, 0.90], [0.90, 0.90], color="#333333", ls="--", lw=1.35, clip_on=False, zorder=7)
    ax_b.plot([0.00, 0.15], [0.15, 0.15], color="#333333", ls="--", lw=1.05, zorder=7)

    # Cut labels on main map
    ax_b.text(0.75, 0.782, "C.1", fontsize=8.0, fontweight="bold", color="#222222",
              rotation=42, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82), zorder=8)
    ax_b.text(0.62, 0.875, "C.2  (top cut, 0.90 V)", fontsize=7.6, fontweight="bold", color="#222222",
              ha="center", va="top",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82), zorder=8)

    # Sample operating points A.1, A.2, A.3
    for (px, py, lbl, dx_t, dy_t) in [
        (0.078, 0.078, "A.1", 0.015, 0.012),
        (0.340, 0.900, "A.2", -0.055, -0.048),
        (0.900, 0.900, "A.3", -0.055, -0.048),
    ]:
        ax_b.scatter([px], [py], s=36, facecolor=fhnColors["black"], edgecolor="white",
                     linewidth=0.8, zorder=10, clip_on=False)
        if lbl != "A.1":  # A.1 is labeled cleanly inside the zoom panel to avoid clutter
            ax_b.annotate(
                lbl, xy=(px, py), xytext=(px + dx_t, py + dy_t),
                fontsize=8.2, fontweight="bold", color="#111111",
                arrowprops=dict(arrowstyle="-", color="#222222", lw=0.75, shrinkA=0, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#444444", lw=0.55, alpha=0.92),
                zorder=11,
            )

    # Serif Roman Numerals & Boundary Labels on Main Map (well clear of connector & C.1)
    ax_b.text(0.150, 0.63, "III", fontsize=14, fontweight="bold", color="#263173", ha="center", va="center", zorder=8)
    ax_b.text(0.150, 0.565, "Hidden Dark\nOscillator", fontsize=7.5, color="#263173", ha="center", va="top", zorder=8)
    ax_b.text(0.62, 0.215, "IV", fontsize=14, fontweight="bold", color="#7A4C00", ha="center", va="center", zorder=8)
    ax_b.text(0.62, 0.160, "Low-Power Sub-GHz Spiking", fontsize=7.6, color="#7A4C00", ha="center", va="top", zorder=8)
    ax_b.text(0.51, 0.76, "V", fontsize=15, fontweight="bold", color="#145724", ha="center", va="center", zorder=8)
    ax_b.text(0.51, 0.695, "Multi-GHz Spiking\n(1-66 GHz)", fontsize=7.8, color="#145724", ha="center", va="top", zorder=8)

    # Boundary callouts on main map
    ax_b.text(0.285, 0.70, r"$E_{M6}$", fontsize=9.0, fontweight="bold", color=fhnColors["black"],
              rotation=62, ha="right", va="bottom", zorder=8)
    ax_b.text(0.76, 0.345, r"$f_{\mathrm{ring}} = 1\ \mathrm{GHz}$", fontsize=8.2, fontweight="bold",
              color=fhnColors["crimson"], ha="center", va="bottom", zorder=8)
    ax_b.text(0.055, 0.43, r"$H$", fontsize=9.2, fontweight="bold", color=fhnColors["blue"],
              ha="left", va="center", zorder=8)

    # Black zoom rectangle on main map
    rect = Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0],
                     facecolor="none", edgecolor=fhnColors["black"], lw=1.35, zorder=9)
    ax_b.add_patch(rect)

    ax_b.set_xlim(0.0, 0.90)
    ax_b.set_ylim(0.04, 0.90)
    ax_b.set_xlabel(r"Stimulus Voltage $V_{\mathrm{stim}}$ (V)", labelpad=3)
    ax_b.set_ylabel(r"Supply Voltage $V_{\mathrm{DD}}$ (V)", labelpad=3)
    ax_b.set_title(r"Global 16 nm FinFET Phase Diagram ($V_{\mathrm{dram}} = V_{\mathrm{DD}}$)", loc="left",
                   fontsize=9.2, fontweight="bold", pad=5)

    # Magnified right-hand zoom panel (V_stim in 0..200 mV, VDD in 40..220 mV)
    ax_bz.pcolormesh(grid_zoom["X"] * 1e3, grid_zoom["Y"] * 1e3, grid_zoom["regime"],
                     cmap=cmap_reg, norm=norm_reg, shading="nearest", rasterized=True, zorder=1)
    qz_masked = np.where(grid_zoom["alpha"] < 0, grid_zoom["q"], np.nan)
    ax_bz.contour(grid_zoom["X"] * 1e3, grid_zoom["Y"] * 1e3, qz_masked, levels=[1.0],
                  colors=[fhnColors["green"]], linewidths=1.65, zorder=4)
    ax_bz.contour(grid_zoom["X"] * 1e3, grid_zoom["Y"] * 1e3, grid_zoom["alpha"], levels=[0.0],
                  colors=[fhnColors["blue"]], linewidths=2.1, zorder=5)

    m_ez = (em6_plot_y >= zoom_y[0]) & (em6_plot_y <= zoom_y[1]) & (em6_plot_x <= zoom_x[1] + 0.002)
    ax_bz.plot(em6_plot_x[m_ez] * 1e3, em6_plot_y[m_ez] * 1e3,
               color=fhnColors["black"], lw=1.95, zorder=6)

    # Dashed cuts C.1 and C.3 inside zoom panel
    ax_bz.plot([50.0, 200.0], [50.0, 200.0], color="#333333", ls="--", lw=1.1, zorder=7)
    ax_bz.plot([0.0, 150.0], [150.0, 150.0], color="#333333", ls="--", lw=1.2, zorder=7)
    ax_bz.scatter([44.4], [150.0], s=26, color=fhnColors["blue"], edgecolor="white", lw=0.6, zorder=9)
    ax_bz.scatter([63.4], [150.0], s=26, marker="D", color=fhnColors["black"], edgecolor="white", lw=0.6, zorder=9)
    ax_bz.scatter([83.8], [83.8], s=26, color=fhnColors["blue"], edgecolor="white", lw=0.6, zorder=9)

    # A.1 point cleanly annotated inside Regime II
    ax_bz.scatter([78.0], [78.0], s=36, color=fhnColors["black"], edgecolor="white", lw=0.75, zorder=10)
    ax_bz.annotate(
        "A.1", xy=(78.0, 78.0), xytext=(116.0, 62.0),
        fontsize=8.2, fontweight="bold", color="#111111",
        arrowprops=dict(arrowstyle="->", color="#111111", lw=0.85, shrinkA=0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#444444", lw=0.55, alpha=0.94),
        zorder=11,
    )

    # Labels inside zoom panel
    ax_bz.text(17.0, 112.0, "I", fontsize=12.5, fontweight="bold", color="#18497A", ha="center", va="center", zorder=8)
    ax_bz.text(150.0, 48.0, "I", fontsize=11.0, fontweight="bold", color="#18497A", ha="center", va="center", zorder=8)
    ax_bz.text(35.0, 175.0, "II", fontsize=11.5, fontweight="bold", color="#8B1E2B", ha="center", va="center", zorder=8)
    ax_bz.text(158.0, 66.5, "II", fontsize=10.5, fontweight="bold", color="#8B1E2B", ha="center", va="center", zorder=8)
    ax_bz.text(55.5, 195.0, "III", fontsize=11.5, fontweight="bold", color="#263173", ha="center", va="center", zorder=8)
    ax_bz.text(142.0, 115.0, "IV", fontsize=13.5, fontweight="bold", color="#7A4C00", ha="center", va="center", zorder=8)

    ax_bz.text(175.0, 56.8, r"$Q\!=\!1$", fontsize=7.6, fontweight="bold", color=fhnColors["green"],
               ha="center", va="bottom", zorder=8)
    ax_bz.text(175.0, 78.5, r"$H$", fontsize=8.6, fontweight="bold", color=fhnColors["blue"],
               ha="center", va="bottom", zorder=8)
    ax_bz.text(80.0, 200.0, r"$E_{M6}$", fontsize=8.4, fontweight="bold", color=fhnColors["black"],
               ha="left", va="center", zorder=8)
    ax_bz.text(114.0, 155.5, "C.3", fontsize=8.0, fontweight="bold", color="#222222",
               ha="center", va="bottom",
               bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80), zorder=8)
    ax_bz.text(165.0, 172.0, "C.1", fontsize=8.0, fontweight="bold", color="#222222",
               rotation=43, ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80), zorder=8)

    ax_bz.set_xlim(zoom_x[0] * 1e3, zoom_x[1] * 1e3)
    ax_bz.set_ylim(zoom_y[0] * 1e3, zoom_y[1] * 1e3)
    ax_bz.set_xlabel(r"$V_{\mathrm{stim}}$ (mV)", labelpad=3)
    ax_bz.set_ylabel(r"$V_{\mathrm{DD}}$ (mV)", labelpad=2)
    ax_bz.set_title("Subthreshold & Hopf-Birth Zoom", loc="left", fontsize=9.2, fontweight="bold", pad=5)

    # Subtle crisp connector lines linking zoom rectangle on ax_b to ax_bz
    con_top = ConnectionPatch(
        xyA=(zoom_x[1], zoom_y[1]), coordsA=ax_b.transData,
        xyB=(0.0, 1.0), coordsB=ax_bz.transAxes,
        color="#333333", lw=0.85, ls="--", alpha=0.72, zorder=12,
    )
    con_bot = ConnectionPatch(
        xyA=(zoom_x[1], zoom_y[0]), coordsA=ax_b.transData,
        xyB=(0.0, 0.0), coordsB=ax_bz.transAxes,
        color="#333333", lw=0.85, ls="--", alpha=0.72, zorder=12,
    )
    fig.add_artist(con_top)
    fig.add_artist(con_bot)

    # Tier C: 1D continuation cuts C.1, C.2, C.3
    gs_c = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.26)

    # C.1: Coupled scaling cut (V_stim = V_dram = VDD in 50..900 mV; PSS-corrected near H)
    ax_c1 = fig.add_subplot(gs_c[0])
    df_c1_p = dfS2C1.copy()
    if dfA2Pss is not None and len(dfA2Pss) > 0:
        for _, rp in dfA2Pss[dfA2Pss["tag"].isin(["c1_hopf", "c1_mid", "c1_nom"])].iterrows():
            if rp["pss_rc"] == 0:
                m_row = np.isclose(df_c1_p["vdd_V"], rp["vdd_V"], atol=1e-4)
                for col in ["net1_min_V", "net1_max_V", "net1_pp_V", "out_min_V", "out_max_V", "out_pp_V", "thd_pct", "slew_crest_ratio"]:
                    if col in df_c1_p.columns and col in rp:
                        df_c1_p.loc[m_row, col] = rp[col]
    v_c1 = df_c1_p["vdd_V"].values
    a_c1 = df_c1_p["alpha_dom_Hz"].values
    eq_c1 = df_c1_p["net1_eq_V"].values
    st_c1 = a_c1 < 0
    un_c1 = ~st_c1

    # Pastel background regime spans matching Tier B
    ax_c1.axvspan(0.050, 0.0643, color=fhnPastels["I"], zorder=0)
    ax_c1.axvspan(0.0643, 0.0838, color=fhnPastels["II"], zorder=0)
    ax_c1.axvspan(0.0838, 0.337, color=fhnPastels["IV"], zorder=0)
    ax_c1.axvspan(0.337, 0.900, color=fhnPastels["V"], zorder=0)
    ax_c1.axvline(0.0838, color=fhnColors["blue"], ls=":", lw=1.0, zorder=2)
    ax_c1.axvline(0.337, color=fhnColors["crimson"], ls=":", lw=1.0, zorder=2)

    # Stable solid / Unstable dashed equilibrium + envelopes (anchored at exact H)
    vh_c1, eqh_c1 = 0.08376, 0.04484
    ax_c1.plot(v_c1[st_c1], eq_c1[st_c1], color=fhnColors["black"], lw=1.8, zorder=5, label=r"$V_{\mathrm{eq}}$ (stable)")
    ax_c1.plot(v_c1[un_c1], eq_c1[un_c1], color=fhnColors["black"], ls="--", lw=1.35, zorder=5, label=r"$V_{\mathrm{eq}}$ (unstable)")
    v_c1_env = np.concatenate([[vh_c1], v_c1[un_c1]])
    ax_c1.plot(v_c1_env, np.concatenate([[eqh_c1], df_c1_p["net1_max_V"].values[un_c1]]), color=fhnColors["blue"], lw=1.7, zorder=6, label=r"Ring $[V_{\min}, V_{\max}]$")
    ax_c1.plot(v_c1_env, np.concatenate([[eqh_c1], df_c1_p["net1_min_V"].values[un_c1]]), color=fhnColors["blue"], lw=1.7, zorder=6)
    ax_c1.plot(v_c1[un_c1], df_c1_p["out_max_V"].values[un_c1], color=fhnColors["crimson"], lw=1.35, ls="-.", zorder=6, label=r"$V_{\mathrm{out}}$ $[V_{\min}, V_{\max}]$")
    ax_c1.plot(v_c1[un_c1], df_c1_p["out_min_V"].values[un_c1], color=fhnColors["crimson"], lw=1.35, ls="-.", zorder=6)
    ax_c1.scatter([vh_c1], [eqh_c1], s=38, facecolor=fhnColors["blue"], edgecolor="white", lw=0.75, zorder=9)
    ax_c1.annotate(
        r"$H$ (83.8 mV)", xy=(vh_c1, eqh_c1), xytext=(0.20, 0.56),
        fontsize=7.3, fontweight="bold", color=fhnColors["blue"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=fhnColors["blue"], lw=0.85, shrinkA=0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=10,
    )
    ax_c1.text(0.355, 0.90, r"$1\ \mathrm{GHz}$", fontsize=7.2, fontweight="bold", color=fhnColors["crimson"], ha="left", va="top")
    ax_c1.text(0.21, 0.92, "IV", fontsize=9.0, fontweight="bold", color="#7A4C00", ha="center", va="top")
    ax_c1.text(0.65, 0.92, "V", fontsize=9.5, fontweight="bold", color="#145724", ha="center", va="top")
    ax_c1.set_xlim(0.05, 0.90)
    ax_c1.set_ylim(-0.06, 1.00)
    ax_c1.set_xlabel(r"Coupled $V_{\mathrm{DD}} = V_{\mathrm{stim}} = V_{\mathrm{dram}}$ (V)", labelpad=2.5)
    ax_c1.set_ylabel("Node Voltage (V)", labelpad=2.5)
    ax_c1.set_title("C.1  Coupled Scaling Continuation", loc="left", fontsize=8.7, fontweight="bold", pad=4)

    # C.2: Nominal excitability cut (VDD = V_dram = 0.90 V, V_stim in 0..0.90 V)
    ax_c2 = fig.add_subplot(gs_c[1])
    vs_c2 = dfS2bC2["v_stim_V"].values
    ax_c2.axvspan(0.0, 0.379, color=fhnPastels["III"], zorder=0)
    ax_c2.axvspan(0.379, 0.90, color=fhnPastels["V"], zorder=0)
    ax_c2.axvline(0.379, color=fhnColors["black"], ls=":", lw=1.15, zorder=2)

    ax_c2.plot(vs_c2, dfS2bC2["net1_eq_V"].values, color=fhnColors["black"], ls="--", lw=1.45, zorder=5)
    ax_c2.plot(vs_c2, dfS2bC2["net1_max_V"].values, color=fhnColors["blue"], lw=1.7, zorder=6)
    ax_c2.plot(vs_c2, dfS2bC2["net1_min_V"].values, color=fhnColors["blue"], lw=1.7, zorder=6)
    ax_c2.plot(vs_c2, dfS2bC2["out_max_V"].values, color=fhnColors["crimson"], lw=1.65, zorder=7)
    ax_c2.plot(vs_c2, dfS2bC2["out_min_V"].values, color=fhnColors["crimson"], lw=1.65, zorder=7)
    ax_c2.scatter([0.379], [0.135], s=36, marker="D", facecolor=fhnColors["black"], edgecolor="white", lw=0.75, zorder=9)
    ax_c2.annotate(
        r"$E_{M6}$ (0.38 V)", xy=(0.379, 0.135), xytext=(0.17, 0.27),
        fontsize=7.5, fontweight="bold", color=fhnColors["black"],
        arrowprops=dict(arrowstyle="->", color=fhnColors["black"], lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#666666", lw=0.5, alpha=0.92),
        zorder=10,
    )
    ax_c2.text(0.15, 0.045, r"$V_{\mathrm{out}}\!\approx\!0$ (dark)", fontsize=7.3, color=fhnColors["crimson"],
               ha="center", va="bottom")
    ax_c2.text(0.16, 0.45, "III", fontsize=10.5, fontweight="bold", color="#263173", ha="center", va="center")
    ax_c2.text(0.75, 0.32, "V", fontsize=10.5, fontweight="bold", color="#145724", ha="center", va="center")
    ax_c2.set_xlim(0.0, 0.90)
    ax_c2.set_ylim(-0.16, 1.00)
    ax_c2.set_xlabel(r"$V_{\mathrm{stim}}$ at $V_{\mathrm{DD}}=0.90\ \mathrm{V}$ (V)", labelpad=2.5)
    ax_c2.set_ylabel("Node Voltage (V)", labelpad=2.5)
    ax_c2.set_title("C.2  Nominal Excitability Cut", loc="left", fontsize=8.7, fontweight="bold", pad=4)

    # C.3: Subthreshold horizontal Hopf pitchfork (VDD = V_dram = 0.15 V; PSS-verified near H)
    ax_c3 = fig.add_subplot(gs_c[2])
    df_c3_p = dfS3C3.copy()
    if dfA2Pss is not None and len(dfA2Pss) > 0:
        for _, rp in dfA2Pss[dfA2Pss["tag"] == "c3_hopf"].iterrows():
            if rp["pss_rc"] == 0:
                m_row = np.isclose(df_c3_p["v_stim_V"], rp["v_stim_V"], atol=1e-4)
                if np.any(m_row):
                    for col in ["net1_min_V", "net1_max_V", "out_min_V", "out_max_V"]:
                        df_c3_p.loc[m_row, col] = rp[col]
    vs_c3 = df_c3_p["v_stim_V"].values * 1e3
    a_c3 = df_c3_p["alpha_dom_Hz"].values
    st_c3 = a_c3 < 0
    un_c3 = ~st_c3

    ax_c3.axvspan(0.0, 25.0, color=fhnPastels["I"], zorder=0)
    ax_c3.axvspan(25.0, 44.4, color=fhnPastels["II"], zorder=0)
    ax_c3.axvspan(44.4, 63.4, color=fhnPastels["III"], zorder=0)
    ax_c3.axvspan(63.4, 150.0, color=fhnPastels["IV"], zorder=0)
    ax_c3.axvline(25.0, color=fhnColors["green"], ls=":", lw=1.0, zorder=2)
    ax_c3.axvline(44.4, color=fhnColors["blue"], ls=":", lw=1.05, zorder=2)
    ax_c3.axvline(63.4, color=fhnColors["black"], ls=":", lw=1.05, zorder=2)

    eq_c3 = df_c3_p["net1_eq_V"].values * 1e3
    ax_c3.plot(vs_c3[st_c3], eq_c3[st_c3], color=fhnColors["black"], lw=1.85, zorder=5)
    ax_c3.plot(vs_c3[un_c3], eq_c3[un_c3], color=fhnColors["black"], ls="--", lw=1.35, zorder=5)
    # Include the Hopf birth point smoothly at the start of the ring envelope (with PSS 45/46 mV if available)
    extra_vs, extra_hi, extra_lo = [], [], []
    if dfA2Pss is not None:
        for _, rp in dfA2Pss[dfA2Pss["tag"] == "c3_hopf"].sort_values("v_stim_V").iterrows():
            if rp["pss_rc"] == 0 and rp["v_stim_V"] < 0.0475:
                extra_vs.append(rp["v_stim_V"] * 1e3)
                extra_hi.append(rp["net1_max_V"] * 1e3)
                extra_lo.append(rp["net1_min_V"] * 1e3)
    vs_env = np.concatenate([[44.4], extra_vs, vs_c3[un_c3]])
    n1_hi = np.concatenate([[112.0], extra_hi, df_c3_p["net1_max_V"].values[un_c3] * 1e3])
    n1_lo = np.concatenate([[112.0], extra_lo, df_c3_p["net1_min_V"].values[un_c3] * 1e3])
    ax_c3.plot(vs_env, n1_hi, color=fhnColors["blue"], lw=1.75, zorder=6)
    ax_c3.plot(vs_env, n1_lo, color=fhnColors["blue"], lw=1.75, zorder=6)
    ax_c3.plot(vs_c3, df_c3_p["out_max_V"].values * 1e3, color=fhnColors["crimson"], lw=1.5, ls="-.", zorder=6)
    ax_c3.plot(vs_c3, df_c3_p["out_min_V"].values * 1e3, color=fhnColors["crimson"], lw=1.5, ls="-.", zorder=6)

    ax_c3.scatter([44.4], [112.0], s=40, facecolor=fhnColors["blue"], edgecolor="white", lw=0.75, zorder=9)
    ax_c3.scatter([63.4], [23.6], s=36, marker="D", facecolor=fhnColors["black"], edgecolor="white", lw=0.75, zorder=9)
    ax_c3.text(12.5, 161.0, "I", fontsize=8.5, fontweight="bold", color="#18497A", ha="center", va="top")
    ax_c3.text(34.7, 161.0, "II", fontsize=8.5, fontweight="bold", color="#8B1E2B", ha="center", va="top")
    ax_c3.text(53.9, 161.0, "III", fontsize=8.5, fontweight="bold", color="#263173", ha="center", va="top")
    ax_c3.text(108.0, 161.0, "IV", fontsize=9.0, fontweight="bold", color="#7A4C00", ha="center", va="top")
    ax_c3.annotate(r"$H$ (44.4 mV)", xy=(44.4, 112.0), xytext=(8.0, 72.0),
                   fontsize=7.3, fontweight="bold", color=fhnColors["blue"],
                   arrowprops=dict(arrowstyle="->", color=fhnColors["blue"], lw=0.8),
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=10)
    ax_c3.annotate(r"$E_{M6}$ (63.4 mV)", xy=(63.4, 23.6), xytext=(94.0, 44.0),
                   fontsize=7.2, fontweight="bold", color=fhnColors["black"],
                   arrowprops=dict(arrowstyle="->", color=fhnColors["black"], lw=0.8),
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=10)

    ax_c3.set_xlim(0.0, 150.0)
    ax_c3.set_ylim(-6.0, 168.0)
    ax_c3.set_xlabel(r"$V_{\mathrm{stim}}$ at $V_{\mathrm{DD}}=150\ \mathrm{mV}$ (mV)", labelpad=2.5)
    ax_c3.set_ylabel("Node Voltage (mV)", labelpad=2.5)
    ax_c3.set_title("C.3  Subthreshold Hopf Pitchfork", loc="left", fontsize=8.7, fontweight="bold", pad=4)

    # Global tier letters (A, B, C) and top legend strip
    fig.text(0.016, 0.942, "A", fontsize=16, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.016, 0.625, "B", fontsize=16, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.016, 0.270, "C", fontsize=16, fontweight="bold", color="#111111", va="top", ha="left")

    legend_handles = [
        mpatches.Patch(facecolor=fhnPastels["I"], edgecolor="#888888", lw=0.5, label=r"I: Weakly Damped ($Q<1$)"),
        mpatches.Patch(facecolor=fhnPastels["II"], edgecolor="#888888", lw=0.5, label=r"II: High-$Q$ Resonator ($Q\geq 1$)"),
        mpatches.Patch(facecolor=fhnPastels["III"], edgecolor="#888888", lw=0.5, label="III: Dark Oscillator"),
        mpatches.Patch(facecolor=fhnPastels["IV"], edgecolor="#888888", lw=0.5, label="IV: Sub-GHz Spiking"),
        mpatches.Patch(facecolor=fhnPastels["V"], edgecolor="#888888", lw=0.5, label="V: Multi-GHz Spiking"),
        Line2D([0], [0], color=fhnColors["blue"], lw=2.0, label=r"Bifurcation: $H$ (Hopf) / Ring $[V_{\min},V_{\max}]$"),
        Line2D([0], [0], color=fhnColors["green"], lw=1.7, label=r"Bound: $Q=1$"),
        Line2D([0], [0], color=fhnColors["black"], lw=2.0, label=r"Bound: $E_{M6}$ (15% $V_{\mathrm{DD}}$) / $V_{\mathrm{eq}}$"),
        Line2D([0], [0], color=fhnColors["crimson"], lw=1.8, label=r"Bound: $f=1\ \mathrm{GHz}$ / $V_{\mathrm{out}}$"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 0.996),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96,
        fontsize=7.3, columnspacing=1.0, handlelength=1.5, borderpad=0.35,
    )

    return _saveFig(fig, outBase)


# Master Atlas 2: Nullclines, 2D maps, and waveform morphing

def plotFhnAtlas02Nullclines2dAndWaveformMorph(
    dfVtc: pd.DataFrame,
    dfD1a15: pd.DataFrame,
    dfFull3d90: pd.DataFrame,
    dfS1bSin: pd.DataFrame,
    dfNomTrace: pd.DataFrame,
    dfS2C1: pd.DataFrame,
    outBase: str,
    dfA2Pss: Optional[pd.DataFrame] = None,
) -> Tuple[str, str]:
    """
    Generate Master Atlas 2 directly modeled on Cebrian-Lacasa et al. (2025)
    Fig. 4 (p. 10) and Fig. 6 (p. 15):
      - Tier A (FHN Fig. 4 style):
          * A.1: 16 nm Spectre open-loop VTC nullclines (stable filled circle vs.
                 unstable open circles across subthreshold to strong inversion).
          * A.2: Pastel 2D (V_stim, V_dram) stability diagram at VDD = 0.15 V
                 (Regimes I, II, Active Limit Cycle; bold green Q=1 & blue H).
          * A.3: Pastel 2D (V_stim, V_dram) excitability diagram at VDD = 0.90 V
                 (Regime III Dark Oscillator, M6 Transition Knee, Regime V Full-Rail
                 Linear FM) with magnified knee inset in the lower-left corner.
      - Tier B (FHN Fig. 6 style -- Waveform Morphing Across Inversion Regimes):
          * B.1: Near-Hopf Sinusoidal Limit Cycle (VDD=95 mV, 1.32 MHz, THD=4.79%).
          * B.2: Strong-Inversion Relaxation-Like Cycle (VDD=0.90 V, 65.8 GHz, THD=16.6%).
          * B.3: Continuous Ring Amplitude, THD (%), and Slew-Crest Ratio morphing
                 across VDD = 50..900 mV from pure 16 nm Spectre transient data.
    """
    _applyFhnStyle()
    fig = plt.figure(figsize=(14.4, 9.7), facecolor="white")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.15], hspace=0.31,
                     left=0.062, right=0.945, top=0.945, bottom=0.062)

    # Tier A: VTC nullclines and two 2D pastel maps
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.28)

    # A.1: Open-loop VTC nullclines
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a1.plot([0.0, 1.0], [0.0, 1.0], color=fhnColors["green"], lw=1.65,
               label=r"Identity $V_{\mathrm{out}} = V_{\mathrm{in}}$", zorder=3)

    vtc_specs = [
        ("vdd0p06_subHopf",   fhnColors["amber"],   "-",  1.85, True,  r"$V_{\mathrm{DD}}=60\ \mathrm{mV}$ ($|A_v|=1.11$, stable)"),
        ("vdd0p085_nearHopf", fhnColors["blue"],    "-",  1.65, False, r"$V_{\mathrm{DD}}=85\ \mathrm{mV}$ ($|A_v|=2.72$, Hopf)"),
        ("vdd0p90_s0p90",     fhnColors["crimson"], "-",  1.65, False, r"$V_{\mathrm{DD}}=0.90\ \mathrm{V}, V_{\mathrm{s}}=0.90$ ($|A_v|=25.9$)"),
        ("vdd0p90_s0p20",     "#444444",             "--", 1.30, False, r"$V_{\mathrm{DD}}=0.90\ \mathrm{V}, V_{\mathrm{s}}=0.20$ ($|A_v|=22.4$)"),
    ]
    for lbl, col, ls, lw, is_st, leg in vtc_specs:
        sub = dfVtc[dfVtc["label"] == lbl].sort_values("vin_V")
        vddK = float(sub["vdd_V"].iloc[0])
        x_n = sub["vin_V"].values / vddK
        y_n = sub["vout_vtc_V"].values / vddK
        ax_a1.plot(x_n, y_n, color=col, ls=ls, lw=lw, label=leg, zorder=4)
        # Exact intersection with diagonal
        diff = y_n - x_n
        ix = np.where(diff <= 0)[0]
        if len(ix) and ix[0] > 0:
            i = int(ix[0])
            t_c = diff[i - 1] / (diff[i - 1] - diff[i])
            veq_n = float(x_n[i - 1] + t_c * (x_n[i] - x_n[i - 1]))
            if is_st:
                ax_a1.scatter([veq_n], [veq_n], s=42, facecolor=fhnColors["black"],
                              edgecolor="white", lw=0.75, zorder=9)
            else:
                ax_a1.scatter([veq_n], [veq_n], s=42, facecolor="white",
                              edgecolor=col, lw=1.45, zorder=9)

    ax_a1.annotate("Stable\nfixed pt.", xy=(0.600, 0.600), xytext=(0.69, 0.34),
                   fontsize=7.2, fontweight="bold", color="#111111",
                   arrowprops=dict(arrowstyle="->", color="#111111", lw=0.8),
                   ha="center", zorder=10)
    ax_a1.annotate("Dark-osc.\nshift", xy=(0.777, 0.777), xytext=(0.79, 0.90),
                   fontsize=7.0, color="#333333",
                   arrowprops=dict(arrowstyle="->", color="#333333", lw=0.75),
                   ha="center", zorder=10)

    ax_a1.set_xlim(0.0, 1.0)
    ax_a1.set_ylim(0.0, 1.02)
    ax_a1.set_aspect("equal", adjustable="box")
    ax_a1.set_xlabel(r"Normalized Stage Input $V_{\mathrm{in}} / V_{\mathrm{DD}}$", labelpad=2.5)
    ax_a1.set_ylabel(r"Normalized Stage Output $V_{\mathrm{out}} / V_{\mathrm{DD}}$", labelpad=2.5)
    ax_a1.set_title("A.1  Stage VTC Reduction (Nullcline Analog)", loc="left", fontsize=8.5, fontweight="bold", pad=4)
    ax_a1.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
                 fontsize=6.55, handlelength=1.4, borderpad=0.25, labelspacing=0.22)

    # A.2: Pastel 2D (V_stim, V_dram) at VDD = 0.15 V
    ax_a2 = fig.add_subplot(gs_a[1])
    piv_a15 = dfD1a15.pivot(index="v_dram_V", columns="v_stim_V", values="alpha_dom_Hz").sort_index().sort_index(axis=1)
    piv_q15 = dfD1a15.pivot(index="v_dram_V", columns="v_stim_V", values="q_dom").sort_index().sort_index(axis=1)
    y15 = piv_a15.index.values.astype(float)
    x15 = piv_a15.columns.values.astype(float)
    q15_c = np.where(piv_a15.values < 0, np.clip(piv_q15.values, 0.5, 50.0), 50.0)
    ia15 = RegularGridInterpolator((y15, x15), piv_a15.values)
    iq15 = RegularGridInterpolator((y15, x15), q15_c)

    g15 = np.linspace(0.0, 0.15, 260)
    X15, Y15 = np.meshgrid(g15, g15)
    pts15 = np.stack([Y15.ravel(), X15.ravel()], axis=-1)
    A15 = ia15(pts15).reshape(X15.shape)
    Q15 = iq15(pts15).reshape(X15.shape)

    reg15 = np.ones_like(A15)
    reg15[(A15 < 0) & (Q15 >= 1.0)] = 2.0
    reg15[A15 >= 0] = 3.0
    cmap15 = matplotlib.colors.ListedColormap([fhnPastels["I"], fhnPastels["II"], fhnPastels["IV"]])
    norm15 = matplotlib.colors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)

    ax_a2.pcolormesh(X15 * 1e3, Y15 * 1e3, reg15, cmap=cmap15, norm=norm15, shading="nearest", rasterized=True, zorder=1)
    ax_a2.contour(X15 * 1e3, Y15 * 1e3, np.where(A15 < 0, Q15, np.nan), levels=[1.0],
                  colors=[fhnColors["green"]], linewidths=1.65, zorder=4)
    ax_a2.contour(X15 * 1e3, Y15 * 1e3, A15, levels=[0.0],
                  colors=[fhnColors["blue"]], linewidths=2.0, zorder=5)

    # Mark symmetric diagonal and C.3 top cut
    ax_a2.plot([0, 150], [0, 150], color="#777777", ls=":", lw=0.85, zorder=3)
    ax_a2.plot([0, 150], [149.2, 149.2], color="#222222", ls="--", lw=1.35, zorder=6)
    ax_a2.text(98, 143.5, "C.3 cut", fontsize=7.2, fontweight="bold", color="#222222", ha="center", va="top")

    ax_a2.text(14, 108, "I", fontsize=12, fontweight="bold", color="#18497A", ha="center", va="center", zorder=8)
    ax_a2.text(105, 14, "I", fontsize=12, fontweight="bold", color="#18497A", ha="center", va="center", zorder=8)
    ax_a2.text(35, 114, "II", fontsize=11, fontweight="bold", color="#8B1E2B", ha="center", va="center", zorder=8)
    ax_a2.text(112, 35, "II", fontsize=11, fontweight="bold", color="#8B1E2B", ha="center", va="center", zorder=8)
    ax_a2.text(104, 100, "Limit Cycle\n" + r"($\alpha > 0$, 1-5.6 MHz)", fontsize=8.0, fontweight="bold",
               color="#7A4C00", ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.22", fc=fhnPastels["IV"], ec="none", alpha=0.92), zorder=8)
    ax_a2.text(49.5, 128, r"$H$", fontsize=8.8, fontweight="bold", color=fhnColors["blue"], ha="left", va="center", zorder=8)
    ax_a2.text(28.0, 82, r"$Q\!=\!1$", fontsize=7.4, fontweight="bold", color=fhnColors["green"],
               rotation=82, ha="right", va="center", zorder=8)

    ax_a2.set_xlim(0, 150)
    ax_a2.set_ylim(0, 150)
    ax_a2.set_aspect("equal", adjustable="box")
    ax_a2.set_xlabel(r"$V_{\mathrm{stim}}$ (mV)", labelpad=2.5)
    ax_a2.set_ylabel(r"DRAM Weight $V_{\mathrm{dram}}$ (mV)", labelpad=2.5)
    ax_a2.set_title(r"A.2  Subthreshold $(V_{\mathrm{stim}},V_{\mathrm{dram}})$ Map ($V_{\mathrm{DD}}=0.15\ \mathrm{V}$)",
                    loc="left", fontsize=8.6, fontweight="bold", pad=4)

    # A.3: Pastel 2D (V_stim, V_dram) at VDD = 0.90 V with knee zoom inset
    ax_a3 = fig.add_subplot(gs_a[2])
    piv_sw = dfFull3d90.pivot(index="v_dram_bl_V", columns="v_stim_V", values="v_out_swing_V").sort_index().sort_index(axis=1)
    y90 = piv_sw.index.values.astype(float)
    x90 = piv_sw.columns.values.astype(float)
    sw_norm = piv_sw.values / 0.90

    # Embed into full [0.00, 0.90]^2 plane (below 0.30 V is verified Regime III dark oscillator)
    g90 = np.linspace(0.0, 0.90, 300)
    X90, Y90 = np.meshgrid(g90, g90)
    isw90 = RegularGridInterpolator((y90, x90), sw_norm, bounds_error=False, fill_value=0.0)
    SW90 = isw90(np.stack([Y90.ravel(), X90.ravel()], axis=-1)).reshape(X90.shape)

    reg90 = np.ones_like(SW90)  # 1: III Dark Oscillator
    reg90[SW90 >= 0.15] = 2.0   # 2: M6 Amplitude-Transition Knee (15-50% VDD)
    reg90[SW90 >= 0.50] = 3.0   # 3: V Full-Rail Multi-GHz FM (>= 50% VDD)

    cmap90 = matplotlib.colors.ListedColormap([fhnPastels["III"], fhnPastels["IV"], fhnPastels["V"]])
    norm90 = matplotlib.colors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)

    ax_a3.pcolormesh(X90, Y90, reg90, cmap=cmap90, norm=norm90, shading="nearest", rasterized=True, zorder=1)
    ax_a3.contour(X90, Y90, SW90, levels=[0.15], colors=[fhnColors["black"]], linewidths=1.9, zorder=5)
    ax_a3.contour(X90, Y90, SW90, levels=[0.50], colors=[fhnColors["crimson"]], linewidths=1.7, zorder=5)

    ax_a3.text(0.18, 0.68, "III", fontsize=13, fontweight="bold", color="#263173", ha="center", va="center", zorder=8)
    ax_a3.text(0.18, 0.59, "Hidden Dark\nOscillator", fontsize=7.3, color="#263173", ha="center", va="top", zorder=8)
    ax_a3.text(0.68, 0.70, "V", fontsize=14, fontweight="bold", color="#145724", ha="center", va="center", zorder=8)
    ax_a3.text(0.68, 0.61, "Full-Rail Linear\nFM (18-66 GHz)", fontsize=7.4, color="#145724", ha="center", va="top", zorder=8)
    ax_a3.text(0.69, 0.355, r"$E_{M6}$ (15%)", fontsize=7.3, fontweight="bold", color=fhnColors["black"], ha="center", va="top", zorder=8)
    ax_a3.text(0.71, 0.465, r"$S_{\mathrm{rail}}$ (50%)", fontsize=7.3, fontweight="bold", color=fhnColors["crimson"], ha="center", va="bottom", zorder=8)

    # Black box around knee [0.35, 0.55]^2 + square inset tucked inside lower-left Regime III corner
    kz0, kz1 = 0.35, 0.55
    ax_a3.add_patch(Rectangle((kz0, kz0), kz1 - kz0, kz1 - kz0, facecolor="none",
                              edgecolor=fhnColors["black"], lw=1.1, zorder=8))
    ax_ins = ax_a3.inset_axes([0.045, 0.045, 0.32, 0.32])
    m_ins = (g90 >= kz0) & (g90 <= kz1)
    XI, YI = np.meshgrid(g90[m_ins], g90[m_ins])
    SWI = isw90(np.stack([YI.ravel(), XI.ravel()], axis=-1)).reshape(XI.shape)
    regI = np.ones_like(SWI)
    regI[SWI >= 0.15] = 2.0
    regI[SWI >= 0.50] = 3.0
    ax_ins.pcolormesh(XI, YI, regI, cmap=cmap90, norm=norm90, shading="nearest", rasterized=True, zorder=1)
    ax_ins.contour(XI, YI, SWI, levels=[0.15], colors=[fhnColors["black"]], linewidths=1.5, zorder=5)
    ax_ins.contour(XI, YI, SWI, levels=[0.50], colors=[fhnColors["crimson"]], linewidths=1.4, zorder=5)
    ax_ins.text(0.425, 0.435, "Knee", fontsize=6.6, fontweight="bold", color="#7A4C00",
                rotation=-45, ha="center", va="center", zorder=8)
    ax_ins.set_xlim(kz0, kz1)
    ax_ins.set_ylim(kz0, kz1)
    ax_ins.set_xticks([0.4, 0.5])
    ax_ins.set_yticks([0.4, 0.5])
    ax_ins.tick_params(labelsize=6.2, length=2.0, pad=1.5)
    ax_ins.set_title("Knee Zoom", fontsize=6.9, fontweight="bold", pad=2.8)

    # Clean dashed connectors from inset frame to knee box
    ax_a3.plot([0.3285, kz0], [0.3285, kz1], color="#333333", lw=0.75, ls="--", alpha=0.75, zorder=9)
    ax_a3.plot([0.3285, kz1], [0.0405, kz0], color="#333333", lw=0.75, ls="--", alpha=0.75, zorder=9)

    ax_a3.set_xlim(0.0, 0.90)
    ax_a3.set_ylim(0.0, 0.90)
    ax_a3.set_aspect("equal", adjustable="box")
    ax_a3.set_xlabel(r"$V_{\mathrm{stim}}$ (V)", labelpad=2.5)
    ax_a3.set_ylabel(r"DRAM Weight $V_{\mathrm{dram}}$ (V)", labelpad=2.5)
    ax_a3.set_title(r"A.3  Nominal $(V_{\mathrm{stim}},V_{\mathrm{dram}})$ Map ($V_{\mathrm{DD}}=0.90\ \mathrm{V}$)",
                    loc="left", fontsize=8.6, fontweight="bold", pad=4)

    # Tier B: Sinusoidal-to-relaxation morphing
    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.0, 1.0, 1.28], wspace=0.30)

    def _plotMorphColumn(gsSlot, tS, v1, v2, v3, vout, vddK, tag, title, statsStr):
        subGs = GridSpecFromSubplotSpec(2, 1, subplot_spec=gsSlot, height_ratios=[1.25, 0.90], hspace=0.33)
        axPh = fig.add_subplot(subGs[0])
        axTm = fig.add_subplot(subGs[1])

        # Extract exact period and 2.5 cycles starting at rising mean crossing
        vc = v1 - np.mean(v1)
        zc = np.where((vc[:-1] < 0) & (vc[1:] >= 0))[0]
        tc = tS[zc] - vc[zc] * (tS[zc + 1] - tS[zc]) / (vc[zc + 1] - vc[zc])
        tCyc = float(np.mean(np.diff(tc)))
        t0C = float(tc[0])
        m2p5 = (tS >= t0C) & (tS <= t0C + 2.5 * tCyc)
        phi = (tS[m2p5] - t0C) / tCyc

        # Clarke portrait (normalized by VDD) using 1 full cycle for 120-deg arrows
        m1cyc = (tS >= t0C) & (tS <= t0C + 1.02 * tCyc)
        ua1, ub1 = _clarke2d(v1[m1cyc], v2[m1cyc], v3[m1cyc])
        uaN, ubN = ua1 / vddK, ub1 / vddK
        rMean = float(np.mean(np.hypot(uaN, ubN)))
        th = np.linspace(0, 2 * np.pi, 240)

        axPh.axhline(0, color="#CCCCCC", ls=":", lw=0.65, zorder=1)
        axPh.axvline(0, color="#CCCCCC", ls=":", lw=0.65, zorder=1)
        axPh.plot(rMean * np.cos(th), rMean * np.sin(th), color=fhnColors["gray"], ls="--", lw=0.95,
                  label="Pure-sine circle", zorder=3)
        axPh.plot(uaN, ubN, color=fhnColors["blue"], lw=1.65, label="Spectre orbit", zorder=5)
        _addFlowArrows(axPh, uaN, ubN, fracs=(0.10, 0.43, 0.77), color=fhnColors["blue"], lw=1.15, mutationScale=8.5)
        axPh.scatter([0.0], [0.0], s=34, facecolor="white", edgecolor=fhnColors["black"], lw=1.35, zorder=9)

        rMax = float(np.max(np.hypot(uaN, ubN)))
        limX = max(rMax * 1.30, 0.44)
        axPh.set_xlim(-limX, limX)
        axPh.set_ylim(-limX * 0.96, limX * 1.40)
        axPh.set_aspect("equal", adjustable="box")
        axPh.set_xlabel(r"$u_\alpha / V_{\mathrm{DD}}$", labelpad=1.5, fontsize=8.0)
        axPh.set_ylabel(r"$u_\beta / V_{\mathrm{DD}}$", labelpad=1.5, fontsize=8.0)
        axPh.set_title(f"{tag}  {title}", loc="left", fontsize=8.6, fontweight="bold", pad=3.5)
        axPh.text(0.04, 0.96, statsStr, transform=axPh.transAxes, ha="left", va="top", fontsize=6.85,
                  bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", alpha=0.92, lw=0.6), zorder=10)

        # Normalized time trace vs pure sine overlay
        v1N = v1[m2p5] / vddK
        voutN = vout[m2p5] / vddK
        ampN = 0.5 * (np.max(v1N) - np.min(v1N))
        midN = 0.5 * (np.max(v1N) + np.min(v1N))
        sineRef = midN + ampN * np.sin(2.0 * np.pi * phi)

        axTm.plot(phi, sineRef, color=fhnColors["gray"], ls="--", lw=1.0, label="Pure sine", zorder=3)
        axTm.plot(phi, v1N, color=fhnColors["blue"], lw=1.5, label=r"$V_{\mathrm{ring}}/V_{\mathrm{DD}}$", zorder=5)
        axTm.plot(phi, voutN, color=fhnColors["crimson"], lw=1.2, alpha=0.92, label=r"$V_{\mathrm{out}}/V_{\mathrm{DD}}$", zorder=4)
        axTm.set_xlim(0.0, 2.5)
        axTm.set_ylim(-0.08, 1.32)
        axTm.set_yticks([0.0, 0.5, 1.0])
        axTm.set_xlabel(r"Normalized Phase $t / T$", labelpad=1.5, fontsize=8.0)
        axTm.set_ylabel(r"$V / V_{\mathrm{DD}}$", labelpad=2.0, fontsize=8.0)
        axTm.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
                    fontsize=6.2, handlelength=1.1, columnspacing=0.6, borderpad=0.22)

    # B.1: Near-Hopf Sinusoidal (VDD = 0.095 V)
    _plotMorphColumn(
        gs_b[0],
        dfS1bSin["time_s"].values,
        dfS1bSin["net1_V"].values,
        dfS1bSin["net2_V"].values,
        dfS1bSin["net9_V"].values,
        dfS1bSin["net26_V"].values,
        vddK=0.095, tag="B.1", title="Near-Hopf Sinusoidal Orbit",
        statsStr=r"$V_{\mathrm{DD}}=95\ \mathrm{mV}$, $f=1.32\ \mathrm{MHz}$" + "\n" + r"$\mathrm{THD}=4.79\%$, $\mathrm{SCR}=1.20$",
    )

    # B.2: Nominal Strong-Inversion Relaxation-Like Switching (VDD = 0.90 V)
    _plotMorphColumn(
        gs_b[1],
        dfNomTrace["time"].values,
        dfNomTrace["net1"].values,
        dfNomTrace["net2"].values,
        dfNomTrace["net9"].values,
        dfNomTrace["net26"].values,
        vddK=0.90, tag="B.2", title="Relaxation-Like Switching Orbit",
        statsStr=r"$V_{\mathrm{DD}}=0.90\ \mathrm{V}$, $f=65.8\ \mathrm{GHz}$" + "\n" + r"$\mathrm{THD}=16.6\%$, $\mathrm{SCR}=1.74$",
    )

    # B.3: Continuous morphing scaling curves vs VDD (PSS-verified near H)
    ax_b3 = fig.add_subplot(gs_b[2])
    ax_b3_r = ax_b3.twinx()

    df_b3 = dfS2C1.copy()
    if dfA2Pss is not None and len(dfA2Pss) > 0:
        for _, rp in dfA2Pss[dfA2Pss["tag"].isin(["c1_hopf", "c1_mid", "c1_nom"])].iterrows():
            if rp["pss_rc"] == 0:
                m_row = np.isclose(df_b3["vdd_V"], rp["vdd_V"], atol=1e-4)
                for col in ["net1_pp_V", "thd_pct", "slew_crest_ratio"]:
                    if col in df_b3.columns and col in rp:
                        df_b3.loc[m_row, col] = rp[col]

    v_s2 = df_b3["vdd_V"].values
    a_s2 = df_b3["alpha_dom_Hz"].values
    m_osc = a_s2 > 0
    amp_pct = (df_b3["net1_pp_V"].values / v_s2) * 100.0
    thd = df_b3["thd_pct"].values
    scr = df_b3["slew_crest_ratio"].values

    # Pastel regime bands
    ax_b3.axvspan(0.05, 0.0643, color=fhnPastels["I"], zorder=0)
    ax_b3.axvspan(0.0643, 0.0838, color=fhnPastels["II"], zorder=0)
    ax_b3.axvspan(0.0838, 0.337, color=fhnPastels["IV"], zorder=0)
    ax_b3.axvspan(0.337, 0.90, color=fhnPastels["V"], zorder=0)
    ax_b3.axvline(0.0838, color=fhnColors["blue"], ls=":", lw=1.05, zorder=2)
    ax_b3.axvline(0.337, color=fhnColors["crimson"], ls=":", lw=0.95, zorder=2)

    # Left axis: Amplitude (% VDD) & THD (%)
    v_plot_amp = np.concatenate([[0.0838], v_s2[m_osc]])
    amp_plot = np.concatenate([[0.0], amp_pct[m_osc]])
    l1, = ax_b3.plot(v_plot_amp, amp_plot, color=fhnColors["blue"], lw=1.9, label=r"Ring Swing $\Delta V_{\mathrm{ring}}/V_{\mathrm{DD}}$ (%)", zorder=5)
    l2, = ax_b3.plot(v_s2[m_osc], thd[m_osc], color=fhnColors["crimson"], lw=1.8, label="Harmonic Distortion THD (%)", zorder=6)

    # Right axis: Slew-Crest Ratio (SCR = 1.0 for pure sine; PSS starts smoothly at 1.014 @ 84 mV)
    ax_b3_r.axhline(1.0, color=fhnColors["gray"], ls="--", lw=0.85, zorder=2)
    m_scr = m_osc & (v_s2 >= 0.084)
    l3, = ax_b3_r.plot(v_s2[m_scr], scr[m_scr], color=fhnColors["amber"], lw=1.85, ls="-.", label=r"Slew-Crest Ratio (SCR)", zorder=6)

    # Mark B.1 (0.095 V), Peak THD (0.40 V), B.2 (0.90 V), and C_gd Miller boost peak (114.4% @ 0.34 V)
    ax_b3.scatter([0.095], [4.79], s=32, facecolor=fhnColors["crimson"], edgecolor="white", lw=0.7, zorder=9)
    ax_b3.scatter([0.400], [23.30], s=34, facecolor=fhnColors["crimson"], edgecolor="white", lw=0.7, zorder=9)
    ax_b3.scatter([0.900], [16.62], s=32, facecolor=fhnColors["crimson"], edgecolor="white", lw=0.7, zorder=9)
    ax_b3.scatter([0.340], [114.4], s=30, facecolor=fhnColors["blue"], edgecolor="white", lw=0.7, zorder=9)

    ax_b3.annotate(r"$C_{gd}$ Miller boost" + "\n(114.4%)", xy=(0.340, 114.4), xytext=(0.64, 112.0),
                   fontsize=6.8, fontweight="bold", color=fhnColors["blue"],
                   arrowprops=dict(arrowstyle="->", color=fhnColors["blue"], lw=0.75),
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), ha="center", va="center", zorder=10)
    ax_b3.annotate("B.1 (4.8%)", xy=(0.095, 4.79), xytext=(0.20, 32.0),
                   fontsize=7.0, fontweight="bold", color="#111111",
                   arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), ha="center", zorder=10)
    ax_b3.annotate("Peak sharpness\n(23.3% @ 0.40 V)", xy=(0.400, 23.30), xytext=(0.54, 41.0),
                   fontsize=7.0, fontweight="bold", color=fhnColors["crimson"],
                   arrowprops=dict(arrowstyle="->", color=fhnColors["crimson"], lw=0.8),
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), ha="center", zorder=10)
    ax_b3.annotate("B.2 (16.6%)", xy=(0.900, 16.62), xytext=(0.79, 34.0),
                   fontsize=7.1, fontweight="bold", color="#111111",
                   arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), ha="center", zorder=10)
    ax_b3.text(0.088, 106.0, r"$H$", fontsize=8.3, fontweight="bold", color=fhnColors["blue"], ha="left", va="top")
    ax_b3.text(0.345, 97.0, r"$1\ \mathrm{GHz}$", fontsize=7.2, fontweight="bold", color=fhnColors["crimson"], ha="left", va="top")
    ax_b3_r.text(0.68, 1.025, "Pure sine (SCR = 1)", fontsize=6.7, color=fhnColors["gray"], ha="center", va="bottom")

    ax_b3.set_xlim(0.05, 0.91)
    ax_b3.set_ylim(0.0, 124.0)
    ax_b3_r.set_ylim(0.75, 2.25)
    ax_b3.set_xlabel(r"Coupled Supply $V_{\mathrm{DD}} = V_{\mathrm{stim}} = V_{\mathrm{dram}}$ (V)", labelpad=2.5)
    ax_b3.set_ylabel(r"Normalized Swing & THD (%)", labelpad=2.5)
    ax_b3_r.set_ylabel(r"Slew-Crest Ratio $\mathrm{max}|\dot{V}|/(2\pi f V_{\mathrm{amp}})$",
                       color="#9B6000", labelpad=3.5)
    ax_b3_r.tick_params(axis="y", colors="#9B6000")
    ax_b3.set_title("B.3  Sinusoidal-to-Relaxation Scaling", loc="left", fontsize=8.8, fontweight="bold", pad=4)

    ax_b3.legend(
        handles=[l1, l2, l3], loc="lower right", frameon=True, facecolor="white",
        edgecolor="#CCCCCC", framealpha=0.94, fontsize=6.85, handlelength=1.45, borderpad=0.28,
    )

    # Global Tier Letters (A, B)
    fig.text(0.015, 0.945, "A", fontsize=16, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.015, 0.485, "B", fontsize=16, fontweight="bold", color="#111111", va="top", ha="left")

    return _saveFig(fig, outBase)


# Master Atlas 3: Robustness suite (PVT, MC, load, noise, PPV)

def plotFhnAtlas03ReviewerRobustness(
    dfPvt: pd.DataFrame,
    dfMc100: pd.DataFrame,
    dfLoad: pd.DataFrame,
    dfNoise78: pd.DataFrame,
    dfNoise95: pd.DataFrame,
    dfNoiseSum: pd.DataFrame,
    dfPpv: pd.DataFrame,
    dfA2Pss: pd.DataFrame,
    dfS2C1: pd.DataFrame,
    outBase: str,
) -> Tuple[str, str]:
    """
    Generate 4-panel Cebrian-Lacasa-styled Reviewer-Proofing Robustness Atlas
    (for Supplementary Information & Reviewer Defense):
      - A: PVT corners ({SS,TT,FF} x {-40,27,125 C}) + 100-run LocalMCOnly
           mismatch distributions of Hopf VDD_H and nominal E_M6.
      - B: Fan-out load (C_load) & interstage PEX capacitance scaling of
           f_nom, VDD_H, E_M6, and unbuffered vs. buffered output swing.
      - C: Physical BSIM-CMG Spectre tran noise: subthreshold coherence
           resonance at VDD=78 mV (0.26 mV rms) & near-Hopf 95 mV jitter (0.28%).
      - D: Foundry BSIM-CMG Shooting PSS PPV (exact adjoint iPRC proving
           Type-I 3-lobe V_stim + Type-II bipolar V_out) & PSS vs. tran check.
    """
    _applyFhnStyle()
    fig = plt.figure(figsize=(14.2, 9.6), facecolor="white")
    outer = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.28,
                     left=0.065, right=0.955, top=0.945, bottom=0.065)

    # Panel A: PVT corners (left) and 100-run LocalMCOnly mismatch (right)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.05, 1.0], wspace=0.34)
    ax_a1 = fig.add_subplot(gs_a[0])

    temps = [-40, 27, 125]
    c_styles = {
        "SS": (fhnColors["crimson"], "s", "-"),
        "TT": (fhnColors["blue"],    "o", "-"),
        "FF": (fhnColors["green"],   "^", "-"),
    }
    for corner, (col, mk, ls) in c_styles.items():
        sub = dfPvt[dfPvt["corner"] == corner].sort_values("temp_C")
        ax_a1.plot(sub["temp_C"].values, sub["vdd_hopf_mV"].values, color=col, marker=mk,
                   ms=5.5, lw=1.65, ls=ls, label=f"{corner}", zorder=5)
    # Reference kT/q linear temperature line anchored at TT 27 C (300.15 K -> 83.76 mV)
    t_line = np.linspace(-40, 125, 100)
    kt_ref = 83.76 * (t_line + 273.15) / 300.15
    ax_a1.plot(t_line, kt_ref, color=fhnColors["gray"], ls="--", lw=1.05, label=r"$\propto kT/q$", zorder=3)
    ax_a1.set_xticks(temps)
    ax_a1.set_ylim(58, 136)
    ax_a1.set_xlabel(r"Temperature ($^\circ\mathrm{C}$)", labelpad=2.5)
    ax_a1.set_ylabel(r"Hopf Threshold $V_{\mathrm{DD},H}$ (mV)", labelpad=2.5)
    ax_a1.set_title("A.1  PVT Scaling of Hopf $H$", loc="left", fontsize=8.6, fontweight="bold", pad=4)
    ax_a1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
                 fontsize=6.6, handlelength=1.2, columnspacing=0.6, borderpad=0.22)

    # A.2: 100-run LocalMCOnly histograms (VDD_H top, E_M6 bottom)
    gs_a2 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_a[1], hspace=0.46)
    ax_mc1 = fig.add_subplot(gs_a2[0])
    ax_mc2 = fig.add_subplot(gs_a2[1])

    vh_mc = dfMc100["vdd_hopf_mV"].dropna().values
    ax_mc1.hist(vh_mc, bins=14, color=fhnPastels["III"], edgecolor=fhnColors["blue"], lw=0.85, zorder=3)
    ax_mc1.axvline(83.76, color=fhnColors["black"], ls="--", lw=1.15, label="Nom. TT (83.8 mV)", zorder=5)
    ax_mc1.axvline(np.mean(vh_mc), color=fhnColors["blue"], lw=1.4, label=rf"MC mean ({np.mean(vh_mc):.1f} mV)", zorder=6)
    ax_mc1.set_ylim(0, 28)
    ax_mc1.set_xlabel(r"$V_{\mathrm{DD},H}$ (mV)", labelpad=1.5, fontsize=7.8)
    ax_mc1.set_ylabel("Count", labelpad=2.0, fontsize=7.8)
    ax_mc1.set_title(r"A.2  100-Run LocalMC ($27^\circ\mathrm{C}$)", loc="left", fontsize=8.6, fontweight="bold", pad=3.5)
    ax_mc1.text(0.97, 0.94, rf"$\mu={np.mean(vh_mc):.1f}\pm{np.std(vh_mc):.1f}$ mV" + "\n(+6.8 mV $Z_3$ skew)",
                transform=ax_mc1.transAxes, ha="right", va="top", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.94))

    em6_mc = dfMc100["em6Vdd0p90_V"].dropna().values * 1e3
    ax_mc2.hist(em6_mc, bins=14, color=fhnPastels["V"], edgecolor=fhnColors["green"], lw=0.85, zorder=3)
    ax_mc2.axvline(379.5, color=fhnColors["black"], ls="--", lw=1.15, zorder=5)
    ax_mc2.axvline(np.mean(em6_mc), color=fhnColors["green"], lw=1.4, zorder=6)
    ax_mc2.set_ylim(0, 27)
    ax_mc2.set_xlabel(r"$E_{M6}$ at $V_{\mathrm{DD}}=0.90\ \mathrm{V}$ (mV)", labelpad=1.5, fontsize=7.8)
    ax_mc2.set_ylabel("Count", labelpad=2.0, fontsize=7.8)
    ax_mc2.text(0.97, 0.94, rf"$\mu={np.mean(em6_mc):.1f}\pm{np.std(em6_mc):.1f}$ mV" + "\n" + r"($f_{\mathrm{nom}}=65.9\pm 1.0$ GHz)",
                transform=ax_mc2.transAxes, ha="right", va="top", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.94))

    # Panel B: Fan-out load (C_load) and interstage PEX capacitance scaling
    ax_b = fig.add_subplot(outer[0, 1])
    ax_br = ax_b.twinx()

    # Plot PEX combined series (unloaded + pex_ring_0p2/0p5/1p0/2p0) cleanly across C_ring_par
    pex_labels = ["unloaded_schematic", "pex_ring_0p2fF", "pex_ring_0p5fF", "pex_ring_1p0fF", "pex_heavy_2p0fF"]
    sub_pex = dfLoad[dfLoad["label"].isin(pex_labels)].copy()
    sub_pex["ord"] = sub_pex["label"].map({k: i for i, k in enumerate(pex_labels)})
    sub_pex = sub_pex.sort_values("ord")
    x_idx = np.arange(len(sub_pex))
    x_tick_lbls = ["Unloaded\n(0 / 0 fF)", "Light PEX\n(0.2 / 0.5 fF)", "Mod. PEX\n(0.5 / 1.0 fF)",
                   "Heavy PEX\n(1.0 / 2.0 fF)", "Extreme\n(2.0 / 5.0 fF)"]

    lb1, = ax_b.plot(x_idx, sub_pex["f_nom_GHz"].values, color=fhnColors["blue"], marker="o", ms=6,
                     lw=1.9, label=r"$f_{\mathrm{nom}}$ (GHz)", zorder=6)
    lb2, = ax_b.plot(x_idx, sub_pex["out_pp_nom_pct"].values, color=fhnColors["crimson"], marker="s", ms=5.5,
                     lw=1.7, ls="--", label=r"Unbuf. $\Delta V_{\mathrm{out}}$ (% $V_{\mathrm{DD}}$)", zorder=5)
    # Mark buffered restoration at Mod. PEX (0.5 fF ring, 2 fF load -> net26_pp = 60.8%)
    lb_buf = ax_b.scatter([2], [60.8], s=68, marker="*", facecolor=fhnColors["amber"], edgecolor=fhnColors["black"],
                          lw=0.75, label=r"2-stage buf. $V_{\mathrm{net26}}$ (60.8%)", zorder=9)
    ax_b.annotate("Isolating buffer\nrestores 60.8%", xy=(2, 60.8), xytext=(3.10, 56.0),
                  fontsize=6.9, fontweight="bold", color="#7A4C00",
                  arrowprops=dict(arrowstyle="->", color="#7A4C00", lw=0.85),
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", alpha=0.94), ha="center", zorder=10)

    # Right axis: Invariant thresholds VDD_H (mV) and E_M6 (mV)
    lb3, = ax_br.plot(x_idx, sub_pex["vdd_hopf_mV"].values, color=fhnColors["green"], marker="^", ms=5.5,
                      lw=1.6, ls="-.", label=r"$V_{\mathrm{DD},H}$ (mV, invariant)", zorder=5)
    lb4, = ax_br.plot(x_idx, sub_pex["em6Vdd0p90_V"].values * 1e3, color=fhnColors["black"], marker="D", ms=4.8,
                      lw=1.5, ls=":", label=r"$E_{M6}$ (mV, invariant)", zorder=5)

    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(x_tick_lbls, fontsize=7.1)
    ax_b.set_ylim(0, 125)
    ax_br.set_ylim(0, 620)
    ax_b.set_xlabel(r"Parasitic Regime ($C_{\mathrm{ring,par}}$ / $C_{\mathrm{load}}$)", labelpad=2.5)
    ax_b.set_ylabel(r"$f_{\mathrm{nom}}$ (GHz) & $\Delta V_{\mathrm{out}}$ (% $V_{\mathrm{DD}}$)", labelpad=2.5)
    ax_br.set_ylabel(r"Invariant Thresholds $V_{\mathrm{DD},H}$, $E_{M6}$ (mV)", labelpad=3.0)
    ax_b.set_title("B  Fan-Out & PEX Capacitance Sensitivity", loc="left", fontsize=8.8, fontweight="bold", pad=4)
    ax_b.legend(handles=[lb1, lb2, lb_buf, lb3, lb4], loc="upper right", ncol=2, frameon=True, framealpha=0.94,
                edgecolor="#CCCCCC", fontsize=6.3, handlelength=1.35, columnspacing=0.65, borderpad=0.25, labelspacing=0.22)

    # Panel C: Physical BSIM-CMG Spectre tran noise (78 mV and 95 mV)
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], hspace=0.40)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    t78 = (dfNoise78["time_s"].values - dfNoise78["time_s"].values[0]) * 1e6
    v78 = (dfNoise78["net1_V"].values - np.mean(dfNoise78["net1_V"].values)) * 1e3
    ax_c1.axhspan(-0.262, 0.262, color=fhnPastels["II"], alpha=0.85, zorder=1)
    ax_c1.plot(t78, v78, color=fhnColors["blue"], lw=1.15, zorder=4)
    ax_c1.axhline(0, color="#999999", ls=":", lw=0.7, zorder=2)
    ax_c1.set_xlim(0, 14.0)
    ax_c1.set_ylim(-0.85, 0.92)
    ax_c1.set_ylabel(r"$\delta V_{\mathrm{ring}}$ (mV)", labelpad=2.0)
    ax_c1.set_xlabel(r"Time ($\mu$s)", labelpad=1.5, fontsize=7.8)
    ax_c1.set_title(r"C.1  Sub-Hopf Coherence Resonance ($V_{\mathrm{DD}}=78\ \mathrm{mV}$, Zero Kick)",
                    loc="left", fontsize=8.5, fontweight="bold", pad=3.5)
    ax_c1.text(0.98, 0.92, r"BSIM-CMG thermal+1/f noise: $\sigma_V=0.262\ \mathrm{mV}_{\mathrm{rms}}$" + "\n" + r"Spontaneous $Q=4.06$ ringing ($\sim 0.99$ MHz)",
               transform=ax_c1.transAxes, ha="right", va="top", fontsize=6.6,
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92), zorder=8)

    t95 = (dfNoise95["time_s"].values - dfNoise95["time_s"].values[0]) * 1e6
    v95 = dfNoise95["net1_V"].values * 1e3
    ax_c2.plot(t95, v95, color=fhnColors["blue"], lw=1.25, label=r"$V_{\mathrm{ring}}$ (95 mV)", zorder=4)
    ax_c2.plot(t95, dfNoise95["net26_V"].values * 1e3, color=fhnColors["crimson"], lw=1.05, alpha=0.9, label=r"$V_{\mathrm{out}}$", zorder=3)
    ax_c2.set_xlim(0, 6.0)
    ax_c2.set_ylim(0, 98)
    ax_c2.set_ylabel("Voltage (mV)", labelpad=2.0)
    ax_c2.set_xlabel(r"Time ($\mu$s)", labelpad=1.5, fontsize=7.8)
    ax_c2.set_title(r"C.2  Near-Hopf Noisy Limit Cycle ($V_{\mathrm{DD}}=95\ \mathrm{mV}$, $1.32\ \mathrm{MHz}$)",
                    loc="left", fontsize=8.5, fontweight="bold", pad=3.5)
    ax_c2.text(0.02, 0.93, r"$\sigma_T/T = 0.276\%$ (95 mV)  |  $0.118\%$ ($17.8\ \mathrm{fs}$ @ 0.90 V)",
               transform=ax_c2.transAxes, ha="left", va="top", fontsize=6.7, fontweight="bold", color="#111111",
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.93), zorder=8)
    ax_c2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
                 fontsize=6.5, handlelength=1.2, columnspacing=0.6, borderpad=0.20)

    # Panel D: Foundry BSIM-CMG shooting PSS PPV (direct iPRC verification)
    ax_d = fig.add_subplot(outer[1, 1])
    ax_dr = ax_d.twinx()

    t_p = dfPpv["time"].values
    phi_p = (t_p - t_p[0]) / (t_p[-1] - t_p[0])
    ppv_stim = dfPpv["V2:p"].values
    ppv_out = dfPpv["net26"].values / 1e3  # k(1/A) or scaled units

    ax_dr.axhline(0.0, color=fhnColors["gray"], ls="--", lw=0.85, zorder=2)
    ld1, = ax_d.plot(phi_p, ppv_stim, color=fhnColors["blue"], lw=1.9,
                     label=r"Spectre PPV[$V_{\mathrm{stim}}$] (strictly $>0$, Type-I $Z_3$)", zorder=6)
    ax_d.fill_between(phi_p, 0.0, ppv_stim, color=fhnPastels["I"], alpha=0.55, zorder=2)
    ld2, = ax_dr.plot(phi_p, ppv_out, color=fhnColors["crimson"], lw=1.7, ls="-.",
                      label=r"Spectre PPV[$V_{\mathrm{out}}$] (bipolar, Type-II)", zorder=5)

    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(-0.08, 0.98)
    ax_dr.set_ylim(-9.2, 2.8)
    ax_d.set_xlabel(r"Normalized Limit-Cycle Phase $\phi = t / T$ ($T = 15.154\ \mathrm{ps}$)", labelpad=2.5)
    ax_d.set_ylabel(r"BSIM-CMG PPV[$V_{\mathrm{stim}}$] ($1/\mathrm{V}$)", color=fhnColors["blue"], labelpad=2.5)
    ax_dr.set_ylabel(r"BSIM-CMG PPV[$V_{\mathrm{out}}$] ($\times 10^3$)", color=fhnColors["crimson"], labelpad=3.0)
    ax_d.tick_params(axis="y", colors=fhnColors["blue"])
    ax_dr.tick_params(axis="y", colors=fhnColors["crimson"])
    ax_d.set_title("D  Foundry Spectre Shooting PSS PPV (Direct iPRC Proof)", loc="left", fontsize=8.8, fontweight="bold", pad=4)

    # Compact PSS-vs-tran summary note in clear upper-center/bottom-left space
    ax_d.text(
        0.50, 0.04,
        "Shooting PSS vs. 22 $\\mu$s tran: fixes 42.8% critical-slowing-down error\n"
        "at $H+0.24$ mV ($6.85$ vs. $9.78$ mV); agrees $<0.22\\%$ for $V_{\\mathrm{DD}}\\geq H+2$ mV",
        transform=ax_d.transAxes, ha="center", va="bottom", fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", alpha=0.94), zorder=10,
    )
    ax_d.legend(handles=[ld1, ld2], loc="upper right", frameon=True, framealpha=0.94,
                edgecolor="#CCCCCC", fontsize=6.7, handlelength=1.45, borderpad=0.26)

    # Global Panel Letters
    fig.text(0.016, 0.946, "A", fontsize=15, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.512, 0.946, "B", fontsize=15, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.016, 0.468, "C", fontsize=15, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.512, 0.468, "D", fontsize=15, fontweight="bold", color="#111111", va="top", ha="left")

    return _saveFig(fig, outBase)

