#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Wave 2 supplemental analysis and plot suite (0.5 ps FDM, 4-quadrant mixing, SHIL routing, Jeffress)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

defaultBaseDir = Path(__file__).resolve().parent


def loadCsv(dataDir: Path, name: str):
    path = dataDir / name
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def loadWf(wfDir: Path, name: str):
    path = wfDir / name
    if not path.is_file():
        return None
    cols = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for k in reader.fieldnames:
            cols[k] = []
        for row in reader:
            for k in reader.fieldnames:
                cols[k].append(float(row[k]))
    return {k: np.array(v) for k, v in cols.items()}


def r2Linear(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def plotFig7C4Supp(summary: dict, dataDir: Path, wfDir: Path, plotDir: Path):
    r4a = loadCsv(dataDir, "c4s_a_highres_fdm.csv")
    r4b = loadCsv(dataDir, "c4s_b_signed_4quad_mixing.csv")
    r4c = loadCsv(dataDir, "c4s_c_dual_payload.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.suptitle(
        "Wave 2 Supplement - C4: 0.5 ps True-SINAD FDM (K=2..8), 4-Quadrant Mixing & Dual PAM Payload",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    fdmStats = {}
    ks = sorted({int(r["k_tones"]) for r in r4a})
    cmap = plt.cm.viridis(np.linspace(0.05, 0.92, max(1, len(ks))))
    for k, col in zip(ks, cmap):
        sub = [r for r in r4a if int(r["k_tones"]) == k and int(r["profile_id"]) == 1]
        sub.sort(key=lambda r: float(r["amp_scale_V"]))
        xs = [float(r["amp_scale_V"]) * 1e3 for r in sub]
        ys = [float(r["sinad_dB"]) for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.8, ms=4.5, label=f"K={k}")
        fdmStats[f"K={k}"] = {
            "max_sinad_dB": round(max(ys), 2) if ys else 0.0,
            "best_tone_r2": round(max(float(r["tone_r2"]) for r in sub), 6) if sub else 0.0,
            "min_max_err_pct": round(min(float(r["max_tone_err_pct"]) for r in sub), 2) if sub else 0.0,
        }
    ax.axhline(13.5, color="gray", ls="--", lw=1.0, label="2 ps strobe floor (~13.5 dB)")
    ax.set_xlabel("Per-Tone Amplitude Scale (mV)")
    ax.set_ylabel("True Physical SINAD (dB)")
    ax.set_title("A. 0.5 ps Strobe FDM Capacity (K = 2..8 Prime Tones)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=7.5)
    summary["C4_supp_fdm"] = fdmStats

    # 4-quadrant signed series-stacked tail multiplication
    ax = axes[0, 1]
    xs = [float(r["prod_signed_V2"]) * 1e3 for r in r4b]
    ys = [float(r["df_diff_signed_GHz"]) for r in r4b]
    ysSum = [float(r["df_sum_signed_GHz"]) for r in r4b]
    ax.axhline(0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(0, color="k", lw=0.7, alpha=0.5)
    ax.scatter(xs, ys, s=55, c="#1f77b4", label="Signed beat df(f2-f1)", zorder=3)
    ax.scatter(xs, ysSum, s=35, marker="x", c="#d62728", label="Signed sum df(f1+f2)", zorder=4)
    if len(xs) >= 2:
        mFit, bFit = np.polyfit(xs, ys, 1)
        xLine = np.linspace(min(xs), max(xs), 100)
        ax.plot(xLine, mFit * xLine + bFit, "--", color="#1f77b4", alpha=0.7)
    r2FourQuad = r2Linear(xs, ys)
    ax.set_xlabel("Signed Input Product A1 * A2 (mV^2)")
    ax.set_ylabel("Phase-Referenced Signed Beat (GHz)")
    ax.set_title(f"B. 4-Quadrant Signed M10*M12 Mixing (R^2 = {r2FourQuad:.5f})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    summary["C4_supp_4quad"] = {
        "signed_product_r2": round(r2FourQuad, 5),
        "max_pos_beat_GHz": round(max(ys), 4) if ys else 0.0,
        "min_neg_beat_GHz": round(min(ys), 4) if ys else 0.0,
    }

    wfP = loadWf(wfDir, "wf_c4s_dual_payload.csv")
    wfF = loadWf(wfDir, "wf_c4s_dual_demod.csv")
    wfE = loadWf(wfDir, "wf_c4s_dual_env.csv")
    axFm = axes[1, 0]
    axAm = axes[1, 1]
    if wfP is not None and wfF is not None:
        tNs = wfP["time_s"] * 1e9
        axFm.plot(tNs, wfP["stim_V"], color="#1f77b4", lw=1.6, label="True stim(t) [V]")
        axFm2 = axFm.twinx()
        axFm2.plot(wfF["t_fr_s"] * 1e9, wfF["f_inst_GHz"], color="#d62728", lw=1.1, alpha=0.85, label="Demod f_inst(t) [GHz]")
        axFm.set_xlabel("Time (ns)")
        axFm.set_ylabel("stim (V)", color="#1f77b4")
        axFm2.set_ylabel("Demodulated f_inst (GHz)", color="#d62728")
        axFm.set_title("C. Simultaneous Non-Periodic 4-PAM FM Channel")
        axFm.grid(True, alpha=0.3)
    if wfP is not None and wfE is not None:
        tNs = wfP["time_s"] * 1e9
        axAm.plot(tNs, wfP["vbias_V"], color="#2ca02c", lw=1.6, label="True vbias(t) [V]")
        axAm2 = axAm.twinx()
        axAm2.plot(wfE["t_pk_s"] * 1e9, wfE["env_pp_V"], color="#9467bd", lw=1.1, alpha=0.85, label="Demod env_pp(t) [V]")
        axAm.set_xlabel("Time (ns)")
        axAm.set_ylabel("vbias (V)", color="#2ca02c")
        axAm2.set_ylabel("Demodulated Envelope Vpp (V)", color="#9467bd")
        axAm.set_title("D. Simultaneous Non-Periodic 4-PAM AM Channel (Same Trace)")
        axAm.grid(True, alpha=0.3)

    summary["C4_supp_dual_payload"] = {
        r["mode"]: {
            "fm_nrmse_pct": float(r["fm_nrmse_pct"]),
            "am_nrmse_pct": float(r["am_nrmse_pct"]),
            "fm_sym_acc": float(r["fm_sym_acc"]),
            "am_sym_acc": float(r["am_sym_acc"]),
        }
        for r in r4c
    }

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plotDir / "fig7_c4_supp.png")
    plt.close(fig)


def plotFig8C5Supp(summary: dict, dataDir: Path, wfDir: Path, plotDir: Path):
    r5a = loadCsv(dataDir, "c5s_a_staggered_shared_bus.csv")
    r5b = loadCsv(dataDir, "c5s_b_longwin_4x4_audit.csv")
    r5c = loadCsv(dataDir, "c5s_c_shil_disjoint_routing.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.suptitle(
        "Wave 2 Supplement - C5: Symmetry-Broken 25 ns Sync, Anti-Phase Equilibrium & SHIL Disjoint Routing",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    for topo, vdd, col, ls in [
        ("shared_bus", 0.90, "#1f77b4", "-"),
        ("shared_bus", 0.60, "#ff7f0e", "-"),
        ("uncoupled_ctrl", 0.90, "#7f7f7f", "--"),
    ]:
        sub = [r for r in r5a if r["topo"] == topo and abs(float(r["vdd_V"]) - vdd) < 1e-3]
        sub.sort(key=lambda r: float(r["w_B_V"]))
        xs = [(float(r["w_B_V"]) - 0.70) * 1e3 for r in sub]
        ys = [float(r["plv11_AB"]) for r in sub]
        ax.plot(xs, ys, "o" + ls, color=col, lw=1.8, ms=4.5, label=f"{topo} ({vdd:.2f} V)")
    ax.set_xlabel("Weight Detuning w_B - w_A (mV)")
    ax.set_ylabel("25 ns Steady-State PLV (1:1)")
    ax.set_title("A. Staggered-IC (T0/3) 25 ns Mutual Locking")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    sb90 = [r for r in r5a if r["topo"] == "shared_bus" and abs(float(r["vdd_V"]) - 0.90) < 1e-3]
    uc90 = [r for r in r5a if r["topo"] == "uncoupled_ctrl" and abs(float(r["vdd_V"]) - 0.90) < 1e-3]
    summary["C5_supp_staggered_shared_bus"] = {
        "shared_bus_0p90_locked_pts": sum(1 for r in sb90 if float(r["plv11_AB"]) > 0.95),
        "shared_bus_0p90_w70_plv": next((float(r["plv11_AB"]) for r in sb90 if abs(float(r["w_B_V"]) - 0.70) < 1e-4), 0.0),
        "shared_bus_0p90_w70_dphi_deg": next((float(r["dphi_11_deg"]) for r in sb90 if abs(float(r["w_B_V"]) - 0.70) < 1e-4), 0.0),
        "uncoupled_ctrl_max_plv_detuned": max((float(r["plv11_AB"]) for r in uc90 if abs(float(r["w_B_V"]) - 0.70) > 1e-4), default=0.0),
    }

    ax = axes[0, 1]
    wfAb = loadWf(wfDir, "wf_c5s_shared_bus_antiphase.csv")
    if wfAb is not None:
        tPs = (wfAb["time_s"] - wfAb["time_s"][0]) * 1e12
        ax.plot(tPs, wfAb["n1_a_V"], color="#1f77b4", lw=1.6, label="Neuron A (n1_a)")
        ax.plot(tPs, wfAb["n1_b_V"], color="#d62728", lw=1.6, label="Neuron B (n1_b)")
        ax.plot(tPs, wfAb["bus_ab_V"], color="#2ca02c", lw=1.2, ls="--", label="Shared bus_ab")
        ax.set_xlabel("Time Offset at t = 25 ns (ps)")
        ax.set_ylabel("Node Voltage (V)")
        ax.set_title("B. Verified Shared-Bus Equilibrium at w_A = w_B = 0.70 V")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    labels, vals, cols = [], [], []
    for r in r5b:
        eg = r["exp_group"]
        if eg == "audit_coinc" and abs(float(r["w_L3_V"]) - 0.45) < 1e-3:
            labels.append("Coinc L2-L4\n(25 ns)")
            vals.append(float(r["plv_L2L4"]))
            cols.append("#d62728")
        elif eg == "audit_locks" and abs(float(r["w_L3_V"]) - 0.45) < 1e-3:
            labels.append("FF 0.6V 2:3\nL2-L3 (25ns)")
            vals.append(float(r["plv_L2L3"]))
            cols.append("#1f77b4")
        elif eg == "audit_locks" and abs(float(r["w_L3_V"]) - 0.65) < 1e-3:
            labels.append("FF 0.6V 1:1\nL2-L3 (25ns)")
            vals.append(float(r["plv_L2L3"]))
            cols.append("#1f77b4")
        elif eg == "audit_1to2" and abs(float(r["w_L3_V"]) - 0.75) < 1e-3:
            labels.append("FF 0.9V 1:2\nL2-L3 (25ns)")
            vals.append(float(r["plv_L2L3"]))
            cols.append("#2ca02c")
        elif eg == "audit_rec" and abs(float(r["w_L3_V"]) - 0.45) < 1e-3:
            labels.append("REC 0.6V\nL1-L4 (25ns)")
            vals.append(float(r["plv_L1L4"]))
            cols.append("#9467bd")
    fmRows = [r for r in r5b if r["exp_group"] == "fmatch_chain" and float(r["w_L2_V"]) > 0]
    if fmRows:
        bestFm13 = max(fmRows, key=lambda r: float(r["plv_L1L3"]))
        bestFm14 = max(fmRows, key=lambda r: float(r["plv_L1L4"]))
        labels.extend([f"F-Match L1-L3\n({bestFm13['rat_L1L3']})", f"F-Match L1-L4\n({bestFm14['rat_L1L4']})"])
        vals.extend([float(bestFm13["plv_L1L3"]), float(bestFm14["plv_L1L4"])])
        cols.extend(["#ff7f0e", "#ff7f0e"])
    ax.bar(range(len(labels)), vals, color=cols, alpha=0.88)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("25 ns Verified PLV")
    ax.set_ylim(0, 1.08)
    ax.set_title("C. 25 ns Lock Audit: Coincidence vs Arnold & F-Matched Locks")
    ax.grid(True, axis="y", alpha=0.3)

    summary["C5_supp_longwin_audit"] = [
        {
            "sample_id": r["sample_id"],
            "exp_group": r["exp_group"],
            "plv_L1L2": float(r["plv_L1L2"]),
            "plv_L2L3": float(r["plv_L2L3"]),
            "plv_L1L3": float(r["plv_L1L3"]),
            "plv_L2L4": float(r["plv_L2L4"]),
            "plv_L1L4": float(r["plv_L1L4"]),
        }
        for r in r5b
    ]

    ax = axes[1, 1]
    for initTag, marker, col in [("init0", "o", "#1f77b4"), ("init180", "s", "#d62728")]:
        sub = [r for r in r5c if r["init_C_tag"] == initTag and (float(r["w_RA_V"]) > 0 or float(r["w_RB_V"]) > 0)]
        sub.sort(key=lambda r: float(r["w_RA_V"]) - float(r["w_RB_V"]))
        xs = [float(r["w_RA_V"]) - float(r["w_RB_V"]) for r in sub]
        ys = [math.cos(math.radians(float(r["dphi_AC_deg"]))) * float(r["plv_AC"]) for r in sub]
        ax.plot(xs, ys, marker + "-", color=col, lw=1.6, ms=5.5, label=f"C starts at {initTag}")
    ax.axhline(0, color="k", ls=":", lw=0.9)
    ax.axvline(0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("Relay Weight Difference w_RA - w_RB (V)")
    ax.set_ylabel("Binding Order Parameter: PLV_AC * cos(dphi_AC)")
    ax.set_title("D. 2:1 SHIL Disjoint Routing (+1 = Bound to A, -1 = Bound to B)")
    ax.set_ylim(-1.15, 1.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    summary["C5_supp_shil_routing"] = [
        {
            "init": r["init_C_tag"],
            "w_RA": float(r["w_RA_V"]),
            "w_RB": float(r["w_RB_V"]),
            "plv_AC": float(r["plv_AC"]),
            "dphi_AC_deg": float(r["dphi_AC_deg"]),
            "bound": r["bound_target"],
        }
        for r in r5c
    ]

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plotDir / "fig8_c5_supp.png")
    plt.close(fig)


def plotFig9C6Supp(summary: dict, dataDir: Path, plotDir: Path):
    r6a = loadCsv(dataDir, "c6s_a_subth_and_3f0_zoom.csv")
    r6b = loadCsv(dataDir, "c6s_b_clean_pulse_rate.csv")
    r6c = loadCsv(dataDir, "c6s_c_exact_rms_shape.csv")
    r6d = loadCsv(dataDir, "c6s_d_jeffress_delay.csv")
    r6e = loadCsv(dataDir, "c6s_e_aliasfree_env.csv")

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2), dpi=180)
    fig.suptitle(
        "Wave 2 Supplement - C6: 3*f0(w) Resonance Zoom, Constant-Duty Pulse, Exact-RMS Shape, Jeffress Delay & Alias-Free Env",
        fontsize=12.0,
        fontweight="bold",
    )

    ax = axes[0, 0]
    zStats = {}
    for w, col in [(0.55, "#1f77b4"), (0.65, "#2ca02c"), (0.75, "#ff7f0e"), (0.90, "#d62728")]:
        sub = [r for r in r6a if r["sweep_type"] == "zoom_3f0" and abs(float(r["w_dram_V"]) - w) < 1e-3]
        sub.sort(key=lambda r: float(r["f_in_GHz"]))
        xs = [float(r["f_in_GHz"]) for r in sub]
        ys = [float(r["v_rms_ac_V"]) * 1e3 for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.6, ms=3.5, label=f"w={w:.2f} V")
        if sub:
            pk = max(sub, key=lambda r: float(r["v_rms_ac_V"]))
            zStats[f"w={w:.2f}"] = {
                "peak_f_in_GHz": float(pk["f_in_GHz"]),
                "peak_v_rms_mV": round(float(pk["v_rms_ac_V"]) * 1e3, 1),
                "true_rate_GHz": float(pk["true_rate_GHz"]),
                "plv_to_in": float(pk["plv_to_in"]),
            }
    ax.set_xlabel("Input Frequency f_in (GHz)")
    ax.set_ylabel("Output AC RMS (mV)")
    ax.set_title("A. 0.5 GHz Zoom: Weight-Tunable 3*f0(w) Tail Resonance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    subthCtrl = [r for r in r6a if r["sweep_type"] == "subth_ctrl"]
    subthAc = [r for r in r6a if r["sweep_type"] == "subth_ac"]
    summary["C6_supp_ac_zoom"] = {
        "subth_ctrl_max_full_spikes": max((int(r["n_full_spikes"]) for r in subthCtrl), default=0),
        "subth_ac_max_full_spikes": max((int(r["n_full_spikes"]) for r in subthAc), default=0),
        "subth_ac_max_v_rms_mV": round(max((float(r["v_rms_ac_V"]) * 1e3 for r in subthAc), default=0.0), 1),
        "zoom_3f0_peaks": zStats,
    }

    ax = axes[0, 1]
    for dm, w, col, ls in [
        ("const_pw5p", 0.48, "#1f77b4", "-"),
        ("const_duty25", 0.48, "#d62728", "-"),
        ("const_duty25", 0.70, "#2ca02c", "--"),
    ]:
        sub = [r for r in r6b if r["duty_mode"] == dm and abs(float(r["w_dram_V"]) - w) < 1e-3]
        sub.sort(key=lambda r: float(r["f_pulse_GHz"]))
        xs = [float(r["f_pulse_GHz"]) for r in sub]
        ys = [float(r["true_rate_L2_GHz"]) for r in sub]
        ax.plot(xs, ys, "o" + ls, color=col, lw=1.6, ms=4, label=f"{dm} (w={w:.2f})")
    ax.set_xlabel("Input Pulse Rate f_pulse (GHz)")
    ax.set_ylabel("L2 True Firing Rate (GHz)")
    ax.set_title("B. Overlap-Free Pulse Rate: 5 ps Fixed vs 25% Fixed Duty")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[0, 2]
    shColors = {
        "sine": "#1f77b4",
        "square50": "#ff7f0e",
        "spike15": "#2ca02c",
        "saw_rise": "#9467bd",
        "saw_fall": "#d62728",
    }
    rmsVals = [float(r["v_in_rms_ac_V"]) for r in r6c]
    for sh, col in shColors.items():
        sub = [r for r in r6c if r["shape"] == sh and abs(float(r["v_dc_V"]) - 0.44) < 1e-3]
        sub.sort(key=lambda r: float(r["f_in_GHz"]))
        xs = [float(r["f_in_GHz"]) for r in sub]
        ys = [float(r["true_rate_GHz"]) for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.6, ms=4, label=sh)
    ax.set_xlabel("Input Frequency f_in (GHz)")
    ax.set_ylabel("True Firing Rate N/T (GHz)")
    if rmsVals:
        ax.set_title(f"C. Exact-RMS Shape Selectivity (RMS={min(rmsVals):.4f}..{max(rmsVals):.4f} V)")
    else:
        ax.set_title("C. Exact-RMS Shape Selectivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)
    summary["C6_supp_exact_rms"] = {
        "min_rms_V": round(min(rmsVals), 5) if rmsVals else 0.0,
        "max_rms_V": round(max(rmsVals), 5) if rmsVals else 0.0,
        "rms_spread_pct": round((max(rmsVals) - min(rmsVals)) / 0.14142 * 100.0, 3) if rmsVals else 0.0,
    }

    ax = axes[1, 0]
    jStats = {}
    for w1, col in [(0.90, "#1f77b4"), (0.80, "#2ca02c"), (0.72, "#ff7f0e"), (0.65, "#d62728")]:
        sub = [r for r in r6d if abs(float(r["w1_V"]) - w1) < 1e-3]
        sub.sort(key=lambda r: float(r["lag_ps"]))
        xs = [float(r["lag_ps"]) for r in sub]
        ys = [float(r["true_rate_bus2_GHz"]) for r in sub]
        sws = [float(r["sw_bus2_V"]) for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.7, ms=3.8, label=f"w1={w1:.2f} V (max sw={max(sws):.2f}V)" if sws else f"w1={w1:.2f} V")
        if sub:
            pk = max(sub, key=lambda r: (float(r["true_rate_bus2_GHz"]), float(r["sw_bus2_V"])))
            jStats[f"w1={w1:.2f}"] = {
                "peak_lag_ps": float(pk["lag_ps"]),
                "peak_rate_GHz": float(pk["true_rate_bus2_GHz"]),
                "peak_sw_bus2_V": float(pk["sw_bus2_V"]),
                "min_rate_GHz": min(ys),
            }
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Input Arrival Lag t_1 - t_0 (ps)")
    ax.set_ylabel("L2 Bus True Firing Rate (GHz)")
    ax.set_title("D. Full-Rail Programmable Jeffress Picosecond Delay Line")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)
    summary["C6_supp_jeffress"] = jStats

    ax = axes[1, 1]
    for w1, col in [(0.90, "#1f77b4"), (0.80, "#2ca02c"), (0.72, "#ff7f0e"), (0.65, "#d62728")]:
        sub = [r for r in r6d if abs(float(r["w1_V"]) - w1) < 1e-3]
        sub.sort(key=lambda r: float(r["lag_ps"]))
        xs = [float(r["lag_ps"]) for r in sub]
        ys = [float(r["sw_bus2_V"]) for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.7, ms=3.8, label=f"w1={w1:.2f} V")
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Input Arrival Lag t_1 - t_0 (ps)")
    ax.set_ylabel("L2 Bus Peak-to-Peak Swing (V)")
    ax.set_title("E. Jeffress Delay Swing (Full-Rail ON vs mV OFF)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    for topo, col in [("single", "#1f77b4"), ("relay_2layer", "#d62728")]:
        sub = [r for r in r6e if r["topo"] == topo]
        sub.sort(key=lambda r: float(r["f_env_GHz"]))
        xs = [float(r["f_env_GHz"]) for r in sub]
        ys = [float(r["fm_resp_GHz"]) for r in sub]
        ax.plot(xs, ys, "o-", color=col, lw=1.7, ms=4.5, label=f"{topo} FM resp")
    ax.set_xlabel("Envelope Modulation Rate f_env (GHz)")
    ax.set_ylabel("Demodulated Baseband FM Response (GHz)")
    ax.set_title("F. Alias-Free Envelope Transfer (f_sub = 10 GHz < f_c/4)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    summary["C6_supp_aliasfree_env"] = {
        topo: {
            "min_fm_GHz": round(min(float(r["fm_resp_GHz"]) for r in r6e if r["topo"] == topo), 3),
            "max_fm_GHz": round(max(float(r["fm_resp_GHz"]) for r in r6e if r["topo"] == topo), 3),
            "min_r2": round(min(float(r["fm_r2_env"]) for r in r6e if r["topo"] == topo), 4),
        }
        for topo in ("single", "relay_2layer")
        if any(r["topo"] == topo for r in r6e)
    }

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plotDir / "fig9_c6_supp.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze Wave 2 supplemental Spectre outputs.")
    parser.add_argument("--dataDir", type=Path, default=defaultBaseDir / "data_supp", help="Directory with Wave 2 supplement CSVs.")
    parser.add_argument("--outDir", type=Path, default=defaultBaseDir, help="Output directory for plots/ and summary JSON.")
    args = parser.parse_args()

    wfDir = args.dataDir / "waveforms"
    plotDir = args.outDir / "plots"
    plotDir.mkdir(parents=True, exist_ok=True)

    summary = {}
    plotFig7C4Supp(summary, args.dataDir, wfDir, plotDir)
    plotFig8C5Supp(summary, args.dataDir, wfDir, plotDir)
    plotFig9C6Supp(summary, args.dataDir, plotDir)
    outJson = args.outDir / "wave2_supp_summary_report.json"
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved fig7_c4_supp.png, fig8_c5_supp.png, fig9_c6_supp.png and {outJson}")


if __name__ == "__main__":
    main()
