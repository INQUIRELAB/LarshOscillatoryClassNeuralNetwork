#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Wave 2 analysis and plot suite (C4 multiplexing, C5 disjoint sync, C6 resonance)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

defaultBaseDir = Path(__file__).resolve().parent


def _linearR2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    c = np.corrcoef(x, y)[0, 1]
    return float(c * c) if np.isfinite(c) else 0.0


def plotC4(report: dict, dataDir: Path, plotDir: Path):
    p4a = dataDir / "c4a_dual_am_fm.csv"
    p4b = dataDir / "c4b_multitone_fdm.csv"
    p4m = dataDir / "c4c_analog_mixing.csv"
    p4e = dataDir / "c4c_envelope_wave.csv"
    if not (p4a.is_file() and p4b.is_file() and p4m.is_file() and p4e.is_file()):
        return

    dfA = pd.read_csv(p4a)
    dfB = pd.read_csv(p4b)
    dfM = pd.read_csv(p4m)
    dfE = pd.read_csv(p4e)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    subA = dfA[(np.isclose(dfA["f_fm_GHz"], 1.0)) & (np.isclose(dfA["f_am_GHz"], 1.7))]
    for aAm, grp in subA.groupby("a_am_V"):
        gs = grp.sort_values("a_fm_V")
        ax.plot(gs["a_fm_V"], gs["fm_sig_GHz"], "-o", lw=1.8, label=f"a_AM={aAm:.2f}V (FM iso={gs['fm_isolation_dB'].median():.1f}dB)")
    ax.set_xlabel("Stim FM Amplitude a_FM (V)")
    ax.set_ylabel("Recovered FM Signal Delta_f(1.0 GHz) (GHz)")
    ax.set_title("A. Orthogonal Dual-Channel FM Recovery (Invariant to Simultaneous AM)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[0, 1]
    for aFm, grp in subA.groupby("a_fm_V"):
        gs = grp.sort_values("a_am_V")
        ax.plot(gs["a_am_V"], gs["am_sig_V"] * 1e3, "-s", lw=1.8, label=f"a_FM={aFm:.2f}V (AM iso={gs['am_isolation_dB'].median():.1f}dB)")
    ax.set_xlabel("Vbias AM Amplitude a_AM (V)")
    ax.set_ylabel("Recovered AM Envelope Signal dE(1.7 GHz) (mV)")
    ax.set_title("B. Orthogonal Dual-Channel AM Recovery (Invariant to Simultaneous FM)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[1, 0]
    fdmSum = {}
    for aSc, grp in dfB.groupby("amp_scale_V"):
        meds = grp.groupby("k_tones")["sinad_dB"].median()
        ax.plot(meds.index, meds.values, "-o", lw=2, label=f"A_tone={aSc * 1e3:.0f} mV")
    for kT, grp in dfB.groupby("k_tones"):
        fdmSum[f"K={int(kT)}"] = {
            "max_sinad_dB": round(float(grp["sinad_dB"].max()), 2),
            "med_tone_r2": round(float(grp["tone_r2"].median()), 4),
            "med_fm_total_r2": round(float(grp["fm_total_r2"].median()), 4),
        }
    ax.axhline(15.0, color="gray", ls="--", lw=1.0, label="15 dB Clean Separation Target")
    ax.set_xlabel("Simultaneous Prime-Frequency Tones K in One Neuron")
    ax.set_ylabel("Demodulated Multi-Tone SINAD (dB)")
    ax.set_title("C. Single-Neuron Multi-Tone FDM Capacity (K = 2..5 Tones)")
    ax.set_xticks([2, 3, 4, 5])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    d5 = dfB[(dfB["k_tones"] == 5) & (dfB["amp_scale_V"] <= 0.045)]
    xIn, yRec = [], []
    for m in range(5):
        xIn.extend(d5[f"a_in_{m}"].to_numpy())
        yRec.extend(d5[f"df_rec_{m}"].to_numpy())
    xIn, yRec = np.asarray(xIn), np.asarray(yRec)
    r2FiveTone = _linearR2(xIn, yRec)
    ax.scatter(xIn * 1e3, yRec, s=36, alpha=0.8, color="#1f77b4", edgecolors="k", lw=0.4)
    if len(xIn) >= 2:
        slope, intercept = np.polyfit(xIn * 1e3, yRec, 1)
        xx = np.linspace(xIn.min() * 1e3, xIn.max() * 1e3, 50)
        ax.plot(xx, slope * xx + intercept, "r--", lw=1.8, label=f"Linear fit (R^2 = {r2FiveTone:.4f})")
    ax.set_xlabel("True Input Tone Amplitude (mV)")
    ax.set_ylabel("Reconstructed FM Tone Amplitude (GHz)")
    ax.set_title("D. 5 Simultaneous Tones Reconstructed Independently from One v_out(t)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Wave 2 - Campaign 4 (Part 1): Orthogonal AM+FM Dual Channel & K=2..5 Multi-Tone FDM", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig1_C4_orthogonal_AM_FM_and_FDM.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    mixSum = {}
    for ax, mode, title in zip(
        (axes[0, 0], axes[0, 1]),
        ("stacked_tail_M10_M12", "single_port_stim"),
        (
            "A. Series-Stacked Tail M10-M12 Product Beat vs A1*A2 (64 pts)",
            "B. Single-Port Curvature Product Beat vs A1*A2 (36 pts)",
        ),
    ):
        dm = dfM[dfM["mix_mode"] == mode]
        if dm.empty and mode == "stacked_tail_M10_M12":
            dm = dfM[dfM["mix_mode"].str.endswith("M10_M12", na=False)]
        prodTrue = dm["a1_times_a2_V2"].to_numpy()
        beatRec = 0.5 * (dm["df_diff_GHz"].to_numpy() + dm["df_sum_GHz"].to_numpy())
        r2Prod = _linearR2(prodTrue, beatRec)
        r2A1 = _linearR2(dm["a1_V"].to_numpy(), dm["df_f1_GHz"].to_numpy())
        r2A2 = _linearR2(dm["a2_V"].to_numpy(), dm["df_f2_GHz"].to_numpy())
        r2SumIn = _linearR2(dm["a1_plus_a2_V"].to_numpy(), dm["df_f1_GHz"].to_numpy() + dm["df_f2_GHz"].to_numpy())
        mixSum[mode] = {
            "r2_A1": round(r2A1, 4),
            "r2_A2": round(r2A2, 4),
            "r2_A1_plus_A2": round(r2SumIn, 4),
            "r2_A1_times_A2": round(r2Prod, 4),
            "max_beat_GHz": round(float(beatRec.max()), 3) if len(beatRec) else 0.0,
        }
        sc = ax.scatter(prodTrue * 1e3, beatRec, c=dm["a1_plus_a2_V"], cmap="viridis", s=45, edgecolors="k", lw=0.4)
        fig.colorbar(sc, ax=ax, label="A1 + A2 (V)")
        if len(prodTrue) >= 2:
            sl, ic = np.polyfit(prodTrue * 1e3, beatRec, 1)
            xx = np.linspace(prodTrue.min() * 1e3, prodTrue.max() * 1e3, 50)
            ax.plot(xx, sl * xx + ic, "r--", lw=1.8, label=f"Product R^2={r2Prod:.4f} | A1 R^2={r2A1:.3f}, A2 R^2={r2A2:.3f}")
        ax.set_xlabel("True Analog Product A1 * A2 (mV^2 x 10^3)")
        ax.set_ylabel("Extracted Beat Product (dF_|f2-f1| + dF_{f1+f2})/2 (GHz)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    envSum = {}
    for vDc, ls in ((0.48, "-"), (0.65, "--")):
        for fEnv, col in ((0.4, "#1f77b4"), (0.8, "#2ca02c"), (1.5, "#d62728")):
            de = dfE[
                (np.isclose(dfE["v_dc_V"], vDc))
                & (np.isclose(dfE["f_sub_GHz"], 4.0))
                & (np.isclose(dfE["f_env_GHz"], fEnv))
            ].sort_values("m_env")
            if not de.empty:
                r2E = _linearR2(de["m_env"].to_numpy(), de["df_fenv_baseband_GHz"].to_numpy())
                ax.plot(
                    de["m_env"],
                    de["df_fenv_baseband_GHz"],
                    ls=ls,
                    marker="o",
                    lw=1.8,
                    color=col,
                    label=f"Vdc={vDc:.2f}V, f_env={fEnv:.1f}GHz (R2={r2E:.3f})",
                )
                if abs(vDc - 0.48) < 1e-3 and abs(fEnv - 0.8) < 1e-3:
                    envSum["rectifying_knee_0p48V_0p8G"] = {
                        "baseband_r2": round(r2E, 4),
                        "max_baseband_fenv_GHz": round(float(de["df_fenv_baseband_GHz"].max()), 3),
                        "simultaneous_fsub_GHz": round(float(de["df_fsub_GHz"].mean()), 3),
                        "max_sideband_GHz": round(float(0.5 * (de["df_lsb_GHz"].max() + de["df_usb_GHz"].max())), 3),
                    }
    ax.set_xlabel("Input Wave Envelope Modulation Depth m_env")
    ax.set_ylabel("Self-Demodulated Baseband Signal at f_env (GHz)")
    ax.set_title("C. Single-Neuron Self-Demodulation of Envelope-Modulated Input Wave")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    deHi = dfE[
        (np.isclose(dfE["v_dc_V"], 0.48))
        & (np.isclose(dfE["f_sub_GHz"], 4.0))
        & (np.isclose(dfE["f_env_GHz"], 0.8))
        & (np.isclose(dfE["m_env"], 1.0))
    ]
    if not deHi.empty:
        r = deHi.iloc[0]
        comps = ["Baseband\nf_env (0.8G)", "Lower SB\nf_sub-f_env (3.2G)", "Sub-Carrier\nf_sub (4.0G)", "Upper SB\nf_sub+f_env (4.8G)"]
        vals = [r["df_fenv_baseband_GHz"], r["df_lsb_GHz"], r["df_fsub_GHz"], r["df_usb_GHz"]]
        bars = ax.bar(comps, vals, color=["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"], edgecolor="k")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f} GHz", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel("Simultaneously Recovered FM Amplitude (GHz)")
        ax.set_title("D. Concurrent Envelope (0.8G) + Carrier (4.0G) + Sidebands in One Trace")
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Wave 2 - Campaign 4 (Part 2): Simultaneous Nonlinear Product Mixing & Envelope Extraction", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig2_C4_mixing_product_and_envelope.png", dpi=180)
    plt.close(fig)

    report["C4_MultiComponent"] = {
        "dual_am_fm": {
            "median_fm_isolation_dB": round(float(dfA["fm_isolation_dB"].median()), 2),
            "median_am_isolation_dB": round(float(dfA["am_isolation_dB"].median()), 2),
            "fm_recovery_r2_across_grid": round(_linearR2(subA["a_fm_V"].to_numpy(), subA["fm_sig_GHz"].to_numpy()), 4),
            "am_recovery_r2_across_grid": round(_linearR2(subA["a_am_V"].to_numpy(), subA["am_sig_V"].to_numpy()), 4),
        },
        "multitone_fdm": fdmSum,
        "five_tone_global_r2": round(r2FiveTone, 4),
        "analog_mixing": mixSum,
        "envelope_extraction": envSum,
    }


def plotC5(report: dict, dataDir: Path, plotDir: Path):
    p5a = dataDir / "c5a_4x4_sync_ff_vs_rec.csv"
    p5b = dataDir / "c5b_disjoint_routing_switch.csv"
    p5c = dataDir / "c5c_mutual_pulling.csv"
    if not (p5a.is_file() and p5b.is_file() and p5c.is_file()):
        return

    dfA = pd.read_csv(p5a)
    dfB = pd.read_csv(p5b)
    dfC = pd.read_csv(p5c)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    c5aSum = {}
    for rowI, vdd in enumerate((0.60, 0.90)):
        for colI, arch in enumerate(("FF", "REC")):
            ax = axes[rowI, colI]
            sub = dfA[(dfA["arch"] == arch) & (np.isclose(dfA["vdd_V"], vdd))]
            piv = sub.pivot_table(index="w_L2_V", columns="w_L3_V", values="plv_best_L1L4", aggfunc="mean")
            im = ax.imshow(piv.to_numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([f"{r:.2f}" for r in piv.index])
            for ii in range(piv.shape[0]):
                for jj in range(piv.shape[1]):
                    val = piv.to_numpy()[ii, jj]
                    ax.text(
                        jj,
                        ii,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black" if val > 0.6 else "white",
                        fontweight="bold",
                    )
            fig.colorbar(im, ax=ax, label="Disjoint L1<->L4 PLV")
            ax.set_xlabel("Layer-3 Relay Weight w_L3 (V)")
            ax.set_ylabel("Layer-2 Relay Weight w_L2 (V) [0.00 = OFF Control]")
            ax.set_title(f"{arch} 4x4 Array | VDD={vdd:.2f}V | Disjoint L1<->L4 Best PLV")

            ctrl = sub[np.isclose(sub["w_L2_V"], 0.0)]["plv_best_L1L4"].max()
            act = sub[sub["w_L2_V"] > 0.0]
            c5aSum[f"{arch}_VDD{vdd:.2f}"] = {
                "off_control_max_plv_L1L4": round(float(ctrl), 4),
                "max_plv_L1L2": round(float(act["plv_best_L1L2"].max()), 4),
                "max_plv_L1L3": round(float(act["plv_best_L1L3"].max()), 4),
                "max_plv_L1L4": round(float(act["plv_best_L1L4"].max()), 4),
                "n_strong_L1L4_ge0p85": int((act["plv_best_L1L4"] >= 0.85).sum()),
            }

    fig.suptitle(
        "Wave 2 - Campaign 5a: Disjoint Cross-Layer Sync (L1 <-> L4 Across L2 & L3) - Feedforward vs Recurrent",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plotDir / "fig3_C5_crosslayer_sync_FF_vs_REC.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    c5bSum = {}
    for ax, arch, title in zip(
        (axes[0, 0], axes[0, 1]),
        ("FF", "REC"),
        (
            "A. Disjoint L1{A,B}->L3{C,D} Binding Switch (Feedforward)",
            "B. Disjoint L1{A,B}->L3{C,D} Binding Switch (Recurrent)",
        ),
    ):
        sub = dfB[(dfB["arch"] == arch) & (np.isclose(dfB["vdd_V"], 0.60))]
        states = [
            ("OFF\nControl", 0.00, 0.00, 0.00, 0.00),
            ("Straight\nC<-A, D<-B", 0.85, 0.00, 0.00, 0.85),
            ("Swapped\nC<-B, D<-A", 0.00, 0.85, 0.85, 0.00),
            ("Broadcast A\nC,D<-A", 0.85, 0.00, 0.85, 0.00),
            ("Broadcast B\nC,D<-B", 0.00, 0.85, 0.00, 0.85),
        ]
        xLbls, pac, pbc, pad, pbd = [], [], [], [], []
        for lbl, wac, wbc, wad, wbd in states:
            m = (
                np.isclose(sub["w_AC_V"], wac)
                & np.isclose(sub["w_BC_V"], wbc)
                & np.isclose(sub["w_AD_V"], wad)
                & np.isclose(sub["w_BD_V"], wbd)
            )
            if m.any():
                r = sub[m].iloc[0]
                xLbls.append(lbl)
                pac.append(r["plv_AC_best"])
                pbc.append(r["plv_BC_best"])
                pad.append(r["plv_AD_best"])
                pbd.append(r["plv_BD_best"])
        x = np.arange(len(xLbls))
        wBar = 0.19
        ax.bar(x - 1.5 * wBar, pac, wBar, label="PLV(A, C)", color="#1f77b4")
        ax.bar(x - 0.5 * wBar, pbc, wBar, label="PLV(B, C)", color="#ff7f0e")
        ax.bar(x + 0.5 * wBar, pad, wBar, label="PLV(A, D)", color="#2ca02c")
        ax.bar(x + 1.5 * wBar, pbd, wBar, label="PLV(B, D)", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(xLbls, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Disjoint Layer-1 <-> Layer-3 PLV")
        ax.set_title(title + " (VDD=0.60V)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2)
        if len(pac) >= 3:
            c5bSum[arch] = {
                "off_max_plv": round(float(max(pac[0], pbc[0], pad[0], pbd[0])), 4),
                "straight_AC_BD": [round(float(pac[1]), 4), round(float(pbd[1]), 4)],
                "straight_cross_BC_AD": [round(float(pbc[1]), 4), round(float(pad[1]), 4)],
                "swapped_BC_AD": [round(float(pbc[2]), 4), round(float(pad[2]), 4)],
                "swapped_cross_AC_BD": [round(float(pac[2]), 4), round(float(pbd[2]), 4)],
            }

    ax = axes[1, 0]
    c5cSum = {}
    for (topo, _, wr), grp in dfC[np.isclose(dfC["vdd_V"], 0.90)].groupby(["topo", "vdd_V", "w_relay_V"]):
        gs = grp.sort_values("w_B_V")
        lbl = f"{topo} (w_rel={wr:.2f}V)"
        ax.plot(gs["w_B_V"] - 0.70, gs["df_AB_GHz"], "-o", ms=4, lw=1.8, label=lbl)
        numLocked = int((gs["plv11_AB"] >= 0.85).sum())
        c5cSum[lbl] = {"n_1to1_locked_pts": numLocked, "max_plv11": round(float(gs["plv11_AB"].max()), 4)}
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set_xlabel("Intrinsic Weight Detuning w_B - w_A (V)")
    ax.set_ylabel("Steady-State Frequency Difference f_B - f_A (GHz)")
    ax.set_title("C. Mutual Frequency Pulling (Flat Zero-Plateau = Synchronized Lock)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    for (topo, _, wr), grp in dfC[np.isclose(dfC["vdd_V"], 0.90)].groupby(["topo", "vdd_V", "w_relay_V"]):
        gs = grp.sort_values("w_B_V")
        ax.plot(gs["w_B_V"] - 0.70, gs["plv11_AB"], "-s", ms=4, lw=1.8, label=f"{topo} (w_rel={wr:.2f}V)")
    ax.axhline(0.85, color="gray", ls="--", lw=1.0, label="Strong Lock Threshold (PLV=0.85)")
    ax.set_xlabel("Intrinsic Weight Detuning w_B - w_A (V)")
    ax.set_ylabel("Pairwise 1:1 Phase-Locking Value PLV(A, B)")
    ax.set_title("D. Synchronization Tongue vs Intermediate Relay Weight w_relay")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle(
        "Wave 2 - Campaign 5b & 5c: Weight-Programmable Disjoint Routing Switch & Mutual Pulling",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plotDir / "fig4_C5_routing_switch_and_mutual_pull.png", dpi=180)
    plt.close(fig)

    report["C5_DisjointSync"] = {"C5a_4x4": c5aSum, "C5b_routing_switch": c5bSum, "C5c_mutual_pull": c5cSum}


def plotC6(report: dict, dataDir: Path, plotDir: Path):
    p6a = dataDir / "c6a_ac_resonance.csv"
    p6b = dataDir / "c6b_pulse_rate_resonance.csv"
    p6c = dataDir / "c6c_equal_rms_shape.csv"
    p6d = dataDir / "c6d_coincidence_delay.csv"
    p6e = dataDir / "c6e_envelope_rate.csv"
    if not (p6a.is_file() and p6b.is_file() and p6c.is_file() and p6d.is_file() and p6e.is_file()):
        return

    dfA = pd.read_csv(p6a)
    dfB = pd.read_csv(p6b)
    dfC = pd.read_csv(p6c)
    dfD = pd.read_csv(p6d)
    dfE = pd.read_csv(p6e)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    sa = dfA[(np.isclose(dfA["vdd_V"], 0.90)) & (np.isclose(dfA["v_dc_V"], 0.42))]
    pivA = sa.pivot_table(index="w_dram_V", columns="f_in_GHz", values="plv_to_in", aggfunc="mean")
    im = ax.imshow(
        pivA.to_numpy(),
        aspect="auto",
        origin="lower",
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        extent=[pivA.columns.min(), pivA.columns.max(), pivA.index.min(), pivA.index.max()],
    )
    fig.colorbar(im, ax=ax, label="Input-Locked PLV")
    ax.set_xlabel("Input AC Frequency f_in (GHz)")
    ax.set_ylabel("eDRAM Weight w_dram (V)")
    ax.set_title("A. Weight-Tunable AC Resonance Map (PLV vs w_dram & f_in, Vdc=0.42V)")

    ax = axes[0, 1]
    saSub = dfA[(np.isclose(dfA["vdd_V"], 0.90)) & (np.isclose(dfA["v_dc_V"], 0.34))]
    c6aPeaks = {}
    for wV, grp in saSub.groupby("w_dram_V"):
        gs = grp.sort_values("f_in_GHz")
        ax.plot(gs["f_in_GHz"], gs["v_rms_ac_V"] * 1e3, "-o", ms=3, lw=1.6, label=f"w={wV:.2f}V")
        idxPk = gs["v_rms_ac_V"].idxmax()
        rPk = gs.loc[idxPk]
        c6aPeaks[f"w={wV:.2f}V"] = {
            "peak_f_in_GHz": float(rPk["f_in_GHz"]),
            "peak_v_rms_mV": round(float(rPk["v_rms_ac_V"] * 1e3), 2),
            "min_v_rms_mV": round(float(gs["v_rms_ac_V"].min() * 1e3), 2),
            "peak_plv": round(float(sa[np.isclose(sa["w_dram_V"], wV)]["plv_to_in"].max()), 4),
        }
    ax.set_xlabel("Input AC Frequency f_in (GHz)")
    ax.set_ylabel("Output AC RMS Voltage (mV)")
    ax.set_title("B. Subthreshold AC Resonance Curves (Vdc=0.34V, A_in=0.14V)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 0]
    for (topo, wV), grp in dfB.groupby(["topo", "w_dram_V"]):
        gs = grp.sort_values("f_pulse_GHz")
        yCol = "f_L2_GHz" if topo == "relay_2layer" else "f_L1_GHz"
        ls = "-" if topo == "relay_2layer" else "--"
        ax.plot(gs["f_pulse_GHz"], gs[yCol], ls=ls, marker=".", lw=1.8, label=f"{topo} w={wV:.2f}V")
    ax.set_xlabel("Input 15 ps Pulse Repetition Rate f_pulse (GHz)")
    ax.set_ylabel("Output Spiking Frequency (GHz)")
    ax.set_title("C. Pulse-Rate / ISI Tuning Curves (Single vs 2-Layer Relay)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    ax = axes[1, 1]
    for (topo, vDc), grp in dfE.groupby(["topo", "v_dc_V"]):
        gs = grp.sort_values("f_env_GHz")
        ax.plot(gs["f_env_GHz"], gs["fm_resp_GHz"], "-o", ms=3.5, lw=1.8, label=f"{topo} Vdc={vDc:.2f}V")
    ax.set_xlabel("Input Envelope Modulation Rate f_env (GHz, 30 GHz Carrier)")
    ax.set_ylabel("Extracted Baseband FM Response at f_env (GHz)")
    ax.set_title("D. Envelope / Burst-Rate Frequency Response")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Wave 2 - Campaign 6 (Part 1): AC Frequency, Pulse-Rate ISI & Envelope Resonance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig5_C6_ac_and_pulse_resonance.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    shapeColors = {
        "sine": "#1f77b4",
        "square50": "#ff7f0e",
        "spike15": "#d62728",
        "saw_rise": "#2ca02c",
        "saw_fall": "#9467bd",
    }

    c6cSum = {}
    for ax, vDc, title in zip(
        (axes[0, 0], axes[0, 1]),
        (0.36, 0.44),
        (
            "A. Equal-RMS 5-Shape Selectivity @ Vdc=0.36V (Subthreshold)",
            "B. Equal-RMS 5-Shape Selectivity @ Vdc=0.44V (Onset)",
        ),
    ):
        sc = dfC[np.isclose(dfC["v_dc_V"], vDc)]
        shMeans = {}
        for sh, grp in sc.groupby("shape"):
            gs = grp.sort_values("f_in_GHz")
            ax.plot(
                gs["f_in_GHz"],
                gs["f_out_GHz"],
                "-o",
                ms=4,
                lw=2,
                color=shapeColors[sh],
                label=f"{sh} (RMS={gs['v_in_rms_ac_V'].mean():.4f}V)",
            )
            shMeans[sh] = {
                "mean_f_out_GHz": round(float(gs["f_out_GHz"].mean()), 3),
                "max_f_out_GHz": round(float(gs["f_out_GHz"].max()), 3),
                "verified_rms_V": round(float(gs["v_in_rms_ac_V"].mean()), 4),
            }
        c6cSum[f"Vdc={vDc:.2f}V"] = shMeans
        ax.set_xlabel("Input Waveform Frequency f_in (GHz)")
        ax.set_ylabel("Neuron Output Spiking Rate f_out (GHz)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    c6dSum = {}
    for ax, wCfg, title in zip(
        (axes[1, 0], axes[1, 1]),
        ("sym_0p85_0p85", "asym_0p90_0p58"),
        (
            "C. 2-Layer Phase-Coincidence Delay Resonance (Symmetric w=0.85/0.85)",
            "D. Phase-Coincidence Delay Resonance (Asymmetric w=0.90/0.58)",
        ),
    ):
        sd = dfD[dfD["w_cfg"] == wCfg]
        cfgD = {}
        for fi, grp in sd.groupby("f_in_GHz"):
            gs = grp.sort_values("phase_lag_frac")
            ax.plot(
                gs["phase_lag_frac"],
                gs["f_bus2_GHz"],
                "-o",
                ms=4,
                lw=2,
                label=f"f_in={fi:.0f} GHz (max={gs['f_bus2_GHz'].max():.1f}, min={gs['f_bus2_GHz'].min():.1f} GHz)",
            )
            idxMx = gs["f_bus2_GHz"].idxmax()
            cfgD[f"f={fi:.0f}G"] = {
                "peak_lag_frac": float(gs.loc[idxMx, "phase_lag_frac"]),
                "max_bus2_GHz": round(float(gs["f_bus2_GHz"].max()), 2),
                "min_bus2_GHz": round(float(gs["f_bus2_GHz"].min()), 2),
                "contrast_ratio": round(float(gs["f_bus2_GHz"].max() / max(gs["f_bus2_GHz"].min(), 0.01)), 2),
            }
        c6dSum[wCfg] = cfgD
        ax.set_xlabel("Inter-Channel Arrival Phase Lag Delta_phi / 2*pi")
        ax.set_ylabel("Layer-2 Output Bus Frequency f_bus2 (GHz)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Wave 2 - Campaign 6 (Part 2): Equal-RMS Waveform-Shape & Phase-Coincidence Resonance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig6_C6_shape_and_coincidence_resonance.png", dpi=180)
    plt.close(fig)

    report["C6_Resonance"] = {
        "C6a_subthreshold_ac_peaks": c6aPeaks,
        "C6c_equal_rms_shape": c6cSum,
        "C6d_coincidence_delay": c6dSum,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Wave 2 Spectre outputs and generate figures.")
    parser.add_argument("--dataDir", type=Path, default=defaultBaseDir / "data", help="Directory with Wave 2 CSVs.")
    parser.add_argument("--outDir", type=Path, default=defaultBaseDir, help="Output directory for plots/ and summary JSON.")
    args = parser.parse_args()

    plotDir = args.outDir / "plots"
    plotDir.mkdir(parents=True, exist_ok=True)
    report = {}
    plotC4(report, args.dataDir, plotDir)
    plotC5(report, args.dataDir, plotDir)
    plotC6(report, args.dataDir, plotDir)
    outJson = args.outDir / "wave2_summary_report.json"
    with open(outJson, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
    print(f"Saved Wave 2 plots -> {plotDir}")
    print(f"Saved Wave 2 summary -> {outJson}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
