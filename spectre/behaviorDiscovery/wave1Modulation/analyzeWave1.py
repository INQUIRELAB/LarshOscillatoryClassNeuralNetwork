#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Wave 1 analysis and plot suite (C1 AM, C2 FM, C3 PM / PRC / SHIL)."""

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


def _extractInstantaneousFreqNp(tSec: np.ndarray, v: np.ndarray, minSw: float = 0.05):
    """Vectorized midpoint rising-edge instantaneous frequency for waveform plotting."""
    vHi, vLo = float(np.max(v)), float(np.min(v))
    if vHi - vLo < minSw:
        return np.array([]), np.array([])
    mid = 0.5 * (vHi + vLo)
    idx = np.where((v[:-1] < mid) & (v[1:] >= mid))[0]
    if len(idx) < 3:
        return np.array([]), np.array([])
    frac = (mid - v[idx]) / np.maximum(v[idx + 1] - v[idx], 1e-12)
    tCross = tSec[idx] + frac * (tSec[idx + 1] - tSec[idx])
    dt = np.diff(tCross)
    valid = dt > 2e-12
    tMid = 0.5 * (tCross[:-1][valid] + tCross[1:][valid])
    fGhz = 1.0 / (dt[valid] * 1e9)
    return tMid, fGhz


def plotC1Am(dfC1: pd.DataFrame, report: dict, wfDir: Path, plotDir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    mechs = ["C1a_stim_knee", "C1b_vbias", "C1c_vdd", "C1d_bus_shunt"]
    labels = {
        "C1a_stim_knee": "C1a: Stim Knee (1T)",
        "C1b_vbias": "C1b: Output Vbias (1T)",
        "C1c_vdd": "C1c: Supply VDD (1T)",
        "C1d_bus_shunt": "C1d: Shared-Bus Shunt (1+3)",
    }
    colors = {
        "C1a_stim_knee": "#d62728",
        "C1b_vbias": "#1f77b4",
        "C1c_vdd": "#ff7f0e",
        "C1d_bus_shunt": "#2ca02c",
    }

    ax = axes[0, 0]
    sub90 = dfC1[(np.isclose(dfC1["vdd_V"], 0.90)) & (np.isclose(dfC1["f_m_GHz"], 1.0))]
    c1Summary = {}
    for m in mechs:
        dm = sub90[sub90["mech"] == m].sort_values("amp_m_V")
        if dm.empty:
            continue
        ax.plot(dm["m_am_index"] * 100.0, dm["parasitic_fm_pct"], "-o", lw=2, color=colors[m], label=labels[m])
        bestIdx = dm["m_am_index"].idxmax()
        r = dm.loc[bestIdx]
        c1Summary[m] = {
            "max_m_am_pct": round(float(r["m_am_index"] * 100.0), 2),
            "parasitic_fm_at_max_pct": round(float(r["parasitic_fm_pct"]), 3),
            "am_r2_at_max": round(float(r["am_r2"]), 4),
            "f_carrier_GHz": round(float(r["f_carrier_GHz"]), 2),
            "sideband_dBc": round(float(r["sideband_ratio_dBc"]), 2),
        }
    ax.axhline(2.0, color="gray", ls="--", lw=1, label="Pure-AM threshold (<2% parFM)")
    ax.set_xlabel("AM Modulation Index m_AM (%)")
    ax.set_ylabel("Parasitic FM Cross-Talk Delta_f / f_c (%)")
    ax.set_title("A. AM Depth vs Parasitic FM Purity (VDD=0.90V, f_m=1 GHz)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    subBw = dfC1[np.isclose(dfC1["vdd_V"], 0.90)]
    for m in mechs:
        dm = subBw[subBw["mech"] == m]
        if dm.empty:
            continue
        # Select second-highest modulation depth to avoid envelope clipping
        ampsU = sorted(dm["amp_m_V"].unique())
        aSel = ampsU[-2] if len(ampsU) >= 2 else ampsU[-1]
        dmb = dm[np.isclose(dm["amp_m_V"], aSel)].sort_values("f_m_GHz")
        if dmb.empty or dmb["m_am_index"].iloc[0] <= 1e-6:
            continue
        normDb = 20.0 * np.log10(np.maximum(dmb["m_am_index"].to_numpy(), 1e-9) / dmb["m_am_index"].iloc[0])
        ax.semilogx(dmb["f_m_GHz"], normDb, "-s", lw=2, color=colors[m], label=f"{labels[m]} (A={aSel:.2f}V)")
    ax.axhline(-3.0, color="k", ls=":", lw=1.2, label="-3 dB Bandwidth")
    ax.set_xlabel("Modulation Frequency f_m (GHz)")
    ax.set_ylabel("Normalized AM Gain (dB)")
    ax.set_title("B. Dynamic AM Modulation Bandwidth (VDD=0.90V)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    bestMech = min(
        [m for m in mechs if m in c1Summary and c1Summary[m]["max_m_am_pct"] > 5.0],
        key=lambda m: c1Summary[m]["parasitic_fm_at_max_pct"] / max(c1Summary[m]["max_m_am_pct"], 1.0),
        default="C1d_bus_shunt",
    )
    for vdd, col in ((0.60, "#9467bd"), (0.75, "#1f77b4"), (0.90, "#2ca02c")):
        dv = dfC1[
            (dfC1["mech"] == bestMech)
            & (np.isclose(dfC1["vdd_V"], vdd))
            & (np.isclose(dfC1["f_m_GHz"], 1.0))
        ].sort_values("amp_m_V")
        if not dv.empty:
            ax.plot(
                dv["amp_m_V"],
                dv["m_am_index"] * 100.0,
                "-o",
                lw=2,
                color=col,
                label=f"VDD={vdd:.2f}V (R2={dv['am_r2'].median():.3f}, parFM={dv['parasitic_fm_pct'].median():.2f}%)",
            )
    ax.set_xlabel("Modulation Amplitude A_m (V)")
    ax.set_ylabel("AM Index m_AM (%)")
    ax.set_title(f"C. Purest AM Port Scaling Across VDD: {labels[bestMech]}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    wfFiles = sorted(wfDir.glob(f"wf_{bestMech}*")) if wfDir.is_dir() else []
    if wfFiles:
        wdf = pd.read_csv(wfFiles[-1])
        tNs = (wdf["time_s"].to_numpy() - wdf["time_s"].iloc[0]) * 1e9
        mWin = tNs <= 2.5
        ax.plot(tNs[mWin], wdf["vout_V"].to_numpy()[mWin], lw=0.7, color="#1f77b4", label="v_out(t) carrier")
        ax2 = ax.twinx()
        ax2.plot(tNs[mWin], wdf["vmod_V"].to_numpy()[mWin], lw=2.0, color="#d62728", ls="--", label="v_mod(t) 1 GHz")
        ax2.set_ylabel("Modulating Voltage (V)", color="#d62728")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Output Voltage v_out (V)", color="#1f77b4")
        ax.set_title(f"D. Time-Domain AM Carrier & Envelope ({labels[bestMech]})")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Representative waveform not found", ha="center", va="center")

    fig.suptitle("Wave 1 - Campaign 1: Amplitude Modulation (AM) in 16 nm FinFET Larsh Neuron", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig1_C1_AM_purity_and_bandwidth.png", dpi=180)
    plt.close(fig)
    report["C1_AM"] = {"best_pure_am_mech": bestMech, "vdd0p90_fm1G": c1Summary}


def plotC2Fm(dfC2: pd.DataFrame, report: dict, wfDir: Path, plotDir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    ports = ["C2a_stim", "C2b_bl_transparent", "C2c_cap_direct"]
    labels = {
        "C2a_stim": "C2a: Stim Gate FM (eDRAM Hold)",
        "C2b_bl_transparent": "C2b: Live Bitline FM (WL=1.25V)",
        "C2c_cap_direct": "C2c: Direct Cap Gate Ref",
    }
    colors = {"C2a_stim": "#1f77b4", "C2b_bl_transparent": "#2ca02c", "C2c_cap_direct": "#ff7f0e"}

    ax = axes[0, 0]
    sub = dfC2[
        (np.isclose(dfC2["vdd_V"], 0.90))
        & (np.isclose(dfC2["v_dc_V"], 0.65))
        & (np.isclose(dfC2["f_m_GHz"], 1.0))
    ]
    c2Sum = {}
    for p in ports:
        dp = sub[sub["port"] == p].sort_values("amp_m_V")
        if dp.empty:
            continue
        ax.plot(
            dp["amp_m_V"],
            dp["delta_f_GHz"],
            "-o",
            lw=2,
            color=colors[p],
            label=f"{labels[p]} (K_VCO={dp['k_vco_GHz_per_V'].median():.1f} GHz/V, R2={dp['fm_r2'].median():.4f})",
        )
        rMid = dp.iloc[len(dp) // 2]
        c2Sum[p] = {
            "f_carrier_GHz": round(float(rMid["f_carrier_GHz"]), 2),
            "k_vco_GHz_per_V": round(float(dp["k_vco_GHz_per_V"].median()), 2),
            "max_delta_f_GHz": round(float(dp["delta_f_GHz"].max()), 2),
            "median_fm_r2": round(float(dp["fm_r2"].median()), 4),
            "median_fm_thd_db": round(float(dp["fm_thd_db"].median()), 2),
            "median_parasitic_am_pct": round(float(dp["parasitic_am_pct"].median()), 3),
        }
    ax.set_xlabel("Modulation Amplitude A_m (V)")
    ax.set_ylabel("Peak FM Deviation Delta_f (GHz)")
    ax.set_title("A. FM Deviation & VCO Linearity (VDD=0.90V, V_dc=0.65V, f_m=1 GHz)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    subBw = dfC2[
        (np.isclose(dfC2["vdd_V"], 0.90))
        & (np.isclose(dfC2["v_dc_V"], 0.65))
        & (np.isclose(dfC2["amp_m_V"], 0.10))
    ]
    for p in ports:
        dp = subBw[subBw["port"] == p].sort_values("f_m_GHz")
        if dp.empty or dp["delta_f_GHz"].iloc[0] <= 1e-6:
            continue
        gainDb = 20.0 * np.log10(np.maximum(dp["delta_f_GHz"].to_numpy(), 1e-9) / dp["delta_f_GHz"].iloc[0])
        ax.semilogx(dp["f_m_GHz"], gainDb, "-s", lw=2, color=colors[p], label=labels[p])
    ax.axhline(-3.0, color="k", ls=":", lw=1.2, label="-3 dB FM Bandwidth")
    ax.set_xlabel("Modulation Frequency f_m (GHz)")
    ax.set_ylabel("Normalized FM Sensitivity (dB)")
    ax.set_title("B. Dynamic FM Tracking Bandwidth (A_m=0.10V, VDD=0.90V)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    subP = dfC2[
        (dfC2["port"] == "C2a_stim")
        & (np.isclose(dfC2["f_m_GHz"], 1.0))
        & (np.isclose(dfC2["amp_m_V"], 0.10))
    ]
    for vdd, col in ((0.60, "#9467bd"), (0.75, "#1f77b4"), (0.90, "#2ca02c")):
        dv = subP[np.isclose(subP["vdd_V"], vdd)].sort_values("v_dc_V")
        if not dv.empty:
            ax.plot(
                dv["v_dc_V"],
                dv["parasitic_am_pct"],
                "-o",
                lw=2,
                color=col,
                label=f"VDD={vdd:.2f}V (dF={dv['delta_f_GHz'].mean():.1f} GHz)",
            )
    ax.axhline(2.0, color="gray", ls="--", lw=1, label="Constant-Envelope Target (<2% parAM)")
    ax.set_xlabel("DC Operating Bias V_dc (V)")
    ax.set_ylabel("Parasitic AM Cross-Talk Delta_E / E_dc (%)")
    ax.set_title("C. FM Constant-Envelope Purity vs Bias & Supply (Stim FM)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    for port, col, lbl in (
        ("C2a_stim", "#1f77b4", "Stim Step (0.55->0.85V)"),
        ("C2b_bl_transparent", "#2ca02c", "Transparent BL Step (WL=1.25V)"),
    ):
        fp = wfDir / f"wf_step_{port}.csv"
        if fp.is_file():
            wdf = pd.read_csv(fp)
            tM, fI = _extractInstantaneousFreqNp(wdf["time_s"].to_numpy(), wdf["vout_V"].to_numpy())
            if len(tM):
                ax.plot(tM * 1e9, fI, lw=1.8, color=col, label=lbl)
    ax.axvline(5.0, color="k", ls="--", lw=1, alpha=0.6)
    ax.axvline(7.5, color="k", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Instantaneous Frequency f_inst (GHz)")
    ax.set_title("D. 10 ps Step FM Tracking (Settling Speed Comparison)")
    ax.set_xlim(4.5, 8.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Wave 1 - Campaign 2: Frequency Modulation (FM) in 16 nm FinFET Larsh Neuron", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig2_C2_FM_linearity_and_tracking.png", dpi=180)
    plt.close(fig)
    report["C2_FM"] = c2Sum


def plotC3PrcAndArnold(
    dfPrc: pd.DataFrame,
    dfLock: pd.DataFrame,
    dfBi: pd.DataFrame,
    report: dict,
    dataDir: Path,
    plotDir: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    sub90 = dfPrc[
        (np.isclose(dfPrc["vdd_V"], 0.90))
        & (np.isclose(dfPrc["w_dram_V"], 0.70))
        & (np.isclose(dfPrc["width_ps"], 5.0))
    ]
    prcMatchPath = dataDir / "c3a_outcap_prc_matched.csv"
    dfOutcap = pd.read_csv(prcMatchPath) if prcMatchPath.is_file() else None

    prcSum = {}
    for ax, port, title in zip(
        axes,
        ("stim", "vdd", "out_cap"),
        (
            "A. PRC via Stim Gate Pulse (5 ps)",
            "B. PRC via Supply VDD Pulse (5 ps)",
            "C. PRC via Matched 0.5 fF Output Kick (5 ps)",
        ),
    ):
        if port == "out_cap" and dfOutcap is not None:
            dp = dfOutcap[dfOutcap["port"] == "out_cap_0.5fF"]
        else:
            dp = sub90[sub90["port"] == port]
        for dv, col in ((-0.25, "#1f77b4"), (-0.10, "#17becf"), (+0.10, "#ff7f0e"), (+0.25, "#d62728")):
            ds = dp[np.isclose(dp["dv_V"], dv)].sort_values("phi_frac")
            if not ds.empty:
                ax.plot(ds["phi_frac"], ds["delta_phi_deg"], "-o", ms=3.5, lw=1.8, color=col, label=f"dV={dv:+.2f}V")
                if abs(dv - 0.25) < 1e-3:
                    dmin, dmax = float(ds["delta_phi_deg"].min()), float(ds["delta_phi_deg"].max())
                    prcType = "Type-II (bipolar)" if (dmin < -1.0 and dmax > 1.0) else "Type-I (monopolar)"
                    prcSum[port] = {"min_deg": round(dmin, 2), "max_deg": round(dmax, 2), "class": prcType}
        ax.axhline(0.0, color="k", lw=0.9, ls="--")
        ax.set_xlabel("Perturbation Phase phi / 2*pi")
        ax.set_ylabel("Asymptotic Phase Shift Delta_phi (deg)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Wave 1 - Campaign 3a: Exact 32-Phase Phase-Response Curves (VDD=0.90V, w=0.70V)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig3_C3a_PRC_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    hrPath = dataDir / "c3b_hires_1to1_and_pm.csv"
    dfHr = pd.read_csv(hrPath) if hrPath.is_file() else None

    ax = axes[0, 0]
    if dfHr is not None and not dfHr[(dfHr["lock_mode"] == "lock_1to1_hr") & (dfHr["inj_port"] == "vdd_s0.90")].empty:
        d1 = dfHr[(dfHr["lock_mode"] == "lock_1to1_hr") & (dfHr["inj_port"] == "vdd_s0.90")]
        pATitle = "A. High-Res 1:1 Arnold Tongue (VDD Rail, 0.4% step, VDD=0.90V)"
        pAYlab = "VDD 1:1 Injection Amplitude (V)"
    else:
        d1 = dfLock[
            (dfLock["lock_mode"] == "lock_1to1")
            & (dfLock["inj_port"] == "stim")
            & (np.isclose(dfLock["vdd_V"], 0.90))
        ]
        pATitle = "A. 1:1 Injection-Locking Arnold Tongue (Stim Port, VDD=0.90V)"
        pAYlab = "Stim Injection Amplitude (V)"
    if not d1.empty:
        piv = d1.pivot_table(index="amp_inj_V", columns="f_inj_ratio", values="plv", aggfunc="mean")
        im = ax.imshow(
            piv.to_numpy(),
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()],
        )
        fig.colorbar(im, ax=ax, label="Phase-Locking Value (PLV)")
    ax.set_xlabel("Injection Ratio f_inj / f_0")
    ax.set_ylabel(pAYlab)
    ax.set_title(pATitle)

    ax = axes[0, 1]
    d2 = dfLock[
        (dfLock["lock_mode"] == "shil_2to1")
        & (dfLock["inj_port"] == "vdd")
        & (np.isclose(dfLock["vdd_V"], 0.90))
    ]
    if not d2.empty:
        piv2 = d2.pivot_table(index="amp_inj_V", columns="f_inj_ratio", values="plv", aggfunc="mean")
        im2 = ax.imshow(
            piv2.to_numpy(),
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            extent=[piv2.columns.min(), piv2.columns.max(), piv2.index.min(), piv2.index.max()],
        )
        fig.colorbar(im2, ax=ax, label="2:1 SHIL PLV")
    ax.set_xlabel("Subharmonic Injection Ratio f_inj / f_0 (near 2.0)")
    ax.set_ylabel("VDD Global-Rail Injection Amplitude (V)")
    ax.set_title("B. 2:1 SHIL Arnold Tongue (VDD Global Rail, VDD=0.90V)")

    ax = axes[1, 0]
    pmSrc = dfHr[dfHr["lock_mode"] == "pm_w_sweep"] if dfHr is not None else dfLock[dfLock["lock_mode"] == "pm_w_sweep"]
    pmSpanDeg = 0.0
    pmDetails = {}
    for (iport, aV), grp in pmSrc.groupby(["inj_port", "amp_inj_V"]):
        gl = grp[grp["is_locked"] == 1].sort_values("w_dram_V")
        if len(gl) >= 3:
            phUnw = np.degrees(np.unwrap(np.radians(gl["phase_mean_deg"].to_numpy())))
            phUnw -= phUnw[len(phUnw) // 2]
            span = float(phUnw.max() - phUnw.min())
            maxFerr = float(gl["lock_err_pct"].max())
            pmSpanDeg = max(pmSpanDeg, span)
            pmDetails[f"{iport}_a{aV:.2f}"] = {
                "n_locked_pts": int(len(gl)),
                "phase_span_deg": round(span, 2),
                "max_freq_err_pct": round(maxFerr, 4),
            }
            ax.plot(gl["w_dram_V"], phUnw, "-o", ms=4, lw=1.8, label=f"{iport} A={aV:.2f}V ({span:.1f} deg, dF<{maxFerr:.2f}%)")
    ax.set_xlabel("eDRAM Weight Voltage w_dram (V)")
    ax.set_ylabel("Locked Carrier Phase Shift (deg)")
    ax.set_title("C. Pure Weight-Controlled Phase Modulation Inside 1:1 Lock")
    ax.grid(True, alpha=0.3)
    if pmDetails:
        ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    for (port, vdd), grp in dfBi.groupby(["inj_port", "vdd_V"]):
        gs = grp.sort_values("amp_inj_V")
        ax.plot(gs["amp_inj_V"], gs["delta_phi_ab_deg"], "-s", lw=2, label=f"{port} @ VDD={vdd:.2f}V")
    ax.axhline(180.0, color="k", ls="--", lw=1.2, label="Ideal 180 deg Ising Bifurcation")
    ax.set_xlabel("2:1 SHIL Injection Amplitude (V)")
    ax.set_ylabel("Steady-State Phase Separation |phi_B - phi_A| (deg)")
    ax.set_title("D. 2:1 SHIL Bistable 0 / pi Spin-State Verification")
    ax.set_ylim(-5, 200)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Wave 1 - Campaign 3b: Arnold Tongues, Pure Weight-to-Phase PM, and 2:1 SHIL Bistability", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig4_C3b_Arnold_tongues_and_SHIL.png", dpi=180)
    plt.close(fig)

    numBiVdd = int(dfBi[(dfBi["inj_port"] == "vdd") & (dfBi["is_bistable_pi"] == 1)].shape[0])
    numBiStim = int(dfBi[(dfBi["inj_port"] == "stim") & (dfBi["is_bistable_pi"] == 1)].shape[0])
    d1Locked = d1[d1["is_locked"] == 1]
    d2Locked = d2[d2["is_locked"] == 1]
    maxLock1 = float(d1Locked["f_inj_ratio"].max() - d1Locked["f_inj_ratio"].min()) * 100.0 if not d1Locked.empty else 0.0
    maxLock2 = float(d2Locked["f_inj_ratio"].max() - d2Locked["f_inj_ratio"].min()) * 100.0 if not d2Locked.empty else 0.0
    report["C3_PM_PRC"] = {
        "prc_0p90V_5ps": prcSum,
        "max_1to1_lock_width_pct": round(maxLock1, 2),
        "max_2to1_shil_width_pct": round(maxLock2, 2),
        "pure_pm_weight_phase_span_deg": round(pmSpanDeg, 2),
        "pure_pm_curves": pmDetails,
        "shil_bistable_points_vdd": numBiVdd,
        "shil_bistable_points_stim": numBiStim,
    }


def plotC3cSwitching(dataDir: Path, wfDir: Path, plotDir: Path):
    metaPath = dataDir / "c3_meta.json"
    suppPath = dataDir / "c3_supp_meta.json"
    fRef = 60.9205
    if suppPath.is_file():
        with open(suppPath, "r", encoding="utf-8") as jf:
            fRef = json.load(jf).get("f0_vdd90_w70_GHz", fRef)
    elif metaPath.is_file():
        with open(metaPath, "r", encoding="utf-8") as jf:
            fRef = json.load(jf).get("c3c", {}).get("pm_1to1_f_inj_GHz", fRef)

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.5))

    p1Clean = wfDir / "wf_c3c_pm_1to1_clean_locked.csv"
    p1 = p1Clean if p1Clean.is_file() else wfDir / "wf_c3c_pm_1to1_weight_keyed.csv"
    if p1.is_file():
        w1 = pd.read_csv(p1)
        tSec, vOut, vCap = w1["time_s"].to_numpy(), w1["vout_V"].to_numpy(), w1["cap_V"].to_numpy()
        mid = 0.5 * (vOut.max() + vOut.min())
        idx = np.where((vOut[:-1] < mid) & (vOut[1:] >= mid))[0]
        frac = (mid - vOut[idx]) / np.maximum(vOut[idx + 1] - vOut[idx], 1e-12)
        tc = tSec[idx] + frac * (tSec[idx + 1] - tSec[idx])
        phiDeg = np.degrees(np.unwrap(np.angle(np.exp(1j * 2.0 * np.pi * (fRef * 1e9) * (tc - 2.5e-9)))))
        phiDeg -= np.median(phiDeg[(tc >= 4.0e-9) & (tc <= 4.9e-9)])
        ax = axes[0]
        ax.plot(tc * 1e9, phiDeg, lw=1.8, color="#1f77b4", label="Locked Carrier Phase (deg)")
        ax2 = ax.twinx()
        ax2.plot(tSec * 1e9, vCap, lw=1.6, ls="--", color="#d62728", label="eDRAM Weight V_cap (V)")
        ax.set_ylabel("Carrier Phase Shift (deg)", color="#1f77b4")
        ax2.set_ylabel("eDRAM Cap Voltage (V)", color="#d62728")
        ax.set_title("A. Dynamic Weight-Keyed Pure Phase Modulation Inside 1:1 Lock (Zero Cycle Slip)")
        ax.grid(True, alpha=0.3)

    p2Clean = wfDir / "wf_c3c_shil_bpsk_clean_toggle.csv"
    p2 = p2Clean if p2Clean.is_file() else wfDir / "wf_c3c_shil_bpsk_flip.csv"
    if p2.is_file():
        w2 = pd.read_csv(p2)
        tSec, vOut = w2["time_s"].to_numpy(), w2["vout_V"].to_numpy()
        mid = 0.5 * (vOut.max() + vOut.min())
        idx = np.where((vOut[:-1] < mid) & (vOut[1:] >= mid))[0]
        frac = (mid - vOut[idx]) / np.maximum(vOut[idx + 1] - vOut[idx], 1e-12)
        tc = tSec[idx] + frac * (tSec[idx + 1] - tSec[idx])
        phiRaw = np.angle(np.exp(1j * 2.0 * np.pi * (fRef * 1e9) * (tc - 2.5e-9)))
        phi0 = np.median(phiRaw[(tc >= 4.5e-9) & (tc <= 6.8e-9)])
        phiRel = np.degrees(np.angle(np.exp(1j * (phiRaw - phi0))))
        ax = axes[1]
        ax.plot(tc * 1e9, phiRel, "o-", ms=2.0, lw=1.2, color="#2ca02c", label="Relative SHIL Spin Phase (deg)")
        ax.axhline(0.0, color="gray", ls="--", lw=1)
        ax.axhline(180.0, color="k", ls=":", lw=1)
        ax.axhline(-180.0, color="k", ls=":", lw=1)
        ax.axvline(7.0, color="#d62728", ls="--", lw=1.2, label="Stim Spin-Flip Pulses (t=7, 11 ns)")
        ax.axvline(11.0, color="#d62728", ls="--", lw=1.2)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("SHIL Spin Phase (deg)")
        ax.set_title("B. Dynamic 2:1 SHIL BPSK Spin Toggling (0 -> 180 -> 0 deg)")
        ax.set_ylim(-195, 195)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Wave 1 - Campaign 3c: Dynamic Phase Keying & Ising Spin Switching", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plotDir / "fig5_C3c_BPSK_and_PM_switching.png", dpi=180)
    plt.close(fig)


def plotWave1Supplement(report: dict, dataDir: Path, plotDir: Path):
    foPath = dataDir / "c1b_fanout_am.csv"
    ocPath = dataDir / "c3a_outcap_prc_matched.csv"
    hrPath = dataDir / "c3b_hires_1to1_and_pm.csv"
    smPath = dataDir / "c3_supp_meta.json"
    if not (foPath.is_file() and ocPath.is_file() and hrPath.is_file() and smPath.is_file()):
        return

    dfFo = pd.read_csv(foPath)
    dfOc = pd.read_csv(ocPath)
    dfHr = pd.read_csv(hrPath)
    with open(smPath, "r", encoding="utf-8") as jf:
        smeta = json.load(jf)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    foSum = {}
    for mech, col in (("C1b_vbias_FO0", "#1f77b4"), ("C1b_vbias_FO1", "#2ca02c"), ("C1b_vbias_FO4", "#d62728")):
        dm = dfFo[dfFo["mech"] == mech].sort_values("amp_m_V")
        if not dm.empty:
            ax.plot(
                dm["amp_m_V"],
                dm["m_am_index"] * 100.0,
                "-o",
                lw=2,
                color=col,
                label=f"{mech} (max={dm['m_am_index'].max() * 100:.1f}%, parFM={dm['parasitic_fm_pct'].max():.2f}%)",
            )
            foSum[mech] = {
                "max_m_am_pct": round(float(dm["m_am_index"].max() * 100.0), 2),
                "max_par_fm_pct": round(float(dm["parasitic_fm_pct"].max()), 3),
                "f_car_GHz": round(float(dm["f_carrier_GHz"].mean()), 2),
            }
    ax.set_xlabel("Vbias Modulation Amplitude A_m (V)")
    ax.set_ylabel("AM Modulation Index m_AM (%)")
    ax.set_title("A. Vbias Pure AM Robustness Under Fan-Out Loading (FO = 0, 1, 4)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ocSum = {}
    for port, ls in (("out_cap_0.5fF", "-"), ("out_cap_2.0fF", "--")):
        for dv, col in ((-0.25, "#1f77b4"), (+0.25, "#d62728")):
            ds = dfOc[(dfOc["port"] == port) & (np.isclose(dfOc["dv_V"], dv))].sort_values("phi_frac")
            if not ds.empty:
                ax.plot(ds["phi_frac"], ds["delta_phi_deg"], ls=ls, lw=2, color=col, label=f"{port} dV={dv:+.2f}V")
                if dv > 0:
                    ocSum[port] = {
                        "min_deg": round(float(ds["delta_phi_deg"].min()), 2),
                        "max_deg": round(float(ds["delta_phi_deg"].max()), 2),
                    }
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.set_xlabel("Perturbation Phase phi / 2*pi")
    ax.set_ylabel("Zero-Centered Phase Shift Delta_phi (deg)")
    ax.set_title("B. Matched-Dummy Capacitive Output Kick Type-II PRC")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    dsHr = dfHr[(dfHr["lock_mode"] == "lock_1to1_hr") & (dfHr["inj_port"] == "stim_s0.65")]
    if not dsHr.empty:
        piv = dsHr.pivot_table(index="amp_inj_V", columns="f_inj_ratio", values="plv", aggfunc="mean")
        im = ax.imshow(
            piv.to_numpy(),
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()],
        )
        fig.colorbar(im, ax=ax, label="PLV")
    ax.set_xlabel("Injection Ratio f_inj / f_0 (f_0 = 49.33 GHz)")
    ax.set_ylabel("Stim Injection Amplitude (V)")
    ax.set_title("C. High-Res 1:1 Arnold Tongue (Active-Slope Stim = 0.65V)")

    ax = axes[1, 1]
    flips = smeta.get("shil_flip_sweep", [])
    if flips:
        ws = [r["width_ps"] for r in flips]
        dphis = [r["delta_phi_deg"] for r in flips]
        ax.plot(ws, dphis, "-o", lw=2, color="#2ca02c")
        ax.axhline(180.0, color="k", ls="--", lw=1.2, label="180 deg Basin Flip")
        ax.axhline(0.0, color="gray", ls=":", lw=1.0, label="0 deg (No Flip)")
    ax.set_xlabel("Stim Negative-Kick Pulse Width (ps, dV = -0.50V)")
    ax.set_ylabel("Final Steady-State Phase Shift (deg)")
    ax.set_title("D. 2:1 SHIL Spin-Flip Switching Threshold vs Pulse Width")
    ax.set_ylim(-10, 195)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Wave 1 Supplement - Fan-Out AM, Type-II Out-Cap PRC, Active-Slope 1:1 Lock & SHIL Threshold",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plotDir / "fig6_Wave1_supp_fanout_and_hires_PM.png", dpi=180)
    plt.close(fig)

    report["Wave1_Supplement"] = {
        "c1b_fanout": foSum,
        "outcap_matched_typeII_prc": ocSum,
        "shil_selected_flip_width_ps": smeta.get("selected_flip_width_ps"),
        "shil_flip_sweep": flips,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Wave 1 AM/FM/PM Spectre outputs and generate figures.")
    parser.add_argument("--dataDir", type=Path, default=defaultBaseDir / "data", help="Directory with Wave 1 CSVs.")
    parser.add_argument("--outDir", type=Path, default=defaultBaseDir, help="Output directory for plots/ and summary JSON.")
    args = parser.parse_args()

    dataDir = args.dataDir
    wfDir = dataDir / "waveforms"
    plotDir = args.outDir / "plots"
    plotDir.mkdir(parents=True, exist_ok=True)
    report = {}

    c1Path = dataDir / "c1_am_dense.csv"
    c2Path = dataDir / "c2_fm_dense.csv"
    prcPath = dataDir / "c3a_prc_dense.csv"
    lockPath = dataDir / "c3b_arnold_and_pm_dense.csv"
    biPath = dataDir / "c3b_shil_bistability.csv"

    if c1Path.is_file():
        plotC1Am(pd.read_csv(c1Path), report, wfDir, plotDir)
    if c2Path.is_file():
        plotC2Fm(pd.read_csv(c2Path), report, wfDir, plotDir)
    if prcPath.is_file() and lockPath.is_file() and biPath.is_file():
        plotC3PrcAndArnold(pd.read_csv(prcPath), pd.read_csv(lockPath), pd.read_csv(biPath), report, dataDir, plotDir)
        plotC3cSwitching(dataDir, wfDir, plotDir)
    plotWave1Supplement(report, dataDir, plotDir)

    outJson = args.outDir / "wave1_summary_report.json"
    with open(outJson, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
    print(f"Saved Wave 1 plots -> {plotDir}")
    print(f"Saved Wave 1 summary -> {outJson}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
