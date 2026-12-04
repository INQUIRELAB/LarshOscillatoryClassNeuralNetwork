#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Merge 4x4 Larsh Neuron array Spectre slices, export 4D cube + stats, and plot overview."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

defaultScriptDir = Path(__file__).resolve().parent


def mergeDatasets(rawBase):
    sliceDir = rawBase / "slices"
    vddVals = [round(0.40 + 0.05 * i, 2) for i in range(11)]
    structDfs = []
    for vdd in vddVals:
        tag = f"{vdd:.2f}".replace(".", "p")
        p = sliceDir / f"vdd_{tag}V.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing structured slice: {p}")
        dfSlice = pd.read_csv(p)
        if len(dfSlice) != 676:
            raise ValueError(f"Expected 676 rows in {p}, got {len(dfSlice)}")
        structDfs.append(dfSlice)

    dfStruct = pd.concat(structDfs, ignore_index=True)
    dfStruct.sort_values(["n_in", "vdd_V", "w_L1_mean_V", "w_down_mean_V"], inplace=True)
    dfStruct.reset_index(drop=True, inplace=True)

    structCsv = rawBase / "full_4x4_structured_7436pt.csv"
    dfStruct.to_csv(structCsv, index=False)
    print(f"Merged structured CSV: {len(dfStruct)} rows x {dfStruct.shape[1]} cols -> {structCsv}")

    heteroDfs = []
    for c in range(10):
        p = sliceDir / f"hetero_chunk_{c:02d}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing hetero chunk: {p}")
        dfChunk = pd.read_csv(p)
        if len(dfChunk) != 100:
            raise ValueError(f"Expected 100 rows in {p}, got {len(dfChunk)}")
        heteroDfs.append(dfChunk)

    dfHetero = pd.concat(heteroDfs, ignore_index=True)
    dfHetero.sort_values("sample_id", inplace=True)
    dfHetero.reset_index(drop=True, inplace=True)

    heteroCsv = rawBase / "full_4x4_heterogeneous_1000pt.csv"
    dfHetero.to_csv(heteroCsv, index=False)
    print(f"Merged hetero CSV:     {len(dfHetero)} rows x {dfHetero.shape[1]} cols -> {heteroCsv}")

    # 4D structured cube axes: (n_in=4, vdd=11, w_L1=13, w_down=13)
    nInAxis = np.array([1, 2, 3, 4], dtype=np.int32)
    vddAxis = np.array(vddVals, dtype=np.float64)
    wL1Axis = np.round(np.arange(0.30, 0.901, 0.05), 2)
    wDnAxis = np.round(np.arange(0.30, 0.901, 0.05), 2)

    cubeFields = [
        "prop_depth", "core_depth",
        "e_total_stim_fJ", "e_total_static_fJ",
        "p_total_active_avg_uW", "p_total_standby_nW",
        "eps_array_per_L4_spike_fJ", "eps_array_L4_m2m_fJ",
        "lat_L1_to_L2_ps", "lat_L2_to_L3_ps", "lat_L3_to_L4_ps", "lat_L1_to_L4_ps",
        "freq_ratio_L4_L1", "swing_ratio_L4_L1", "power_balance_err_pct",
    ]
    for layerIdx in range(1, 5):
        cubeFields.extend([
            f"L{layerIdx}_spike_count", f"L{layerIdx}_freq_isi_GHz", f"L{layerIdx}_v_swing_V",
            f"L{layerIdx}_v_peak_V", f"L{layerIdx}_first_lat_ps", f"L{layerIdx}_e_stim_fJ",
            f"L{layerIdx}_eps_layer_fJ", f"L{layerIdx}_p_active_avg_uW", f"L{layerIdx}_p_standby_nW",
            f"L{layerIdx}_active_cores",
        ])

    cubeDict = {
        "n_in_axis": nInAxis,
        "vdd_axis": vddAxis,
        "w_L1_axis": wL1Axis,
        "w_down_axis": wDnAxis,
    }
    shape = (4, 11, 13, 13)
    for col in cubeFields:
        cubeDict[col] = dfStruct[col].to_numpy(dtype=np.float64).reshape(shape)

    cubeNpz = rawBase / "full_4x4_structured_cube.npz"
    np.savez_compressed(cubeNpz, **cubeDict)
    print(f"Saved 4D structured cube {shape} ({len(cubeFields)} fields) -> {cubeNpz}")

    return dfStruct, dfHetero, cubeDict


def computeSummaryStats(dfStruct, dfHetero, outBase):
    stats = {
        "structured_points": int(len(dfStruct)),
        "heterogeneous_points": int(len(dfHetero)),
        "total_points": int(len(dfStruct) + len(dfHetero)),
        "columns": int(dfStruct.shape[1]),
        "max_power_balance_err_pct_struct": float(dfStruct["power_balance_err_pct"].max()),
        "max_power_balance_err_pct_hetero": float(dfHetero["power_balance_err_pct"].max()),
        "structured_by_n_in": {},
        "hetero_by_n_in": {},
    }
    for nIn in [1, 2, 3, 4]:
        sub = dfStruct[dfStruct["n_in"] == nIn]
        act4 = sub[sub["prop_depth"] == 4]
        stats["structured_by_n_in"][str(nIn)] = {
            "total": int(len(sub)),
            "reach_L1_pct": round(float((sub["prop_depth"] >= 1).mean() * 100.0), 2),
            "reach_L2_pct": round(float((sub["prop_depth"] >= 2).mean() * 100.0), 2),
            "reach_L3_pct": round(float((sub["prop_depth"] >= 3).mean() * 100.0), 2),
            "reach_L4_pct": round(float((sub["prop_depth"] == 4).mean() * 100.0), 2),
            "max_L4_freq_GHz": round(float(act4["L4_freq_isi_GHz"].max()), 3) if len(act4) else 0.0,
            "med_L4_freq_GHz": round(float(act4["L4_freq_isi_GHz"].median()), 3) if len(act4) else 0.0,
            "min_eps_array_L4_fJ": round(float(act4["eps_array_per_L4_spike_fJ"].min()), 3) if len(act4) else 0.0,
            "med_lat_L1_L4_ps": round(float(act4["lat_L1_to_L4_ps"].median()), 2) if len(act4) else 0.0,
        }
        subH = dfHetero[dfHetero["n_in"] == nIn]
        act4H = subH[subH["prop_depth"] == 4]
        stats["hetero_by_n_in"][str(nIn)] = {
            "total": int(len(subH)),
            "reach_L4_pct": round(float((subH["prop_depth"] == 4).mean() * 100.0), 2),
            "max_L4_freq_GHz": round(float(act4H["L4_freq_isi_GHz"].max()), 3) if len(act4H) else 0.0,
            "med_L4_freq_GHz": round(float(act4H["L4_freq_isi_GHz"].median()), 3) if len(act4H) else 0.0,
        }

    outJson = outBase / "array4x4SummaryStats.json"
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved summary stats -> {outJson}")
    return stats


def makeFig1DepthAndFreq(cube, plotDir):
    w1 = cube["w_L1_axis"]
    wd = cube["w_down_axis"]
    vddAxis = cube["vdd_axis"]
    idx090 = int(np.argmin(np.abs(vddAxis - 0.90)))
    idx065 = int(np.argmin(np.abs(vddAxis - 0.65)))

    depth090 = cube["prop_depth"][:, idx090, :, :]
    depth065 = cube["prop_depth"][:, idx065, :, :]
    freq4090 = cube["L4_freq_isi_GHz"][:, idx090, :, :]

    cmapDepth = ListedColormap(["#1b263b", "#415a77", "#2a9d8f", "#e9c46a", "#e76f51"])
    normDepth = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmapDepth.N)

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), constrained_layout=True)
    extent = [wd[0] - 0.025, wd[-1] + 0.025, w1[0] - 0.025, w1[-1] + 0.025]
    vmaxF = max(1.0, float(np.nanmax(freq4090)))

    im0 = None
    im1 = None
    for col in range(4):
        nIn = col + 1
        axTop = axes[0, col]
        im0 = axTop.imshow(
            depth090[col],
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmapDepth,
            norm=normDepth,
        )
        if np.any(depth065[col] == 4) and np.any(depth065[col] < 4):
            axTop.contour(
                wd,
                w1,
                (depth065[col] == 4).astype(float),
                levels=[0.5],
                colors=["white"],
                linewidths=1.6,
                linestyles=["--"],
            )
        axTop.set_title(f"n_in = {nIn} active L1 inputs\n(Prop. Depth @ 0.90 V)", fontsize=10.5, fontweight="bold")
        axTop.set_xlabel("Downstream Weight w_down (V)")
        if col == 0:
            axTop.set_ylabel("Layer-1 Weight w_L1 (V)")

        axBot = axes[1, col]
        fMasked = np.where(depth090[col] == 4, freq4090[col], np.nan)
        cmapF = plt.cm.inferno.copy()
        cmapF.set_bad("#1a1a24")
        im1 = axBot.imshow(
            fMasked,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmapF,
            vmin=0.0,
            vmax=vmaxF,
        )
        axBot.set_title(f"L4 Output Freq (GHz) | n_in = {nIn}", fontsize=10.5)
        axBot.set_xlabel("Downstream Weight w_down (V)")
        if col == 0:
            axBot.set_ylabel("Layer-1 Weight w_L1 (V)")

    cb0 = fig.colorbar(im0, ax=axes[0, :], ticks=[0, 1, 2, 3, 4], pad=0.015, shrink=0.92)
    cb0.set_label("Prop. Depth (white dash = L4 @ 0.65 V)", fontsize=9.5)
    cb1 = fig.colorbar(im1, ax=axes[1, :], pad=0.015, shrink=0.92)
    cb1.set_label("Layer-4 Bus Output Frequency (GHz)")

    fig.suptitle(
        "4x4 Larsh Neuron Array (16 Neurons, Shared-Bus Wire-OR): Propagation Depth & Layer-4 Frequency @ VDD = 0.90 V",
        fontsize=12.5,
        fontweight="bold",
    )
    outPath = plotDir / "fig1_4x4_propagation_depth_and_L4_freq.png"
    fig.savefig(outPath, dpi=220)
    plt.close(fig)
    print(f"Saved {outPath}")


def makeFig2VddAndContention(dfStruct, cube, plotDir):
    vddAxis = cube["vdd_axis"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)
    colors = {1: "#6c757d", 2: "#2a9d8f", 3: "#e9c46a", 4: "#e76f51"}

    ax = axes[0, 0]
    for idx, nIn in enumerate([1, 2, 3, 4]):
        fracL4 = (cube["prop_depth"][idx] == 4).mean(axis=(1, 2)) * 100.0
        ax.plot(vddAxis, fracL4, "-o", lw=2.2, ms=5.5, color=colors[nIn], label=f"n_in = {nIn}")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Weight Space Reaching Layer 4 (%)")
    ax.set_title("A. Full 4-Layer Propagation Yield vs VDD", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    ax.set_ylim(-3, 105)

    ax = axes[0, 1]
    idx090 = int(np.argmin(np.abs(vddAxis - 0.90)))
    idxW90 = int(np.argmin(np.abs(cube["w_L1_axis"] - 0.90)))
    idxW60 = int(np.argmin(np.abs(cube["w_L1_axis"] - 0.60)))
    layers = [1, 2, 3, 4]
    for idx, nIn in enumerate([1, 2, 3, 4]):
        sw90 = [cube[f"L{layerIdx}_v_swing_V"][idx, idx090, idxW90, idxW90] for layerIdx in layers]
        sw60 = [cube[f"L{layerIdx}_v_swing_V"][idx, idx090, idxW60, idxW60] for layerIdx in layers]
        ax.plot(layers, sw90, "-o", lw=2.2, color=colors[nIn], label=f"n_in={nIn} (w=0.90V)")
        ax.plot(layers, sw60, "--s", lw=1.3, alpha=0.65, color=colors[nIn], label=f"n_in={nIn} (w=0.60V)")
    ax.set_xticks(layers)
    ax.set_xticklabels(["bus_1 (L1)", "bus_2 (L2)", "bus_3 (L3)", "bus_4 (L4)"])
    ax.set_ylabel("Shared-Bus Voltage Swing (V)")
    ax.set_title("B. Bus Contention vs Regeneration Across Layers (0.90 V)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8.0, frameon=True)

    ax = axes[1, 0]
    for idx, nIn in enumerate([1, 2, 3, 4]):
        fMax = []
        fMed = []
        for vi in range(len(vddAxis)):
            mask = cube["prop_depth"][idx, vi] == 4
            vals = cube["L4_freq_isi_GHz"][idx, vi][mask]
            fMax.append(float(np.max(vals)) if vals.size else np.nan)
            fMed.append(float(np.median(vals)) if vals.size else np.nan)
        ax.plot(vddAxis, fMax, "-o", lw=2.2, color=colors[nIn], label=f"n_in={nIn} max")
        ax.plot(vddAxis, fMed, "--^", lw=1.5, alpha=0.75, color=colors[nIn], label=f"n_in={nIn} median")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Layer-4 Output Frequency (GHz)")
    ax.set_title("C. Layer-4 Frequency Scaling vs VDD (Active prop_depth=4)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8.2, frameon=True)

    ax = axes[1, 1]
    for nIn in [2, 3, 4]:
        sub = dfStruct[
            (dfStruct["n_in"] == nIn)
            & (dfStruct["prop_depth"] == 4)
            & (dfStruct["lat_L1_to_L4_ps"] > 0)
        ]
        meds, q25s, q75s, xs = [], [], [], []
        for vdd in vddAxis:
            sv = sub[np.isclose(sub["vdd_V"], vdd)]["lat_L1_to_L4_ps"]
            if len(sv) >= 3:
                xs.append(vdd)
                meds.append(float(sv.median()))
                q25s.append(float(sv.quantile(0.25)))
                q75s.append(float(sv.quantile(0.75)))
        if xs:
            ax.plot(xs, meds, "-o", lw=2.2, color=colors[nIn], label=f"n_in={nIn} median")
            ax.fill_between(xs, q25s, q75s, color=colors[nIn], alpha=0.16)
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("L1-to-L4 First-Spike Delay (ps)")
    ax.set_title("D. End-to-End L1 -> L4 Propagation Latency vs VDD", fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=True)

    fig.suptitle(
        "4x4 Larsh Neuron Array: Voltage Scaling, Bus Contention, and End-to-End Latency (7,436 Structured Points)",
        fontsize=12.5,
        fontweight="bold",
    )
    outPath = plotDir / "fig2_4x4_vdd_scaling_and_bus_contention.png"
    fig.savefig(outPath, dpi=220)
    plt.close(fig)
    print(f"Saved {outPath}")


def makeFig3EnergyAndPareto(dfStruct, cube, plotDir):
    vddAxis = cube["vdd_axis"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    ax = axes[0, 0]
    idxW75 = int(np.argmin(np.abs(cube["w_L1_axis"] - 0.75)))
    layerColors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    bottom = np.zeros_like(vddAxis)
    for layerIdx in range(1, 5):
        el = cube[f"L{layerIdx}_e_stim_fJ"][3, :, idxW75, idxW75]
        ax.bar(vddAxis, el, width=0.036, bottom=bottom, color=layerColors[layerIdx - 1], label=f"Layer {layerIdx}")
        bottom += el
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("10 ns Active Window Energy (fJ)")
    ax.set_title("A. Per-Layer Active Energy Breakdown (n_in=4, w=0.75 V)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[0, 1]
    act = dfStruct[
        (dfStruct["prop_depth"] == 4)
        & (dfStruct["eps_array_per_L4_spike_fJ"] > 0)
        & (dfStruct["L4_freq_isi_GHz"] > 0)
    ]
    sc = ax.scatter(
        act["L4_freq_isi_GHz"],
        act["eps_array_per_L4_spike_fJ"],
        c=act["vdd_V"],
        cmap="viridis",
        s=12,
        alpha=0.55,
        edgecolors="none",
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("VDD (V)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Layer-4 Output Frequency (GHz)")
    ax.set_ylabel("Total 16-Neuron Array Energy / L4 Spike (fJ)")
    ax.set_title("B. 4x4 Array Energy-Frequency Tradeoff (prop_depth=4)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 0]
    sbMed = [float(dfStruct[np.isclose(dfStruct["vdd_V"], v)]["p_total_standby_nW"].median()) for v in vddAxis]
    sbP90 = [float(dfStruct[np.isclose(dfStruct["vdd_V"], v)]["p_total_standby_nW"].quantile(0.90)) for v in vddAxis]
    sbP10 = [float(dfStruct[np.isclose(dfStruct["vdd_V"], v)]["p_total_standby_nW"].quantile(0.10)) for v in vddAxis]
    ax.plot(vddAxis, sbMed, "-o", lw=2.2, color="#264653", label="16-neuron standby median")
    ax.fill_between(vddAxis, sbP10, sbP90, color="#264653", alpha=0.18, label="10th-90th percentile")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Total 16-Neuron Standby Power (nW)")
    ax.set_title("C. Total Array Standby Power vs VDD (16-20 ns)", fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[1, 1]
    sub4 = dfStruct[(dfStruct["n_in"] == 4) & (dfStruct["prop_depth"] == 4)]
    for layerIdx in range(1, 5):
        xs, meds = [], []
        for vdd in vddAxis:
            colName = f"L{layerIdx}_eps_layer_fJ"
            sv = sub4[np.isclose(sub4["vdd_V"], vdd) & (sub4[colName] > 0)][colName]
            if len(sv) >= 3:
                xs.append(vdd)
                meds.append(float(sv.median()))
        if xs:
            ax.plot(xs, meds, "-o", lw=2.2, color=layerColors[layerIdx - 1], label=f"Layer {layerIdx} (4 neurons)")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Median Layer Energy per Layer Spike (fJ)")
    ax.set_title("D. Per-Layer Min-to-Min EPS Across VDD (n_in=4)", fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=True)

    fig.suptitle(
        "4x4 Larsh Neuron Array: Per-Layer Energy Decomposition, Pareto Scaling, and Standby Floor",
        fontsize=12.5,
        fontweight="bold",
    )
    outPath = plotDir / "fig3_4x4_layer_energy_and_pareto.png"
    fig.savefig(outPath, dpi=220)
    plt.close(fig)
    print(f"Saved {outPath}")


def makeFig4Heterogeneous(dfHetero, plotDir):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    ax = axes[0, 0]
    nIns = [1, 2, 3, 4]
    depthColors = ["#1b263b", "#415a77", "#2a9d8f", "#e9c46a", "#e76f51"]
    bottom = np.zeros(4)
    for d in range(5):
        pcts = [float((dfHetero[dfHetero["n_in"] == n]["prop_depth"] == d).mean() * 100.0) for n in nIns]
        ax.bar(nIns, pcts, bottom=bottom, width=0.58, color=depthColors[d], label=f"Depth {d}")
        bottom += np.array(pcts)
    ax.set_xticks(nIns)
    ax.set_xlabel("Number of Active Layer-1 Inputs (n_in)")
    ax.set_ylabel("Share of Random-Weight Networks (%)")
    ax.set_title("A. Propagation Depth in 1,000 Random-Weight Arrays", fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5, frameon=True, loc="upper center")
    ax.set_ylim(0, 124)

    ax = axes[0, 1]
    wCols = [f"w_L{layerIdx}_{i}_V" for layerIdx in range(1, 5) for i in range(4)]
    wMeanAll = dfHetero[wCols].mean(axis=1)
    actH = dfHetero[dfHetero["prop_depth"] == 4].copy()
    actH["w_mean_all"] = wMeanAll[dfHetero["prop_depth"] == 4]
    sc = ax.scatter(
        actH["w_mean_all"],
        actH["L4_freq_isi_GHz"],
        c=actH["vdd_V"],
        cmap="viridis",
        s=24,
        alpha=0.8,
        edgecolors="k",
        linewidths=0.25,
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("VDD (V)")
    ax.set_xlabel("Mean of 16 Random eDRAM Weights (V)")
    ax.set_ylabel("Layer-4 Output Frequency (GHz)")
    ax.set_title("B. Heterogeneous L4 Frequency vs Mean Weight & VDD", fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    layerColors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    for layerIdx in range(1, 5):
        means = []
        for ac in range(5):
            sub = dfHetero[dfHetero[f"L{layerIdx}_active_cores"] == ac]
            means.append(float(sub[f"L{layerIdx}_v_swing_V"].mean()) if len(sub) else np.nan)
        ax.plot(range(5), means, "-o", lw=2.2, color=layerColors[layerIdx - 1], label=f"Layer {layerIdx} (bus_{layerIdx})")
    ax.set_xticks(range(5))
    ax.set_xlabel("Number of Actively Oscillating Internal Ring Cores in Layer")
    ax.set_ylabel("Mean Layer Shared-Bus Swing (V)")
    ax.set_title("C. Internal Core Activity vs Shared-Bus Contention", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    ax = axes[1, 1]
    nColors = {1: "#6c757d", 2: "#2a9d8f", 3: "#e9c46a", 4: "#e76f51"}
    for nIn in [1, 2, 3, 4]:
        sub = dfHetero[(dfHetero["n_in"] == nIn) & (dfHetero["L4_spike_count"] > 0)]
        if len(sub):
            ax.scatter(
                sub["L4_spike_count"],
                sub["e_total_stim_fJ"],
                s=22,
                alpha=0.75,
                color=nColors[nIn],
                label=f"n_in = {nIn} (N={len(sub)})",
            )
    ax.set_xlabel("Layer-4 Output Spike Count (in 10 ns window)")
    ax.set_ylabel("Total 16-Neuron Active Energy (fJ)")
    ax.set_title("D. Heterogeneous Array Energy vs L4 Spike Output", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    fig.suptitle(
        "4x4 Larsh Neuron Array: 1,000 Latin-Hypercube Heterogeneous Random-Weight Networks",
        fontsize=12.5,
        fontweight="bold",
    )
    outPath = plotDir / "fig4_4x4_heterogeneous_1000pt_analysis.png"
    fig.savefig(outPath, dpi=220)
    plt.close(fig)
    print(f"Saved {outPath}")


def main():
    parser = argparse.ArgumentParser(description="Merge 4x4 array Spectre slices and plot overview figures.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory containing slices/ (default: script directory).",
    )
    parser.add_argument(
        "--outDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory for summary JSON and plots/ output (default: script directory).",
    )
    args = parser.parse_args()

    plotDir = args.outDir / "plots"
    plotDir.mkdir(parents=True, exist_ok=True)

    dfStruct, dfHetero, cube = mergeDatasets(args.dataDir)
    stats = computeSummaryStats(dfStruct, dfHetero, args.outDir)
    makeFig1DepthAndFreq(cube, plotDir)
    makeFig2VddAndContention(dfStruct, cube, plotDir)
    makeFig3EnergyAndPareto(dfStruct, cube, plotDir)
    makeFig4Heterogeneous(dfHetero, plotDir)
    print("\nSummary Highlights:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
