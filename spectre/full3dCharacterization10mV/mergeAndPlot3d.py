# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Merge 61 VDD slices (226,981 points) into a CSV + NPZ cube and generate overview plots."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

defaultScriptDir = Path(__file__).resolve().parent


def mergeSlices(sliceDir, mergedCsv):
    sliceFiles = sorted(sliceDir.glob("vdd_*.csv"))
    if not sliceFiles:
        raise FileNotFoundError(f"No slice CSVs found in {sliceDir}")

    header = None
    totalRows = 0
    with open(mergedCsv, "w", newline="", encoding="utf-8") as fout:
        for idx, sf in enumerate(sliceFiles):
            with open(sf, "r", encoding="utf-8") as fin:
                lines = fin.readlines()
            if not lines:
                continue
            if idx == 0:
                header = lines[0].strip().split(",")
                fout.write(lines[0])
            fout.writelines(lines[1:])
            totalRows += len(lines) - 1

    print(f"Merged {len(sliceFiles)} slices ({totalRows} rows) -> {mergedCsv}")
    return header, totalRows


def loadCube(header, mergedCsv, mergedNpz):
    data = np.loadtxt(mergedCsv, delimiter=",", skiprows=1)
    col = {name: i for i, name in enumerate(header)}

    vdds = np.unique(np.round(data[:, col["vdd_V"]], 2))
    vstims = np.unique(np.round(data[:, col["v_stim_V"]], 2))
    vdrms = np.unique(np.round(data[:, col["v_dram_bl_V"]], 2))
    shape = (len(vdds), len(vstims), len(vdrms))

    cubes = {}
    for name in [
        "v_cap_hold_V",
        "v_cap_stim_pp_mV",
        "v_cap_droop_mV",
        "spike_count",
        "freq_isi_GHz",
        "isi_std_ps",
        "first_spike_latency_ps",
        "duty_cycle_pct",
        "v_out_peak_V",
        "v_out_trough_V",
        "v_out_swing_V",
        "slew_rise_V_per_ns",
        "eps_fJ",
        "e_stim_total_fJ",
        "e_static_fJ",
        "p_active_avg_uW",
        "p_standby_avg_nW",
        "spiking_eff_pct",
    ]:
        cubes[name] = data[:, col[name]].reshape(shape)

    np.savez_compressed(mergedNpz, vdds=vdds, vstims=vstims, vdrms=vdrms, **cubes)
    print(f"Saved compressed 3D cube {shape} -> {mergedNpz}")
    return vdds, vstims, vdrms, cubes


def plotGeneralizedFigures(vdds, vstims, vdrms, cubes, plotsDir):
    plotsDir.mkdir(parents=True, exist_ok=True)
    freq = cubes["freq_isi_GHz"]
    eps = cubes["eps_fJ"]
    pStby = cubes["p_standby_avg_nW"]
    eff = cubes["spiking_eff_pct"]
    ripple = cubes["v_cap_stim_pp_mV"]

    targetVdds = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharex=True, sharey=True)
    axes = axes.ravel()
    fig.suptitle(
        "Full 3D Characterization (226,981 pts, 10 mV Grid): Spiking Frequency Slices Across VDD",
        fontsize=13,
        fontweight="bold",
    )
    vmax = float(np.max(freq))
    im = None
    for ax, tv in zip(axes, targetVdds):
        iv = int(np.argmin(np.abs(vdds - tv)))
        im = ax.imshow(
            freq[iv].T,
            origin="lower",
            extent=[vstims[0], vstims[-1], vdrms[0], vdrms[-1]],
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
        )
        ax.set_title(f"VDD = {vdds[iv]:.2f} V (Max = {np.max(freq[iv]):.1f} GHz)", fontsize=10.5)
        ax.grid(True, alpha=0.2, color="white")
    for ax in axes[3:]:
        ax.set_xlabel("Stimulus Voltage V_stim (V)")
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("eDRAM Weight Voltage v_dram (V)")
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Spiking Frequency (GHz)")
    fig.savefig(plotsDir / "fig1_3d_freq_slices_across_vdd.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharex=True, sharey=True)
    axes = axes.ravel()
    fig.suptitle(
        "Full 3D Characterization (226,981 pts): Min-to-Min Energy/Spike (fJ) Slices Across VDD",
        fontsize=13,
        fontweight="bold",
    )
    epsMasked = np.where(freq > 0, eps, np.nan)
    eMin = float(np.nanpercentile(epsMasked, 2)) if np.any(np.isfinite(epsMasked)) else 0.0
    eMax = float(np.nanpercentile(epsMasked, 99)) if np.any(np.isfinite(epsMasked)) else 1.0
    for ax, tv in zip(axes, targetVdds):
        iv = int(np.argmin(np.abs(vdds - tv)))
        im = ax.imshow(
            epsMasked[iv].T,
            origin="lower",
            extent=[vstims[0], vstims[-1], vdrms[0], vdrms[-1]],
            aspect="auto",
            cmap="magma_r",
            vmin=eMin,
            vmax=eMax,
        )
        valid = epsMasked[iv][np.isfinite(epsMasked[iv])]
        medE = float(np.median(valid)) if valid.size > 0 else 0.0
        ax.set_title(f"VDD = {vdds[iv]:.2f} V (Median EPS = {medE:.3f} fJ)", fontsize=10.5)
        ax.grid(True, alpha=0.2)
    for ax in axes[3:]:
        ax.set_xlabel("Stimulus Voltage V_stim (V)")
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("eDRAM Weight Voltage v_dram (V)")
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Energy per Spike EPS (fJ)")
    fig.savefig(plotsDir / "fig2_3d_eps_slices_across_vdd.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.suptitle(
        "Global Single-Neuron Scaling Laws Across 226,981 Operating Points (VDD, V_stim, V_dram in 0.30-0.90 V)",
        fontsize=12.5,
        fontweight="bold",
    )

    maxFreqVdd = np.max(freq, axis=(1, 2))
    medEpsVdd = np.array(
        [np.nanmedian(epsMasked[i]) if np.any(np.isfinite(epsMasked[i])) else np.nan for i in range(len(vdds))]
    )
    minEpsVdd = np.array(
        [np.nanmin(epsMasked[i]) if np.any(np.isfinite(epsMasked[i])) else np.nan for i in range(len(vdds))]
    )
    activeFracVdd = np.mean(freq > 0, axis=(1, 2)) * 100.0
    medStbyVdd = np.median(pStby, axis=(1, 2))
    maxEffVdd = np.max(eff, axis=(1, 2))

    ax = axes[0, 0]
    ax.plot(vdds, maxFreqVdd, "-", color="#1f77b4", lw=2.2, label="Max Frequency (GHz)")
    axR = ax.twinx()
    axR.plot(vdds, activeFracVdd, "--", color="#2ca02c", lw=1.8, label="Active Plane Fraction (%)")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Max Spiking Frequency (GHz)", color="#1f77b4")
    axR.set_ylabel("Active (V_stim, V_dram) Area (%)", color="#2ca02c")
    ax.set_title("Peak Speed & Active Operating Envelope vs VDD")
    ax.grid(True, alpha=0.3)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = axR.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    ax = axes[0, 1]
    ax.plot(vdds, medEpsVdd, "-", color="#d62728", lw=2.2, label="Median EPS (fJ)")
    ax.plot(vdds, minEpsVdd, "--", color="#ff7f0e", lw=1.8, label="Min EPS (fJ)")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Energy per Spike EPS (fJ)")
    ax.set_title("Energy per Spike Scaling vs VDD")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    act = freq > 0
    vddGrid = np.broadcast_to(vdds[:, None, None], freq.shape)
    fFlat = freq[act]
    eFlat = eps[act]
    vFlat = vddGrid[act]
    # Cap scatter density at ~25k points to keep figure files manageable
    step = max(1, len(fFlat) // 25000)
    sc = ax.scatter(fFlat[::step], eFlat[::step], c=vFlat[::step], cmap="viridis", s=4, alpha=0.45)
    cbar2 = fig.colorbar(sc, ax=ax)
    cbar2.set_label("VDD (V)")
    ax.set_xlabel("Spiking Frequency (GHz)")
    ax.set_ylabel("Energy per Spike EPS (fJ)")
    ax.set_title("Global Speed-Energy Tradeoff Cloud (Colored by VDD)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(vdds, maxEffVdd, "-", color="#9467bd", lw=2.2, label="Peak Spiking Efficiency (%)")
    axR2 = ax.twinx()
    axR2.plot(vdds, medStbyVdd, "--", color="#8c564b", lw=1.8, label="Median Standby Power (nW)")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("Peak Spiking Efficiency (%)", color="#9467bd")
    axR2.set_ylabel("Median Standby Power (nW)", color="#8c564b")
    ax.set_title("Spiking Efficiency & Quiescent Standby Power vs VDD")
    ax.grid(True, alpha=0.3)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = axR2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plotsDir / "fig3_global_vdd_scaling_and_pareto.png", dpi=220)
    plt.close(fig)

    print(f"Active points: {int(np.sum(act))} / {freq.size} ({100.0 * np.mean(act):.1f}%)")
    print(f"Global Max Freq: {np.max(freq):.2f} GHz")
    print(f"Global Min EPS (active): {np.min(eps[act]):.4f} fJ | Median EPS: {np.median(eps[act]):.4f} fJ")
    print(f"Global Max Spiking Eff: {np.max(eff[act]):.2f}% | Max Cap Ripple: {np.max(ripple):.2f} mV")
    print(f"Saved generalized 3D figures to {plotsDir}")


def main():
    parser = argparse.ArgumentParser(description="Merge 61 VDD slices and plot 3D characterization.")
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
        help="Directory for plots/ output (default: script directory).",
    )
    args = parser.parse_args()

    sliceDir = args.dataDir / "slices"
    mergedCsv = args.dataDir / "full_3d_226981pt_summary.csv"
    mergedNpz = args.dataDir / "full_3d_226981pt_cube.npz"
    plotsDir = args.outDir / "plots"

    header, _ = mergeSlices(sliceDir, mergedCsv)
    vdds, vstims, vdrms, cubes = loadCube(header, mergedCsv, mergedNpz)
    plotGeneralizedFigures(vdds, vstims, vdrms, cubes, plotsDir)


if __name__ == "__main__":
    main()
