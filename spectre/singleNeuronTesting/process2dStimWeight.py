# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Process the 10x10 2D (vstim_val x v_dram) Spectre sweep into heatmaps and CSV."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

defaultScriptDir = Path(__file__).resolve().parent
if str(defaultScriptDir) not in sys.path:
    sys.path.insert(0, str(defaultScriptDir))
from processDramSweep import parseNutascii


def analyze2dPoint(signals, vdd=0.9, stimStart=5e-9, stimEnd=15e-9):
    t = signals["time"]
    vBl = float(np.median(signals["net5"]))
    vStimSig = signals["net43"]
    vCap = signals["net4"]
    vOut = signals["net26"]
    iVdd = signals["V3:p"]

    stimCore = (t >= 5.5e-9) & (t <= 14.5e-9)
    stimMask = (t >= stimStart) & (t <= stimEnd)
    holdMask = (t >= 3.5e-9) & (t <= 4.9e-9)

    vStim = float(np.median(vStimSig[stimCore])) if np.any(stimCore) else 0.0
    vCapHold = float(np.mean(vCap[holdMask])) if np.any(holdMask) else 0.0
    vCapStimPp = (
        float(np.max(vCap[stimCore]) - np.min(vCap[stimCore]))
        if np.any(stimCore)
        else 0.0
    )

    tStim = t[stimMask]
    vOutStim = vOut[stimMask]
    pVdd = -iVdd[stimMask] * vdd

    vOutCore = vOut[stimCore]
    vPeak = float(np.max(vOutCore)) if len(vOutCore) > 0 else 0.0
    vTrough = float(np.min(vOutCore)) if len(vOutCore) > 0 else 0.0
    vSwing = vPeak - vTrough

    spikeTimes = []
    if vSwing >= 0.15 and vPeak >= 0.20:
        vHi = vTrough + 0.65 * vSwing
        vLo = vTrough + 0.35 * vSwing
        inSpike = False
        for k in range(len(vOutStim)):
            if not inSpike and vOutStim[k] >= vHi:
                inSpike = True
                spikeTimes.append(tStim[k])
            elif inSpike and vOutStim[k] <= vLo:
                inSpike = False

    numSpikes = len(spikeTimes)
    activeDur = stimEnd - stimStart
    freqCount = (numSpikes / activeDur) * 1e-9 if numSpikes > 0 else 0.0
    if numSpikes >= 2:
        freqIsi = (1.0 / float(np.mean(np.diff(spikeTimes)))) * 1e-9
    else:
        freqIsi = freqCount

    eTotalFj = float(np.trapezoid(pVdd, tStim)) * 1e15 if len(tStim) > 1 else 0.0
    ePerSpikeFj = (eTotalFj / numSpikes) if numSpikes > 0 else 0.0

    return {
        "v_stim_V": round(vStim, 2),
        "v_dram_bl_V": round(vBl, 2),
        "v_cap_hold_V": vCapHold,
        "v_cap_stim_pp_mV": vCapStimPp * 1e3,
        "spike_count": numSpikes,
        "freq_count_GHz": freqCount,
        "freq_isi_GHz": freqIsi,
        "v_out_peak_V": vPeak,
        "v_out_trough_V": vTrough,
        "v_out_swing_V": vSwing,
        "e_stim_total_fJ": eTotalFj,
        "e_per_spike_fJ": ePerSpikeFj,
    }


def plotSinglePair(signals, m, outPath):
    tNs = signals["time"] * 1e9
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.8))
    fig.suptitle(
        f"Stim = {m['v_stim_V']:.1f} V | BL = {m['v_dram_bl_V']:.1f} V "
        f"(V_cap = {m['v_cap_hold_V'] * 1e3:.0f} mV) | "
        f"{m['spike_count']} spk ({m['freq_isi_GHz']:.2f} GHz) | "
        f"E/spk = {m['e_per_spike_fJ']:.3f} fJ",
        fontsize=10.5,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(tNs, signals["net43"], color="#2ca02c", lw=1.2, ls="--", label="Stim (net43)")
    ax.plot(tNs, signals["net26"], color="#1f77b4", lw=0.9, label="Write (net26)")
    ax.plot(tNs, signals["net4"], color="#d62728", lw=1.1, alpha=0.85, label="V_cap (net4)")
    ax.set_xlim(4.5, 15.5)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Stimulus Window (4.5 - 15.5 ns)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    ax = axes[1]
    ax.plot(tNs, signals["net26"], color="#1f77b4", lw=1.3, label="Write (net26)")
    ax.plot(tNs, signals["net8"], color="#ff7f0e", lw=1.1, alpha=0.85, label="Virtual GND (net8)")
    ax.plot(tNs, signals["net4"], color="#d62728", lw=1.0, ls="--", label="V_cap (net4)")
    ax.set_xlim(9.0, 10.0)
    ax.set_ylim(-0.1, 1.0)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("1 ns Zoom (9.0 - 10.0 ns)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(outPath, dpi=160)
    plt.close(fig)


def plotVstimOverview(vstimVal, items, outPath):
    numCols = 2
    numRows = (len(items) + 1) // 2
    fig, axes = plt.subplots(numRows, numCols, figsize=(13, 2.3 * numRows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(
        f"Stimulus Voltage = {vstimVal:.1f} V: Output Response Across 10 eDRAM Weights",
        fontsize=12.5,
        fontweight="bold",
    )

    for idx, (blk, m) in enumerate(items):
        ax = axes[idx]
        tNs = blk["signals"]["time"] * 1e9
        ax.plot(tNs, blk["signals"]["net43"], color="#2ca02c", lw=0.9, ls="--", alpha=0.7, label="Stim")
        ax.plot(tNs, blk["signals"]["net26"], color="#1f77b4", lw=0.8, label="Write")
        ax.plot(tNs, blk["signals"]["net4"], color="#d62728", lw=0.9, alpha=0.8, label="V_cap")
        ax.set_xlim(4.5, 15.5)
        ax.set_ylim(-0.1, 1.0)
        ax.set_title(
            f"BL={m['v_dram_bl_V']:.1f}V (V_cap={m['v_cap_hold_V'] * 1e3:.0f}mV) | "
            f"{m['spike_count']} spk ({m['freq_isi_GHz']:.2f} GHz)",
            fontsize=8.8,
        )
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7, ncol=3)
        if idx % numCols == 0:
            ax.set_ylabel("V (V)")
        if idx >= len(items) - numCols:
            ax.set_xlabel("Time (ns)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outPath, dpi=200)
    plt.close(fig)


def plot2dHeatmaps(rows, outPath):
    vstims = sorted(set(r["v_stim_V"] for r in rows))
    vdrms = sorted(set(r["v_dram_bl_V"] for r in rows))
    lookup = {(r["v_stim_V"], r["v_dram_bl_V"]): r for r in rows}

    freqMat = np.zeros((len(vdrms), len(vstims)))
    swingMat = np.zeros((len(vdrms), len(vstims)))
    espkMat = np.full((len(vdrms), len(vstims)), np.nan)

    for i, vd in enumerate(vdrms):
        for j, vs in enumerate(vstims):
            r = lookup[(vs, vd)]
            freqMat[i, j] = r["freq_isi_GHz"]
            swingMat[i, j] = r["v_out_swing_V"]
            if r["spike_count"] > 0:
                espkMat[i, j] = r["e_per_spike_fJ"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    fig.suptitle(
        "2D Stimulus x eDRAM-Weight Characterization (VDD = 0.9 V, WL = 1.2 V, Vbias = 0.50 V, C0 = 10 fF)",
        fontsize=12,
        fontweight="bold",
    )

    configs = [
        (freqMat, "Spiking Frequency (GHz)", "viridis", "{:.1f}"),
        (swingMat, "Output Swing Peak-Trough (V)", "plasma", "{:.2f}"),
        (espkMat, "Active Energy / Spike (fJ)", "magma_r", "{:.2f}"),
    ]

    for ax, (mat, title, cmap, fmt) in zip(axes, configs):
        im = ax.imshow(mat, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(vstims)))
        ax.set_xticklabels([f"{v:.1f}" for v in vstims], fontsize=8)
        ax.set_yticks(range(len(vdrms)))
        ax.set_yticklabels([f"{v:.1f}" for v in vdrms], fontsize=8)
        ax.set_xlabel("Stimulus Voltage V_stim (V)")
        ax.set_ylabel("eDRAM BL Weight Voltage v_dram (V)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.85)
        vmax = np.nanmax(mat) if np.any(np.isfinite(mat)) else 1.0
        for i in range(len(vdrms)):
            for j in range(len(vstims)):
                val = mat[i, j]
                if np.isfinite(val) and val > 0:
                    txtCol = "white" if val < 0.55 * vmax else "black"
                    ax.text(j, i, fmt.format(val), ha="center", va="center", color=txtCol, fontsize=6.8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(outPath, dpi=220)
    plt.close(fig)


def plotRelationshipPerWeight(rows, outPath):
    vstims = sorted(set(r["v_stim_V"] for r in rows))
    vdrms = sorted(set(r["v_dram_bl_V"] for r in rows))
    lookup = {(r["v_stim_V"], r["v_dram_bl_V"]): r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    fig.suptitle(
        "Stimulus vs eDRAM-Weight Relationship Per Weight Level (WL = 1.2 V, Vbias = 0.50 V, C0 = 10 fF)",
        fontsize=12.5,
        fontweight="bold",
    )
    cmap = plt.get_cmap("turbo")

    ax = axes[0, 0]
    for idx, vd in enumerate(vdrms):
        if vd < 0.3:
            continue
        ys = [lookup[(vs, vd)]["freq_isi_GHz"] for vs in vstims]
        vcapMv = lookup[(0.9, vd)]["v_cap_hold_V"] * 1e3
        ax.plot(
            vstims,
            ys,
            "o-",
            lw=1.8,
            color=cmap(idx / (len(vdrms) - 1)),
            label=f"BL={vd:.1f}V (Vcap={vcapMv:.0f}mV)",
        )
    ax.set_xlabel("Stimulus Voltage V_stim (V)")
    ax.set_ylabel("Spiking Frequency (GHz)")
    ax.set_title("Frequency vs V_stim (Per eDRAM Weight)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[0, 1]
    for idx, vd in enumerate(vdrms):
        if vd < 0.3:
            continue
        ys = [lookup[(vs, vd)]["v_out_peak_V"] for vs in vstims]
        ax.plot(
            vstims,
            ys,
            "s-",
            lw=1.7,
            color=cmap(idx / (len(vdrms) - 1)),
            label=f"BL={vd:.1f}V",
        )
    ax.set_xlabel("Stimulus Voltage V_stim (V)")
    ax.set_ylabel("Output Peak Voltage (V)")
    ax.set_title("Output Peak vs V_stim (Per eDRAM Weight)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)

    ax = axes[1, 0]
    for idx, vd in enumerate(vdrms):
        if vd < 0.4:
            continue
        xs = [vs for vs in vstims if lookup[(vs, vd)]["spike_count"] > 0]
        ys = [lookup[(vs, vd)]["e_per_spike_fJ"] for vs in xs]
        if xs:
            ax.plot(
                xs,
                ys,
                "d-",
                lw=1.8,
                color=cmap(idx / (len(vdrms) - 1)),
                label=f"BL={vd:.1f}V",
            )
    ax.set_xlabel("Stimulus Voltage V_stim (V)")
    ax.set_ylabel("Active Energy / Spike (fJ)")
    ax.set_title("Energy/Spike vs V_stim (Per eDRAM Weight)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="best", ncol=2)

    ax = axes[1, 1]
    activeRows = [r for r in rows if r["spike_count"] > 0]
    fAct = np.array([r["freq_isi_GHz"] for r in activeRows])
    vMin = np.array([min(r["v_stim_V"], r["v_cap_hold_V"]) for r in activeRows])
    vProd = np.array([r["v_stim_V"] * r["v_cap_hold_V"] for r in activeRows])
    vHarm = np.array(
        [
            2.0 * r["v_stim_V"] * r["v_cap_hold_V"] / (r["v_stim_V"] + r["v_cap_hold_V"])
            for r in activeRows
        ]
    )

    rMin = float(np.corrcoef(vMin, fAct)[0, 1]) if len(fAct) > 2 else 0.0
    rProd = float(np.corrcoef(vProd, fAct)[0, 1]) if len(fAct) > 2 else 0.0
    rHarm = float(np.corrcoef(vHarm, fAct)[0, 1]) if len(fAct) > 2 else 0.0

    ax.scatter(vMin, fAct, color="#1f77b4", s=38, alpha=0.85, label=f"min(V_stim, V_cap)  (r={rMin:.3f})")
    ax.scatter(vProd, fAct, color="#d62728", s=30, marker="^", alpha=0.75, label=f"V_stim * V_cap  (r={rProd:.3f})")
    ax.scatter(vHarm, fAct, color="#2ca02c", s=28, marker="s", alpha=0.70, label=f"Harmonic mean  (r={rHarm:.3f})")
    ax.set_xlabel("Combined Drive Metric (V or V^2)")
    ax.set_ylabel("Spiking Frequency (GHz)")
    ax.set_title("Series-Stacked Tail Coupling Fit: min vs Product vs Harmonic Mean")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(outPath, dpi=220)
    plt.close(fig)

    print(f"Correlation stats (active points N={len(fAct)}):")
    print(f"  r(min(V_stim, V_cap), Freq) = {rMin:.4f}  (R^2 = {rMin ** 2:.4f})")
    print(f"  r(V_stim * V_cap, Freq)     = {rProd:.4f}  (R^2 = {rProd ** 2:.4f})")
    print(f"  r(Harmonic mean, Freq)      = {rHarm:.4f}  (R^2 = {rHarm ** 2:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Analyze 10x10 2D stimulus x eDRAM weight sweep.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory containing dram2dStimWeightSweep.raw (default: script directory).",
    )
    parser.add_argument(
        "--rawFile",
        type=Path,
        default=None,
        help="Explicit path to nutascii .raw file (overrides --dataDir lookup).",
    )
    parser.add_argument(
        "--outDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory for summary CSV and plots/ output.",
    )
    args = parser.parse_args()

    rawFile = args.rawFile if args.rawFile is not None else args.dataDir / "dram2dStimWeightSweep.raw"
    outDir = args.outDir
    plotsRoot = outDir / "plots"
    plotsRoot.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {rawFile} ...")
    blocks = parseNutascii(rawFile)
    print(f"Parsed {len(blocks)} sweep points.")

    rows = []
    byVstim = {}
    for blk in blocks:
        m = analyze2dPoint(blk["signals"])
        rows.append(m)
        vs = m["v_stim_V"]
        byVstim.setdefault(vs, []).append((blk, m))

    for vs in sorted(byVstim.keys()):
        items = sorted(byVstim[vs], key=lambda pair: pair[1]["v_dram_bl_V"])
        vsTag = f"{vs:.1f}".replace(".", "p")
        subDir = plotsRoot / f"vstim_{vsTag}V"
        subDir.mkdir(parents=True, exist_ok=True)
        for blk, m in items:
            vdTag = f"{m['v_dram_bl_V']:.1f}".replace(".", "p")
            plotSinglePair(blk["signals"], m, subDir / f"vdram_{vdTag}V.png")
        plotVstimOverview(vs, items, subDir / "overview_grid.png")

    plot2dHeatmaps(rows, plotsRoot / "correlation_2d_heatmaps.png")
    plotRelationshipPerWeight(rows, plotsRoot / "relationship_per_weight.png")

    csvPath = outDir / "dram_2d_stim_weight_summary.csv"
    rowsSorted = sorted(rows, key=lambda r: (r["v_stim_V"], r["v_dram_bl_V"]))
    with open(csvPath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rowsSorted[0].keys()))
        writer.writeheader()
        writer.writerows(rowsSorted)

    print(f"Saved 10 vstim subdirectories + 2D correlation plots in {plotsRoot}")
    print(f"Saved {csvPath}")


if __name__ == "__main__":
    main()
