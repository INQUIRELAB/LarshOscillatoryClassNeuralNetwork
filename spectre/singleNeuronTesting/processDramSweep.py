# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Post-processing and visualization for the single-neuron eDRAM-weight Spectre sweep."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

defaultScriptDir = Path(__file__).resolve().parent


def parseNutascii(filePath):
    """Parse a Spectre nutascii .raw file containing one or more transient sweep blocks."""
    blocks = []
    with open(filePath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    i = 0
    numLines = len(lines)
    while i < numLines:
        line = lines[i].strip()
        if line.startswith("Plotname:"):
            plotName = line.split("Plotname:", 1)[1].strip()
            numVars = 0
            numPts = 0
            varNames = []
            i += 1
            while i < numLines:
                s = lines[i].strip()
                if s.startswith("No. Variables:"):
                    numVars = int(s.split(":", 1)[1].strip())
                elif s.startswith("No. Points:"):
                    numPts = int(s.split(":", 1)[1].strip())
                elif s.startswith("Variables:"):
                    # First variable may appear on the same line after "Variables:"
                    rest = s.split("Variables:", 1)[1].strip()
                    if rest:
                        parts = rest.split()
                        if len(parts) >= 2:
                            varNames.append(parts[1])
                    i += 1
                    while len(varNames) < numVars and i < numLines:
                        varParts = lines[i].strip().split()
                        if len(varParts) >= 2:
                            varNames.append(varParts[1])
                        i += 1
                    continue
                elif s.startswith("Values:"):
                    i += 1
                    break
                i += 1

            # Each record begins with an integer point index followed by numVars floats
            data = np.empty((numPts, numVars), dtype=np.float64)
            ptIdx = 0
            buf = []
            while ptIdx < numPts and i < numLines:
                s = lines[i].strip()
                if not s:
                    i += 1
                    continue
                if s.startswith("Plotname:") or s.startswith("Title:"):
                    break
                tokens = s.split()
                if not buf:
                    tokens = tokens[1:]
                buf.extend(tokens)
                if len(buf) >= numVars:
                    data[ptIdx, :] = [float(x) for x in buf[:numVars]]
                    buf = []
                    ptIdx += 1
                i += 1

            signals = {name: data[:ptIdx, col] for col, name in enumerate(varNames)}
            blocks.append({"plotname": plotName, "signals": signals})
            continue
        i += 1

    return blocks


def analyzeSweepPoint(signals, vdd=0.9, stimStart=5e-9, stimEnd=15e-9):
    """Extract eDRAM retention, kickback, spike count, frequency, and energy metrics."""
    t = signals["time"]
    vBl = float(np.median(signals["net5"]))
    vCap = signals["net4"]
    vOut = signals["net26"]
    iVdd = signals["V3:p"]  # Spectre convention: negative current leaves positive terminal

    # Stored eDRAM voltage after WL turn-off (3.5 ns to 4.9 ns)
    holdMask = (t >= 3.5e-9) & (t <= 4.9e-9)
    vCapHold = float(np.mean(vCap[holdMask])) if np.any(holdMask) else 0.0

    # Stored eDRAM voltage during active stimulus (5.5 ns to 14.5 ns)
    stimCore = (t >= 5.5e-9) & (t <= 14.5e-9)
    vCapStimMean = float(np.mean(vCap[stimCore])) if np.any(stimCore) else 0.0
    vCapStimPp = (
        float(np.max(vCap[stimCore]) - np.min(vCap[stimCore]))
        if np.any(stimCore)
        else 0.0
    )

    # Adaptive midpoint-hysteresis spike detection handles elevated troughs (>0.2 V)
    stimMask = (t >= stimStart) & (t <= stimEnd)
    tStim = t[stimMask]
    vOutStim = vOut[stimMask]
    pVdd = -iVdd[stimMask] * vdd

    vOutCore = vOut[stimCore]
    vOutPeak = float(np.max(vOutCore)) if len(vOutCore) > 0 else 0.0
    vOutTrough = float(np.min(vOutCore)) if len(vOutCore) > 0 else 0.0
    vOutSwing = vOutPeak - vOutTrough

    spikeTimes = []
    if vOutSwing >= 0.15 and vOutPeak >= 0.20:
        vHi = vOutTrough + 0.65 * vOutSwing
        vLo = vOutTrough + 0.35 * vOutSwing
        inSpike = False
        for k in range(len(vOutStim)):
            if not inSpike and vOutStim[k] >= vHi:
                inSpike = True
                spikeTimes.append(tStim[k])
            elif inSpike and vOutStim[k] <= vLo:
                inSpike = False

    numSpikes = len(spikeTimes)
    activeDur = stimEnd - stimStart
    freqGhz = (numSpikes / activeDur) * 1e-9 if numSpikes > 0 else 0.0
    if numSpikes >= 2:
        isis = np.diff(spikeTimes)
        freqIsiGhz = (1.0 / float(np.mean(isis))) * 1e-9
    else:
        freqIsiGhz = freqGhz

    eTotalStimFj = float(np.trapezoid(pVdd, tStim)) * 1e15 if len(tStim) > 1 else 0.0
    ePerSpikeFj = (eTotalStimFj / numSpikes) if numSpikes > 0 else 0.0

    return {
        "v_dram_bl_V": round(vBl, 4),
        "v_cap_hold_V": vCapHold,
        "v_cap_stim_mean_V": vCapStimMean,
        "v_cap_stim_pp_mV": vCapStimPp * 1e3,
        "spike_count": numSpikes,
        "freq_count_GHz": freqGhz,
        "freq_isi_GHz": freqIsiGhz,
        "v_out_peak_V": vOutPeak,
        "v_out_trough_V": vOutTrough,
        "v_out_swing_V": vOutSwing,
        "e_stim_total_fJ": eTotalStimFj,
        "e_per_spike_fJ": ePerSpikeFj,
    }


def plotSingleVdram(signals, metrics, outPath):
    """Create a 3-panel plot for one eDRAM voltage: full sequence, stimulus window, and 1 ns zoom."""
    tNs = signals["time"] * 1e9
    vBl = metrics["v_dram_bl_V"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))
    fig.suptitle(
        f"Larsh Neuron eDRAM Weight Response: BL = {vBl:.1f} V | "
        f"Stored V_cap = {metrics['v_cap_hold_V'] * 1e3:.1f} mV | "
        f"{metrics['spike_count']} spikes ({metrics['freq_isi_GHz']:.2f} GHz)",
        fontsize=11,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(tNs, signals["net7"], label="WL (net7)", color="#9467bd", lw=1.1, ls="--")
    ax.plot(tNs, signals["net43"], label="Stimulus Read (net43)", color="#2ca02c", lw=1.2, ls=":")
    ax.plot(tNs, signals["net5"], label="BL Target (net5)", color="#7f7f7f", lw=1.0, alpha=0.7)
    ax.plot(tNs, signals["net4"], label="eDRAM Cap V_w (net4)", color="#d62728", lw=1.8)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.05, 1.0)
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Full Sequence: eDRAM Write (1-3 ns) -> Hold (3-5 ns) -> Stimulus (5-15 ns)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    ax = axes[1]
    ax.plot(tNs, signals["net43"], label="Stimulus Read (net43)", color="#2ca02c", lw=1.2, ls="--")
    ax.plot(tNs, signals["net26"], label="Neuron Output Write (net26)", color="#1f77b4", lw=1.0)
    ax.plot(tNs, signals["net4"], label="eDRAM Cap V_w (net4)", color="#d62728", lw=1.1, alpha=0.8)
    ax.set_xlim(4.5, 15.5)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Stimulus Window Response (4.5 - 15.5 ns)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    ax = axes[2]
    ax.plot(tNs, signals["net26"], label="Write (net26)", color="#1f77b4", lw=1.4)
    ax.plot(tNs, signals["net8"], label="Virtual GND (net8)", color="#ff7f0e", lw=1.1, alpha=0.85)
    ax.plot(tNs, signals["net10"], label="Stacked-Tail Node (net10)", color="#8c564b", lw=1.0, alpha=0.85)
    ax.plot(tNs, signals["net4"], label="eDRAM Cap V_w (net4)", color="#d62728", lw=1.1, ls="--")
    ax.set_xlim(9.0, 10.0)
    ax.set_ylim(-0.1, 1.0)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("1 ns High-Resolution Zoom (9.0 - 10.0 ns)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=4, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outPath, dpi=200)
    plt.close(fig)


def plotOverviewGrid(blocks, allMetrics, outPath):
    """Plot all eDRAM voltage stimulus windows in a 5x2 comparison grid."""
    numBlocks = len(blocks)
    numCols = 2
    numRows = (numBlocks + 1) // 2
    fig, axes = plt.subplots(numRows, numCols, figsize=(13, 2.4 * numRows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(
        "Larsh Neuron Stimulus-Window Output (net26) Across eDRAM Programming Voltages",
        fontsize=13,
        fontweight="bold",
    )

    for idx, (blk, m) in enumerate(zip(blocks, allMetrics)):
        ax = axes[idx]
        tNs = blk["signals"]["time"] * 1e9
        ax.plot(tNs, blk["signals"]["net43"], color="#2ca02c", lw=0.9, ls="--", alpha=0.7, label="Stim")
        ax.plot(tNs, blk["signals"]["net26"], color="#1f77b4", lw=0.8, label="Write")
        ax.plot(tNs, blk["signals"]["net4"], color="#d62728", lw=1.0, alpha=0.8, label="V_cap")
        ax.set_xlim(4.5, 15.5)
        ax.set_ylim(-0.1, 1.0)
        ax.set_title(
            f"BL={m['v_dram_bl_V']:.1f}V | V_cap={m['v_cap_hold_V'] * 1e3:.0f}mV | "
            f"{m['spike_count']} spk ({m['freq_isi_GHz']:.2f} GHz)",
            fontsize=9,
        )
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7, ncol=3)
        if idx % numCols == 0:
            ax.set_ylabel("V (V)")
        if idx >= numBlocks - numCols:
            ax.set_xlabel("Time (ns)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outPath, dpi=220)
    plt.close(fig)


def plotTransferCurves(allMetrics, outPath):
    """Plot stored V_cap, spiking frequency, and energy per spike vs. BL programming voltage."""
    vBl = np.array([m["v_dram_bl_V"] for m in allMetrics])
    vCap = np.array([m["v_cap_hold_V"] for m in allMetrics])
    freq = np.array([m["freq_isi_GHz"] for m in allMetrics])
    eSpk = np.array([m["e_per_spike_fJ"] for m in allMetrics])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle(
        "eDRAM-Weighted Larsh Neuron Transfer Characteristics (VDD = 0.9 V, WL = 1.2 V, Vbias = 0.50 V, C0 = 10 fF)",
        fontsize=11,
        fontweight="bold",
    )

    axes[0].plot(vBl, vCap, "o-", color="#d62728", lw=2)
    axes[0].plot([0, 0.9], [0, 0.9], "--", color="#7f7f7f", lw=1, label="Ideal 1:1")
    axes[0].set_xlabel("BL Programming Voltage v_dram (V)")
    axes[0].set_ylabel("Stored Cap Voltage V_cap (V)")
    axes[0].set_title("Stored V_cap vs BL (Post-WL Hold)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(vBl, freq, "s-", color="#1f77b4", lw=2, label="vs BL (v_dram)")
    axes[1].plot(vCap, freq, "^--", color="#ff7f0e", lw=1.6, label="vs Stored V_cap")
    axes[1].set_xlabel("Voltage (V)")
    axes[1].set_ylabel("Spiking Frequency (GHz)")
    axes[1].set_title("Spiking Frequency Modulation")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    active = eSpk > 0
    axes[2].plot(vBl[active], eSpk[active], "d-", color="#2ca02c", lw=2)
    axes[2].set_xlabel("BL Programming Voltage v_dram (V)")
    axes[2].set_ylabel("Energy per Spike (fJ)")
    axes[2].set_title("Active Energy / Spike (5-15 ns)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(outPath, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze single-neuron eDRAM weight sweep .raw output.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory containing dramWeightSweep.raw (default: script directory).",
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

    rawFile = args.rawFile if args.rawFile is not None else args.dataDir / "dramWeightSweep.raw"
    outDir = args.outDir
    plotsDir = outDir / "plots"
    plotsDir.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {rawFile} ...")
    blocks = parseNutascii(rawFile)
    print(f"Found {len(blocks)} sweep points.")

    allMetrics = []
    for blk in blocks:
        m = analyzeSweepPoint(blk["signals"])
        allMetrics.append(m)
        tag = f"{m['v_dram_bl_V']:.1f}".replace(".", "p")
        outPng = plotsDir / f"vdram_{tag}V.png"
        plotSingleVdram(blk["signals"], m, outPng)

    plotOverviewGrid(blocks, allMetrics, plotsDir / "dram_sweep_overview_grid.png")
    plotTransferCurves(allMetrics, plotsDir / "dram_sweep_transfer_curves.png")

    csvPath = outDir / "dram_sweep_summary.csv"
    with open(csvPath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(allMetrics[0].keys()))
        writer.writeheader()
        writer.writerows(allMetrics)

    print(f"Saved {len(blocks)} individual plots + overview + transfer curves to {plotsDir}")
    print(f"Saved summary table to {csvPath}")


if __name__ == "__main__":
    main()
