# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Analyze the vbias_val (M9 pull-down gate bias) sweep at max eDRAM weight (0.9 V)."""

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


def analyzeVbiasPoint(signals, vdd=0.9, stimStart=5e-9, stimEnd=15e-9):
    t = signals["time"]
    vbias = float(np.median(signals["net39"]))
    vOut = signals["net26"]
    vNet15 = signals["net15"]
    iVdd = signals["V3:p"]

    core = (t >= 6.0e-9) & (t <= 14.5e-9)
    stim = (t >= stimStart) & (t <= stimEnd)
    tStim = t[stim]
    vOutStim = vOut[stim]
    pVdd = -iVdd[stim] * vdd

    vPeak = float(np.max(vOut[core]))
    vTrough = float(np.min(vOut[core]))
    vSwing = vPeak - vTrough
    vNet15Min = float(np.min(vNet15[core]))

    spikeTimes = []
    if vSwing >= 0.10 and vPeak >= 0.15:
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
    if numSpikes >= 2:
        freqGhz = (1.0 / float(np.mean(np.diff(spikeTimes)))) * 1e-9
    else:
        freqGhz = 0.0

    eTotalFj = float(np.trapezoid(pVdd, tStim)) * 1e15
    ePerSpikeFj = (eTotalFj / numSpikes) if numSpikes > 0 else 0.0

    return {
        "vbias_V": round(vbias, 4),
        "v_out_peak_V": vPeak,
        "v_out_trough_V": vTrough,
        "v_out_swing_V": vSwing,
        "v_net15_min_V": vNet15Min,
        "spike_count": numSpikes,
        "freq_GHz": freqGhz,
        "e_per_spike_fJ": ePerSpikeFj,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze M9 pull-down bias sweep output.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory containing vbiasThresholdSweep.raw (default: script directory).",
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

    rawFile = args.rawFile if args.rawFile is not None else args.dataDir / "vbiasThresholdSweep.raw"
    outDir = args.outDir
    plotsDir = outDir / "plots"
    plotsDir.mkdir(parents=True, exist_ok=True)

    blocks = parseNutascii(rawFile)
    print(f"Parsed {len(blocks)} vbias sweep points.")

    rows = [analyzeVbiasPoint(blk["signals"]) for blk in blocks]
    csvPath = outDir / "vbias_threshold_summary.csv"
    with open(csvPath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    vb = np.array([r["vbias_V"] for r in rows])
    vp = np.array([r["v_out_peak_V"] for r in rows])
    vt = np.array([r["v_out_trough_V"] for r in rows])
    vs = np.array([r["v_out_swing_V"] for r in rows])
    fr = np.array([r["freq_GHz"] for r in rows])
    ep = np.array([r["e_per_spike_fJ"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        "Output Buffer Pull-Down Bias (V0 / M9 Gate) Sweep at Max Weight (BL = 0.9 V, VDD = 0.9 V)",
        fontsize=11,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(vb, vp, "o-", color="#1f77b4", lw=2, label="Output Peak")
    ax.plot(vb, vt, "s-", color="#d62728", lw=2, label="Output Trough")
    ax.plot(vb, vs, "^--", color="#2ca02c", lw=1.6, label="Swing (Peak - Trough)")
    ax.axhline(0.02, color="#7f7f7f", ls=":", lw=1, label="20 mV near-0 ref")
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("M9 Gate Bias vbias_val (V)")
    ax.set_ylabel("Output Voltage net26 (V)")
    ax.set_title("Peak, Trough, and Swing vs vbias")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(vb, fr, "o-", color="#9467bd", lw=2)
    ax.set_xlabel("M9 Gate Bias vbias_val (V)")
    ax.set_ylabel("Spiking Frequency (GHz)")
    ax.set_title("Spiking Frequency vs vbias")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(vb, ep, "d-", color="#ff7f0e", lw=2)
    ax.set_xlabel("M9 Gate Bias vbias_val (V)")
    ax.set_ylabel("Active Energy / Spike (fJ)")
    ax.set_title("Energy per Spike vs vbias")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(plotsDir / "vbias_threshold_sweep.png", dpi=220)
    plt.close(fig)

    targetVbs = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
    fig2, ax2 = plt.subplots(figsize=(11, 5.2))
    cmap = plt.get_cmap("viridis")
    selected = []
    for tv in targetVbs:
        idx = int(np.argmin(np.abs(vb - tv)))
        selected.append((idx, rows[idx]))

    for j, (idx, r) in enumerate(selected):
        tNs = blocks[idx]["signals"]["time"] * 1e9
        vOut = blocks[idx]["signals"]["net26"]
        mask = (tNs >= 9.0) & (tNs <= 9.25)
        ax2.plot(
            tNs[mask],
            vOut[mask],
            lw=1.6,
            color=cmap(j / max(1, len(selected) - 1)),
            label=f"vbias={r['vbias_V']:.3f}V (pk={r['v_out_peak_V']:.2f}V, tr={r['v_out_trough_V'] * 1e3:.0f}mV)",
        )
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax2.set_xlim(9.0, 9.25)
    ax2.set_ylim(-0.08, 0.95)
    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Output Voltage Write net26 (V)")
    ax2.set_title("Zoomed Output Spike Waveforms Across M9 Pull-Down Bias Voltages (Max Weight)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8, ncol=2)
    fig2.tight_layout()
    fig2.savefig(plotsDir / "vbias_waveform_overlay.png", dpi=220)
    plt.close(fig2)

    print(f"Saved {csvPath} and plots in {plotsDir}")


if __name__ == "__main__":
    main()
