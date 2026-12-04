# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Plot 10 mV step (91-point) eDRAM weight voltage vs. spiking frequency metrics."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

defaultScriptDir = Path(__file__).resolve().parent


def loadSummary(path):
    with open(path, "r", encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    parser = argparse.ArgumentParser(description="Plot 10 mV resolution eDRAM weight-frequency sweep.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory containing weight_freq_10mV_summary.csv (default: script directory).",
    )
    parser.add_argument(
        "--csvFile",
        type=Path,
        default=None,
        help="Explicit path to summary CSV (overrides --dataDir lookup).",
    )
    parser.add_argument(
        "--outDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory for plots/ output.",
    )
    args = parser.parse_args()

    csvFile = args.csvFile if args.csvFile is not None else args.dataDir / "weight_freq_10mV_summary.csv"
    plotsDir = args.outDir / "plots"
    plotsDir.mkdir(parents=True, exist_ok=True)

    rows = loadSummary(csvFile)

    vBl = np.array([r["v_dram_bl_V"] for r in rows])
    vCap = np.array([r["v_cap_hold_V"] for r in rows])
    freq = np.array([r["freq_isi_GHz"] for r in rows])
    vPk = np.array([r["v_out_peak_V"] for r in rows])
    vTr = np.array([r["v_out_trough_V"] for r in rows])
    vSw = np.array([r["v_out_swing_V"] for r in rows])
    eSpk = np.array([r["e_per_spike_fJ"] for r in rows])
    ripple = np.array([r["v_cap_stim_pp_mV"] for r in rows])

    dfDv = np.gradient(freq, vBl)

    active = freq > 0
    vOnset = float(vBl[active][0]) if np.any(active) else 0.0
    fMax = float(np.max(freq))
    peakSlopeIdx = int(np.argmax(dfDv))
    peakSlopeVal = float(dfDv[peakSlopeIdx])
    peakSlopeV = float(vBl[peakSlopeIdx])

    # Linear fit over core linear ramp (0.40 V to 0.62 V)
    linMask = (vBl >= 0.40) & (vBl <= 0.62) & active
    if np.sum(linMask) >= 3:
        mLin, bLin = np.polyfit(vBl[linMask], freq[linMask], 1)
        fPred = mLin * vBl[linMask] + bLin
        ssRes = np.sum((freq[linMask] - fPred) ** 2)
        ssTot = np.sum((freq[linMask] - np.mean(freq[linMask])) ** 2)
        r2Lin = 1.0 - ssRes / ssTot
    else:
        mLin, bLin, r2Lin = 0.0, 0.0, 0.0
        fPred = np.array([])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.suptitle(
        "Larsh Neuron: eDRAM Weight Voltage vs Spiking Frequency (10 mV Steps, V_stim = 0.9 V, WL = 1.2 V, Vbias = 0.50 V)",
        fontsize=11.5,
        fontweight="bold",
    )

    ax1.plot(vBl, freq, "o-", color="#1f77b4", lw=2.0, ms=3.5, label="Frequency vs BL Programming Voltage (v_dram)")
    ax1.plot(vCap, freq, "--", color="#ff7f0e", lw=1.6, label="Frequency vs Stored Cap Voltage (V_cap)")
    if np.sum(linMask) >= 3:
        ax1.plot(
            vBl[linMask],
            fPred,
            ":",
            color="#d62728",
            lw=2.0,
            label=f"Linear Fit (0.40-0.62 V): {mLin:.1f} GHz/V (R^2 = {r2Lin:.4f})",
        )
    ax1.axvline(vOnset, color="#2ca02c", ls="--", lw=1.1, alpha=0.8, label=f"Active Onset: {vOnset:.2f} V")
    ax1.set_ylabel("Spiking Frequency (GHz)")
    ax1.set_ylim(-2, fMax + 5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.plot(vBl, dfDv, "-", color="#9467bd", lw=1.8, label="Local Sensitivity df / dV_dram (GHz/V)")
    ax2.axvline(
        peakSlopeV,
        color="#9467bd",
        ls=":",
        lw=1.1,
        alpha=0.8,
        label=f"Peak Sensitivity: {peakSlopeVal:.1f} GHz/V @ {peakSlopeV:.2f} V",
    )
    ax2.set_xlabel("eDRAM Weight Voltage (V)")
    ax2.set_ylabel("Sensitivity df/dV (GHz/V)")
    ax2.set_xlim(0.0, 0.90)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plotsDir / "weight_vs_freq_10mV.png", dpi=240)
    plt.close(fig)

    fig2, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    fig2.suptitle(
        "10 mV Resolution eDRAM Weight Sweep Full Metrics (91 Points, V_stim = 0.9 V, WL = 1.2 V, Vbias = 0.50 V)",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(vBl, freq, "-", color="#1f77b4", lw=2.0)
    ax.set_xlabel("BL Weight Voltage v_dram (V)")
    ax.set_ylabel("Spiking Frequency (GHz)")
    ax.set_title("Spiking Frequency vs v_dram")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(vBl, vPk, "-", color="#1f77b4", lw=1.8, label="Output Peak")
    ax.plot(vBl, vTr, "-", color="#d62728", lw=1.8, label="Output Trough")
    ax.plot(vBl, vSw, "--", color="#2ca02c", lw=1.5, label="Swing (Peak - Trough)")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax.set_xlabel("BL Weight Voltage v_dram (V)")
    ax.set_ylabel("Output Voltage net26 (V)")
    ax.set_title("Output Amplitude & Trough Recovery")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(vBl[active], eSpk[active], "o-", color="#2ca02c", lw=1.8, ms=3)
    ax.set_xlabel("BL Weight Voltage v_dram (V)")
    ax.set_ylabel("Active Energy / Spike (fJ)")
    ax.set_title("Energy per Spike (Active Region)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(vBl, vCap, "-", color="#d62728", lw=2.0, label="Stored V_cap (V)")
    ax.plot([0, 0.9], [0, 0.9], "--", color="#7f7f7f", lw=1.0, label="Ideal 1:1")
    axR = ax.twinx()
    axR.plot(vBl, ripple, ":", color="#ff7f0e", lw=1.6, label="Cap Ripple (mV p-p)")
    ax.set_xlabel("BL Weight Voltage v_dram (V)")
    ax.set_ylabel("Stored V_cap (V)", color="#d62728")
    axR.set_ylabel("Kickback Ripple (mV p-p)", color="#ff7f0e")
    ax.set_title("eDRAM Retention Linearity & Kickback Ripple")
    ax.grid(True, alpha=0.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = axR.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(plotsDir / "weight_sweep_10mV_full_metrics.png", dpi=240)
    plt.close(fig2)

    print(f"Active onset: {vOnset:.2f} V ({freq[active][0]:.2f} GHz)")
    print(f"Max frequency: {fMax:.2f} GHz @ {vBl[int(np.argmax(freq))]:.2f} V")
    print(f"Linear fit (0.40-0.62 V): {mLin:.2f} GHz/V, R^2 = {r2Lin:.5f}")
    print(f"Peak local slope: {peakSlopeVal:.2f} GHz/V @ {peakSlopeV:.2f} V")
    print(f"Saved plots to {plotsDir}")


if __name__ == "__main__":
    main()
