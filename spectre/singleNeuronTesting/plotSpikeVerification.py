# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Visual verification of minimum-to-minimum spike detection gated by V(stim) > 0.05 V."""

import argparse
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


def detectMinToMinSpikes(t, vOut, vStim, iVdd, vdd=0.9, stimTh=0.05):
    """Detect cycle troughs gated by stimulus > stimTh and integrate energy per spike."""
    pVdd = -iVdd * vdd
    stimMask = vStim > stimTh
    staticMask = ~stimMask

    # Integrate static energy strictly across contiguous non-stimulus intervals
    eStaticFj = 0.0
    if np.any(staticMask):
        idxStatic = np.where(staticMask)[0]
        splits = np.where(np.diff(idxStatic) > 1)[0] + 1
        for seg in np.split(idxStatic, splits):
            if len(seg) > 1:
                eStaticFj += float(np.trapezoid(pVdd[seg], t[seg])) * 1e15

    if not np.any(stimMask):
        return [], [], 0.0, 0.0, eStaticFj, 0.0, 0.0

    idxActive = np.where(stimMask)[0]
    i0, i1 = int(idxActive[0]), int(idxActive[-1]) + 1
    tStim = t[i0:i1]
    vOutStim = vOut[i0:i1]
    pStim = pVdd[i0:i1]

    # Skip first and last 5% of stimulus window to exclude edge transients
    numSamples = len(tStim)
    c0, c1 = int(0.05 * numSamples), int(0.95 * numSamples)
    vPeak = float(np.max(vOutStim[c0:c1]))
    vTrough = float(np.min(vOutStim[c0:c1]))
    vSwing = vPeak - vTrough

    if vSwing < 0.15 or vPeak < 0.20:
        return [], [], 0.0, 0.0, eStaticFj, vPeak, vTrough

    vHi = vTrough + 0.65 * vSwing
    vLo = vTrough + 0.35 * vSwing
    peakIndices = []
    inSpike = False
    riseIdx = 0
    for k in range(numSamples):
        if not inSpike and vOutStim[k] >= vHi:
            inSpike = True
            riseIdx = k
        elif inSpike and vOutStim[k] <= vLo:
            inSpike = False
            seg = vOutStim[riseIdx : k + 1]
            peakIndices.append(riseIdx + int(np.argmax(seg)))

    if len(peakIndices) < 2:
        return [], [], 0.0, 0.0, eStaticFj, vPeak, vTrough

    peakTimes = tStim[peakIndices]
    medPeriod = float(np.median(np.diff(peakTimes)))

    minIndices = []
    leadStartT = max(tStim[0], peakTimes[0] - medPeriod)
    leadIdx0 = int(np.searchsorted(tStim, leadStartT))
    if peakIndices[0] > leadIdx0:
        minIndices.append(leadIdx0 + int(np.argmin(vOutStim[leadIdx0 : peakIndices[0]])))

    for m in range(len(peakIndices) - 1):
        pA, pB = peakIndices[m], peakIndices[m + 1]
        if pB > pA:
            valleyMin = pA + int(np.argmin(vOutStim[pA : pB + 1]))
            minIndices.append(valleyMin)

    trailEndT = min(tStim[-1], peakTimes[-1] + medPeriod)
    trailIdx1 = int(np.searchsorted(tStim, trailEndT))
    if trailIdx1 > peakIndices[-1]:
        minIndices.append(peakIndices[-1] + int(np.argmin(vOutStim[peakIndices[-1] : trailIdx1 + 1])))

    events = []
    epsList = []
    for k in range(len(minIndices) - 1):
        a, b = minIndices[k], minIndices[k + 1]
        if b > a:
            eCycleFj = float(np.trapezoid(pStim[a : b + 1], tStim[a : b + 1])) * 1e15
            events.append((tStim[a], tStim[b], eCycleFj))
            epsList.append(eCycleFj)

    minTimes = tStim[minIndices]
    minVolts = vOutStim[minIndices]
    freqGhz = (1.0 / float(np.mean(np.diff(minTimes)))) * 1e-9 if len(minTimes) >= 2 else 0.0
    epsMeanFj = float(np.mean(epsList)) if epsList else 0.0

    return events, list(zip(minTimes, minVolts)), freqGhz, epsMeanFj, eStaticFj, vPeak, vTrough


def main():
    parser = argparse.ArgumentParser(description="Verify min-to-min spike detection on eDRAM sweep .raw output.")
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
        help="Directory for plots/ output.",
    )
    args = parser.parse_args()

    rawFile = args.rawFile if args.rawFile is not None else args.dataDir / "dramWeightSweep.raw"
    plotsDir = args.outDir / "plots"
    plotsDir.mkdir(parents=True, exist_ok=True)
    outPng = plotsDir / "spike_detection_verification.png"

    blocks = parseNutascii(rawFile)
    selected = []
    for blk in blocks:
        vBl = round(float(np.median(blk["signals"]["net5"])), 2)
        if vBl >= 0.2:
            selected.append((vBl, blk["signals"]))

    fig, axes = plt.subplots(4, 2, figsize=(14.5, 11.8), sharex=True, sharey=True)
    axes = axes.ravel()
    fig.suptitle(
        "Min-to-Min Spike-Event Verification (Stimulus > 0.05 V Gated | Red Dots = Cycle Minima | Alternating Shading = Bounded Spike)",
        fontsize=11.8,
        fontweight="bold",
    )

    t0Ns, t1Ns = 9.00, 9.25

    for idx, (vBl, sig) in enumerate(selected):
        ax = axes[idx]
        t = sig["time"]
        tNs = t * 1e9
        vOut = sig["net26"]
        vStim = sig["net43"]
        iVdd = sig["V3:p"]

        events, minima, freqGhz, epsFj, eStaticFj, _, _ = detectMinToMinSpikes(
            t, vOut, vStim, iVdd
        )

        zoom = (tNs >= t0Ns) & (tNs <= t1Ns)
        ax.plot(tNs[zoom], vOut[zoom], color="#1f77b4", lw=1.6, label="Write (net26)", zorder=3)

        for k, (evStart, evEnd, _) in enumerate(events):
            sNs, eNs = evStart * 1e9, evEnd * 1e9
            if eNs >= t0Ns and sNs <= t1Ns:
                shadeCol = "#2ca02c" if (k % 2 == 0) else "#ff7f0e"
                ax.axvspan(
                    max(sNs, t0Ns),
                    min(eNs, t1Ns),
                    color=shadeCol,
                    alpha=0.18,
                    zorder=1,
                )

        minTZoom = [mt * 1e9 for mt, _ in minima if t0Ns <= mt * 1e9 <= t1Ns]
        minVZoom = [mv for mt, mv in minima if t0Ns <= mt * 1e9 <= t1Ns]
        if minTZoom:
            ax.scatter(minTZoom, minVZoom, color="#d62728", s=26, zorder=5, label="Cycle Min (Trough)")
            medMinV = float(np.median([mv for _, mv in minima]))
            ax.axhline(
                medMinV,
                color="#d62728",
                ls=":",
                lw=0.9,
                alpha=0.75,
                label=f"Min floor ({medMinV * 1e3:.0f}mV)",
            )

        ax.set_xlim(t0Ns, t1Ns)
        ax.set_ylim(-0.18, 0.96)
        ax.set_title(
            f"BL = {vBl:.1f} V | {len(events)} spk ({freqGhz:.2f} GHz) | "
            f"EPS = {epsFj:.3f} fJ | Static = {eStaticFj:.2f} fJ",
            fontsize=9.2,
        )
        ax.grid(True, alpha=0.3)
        if idx in (0, 2):
            ax.legend(loc="upper right", fontsize=7.5, ncol=3)
        if idx % 2 == 0:
            ax.set_ylabel("Write net26 (V)")
        if idx >= 6:
            ax.set_xlabel("Time (ns)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outPng, dpi=220)
    plt.close(fig)
    print(f"Saved min-to-min spike verification plot to {outPng}")


if __name__ == "__main__":
    main()
