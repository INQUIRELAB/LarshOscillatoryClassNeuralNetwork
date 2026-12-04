#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Compare Spectre vs. larshNeuron per-wire inter-layer bus waveforms for the 4x4 array."""

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

defaultScriptDir = Path(__file__).resolve().parent
repoRoot = defaultScriptDir.parents[1]
if str(repoRoot) not in sys.path:
    sys.path.insert(0, str(repoRoot))

from larshNeuron import Circuit, pulse  # noqa: E402


def calcWireFreqAndSwing(tNs, v, tLo=5.5, tHi=7.8, vdd=0.90):
    mask = (tNs >= tLo) & (tNs <= tHi)
    tSeg = tNs[mask]
    vSeg = v[mask]
    if len(vSeg) < 10:
        return 0.0, 0.0
    vPk = float(np.max(vSeg))
    vTr = float(np.min(vSeg))
    swing = vPk - vTr
    if swing < max(0.05, 0.10 * vdd) or vPk < max(0.06, 0.12 * vdd):
        return 0.0, swing
    vHi = vTr + 0.65 * swing
    vLo = vTr + 0.35 * swing
    peaks = []
    inSpk = False
    riseIdx = 0
    for k in range(len(vSeg)):
        if not inSpk and vSeg[k] >= vHi:
            inSpk = True
            riseIdx = k
        elif inSpk and vSeg[k] <= vLo:
            inSpk = False
            pkIdx = riseIdx + int(np.argmax(vSeg[riseIdx : k + 1]))
            peaks.append(tSeg[pkIdx])
    if len(peaks) < 2:
        return 0.0, swing
    isis = np.diff(peaks)
    freqGhz = float(1.0 / np.mean(isis)) if np.mean(isis) > 0 else 0.0
    return freqGhz, swing


def runPython4x4(nIn, tStop=8e-9, dt=0.25e-12, recordStride=4):
    net = Circuit(
        process="16nmFINFET",
        vdd=0.90,
        vbias=0.50,
        dynamicDram=True,
        quiescentIc=True,
    )
    wl = pulse(1.25, delay=1e-9, width=2e-9, rise=10e-12, fall=10e-12)
    stim = pulse(0.90, delay=5e-9, width=3e-9, rise=10e-12, fall=10e-12)
    net.addStimulus("stim_in", stim)
    net.addStimulus("gnd_in", 0.0)

    for layerIdx in range(1, 5):
        outBus = f"bus_{layerIdx}"
        for i in range(4):
            inpNode = ("stim_in" if i < nIn else "gnd_in") if layerIdx == 1 else f"bus_{layerIdx - 1}"
            net.addNeuron(
                name=f"L{layerIdx}_{i}",
                inp=inpNode,
                out=outBus,
                vDram=0.90,
                vWl=wl,
                vBl=0.90,
            )

    t0 = time.time()
    res = net.simulate(
        tStop=tStop,
        dt=dt,
        backend="numba",
        method="trbdf2",
        recordStride=recordStride,
    )
    elapsed = time.time() - t0
    out = {"t_ns": res.t * 1e9, "elapsed_s": elapsed}
    for layerIdx in range(1, 5):
        out[f"bus_{layerIdx}"] = res.nodeVoltage(f"bus_{layerIdx}")
    return out


def makeComparisonFigure(specData, pyData, tLo, tHi, titleSuffix, outPath):
    fig, axes = plt.subplots(4, 4, figsize=(17.0, 10.5), sharex=True, sharey=True, constrained_layout=True)
    wireLabels = [
        "bus_1 (L1 -> L2)",
        "bus_2 (L2 -> L3)",
        "bus_3 (L3 -> L4)",
        "bus_4 (L4 Output)",
    ]

    for rowIdx, nIn in enumerate([1, 2, 3, 4]):
        sd = specData[nIn]
        pdPy = pyData[nIn]

        maskSpec = (sd["t_ns"] >= tLo) & (sd["t_ns"] <= tHi)
        maskPy = (pdPy["t_ns"] >= tLo) & (pdPy["t_ns"] <= tHi)

        for colIdx, wireIdx in enumerate([1, 2, 3, 4]):
            ax = axes[rowIdx, colIdx]
            busKey = f"bus_{wireIdx}"

            vs = sd[busKey]
            vp = pdPy[busKey]

            fs, sws = calcWireFreqAndSwing(sd["t_ns"], vs)
            fp, swp = calcWireFreqAndSwing(pdPy["t_ns"], vp)

            ax.plot(sd["t_ns"][maskSpec], vs[maskSpec], color="black", lw=1.45, label="Spectre (16nm)")
            ax.plot(pdPy["t_ns"][maskPy], vp[maskPy], color="#e63946", lw=1.25, ls="--", alpha=0.92, label="Python (larshNeuron)")

            ax.set_title(
                f"n_in={nIn} | {wireLabels[colIdx]}\n"
                f"F: {fs:.1f} vs {fp:.1f} GHz | Sw: {sws:.2f} vs {swp:.2f} V",
                fontsize=8.8,
            )
            ax.set_ylim(-0.12, 1.15)
            ax.set_xlim(tLo, tHi)
            ax.grid(True, alpha=0.28)
            if rowIdx == 3:
                ax.set_xlabel("Time (ns)")
            if colIdx == 0:
                ax.set_ylabel(f"n_in = {nIn}\nBus Voltage (V)", fontweight="bold")
            if rowIdx == 0 and colIdx == 0:
                ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"4x4 Larsh Neuron Array (VDD = 0.90 V, All Weights = 0.90 V): Spectre vs Python Inter-Layer Wire Waveforms ({titleSuffix})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(outPath, dpi=220)
    plt.close(fig)
    print(f"Saved {outPath}")


def main():
    parser = argparse.ArgumentParser(description="Compare Spectre vs larshNeuron 4x4 bus waveforms.")
    parser.add_argument(
        "--dataDir",
        type=Path,
        default=defaultScriptDir / "ref_waveforms_0p90V_w0p90V",
        help="Directory containing ref_wf_nin{1..4}.csv Spectre traces.",
    )
    parser.add_argument(
        "--outDir",
        type=Path,
        default=defaultScriptDir,
        help="Directory for plots/ output.",
    )
    args = parser.parse_args()

    plotDir = args.outDir / "plots"
    plotDir.mkdir(parents=True, exist_ok=True)

    specData = {}
    pyData = {}

    print("Running 4x4 Spectre vs Python inter-layer wire comparison (VDD=0.90V, w=0.90V)")
    for nIn in [1, 2, 3, 4]:
        csvPath = args.dataDir / f"ref_wf_nin{nIn}.csv"
        if not csvPath.is_file():
            raise FileNotFoundError(f"Missing Spectre reference waveform: {csvPath}")
        df = pd.read_csv(csvPath)
        specData[nIn] = {c: df[c].to_numpy(dtype=np.float64) for c in df.columns}

        pyData[nIn] = runPython4x4(nIn)
        print(f"n_in={nIn}: Python TR-BDF2 (8ns @ 0.25ps) done in {pyData[nIn]['elapsed_s']:.2f}s")
        for layerIdx in range(1, 5):
            busKey = f"bus_{layerIdx}"
            fs, sws = calcWireFreqAndSwing(specData[nIn]["t_ns"], specData[nIn][busKey])
            fp, swp = calcWireFreqAndSwing(pyData[nIn]["t_ns"], pyData[nIn][busKey])
            print(f"  {busKey}: Spectre F={fs:5.2f} GHz Sw={sws:.3f} V  |  Python F={fp:5.2f} GHz Sw={swp:.3f} V")

    makeComparisonFigure(
        specData,
        pyData,
        tLo=5.0,
        tHi=5.6,
        titleSuffix="Startup & Propagation: 5.0 - 5.6 ns",
        outPath=plotDir / "fig_cmp_4x4_wires_0p90V_startup.png",
    )
    makeComparisonFigure(
        specData,
        pyData,
        tLo=6.0,
        tHi=6.25,
        titleSuffix="Steady-State Zoom: 6.00 - 6.25 ns",
        outPath=plotDir / "fig_cmp_4x4_wires_0p90V_zoom.png",
    )


if __name__ == "__main__":
    main()
