#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Standard 4x4 shared-bus Larsh Neuron array testbench (16 neurons, 208T + 16C).

Topology:
    Four layers of four neurons sharing one wire-OR bus per layer:
        L1[0..3] -> bus1 -> L2[0..3] -> bus2 -> L3[0..3] -> bus3 -> L4[0..3] -> bus4
"""

from __future__ import annotations

import os
import time
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from larshNeuron.core.circuit import Circuit, SimulationResult, pulse
from larshNeuron.core.metrics import analyzeNeuronWaveform
from larshNeuron.core.processes import getProcess

processName = "16nmFINFET"

# Supply and proportional pull-down bias (V)
vdd = 0.90
vbias = (0.50 / 0.90) * vdd

# Layer-1 stimulus and dynamic eDRAM programming waveforms
nActiveInputs = 4
vStimHigh = 0.90
stimDelay = 5.0e-9
stimWidth = 10.0e-9

dynamicDram = True
vWlBoost = 1.25
wlDelay = 1.0e-9
wlWidth = 2.0e-9

# 4x4 eDRAM bitline weight matrix: weights4x4[layerIdx][neuronIdx] in volts
weights4x4: List[List[float]] = [
    [0.90, 0.90, 0.90, 0.90],
    [0.90, 0.90, 0.90, 0.90],
    [0.90, 0.90, 0.90, 0.90],
    [0.90, 0.90, 0.90, 0.90],
]

# Transient solver settings (1.0 ps output stride)
tStop = 20.0e-9
dt = 0.25e-12
recordStride = 4
backend = "numba"
method = "trbdf2"

savePlot = True
plotPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tb4x4ArrayOutput.png")


def build4x4Circuit() -> Circuit:
    """Construct the 4x4 shared-bus cascade with dynamic M11/C0 eDRAM writes."""
    proc = getProcess(processName)
    net = Circuit(
        process=proc,
        vdd=vdd,
        vbias=vbias,
        dynamicDram=dynamicDram,
        quiescentIc=True,
    )

    wlPulse = pulse(vWlBoost, delay=wlDelay, width=wlWidth, rise=10e-12, fall=10e-12)
    stimPulse = pulse(vStimHigh, delay=stimDelay, width=stimWidth, rise=10e-12, fall=10e-12)

    net.addStimulus("stimIn", stimPulse)
    net.addStimulus("gndIn", 0.0)

    for layer in range(1, 5):
        outBus = f"bus{layer}"
        for idx in range(4):
            wVal = weights4x4[layer - 1][idx]
            if layer == 1:
                inpNode = "stimIn" if idx < nActiveInputs else "gndIn"
            else:
                inpNode = f"bus{layer - 1}"
            net.addNeuron(
                name=f"L{layer}_{idx}",
                inp=inpNode,
                out=outBus,
                vDram=wVal,
                vWl=wlPulse if dynamicDram else None,
                vBl=wVal if dynamicDram else None,
            )

    return net


def summarize4x4(res: SimulationResult) -> None:
    """Print steady-state bus frequency, swing, peak/trough, and layer energy."""
    t = res.t
    stim = res.nodeVoltage("stimIn")
    activeMask = stim > 0.05

    print("\n4x4 Array Per-Layer Summary")
    print(
        f"{'Layer':<8s} | {'Bus':<6s} | {'Freq (GHz)':>10s} | {'Swing (V)':>9s} | "
        f"{'Peak (V)':>8s} | {'Trough (V)':>10s} | {'Layer E (fJ)':>12s}"
    )
    print("-" * 78)

    totalEnergyFj = 0.0
    for layer in range(1, 5):
        busName = f"bus{layer}"
        vBus = res.nodeVoltage(busName)
        layerIndices = [res.neuronIndex(f"L{layer}_{i}") for i in range(4)]
        iLayer = np.sum(res.iVdd[:, layerIndices], axis=1)

        m = analyzeNeuronWaveform(
            t=t,
            vOut=vBus,
            iVdd=iLayer,
            vStim=stim,
            vdd=vdd,
        )

        pLayer = vdd * iLayer
        eLayerFj = float(np.trapezoid(pLayer[activeMask], t[activeMask]) * 1e15) if np.any(activeMask) else 0.0
        totalEnergyFj += eLayerFj

        print(
            f"Layer {layer:<2d} | {busName:<6s} | {m['freqGhz']:10.2f} | "
            f"{m['vOutSwingV']:9.3f} | {m['vOutPeakV']:8.3f} | "
            f"{m['vOutTroughV']:10.3f} | {eLayerFj:12.2f}"
        )

    print("-" * 78)
    print(f"Total 16-neuron active-window energy: {totalEnergyFj:.2f} fJ")

    # Inspect internal 8-node nets (v1, v2, v3, vVgnd, vTail, vOut, vSrc, vCap)
    trL10 = res.neuronTraces("L1_0")
    vCapHold = float(np.mean(trL10["vCap"][(t >= 3.5e-9) & (t <= 4.9e-9)]))
    print(f"L1_0 held vCap (3.5-4.9 ns): {vCapHold:.4f} V")


def plot4x4Results(res: SimulationResult) -> None:
    """Save a 5-panel waveform figure zoomed into initial active propagation."""
    tNs = res.t * 1e9
    fig, axes = plt.subplots(5, 1, figsize=(11.5, 9.5), sharex=True, constrained_layout=True)

    trL10 = res.neuronTraces("L1_0")
    axes[0].plot(tNs, res.nodeVoltage("stimIn"), color="#264653", lw=1.4, label="stimIn (L1)")
    axes[0].plot(tNs, trL10["vCap"], color="#2a9d8f", lw=1.2, ls="--", label="L1_0 vCap (eDRAM)")
    axes[0].set_ylabel("V")
    axes[0].set_title(
        f"4x4 Larsh Neuron Array Testbench | Process={processName} | VDD={vdd:.2f} V | nIn={nActiveInputs}"
    )
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    busColors = ["#1d3557", "#2a9d8f", "#e9c46a", "#e76f51"]
    busTitles = [
        "bus1 (Layer 1 -> Layer 2)",
        "bus2 (Layer 2 -> Layer 3)",
        "bus3 (Layer 3 -> Layer 4)",
        "bus4 (Layer 4 Output)",
    ]
    for idx in range(4):
        ax = axes[idx + 1]
        ax.plot(tNs, res.nodeVoltage(f"bus{idx + 1}"), color=busColors[idx], lw=1.2)
        ax.set_ylabel("V")
        ax.set_title(busTitles[idx], fontsize=9.5, loc="left")
        ax.set_ylim(-0.12, vdd + 0.25)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (ns)")
    axes[-1].set_xlim(4.95, 5.60)

    if savePlot:
        fig.savefig(plotPath, dpi=200)
        print(f"Saved waveform plot -> {plotPath}")
    plt.close(fig)


def main() -> None:
    net = build4x4Circuit()
    print(
        f"Simulating 4x4 Larsh Neuron Array ({processName}, VDD={vdd:.2f} V, "
        f"nIn={nActiveInputs}, tStop={tStop * 1e9:.1f} ns, dt={dt * 1e12:.2f} ps, "
        f"backend={backend}, method={method})..."
    )
    t0 = time.time()
    res = net.simulate(
        tStop=tStop,
        dt=dt,
        backend=backend,
        method=method,
        recordStride=recordStride,
    )
    print(f"Simulation finished in {time.time() - t0:.2f} s ({len(res.t)} recorded samples).")
    summarize4x4(res)
    plot4x4Results(res)


if __name__ == "__main__":
    main()
