#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Topology verification script exercising larshNeuron process, node-level circuit,
and neural-layer APIs:
  1. Process registry and custom process override API
  2. 3-neuron cascade (N1 -> N2 -> N3)
  3. 2-to-1 shared-bus fan-in (physical KCL phase interference)
  4. 3-layer spiking neural network (4 -> 8 -> 2) via addInputLayer / addLayer / connectLayers

Saves topology summary figure to validation/plots/circuitTopologies.png.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import larshNeuron as ln

plotDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")


def testCircuitTopologies() -> None:
    os.makedirs(plotDir, exist_ok=True)

    proc = ln.getProcess("16nmFINFET")
    procLowVth = proc.withOverrides(
        name="16nmFINFET_LowVth",
        nmosVthShift=-0.025,
        pmosVthShift=-0.025,
    )
    ln.registerProcess(procLowVth, overwrite=True)
    assert "16nmFINFET" in ln.listProcesses()
    assert "16nmFINFET_LowVth" in ln.listProcesses()
    print(f"[Process API] Registered processes: {ln.listProcesses()}")

    casc = ln.Circuit(process="16nmFINFET", vdd=0.90)
    casc.addStimulus("in0", ln.pulse(0.90, delay=0.5e-9, width=2.0e-9))
    casc.addNeuron("N1", inp="in0", out="n1", vDram=0.80)
    casc.addNeuron("N2", inp="n1", out="n2", vDram=0.75)
    casc.addNeuron("N3", inp="n2", out="n3", vDram=0.70)
    resCasc = casc.simulate(tStop=3.0e-9, dt=0.25e-12, backend="numba", recordStride=2)
    print("\n[3-Neuron Cascade]")
    for nm, m in resCasc.summary().items():
        print(
            f"  {nm}: Freq={m['freqGhz']:.2f} GHz, EPS={m['epsFj']:.4f} fJ, "
            f"Swing={m['vOutSwingV']:.3f} V"
        )

    bus = ln.Circuit(process="16nmFINFET", vdd=0.90)
    bus.addStimulus("s1", ln.pulse(0.90, delay=0.4e-9, width=2.0e-9))
    bus.addStimulus("s2", ln.pulse(0.85, delay=0.6e-9, width=1.8e-9))
    bus.addNeuron("DrvA", inp="s1", out="shared_bus", vDram=0.85)
    bus.addNeuron("DrvB", inp="s2", out="shared_bus", vDram=0.60)
    bus.addNeuron("Rcv", inp="shared_bus", out="bus_out", vDram=0.80)
    resBus = bus.simulate(tStop=3.0e-9, dt=0.25e-12, backend="numba", recordStride=2)
    print("\n[Shared-Bus Fan-In]")
    for nm, m in resBus.summary().items():
        print(f"  {nm}: Freq={m['freqGhz']:.2f} GHz, Swing={m['vOutSwingV']:.3f} V")

    snn = ln.Circuit(process="16nmFINFET", vdd=0.90)
    lIn = snn.addInputLayer(
        "input",
        size=4,
        stimuli=[
            ln.pulse(0.90, delay=0.3e-9, width=2.0e-9),
            ln.pulse(0.80, delay=0.3e-9, width=2.0e-9),
            ln.pulse(0.70, delay=0.3e-9, width=2.0e-9),
            ln.pulse(0.60, delay=0.3e-9, width=2.0e-9),
        ],
    )
    lHid = snn.addLayer("hidden", size=8, vDram=np.linspace(0.60, 0.90, 8))
    lOut = snn.addLayer("output", size=2, vDram=[0.85, 0.65])
    snn.connectLayers(lIn, lHid, connectivity="dense", mode="weightedSynapse")
    snn.connectLayers(lHid, lOut, connectivity="dense", mode="weightedSynapse")
    resSnn = snn.simulate(tStop=2.8e-9, dt=0.25e-12, backend="numba", recordStride=2)
    print("\n[3-Layer SNN (4 -> 8 -> 2)]")
    for nm in lOut.neuronNames:
        m = resSnn.metrics(nm)
        print(
            f"  {nm}: Freq={m['freqGhz']:.2f} GHz, EPS={m['epsFj']:.4f} fJ, "
            f"Spikes={int(m['spikeCount'])}"
        )

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=False)
    tC = resCasc.t * 1e9
    axes[0].plot(tC, resCasc.neuronTraces("N1")["vOut"], label="N1 (vDram=0.80V)", lw=1.1)
    axes[0].plot(tC, resCasc.neuronTraces("N2")["vOut"] + 1.05, label="N2 (+1.05V offset)", lw=1.1)
    axes[0].plot(tC, resCasc.neuronTraces("N3")["vOut"] + 2.10, label="N3 (+2.10V offset)", lw=1.1)
    axes[0].set_xlim(0.45, 1.15)
    axes[0].set_ylabel("Cascade V (V)")
    axes[0].set_title("3-Neuron Cascade (Node-Level Circuit API)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].grid(True, alpha=0.3)

    tB = resBus.t * 1e9
    axes[1].plot(tB, resBus.nodeVoltage("shared_bus"), "k-", lw=1.2, label="shared_bus (DrvA || DrvB KCL)")
    axes[1].plot(tB, resBus.neuronTraces("Rcv")["vOut"] + 1.05, "C3-", lw=1.2, label="Rcv vOut (+1.05V offset)")
    axes[1].set_xlim(0.35, 1.35)
    axes[1].set_ylabel("Shared-Bus V (V)")
    axes[1].set_title("2-to-1 Shared-Bus KCL Fan-In & Receiver")
    axes[1].legend(loc="upper right", ncol=2, fontsize=9)
    axes[1].grid(True, alpha=0.3)

    tS = resSnn.t * 1e9
    axes[2].plot(tS, resSnn.neuronTraces("output_0")["vOut"], "C0-", lw=1.2, label="output_0 (vDram=0.85V)")
    axes[2].plot(tS, resSnn.neuronTraces("output_1")["vOut"] + 1.05, "C1-", lw=1.2, label="output_1 (vDram=0.65V, +1.05V)")
    axes[2].set_xlim(0.25, 1.25)
    axes[2].set_xlabel("Time (ns)")
    axes[2].set_ylabel("Layer Output V (V)")
    axes[2].set_title("3-Layer Spiking Neural Network (4 -> 8 -> 2 Neural-Layer API)")
    axes[2].legend(loc="upper right", ncol=2, fontsize=9)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("larshNeuron [16nmFINFET] - Circuit & Neural-Layer Topologies", fontweight="bold")
    fig.tight_layout()
    outPng = os.path.join(plotDir, "circuitTopologies.png")
    fig.savefig(outPng, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved topology plot -> {outPng}")


def main() -> None:
    testCircuitTopologies()


if __name__ == "__main__":
    main()
