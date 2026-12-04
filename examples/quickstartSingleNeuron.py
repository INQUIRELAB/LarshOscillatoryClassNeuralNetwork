#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Quickstart: simulate a single 13T+1C 16 nm FinFET Larsh Neuron in 8-node ODE."""

from __future__ import annotations

from larshNeuron.core.circuit import Circuit, pulse
from larshNeuron.core.metrics import analyzeNeuronWaveform


def main() -> None:
    vdd = 0.90
    vbias = 0.50
    vDramWeight = 0.85

    ckt = Circuit(
        process="16nmFINFET",
        vdd=vdd,
        vbias=vbias,
        dynamicDram=False,
        quiescentIc=True,
    )

    stimWf = pulse(vHigh=0.90, delay=1.0e-9, width=4.0e-9, rise=10e-12, fall=10e-12)
    ckt.addStimulus("stimIn", stimWf)
    ckt.addNeuron("N0", inp="stimIn", out="vOutNode", vDram=vDramWeight)

    result = ckt.simulate(
        tStop=6.0e-9,
        dt=0.25e-12,
        method="trbdf2",
        backend="numba",
        recordStride=4,
    )

    # Built-in convenience wrapper on SimulationResult
    mBuiltIn = result.metrics("N0")

    # Equivalent direct call to analyzeNeuronWaveform using extracted traces
    traces = result.neuronTraces("N0")
    mDirect = analyzeNeuronWaveform(
        t=traces["t"],
        vOut=traces["vOut"],
        iVdd=traces["iVdd"],
        vStim=traces["vStim"],
        vdd=vdd,
        vCap=traces["vCap"],
    )

    print("Single 13T+1C Larsh Neuron (16nmFINFET, 8-node ODE)")
    print(f"  VDD / Vbias / Vdram : {vdd:.2f} V / {vbias:.2f} V / {vDramWeight:.2f} V")
    print(f"  Spike count         : {int(mBuiltIn['spikeCount'])} (full-swing: {int(mBuiltIn['fullSwingSpikeCount'])})")
    print(f"  Frequency           : {mDirect['freqGhz']:.2f} GHz")
    print(f"  Output peak / trough: {mDirect['vOutPeakV']:.3f} V / {mDirect['vOutTroughV']:.3f} V (swing {mDirect['vOutSwingV']:.3f} V)")
    print(f"  Energy per spike    : {mDirect['epsFj']:.3f} fJ")
    print(f"  Standby power       : {mDirect['pStandbyNw']:.2f} nW")


if __name__ == "__main__":
    main()
