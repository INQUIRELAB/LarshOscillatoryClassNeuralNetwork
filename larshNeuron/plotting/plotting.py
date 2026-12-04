# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Diagnostic and network visualization utilities for ``larshNeuron``.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt

from ..core.circuit import SimulationResult


def plotNeuron(
    result: SimulationResult,
    neuron: Union[str, int] = 0,
    tWindowNs: Optional[tuple[float, float]] = None,
    savePath: Optional[str] = None,
):
    """Plot all 8 internal logical nets and supply current for one Larsh Neuron."""
    tr = result.neuronTraces(neuron)
    tNs = tr["t"] * 1e9

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(tNs, tr["v1"], label="v1 (net1)", lw=1.2)
    axes[0].plot(tNs, tr["v2"], label="v2 (net2)", lw=1.2)
    axes[0].plot(tNs, tr["v3"], label="v3 (net9)", lw=1.2)
    axes[0].set_ylabel("Ring Nets (V)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(tNs, tr["vOut"], label="vOut (net26)", lw=1.6, color="C3")
    axes[1].plot(tNs, tr["vSrc"], label="vSrc (net15)", lw=1.1, ls="--", color="C4")
    axes[1].plot(tNs, tr["vStim"], label="vStim (net43)", lw=1.0, ls=":", color="k")
    axes[1].set_ylabel("Output / Stim (V)")
    axes[1].legend(loc="upper right", ncol=3, fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(tNs, tr["vVgnd"], label="vVgnd (net8)", lw=1.2, color="C0")
    axes[2].plot(tNs, tr["vTail"], label="vTail (net10)", lw=1.2, color="C1")
    axes[2].plot(tNs, tr["vCap"], label="vCap (net4)", lw=1.2, color="C2")
    axes[2].set_ylabel("Stacked Tail / DRAM (V)")
    axes[2].legend(loc="upper right", ncol=3, fontsize=9)
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(tNs, tr["iVdd"] * 1e6, label="I_VDD (uA)", lw=1.2, color="C5")
    axes[3].set_ylabel("Supply Current (uA)")
    axes[3].set_xlabel("Time (ns)")
    axes[3].legend(loc="upper right", fontsize=9)
    axes[3].grid(True, alpha=0.3)

    if tWindowNs is not None:
        axes[-1].set_xlim(tWindowNs)

    nm = neuron if isinstance(neuron, str) else result.neuronNames[neuron]
    fig.suptitle(f"Larsh Neuron [{result.processName}] - Neuron {nm}", fontweight="bold")
    fig.tight_layout()
    if savePath:
        fig.savefig(savePath, dpi=200, bbox_inches="tight")
    return fig, axes


def plotNetworkOutputs(
    result: SimulationResult,
    neurons: Optional[Sequence[Union[str, int]]] = None,
    nodes: Optional[Sequence[str]] = None,
    tWindowNs: Optional[tuple[float, float]] = None,
    savePath: Optional[str] = None,
):
    """Plot output spike trains across a multi-neuron circuit or neural layer."""
    nList = list(result.neuronNames) if neurons is None else list(neurons)
    ndList = [] if nodes is None else list(nodes)
    total = len(ndList) + len(nList)
    fig, axes = plt.subplots(total, 1, figsize=(11, max(3.0, 2.0 * total)), sharex=True, squeeze=False)
    axes = axes.ravel()
    tNs = result.t * 1e9

    k = 0
    for nd in ndList:
        axes[k].plot(tNs, result.nodeVoltage(nd), color="k", lw=1.4, label=f"Node {nd}")
        axes[k].set_ylabel("V")
        axes[k].legend(loc="upper right", fontsize=9)
        axes[k].grid(True, alpha=0.3)
        k += 1

    for nm in nList:
        tr = result.neuronTraces(nm)
        labelNm = nm if isinstance(nm, str) else result.neuronNames[nm]
        axes[k].plot(tNs, tr["vOut"], lw=1.3, color="C3", label=f"{labelNm} vOut")
        axes[k].set_ylabel("V")
        axes[k].legend(loc="upper right", fontsize=9)
        axes[k].grid(True, alpha=0.3)
        k += 1

    if tWindowNs is not None:
        axes[-1].set_xlim(tWindowNs)
    axes[-1].set_xlabel("Time (ns)")
    fig.suptitle(f"Larsh Neuron Network [{result.processName}]", fontweight="bold")
    fig.tight_layout()
    if savePath:
        fig.savefig(savePath, dpi=200, bbox_inches="tight")
    return fig, axes
