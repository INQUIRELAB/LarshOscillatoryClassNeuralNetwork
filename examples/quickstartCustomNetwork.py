#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Quickstart: compose a custom mixed-layer network and inspect transistor counts."""

from __future__ import annotations

from larshNeuron.families import hasTorch
from larshNeuron.nn import (
    LarshDiff26tAct,
    LarshDivNorm,
    LarshMod6Linear,
    composeNetwork,
    estimateTransistorCount,
)


def main() -> None:
    if not hasTorch:
        print("PyTorch is not installed; skipping tensor forward pass.")
        dims = [64, 32, 10]
        bd = estimateTransistorCount(dims, differential26t=True, includeBreakdown=True)
        print(f"Analytical count for dense {dims} (26T diff): {bd['coreTransistors']} active transistors")
        return

    import torch

    net = composeNetwork(
        [
            LarshMod6Linear(64, 32, vdd=0.75, differential26t=True),
            LarshDiff26tAct(vdd=0.75),
            LarshDivNorm(targetRms=0.55, vdd=0.75),
            LarshMod6Linear(32, 10, vdd=0.75, differential26t=True),
        ],
        name="demoMixedSpecNet",
    )
    net.eval()

    xDummy = torch.randn(8, 64) * 0.4
    with torch.no_grad():
        logits = net(xDummy)

    breakdown = estimateTransistorCount(net, includeBreakdown=True)
    print(f"Network name        : {net.name}")
    print(f"Input -> Output     : {tuple(xDummy.shape)} -> {tuple(logits.shape)}")
    print(f"Core transistors    : {breakdown['coreTransistors']}")
    print(f"Explicit 10 fF caps : {breakdown['numCapacitors']}")
    print(f"Total D=16 tiles    : {breakdown['numD16Tiles']}")
    print(f"Total MACs          : {breakdown['numMacs']}")
    print("Per-layer breakdown :")
    for entry in breakdown["perLayer"]:
        print(f"  - {entry['name']:<16s} coreT={entry['coreTransistors']:5d}  tiles={entry['numD16Tiles']:4d}")


if __name__ == "__main__":
    main()
