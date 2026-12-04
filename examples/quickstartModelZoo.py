#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Quickstart: browse the Larsh Neuron model zoo, presets, and evaluation tiers."""

from __future__ import annotations

from larshNeuron.families import hasTorch
from larshNeuron.models import buildModel, listModels
from larshNeuron.nn import estimateTransistorCount


def main() -> None:
    specs = listModels()
    print(f"Registered models ({len(specs)} total):")
    for spec in specs:
        fams = ",".join(spec.families)
        modes = ",".join(spec.memoryModes)
        print(
            f"  {spec.code:<10s} | {spec.kind:<6s} | {spec.className:<18s} | "
            f"stdT={spec.standardTransistors:6d} | families={fams} | modes={modes}"
        )

    if not hasTorch:
        print("\nPyTorch is not installed; install `torch` to instantiate models via buildModel().")
        return

    sampleModels = ("M2", "M2C", "M3", "H2", "LarshOmni")
    presets = ("micro", "compact", "standard", "wide")

    print("\nComplexity preset sweep (active core transistors):")
    header = f"{'Model':<10s} | " + " | ".join(f"{p:>10s}" for p in presets) + " | memoryMode"
    print(header)
    print("-" * len(header))
    for code in sampleModels:
        counts = []
        memMode = ""
        for preset in presets:
            model = buildModel(code, inputDim=64, numClasses=10, complexity=preset)
            bd = estimateTransistorCount(model, includeBreakdown=True)
            counts.append(f"{bd['coreTransistors']:10d}")
            memMode = model.memoryMode.value
        print(f"{code:<10s} | " + " | ".join(counts) + f" | {memMode}")

    # Toggle evaluation tier between Tier-1 calibrated surrogate and Tier-2 8-node ODE
    demo = buildModel("M2", inputDim=64, numClasses=10, complexity="micro", evalTier="tier1Surrogate")
    print(f"\nDemo M2 initial evalTier : {demo.evalTier.value}")
    demo.setEvalTier("tier2Ode")
    print(f"Demo M2 switched evalTier: {demo.evalTier.value}")
    demo.setEvalTier("tier1Surrogate")
    print(f"Demo M2 restored evalTier: {demo.evalTier.value}")


if __name__ == "__main__":
    main()
