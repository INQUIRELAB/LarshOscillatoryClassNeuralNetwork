#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Quickstart: inspect all four passive exterior wiring families of the 13T+1C cell."""

from __future__ import annotations

from larshNeuron.families import (
    MemoryMode,
    RcSynapseTile,
    RingAcCoupledTile,
    SharedBusCrossbar,
    TemporalTSummerTile,
)


def main() -> None:
    tiles = [
        (
            "Family 1 (Shared-Bus Crossbar)",
            SharedBusCrossbar(
                inFeatures=64,
                outFeatures=32,
                memoryMode=MemoryMode.modeBLiveAc,
                differential26t=True,
                useDivNorm=True,
                vdd=0.75,
            ),
        ),
        (
            "Family 2 (Passive RC Synapse)",
            RcSynapseTile(
                inFeatures=64,
                outFeatures=32,
                rSynOhm=50.0e3,
                cSynF=6.0e-15,
                duplexAmFeedback=True,
                memoryMode=MemoryMode.modeAHold,
                differential26t=True,
                vdd=0.75,
            ),
        ),
        (
            "Family 3 (Ring AC-Coupled Ising/EP)",
            RingAcCoupledTile(
                numOscillators=64,
                rCoupOhm=36.0e3,
                cCoupF=20.0e-15,
                gBudgetUs=180.0,
                shilLock2To1=True,
                z3PhaseGeometry="ferromagnetic",
                vdd=0.90,
            ),
        ),
        (
            "Family 4 (Temporal T-Summer AoA)",
            TemporalTSummerTile(
                numUnits=7,
                fInGhz=25.0,
                vTh1=0.34,
                vdd=0.90,
            ),
        ),
    ]

    print(f"{'Tile':<36s} | {'Mode':<12s} | {'VDD (V)':>7s} | {'Core T':>8s} | {'Caps':>6s} | {'D=16 Tiles':>10s}")
    print("-" * 92)
    for label, tile in tiles:
        bd = tile.coreTransistorBreakdown()
        cfg = tile.operatingConfig
        print(
            f"{label:<36s} | {tile.memoryMode.value:<12s} | {cfg.vdd:7.2f} | "
            f"{bd['coreTransistors']:8d} | {bd['numCapacitors']:6d} | {bd['numD16Tiles']:10d}"
        )
        if hasattr(tile, "extraPassives"):
            print(f"    passives: {tile.extraPassives()}")


if __name__ == "__main__":
    main()
