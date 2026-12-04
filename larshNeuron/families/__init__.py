# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Passive exterior wiring families differentiating the unmodified 13T+1C cell."""

from .baseFamily import (
    CellOperatingConfig,
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    capacitorsPerCell,
    defaultEdramCapF,
    defaultVbiasForVdd,
    defaultVwlForMode,
    hasTorch,
    maxVddV,
    minVddV,
    mod6TileDim,
    normalizeEvalTier,
    normalizeMemoryMode,
    normalizeWiringFamily,
    requireTorch,
    transistorsPerCell,
    transistorsPerDiffPair,
)
from .family1SharedBus import SharedBusCrossbar
from .family2RcSynapse import RcSynapseTile
from .family3RingCoupled import RingAcCoupledTile
from .family4TemporalT import TemporalTSummerTile

__all__ = [
    "WiringFamily",
    "MemoryMode",
    "EvalTier",
    "CellOperatingConfig",
    "LarshFamilyModule",
    "SharedBusCrossbar",
    "RcSynapseTile",
    "RingAcCoupledTile",
    "TemporalTSummerTile",
    "transistorsPerCell",
    "transistorsPerDiffPair",
    "capacitorsPerCell",
    "defaultEdramCapF",
    "mod6TileDim",
    "minVddV",
    "maxVddV",
    "hasTorch",
    "requireTorch",
    "defaultVbiasForVdd",
    "defaultVwlForMode",
    "normalizeWiringFamily",
    "normalizeMemoryMode",
    "normalizeEvalTier",
]
