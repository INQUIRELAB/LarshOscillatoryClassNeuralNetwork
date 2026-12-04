# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Benchmark dataset loaders and reproducible CLI evaluation drivers."""

from __future__ import annotations

from .datasets import (
    applyBipolarNoise,
    applyContrastShift,
    applySharedPatchFrontendSurr,
    buildCompositional2x2Scenes,
    buildDct2Matrix,
    buildFft2ComplexMatrix,
    buildSharedPatchFrontendWeights,
    buildSplitContinualTasks,
    dataDir,
    digitClassNames,
    downsample28To8,
    downsampleSquare,
    ensureDirs,
    extractDct2Features,
    extractFft2Complex,
    extractPatches4x4,
    extractQuadrants4x16,
    fashionClassNames,
    generateAoaWaveforms,
    generateEqualRmsPulses,
    load2dManifolds,
    loadSpokenVowels,
    loadVisionDataset,
    passiveAvgPool2x2,
    resultsDir,
    romera7Vowels,
    standardizeSplit,
)

__all__ = [
    "applyBipolarNoise",
    "applyContrastShift",
    "applySharedPatchFrontendSurr",
    "buildCompositional2x2Scenes",
    "buildDct2Matrix",
    "buildFft2ComplexMatrix",
    "buildSharedPatchFrontendWeights",
    "buildSplitContinualTasks",
    "dataDir",
    "digitClassNames",
    "downsample28To8",
    "downsampleSquare",
    "ensureDirs",
    "extractDct2Features",
    "extractFft2Complex",
    "extractPatches4x4",
    "extractQuadrants4x16",
    "fashionClassNames",
    "generateAoaWaveforms",
    "generateEqualRmsPulses",
    "load2dManifolds",
    "loadSpokenVowels",
    "loadVisionDataset",
    "passiveAvgPool2x2",
    "resultsDir",
    "romera7Vowels",
    "standardizeSplit",
]
