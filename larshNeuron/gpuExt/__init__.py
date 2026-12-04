# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Optional unified AMD ROCm (HIP) / NVIDIA CUDA GPU backend for ``larshNeuron``.
"""

from .gpuBackend import (
    clearGpuCache,
    getActiveBackend,
    getBackendInfo,
    getLastRunBackend,
    isGpuAvailable,
    recordBackendUsed,
    runFmRateGpu,
    runMod6Gpu,
    setComputeDevice,
    shouldUseGpu,
    solveIndependentBatchGpu,
    solveTrbdf2BatchGpu,
    solveTrbdf2ReplicasGpu,
    verifyGpuIdle,
)

__all__ = [
    "isGpuAvailable",
    "getActiveBackend",
    "getLastRunBackend",
    "recordBackendUsed",
    "setComputeDevice",
    "getBackendInfo",
    "shouldUseGpu",
    "clearGpuCache",
    "verifyGpuIdle",
    "runMod6Gpu",
    "runFmRateGpu",
    "solveIndependentBatchGpu",
    "solveTrbdf2BatchGpu",
    "solveTrbdf2ReplicasGpu",
]
