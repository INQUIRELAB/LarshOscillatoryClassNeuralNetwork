# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Top-level public API for the 13T+1C Larsh Neuron ODE solver and composable NN library."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List

__version__ = "0.1.0"

from . import core
from .core import dynamics
from .core.circuit import (
    Circuit,
    LayerHandle,
    SimulationResult,
    dc,
    pulse,
    ramp,
    simulateBatch,
    simulateEnsemble,
    sine,
)
from .core.metrics import analyzeNeuronWaveform
from .core.processes import (
    CircuitParasitics,
    ProcessModel,
    TransistorParams,
    getProcess,
    idxV1,
    idxV2,
    idxV3,
    idxVcap,
    idxVout,
    idxVsrc,
    idxVtail,
    idxVvgnd,
    listProcesses,
    netNames,
    numStates,
    registerProcess,
    schematicNetNames,
)
from .gpuExt.gpuBackend import (
    clearGpuCache,
    getActiveBackend,
    getBackendInfo,
    getLastRunBackend,
    isGpuAvailable,
    setComputeDevice,
    verifyGpuIdle,
)

# Defer optional PyTorch- and Matplotlib-touching subpackages until accessed so
# pure CPU/ODE imports remain silent and avoid MKL/OpenMP DLL collisions on Windows.
_LAZY_SUBMODULES = frozenset({"families", "nn", "models", "training"})

_FAMILY_EXPORTS = frozenset({
    "CellOperatingConfig",
    "EvalTier",
    "LarshFamilyModule",
    "MemoryMode",
    "RcSynapseTile",
    "RingAcCoupledTile",
    "SharedBusCrossbar",
    "TemporalTSummerTile",
    "WiringFamily",
})

_MODEL_EXPORTS = frozenset({
    "ModelSpec",
    "buildModel",
    "complexityPresets",
    "getModelSpec",
    "listModels",
})

_NN_EXPORTS = frozenset({
    "LarshAntiPhaseError",
    "LarshConvSpecBlock",
    "LarshDepthwiseConv2d",
    "LarshDiff26tAct",
    "LarshDivNorm",
    "LarshDuplexLinear",
    "LarshFmHopfAct",
    "LarshHybridStack",
    "LarshIsingGrid",
    "LarshJeffressDelayBank",
    "LarshKuramotoEpLayer",
    "LarshMod6Conv2d",
    "LarshMod6Linear",
    "LarshPassiveAvgPool2d",
    "LarshPhaseLinear",
    "LarshPointwiseConv2d",
    "LarshSpecBlock",
    "LarshVsaBundle",
    "buildPeripheryAmortization",
    "composeNetwork",
    "countConvCoreTransistors",
    "countDenseCoreTransistors",
    "estimateTransistorCount",
})

_PLOTTING_EXPORTS = frozenset({
    "plotNeuron",
    "plotNetworkOutputs",
    "applyPublicationStyle",
    "plotCat3DrivingCurrents",
    "plotCat3PhasePortraits",
    "plotCat3ClarkeAndCylindrical",
    "plotCat4_1dContinuationAndExcitability",
    "plotCat4_2dVstimVdram",
    "plotCat4_2dVstimVdd",
    "plotCat4FloquetIprcNullclines",
    "plotCat4SpectreVsOdeParity",
    "plotFhnAtlas01GlobalBifurcation",
    "plotFhnAtlas02Nullclines2dAndWaveformMorph",
    "plotFhnAtlas03ReviewerRobustness",
})

_DYNAMICS_EXPORTS = frozenset({
    "evalSingleOdeRhs",
    "findEquilibrium",
    "computeJacobian",
    "matchEigenvaluesHungarian",
    "classifySpectrumHz",
    "continue1dEquilibria",
    "scan2dStabilityGrid",
    "computeLimitCycleFloquetAndIprc",
    "extractOdeBranchCurrents",
    "computeOdeVtcAndPotential",
    "regularizedDerivative",
    "computeClarke3Phase",
    "computeCylindricalEmbedding",
    "computeFrenetSerretGeometry",
    "extractPhysicalCycleLandmarks",
})

_LAZY_SYMBOL_MAP: Dict[str, str] = {}
for _sym in _FAMILY_EXPORTS:
    _LAZY_SYMBOL_MAP[_sym] = ".families"
for _sym in _MODEL_EXPORTS:
    _LAZY_SYMBOL_MAP[_sym] = ".models"
for _sym in _NN_EXPORTS:
    _LAZY_SYMBOL_MAP[_sym] = ".nn"


def __getattr__(name: str) -> Any:
    """Lazily expose optional subpackages (families, nn, models, training, plotting) and dynamics."""
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    targetMod = _LAZY_SYMBOL_MAP.get(name)
    if targetMod is not None:
        mod = importlib.import_module(targetMod, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "plotting":
        try:
            mod = importlib.import_module(".plotting", __name__)
        except ImportError as exc:
            raise ImportError(
                "Install matplotlib (`pip install larshNeuron[plot]`) to use plotting utilities."
            ) from exc
        globals()["plotting"] = mod
        return mod
    if name in _PLOTTING_EXPORTS:
        try:
            plotMod = importlib.import_module(".plotting", __name__)
        except ImportError as exc:
            raise ImportError(
                f"Install matplotlib (`pip install larshNeuron[plot]`) to use `{name}`."
            ) from exc
        val = getattr(plotMod, name)
        globals()[name] = val
        return val
    if name in _DYNAMICS_EXPORTS:
        val = getattr(dynamics, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(
        set(globals().keys())
        | _LAZY_SUBMODULES
        | {"plotting"}
        | _FAMILY_EXPORTS
        | _MODEL_EXPORTS
        | _NN_EXPORTS
        | _PLOTTING_EXPORTS
        | _DYNAMICS_EXPORTS
    )


__all__ = [
    "__version__",
    "core",
    "dynamics",
    "families",
    "nn",
    "models",
    "training",
    "plotting",
    "Circuit",
    "LayerHandle",
    "SimulationResult",
    "dc",
    "pulse",
    "ramp",
    "sine",
    "simulateBatch",
    "simulateEnsemble",
    "ProcessModel",
    "TransistorParams",
    "CircuitParasitics",
    "getProcess",
    "listProcesses",
    "registerProcess",
    "analyzeNeuronWaveform",
    "idxV1",
    "idxV2",
    "idxV3",
    "idxVvgnd",
    "idxVtail",
    "idxVout",
    "idxVsrc",
    "idxVcap",
    "numStates",
    "netNames",
    "schematicNetNames",
    "isGpuAvailable",
    "getActiveBackend",
    "getLastRunBackend",
    "getBackendInfo",
    "setComputeDevice",
    "clearGpuCache",
    "verifyGpuIdle",
    *sorted(_FAMILY_EXPORTS),
    *sorted(_NN_EXPORTS),
    *sorted(_MODEL_EXPORTS),
    *sorted(_PLOTTING_EXPORTS),
    *sorted(_DYNAMICS_EXPORTS),
]
