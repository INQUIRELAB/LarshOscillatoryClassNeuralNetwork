# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Canonical registry of all 11 pure and 6 hybrid Larsh Neuron architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from ..families.baseFamily import (
    EvalTier,
    MemoryMode,
    WiringFamily,
    normalizeWiringFamily,
    requireTorch,
)

complexityPresets: Tuple[str, ...] = ("micro", "compact", "standard", "wide", "deep")


def _normKey(text: str) -> str:
    return str(text).strip().lower().replace("_", "").replace("-", "").replace(" ", "")


@dataclass(frozen=True)
class ModelSpec:
    """Immutable metadata entry describing a registered Larsh Neuron architecture."""

    code: str
    className: str
    displayName: str
    kind: str
    families: Tuple[str, ...]
    memoryModes: Tuple[str, ...]
    learningRule: str
    inputModality: str
    defaultInputDim: int
    defaultNumClasses: int
    defaultVdd: float
    differential26t: bool
    standardTransistors: int
    standardNote: str
    description: str
    aliases: Tuple[str, ...] = ()

    def toDict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "className": self.className,
            "displayName": self.displayName,
            "kind": self.kind,
            "families": list(self.families),
            "memoryModes": list(self.memoryModes),
            "learningRule": self.learningRule,
            "inputModality": self.inputModality,
            "defaultInputDim": self.defaultInputDim,
            "defaultNumClasses": self.defaultNumClasses,
            "defaultVdd": self.defaultVdd,
            "differential26t": self.differential26t,
            "standardTransistors": self.standardTransistors,
            "standardNote": self.standardNote,
            "description": self.description,
            "aliases": list(self.aliases),
        }


_F1 = WiringFamily.family1SharedBus.value
_F2 = WiringFamily.family2RcSynapse.value
_F3 = WiringFamily.family3RingCoupled.value
_F4 = WiringFamily.family4TemporalT.value
_MA = MemoryMode.modeAHold.value
_MB = MemoryMode.modeBLiveAc.value

_MODEL_SPECS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        code="M1",
        className="LarshRateNet",
        displayName="Larsh-Rate",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MA,),
        learningRule="Rate readout (backprop-free)",
        inputModality="spectral",
        defaultInputDim=32,
        defaultNumClasses=10,
        defaultVdd=0.90,
        differential26t=False,
        standardTransistors=260,
        standardNote="32 -> 10 single-ended 13T Mod-6 rate readout (2 * 10 * 13T)",
        description="Single-ended 13T FM rate-coded baseline without differential pairing or hidden layers.",
        aliases=("m1", "larshrate", "m1larshrate"),
    ),
    ModelSpec(
        code="M2",
        className="LarshSpecNet",
        displayName="Larsh-SpecNet",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MB,),
        learningRule="ODE-calibrated surrogate gradient",
        inputModality="spectral",
        defaultInputDim=128,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=80912,
        standardNote="128 -> 256 -> 64 -> 10 differential 26T (54,288T when inputDim=64)",
        description="Dense Mod-6 D=16 multi-tone wave-mixing network with 0-T divisive normalization and passive linear skip wires.",
        aliases=("m2", "specnet", "larshspecnet", "m2specnet", "specnetv2"),
    ),
    ModelSpec(
        code="M2C",
        className="LarshConvSpecNet",
        displayName="Larsh-ConvSpecNet",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MB,),
        learningRule="ODE-calibrated DW/PW surrogate gradient",
        inputModality="image28",
        defaultInputDim=28,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=98592,
        standardNote="3-stage c1=32, c2=64, c3=96, s1=3, hFc=128 time-muxed 26T (0-T 2x2 avgpool)",
        description="Compact D=16 depthwise/pointwise convolutional spectral network using passive 4-wire 2x2 average pooling.",
        aliases=("m2c", "convspec", "convspecnet", "larshconvspecnet", "m2cconvspecnet"),
    ),
    ModelSpec(
        code="M3",
        className="LarshDuplexNet",
        displayName="Larsh-Duplex",
        kind="pure",
        families=(_F2,),
        memoryModes=(_MA,),
        learningRule="Full-duplex FM/AM Direct Feedback Alignment",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=15392,
        standardNote="64 -> 128 -> 10 differential 26T with orthogonal AM feedback broadcast",
        description="Backpropagation-free dual-channel network carrying forward FM rates and orthogonal backward AM error on vbias (M9).",
        aliases=("m3", "duplex", "duplexprop", "larshduplex", "m3duplex"),
    ),
    ModelSpec(
        code="M4",
        className="LarshWalshMgdNet",
        displayName="Larsh-WalshMGD",
        kind="pure",
        families=(_F2,),
        memoryModes=(_MB,),
        learningRule="Orthogonal Walsh-Hadamard FDM-MGD",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=3848,
        standardNote="64 -> 32 -> 10 differential 26T (7,696T at wide preset H=64)",
        description="Forward-only model-free perturbative gradient network using centered orthogonal Walsh-Hadamard probes.",
        aliases=("m4", "walshmgd", "fdmmgd", "liveheal", "larshwalshmgd", "larshliveheal"),
    ),
    ModelSpec(
        code="M5",
        className="LarshEquilibNet",
        displayName="Larsh-Equilib",
        kind="pure",
        families=(_F3,),
        memoryModes=(_MA,),
        learningRule="Symmetric +/-beta Kuramoto Equilibrium Propagation",
        inputModality="spectral",
        defaultInputDim=24,
        defaultNumClasses=10,
        defaultVdd=0.90,
        differential26t=False,
        standardTransistors=442,
        standardNote="24 + 10 coupled 13T ring oscillators under constant nodal conductance budget",
        description="Pure Family 3 reciprocal v1/v2 AC-coupled oscillator array relaxed via local Equilibrium Propagation.",
        aliases=("m5", "equilib", "oimep", "larshequilib", "m5equilib"),
    ),
    ModelSpec(
        code="M6",
        className="LarshSpectralFfNet",
        displayName="Larsh-SpectralFF",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MA,),
        learningRule="Local Forward-Forward goodness (3f0)",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=56576,
        standardNote="3-layer [128, 128, 64] with 10-class overlay (66,560T at wide preset [512])",
        description="Strictly local layerwise Forward-Forward network separated by 0-T divisive normalization without inter-layer backprop.",
        aliases=("m6", "spectralff", "ff", "larshspectralff", "m6spectralff"),
    ),
    ModelSpec(
        code="M7",
        className="LarshPhaseNet",
        displayName="Larsh-PhaseNet",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MA,),
        learningRule="Analytical Adler PhaseProp",
        inputModality="complexFft",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.90,
        differential26t=True,
        standardTransistors=92352,
        standardNote="64 -> 48 -> 10 complex 26T 4-quadrant phase cells (3,552 * 26T)",
        description="Complex-valued polar network using 26T +/- polarity switching within the 1:1 VDD-locked Adler phase window.",
        aliases=("m7", "phasenet", "phaseprop", "larshphasenet", "m7phasenet"),
    ),
    ModelSpec(
        code="M8",
        className="LarshVsaNet",
        displayName="Larsh-VSA",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MB,),
        learningRule="Bipolar RFF + OnlineHD bundling",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=False,
        standardTransistors=16640,
        standardNote="hyperDim=2048 bare 13T similarity readout (33,280T at wide hyperDim=4096)",
        description="Single-pass holographic vector-symbolic associative memory with optional additive OnlineHD refinement.",
        aliases=("m8", "vsa", "onlinehd", "larshvsa", "m8vsa"),
    ),
    ModelSpec(
        code="M9",
        className="LarshReward3fNet",
        displayName="Larsh-Reward3F",
        kind="pure",
        families=(_F1,),
        memoryModes=(_MB,),
        learningRule="Three-factor scalar reward Hebbian",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=3848,
        standardNote="64 -> 32 -> 10 differential 26T (1,040T micro linear, 7,696T wide H=64)",
        description="Global scalar-reward bandit network exploiting M10-M12 series-stacked tail and M9 vbias gating.",
        aliases=("m9", "reward3f", "larshreward3f", "m9reward3f"),
    ),
    ModelSpec(
        code="M10",
        className="LarshJeffressNet",
        displayName="Larsh-Jeffress",
        kind="pure",
        families=(_F4,),
        memoryModes=(_MA,),
        learningRule="Closed-loop v1-Adler STDP delay tuning",
        inputModality="temporalLag",
        defaultInputDim=1,
        defaultNumClasses=2,
        defaultVdd=0.90,
        differential26t=False,
        standardTransistors=52,
        standardNote="Single 4-cell (XD0, XD1, XCOINC, XOUT) 52T coincidence unit with 200.4 kOhm T-summer",
        description="Picosecond temporal coincidence detector using weak 25 GHz v1 AC injection and passive T-summer isolation.",
        aliases=("m10", "jeffress", "larshjeffress", "m10jeffress"),
    ),
    ModelSpec(
        code="H1",
        className="VsaDuplexNet",
        displayName="Larsh-VSA-Duplex",
        kind="hybrid",
        families=(_F1, _F2),
        memoryModes=(_MA, _MB),
        learningRule="VSA 1-shot init + DuplexProp DFA",
        inputModality="spectral",
        defaultInputDim=32,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=1092,
        standardNote="32 -> 16 -> 10 differential 26T (1,924T when inputDim=64)",
        description="Cross-family low-shot hybrid warm-starting a Family 2 DuplexProp readout with Family 1 VSA centroids.",
        aliases=("h1", "vsaduplex", "larshvsaduplex", "h1vsaduplex"),
    ),
    ModelSpec(
        code="H2",
        className="SpectralEpNet",
        displayName="Larsh-Spectral-EP",
        kind="hybrid",
        families=(_F1, _F3),
        memoryModes=(_MA, _MB),
        learningRule="Family 1 encoder + Family 3 OIM-EP",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=3874,
        standardNote="64 -> 32 F1 26T bottleneck (3,328T) + 32 -> 10 F3 13T OIM-EP (546T)",
        description="Compresses spectral inputs via a Family 1 Mod-6 bottleneck before reciprocal Family 3 Kuramoto EP classification.",
        aliases=("h2", "spectralep", "larshspectralep", "h2spectralep"),
    ),
    ModelSpec(
        code="H3",
        className="IsingSpecNet",
        displayName="Larsh-Ising-SpecNet",
        kind="hybrid",
        families=(_F3, _F1),
        memoryModes=(_MA, _MB),
        learningRule="2:1 SHIL anneal + 0-T XERR + surrogate",
        inputModality="bipolarGrid",
        defaultInputDim=32,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=1924,
        standardNote="8x8 Ising grid (832T = 13T/spin) + 0-T XERR + 32 -> 16 -> 10 SpecNet (1,092T)",
        description="Pairs an annealed Family 3 Ising MRF denoiser and 0-T anti-phase anomaly gate with a Family 1 SpecNet classifier.",
        aliases=("h3", "isingspec", "isingspecnet", "larshisingspecnet", "h3isingspec"),
    ),
    ModelSpec(
        code="H4",
        className="ContinualHealNet",
        displayName="Larsh-Continual-Heal",
        kind="hybrid",
        families=(_F1, _F2),
        memoryModes=(_MA, _MB),
        learningRule="10 fF eDRAM Fisher-EWC + FDM-MGD healing",
        inputModality="spectral",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=16432,
        standardNote="64 -> 128 -> 10 26T backbone (15,392T) + 128 -> 10 13T VSA head (1,040T)",
        description="Continual-learning and mismatch-healing hybrid uniting selective eDRAM Fisher-EWC, VSA prototypes, and online healing.",
        aliases=("h4", "continualheal", "contheal", "larshcontinualheal", "h4continualheal"),
    ),
    ModelSpec(
        code="H5",
        className="ChronoSpaceNet",
        displayName="Larsh-ChronoSpace",
        kind="hybrid",
        families=(_F1, _F4),
        memoryModes=(_MA, _MB),
        learningRule="Multi-domain spectral + STDP delay",
        inputModality="multimodal",
        defaultInputDim=10,
        defaultNumClasses=7,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=1378,
        standardNote="10 -> 25 -> 7 F1 formant SpecNet (1,014T) + 7-bin F4 Jeffress AoA bank (364T)",
        description="Native continuous-time hybrid pairing 0-T DivNorm formant classification with a multi-bin Family 4 Jeffress AoA bank.",
        aliases=("h5", "chronospace", "larshchronospace", "h5chronospace"),
    ),
    ModelSpec(
        code="LarshOmni",
        className="LarshOmniNet",
        displayName="Larsh-Omni",
        kind="hybrid",
        families=(_F1, _F2, _F3),
        memoryModes=(_MA, _MB),
        learningRule="Unified vault + noise co-training + EWC",
        inputModality="multimodal",
        defaultInputDim=64,
        defaultNumClasses=10,
        defaultVdd=0.75,
        differential26t=True,
        standardTransistors=30784,
        standardNote="64 -> 256 -> 10 unified 26T single weight vault (+832T if includeIsing=True)",
        description="Unified single-weight-vault cross-family architecture combining 0-T DivNorm, XERR templates, VSA prototypes, and optional Ising denoising.",
        aliases=("larshomni", "larshomninet", "omni", "larshomniv2"),
    ),
)

_SPEC_BY_KEY: Dict[str, ModelSpec] = {}
for _spec in _MODEL_SPECS:
    for _token in (_spec.code, _spec.className, _spec.displayName, *_spec.aliases):
        _SPEC_BY_KEY[_normKey(_token)] = _spec


def listModels(
    family: Optional[Union[str, WiringFamily]] = None,
    kind: Optional[str] = None,
) -> List[ModelSpec]:
    """List registered ``ModelSpec`` entries, optionally filtered by family or kind."""
    famFilter = normalizeWiringFamily(family).value if family is not None else None
    kindFilter = str(kind).strip().lower() if kind is not None else None
    if kindFilter is not None and kindFilter not in ("pure", "hybrid"):
        raise ValueError(f"kind must be 'pure', 'hybrid', or None, got {kind!r}.")

    result: List[ModelSpec] = []
    for spec in _MODEL_SPECS:
        if famFilter is not None and famFilter not in spec.families:
            continue
        if kindFilter is not None and spec.kind != kindFilter:
            continue
        result.append(spec)
    return result


def getModelSpec(modelName: str) -> ModelSpec:
    """Look up a ``ModelSpec`` by short code (``'M2C'``), class name, or display alias."""
    key = _normKey(modelName)
    spec = _SPEC_BY_KEY.get(key)
    if spec is None:
        valid = [s.code for s in _MODEL_SPECS]
        raise KeyError(f"Unknown model {modelName!r}. Registered codes: {valid}.")
    return spec


def buildModel(
    modelName: str,
    inputDim: int = 64,
    numClasses: int = 10,
    width: Optional[int] = None,
    depth: Optional[int] = None,
    complexity: str = "standard",
    evalTier: Union[str, EvalTier] = "tier1Surrogate",
    **kwargs: Any,
) -> Any:
    """Instantiate any registered pure or hybrid Larsh Neuron model.

    Parameters
    ----------
    modelName : str
        Short code (``'M1'``..``'M10'``, ``'M2C'``, ``'H1'``..``'H5'``, ``'LarshOmni'``),
        class name (e.g. ``'LarshConvSpecNet'``), or display alias (``'Larsh-Omni'``).
    inputDim : int
        Input feature dimension (ignored for ``M2C`` unless passed as ``imageSize`` kwarg,
        and ignored for ``M10`` which uses scalar picosecond lags).
    numClasses : int
        Number of output classes.
    width : int, optional
        Override primary hidden layer width / channel count / hypervector dim / bin count.
    depth : int, optional
        Override hidden layer count (or convolutional stage count ``1..3`` for ``M2C``).
    complexity : str
        One of ``'micro'``, ``'compact'``, ``'standard'``, ``'wide'``, ``'deep'``.
    evalTier : str or EvalTier
        ``'tier1Surrogate'`` or ``'tier2Ode'``.
    **kwargs
        Forwarded directly to the underlying model constructor (e.g. ``vdd``,
        ``differential26t``, ``fmCal``, ``numBins``, ``gridSize``, ``latentDim``).
    """
    spec = getModelSpec(modelName)
    requireTorch(spec.className)
    compKey = str(complexity).strip().lower()
    if compKey not in complexityPresets:
        raise ValueError(
            f"Unknown complexity preset {complexity!r}. Expected one of {complexityPresets}."
        )

    from . import hybridModels, pureModels

    cls = getattr(pureModels, spec.className, None) or getattr(hybridModels, spec.className)
    common = dict(
        width=width,
        depth=depth,
        complexity=compKey,
        evalTier=evalTier,
        **kwargs,
    )
    if spec.code == "M2C":
        return cls(numClasses=numClasses, **common)
    if spec.code == "M10":
        return cls(**common)
    return cls(inputDim=inputDim, numClasses=numClasses, **common)


__all__ = [
    "complexityPresets",
    "ModelSpec",
    "listModels",
    "getModelSpec",
    "buildModel",
]
