# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Shared enums, operating configs, optional PyTorch guard, and base class for wiring families."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    hasTorch = True
    _BaseModule = nn.Module
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    hasTorch = False

    class _BaseModule:  # type: ignore[no-redef]
        """Minimal stand-in when the optional PyTorch extra is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def children(self) -> Iterable[Any]:
            return ()

        def named_children(self) -> Iterable[Any]:
            return ()


transistorsPerCell: int = 13
transistorsPerDiffPair: int = 26
capacitorsPerCell: int = 1
defaultEdramCapF: float = 10.0e-15
mod6TileDim: int = 16
minVddV: float = 0.40
maxVddV: float = 0.90


def requireTorch(feature: str = "") -> Any:
    """Return the imported torch module or raise an informative ImportError."""
    if not hasTorch or torch is None:
        detail = f" Requested by {feature}." if feature else ""
        raise ImportError(
            "Install PyTorch via `pip install larshNeuron[torch]` to use "
            f"differentiable surrogate modules.{detail}"
        )
    return torch


def defaultVbiasForVdd(vdd: float) -> float:
    """Return the calibrated nominal M9 AM/gain bias voltage (V) for a given supply."""
    if abs(vdd - 0.75) < 0.02:
        return 0.46
    if abs(vdd - 0.60) < 0.02:
        return 0.43
    if abs(vdd - 0.90) < 0.02:
        return 0.50
    return round(float(vdd) * (0.50 / 0.90), 4)


def defaultVwlForMode(memoryMode: "MemoryMode", vdd: float = 0.90) -> float:
    """Return nominal wordline voltage (V) for Mode A hold or Mode B live AC access."""
    if memoryMode == MemoryMode.modeAHold:
        return 0.0
    if abs(vdd - 0.75) < 0.02:
        return 1.15
    if abs(vdd - 0.60) < 0.02:
        return 1.05
    return 1.25


class WiringFamily(str, Enum):
    """Four passive exterior wiring families around the unmodified 13T+1C cell."""

    family1SharedBus = "family1SharedBus"
    family2RcSynapse = "family2RcSynapse"
    family3RingCoupled = "family3RingCoupled"
    family4TemporalT = "family4TemporalT"


class MemoryMode(str, Enum):
    """Access-port operating mode for the 1T1C (M11 + 10 fF C0) weight node."""

    modeAHold = "modeAHold"
    modeBLiveAc = "modeBLiveAc"


class EvalTier(str, Enum):
    """Execution backend tier: calibrated surrogate or 8-node continuous ODE."""

    tier1Surrogate = "tier1Surrogate"
    tier2Ode = "tier2Ode"


_FAMILY_ALIASES: Dict[str, WiringFamily] = {
    "family1sharedbus": WiringFamily.family1SharedBus,
    "f1": WiringFamily.family1SharedBus,
    "sharedbus": WiringFamily.family1SharedBus,
    "family1": WiringFamily.family1SharedBus,
    "family2rcsynapse": WiringFamily.family2RcSynapse,
    "f2": WiringFamily.family2RcSynapse,
    "rcsynapse": WiringFamily.family2RcSynapse,
    "family2": WiringFamily.family2RcSynapse,
    "family3ringcoupled": WiringFamily.family3RingCoupled,
    "f3": WiringFamily.family3RingCoupled,
    "ringcoupled": WiringFamily.family3RingCoupled,
    "family3": WiringFamily.family3RingCoupled,
    "family4temporalt": WiringFamily.family4TemporalT,
    "f4": WiringFamily.family4TemporalT,
    "temporalt": WiringFamily.family4TemporalT,
    "family4": WiringFamily.family4TemporalT,
}

_MODE_ALIASES: Dict[str, MemoryMode] = {
    "modeahold": MemoryMode.modeAHold,
    "modea": MemoryMode.modeAHold,
    "a": MemoryMode.modeAHold,
    "hold": MemoryMode.modeAHold,
    "modebliveac": MemoryMode.modeBLiveAc,
    "modeb": MemoryMode.modeBLiveAc,
    "b": MemoryMode.modeBLiveAc,
    "liveac": MemoryMode.modeBLiveAc,
}

_TIER_ALIASES: Dict[str, EvalTier] = {
    "tier1surrogate": EvalTier.tier1Surrogate,
    "tier1": EvalTier.tier1Surrogate,
    "t1": EvalTier.tier1Surrogate,
    "surrogate": EvalTier.tier1Surrogate,
    "tier2ode": EvalTier.tier2Ode,
    "tier2": EvalTier.tier2Ode,
    "t2": EvalTier.tier2Ode,
    "ode": EvalTier.tier2Ode,
}


def normalizeWiringFamily(value: Union[str, WiringFamily]) -> WiringFamily:
    """Convert a string alias or WiringFamily enum member into a WiringFamily."""
    if isinstance(value, WiringFamily):
        return value
    key = str(value).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[key]
    valid = [m.value for m in WiringFamily]
    raise ValueError(f"Unknown wiring family {value!r}. Expected one of {valid}.")


def normalizeMemoryMode(value: Union[str, MemoryMode]) -> MemoryMode:
    """Convert a string alias or MemoryMode enum member into a MemoryMode."""
    if isinstance(value, MemoryMode):
        return value
    key = str(value).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    valid = [m.value for m in MemoryMode]
    raise ValueError(f"Unknown memory mode {value!r}. Expected one of {valid}.")


def normalizeEvalTier(value: Union[str, EvalTier]) -> EvalTier:
    """Convert a string alias or EvalTier enum member into an EvalTier."""
    if isinstance(value, EvalTier):
        return value
    key = str(value).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in _TIER_ALIASES:
        return _TIER_ALIASES[key]
    valid = [m.value for m in EvalTier]
    raise ValueError(f"Unknown evaluation tier {value!r}. Expected one of {valid}.")


@dataclass
class CellOperatingConfig:
    """Electrical operating point for unmodified 13T+1C Larsh Neuron instances.

    Parameters
    ----------
    vdd : float
        Supply rail voltage in volts (supported range: 0.40 to 0.90 V).
    vbias : float, optional
        M9 output pull-down AM/gain bias in volts. Defaults to the calibrated
        value for ``vdd``.
    memoryMode : MemoryMode
        Mode A (``vWl = 0.0 V`` hold, ``0.45 V`` idle bitline) or Mode B
        (``vWl = 1.25 V`` transparent live AC bitline drive into M12).
    differential26t : bool
        When True, pair two 13T+1C cells differentially (26T+2C) to cancel
        even-order intermodulation distortion.
    evalTier : EvalTier
        Execution tier (``tier1Surrogate`` or ``tier2Ode``).
    tWinScale : float
        Multiplier on the nominal Mod-6 intermediate-frequency integration
        window (0.50 equals one orthogonal IF cycle at 0.75 V 26T).
    tempC : float
        Junction temperature in degrees Celsius (used for eDRAM leakage).
    processName : str
        Registered process model identifier in ``larshNeuron.core.processes``.
    """

    vdd: float = 0.75
    vbias: Optional[float] = None
    memoryMode: MemoryMode = MemoryMode.modeBLiveAc
    differential26t: bool = True
    evalTier: EvalTier = EvalTier.tier1Surrogate
    tWinScale: float = 0.50
    tempC: float = 27.0
    processName: str = "16nmFINFET"

    def __post_init__(self) -> None:
        self.vdd = float(self.vdd)
        if not (minVddV <= self.vdd <= maxVddV):
            raise ValueError(
                f"vdd={self.vdd} V is outside the validated range [{minVddV}, {maxVddV}] V."
            )
        self.memoryMode = normalizeMemoryMode(self.memoryMode)
        self.evalTier = normalizeEvalTier(self.evalTier)
        self.differential26t = bool(self.differential26t)
        self.tWinScale = float(self.tWinScale)
        if self.tWinScale <= 0.0:
            raise ValueError(f"tWinScale must be positive, got {self.tWinScale}.")
        self.tempC = float(self.tempC)
        if self.vbias is None:
            self.vbias = defaultVbiasForVdd(self.vdd)
        else:
            self.vbias = float(self.vbias)

    @property
    def vWlNominal(self) -> float:
        """Wordline bias in volts (0.0 V in Mode A; 1.25 V nominal in Mode B)."""
        return 0.0 if self.memoryMode == MemoryMode.modeAHold else 1.25

    @property
    def vWlScaled(self) -> float:
        """Supply-scaled wordline bias in volts matching the 8-node ODE presets."""
        return defaultVwlForMode(self.memoryMode, self.vdd)

    @property
    def idleBitlineV(self) -> float:
        """Mid-rail idle bitline voltage (V) minimizing M11 GIDL leakage in Mode A."""
        return 0.45

    @property
    def transistorsPerUnit(self) -> int:
        """Active transistor count per unit tile (26 for differential, 13 single-ended)."""
        return transistorsPerDiffPair if self.differential26t else transistorsPerCell

    @property
    def capacitorsPerUnit(self) -> int:
        """Explicit 10 fF eDRAM capacitor count per unit tile."""
        return 2 if self.differential26t else 1

    def toDict(self) -> Dict[str, Any]:
        """Serialize operating parameters into a plain JSON-safe dictionary."""
        return {
            "vdd": self.vdd,
            "vbias": self.vbias,
            "memoryMode": self.memoryMode.value,
            "vWlNominal": self.vWlNominal,
            "differential26t": self.differential26t,
            "evalTier": self.evalTier.value,
            "tWinScale": self.tWinScale,
            "tempC": self.tempC,
            "processName": self.processName,
        }


class LarshFamilyModule(_BaseModule):
    """Base class for all passive wiring-family tiles, nn layers, blocks, and models.

    When PyTorch is installed this class inherits from ``torch.nn.Module`` so every
    layer and model supports standard autograd execution. Without PyTorch it acts as
    a lightweight Python base supporting hardware topology inspection and transistor
    counting.
    """

    def __init__(
        self,
        wiringFamily: Union[str, WiringFamily] = WiringFamily.family1SharedBus,
        config: Optional[CellOperatingConfig] = None,
        *,
        memoryMode: Optional[Union[str, MemoryMode]] = None,
        evalTier: Optional[Union[str, EvalTier]] = None,
        vdd: Optional[float] = None,
        vbias: Optional[float] = None,
        differential26t: Optional[bool] = None,
        tWinScale: Optional[float] = None,
        tempC: Optional[float] = None,
        processName: Optional[str] = None,
    ) -> None:
        super().__init__()
        base = config if config is not None else CellOperatingConfig()
        resolvedVdd = base.vdd if vdd is None else float(vdd)
        resolvedVbias = vbias if vbias is not None else (
            base.vbias if vdd is None else defaultVbiasForVdd(resolvedVdd)
        )
        self.operatingConfig = CellOperatingConfig(
            vdd=resolvedVdd,
            vbias=resolvedVbias,
            memoryMode=base.memoryMode if memoryMode is None else normalizeMemoryMode(memoryMode),
            differential26t=base.differential26t if differential26t is None else bool(differential26t),
            evalTier=base.evalTier if evalTier is None else normalizeEvalTier(evalTier),
            tWinScale=base.tWinScale if tWinScale is None else float(tWinScale),
            tempC=base.tempC if tempC is None else float(tempC),
            processName=base.processName if processName is None else str(processName),
        )
        self.wiringFamily: WiringFamily = normalizeWiringFamily(wiringFamily)
        self.memoryMode: MemoryMode = self.operatingConfig.memoryMode
        self.evalTier: EvalTier = self.operatingConfig.evalTier

    def _iterChildFamilyModules(self) -> List[tuple]:
        """Yield direct ``(name, module)`` pairs for composite containers."""
        found: List[tuple] = []
        seen: set = set()
        if hasTorch:
            for name, child in self.named_children():
                if id(child) not in seen:
                    seen.add(id(child))
                    found.append((name, child))
        else:
            for name, val in self.__dict__.items():
                if isinstance(val, LarshFamilyModule) and id(val) not in seen:
                    seen.add(id(val))
                    found.append((name, val))
                elif isinstance(val, (list, tuple)):
                    for idx, item in enumerate(val):
                        if isinstance(item, LarshFamilyModule) and id(item) not in seen:
                            seen.add(id(item))
                            found.append((f"{name}.{idx}", item))
        return found

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        """Return exact active transistor, tile, MAC, and capacitor counts for this module."""
        coreT = 0
        muxT = 0
        unrollT = 0
        tiles = 0
        macs = 0
        caps = 0
        perLayer: List[Dict[str, Any]] = []

        def _accumulate(prefix: str, mod: Any) -> None:
            nonlocal coreT, muxT, unrollT, tiles, macs, caps
            if isinstance(mod, LarshFamilyModule):
                sub = mod.coreTransistorBreakdown()
                coreT += int(sub["coreTransistors"])
                muxT += int(sub["timeMuxTransistors"])
                unrollT += int(sub["unrolledTransistors"])
                tiles += int(sub["numD16Tiles"])
                macs += int(sub["numMacs"])
                caps += int(sub["numCapacitors"])
                if sub.get("perLayer"):
                    for entry in sub["perLayer"]:
                        labeled = dict(entry)
                        labeled["name"] = f"{prefix}.{entry['name']}" if entry.get("name") else prefix
                        perLayer.append(labeled)
                else:
                    perLayer.append({
                        "name": prefix,
                        "type": type(mod).__name__,
                        "family": sub.get("family", mod.wiringFamily.value),
                        "coreTransistors": int(sub["coreTransistors"]),
                        "timeMuxTransistors": int(sub["timeMuxTransistors"]),
                        "unrolledTransistors": int(sub["unrolledTransistors"]),
                        "numD16Tiles": int(sub["numD16Tiles"]),
                        "numMacs": int(sub["numMacs"]),
                        "numCapacitors": int(sub["numCapacitors"]),
                    })
            elif hasTorch and nn is not None and isinstance(mod, nn.Module):
                for cname, grand in mod.named_children():
                    _accumulate(f"{prefix}.{cname}" if prefix else cname, grand)

        for name, child in self._iterChildFamilyModules():
            _accumulate(name, child)

        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": muxT,
            "unrolledTransistors": unrollT,
            "numD16Tiles": tiles,
            "numMacs": macs,
            "numCapacitors": caps,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": perLayer,
        }

    def estimateTransistorCount(
        self, includeBreakdown: bool = False
    ) -> Union[int, Dict[str, Any]]:
        """Return total active core transistors or the full breakdown dictionary."""
        info = self.coreTransistorBreakdown()
        if includeBreakdown:
            return info
        return int(info["coreTransistors"])

    def setEvalTier(self, tier: Union[str, EvalTier]) -> "LarshFamilyModule":
        """Recursively switch evaluation tier between calibrated surrogate and 8-node ODE."""
        resolved = normalizeEvalTier(tier)
        self.evalTier = resolved
        self.operatingConfig.evalTier = resolved
        if hasTorch and nn is not None:
            for mod in self.modules():
                if mod is not self and isinstance(mod, LarshFamilyModule):
                    mod.evalTier = resolved
                    mod.operatingConfig.evalTier = resolved
        else:
            for _, child in self._iterChildFamilyModules():
                if isinstance(child, LarshFamilyModule):
                    child.setEvalTier(resolved)
        return self

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Evaluate this module through the 8-node physical continuous ODE engine."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement direct Tier-2 ODE execution."
        )

    def toSpec(self) -> Dict[str, Any]:
        """Export a JSON-safe summary describing wiring family, config, and hardware size."""
        breakdown = self.coreTransistorBreakdown()
        return {
            "className": type(self).__name__,
            "wiringFamily": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "evalTier": self.evalTier.value,
            "operatingConfig": self.operatingConfig.toDict(),
            "coreTransistors": breakdown["coreTransistors"],
            "timeMuxTransistors": breakdown["timeMuxTransistors"],
            "unrolledTransistors": breakdown["unrolledTransistors"],
            "numD16Tiles": breakdown["numD16Tiles"],
            "numMacs": breakdown["numMacs"],
            "numCapacitors": breakdown["numCapacitors"],
        }


__all__ = [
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
    "WiringFamily",
    "MemoryMode",
    "EvalTier",
    "normalizeWiringFamily",
    "normalizeMemoryMode",
    "normalizeEvalTier",
    "CellOperatingConfig",
    "LarshFamilyModule",
]
