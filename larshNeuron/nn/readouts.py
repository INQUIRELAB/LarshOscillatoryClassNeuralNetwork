# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Domain-specific readout heads for rate, IF spectral, VSA, phase, and coincidence decoding."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from ..families.baseFamily import (
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    mod6TileDim,
    nn,
    requireTorch,
    torch,
    transistorsPerCell,
    transistorsPerDiffPair,
)


class RateReadout(LarshFamilyModule):
    """FM firing-rate output readout driven through calibrated 13T Hopf activation.

    If ``inFeatures`` and ``numClasses`` are supplied, wraps a single-ended (13T) or
    differential (26T) ``LarshMod6Linear`` projection ahead of the fused firing-rate
    conversion. Otherwise converts incoming pre-activations directly with zero extra
    active transistors.
    """

    def __init__(
        self,
        inFeatures: Optional[int] = None,
        numClasses: Optional[int] = None,
        *,
        fmCal: Optional[Mapping[str, Any]] = None,
        vdd: float = 0.90,
        differential26t: bool = False,
        sigmaRel: float = 0.0,
        normalizePreAct: bool = False,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("RateReadout")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
        )
        from .layers import LarshFmHopfAct, LarshMod6Linear

        self.normalizePreAct = bool(normalizePreAct)
        self.proj: Optional[LarshMod6Linear] = None
        if inFeatures is not None and numClasses is not None:
            self.proj = LarshMod6Linear(
                inFeatures,
                numClasses,
                vdd=vdd,
                differential26t=differential26t,
                memoryMode=MemoryMode.modeAHold,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        z = self.proj(x) if self.proj is not None else x
        if self.normalizePreAct:
            z = z / (torch.std(z) + 1.0e-6)
        return self.act(z)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        z = self.proj.forwardOde(xNumpy, **kwargs) if self.proj is not None else np.asarray(xNumpy, dtype=np.float64)
        if self.normalizePreAct:
            z = z / (float(np.std(z)) + 1.0e-6)
        return self.act.forwardOde(z, **kwargs)


class SpectralIfReadout(LarshFamilyModule):
    """Mod-6 I/Q intermediate-frequency linear classification readout."""

    def __init__(
        self,
        inFeatures: int,
        numClasses: int,
        *,
        bias: bool = True,
        vdd: float = 0.75,
        differential26t: bool = True,
        sigmaRel: float = 0.006,
        gain: float = 1.0,
        tWinScale: float = 0.50,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("SpectralIfReadout")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=tWinScale,
        )
        from .layers import LarshMod6Linear

        self.gain = float(gain)
        self.linear = LarshMod6Linear(
            inFeatures,
            numClasses,
            bias=bias,
            vdd=vdd,
            differential26t=differential26t,
            sigmaRel=sigmaRel,
            tWinScale=tWinScale,
            evalTier=evalTier,
        )

    def clampTiles(self, nSigma: float = 3.0) -> None:
        self.linear.clampTiles(nSigma=nSigma)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        return self.linear(x) * self.gain

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self.linear.forwardOde(xNumpy, **kwargs) * self.gain


class CosinePrototypeReadout(LarshFamilyModule):
    """Normalized cosine-similarity readout against stored VSA class prototypes."""

    def __init__(
        self,
        inFeatures: int,
        numClasses: int,
        *,
        scale: float = 1.0,
        learnable: bool = True,
        differential26t: bool = False,
        vdd: float = 0.75,
        tWinScale: float = 0.75,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("CosinePrototypeReadout")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=tWinScale,
        )
        self.inFeatures = int(inFeatures)
        self.numClasses = int(numClasses)
        self.scale = float(scale)
        init = torch.randn(self.numClasses, self.inFeatures, dtype=torch.float32)
        init = init / (torch.norm(init, dim=1, keepdim=True) + 1.0e-8)
        if learnable:
            self.prototypes = nn.Parameter(init)
        else:
            self.register_buffer("prototypes", init)

    def setPrototypes(self, protoMatrix: Union[np.ndarray, Any]) -> None:
        """Load and L2-normalize class prototype vectors ``[numClasses, inFeatures]``."""
        with torch.no_grad():
            t = torch.as_tensor(protoMatrix, dtype=self.prototypes.dtype, device=self.prototypes.device)
            if t.shape != (self.numClasses, self.inFeatures):
                raise ValueError(
                    f"Expected prototype shape {(self.numClasses, self.inFeatures)}, got {tuple(t.shape)}."
                )
            t = t / (torch.norm(t, dim=1, keepdim=True) + 1.0e-8)
            self.prototypes.copy_(t)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        tiles = ((self.inFeatures + mod6TileDim - 1) // mod6TileDim) * self.numClasses
        unitT = transistorsPerDiffPair if self.operatingConfig.differential26t else transistorsPerCell
        coreT = tiles * unitT
        caps = tiles * (2 if self.operatingConfig.differential26t else 1)
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": self.inFeatures * self.numClasses,
            "numCapacitors": caps,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        xn = x / (torch.norm(x, dim=1, keepdim=True) + 1.0e-8)
        pn = self.prototypes / (torch.norm(self.prototypes, dim=1, keepdim=True) + 1.0e-8)
        return self.scale * (xn @ pn.T)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        from ..core.primitives import larshTiledMatvecOde, larshVsaQueryOde

        x = np.asarray(xNumpy, dtype=np.float64)
        p = self.prototypes.detach().cpu().numpy().astype(np.float64)
        xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1.0e-8)
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1.0e-8)
        if self.inFeatures == mod6TileDim:
            res = larshVsaQueryOde(
                xn,
                pn,
                vdd=self.operatingConfig.vdd,
                differential26t=self.operatingConfig.differential26t,
                mismatch=kwargs.get("mismatch"),
            )
            y = res["Y"] if "Y" in res else res["y"]
            return (y / float(mod6TileDim)) * self.scale
        scaleFactor = math.sqrt(float(self.inFeatures))
        res = larshTiledMatvecOde(
            np.clip(xn * scaleFactor, -1.0, 1.0),
            np.clip(pn * scaleFactor, -1.0, 1.0),
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            mismatchTiles=kwargs.get("mismatch"),
            tWinScale=self.operatingConfig.tWinScale,
        )
        y = res["Y"] if "Y" in res else res["y"]
        return (y / max(scaleFactor * scaleFactor, 1.0e-8)) * self.scale


class PhaseCoherenceReadout(LarshFamilyModule):
    """Homodyne ``temp * Re(z)`` or envelope ``temp * |z|`` readout for complex outputs."""

    def __init__(
        self,
        mode: str = "homodyne",
        initLogTemp: float = 1.2,
        learnableTemp: bool = True,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("PhaseCoherenceReadout")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=0.90,
            differential26t=False,
        )
        if mode not in ("homodyne", "magnitude", "sinPhase"):
            raise ValueError(f"Unsupported readout mode {mode!r}.")
        self.mode = str(mode)
        tInit = torch.tensor(float(initLogTemp), dtype=torch.float32)
        if learnableTemp:
            self.logTemp = nn.Parameter(tInit)
        else:
            self.register_buffer("logTemp", tInit)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        return {
            "coreTransistors": 0,
            "timeMuxTransistors": 0,
            "unrolledTransistors": 0,
            "numD16Tiles": 0,
            "numMacs": 0,
            "numCapacitors": 0,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, z: Union[Any, Tuple[Any, Any]]) -> Any:
        temp = torch.exp(self.logTemp.clamp(-1.0, 3.0))
        if isinstance(z, tuple):
            zr, zi = z
        elif torch.is_complex(z):
            zr, zi = z.real, z.imag
        else:
            if self.mode == "sinPhase":
                return temp * torch.sin(z)
            return temp * z

        if self.mode == "homodyne":
            return temp * zr
        if self.mode == "magnitude":
            return temp * torch.sqrt(zr * zr + zi * zi + 1.0e-8)
        return temp * torch.sin(torch.atan2(zi, zr))

    def forwardOde(self, zNumpy: Any, **kwargs: Any) -> np.ndarray:
        temp = float(math.exp(max(-1.0, min(3.0, float(self.logTemp.detach().cpu().item())))))
        if isinstance(zNumpy, tuple):
            zr, zi = np.asarray(zNumpy[0], dtype=np.float64), np.asarray(zNumpy[1], dtype=np.float64)
        else:
            arr = np.asarray(zNumpy)
            if np.iscomplexobj(arr):
                zr, zi = arr.real.astype(np.float64), arr.imag.astype(np.float64)
            else:
                return temp * (np.sin(arr) if self.mode == "sinPhase" else arr.astype(np.float64))
        if self.mode == "homodyne":
            return temp * zr
        if self.mode == "magnitude":
            return temp * np.sqrt(zr * zr + zi * zi + 1.0e-8)
        return temp * np.sin(np.arctan2(zi, zr))


class CoincidenceReadout(LarshFamilyModule):
    """Peak coincidence-swing / firing-rate decoder for Family 4 Jeffress delay banks."""

    def __init__(
        self,
        thresholdV: float = 0.30,
        temperature: float = 10.0,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("CoincidenceReadout")
        super().__init__(
            wiringFamily=WiringFamily.family4TemporalT,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=0.90,
            differential26t=False,
        )
        self.thresholdV = float(thresholdV)
        self.temperature = float(temperature)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        return {
            "coreTransistors": 0,
            "timeMuxTransistors": 0,
            "unrolledTransistors": 0,
            "numD16Tiles": 0,
            "numMacs": 0,
            "numCapacitors": 0,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, swingsV: Any) -> Any:
        if swingsV.ndim == 1:
            swingsV = swingsV.unsqueeze(1)
        if swingsV.shape[1] == 1:
            # Binary symmetry or coincidence logit pair: [offTarget, onTarget].
            margin = self.temperature * (swingsV[:, 0] - self.thresholdV)
            return torch.stack([-margin, margin], dim=1)
        return self.temperature * (swingsV - self.thresholdV)

    def forwardOde(self, swingsNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(swingsNumpy, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] == 1:
            margin = self.temperature * (arr[:, 0] - self.thresholdV)
            return np.stack([-margin, margin], axis=1)
        return self.temperature * (arr - self.thresholdV)


__all__ = [
    "RateReadout",
    "SpectralIfReadout",
    "CosinePrototypeReadout",
    "PhaseCoherenceReadout",
    "CoincidenceReadout",
]
