# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""All 11 single-paradigm (pure) Larsh Neuron network architectures (M1-M10, M2C)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..families.baseFamily import (
    EvalTier,
    F,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    nn,
    requireTorch,
    torch,
)
from ..nn.layers import (
    LarshDepthwiseConv2d,
    LarshDiff26tAct,
    LarshDivNorm,
    LarshDuplexLinear,
    LarshFmHopfAct,
    LarshJeffressDelayBank,
    LarshKuramotoEpLayer,
    LarshMod6Conv2d,
    LarshMod6Linear,
    LarshPassiveAvgPool2d,
    LarshPhaseLinear,
    LarshPointwiseConv2d,
    LarshVsaBundle,
    divNorm0t,
)
from ..nn.readouts import CoincidenceReadout, PhaseCoherenceReadout

validComplexities = ("micro", "compact", "standard", "wide", "deep")


def _validateComplexity(complexity: str) -> str:
    key = str(complexity).strip().lower()
    if key not in validComplexities:
        raise ValueError(
            f"Unknown complexity preset {complexity!r}. Choose from {validComplexities}."
        )
    return key


def _resolveHiddenDims(
    presetMap: Mapping[str, List[int]],
    complexity: str,
    width: Optional[int],
    depth: Optional[int],
) -> List[int]:
    key = _validateComplexity(complexity)
    base = list(presetMap[key])
    if width is None and depth is None:
        return base
    nHid = len(base) if depth is None else max(0, int(depth))
    if nHid == 0:
        return []
    w = int(width) if width is not None else (base[0] if base else 32)
    if nHid == 1:
        return [w]
    if nHid == 2:
        return [w, max(8, w // 2)] if (width is not None or len(base) != 2) else base
    return [w] * (nHid - 1) + [max(8, w // 2)]


class LarshRateNet(LarshFamilyModule):
    """M1: bare single-ended 13T FM rate-coded baseline (Family 1, Mode A)."""

    modelCode = "M1"

    def __init__(
        self,
        inputDim: int = 32,
        numClasses: int = 10,
        *,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.90,
        differential26t: bool = False,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.06,
        normalizePreAct: bool = True,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshRateNet")
        presets = {
            "micro": [],
            "compact": [],
            "standard": [],
            "wide": [16],
            "deep": [32, 16],
        }
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.75 if not differential26t else 0.50,
        )
        hidden = _resolveHiddenDims(presets, complexity, width, depth)
        self.dims = [int(inputDim)] + hidden + [int(numClasses)]
        self.normalizePreAct = bool(normalizePreAct)
        self.linears = nn.ModuleList([
            LarshMod6Linear(
                self.dims[i],
                self.dims[i + 1],
                vdd=vdd,
                differential26t=differential26t,
                memoryMode=MemoryMode.modeAHold,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
            for i in range(len(self.dims) - 1)
        ])
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for lin in self.linears:
            lin.clampTiles(nSigma=nSigma)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = x
        for idx, lin in enumerate(self.linears):
            z = lin(h)
            if idx == len(self.linears) - 1 and self.normalizePreAct:
                z = z / (torch.std(z) + 1.0e-6)
            h = self.act(z)
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)
        for idx, lin in enumerate(self.linears):
            z = lin.forwardOde(h, **kwargs)
            if idx == len(self.linears) - 1 and self.normalizePreAct:
                z = z / (float(np.std(z)) + 1.0e-6)
            h = self.act.forwardOde(z, **kwargs)
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, lin in enumerate(self.linears):
            out[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
            if lin.bias is not None:
                out[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
        return out


class LarshSpecNet(LarshFamilyModule):
    """M2: dense Mod-6 multi-tone wave-mixing network with 0-T DivNorm and skip wire."""

    modelCode = "M2"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        dims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        useDivNorm: bool = True,
        useSkip: bool = True,
        dropout: float = 0.05,
        targetRms: float = 0.55,
        tWinScale: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshSpecNet")
        presets = {
            "micro": [16],
            "compact": [128],
            "standard": [256, 64],
            "wide": [384, 128],
            "deep": [128, 128, 64],
        }
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        if dims is not None:
            self.dims = [int(d) for d in dims]
        else:
            hidden = _resolveHiddenDims(presets, complexity, width, depth)
            self.dims = [int(inputDim)] + hidden + [int(numClasses)]
        self.numLayers = len(self.dims) - 1
        self.sigmaRel = float(sigmaRel)
        self.useDivNorm = bool(useDivNorm)
        self.useSkip = bool(useSkip) and (self.numLayers >= 3)
        self.targetRms = float(targetRms)

        self.linears = nn.ModuleList([
            LarshMod6Linear(
                self.dims[i],
                self.dims[i + 1],
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                tWinScale=resolvedTWin,
                evalTier=evalTier,
            )
            for i in range(self.numLayers)
        ])
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.divNorm = LarshDivNorm(targetRms=targetRms, vdd=vdd, evalTier=evalTier) if useDivNorm else None
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for lin in self.linears:
            lin.clampTiles(nSigma=nSigma)

    def forward(self, x: Any, returnStats: bool = False) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            outT = torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
            if returnStats:
                return outT, {"fmActiveFrac": float("nan"), "fmSatFrac": float("nan")}
            return outT

        h = x
        prevH: Optional[Any] = None
        actFracs: List[float] = []
        satFracs: List[float] = []
        for i, lin in enumerate(self.linears):
            z = lin(h)
            if i < self.numLayers - 1:
                a = self.act(z)
                if returnStats:
                    with torch.no_grad():
                        actFracs.append(float((a > 0.05).float().mean().item()))
                        satFracs.append(float((a > 0.95).float().mean().item()))
                if self.useSkip and prevH is not None and prevH.shape[1] == a.shape[1]:
                    a = 0.5 * (a + prevH)
                if self.divNorm is not None:
                    a = self.divNorm(a)
                prevH = a
                h = self.drop(a) if (self.training and self.dims[i + 1] >= 32) else a
            else:
                h = z
        if returnStats:
            return h, {
                "fmActiveFrac": float(np.mean(actFracs)) if actFracs else 1.0,
                "fmSatFrac": float(np.mean(satFracs)) if satFracs else 0.0,
            }
        return h

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        mismatchDie: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.dims[0]]
        prevH: Optional[np.ndarray] = None
        mmOff = 0
        nSgn = 2 if self.operatingConfig.differential26t else 1
        for i, lin in enumerate(self.linears):
            mmL = None
            if mismatchDie is not None:
                nNeed = ((self.dims[i] + 15) // 16) * self.dims[i + 1] * nSgn
                mmL = mismatchDie[(mmOff + np.arange(nNeed)) % mismatchDie.shape[0]]
                mmOff += nNeed
            z = lin.forwardOde(h, mismatchTiles=mmL)
            if i < self.numLayers - 1:
                mmA = None
                if mismatchDie is not None:
                    mmA = mismatchDie[(mmOff + np.arange(self.dims[i + 1])) % mismatchDie.shape[0]]
                    mmOff += self.dims[i + 1]
                a = self.act.forwardOde(z, mismatch=mmA)
                if self.useSkip and prevH is not None and prevH.shape[1] == a.shape[1]:
                    a = 0.5 * (a + prevH)
                if self.useDivNorm:
                    a = divNorm0t(a, targetRms=self.targetRms)
                prevH = a
                h = a
            else:
                h = z
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, lin in enumerate(self.linears):
            out[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
            if lin.bias is not None:
                out[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
        return out


class LarshConvSpecNet(LarshFamilyModule):
    """M2C: D=16 depthwise/pointwise compact CNN with 0-T passive 2x2 average pooling."""

    modelCode = "M2C"

    def __init__(
        self,
        numClasses: int = 10,
        *,
        imageSize: int = 28,
        inChannels: int = 1,
        spec: Optional[Mapping[str, Any]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        dropout: Optional[float] = None,
        tWinScale: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshConvSpecNet")
        presets: Dict[str, Dict[str, int]] = {
            "micro": {"depth": 1, "c1": 4, "s1": 3, "hFc": 0},
            "compact": {"depth": 2, "c1": 8, "c2": 16, "s1": 3, "hFc": 48},
            "standard": {"depth": 3, "c1": 32, "c2": 64, "c3": 96, "s1": 3, "hFc": 128},
            "wide": {"depth": 3, "c1": 32, "c2": 64, "c3": 96, "s1": 2, "hFc": 128},
            "deep": {"depth": 3, "c1": 48, "c2": 96, "c3": 128, "s1": 3, "hFc": 128},
        }
        key = _validateComplexity(complexity)
        cfg = dict(presets[key]) if spec is None else dict(spec)
        if depth is not None:
            cfg["depth"] = int(depth)
        if width is not None:
            c1New = int(width)
            cfg["c1"] = c1New
            cfg["c2"] = 2 * c1New
            cfg["c3"] = 3 * c1New
            if cfg.get("hFc", cfg.get("h_fc", 0)) > 0 or cfg["depth"] >= 2:
                cfg["hFc"] = max(16, 4 * c1New)

        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.imageSize = int(imageSize)
        self.inChannels = int(inChannels)
        self.numClasses = int(numClasses)
        self.depth = int(cfg["depth"])
        self.c1 = int(cfg["c1"])
        self.s1 = int(cfg.get("s1", 3))
        self.c2 = int(cfg.get("c2", 2 * self.c1 if self.depth >= 2 else 0))
        self.c3 = int(cfg.get("c3", 3 * self.c1 if self.depth >= 3 else 0))
        self.hFc = int(cfg.get("hFc", cfg.get("h_fc", 0)))
        self.spec = {
            "depth": self.depth,
            "c1": self.c1,
            "c2": self.c2,
            "c3": self.c3,
            "s1": self.s1,
            "hFc": self.hFc,
        }
        dropVal = (
            (0.0 if self.c1 <= 4 else (0.06 if self.c1 <= 16 else 0.12))
            if dropout is None
            else float(dropout)
        )
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.pool = LarshPassiveAvgPool2d(kernelSize=2, stride=2, evalTier=evalTier)
        self.divNorm = LarshDivNorm(targetRms=0.55, vdd=vdd, evalTier=evalTier)
        self.drop = nn.Dropout(p=dropVal) if dropVal > 0.0 else nn.Identity()

        self.conv1 = LarshMod6Conv2d(
            self.inChannels,
            self.c1,
            kernelSize=4,
            stride=self.s1,
            padding=1,
            inputSize=self.imageSize,
            vdd=vdd,
            differential26t=differential26t,
            sigmaRel=sigmaRel,
            tWinScale=resolvedTWin,
            evalTier=evalTier,
        )
        h = (self.imageSize + 2 - 4) // self.s1 + 1
        layersMeta: List[Dict[str, Any]] = [
            {"kind": "conv", "cIn": self.inChannels, "cOut": self.c1, "k": 4, "hOut": h, "wOut": h}
        ]
        cCur = self.c1
        self.dw2: Optional[LarshDepthwiseConv2d] = None
        self.pw2: Optional[LarshPointwiseConv2d] = None
        self.dw3: Optional[LarshDepthwiseConv2d] = None
        self.pw3: Optional[LarshPointwiseConv2d] = None

        if self.depth == 1:
            h = h // 2
            layersMeta.append({"kind": "avgpool2x2"})
        elif self.depth == 2:
            if self.s1 == 2:
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
            self.dw2 = LarshDepthwiseConv2d(
                self.c1, kernelSize=4, stride=1, padding=1, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            h = h - 1
            layersMeta.append({"kind": "dw", "c": self.c1, "k": 4, "hOut": h, "wOut": h})
            self.pw2 = LarshPointwiseConv2d(
                self.c1, self.c2, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "pw", "cIn": self.c1, "cOut": self.c2, "hOut": h, "wOut": h})
            h = h // 2
            layersMeta.append({"kind": "avgpool2x2"})
            cCur = self.c2
        elif self.depth == 3:
            if self.s1 == 2:
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
            self.dw2 = LarshDepthwiseConv2d(
                self.c1, kernelSize=4, stride=1, padding=1, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            h = h - 1
            layersMeta.append({"kind": "dw", "c": self.c1, "k": 4, "hOut": h, "wOut": h})
            self.pw2 = LarshPointwiseConv2d(
                self.c1, self.c2, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "pw", "cIn": self.c1, "cOut": self.c2, "hOut": h, "wOut": h})
            h = h // 2
            layersMeta.append({"kind": "avgpool2x2"})
            self.dw3 = LarshDepthwiseConv2d(
                self.c2, kernelSize=3, stride=1, padding=1, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "dw", "c": self.c2, "k": 3, "hOut": h, "wOut": h})
            self.pw3 = LarshPointwiseConv2d(
                self.c2, self.c3, inputSize=h,
                vdd=vdd, differential26t=differential26t, sigmaRel=sigmaRel,
                tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "pw", "cIn": self.c2, "cOut": self.c3, "hOut": h, "wOut": h})
            if h >= 4:
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
            cCur = self.c3
        else:
            raise ValueError(f"M2C depth must be 1, 2, or 3, got {self.depth}.")

        self.spatialOut = h
        self.flatDim = cCur * h * h
        self.fc1: Optional[LarshMod6Linear] = None
        if self.hFc > 0:
            self.fc1 = LarshMod6Linear(
                self.flatDim, self.hFc, vdd=vdd, differential26t=differential26t,
                sigmaRel=sigmaRel, tWinScale=resolvedTWin, evalTier=evalTier,
            )
            self.fcOut = LarshMod6Linear(
                self.hFc, self.numClasses, vdd=vdd, differential26t=differential26t,
                sigmaRel=sigmaRel, tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "fc", "dIn": self.flatDim, "dOut": self.hFc})
            layersMeta.append({"kind": "fc", "dIn": self.hFc, "dOut": self.numClasses})
        else:
            self.fcOut = LarshMod6Linear(
                self.flatDim, self.numClasses, vdd=vdd, differential26t=differential26t,
                sigmaRel=sigmaRel, tWinScale=resolvedTWin, evalTier=evalTier,
            )
            layersMeta.append({"kind": "fc", "dIn": self.flatDim, "dOut": self.numClasses})
        self.layersMeta = layersMeta

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for mod in (self.conv1, self.dw2, self.pw2, self.dw3, self.pw3, self.fc1, self.fcOut):
            if mod is not None:
                mod.clampTiles(nSigma=nSigma)

    def _reshapeImageTorch(self, x: Any) -> Any:
        if x.ndim == 2 and x.shape[1] == self.inChannels * self.imageSize * self.imageSize:
            return x.view(x.shape[0], self.inChannels, self.imageSize, self.imageSize)
        if x.ndim == 3:
            return x.unsqueeze(1)
        return x

    def forward(self, x: Any, returnStats: bool = False) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            outT = torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
            if returnStats:
                return outT, {"fmActiveFrac": float("nan"), "fmSatFrac": float("nan")}
            return outT

        img = self._reshapeImageTorch(x)
        actF: List[float] = []
        satF: List[float] = []

        def _fm(z: Any) -> Any:
            a = self.act(z)
            if returnStats:
                with torch.no_grad():
                    actF.append(float((a > 0.05).float().mean().item()))
                    satF.append(float((a > 0.95).float().mean().item()))
            return a

        h = _fm(self.conv1(img))
        if self.depth == 1:
            h = self.divNorm(self.pool(h))
        elif self.depth == 2:
            assert self.dw2 is not None and self.pw2 is not None
            if self.s1 == 2:
                h = self.pool(h)
            h = self.divNorm(h)
            h = _fm(self.pw2(self.dw2(h)))
            h = self.divNorm(self.pool(h))
        else:
            assert self.dw2 is not None and self.pw2 is not None
            assert self.dw3 is not None and self.pw3 is not None
            if self.s1 == 2:
                h = self.pool(h)
            h = self.divNorm(h)
            h = _fm(self.pw2(self.dw2(h)))
            h = self.divNorm(self.pool(h))
            h = _fm(self.pw3(self.dw3(h)))
            if h.shape[-1] >= 4:
                h = self.pool(h)
            h = self.divNorm(h)

        h = h.flatten(1)
        if self.fc1 is not None:
            h = self.drop(h) if self.training else h
            h = self.divNorm(_fm(self.fc1(h)))
        h = self.drop(h) if (self.training and self.hFc >= 32) else h
        logits = self.fcOut(h)
        if returnStats:
            return logits, {
                "fmActiveFrac": float(np.mean(actF)) if actF else 1.0,
                "fmSatFrac": float(np.mean(satF)) if satF else 0.0,
            }
        return logits

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == self.inChannels * self.imageSize * self.imageSize:
            arr = arr.reshape(arr.shape[0], self.inChannels, self.imageSize, self.imageSize)
        elif arr.ndim == 3:
            arr = arr[:, None, :, :]

        h = self.act.forwardOde(self.conv1.forwardOde(arr))
        if self.depth == 1:
            h = divNorm0t(self.pool.forwardOde(h), targetRms=0.55)
        elif self.depth == 2:
            assert self.dw2 is not None and self.pw2 is not None
            if self.s1 == 2:
                h = self.pool.forwardOde(h)
            h = divNorm0t(h, targetRms=0.55)
            h = self.act.forwardOde(self.pw2.forwardOde(self.dw2.forwardOde(h)))
            h = divNorm0t(self.pool.forwardOde(h), targetRms=0.55)
        else:
            assert self.dw2 is not None and self.pw2 is not None
            assert self.dw3 is not None and self.pw3 is not None
            if self.s1 == 2:
                h = self.pool.forwardOde(h)
            h = divNorm0t(h, targetRms=0.55)
            h = self.act.forwardOde(self.pw2.forwardOde(self.dw2.forwardOde(h)))
            h = divNorm0t(self.pool.forwardOde(h), targetRms=0.55)
            h = self.act.forwardOde(self.pw3.forwardOde(self.dw3.forwardOde(h)))
            if h.shape[-1] >= 4:
                h = self.pool.forwardOde(h)
            h = divNorm0t(h, targetRms=0.55)

        hf = h.reshape(arr.shape[0], -1)
        if self.fc1 is not None:
            hf = divNorm0t(self.act.forwardOde(self.fc1.forwardOde(hf)), targetRms=0.55)
        return self.fcOut.forwardOde(hf)

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for name, param in self.named_parameters():
            out[name.replace(".", "_")] = param.detach().cpu().numpy().astype(np.float64)
        return out


class LarshDuplexNet(LarshFamilyModule):
    """M3: Family 2 full-duplex FM-forward / AM-backward DFA network (0-BP)."""

    modelCode = "M3"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        dims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaFwd: float = 0.006,
        sigmaAm: float = 0.012,
        rSynOhm: float = 50.0e3,
        cSynF: float = 6.0e-15,
        seed: int = 42,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshDuplexNet")
        presets = {
            "micro": [16],
            "compact": [32],
            "standard": [128],
            "wide": [256],
            "deep": [256, 128],
        }
        super().__init__(
            wiringFamily=WiringFamily.family2RcSynapse,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        if dims is not None:
            self.dims = [int(d) for d in dims]
        else:
            hidden = _resolveHiddenDims(presets, complexity, width, depth)
            self.dims = [int(inputDim)] + hidden + [int(numClasses)]
        self.numLayers = len(self.dims) - 1
        self.numClasses = self.dims[-1]

        self.layers = nn.ModuleList([
            LarshDuplexLinear(
                self.dims[i],
                self.dims[i + 1],
                feedbackDim=self.numClasses if i < self.numLayers - 1 else None,
                zeroInit=(i == self.numLayers - 1 and self.numLayers >= 2),
                rSynOhm=rSynOhm,
                cSynF=cSynF,
                sigmaFwd=sigmaFwd,
                sigmaAm=sigmaAm,
                vdd=vdd,
                differential26t=differential26t,
                seed=int(seed) + i,
                evalTier=evalTier,
            )
            for i in range(self.numLayers)
        ])
        self.act = LarshDiff26tAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for layer in self.layers:
            layer.clampTiles(nSigma=nSigma)

    def forwardWithCache(self, x: Any) -> Tuple[List[Any], List[Any]]:
        """Return ``(activations, derivatives)`` for explicit local DFA updates."""
        hs = [x]
        das: List[Any] = []
        h = x
        for i, layer in enumerate(self.layers):
            z = layer(h)
            if i < self.numLayers - 1:
                a, da = self.act.forwardWithDeriv(z)
                h = a
                hs.append(h)
                das.append(da)
            else:
                hs.append(z)
        return hs, das

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = x
        for i, layer in enumerate(self.layers):
            z = layer(h)
            h = self.act(z) if i < self.numLayers - 1 else z
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.dims[0]]
        for i, layer in enumerate(self.layers):
            z = layer.forwardOde(h, **kwargs)
            h = self.act.forwardOde(z, **kwargs) if i < self.numLayers - 1 else z
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, layer in enumerate(self.layers):
            out[f"W{i + 1}"] = layer.weight.detach().cpu().numpy().astype(np.float64)
            out[f"b{i + 1}"] = layer.bias.detach().cpu().numpy().astype(np.float64)
            if layer.feedbackMatrix is not None:
                out[f"B_dfa_{i + 1}"] = layer.feedbackMatrix.detach().cpu().numpy().astype(np.float64)
        return out


class LarshWalshMgdNet(LarshFamilyModule):
    """M4: Family 2 forward-only orthogonal Walsh-Hadamard FDM-MGD network."""

    modelCode = "M4"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        dims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        kProbes: int = 32,
        deltaPert: float = 0.015,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshWalshMgdNet")
        presets = {
            "micro": [],
            "compact": [16],
            "standard": [32],
            "wide": [64],
            "deep": [64, 32],
        }
        super().__init__(
            wiringFamily=WiringFamily.family2RcSynapse,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        if dims is not None:
            self.dims = [int(d) for d in dims]
        else:
            hidden = _resolveHiddenDims(presets, complexity, width, depth)
            self.dims = [int(inputDim)] + hidden + [int(numClasses)]
        self.kProbes = int(kProbes)
        self.deltaPert = float(deltaPert)
        self.linears = nn.ModuleList([
            LarshMod6Linear(
                self.dims[i],
                self.dims[i + 1],
                vdd=vdd,
                differential26t=differential26t,
                memoryMode=MemoryMode.modeBLiveAc,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
            for i in range(len(self.dims) - 1)
        ])
        for lin in self.linears:
            lin.wiringFamily = WiringFamily.family2RcSynapse
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for lin in self.linears:
            lin.clampTiles(nSigma=nSigma)

    def packParams(self) -> Any:
        """Flatten all layer weights and biases into a single vector for perturbation."""
        chunks: List[Any] = []
        for lin in self.linears:
            chunks.append(lin.weight.detach().reshape(-1))
            if lin.bias is not None:
                chunks.append(lin.bias.detach().reshape(-1))
        return torch.cat(chunks, dim=0)

    def unpackParams(self, theta: Any) -> None:
        """Load a flat parameter vector back into all layers in place."""
        with torch.no_grad():
            pos = 0
            for lin in self.linears:
                nW = lin.weight.numel()
                lin.weight.copy_(theta[pos:pos + nW].view_as(lin.weight))
                pos += nW
                if lin.bias is not None:
                    nB = lin.bias.numel()
                    lin.bias.copy_(theta[pos:pos + nB].view_as(lin.bias))
                    pos += nB

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = x
        for i, lin in enumerate(self.linears):
            z = lin(h)
            h = self.act(z) if i < len(self.linears) - 1 else z
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.dims[0]]
        for i, lin in enumerate(self.linears):
            z = lin.forwardOde(h, **kwargs)
            h = self.act.forwardOde(z, **kwargs) if i < len(self.linears) - 1 else z
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, lin in enumerate(self.linears):
            out[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
            if lin.bias is not None:
                out[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
        return out


class LarshEquilibNet(LarshFamilyModule):
    """M5: Family 3 pure coupled-oscillator Equilibrium Propagation classifier."""

    modelCode = "M5"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        oscInputDim: Optional[int] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        gBudgetUs: float = 400.0,
        gBiasUs: float = 35.0,
        cCoupFf: float = 1.2,
        gammaFb: float = 0.28,
        tempScale: float = 7.0,
        relaxIters: int = 10,
        vdd: float = 0.90,
        differential26t: bool = False,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshEquilibNet")
        presets: Dict[str, Tuple[int, int]] = {
            "micro": (8, 0),
            "compact": (16, 0),
            "standard": (24, 0),
            "wide": (32, 0),
            "deep": (24, 16),
        }
        key = _validateComplexity(complexity)
        defIn, defHid = presets[key]
        super().__init__(
            wiringFamily=WiringFamily.family3RingCoupled,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        self.inputDim = int(inputDim)
        self.numClasses = int(numClasses)
        nOscIn = int(oscInputDim) if oscInputDim is not None else min(self.inputDim, defIn)
        if depth is not None and int(depth) >= 2:
            nHid = int(width) if width is not None else max(defHid, 16)
        elif depth is not None and int(depth) <= 1:
            nHid = 0
            if width is not None and oscInputDim is None:
                nOscIn = min(self.inputDim, int(width))
        else:
            if width is not None:
                if defHid > 0:
                    nHid = int(width)
                else:
                    nOscIn = min(self.inputDim, int(width)) if oscInputDim is None else nOscIn
                    nHid = 0
            else:
                nHid = defHid

        self.oscInputDim = max(1, nOscIn)
        self.hiddenOscDim = max(0, nHid)
        self.gammaFb = float(gammaFb)
        self.tempScale = float(tempScale)
        self.relaxIters = int(relaxIters)
        self.gBudgetUs = float(gBudgetUs)
        self.gBiasUs = float(gBiasUs)

        if self.hiddenOscDim == 0:
            self.dims = [self.oscInputDim, self.numClasses]
            self.epLayers = nn.ModuleList([
                LarshKuramotoEpLayer(
                    self.oscInputDim,
                    self.numClasses,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=tempScale,
                    includeInputOscillators=True,
                    returnSinPhase=True,
                    vdd=vdd,
                    evalTier=evalTier,
                )
            ])
        else:
            self.dims = [self.oscInputDim, self.hiddenOscDim, self.numClasses]
            self.epLayers = nn.ModuleList([
                LarshKuramotoEpLayer(
                    self.oscInputDim,
                    self.hiddenOscDim,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=1.0,
                    includeInputOscillators=True,
                    returnSinPhase=False,
                    vdd=vdd,
                    evalTier=evalTier,
                ),
                LarshKuramotoEpLayer(
                    self.hiddenOscDim,
                    self.numClasses,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=tempScale,
                    includeInputOscillators=False,
                    returnSinPhase=True,
                    vdd=vdd,
                    evalTier=evalTier,
                ),
            ])

    def projectAllBudgets(self) -> None:
        for layer in self.epLayers:
            layer.projectBudget()

    def relaxPhases(
        self,
        x: Any,
        labels: Optional[Any] = None,
        beta: float = 0.0,
        numIters: Optional[int] = None,
    ) -> Tuple[Optional[Any], Any]:
        """Run bidirectional damped Kuramoto phase relaxation (free when ``beta == 0``)."""
        xSlice = x[:, :self.oscInputDim]
        if len(self.epLayers) == 1:
            phiO = self.epLayers[0].equilibriumPhase(xSlice, addNoise=self.training)
            if beta != 0.0 and labels is not None:
                probs = torch.softmax(self.tempScale * torch.sin(phiO), dim=1)
                err = probs.clone()
                err[torch.arange(len(labels), device=x.device), labels] -= 1.0
                phiO = phiO - float(beta) * self.tempScale * err * torch.cos(phiO)
            return None, phiO

        iters = self.relaxIters if numIters is None else int(numIters)
        g1 = self.epLayers[0].gWeights
        g2 = self.epLayers[1].gWeights
        psi = 0.5 * math.pi * torch.clamp(xSlice, -1.0, 1.0)
        spX, cpX = torch.sin(psi), torch.abs(torch.cos(psi))
        numX = spX @ g1.T
        denX = cpX @ g1.abs().T + self.gBiasUs
        phH = torch.atan2(numX, denX)
        sh0, ch0 = torch.sin(phH), torch.abs(torch.cos(phH))
        phO = torch.atan2(sh0 @ g2.T, ch0 @ g2.abs().T + self.gBiasUs)
        for _ in range(iters):
            so, co = torch.sin(phO), torch.abs(torch.cos(phO))
            phHTgt = torch.atan2(numX + self.gammaFb * (so @ g2), denX + self.gammaFb * (co @ g2.abs()))
            phH = 0.55 * phHTgt + 0.45 * phH
            sh, ch = torch.sin(phH), torch.abs(torch.cos(phH))
            numO = sh @ g2.T
            denO = ch @ g2.abs().T + self.gBiasUs
            if beta != 0.0 and labels is not None:
                probs = torch.softmax(self.tempScale * torch.sin(phO), dim=1)
                err = probs.clone()
                err[torch.arange(len(labels), device=x.device), labels] -= 1.0
                numO = numO - float(beta) * self.tempScale * 22.0 * err
            phOTgt = torch.atan2(numO, denO)
            phO = 0.55 * phOTgt + 0.45 * phO
        return phH, phO

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        _, phiO = self.relaxPhases(x)
        return self.tempScale * torch.sin(phiO)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        xSlice = np.asarray(xNumpy, dtype=np.float64)[:, :self.oscInputDim]
        h = xSlice
        for idx, layer in enumerate(self.epLayers):
            h = layer.forwardOde(h, **kwargs)
            if idx < len(self.epLayers) - 1:
                h = np.clip(h / (0.5 * math.pi), -1.0, 1.0)
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, layer in enumerate(self.epLayers):
            out[f"G{i + 1}"] = layer.gWeights.detach().cpu().numpy().astype(np.float64)
        return out


class LarshSpectralFfNet(LarshFamilyModule):
    """M6: Family 1 strictly local Forward-Forward goodness network with 0-T DivNorm."""

    modelCode = "M6"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        hiddenDims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        labelScale: float = 0.85,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshSpectralFfNet")
        presets = {
            "micro": [16],
            "compact": [128],
            "standard": [128, 128, 64],
            "wide": [512],
            "deep": [256, 128, 64],
        }
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        self.inputDim = int(inputDim)
        self.numClasses = int(numClasses)
        self.labelScale = float(labelScale)
        self.hiddenDims = (
            [int(h) for h in hiddenDims]
            if hiddenDims is not None
            else _resolveHiddenDims(presets, complexity, width, depth)
        )
        if not self.hiddenDims:
            self.hiddenDims = [32]
        self.inDims = [self.inputDim + self.numClasses] + self.hiddenDims[:-1]
        self.layers = nn.ModuleList([
            LarshMod6Linear(
                self.inDims[i],
                self.hiddenDims[i],
                vdd=vdd,
                differential26t=differential26t,
                memoryMode=MemoryMode.modeAHold,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
            for i in range(len(self.hiddenDims))
        ])
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.divNorm = LarshDivNorm(targetRms=0.55, vdd=vdd, evalTier=evalTier)
        # Optional single-pass neutral-label readout kept out of C-pass FF core T tally.
        self.onePassHead = nn.Linear(sum(self.hiddenDims), self.numClasses, bias=True)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        coreT = muxT = unrollT = tiles = macs = caps = 0
        perLayer: List[Dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            sub = layer.coreTransistorBreakdown()
            coreT += int(sub["coreTransistors"])
            muxT += int(sub["timeMuxTransistors"])
            unrollT += int(sub["unrolledTransistors"])
            tiles += int(sub["numD16Tiles"])
            macs += int(sub["numMacs"])
            caps += int(sub["numCapacitors"])
            perLayer.append({"name": f"ffLayer{idx + 1}", **sub})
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

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for layer in self.layers:
            layer.clampTiles(nSigma=nSigma)

    def overlayLabels(self, x: Any, labels: Any) -> Any:
        oneHot = F.one_hot(labels, num_classes=self.numClasses).to(x.dtype) * self.labelScale
        return torch.cat([x, oneHot], dim=1)

    def forwardGoodness(self, x: Any, labels: Any, detachBetweenLayers: bool = False) -> Tuple[Any, List[Any]]:
        """Compute summed multi-layer goodness ``sum_l mean(a_l^2)`` for one label vector."""
        h = self.divNorm(self.overlayLabels(x, labels))
        gTotal = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        acts: List[Any] = []
        for idx, layer in enumerate(self.layers):
            hIn = h.detach() if detachBetweenLayers else h
            a = self.act(layer(hIn))
            acts.append(a)
            gTotal = gTotal + torch.mean(a * a, dim=1)
            if idx < len(self.layers) - 1:
                h = self.divNorm(a.detach() if detachBetweenLayers else a)
        return gTotal, acts

    def neutralFeatures(self, x: Any) -> Any:
        """Extract concatenated hidden activations using a uniform neutral label overlay."""
        neutral = torch.full(
            (x.shape[0], self.numClasses),
            self.labelScale / float(self.numClasses),
            dtype=x.dtype,
            device=x.device,
        )
        h = self.divNorm(torch.cat([x, neutral], dim=1))
        feats: List[Any] = []
        for idx, layer in enumerate(self.layers):
            a = self.act(layer(h))
            feats.append(a)
            if idx < len(self.layers) - 1:
                h = self.divNorm(a)
        return torch.cat(feats, dim=1)

    def forwardOnePass(self, x: Any) -> Any:
        return self.onePassHead(self.neutralFeatures(x))

    def forward(self, x: Any, onePass: bool = False) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy(), onePass=onePass)
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        if onePass:
            return self.forwardOnePass(x)
        batchSize = x.shape[0]
        scores = torch.empty((batchSize, self.numClasses), dtype=x.dtype, device=x.device)
        for clsIdx in range(self.numClasses):
            yc = torch.full((batchSize,), clsIdx, dtype=torch.long, device=x.device)
            gCls, _ = self.forwardGoodness(x, yc)
            scores[:, clsIdx] = gCls
        return scores

    def forwardOde(self, xNumpy: np.ndarray, *, onePass: bool = False, **kwargs: Any) -> np.ndarray:
        x = np.asarray(xNumpy, dtype=np.float64)[:, :self.inputDim]
        batchSize = x.shape[0]
        if onePass:
            neutral = np.full((batchSize, self.numClasses), self.labelScale / float(self.numClasses), dtype=np.float64)
            h = divNorm0t(np.concatenate([x, neutral], axis=1), targetRms=0.55)
            feats: List[np.ndarray] = []
            for idx, layer in enumerate(self.layers):
                a = self.act.forwardOde(layer.forwardOde(h, **kwargs), **kwargs)
                feats.append(a)
                if idx < len(self.layers) - 1:
                    h = divNorm0t(a, targetRms=0.55)
            cat = np.concatenate(feats, axis=1)
            wR = self.onePassHead.weight.detach().cpu().numpy().astype(np.float64)
            bR = self.onePassHead.bias.detach().cpu().numpy().astype(np.float64)
            return cat @ wR.T + bR[None, :]

        scores = np.zeros((batchSize, self.numClasses), dtype=np.float64)
        for clsIdx in range(self.numClasses):
            oh = np.zeros((batchSize, self.numClasses), dtype=np.float64)
            oh[:, clsIdx] = self.labelScale
            h = divNorm0t(np.concatenate([x, oh], axis=1), targetRms=0.55)
            gTot = np.zeros(batchSize, dtype=np.float64)
            for idx, layer in enumerate(self.layers):
                a = self.act.forwardOde(layer.forwardOde(h, **kwargs), **kwargs)
                gTot += np.mean(a * a, axis=1)
                if idx < len(self.layers) - 1:
                    h = divNorm0t(a, targetRms=0.55)
            scores[:, clsIdx] = gTot
        return scores

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "inDims": np.asarray(self.inDims, dtype=np.int64),
            "hiddenDims": np.asarray(self.hiddenDims, dtype=np.int64),
            "labelScale": np.asarray([self.labelScale], dtype=np.float64),
            "wReadout1Pass": self.onePassHead.weight.detach().cpu().numpy().astype(np.float64),
            "bReadout1Pass": self.onePassHead.bias.detach().cpu().numpy().astype(np.float64),
        }
        for i, layer in enumerate(self.layers):
            out[f"W{i + 1}"] = layer.weight.detach().cpu().numpy().astype(np.float64)
            if layer.bias is not None:
                out[f"b{i + 1}"] = layer.bias.detach().cpu().numpy().astype(np.float64)
        return out


class LarshPhaseNet(LarshFamilyModule):
    """M7: Family 1 complex polar PhaseProp network with 26T 4-quadrant phase weights."""

    modelCode = "M7"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        complexDims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        phaseCal: Optional[Mapping[str, Any]] = None,
        vdd: float = 0.90,
        differential26t: bool = True,
        noiseStd: float = 0.015,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshPhaseNet")
        presets = {
            "micro": [],
            "compact": [24],
            "standard": [48],
            "wide": [64],
            "deep": [32, 32, 16],
        }
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
        )
        if complexDims is not None:
            self.complexDims = [int(d) for d in complexDims]
        else:
            hidden = _resolveHiddenDims(presets, complexity, width, depth)
            self.complexDims = [int(inputDim)] + hidden + [int(numClasses)]
        self.numLayers = len(self.complexDims) - 1
        self.layers = nn.ModuleList([
            LarshPhaseLinear(
                self.complexDims[i],
                self.complexDims[i + 1],
                phaseCal=phaseCal,
                differential26t=differential26t,
                applyCardioid=(i < self.numLayers - 1),
                noiseStd=noiseStd,
                vdd=vdd,
                evalTier=evalTier,
            )
            for i in range(self.numLayers)
        ])
        self.readout = PhaseCoherenceReadout(mode="homodyne", initLogTemp=1.2, evalTier=evalTier)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            if isinstance(x, tuple):
                xNp: Any = (x[0].detach().cpu().numpy(), x[1].detach().cpu().numpy())
                dev = x[0].device
            else:
                xNp = x.detach().cpu().numpy()
                dev = x.device
            outNp = self.forwardOde(xNp)
            return torch.as_tensor(outNp, dtype=torch.float32, device=dev)
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.readout(h)

    def forwardOde(self, xNumpy: Any, **kwargs: Any) -> np.ndarray:
        h = xNumpy
        for layer in self.layers:
            h = layer.forwardOde(h, **kwargs)
        return self.readout.forwardOde(h)

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "complexDims": np.asarray(self.complexDims, dtype=np.int64),
            "temp": np.asarray([float(torch.exp(self.readout.logTemp.clamp(-1.0, 3.0)).item())], dtype=np.float64),
        }
        for i, layer in enumerate(self.layers):
            hw = layer.exportDramVoltages()
            out[f"sgn{i + 1}"] = hw["sgn"]
            out[f"phi{i + 1}"] = hw["phiRad"]
            out[f"vDram{i + 1}"] = hw["vDram"]
            out[f"amp{i + 1}"] = hw["amp"]
            out[f"br{i + 1}"] = layer.biasReal.detach().cpu().numpy().astype(np.float64)
            out[f"bi{i + 1}"] = layer.biasImag.detach().cpu().numpy().astype(np.float64)
        return out


class LarshVsaNet(LarshFamilyModule):
    """M8: Family 1 bipolar RFF + 13T holographic VSA / OnlineHD associative classifier."""

    modelCode = "M8"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        hyperDim: Optional[int] = None,
        numPrototypes: Optional[int] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        rffGamma: float = 1.6,
        useRff: bool = True,
        vdd: float = 0.75,
        differential26t: bool = False,
        seed: int = 42,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshVsaNet")
        presets = {
            "micro": 64,
            "compact": 512,
            "standard": 2048,
            "wide": 4096,
            "deep": 4096,
        }
        key = _validateComplexity(complexity)
        resolvedDim = int(hyperDim) if hyperDim is not None else (int(width) if width is not None else presets[key])
        nProto = int(numClasses) if numPrototypes is None else int(numPrototypes)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.75 if not differential26t else 0.50,
        )
        self.vsa = LarshVsaBundle(
            inFeatures=inputDim,
            hyperDim=resolvedDim,
            numPrototypes=nProto,
            useRff=useRff,
            rffGamma=rffGamma,
            differential26t=differential26t,
            vdd=vdd,
            seed=seed,
            evalTier=evalTier,
        )

    def fitSinglePass(self, x: Any, labels: Any) -> None:
        self.vsa.bundlePrototypes(x, labels)

    def onlineHdStep(self, x: Any, labels: Any, lr: float = 0.08) -> float:
        return self.vsa.onlineHdStep(x, labels, lr=lr)

    def forward(self, x: Any) -> Any:
        return self.vsa(x)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self.vsa.forwardOde(xNumpy, **kwargs)

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "cProto": self.vsa.prototypes.detach().cpu().numpy().astype(np.float64),
        }
        if self.vsa.omega is not None and self.vsa.bRff is not None:
            out["omega"] = self.vsa.omega.detach().cpu().numpy().astype(np.float64)
            out["bRff"] = self.vsa.bRff.detach().cpu().numpy().astype(np.float64)
        return out


class LarshReward3fNet(LarshFamilyModule):
    """M9: Family 1 three-factor scalar-reward bandit network using series-stacked tail mixing."""

    modelCode = "M9"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        dims: Optional[Sequence[int]] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshReward3fNet")
        presets = {
            "micro": [],
            "compact": [16],
            "standard": [32],
            "wide": [64],
            "deep": [64, 32],
        }
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        if dims is not None:
            self.dims = [int(d) for d in dims]
        else:
            hidden = _resolveHiddenDims(presets, complexity, width, depth)
            self.dims = [int(inputDim)] + hidden + [int(numClasses)]
        self.linears = nn.ModuleList([
            LarshMod6Linear(
                self.dims[i],
                self.dims[i + 1],
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
            for i in range(len(self.dims) - 1)
        ])
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.register_buffer("rewardBaseline", torch.tensor(0.10, dtype=torch.float32))

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for lin in self.linears:
            lin.clampTiles(nSigma=nSigma)

    def forwardSample(
        self, x: Any, nodeNoiseStd: float = 0.14
    ) -> Tuple[Any, Any, List[Optional[Any]], List[Any]]:
        """Sample categorical action along with hidden node perturbations for 3-factor updates."""
        noises: List[Optional[Any]] = []
        inputs: List[Any] = []
        h = x
        for i, lin in enumerate(self.linears):
            inputs.append(h)
            z = lin(h)
            if i < len(self.linears) - 1:
                xi = torch.randn_like(z) * float(nodeNoiseStd)
                noises.append(xi)
                h = self.act(z + xi)
            else:
                noises.append(None)
                h = z
        probs = torch.softmax(h, dim=1)
        actions = torch.multinomial(probs, num_samples=1).squeeze(1)
        return h, actions, noises, inputs

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = x
        for i, lin in enumerate(self.linears):
            z = lin(h)
            h = self.act(z) if i < len(self.linears) - 1 else z
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.dims[0]]
        for i, lin in enumerate(self.linears):
            z = lin.forwardOde(h, **kwargs)
            h = self.act.forwardOde(z, **kwargs) if i < len(self.linears) - 1 else z
        return h

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
        for i, lin in enumerate(self.linears):
            out[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
            if lin.bias is not None:
                out[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
        return out


class LarshJeffressNet(LarshFamilyModule):
    """M10: Family 4 52T-per-bin ``v1``-Adler Jeffress picosecond coincidence detector."""

    modelCode = "M10"

    def __init__(
        self,
        numBins: Optional[int] = None,
        *,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        maxLagPs: float = 6.0,
        tuningWidthPs: float = 1.6,
        thresholdV: float = 0.30,
        vTh1: float = 0.34,
        vTh2: float = 0.21,
        fInGhz: float = 25.0,
        vdd: float = 0.90,
        differential26t: bool = False,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshJeffressNet")
        presets = {
            "micro": 1,
            "compact": 1,
            "standard": 1,
            "wide": 7,
            "deep": 15,
        }
        key = _validateComplexity(complexity)
        resolvedBins = int(numBins) if numBins is not None else (int(width) if width is not None else presets[key])
        super().__init__(
            wiringFamily=WiringFamily.family4TemporalT,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        self.delayBank = LarshJeffressDelayBank(
            numBins=resolvedBins,
            maxLagPs=maxLagPs,
            tuningWidthPs=tuningWidthPs,
            fInGhz=fInGhz,
            vTh1=vTh1,
            vTh2=vTh2,
            vdd=vdd,
            evalTier=evalTier,
        )
        self.readout = CoincidenceReadout(thresholdV=thresholdV, evalTier=evalTier)

    def stdpDelayStep(self, lagPs: float, targetBin: int = 0, lrVPerPs: float = 0.008) -> float:
        return self.delayBank.stdpDelayStep(lagPs, targetBin=targetBin, lrVPerPs=lrVPerPs)

    def forward(self, x: Any, returnSwings: bool = False) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy(), returnSwings=returnSwings)
            return torch.as_tensor(outNp, dtype=torch.float32, device=x.device)
        swings = self.delayBank(x)
        if returnSwings:
            return swings
        return self.readout(swings)

    def forwardOde(self, xNumpy: np.ndarray, *, returnSwings: bool = False, **kwargs: Any) -> np.ndarray:
        swings = self.delayBank.forwardOde(xNumpy, **kwargs)
        if returnSwings:
            return swings
        return self.readout.forwardOde(swings)


__all__ = [
    "validComplexities",
    "LarshRateNet",
    "LarshSpecNet",
    "LarshConvSpecNet",
    "LarshDuplexNet",
    "LarshWalshMgdNet",
    "LarshEquilibNet",
    "LarshSpectralFfNet",
    "LarshPhaseNet",
    "LarshVsaNet",
    "LarshReward3fNet",
    "LarshJeffressNet",
]
