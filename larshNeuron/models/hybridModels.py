# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""All 6 cross-family hybrid Larsh Neuron architectures (H1-H5 and LarshOmni)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..families.baseFamily import (
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    nn,
    requireTorch,
    torch,
)
from ..nn.encoders import buildDct2Matrix
from ..nn.layers import (
    LarshAntiPhaseError,
    LarshDivNorm,
    LarshDuplexLinear,
    LarshFmHopfAct,
    LarshIsingGrid,
    LarshJeffressDelayBank,
    LarshKuramotoEpLayer,
    LarshMod6Linear,
)
from ..nn.readouts import CoincidenceReadout, CosinePrototypeReadout
from .pureModels import LarshSpecNet, _validateComplexity


class VsaDuplexNet(LarshFamilyModule):
    """H1: Family 1 VSA 1-shot prototype warm-start + Family 2 DuplexProp refinement."""

    modelCode = "H1"

    def __init__(
        self,
        inputDim: int = 32,
        numClasses: int = 10,
        *,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        sigmaAm: float = 0.012,
        seed: int = 42,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("VsaDuplexNet")
        presets = {
            "micro": (8, 1),
            "compact": (16, 1),
            "standard": (16, 1),
            "wide": (64, 1),
            "deep": (64, 2),
        }
        key = _validateComplexity(complexity)
        defW, defD = presets[key]
        hDim = int(width) if width is not None else defW
        nEnc = max(1, int(depth)) if depth is not None else defD
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        self.inputDim = int(inputDim)
        self.hiddenDim = hDim
        self.numClasses = int(numClasses)

        encDims = [self.inputDim] + [hDim] * nEnc
        self.encoder = nn.ModuleList([
            LarshMod6Linear(
                encDims[i],
                encDims[i + 1],
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                evalTier=evalTier,
            )
            for i in range(nEnc)
        ])
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.duplexHead = LarshDuplexLinear(
            hDim,
            self.numClasses,
            feedbackDim=None,
            zeroInit=False,
            sigmaFwd=sigmaRel,
            sigmaAm=sigmaAm,
            vdd=vdd,
            differential26t=differential26t,
            seed=seed,
            evalTier=evalTier,
        )
        self.register_buffer("vsaPrototypes", torch.zeros(self.numClasses, hDim, dtype=torch.float32))

    def encodeFeatures(self, x: Any) -> Any:
        h = x
        for layer in self.encoder:
            h = self.act(layer(h))
        return h

    def initReadoutFromVsa(
        self,
        xSupport: Any,
        ySupport: Any,
        scale: float = 2.5,
    ) -> Any:
        """Warm-start the Family 2 readout weights from unit-normalized class centroids."""
        with torch.no_grad():
            h = self.encodeFeatures(xSupport)
            protos = torch.zeros_like(self.vsaPrototypes)
            for clsIdx in range(self.numClasses):
                mask = ySupport == clsIdx
                if mask.any():
                    centroid = h[mask].mean(dim=0)
                    protos[clsIdx] = centroid / (torch.norm(centroid) + 1.0e-9)
            self.vsaPrototypes.copy_(protos)
            self.duplexHead.weight.copy_(float(scale) * protos)
            self.duplexHead.bias.zero_()
            return protos

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        for layer in self.encoder:
            layer.clampTiles(nSigma=nSigma)
        self.duplexHead.clampTiles(nSigma=nSigma)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        return self.duplexHead(self.encodeFeatures(x))

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.inputDim]
        for layer in self.encoder:
            h = self.act.forwardOde(layer.forwardOde(h, **kwargs), **kwargs)
        return self.duplexHead.forwardOde(h, **kwargs)


class SpectralEpNet(LarshFamilyModule):
    """H2: Family 1 compressed Mod-6 bottleneck + Family 3 Kuramoto OIM-EP head."""

    modelCode = "H2"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        latentDim: Optional[int] = None,
        epHiddenDim: Optional[int] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        gBudgetUs: float = 400.0,
        gBiasUs: float = 35.0,
        cCoupFf: float = 1.2,
        tempScale: float = 7.0,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("SpectralEpNet")
        presets = {
            "micro": (4, 0),
            "compact": (8, 0),
            "standard": (32, 0),
            "wide": (48, 0),
            "deep": (24, 16),
        }
        key = _validateComplexity(complexity)
        defLat, defEpHid = presets[key]
        resolvedLat = (
            int(latentDim)
            if latentDim is not None
            else (int(width) if width is not None else defLat)
        )
        if epHiddenDim is not None:
            resolvedEpHid = int(epHiddenDim)
        elif depth is not None and int(depth) >= 2:
            resolvedEpHid = max(8, resolvedLat // 2)
        else:
            resolvedEpHid = defEpHid

        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        self.inputDim = int(inputDim)
        self.latentDim = resolvedLat
        self.epHiddenDim = resolvedEpHid
        self.numClasses = int(numClasses)

        self.encoder = LarshMod6Linear(
            self.inputDim,
            self.latentDim,
            vdd=vdd,
            differential26t=differential26t,
            sigmaRel=sigmaRel,
            evalTier=evalTier,
        )
        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        if self.epHiddenDim > 0:
            self.epHead = nn.ModuleList([
                LarshKuramotoEpLayer(
                    self.latentDim,
                    self.epHiddenDim,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=1.0,
                    includeInputOscillators=True,
                    returnSinPhase=False,
                    evalTier=evalTier,
                ),
                LarshKuramotoEpLayer(
                    self.epHiddenDim,
                    self.numClasses,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=tempScale,
                    includeInputOscillators=False,
                    returnSinPhase=True,
                    evalTier=evalTier,
                ),
            ])
        else:
            self.epHead = nn.ModuleList([
                LarshKuramotoEpLayer(
                    self.latentDim,
                    self.numClasses,
                    gBudgetUs=gBudgetUs,
                    gBiasUs=gBiasUs,
                    cCoupFf=cCoupFf,
                    tempScale=tempScale,
                    includeInputOscillators=True,
                    returnSinPhase=True,
                    evalTier=evalTier,
                )
            ])

    def encodeLatent(self, x: Any) -> Any:
        """Compress spectral input to bipolar ``[-1, +1]`` latent phases for Family 3 EP."""
        a = self.act(self.encoder(x))
        return torch.clamp(2.0 * a - 1.0, -1.0, 1.0)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        self.encoder.clampTiles(nSigma=nSigma)
        for layer in self.epHead:
            layer.projectBudget()

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = self.encodeLatent(x)
        for idx, layer in enumerate(self.epHead):
            h = layer(h)
            if idx < len(self.epHead) - 1:
                h = torch.clamp(h / (0.5 * math.pi), -1.0, 1.0)
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        z = self.encoder.forwardOde(np.asarray(xNumpy, dtype=np.float64)[:, :self.inputDim], **kwargs)
        a = self.act.forwardOde(z, **kwargs)
        h = np.clip(2.0 * a - 1.0, -1.0, 1.0)
        for idx, layer in enumerate(self.epHead):
            h = layer.forwardOde(h, **kwargs)
            if idx < len(self.epHead) - 1:
                h = np.clip(h / (0.5 * math.pi), -1.0, 1.0)
        return h


class IsingSpecNet(LarshFamilyModule):
    """H3: Family 3 annealed SHIL Ising denoiser + 0-T XERR gate + Family 1 SpecNet."""

    modelCode = "H3"

    def __init__(
        self,
        inputDim: int = 32,
        numClasses: int = 10,
        *,
        gridSize: Optional[int] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        isingMode: str = "annealed",
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("IsingSpecNet")
        presets = {
            "micro": (6, 16, 1),
            "compact": (8, 16, 1),
            "standard": (8, 16, 1),
            "wide": (12, 64, 1),
            "deep": (16, 128, 2),
        }
        key = _validateComplexity(complexity)
        defGrid, defW, defD = presets[key]
        lGrid = int(gridSize) if gridSize is not None else defGrid
        wSpec = int(width) if width is not None else defW
        dSpec = int(depth) if depth is not None else defD
        specInDim = min(int(inputDim), lGrid * lGrid)

        super().__init__(
            wiringFamily=WiringFamily.family3RingCoupled,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
        )
        self.gridSize = lGrid
        self.specInputDim = specInDim
        self.numClasses = int(numClasses)

        self.ising = LarshIsingGrid(
            gridSize=lGrid,
            mode=isingMode,
            evalTier=evalTier,
        )
        self.xerr = LarshAntiPhaseError(evalTier=evalTier)
        self.classifier = LarshSpecNet(
            inputDim=specInDim,
            numClasses=numClasses,
            width=wSpec,
            depth=dSpec,
            vdd=vdd,
            differential26t=differential26t,
            fmCal=fmCal,
            sigmaRel=sigmaRel,
            useDivNorm=True,
            evalTier=evalTier,
        )
        dctMat = buildDct2Matrix(lGrid, lGrid, specInDim).astype(np.float32)
        self.register_buffer("dctBasis", torch.tensor(dctMat, dtype=torch.float32))
        self.register_buffer("dctMu", torch.zeros(specInDim, dtype=torch.float32))
        self.register_buffer("dctSd", torch.ones(specInDim, dtype=torch.float32))
        self.register_buffer("classTemplates", torch.zeros(numClasses, lGrid * lGrid, dtype=torch.float32))

    def setDctStats(self, mu: np.ndarray, sd: np.ndarray) -> None:
        with torch.no_grad():
            self.dctMu.copy_(torch.as_tensor(mu[:self.specInputDim], dtype=torch.float32, device=self.dctMu.device))
            self.dctSd.copy_(torch.as_tensor(sd[:self.specInputDim], dtype=torch.float32, device=self.dctSd.device).clamp(min=1.0e-6))

    def setClassTemplates(self, templates: np.ndarray) -> None:
        with torch.no_grad():
            t = torch.as_tensor(templates, dtype=torch.float32, device=self.classTemplates.device)
            self.classTemplates.copy_(t.reshape(self.numClasses, self.gridSize * self.gridSize))

    def anomalyScore(self, gridBatch: Any) -> Any:
        """Compute nearest-template residual through the zero-transistor ``XERR`` gate."""
        flat = gridBatch.reshape(gridBatch.shape[0], -1)
        dists = torch.linalg.norm(flat.unsqueeze(1) - self.classTemplates.unsqueeze(0), dim=2)
        minDist = dists.min(dim=1).values
        return self.xerr(minDist)

    def _gridToSpectral(self, spinsPm1: Any) -> Any:
        g01 = 0.5 * (spinsPm1 + 1.0)
        flat = g01.reshape(g01.shape[0], self.gridSize * self.gridSize)
        dct = flat @ self.dctBasis
        return torch.clamp((dct - self.dctMu) / self.dctSd, -3.0, 3.0) / 3.0

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        self.classifier.clampAllTiles(nSigma=nSigma)

    def forward(self, x: Any, returnDenoised: bool = False) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            out = self.forwardOde(x.detach().cpu().numpy(), returnDenoised=returnDenoised)
            if returnDenoised:
                lgNp, denNp = out
                return (
                    torch.as_tensor(lgNp, dtype=torch.float32, device=x.device),
                    torch.as_tensor(denNp, dtype=torch.float32, device=x.device),
                )
            return torch.as_tensor(out, dtype=torch.float32, device=x.device)

        if x.ndim == 2 and x.shape[1] == self.specInputDim:
            logits = self.classifier(x)
            return (logits, x) if returnDenoised else logits
        grid = x[:, 0] if x.ndim == 4 else x.reshape(x.shape[0], self.gridSize, self.gridSize)
        denoised = self.ising(grid)
        specFeat = self._gridToSpectral(denoised)
        logits = self.classifier(specFeat)
        return (logits, denoised) if returnDenoised else logits

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        returnDenoised: bool = False,
        **kwargs: Any,
    ) -> Any:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == self.specInputDim:
            logits = self.classifier.forwardOde(arr, **kwargs)
            return (logits, arr) if returnDenoised else logits
        grid = arr[:, 0] if arr.ndim == 4 else arr.reshape(arr.shape[0], self.gridSize, self.gridSize)
        denoised = self.ising.forwardOde(grid)
        g01 = np.where(denoised > 0.0, 1.0, 0.0)
        basis = self.dctBasis.detach().cpu().numpy().astype(np.float64)
        mu = self.dctMu.detach().cpu().numpy().astype(np.float64)
        sd = self.dctSd.detach().cpu().numpy().astype(np.float64)
        dct = g01.reshape(arr.shape[0], self.gridSize * self.gridSize) @ basis
        specFeat = np.clip((dct - mu) / np.maximum(sd, 1.0e-6), -3.0, 3.0) / 3.0
        logits = self.classifier.forwardOde(specFeat, **kwargs)
        return (logits, denoised) if returnDenoised else logits


class ContinualHealNet(LarshFamilyModule):
    """H4: 10 fF eDRAM Fisher-EWC continual learner + 13T VSA head + Pelgrom healing."""

    modelCode = "H4"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        alphaVsa: float = 0.55,
        vsaScale: float = 12.0,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("ContinualHealNet")
        presets = {
            "micro": (16, 1),
            "compact": (64, 1),
            "standard": (128, 1),
            "wide": (256, 1),
            "deep": (128, 2),
        }
        key = _validateComplexity(complexity)
        defW, defD = presets[key]
        hWidth = int(width) if width is not None else defW
        nHid = max(1, int(depth)) if depth is not None else defD

        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        self.backbone = LarshSpecNet(
            inputDim=inputDim,
            numClasses=numClasses,
            width=hWidth,
            depth=nHid,
            vdd=vdd,
            differential26t=differential26t,
            fmCal=fmCal,
            sigmaRel=sigmaRel,
            useDivNorm=True,
            dropout=0.0,
            evalTier=evalTier,
        )
        lastHidDim = self.backbone.dims[-2]
        self.vsaHead = CosinePrototypeReadout(
            inFeatures=lastHidDim,
            numClasses=numClasses,
            scale=vsaScale,
            learnable=False,
            differential26t=False,
            vdd=vdd,
            evalTier=evalTier,
        )
        self.alphaVsa = float(alphaVsa)
        self._hasVsaProtos = False
        self._ewcStar: Dict[str, Any] = {}
        self._ewcFisher: Dict[str, Any] = {}
        self._ewcFisherMean: float = 1.0

    def extractHidden(self, x: Any) -> Any:
        h = x
        prevH: Optional[Any] = None
        for i in range(self.backbone.numLayers - 1):
            a = self.backbone.act(self.backbone.linears[i](h))
            if self.backbone.useSkip and prevH is not None and prevH.shape[1] == a.shape[1]:
                a = 0.5 * (a + prevH)
            if self.backbone.divNorm is not None:
                a = self.backbone.divNorm(a)
            prevH = a
            h = a
        return h

    def snapshotEwcAnchor(self, fisherDiag: Mapping[str, Any]) -> None:
        """Store Task-A diagonal Fisher priorities (emulating selective eDRAM refresh)."""
        self._ewcStar = {
            name: param.detach().clone()
            for name, param in self.backbone.named_parameters()
        }
        self._ewcFisher = {
            name: torch.as_tensor(val, dtype=self._ewcStar[name].dtype, device=self._ewcStar[name].device).clone()
            for name, val in fisherDiag.items()
            if name in self._ewcStar
        }
        means = [float(v.mean().item()) for v in self._ewcFisher.values()]
        self._ewcFisherMean = (float(np.mean(means)) if means else 1.0) + 1.0e-8

    def ewcPenalty(self, ewcLambda: float = 180.0) -> Any:
        """Quadratic diagonal Fisher penalty scaled to hidden width."""
        firstParam = next(self.backbone.parameters())
        if not self._ewcStar:
            return torch.zeros((), dtype=firstParam.dtype, device=firstParam.device)
        pen = torch.zeros((), dtype=firstParam.dtype, device=firstParam.device)
        for name, param in self.backbone.named_parameters():
            if name in self._ewcFisher:
                pen = pen + ((self._ewcFisher[name] / self._ewcFisherMean) * (param - self._ewcStar[name]) ** 2).sum()
        widthNorm = float(max(self.backbone.dims[-2], 4))
        return 0.5 * (float(ewcLambda) / widthNorm) * pen

    def updateVsaPrototypes(self, x: Any, labels: Any, classes: Optional[List[int]] = None) -> None:
        """Populate frozen 13T VSA prototypes for the specified class indices."""
        with torch.no_grad():
            h = self.extractHidden(x)
            clsList = list(range(self.vsaHead.numClasses)) if classes is None else list(classes)
            protos = self.vsaHead.prototypes.clone()
            for clsIdx in clsList:
                mask = labels == clsIdx
                if mask.any():
                    pc = h[mask].mean(dim=0)
                    protos[clsIdx] = pc / (torch.norm(pc) + 1.0e-8)
            self.vsaHead.prototypes.copy_(protos)
            self._hasVsaProtos = True

    def autoSleepPrune(self, pruneFraction: float = 0.25) -> int:
        """Zero out low-magnitude weights modeling passive 10 fF eDRAM auto-sleep decay."""
        frac = float(pruneFraction)
        if frac <= 0.0:
            return 0
        pruned = 0
        with torch.no_grad():
            for lin in self.backbone.linears[:-1]:
                thr = torch.quantile(lin.weight.abs().reshape(-1), frac)
                mask = lin.weight.abs() < thr
                pruned += int(mask.sum().item())
                lin.weight[mask] = 0.0
        return pruned

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        self.backbone.clampAllTiles(nSigma=nSigma)

    def forward(self, x: Any, useVsaBlend: Optional[bool] = None) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy(), useVsaBlend=useVsaBlend)
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = self.extractHidden(x)
        logits = self.backbone.linears[-1](h)
        blend = self._hasVsaProtos if useVsaBlend is None else bool(useVsaBlend)
        if blend and self.alphaVsa > 0.0:
            logits = (1.0 - self.alphaVsa) * logits + self.alphaVsa * self.vsaHead(h)
        return logits

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        useVsaBlend: Optional[bool] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        h = np.asarray(xNumpy, dtype=np.float64)[:, :self.backbone.dims[0]]
        for i in range(self.backbone.numLayers - 1):
            a = self.backbone.act.forwardOde(self.backbone.linears[i].forwardOde(h, **kwargs), **kwargs)
            if self.backbone.useDivNorm:
                from ..nn.layers import divNorm0t

                a = divNorm0t(a, targetRms=self.backbone.targetRms)
            h = a
        logits = self.backbone.linears[-1].forwardOde(h, **kwargs)
        blend = self._hasVsaProtos if useVsaBlend is None else bool(useVsaBlend)
        if blend and self.alphaVsa > 0.0:
            logits = (1.0 - self.alphaVsa) * logits + self.alphaVsa * self.vsaHead.forwardOde(h, **kwargs)
        return logits


class ChronoSpaceNet(LarshFamilyModule):
    """H5: multi-domain continuous-time hybrid pairing Family 1 spectral + Family 4 AoA."""

    modelCode = "H5"

    def __init__(
        self,
        inputDim: int = 10,
        numClasses: int = 7,
        *,
        numBins: Optional[int] = None,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        maxLagPs: float = 6.0,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("ChronoSpaceNet")
        presets = {
            "micro": (12, 1, 1),
            "compact": (16, 1, 3),
            "standard": (25, 1, 7),
            "wide": (64, 1, 11),
            "deep": (64, 2, 15),
        }
        key = _validateComplexity(complexity)
        defW, defD, defBins = presets[key]
        hWidth = int(width) if width is not None else defW
        nHid = max(1, int(depth)) if depth is not None else defD
        nBins = int(numBins) if numBins is not None else defBins

        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
        )
        self.inputDim = int(inputDim)
        self.numClasses = int(numClasses)
        self.numBins = nBins

        # Front-end zero-transistor DivNorm rescues 0.25x whispered speech / low-contrast inputs.
        self.inputDivNorm = LarshDivNorm(targetRms=0.55, vdd=vdd, evalTier=evalTier)
        self.spectralBranch = LarshSpecNet(
            inputDim=inputDim,
            numClasses=numClasses,
            width=hWidth,
            depth=nHid,
            vdd=vdd,
            differential26t=differential26t,
            fmCal=fmCal,
            sigmaRel=sigmaRel,
            useDivNorm=True,
            dropout=0.0,
            evalTier=evalTier,
        )
        self.temporalBranch = LarshJeffressDelayBank(
            numBins=nBins,
            maxLagPs=maxLagPs,
            evalTier=evalTier,
        )
        self.coincReadout = CoincidenceReadout(evalTier=evalTier)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        self.spectralBranch.clampAllTiles(nSigma=nSigma)

    def forwardSpectral(self, x: Any) -> Any:
        return self.spectralBranch(self.inputDivNorm(x))

    def forwardTemporal(self, lagsPs: Any) -> Any:
        return self.coincReadout(self.temporalBranch(lagsPs))

    def forward(self, x: Any) -> Any:
        """Accept ``x`` spectral features, scalar ps lags, or ``(xSpectral, lagsPs)`` tuple."""
        if isinstance(x, tuple):
            xSpec, lagsPs = x
            return {"spectralLogits": self.forwardSpectral(xSpec), "aoaLogits": self.forwardTemporal(lagsPs)}
        if x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 1):
            return self.forwardTemporal(x)
        return self.forwardSpectral(x)

    def forwardOde(self, xNumpy: Any, **kwargs: Any) -> Any:
        if isinstance(xNumpy, tuple):
            xSpec, lagsPs = xNumpy
            sNorm = self.inputDivNorm.forwardOde(xSpec)
            return {
                "spectralLogits": self.spectralBranch.forwardOde(sNorm, **kwargs),
                "aoaLogits": self.coincReadout.forwardOde(self.temporalBranch.forwardOde(lagsPs, **kwargs)),
            }
        arr = np.asarray(xNumpy, dtype=np.float64)
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            return self.coincReadout.forwardOde(self.temporalBranch.forwardOde(arr, **kwargs))
        return self.spectralBranch.forwardOde(self.inputDivNorm.forwardOde(arr), **kwargs)


class LarshOmniNet(LarshFamilyModule):
    """Larsh-Omni: unified single-weight-vault cross-family network (F1 + F2 + F3)."""

    modelCode = "LarshOmni"

    def __init__(
        self,
        inputDim: int = 64,
        numClasses: int = 10,
        *,
        width: Optional[int] = None,
        depth: Optional[int] = None,
        complexity: str = "standard",
        includeIsing: bool = False,
        gridSize: int = 8,
        vdd: float = 0.75,
        differential26t: bool = True,
        fmCal: Optional[Mapping[str, Any]] = None,
        sigmaRel: float = 0.006,
        dropout: Optional[float] = None,
        rmsTarget: float = 0.35,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshOmniNet")
        presets = {
            "micro": (16, 1),
            "compact": (64, 1),
            "standard": (256, 1),
            "wide": (384, 1),
            "deep": (256, 2),
        }
        key = _validateComplexity(complexity)
        defW, defD = presets[key]
        hWidth = int(width) if width is not None else defW
        nHid = max(1, int(depth)) if depth is not None else defD
        dropVal = (0.05 if hWidth >= 32 else 0.0) if dropout is None else float(dropout)

        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=0.50 if differential26t else 0.75,
        )
        self.inputDim = int(inputDim)
        self.numClasses = int(numClasses)
        self.hiddenWidth = hWidth
        self.rmsTarget = float(rmsTarget)
        self.includeIsing = bool(includeIsing)

        self.inputDivNorm = LarshDivNorm(targetRms=0.55, vdd=vdd, evalTier=evalTier)
        self.xerr = LarshAntiPhaseError(evalTier=evalTier)
        self.ising: Optional[LarshIsingGrid] = (
            LarshIsingGrid(gridSize=gridSize, mode="annealed", evalTier=evalTier)
            if self.includeIsing
            else None
        )
        self.vault = LarshSpecNet(
            inputDim=inputDim,
            numClasses=numClasses,
            width=hWidth,
            depth=nHid,
            vdd=vdd,
            differential26t=differential26t,
            fmCal=fmCal,
            sigmaRel=sigmaRel,
            useDivNorm=True,
            useSkip=(nHid >= 2),
            dropout=dropVal,
            evalTier=evalTier,
        )
        lastHid = self.vault.dims[-2]
        self.register_buffer("vsaPrototypes", torch.zeros(numClasses, lastHid, dtype=torch.float32))
        self.register_buffer("predTemplates", torch.zeros(numClasses, inputDim, dtype=torch.float32))
        self._ewcStar: Dict[str, Any] = {}
        self._ewcFisher: Dict[str, Any] = {}

    def fitAuxiliaryPrototypes(self, xTrain: Any, yTrain: Any) -> None:
        """Populate unified VSA hidden prototypes and predictive-coding class templates."""
        with torch.no_grad():
            h = xTrain
            for i in range(self.vault.numLayers - 1):
                a = self.vault.act(self.vault.linears[i](h))
                if self.vault.divNorm is not None:
                    a = self.vault.divNorm(a)
                h = a
            for clsIdx in range(self.numClasses):
                mask = yTrain == clsIdx
                if mask.any():
                    pc = h[mask].mean(dim=0)
                    self.vsaPrototypes[clsIdx] = pc / (torch.norm(pc) + 1.0e-8)
                    self.predTemplates[clsIdx] = xTrain[mask].mean(dim=0)

    def anomalyScore(self, x: Any) -> Any:
        dists = torch.linalg.norm(x.unsqueeze(1) - self.predTemplates.unsqueeze(0), dim=2)
        return self.xerr(dists.min(dim=1).values)

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        self.vault.clampAllTiles(nSigma=nSigma)

    def forward(
        self,
        x: Any,
        *,
        normalizeInput: bool = False,
        returnStats: bool = False,
        returnAnomaly: bool = False,
    ) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy(), normalizeInput=normalizeInput)
            outT = torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
            if returnStats:
                return outT, {"fmActiveFrac": float("nan"), "fmSatFrac": float("nan")}
            return outT

        hIn = self.inputDivNorm(x) if normalizeInput else x
        if returnStats:
            return self.vault(hIn, returnStats=True)
        logits = self.vault(hIn)
        if returnAnomaly:
            return logits, self.anomalyScore(hIn)
        return logits

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        normalizeInput: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if normalizeInput:
            arr = self.inputDivNorm.forwardOde(arr)
        return self.vault.forwardOde(arr, **kwargs)

    def exportWeights(self) -> Dict[str, np.ndarray]:
        out = self.vault.exportWeights()
        out["vsaProto"] = self.vsaPrototypes.detach().cpu().numpy().astype(np.float64)
        out["predTmpl"] = self.predTemplates.detach().cpu().numpy().astype(np.float64)
        out["rmsTarget"] = np.asarray([self.rmsTarget], dtype=np.float64)
        return out


__all__ = [
    "VsaDuplexNet",
    "SpectralEpNet",
    "IsingSpecNet",
    "ContinualHealNet",
    "ChronoSpaceNet",
    "LarshOmniNet",
]
