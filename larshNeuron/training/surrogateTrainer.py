# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Physics-aware Tier-1 surrogate trainers for dense (M2) and conv (M2C) networks."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import getDefault16nmCalibration, getMod6Key, getMod6Sigma, pickFmCal

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    hasTorch = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    hasTorch = False


def requireTorch(caller: str) -> None:
    if not hasTorch:
        raise ImportError(
            f"'{caller}' requires PyTorch. Install with `pip install torch`."
        )


def resolveDevice(device: Optional[Any]) -> Any:
    requireTorch("resolveDevice")
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seedEverything(seed: int) -> None:
    np.random.seed(seed)
    if hasTorch:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def computeLast10Slope(valHist: Sequence[float]) -> float:
    """Return validation accuracy trend (percentage points) over the last 10 epochs."""
    if len(valHist) < 10:
        return 0.0
    arr = np.asarray(valHist[-10:], dtype=np.float64)
    return float(np.mean(arr[-3:]) - np.mean(arr[:3]))


def buildValGatedMeta(
    trainLossHist: List[float],
    valAccHist: List[float],
    bestVal: float,
    bestEpoch: int,
    maxEpochsInit: int,
    nExtensions: int,
    t0: float,
) -> Dict[str, Any]:
    """Assemble standardized loop diagnostics for validation-gated trainers."""
    slope = computeLast10Slope(valAccHist)
    return {
        "bestValAcc": float(bestVal),
        "bestEpoch": int(bestEpoch),
        "epochsRun": int(len(valAccHist)),
        "maxEpochsInit": int(maxEpochsInit),
        "nAutoExtensions": int(nExtensions),
        "autoExtended": bool(nExtensions > 0),
        "last10SlopePp": float(slope),
        "undertrainedFlag": bool(len(valAccHist) >= maxEpochsInit and slope >= 0.30),
        "trainLossHist": np.asarray(trainLossHist, dtype=np.float32),
        "valAccHist": np.asarray(valAccHist, dtype=np.float32),
        "wallS": round(time.perf_counter() - t0, 2),
    }


def _countDenseFallback(dims: Sequence[int], diff26t: bool = True) -> Dict[str, Any]:
    try:
        from larshNeuron.nn import countDenseCoreTransistors
        info = countDenseCoreTransistors(dims, differential26t=diff26t)
        return {
            "nD16Tiles": int(info["numD16Tiles"]),
            "nCoreTransistors": int(info["coreTransistors"]),
            "nMacs": int(info["numMacs"]),
            "perLayerT": list(info["perLayerTransistors"]),
        }
    except Exception:
        tPerTile = 26 if diff26t else 13
        tilesTot = 0
        macsTot = 0
        perLayer = []
        for dIn, dOut in zip(dims[:-1], dims[1:]):
            nTilesIn = (int(dIn) + 15) // 16
            layerTiles = nTilesIn * int(dOut)
            tilesTot += layerTiles
            macsTot += int(dIn) * int(dOut)
            perLayer.append(layerTiles * tPerTile)
        return {
            "nD16Tiles": int(tilesTot),
            "nCoreTransistors": int(tilesTot * tPerTile),
            "nMacs": int(macsTot),
            "perLayerT": perLayer,
        }


def _countConvFallback(layers: Sequence[Dict[str, int]], diff26t: bool = True) -> Dict[str, Any]:
    try:
        from larshNeuron.nn import countConvCoreTransistors
        info = countConvCoreTransistors(layers, differential26t=diff26t)
        return {
            "nTilesTimeMux": int(info["numTilesTimeMux"]),
            "nTilesUnrolled": int(info["numTilesUnrolled"]),
            "nCoreTransistorsTimeMux": int(info["timeMuxTransistors"]),
            "nCoreTransistorsUnrolled": int(info["unrolledTransistors"]),
            "nCoreTransistors": int(info["coreTransistors"]),
            "nMacs": int(info["numMacs"]),
            "avgPoolExtraActiveT": int(info.get("avgPoolExtraActiveTransistors", 0)),
        }
    except Exception:
        tPerTile = 26 if diff26t else 13
        muxTiles = 0
        unrollTiles = 0
        macsTot = 0
        for ly in layers:
            kind = ly["kind"]
            if kind == "conv":
                dIn = int(ly["cIn"]) * int(ly["k"]) * int(ly["k"])
                cOut = int(ly["cOut"])
                nPos = int(ly["hOut"]) * int(ly["wOut"])
                tIn = (dIn + 15) // 16
                muxTiles += tIn * cOut
                unrollTiles += tIn * cOut * nPos
                macsTot += dIn * cOut * nPos
            elif kind == "dw":
                dIn = int(ly["k"]) * int(ly["k"])
                ch = int(ly["c"])
                nPos = int(ly["hOut"]) * int(ly["wOut"])
                tIn = (dIn + 15) // 16
                muxTiles += tIn * ch
                unrollTiles += tIn * ch * nPos
                macsTot += dIn * ch * nPos
            elif kind == "pw":
                cIn = int(ly["cIn"])
                cOut = int(ly["cOut"])
                nPos = int(ly["hOut"]) * int(ly["wOut"])
                tIn = (cIn + 15) // 16
                muxTiles += tIn * cOut
                unrollTiles += tIn * cOut * nPos
                macsTot += cIn * cOut * nPos
            elif kind == "fc":
                dIn = int(ly["dIn"])
                dOut = int(ly["dOut"])
                tIn = (dIn + 15) // 16
                muxTiles += tIn * dOut
                unrollTiles += tIn * dOut
                macsTot += dIn * dOut
        return {
            "nTilesTimeMux": int(muxTiles),
            "nTilesUnrolled": int(unrollTiles),
            "nCoreTransistorsTimeMux": int(muxTiles * tPerTile),
            "nCoreTransistorsUnrolled": int(unrollTiles * tPerTile),
            "nCoreTransistors": int(muxTiles * tPerTile),
            "nMacs": int(macsTot),
            "avgPoolExtraActiveT": 0,
        }


if hasTorch:
    class _PiecewiseLinearOdeAct(torch.autograd.Function):
        """Piecewise-linear forward interpolation of a calibrated 16 nm ODE curve."""

        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, x0: float, invDx: float, yTbl: torch.Tensor, leak: float):
            nM1 = yTbl.shape[0] - 1
            u = (x - x0) * invDx
            inRange = (u >= 0.0) & (u <= float(nM1))
            # Clamp index to [0, nM1 - 1] so idx + 1 stays in bounds under FP32 rounding
            idx = torch.clamp(torch.floor(u).long(), 0, nM1 - 1)
            frac = torch.clamp(u - idx.to(x.dtype), 0.0, 1.0)
            y0 = yTbl[idx]
            y1 = yTbl[idx + 1]
            out = y0 + frac * (y1 - y0)
            slope = (y1 - y0) * invDx
            gradLocal = torch.where(inRange, torch.clamp(slope, min=leak), torch.full_like(slope, leak))
            ctx.save_for_backward(gradLocal)
            return out

        @staticmethod
        def backward(ctx: Any, gradOut: torch.Tensor):
            (gradLocal,) = ctx.saved_tensors
            return gradOut * gradLocal, None, None, None, None


    class CalibratedFmHopfAct(nn.Module):
        """13T FM Hopf-knee firing-rate activation normalized to [0, 1]."""

        def __init__(self, fmCal: Dict[str, Any], device: torch.device, leak: float = 0.025) -> None:
            super().__init__()
            vg = np.asarray(fmCal["vGrid"], dtype=np.float32)
            fn = np.asarray(fmCal["fGhz"], dtype=np.float32) / float(fmCal["fMaxGhz"])
            self.v0 = float(vg[0])
            self.invDv = float((len(vg) - 1) / max(vg[-1] - vg[0], 1e-6))
            self.vDc = float(fmCal["vDcOp"])
            self.vScale = float(fmCal["vScaleOp"])
            self.leak = float(leak)
            self.register_buffer("yTbl", torch.tensor(fn, dtype=torch.float32, device=device))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            v = self.vDc + self.vScale * z
            return _PiecewiseLinearOdeAct.apply(v, self.v0, self.invDv, self.yTbl, self.leak)


    class CalibratedDiff26tAct(nn.Module):
        """26T zero-centered differential odd activation normalized to [-1, +1]."""

        def __init__(self, fmCal: Dict[str, Any], device: torch.device, leak: float = 0.02) -> None:
            super().__init__()
            zg = np.asarray(fmCal["zDiffGrid"], dtype=np.float32)
            gd = np.asarray(fmCal["gDiffRaw"], dtype=np.float32) / float(fmCal["gDiffMax"])
            self.z0 = float(zg[0])
            self.invDz = float((len(zg) - 1) / max(zg[-1] - zg[0], 1e-6))
            self.leak = float(leak)
            self.register_buffer("yTbl", torch.tensor(gd, dtype=torch.float32, device=device))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return _PiecewiseLinearOdeAct.apply(z, self.z0, self.invDz, self.yTbl, self.leak)


    class SurrogateSpecNet(nn.Module):
        """Dense M2 SpecNet surrogate with 0-T DivNorm and passive linear skip wires."""

        def __init__(
            self,
            dims: Sequence[int],
            fmCal: Dict[str, Any],
            device: torch.device,
            sigmaRel: float = 0.006,
            useDivNorm: bool = True,
            useSkip: bool = True,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.dims = [int(d) for d in dims]
            self.nLayers = len(self.dims) - 1
            self.sigmaRel = float(sigmaRel)
            self.useDivNorm = bool(useDivNorm)
            self.useSkip = bool(useSkip) and (self.nLayers >= 3)
            self.linears = nn.ModuleList([
                nn.Linear(self.dims[i], self.dims[i + 1], bias=True)
                for i in range(self.nLayers)
            ])
            for lin in self.linears:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
                nn.init.zeros_(lin.bias)
            self.act = CalibratedFmHopfAct(fmCal, device=device)
            self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        def forward(self, x: torch.Tensor, returnStats: bool = False):
            h = x
            prevH: Optional[torch.Tensor] = None
            actFracs: List[float] = []
            satFracs: List[float] = []
            for i, lin in enumerate(self.linears):
                z = injectMod6Noise(lin(h), self.sigmaRel, self.training)
                if i < self.nLayers - 1:
                    a = self.act(z)
                    if returnStats:
                        with torch.no_grad():
                            actFracs.append(float((a > 0.05).float().mean().item()))
                            satFracs.append(float((a > 0.95).float().mean().item()))
                    if self.useSkip and prevH is not None and prevH.shape[1] == a.shape[1]:
                        a = 0.5 * (a + prevH)
                    if self.useDivNorm:
                        a = divNorm0tTorch(a, targetRms=0.55)
                    prevH = a
                    h = self.drop(a) if self.training and self.dims[i + 1] >= 32 else a
                else:
                    h = z
            if returnStats:
                return h, {
                    "fmActiveFrac": float(np.mean(actFracs)) if actFracs else 1.0,
                    "fmSatFrac": float(np.mean(satFracs)) if satFracs else 0.0,
                }
            return h

        def exportWeights(self) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {"dims": np.asarray(self.dims, dtype=np.int64)}
            for i, lin in enumerate(self.linears):
                out[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
                out[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
            return out


    class SurrogateConvSpecNet(nn.Module):
        """Hardware-isomorphic D=16 compact CNN (depth 1..3) with passive 2x2 avg pool."""

        def __init__(
            self,
            spec: Dict[str, Any],
            fmCal: Dict[str, Any],
            device: torch.device,
            sigmaRel: float = 0.006,
            dropout: float = 0.10,
            numClasses: int = 10,
        ) -> None:
            super().__init__()
            self.spec = dict(spec)
            self.depth = int(spec["depth"])
            self.c1 = int(spec["c1"])
            self.s1 = int(spec.get("s1", 3))
            self.c2 = int(spec.get("c2", 0))
            self.c3 = int(spec.get("c3", 0))
            self.hFc = int(spec.get("hFc", spec.get("h_fc", 0)))
            self.sigmaRel = float(sigmaRel)
            self.act = CalibratedFmHopfAct(fmCal, device=device)
            self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
            self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

            self.conv1 = nn.Conv2d(1, self.c1, kernel_size=4, stride=self.s1, padding=1, bias=True)
            h = (28 + 2 - 4) // self.s1 + 1
            layersMeta: List[Dict[str, int]] = [
                {"kind": "conv", "cIn": 1, "cOut": self.c1, "k": 4, "hOut": h, "wOut": h}
            ]
            cCur = self.c1

            self.dw2: Optional[nn.Conv2d] = None
            self.pw2: Optional[nn.Conv2d] = None
            self.dw3: Optional[nn.Conv2d] = None
            self.pw3: Optional[nn.Conv2d] = None
            if self.depth == 1:
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
            elif self.depth == 2:
                if self.s1 == 2:
                    h = h // 2
                    layersMeta.append({"kind": "avgpool2x2"})
                self.dw2 = nn.Conv2d(self.c1, self.c1, kernel_size=4, stride=1, padding=1, groups=self.c1, bias=True)
                h = h - 1
                layersMeta.append({"kind": "dw", "c": self.c1, "k": 4, "hOut": h, "wOut": h})
                self.pw2 = nn.Conv2d(self.c1, self.c2, kernel_size=1, stride=1, padding=0, bias=True)
                layersMeta.append({"kind": "pw", "cIn": self.c1, "cOut": self.c2, "hOut": h, "wOut": h})
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
                cCur = self.c2
            elif self.depth == 3:
                if self.s1 == 2:
                    h = h // 2
                    layersMeta.append({"kind": "avgpool2x2"})
                self.dw2 = nn.Conv2d(self.c1, self.c1, kernel_size=4, stride=1, padding=1, groups=self.c1, bias=True)
                h = h - 1
                layersMeta.append({"kind": "dw", "c": self.c1, "k": 4, "hOut": h, "wOut": h})
                self.pw2 = nn.Conv2d(self.c1, self.c2, kernel_size=1, stride=1, padding=0, bias=True)
                layersMeta.append({"kind": "pw", "cIn": self.c1, "cOut": self.c2, "hOut": h, "wOut": h})
                h = h // 2
                layersMeta.append({"kind": "avgpool2x2"})
                # 3x3 depthwise occupies 9 of 16 tones in one D=16 tile
                self.dw3 = nn.Conv2d(self.c2, self.c2, kernel_size=3, stride=1, padding=1, groups=self.c2, bias=True)
                layersMeta.append({"kind": "dw", "c": self.c2, "k": 3, "hOut": h, "wOut": h})
                self.pw3 = nn.Conv2d(self.c2, self.c3, kernel_size=1, stride=1, padding=0, bias=True)
                layersMeta.append({"kind": "pw", "cIn": self.c2, "cOut": self.c3, "hOut": h, "wOut": h})
                if h >= 4:
                    h = h // 2
                    layersMeta.append({"kind": "avgpool2x2"})
                cCur = self.c3
            else:
                raise ValueError(f"Unsupported M2C depth: {self.depth}")

            self.flatDim = cCur * h * h
            self.spatialOut = h
            self.fc1: Optional[nn.Linear] = None
            if self.hFc > 0:
                self.fc1 = nn.Linear(self.flatDim, self.hFc, bias=True)
                self.fcOut = nn.Linear(self.hFc, numClasses, bias=True)
                layersMeta.append({"kind": "fc", "dIn": self.flatDim, "dOut": self.hFc})
                layersMeta.append({"kind": "fc", "dIn": self.hFc, "dOut": numClasses})
            else:
                self.fcOut = nn.Linear(self.flatDim, numClasses, bias=True)
                layersMeta.append({"kind": "fc", "dIn": self.flatDim, "dOut": numClasses})

            self.layersMeta = layersMeta
            for mod in self.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)

        def forward(self, x28: torch.Tensor, returnStats: bool = False):
            x = x28.unsqueeze(1) if x28.ndim == 3 else x28
            actF: List[float] = []
            satF: List[float] = []

            def _fm(z: torch.Tensor) -> torch.Tensor:
                a = self.act(z)
                if returnStats:
                    with torch.no_grad():
                        actF.append(float((a > 0.05).float().mean().item()))
                        satF.append(float((a > 0.95).float().mean().item()))
                return a

            h = _fm(injectMod6Noise(self.conv1(x), self.sigmaRel, self.training))
            if self.depth == 1:
                h = divNorm0tTorch(self.pool(h), targetRms=0.55)
            elif self.depth == 2:
                if self.s1 == 2:
                    h = self.pool(h)
                h = divNorm0tTorch(h, targetRms=0.55)
                h = injectMod6Noise(self.dw2(h), self.sigmaRel, self.training)  # type: ignore[misc]
                h = _fm(injectMod6Noise(self.pw2(h), self.sigmaRel, self.training))  # type: ignore[misc]
                h = divNorm0tTorch(self.pool(h), targetRms=0.55)
            else:
                if self.s1 == 2:
                    h = self.pool(h)
                h = divNorm0tTorch(h, targetRms=0.55)
                h = injectMod6Noise(self.dw2(h), self.sigmaRel, self.training)  # type: ignore[misc]
                h = _fm(injectMod6Noise(self.pw2(h), self.sigmaRel, self.training))  # type: ignore[misc]
                h = divNorm0tTorch(self.pool(h), targetRms=0.55)
                h = injectMod6Noise(self.dw3(h), self.sigmaRel, self.training)  # type: ignore[misc]
                h = _fm(injectMod6Noise(self.pw3(h), self.sigmaRel, self.training))  # type: ignore[misc]
                if h.shape[-1] >= 4:
                    h = self.pool(h)
                h = divNorm0tTorch(h, targetRms=0.55)

            h = h.flatten(1)
            if self.fc1 is not None:
                h = self.drop(h) if self.training else h
                h = divNorm0tTorch(
                    _fm(injectMod6Noise(self.fc1(h), self.sigmaRel, self.training)),
                    targetRms=0.55,
                )
            h = self.drop(h) if self.training and self.hFc >= 32 else h
            logits = injectMod6Noise(self.fcOut(h), self.sigmaRel, self.training)
            if returnStats:
                return logits, {
                    "fmActiveFrac": float(np.mean(actF)) if actF else 1.0,
                    "fmSatFrac": float(np.mean(satF)) if satF else 0.0,
                }
            return logits

        def clampAllTiles(self) -> None:
            for mod in self.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    clampD16TilesInplace(mod.weight, nSigma=3.0)

        def exportWeights(self) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            for name, param in self.named_parameters():
                out[name.replace(".", "_")] = param.detach().cpu().numpy().astype(np.float64)
            return out


def divNorm0tTorch(x: Any, targetRms: float = 0.55, eps: float = 1e-3) -> Any:
    """Zero-transistor shared-bus and series-stacked tail divisive normalization."""
    requireTorch("divNorm0tTorch")
    if x.ndim == 2:
        rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + eps * eps)
    else:
        rms = torch.sqrt(torch.mean(x * x, dim=(1, 2, 3), keepdim=True) + eps * eps)
    gain = torch.clamp(targetRms / rms, 0.15, 4.5)
    return x * gain


def injectMod6Noise(y: Any, sigmaRel: float, training: bool) -> Any:
    """Inject calibrated Mod-6 D=16 analog dot-product noise during training."""
    requireTorch("injectMod6Noise")
    if (not training) or sigmaRel <= 0.0:
        return y
    with torch.no_grad():
        if y.ndim == 2:
            rms = torch.sqrt(torch.mean(y * y, dim=1, keepdim=True) + 1e-6)
        else:
            rms = torch.sqrt(torch.mean(y * y, dim=(1, 2, 3), keepdim=True) + 1e-6)
    return y + torch.randn_like(y) * (sigmaRel * rms)


def clampD16TilesInplace(weight: Any, nSigma: float = 3.0) -> None:
    """Clamp weight tensor in-place to +/-nSigma per D=16 input tile on-device."""
    requireTorch("clampD16TilesInplace")
    with torch.no_grad():
        if weight.ndim == 4:
            clampD16TilesInplace(weight.view(weight.shape[0], -1), nSigma=nSigma)
            return
        if weight.ndim != 2:
            return
        outDim, inDim = weight.shape
        floorLim = torch.clamp(0.25 * torch.sqrt(torch.mean(weight * weight) + 1e-10), min=1e-3)
        if inDim <= 16:
            if weight.numel() > 1:
                lim = torch.maximum(nSigma * torch.std(weight), floorLim)
                torch.clamp_(weight, min=-lim, max=lim)
            return
        if inDim % 16 == 0 and weight.is_contiguous():
            tiles = weight.view(outDim, inDim // 16, 16)
            sigs = torch.std(tiles, dim=(0, 2), keepdim=True)
            lims = torch.maximum(nSigma * sigs, floorLim)
            torch.clamp_(tiles, min=-lims, max=lims)
            return
        for c0 in range(0, inDim, 16):
            tile = weight[:, c0:min(inDim, c0 + 16)]
            if tile.numel() > 1:
                lim = torch.maximum(nSigma * torch.std(tile), floorLim)
                torch.clamp_(tile, min=-lim, max=lim)


def augmentImages28(x28: Any, allowHflip: bool = False) -> Any:
    """Apply +/-1 px zero-padded random shift and optional horizontal flip (p=0.5)."""
    requireTorch("augmentImages28")
    batchSize, height, width = x28.shape
    out = x28
    if allowHflip:
        flipMask = torch.rand(batchSize, 1, 1, device=x28.device) < 0.5
        out = torch.where(flipMask, torch.flip(out, dims=[2]), out)
    padded = F.pad(out.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0).squeeze(1)
    res = torch.empty_like(out)
    step = max(1, (batchSize + 3) // 4)
    for grp in range(4):
        s0 = grp * step
        s1 = min(batchSize, s0 + step)
        if s0 >= s1:
            break
        dy = int(torch.randint(-1, 2, (1,)).item())
        dx = int(torch.randint(-1, 2, (1,)).item())
        res[s0:s1] = padded[s0:s1, 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
    return res


def trainSpecNet(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xVal: np.ndarray,
    yVal: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    dims: Sequence[int],
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    vdd: float = 0.75,
    diff26t: bool = True,
    useDivNorm: bool = True,
    useSkip: bool = True,
    maxEpochs: int = 160,
    patience: int = 18,
    batchSize: int = 512,
    lr: float = 4.2e-3,
    weightDecay: float = 1e-4,
    labelSmoothing: float = 0.05,
    dropout: float = 0.05,
    seed: int = 42,
    augImgs28: Optional[np.ndarray] = None,
    augKDct: Optional[np.ndarray] = None,
    augMu: Optional[np.ndarray] = None,
    augSd: Optional[np.ndarray] = None,
    allowHflip: bool = False,
) -> Dict[str, Any]:
    """Train dense M2 SpecNet using physics-aware calibrated FM Hopf surrogates."""
    requireTorch("trainSpecNet")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    fmCal = pickFmCal(calDict, vdd)
    sigmaRel = getMod6Sigma(calDict, vdd, diff26t)
    dIn = int(dims[0])
    model = SurrogateSpecNet(
        dims=dims,
        fmCal=fmCal,
        device=dev,
        sigmaRel=sigmaRel,
        useDivNorm=useDivNorm,
        useSkip=useSkip,
        dropout=dropout,
    ).to(dev)

    useAug = (
        augImgs28 is not None
        and augKDct is not None
        and augMu is not None
        and augSd is not None
    )
    if useAug:
        xTrImgT = torch.tensor(augImgs28, dtype=torch.float32, device=dev)
        kMatT = torch.tensor(augKDct[:, :dIn], dtype=torch.float32, device=dev)  # type: ignore[index]
        muT = torch.tensor(augMu[:dIn], dtype=torch.float32, device=dev)  # type: ignore[index]
        sdT = torch.tensor(augSd[:dIn], dtype=torch.float32, device=dev)  # type: ignore[index]
        xTrT = None
    else:
        xTrImgT = kMatT = muT = sdT = None
        xTrT = torch.tensor(xTr[:, :dIn], dtype=torch.float32, device=dev)

    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal[:, :dIn], dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe[:, :dIn], dtype=torch.float32, device=dev)

    nTr = len(yTr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=maxEpochs, eta_min=lr * 0.02)
    crit = nn.CrossEntropyLoss(label_smoothing=labelSmoothing)

    bestVal = -1.0
    bestEp = 0
    bestState = copy.deepcopy(model.state_dict())
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0

    while ep < curMax:
        model.train()
        perm = torch.randperm(nTr, device=dev)
        lossAcc = torch.zeros((), dtype=torch.float32, device=dev)
        nBatches = 0
        for st in range(0, nTr, batchSize):
            idx = perm[st:st + batchSize]
            if useAug:
                imgsB = augmentImages28(xTrImgT[idx], allowHflip=allowHflip)  # type: ignore[index]
                rawD = imgsB.reshape(len(idx), 784) @ kMatT
                xb = torch.clamp((rawD - muT) / sdT, -3.0, 3.0) / 3.0
            else:
                xb = xTrT[idx]  # type: ignore[index]
            yb = yTrT[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for lin in model.linears:
                clampD16TilesInplace(lin.weight, nSigma=3.0)
            lossAcc = lossAcc + loss.detach()
            nBatches += 1
        sched.step()
        trLossHist.append(float(lossAcc.item()) / max(nBatches, 1))

        model.eval()
        with torch.no_grad():
            lv = model(xValT)
            va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
        valAccHist.append(va)
        ep += 1
        if va > bestVal + 0.02:
            bestVal = va
            bestEp = ep
            bestState = copy.deepcopy(model.state_dict())
            noImp = 0
        else:
            noImp += 1
            if noImp >= patience and ep >= min(35, maxEpochs // 2):
                break
        if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
            curMax += 40
            nExt += 1
            for pg in opt.param_groups:
                pg["lr"] = max(pg["lr"], lr * 0.12)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=lr * 0.01)
            noImp = 0

    model.load_state_dict(bestState)
    model.eval()
    with torch.no_grad():
        logitsTe, hStats = model(xTeT, returnStats=True)
        logitsTeNp = logitsTe.cpu().numpy().astype(np.float32)
        logitsValNp = model(xValT).cpu().numpy().astype(np.float32)
    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))

    tc = _countDenseFallback(dims, diff26t=diff26t)
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    mKey = getMod6Key(vdd, diff26t)
    mEntry = calDict.get(mKey) or calDict["mod60p7526tTw050" if diff26t else "mod60p7513tTw075"]
    estEnergyFj = tc["nD16Tiles"] * float(mEntry["energyFjPerD16Tile"])
    return {
        "dims": [int(d) for d in dims],
        "vdd": float(vdd),
        "diff26t": bool(diff26t),
        "useDivNorm": bool(useDivNorm),
        "useSkip": bool(useSkip and len(dims) - 1 >= 3),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": model.exportWeights(),
        "health": hStats,
        "estEnergyFj": float(estEnergyFj),
        **tc,
        **meta,
    }


def trainConvSpecNet(
    xTr28: np.ndarray,
    yTr: np.ndarray,
    xVal28: np.ndarray,
    yVal: np.ndarray,
    xTe28: np.ndarray,
    yTe: np.ndarray,
    spec: Dict[str, Any],
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    allowHflip: bool = False,
    vdd: float = 0.75,
    diff26t: bool = True,
    maxEpochs: int = 150,
    patience: int = 18,
    batchSize: int = 512,
    lr: float = 4.2e-3,
    weightDecay: float = 1.5e-4,
    labelSmoothing: float = 0.05,
    numClasses: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train compact D=16 M2C ConvSpecNet (1/2/3 conv stages + passive 2x2 avg pool)."""
    requireTorch("trainConvSpecNet")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    fmCal = pickFmCal(calDict, vdd)
    sigmaRel = getMod6Sigma(calDict, vdd, diff26t)
    c1 = int(spec["c1"])
    drop = 0.0 if c1 <= 4 else (0.06 if c1 <= 16 else 0.12)
    model = SurrogateConvSpecNet(
        spec, fmCal, dev, sigmaRel=sigmaRel, dropout=drop, numClasses=numClasses
    ).to(dev)

    xTrT = torch.tensor(xTr28, dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal28, dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe28, dtype=torch.float32, device=dev)

    nTr = len(yTr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=maxEpochs, eta_min=lr * 0.015)
    crit = nn.CrossEntropyLoss(label_smoothing=labelSmoothing)

    bestVal = -1.0
    bestEp = 0
    bestState = copy.deepcopy(model.state_dict())
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0

    def _evalBatched(xt: torch.Tensor, getStats: bool = False):
        chunks = []
        statList = []
        with torch.no_grad():
            for s in range(0, len(xt), 1024):
                if getStats and s == 0:
                    lg, hs = model(xt[s:s + 1024], returnStats=True)
                    statList.append(hs)
                else:
                    lg = model(xt[s:s + 1024])
                chunks.append(lg)
        out = torch.cat(chunks, dim=0)
        return (out, statList[0]) if getStats else out

    while ep < curMax:
        model.train()
        perm = torch.randperm(nTr, device=dev)
        lossSum = 0.0
        nb = 0
        for st in range(0, nTr, batchSize):
            idx = perm[st:st + batchSize]
            xb = augmentImages28(xTrT[idx], allowHflip=allowHflip)
            yb = yTrT[idx]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            model.clampAllTiles()
            lossSum += float(loss.item())
            nb += 1
        sched.step()
        trLossHist.append(lossSum / max(nb, 1))

        model.eval()
        lv = _evalBatched(xValT)
        va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
        valAccHist.append(va)
        ep += 1
        if va > bestVal + 0.02:
            bestVal = va
            bestEp = ep
            bestState = copy.deepcopy(model.state_dict())
            noImp = 0
        else:
            noImp += 1
            if noImp >= patience and ep >= min(40, maxEpochs // 2):
                break
        if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
            curMax += 40
            nExt += 1
            for pg in opt.param_groups:
                pg["lr"] = max(pg["lr"], lr * 0.12)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=lr * 0.01)
            noImp = 0

    model.load_state_dict(bestState)
    model.eval()
    logitsTe, hStats = _evalBatched(xTeT, getStats=True)
    logitsTeNp = logitsTe.cpu().numpy().astype(np.float32)
    logitsValNp = _evalBatched(xValT).cpu().numpy().astype(np.float32)
    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))

    tc = _countConvFallback(model.layersMeta, diff26t=diff26t)
    mKey = getMod6Key(vdd, diff26t)
    mEntry = calDict.get(mKey) or calDict["mod60p7526tTw050" if diff26t else "mod60p7513tTw075"]
    estEnergyFj = tc["nTilesUnrolled"] * float(mEntry["energyFjPerD16Tile"])
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    return {
        "spec": dict(spec),
        "layersMeta": model.layersMeta,
        "vdd": float(vdd),
        "diff26t": bool(diff26t),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": model.exportWeights(),
        "health": hStats,
        "estEnergyFj": float(estEnergyFj),
        **tc,
        **meta,
    }


__all__ = [
    "augmentImages28",
    "buildValGatedMeta",
    "clampD16TilesInplace",
    "computeLast10Slope",
    "divNorm0tTorch",
    "hasTorch",
    "injectMod6Noise",
    "requireTorch",
    "resolveDevice",
    "seedEverything",
    "trainConvSpecNet",
    "trainSpecNet",
]
if hasTorch:
    __all__.extend([
        "CalibratedDiff26tAct",
        "CalibratedFmHopfAct",
        "SurrogateConvSpecNet",
        "SurrogateSpecNet",
    ])
