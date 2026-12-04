# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Differentiable Tier-1 surrogate layers with Tier-2 8-node continuous ODE dispatch."""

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
    hasTorch,
    mod6TileDim,
    nn,
    requireTorch,
    torch,
    transistorsPerCell,
    transistorsPerDiffPair,
)
from ..families.family2RcSynapse import defaultVb0BiasV
from ..families.family3RingCoupled import defaultGBudgetUs, defaultRingCapF
from ..families.family4TemporalT import (
    cellsPerJeffressUnit,
    defaultInjectFreqGhz,
    defaultVth1V,
    defaultVth2V,
    defaultZIsoOhm,
    transistorsPerJeffressUnit,
)
from .encoders import passiveAvgPool2x2


def _getKey(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    if default is not None:
        return default
    raise KeyError(f"Expected one of {keys} in mapping.")


def _asPair(value: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected 2-tuple, got {value}.")
        return int(value[0]), int(value[1])
    v = int(value)
    return v, v


def _analyticalFmCurveFallback(vdd: float) -> Dict[str, Any]:
    """Deterministic fallback FM Hopf-knee curve used before live ODE calibration runs."""
    vddF = float(vdd)
    nPts = 61
    vs = np.linspace(0.05, vddF, nPts, dtype=np.float64)
    if abs(vddF - 0.60) < 0.04:
        vDram, fMaxRef, vOnsetRef, slopeRef, pUw = 0.58, 15.2, 0.30, 14.0, 9.5
    elif abs(vddF - 0.90) < 0.04:
        vDram, fMaxRef, vOnsetRef, slopeRef, pUw = 0.72, 49.0, 0.34, 11.5, 29.0
    else:
        vDram, fMaxRef, vOnsetRef, slopeRef, pUw = 0.72, 28.5, 0.32, 12.5, 17.5

    # Smooth supercritical Andronov-Hopf onset (zero below threshold, saturating near VDD).
    over = np.maximum(vs - vOnsetRef, 0.0)
    span = max(vddF - vOnsetRef, 0.12)
    fNormRaw = np.tanh((over / (0.62 * span)) ** 0.85)
    gate = 1.0 / (1.0 + np.exp(-slopeRef * (vs - (vOnsetRef + 0.015))))
    fGhz = fMaxRef * np.where(vs >= vOnsetRef, fNormRaw * gate, 0.0)
    fMax = max(float(np.max(fGhz)), 1.0)
    fNorm = fGhz / fMax

    activeIdx = np.where(fNorm >= 0.05)[0]
    vOnset = float(vs[activeIdx[0]]) if len(activeIdx) > 0 else 0.35 * vddF
    idx25 = np.where(fNorm >= 0.25)[0]
    idx50 = np.where(fNorm >= 0.50)[0]
    idx90 = np.where(fNorm >= 0.90)[0]
    v25 = float(vs[idx25[0]]) if len(idx25) > 0 else 0.48 * vddF
    v50 = float(vs[idx50[0]]) if len(idx50) > 0 else 0.58 * vddF
    v90 = float(vs[idx90[0]]) if len(idx90) > 0 else 0.88 * vddF

    if abs(vddF - 0.75) < 0.02:
        vDcOp, vScaleOp = 0.35, 0.22
    elif abs(vddF - 0.60) < 0.02:
        vDcOp = float(np.clip(vOnset + 0.02, 0.20, 0.42))
        vScaleOp = float(np.clip(0.55 * (v90 - vOnset + 0.08), 0.10, 0.20))
    else:
        vDcOp, vScaleOp = 0.44, 0.24

    vMid = float(np.clip(v50, 0.25 * vddF, 0.78 * vddF))
    vDiffScale = float(np.clip(0.65 * max(v90 - vOnset, 0.16), 0.12, 0.24))
    zGrid = np.linspace(-3.0, 3.0, 121, dtype=np.float64)
    fp = np.interp(np.clip(vMid + vDiffScale * zGrid, vs[0], vs[-1]), vs, fNorm)
    fm = np.interp(np.clip(vMid - vDiffScale * zGrid, vs[0], vs[-1]), vs, fNorm)
    gDiff = fp - fm
    gDiffMax = max(float(np.max(np.abs(gDiff))), 1.0e-4)

    return {
        "vdd": vddF,
        "vDram": vDram,
        "vGrid": vs.tolist(),
        "fGhz": fGhz.tolist(),
        "fMaxGhz": fMax,
        "vOnset": vOnset,
        "v25": v25,
        "v50": v50,
        "v90": v90,
        "vDcOp": vDcOp,
        "vScaleOp": vScaleOp,
        "vMidDiff": vMid,
        "vScaleDiff": vDiffScale,
        "zDiffGrid": zGrid.tolist(),
        "gDiffRaw": gDiff.tolist(),
        "gDiffMax": gDiffMax,
        "powerUwPerCell": pUw,
    }


def resolveFmCalibration(
    fmCal: Optional[Mapping[str, Any]] = None,
    vdd: float = 0.75,
) -> Dict[str, Any]:
    """Select an FM curve dictionary from a rail entry, full bundle, or default preset."""
    if fmCal is not None:
        if "vGrid" in fmCal or "v_grid" in fmCal:
            return dict(fmCal)
        if abs(vdd - 0.60) < 0.02:
            sub = _getKey(fmCal, "fm0p60", "fm_0p60", default=None)
        elif abs(vdd - 0.90) < 0.02:
            sub = _getKey(fmCal, "fm0p90", "fm_0p90", default=None)
        else:
            sub = _getKey(fmCal, "fm0p75", "fm_0p75", default=None)
        if sub is not None:
            return dict(sub)

    try:
        from ..training.calibration import getDefault16nmCalibration

        bundle = getDefault16nmCalibration()
        return resolveFmCalibration(bundle, vdd=vdd)
    except Exception:
        return _analyticalFmCurveFallback(vdd=vdd)


def resolvePhasePropCalibration(
    phaseCal: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve the 1:1 VDD-locked Adler phase calibration table."""
    if phaseCal is not None:
        if "wGrid" in phaseCal or "w_grid" in phaseCal:
            return dict(phaseCal)
        sub = _getKey(phaseCal, "phaseprop", "phaseProp", default=None)
        if sub is not None:
            return dict(sub)

    try:
        from ..training.calibration import getDefault16nmCalibration

        bundle = getDefault16nmCalibration()
        sub = _getKey(bundle, "phaseprop", "phaseProp", default=None)
        if sub is not None:
            return dict(sub)
    except Exception:
        pass

    wGrid = np.linspace(0.66, 0.74, 17, dtype=np.float64)
    u = np.linspace(-0.96, 0.96, 17, dtype=np.float64)
    phiRad = np.arcsin(u) * (math.radians(69.0) / math.asin(0.96))
    dphiDw = np.gradient(phiRad, wGrid)
    return {
        "wGrid": wGrid.tolist(),
        "phiRad": phiRad.tolist(),
        "dphiDw": dphiDw.tolist(),
        "spanDeg": float(math.degrees(phiRad[-1] - phiRad[0])),
    }


def _extractOutputArray(res: Mapping[str, Any], *keys: str) -> np.ndarray:
    return np.asarray(_getKey(res, *keys), dtype=np.float64)


def _scaledTiledMatvecOde(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    vdd: float = 0.75,
    differential26t: bool = True,
    tWinScale: float = 0.50,
    gainCal: float = 1.0,
    mismatchTiles: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate ``x @ weight.T`` per D=16 tile with constant-L2 RF PAPR back-off.

    Each 16-tone tile independently bounds ``||xTile||_2 <= 1.05`` and
    ``||wTile||_2 <= 1.25`` so correlated inputs stay inside the series-stacked tail
    linear mixing window before delegating to ``larshTiledMatvecOde``.
    """
    from ..core.primitives import larshTiledMatvecOde

    x64 = np.ascontiguousarray(x, dtype=np.float64)
    w64 = np.ascontiguousarray(weight, dtype=np.float64)
    batchSize, dIn = x64.shape
    dOut, dW = w64.shape
    if dIn != dW:
        raise ValueError(f"Dimension mismatch: x={x64.shape}, weight={w64.shape}.")
    numTiles = (dIn + mod6TileDim - 1) // mod6TileDim
    nSgn = 2 if differential26t else 1
    yTotal = np.zeros((batchSize, dOut), dtype=np.float64)

    for ti in range(numTiles):
        c0 = mod6TileDim * ti
        c1 = min(dIn, c0 + mod6TileDim)
        xTile = x64[:, c0:c1]
        wTile = w64[:, c0:c1]

        xL2 = np.linalg.norm(xTile, axis=1)
        xScale = max(
            float(np.percentile(np.abs(xTile), 99.7)),
            float(np.percentile(xL2, 99.0)) / 1.05,
            1.0e-6,
        )
        xNorm = np.clip(xTile / xScale, -1.0, 1.0)

        wL2 = np.linalg.norm(wTile, axis=1)
        wScale = np.maximum(np.maximum(np.max(np.abs(wTile), axis=1), wL2 / 1.25), 1.0e-6)
        wNorm = wTile / wScale[:, None]

        mmTile = None
        if mismatchTiles is not None:
            strideM = nSgn * dOut
            lo = (ti * strideM) % mismatchTiles.shape[0]
            idxM = (lo + np.arange(strideM)) % mismatchTiles.shape[0]
            mmTile = mismatchTiles[idxM]

        res = larshTiledMatvecOde(
            xNorm,
            wNorm,
            vdd=float(vdd),
            differential26t=bool(differential26t),
            mismatchTiles=mmTile,
            tWinScale=float(tWinScale),
        )
        yTile = _extractOutputArray(res, "Y", "y")
        yTotal += (yTile / max(float(gainCal), 1.0e-6)) * (xScale * wScale[None, :])

    return yTotal


def _im2colNumpy(
    xNchw: np.ndarray,
    kH: int,
    kW: int,
    strideH: int,
    strideW: int,
    padH: int,
    padW: int,
) -> Tuple[np.ndarray, int, int]:
    """Unfold ``[N, C, H, W]`` into ``[N, hOut, wOut, C * kH * kW]`` patches."""
    n, c, h, w = xNchw.shape
    if padH > 0 or padW > 0:
        xp = np.pad(
            xNchw,
            ((0, 0), (0, 0), (padH, padH), (padW, padW)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        xp = xNchw
    hOut = (h + 2 * padH - kH) // strideH + 1
    wOut = (w + 2 * padW - kW) // strideW + 1
    out = np.empty((n, hOut, wOut, c, kH, kW), dtype=np.float64)
    for r in range(hOut):
        r0 = r * strideH
        for col in range(wOut):
            c0 = col * strideW
            out[:, r, col] = xp[:, :, r0:r0 + kH, c0:c0 + kW]
    return out.reshape(n, hOut, wOut, c * kH * kW), hOut, wOut


if hasTorch:

    class _PiecewiseLinearOdeAct(torch.autograd.Function):
        """Piecewise-linear forward interpolation of calibrated 16 nm FinFET ODE curves."""

        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            x0: float,
            invDx: float,
            yTbl: Any,
            leak: float,
        ) -> Any:
            nM1 = yTbl.shape[0] - 1
            u = (x - x0) * invDx
            inRange = (u >= 0.0) & (u <= float(nM1))
            # Clamp floor index to [0, nM1 - 1] so idx + 1 never wraps past yTbl under FP32 rounding.
            idx = torch.clamp(torch.floor(u).long(), 0, nM1 - 1)
            frac = torch.clamp(u - idx.to(x.dtype), 0.0, 1.0)
            y0 = yTbl[idx]
            y1 = yTbl[idx + 1]
            out = y0 + frac * (y1 - y0)
            slope = (y1 - y0) * invDx
            gradLocal = torch.where(
                inRange,
                torch.clamp(slope, min=leak),
                torch.full_like(slope, leak),
            )
            ctx.save_for_backward(gradLocal)
            return out

        @staticmethod
        def backward(ctx: Any, gradOut: Any) -> Tuple[Any, None, None, None, None]:
            (gradLocal,) = ctx.saved_tensors
            return gradOut * gradLocal, None, None, None, None

else:
    _PiecewiseLinearOdeAct = None  # type: ignore[assignment]


def divNorm0t(x: Any, targetRms: float = 0.55, eps: float = 1.0e-3) -> Any:
    """Zero-transistor Carandini-Heeger shared-bus + series-stacked tail RMS normalization.

    Bounds the multiplicative gain to ``[0.15, 4.5]`` matching the measured dual-port
    automatic gain-control window. Works on both PyTorch tensors and NumPy arrays.
    """
    if hasTorch and torch is not None and isinstance(x, torch.Tensor):
        if x.ndim == 2:
            rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + eps * eps)
        elif x.ndim == 4:
            rms = torch.sqrt(torch.mean(x * x, dim=(1, 2, 3), keepdim=True) + eps * eps)
        else:
            dims = tuple(range(1, x.ndim)) if x.ndim > 1 else (0,)
            rms = torch.sqrt(torch.mean(x * x, dim=dims, keepdim=True) + eps * eps)
        gain = torch.clamp(float(targetRms) / rms, 0.15, 4.5)
        return x * gain

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        rms = np.sqrt(np.mean(arr * arr, axis=1, keepdims=True) + eps * eps)
    elif arr.ndim == 4:
        rms = np.sqrt(np.mean(arr * arr, axis=(1, 2, 3), keepdims=True) + eps * eps)
    else:
        axes = tuple(range(1, arr.ndim)) if arr.ndim > 1 else (0,)
        rms = np.sqrt(np.mean(arr * arr, axis=axes, keepdims=True) + eps * eps)
    gain = np.clip(float(targetRms) / rms, 0.15, 4.5)
    return arr * gain


def injectMod6Noise(y: Any, sigmaRel: float, training: bool) -> Any:
    """Inject calibrated Mod-6 D=16 analog dot-product noise during surrogate training."""
    if (not training) or float(sigmaRel) <= 0.0:
        return y
    requireTorch("injectMod6Noise")
    with torch.no_grad():
        if y.ndim == 2:
            rms = torch.sqrt(torch.mean(y * y, dim=1, keepdim=True) + 1.0e-6)
        elif y.ndim == 4:
            rms = torch.sqrt(torch.mean(y * y, dim=(1, 2, 3), keepdim=True) + 1.0e-6)
        else:
            rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1.0e-6)
    return y + torch.randn_like(y) * (float(sigmaRel) * rms)


def clampD16TilesInplace(weight: Any, nSigma: float = 3.0) -> None:
    """Clamp each D=16 weight tile in place to ``[-nSigma * std, +nSigma * std]``.

    Runs strictly on-device without CPU-GPU ``.item()`` synchronization stalls.
    """
    requireTorch("clampD16TilesInplace")
    with torch.no_grad():
        if weight.ndim == 4:
            clampD16TilesInplace(weight.view(weight.shape[0], -1), nSigma=nSigma)
            return
        if weight.ndim != 2:
            return
        rows, cols = weight.shape
        floorLim = torch.clamp(0.25 * torch.sqrt(torch.mean(weight * weight) + 1.0e-10), min=1.0e-3)
        ns = float(nSigma)
        if cols <= mod6TileDim:
            if weight.numel() > 1:
                lim = torch.maximum(ns * torch.std(weight), floorLim)
                torch.clamp_(weight, min=-lim, max=lim)
            return
        if cols % mod6TileDim == 0 and weight.is_contiguous():
            tiles = weight.view(rows, cols // mod6TileDim, mod6TileDim)
            sigs = torch.std(tiles, dim=(0, 2), keepdim=True)
            lims = torch.maximum(ns * sigs, floorLim)
            torch.clamp_(tiles, min=-lims, max=lims)
            return
        for c0 in range(0, cols, mod6TileDim):
            tile = weight[:, c0:min(cols, c0 + mod6TileDim)]
            if tile.numel() > 1:
                lim = torch.maximum(ns * torch.std(tile), floorLim)
                torch.clamp_(tile, min=-lim, max=lim)


def _projectAdler26tSte(theta: Any, halfSpanRad: float) -> Tuple[Any, Any, Any]:
    """Project angle ``theta`` onto 26T 4-quadrant ``s * exp(j * phi)`` using STE.

    ``s in {-1, +1}`` models differential polarity switching (0 / 180 deg) and
    ``phi in [-halfSpanRad, +halfSpanRad]`` stays strictly inside the calibrated
    1:1 VDD-locked Adler phase window.
    """
    requireTorch("_projectAdler26tSte")
    tw = torch.atan2(torch.sin(theta), torch.cos(theta))
    flip = tw.abs() > (0.5 * math.pi)
    sgn = torch.where(flip, -torch.ones_like(tw), torch.ones_like(tw))
    phiRaw = torch.where(flip, torch.atan2(torch.sin(tw - math.pi), torch.cos(tw - math.pi)), tw)
    phiClamped = torch.clamp(phiRaw, -float(halfSpanRad), float(halfSpanRad))
    wrHw = sgn * torch.cos(phiClamped)
    wiHw = sgn * torch.sin(phiClamped)
    wr = torch.cos(theta) + (wrHw - torch.cos(theta)).detach()
    wi = torch.sin(theta) + (wiHw - torch.sin(theta)).detach()
    return wr, wi, phiClamped


projectAdler26tSte = _projectAdler26tSte


class LarshFmHopfAct(LarshFamilyModule):
    """Calibrated 13T FM Hopf-knee firing-rate activation ``f(vDc + vScale * z) / fMax``."""

    def __init__(
        self,
        fmCal: Optional[Mapping[str, Any]] = None,
        *,
        vdd: float = 0.75,
        device: Optional[Any] = None,
        leak: float = 0.025,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshFmHopfAct")
        cal = resolveFmCalibration(fmCal, vdd=vdd)
        calVdd = float(cal.get("vdd", vdd))
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=calVdd,
            differential26t=False,
        )
        vg = np.asarray(_getKey(cal, "vGrid", "v_grid"), dtype=np.float32)
        fg = np.asarray(_getKey(cal, "fGhz", "f_ghz"), dtype=np.float32)
        self.fMaxGhz = float(_getKey(cal, "fMaxGhz", "f_max_ghz"))
        fn = fg / max(self.fMaxGhz, 1.0e-6)
        self.v0 = float(vg[0])
        self.invDv = float((len(vg) - 1) / max(float(vg[-1] - vg[0]), 1.0e-6))
        self.vDc = float(_getKey(cal, "vDcOp", "v_dc_op"))
        self.vScale = float(_getKey(cal, "vScaleOp", "v_scale_op"))
        self.vDram = float(_getKey(cal, "vDram", "v_dram", default=0.72))
        self.leak = float(leak)
        tbl = torch.tensor(fn, dtype=torch.float32, device=device)
        self.register_buffer("yTbl", tbl)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        # Fused inside the driving 13T/26T neuron core: 0 extra active transistors.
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

    def forward(self, z: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(z.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=z.dtype, device=z.device)
        v = self.vDc + self.vScale * z
        return _PiecewiseLinearOdeAct.apply(v, self.v0, self.invDv, self.yTbl, self.leak)

    def forwardOde(
        self,
        zNumpy: np.ndarray,
        *,
        mismatch: Optional[np.ndarray] = None,
        tStopNs: float = 1.5,
        maxCells: int = 32768,
        **kwargs: Any,
    ) -> np.ndarray:
        from ..core.primitives import larshFmRateActivationOde

        z64 = np.asarray(zNumpy, dtype=np.float64)
        origShape = z64.shape
        batchSize = origShape[0] if z64.ndim >= 1 else 1
        nCols = int(np.prod(origShape[1:])) if z64.ndim >= 2 else 1
        flat2d = z64.reshape(batchSize, nCols)
        bChunk = max(1, min(batchSize, int(maxCells) // max(nCols, 1)))
        out = np.empty_like(flat2d)
        for b0 in range(0, batchSize, bChunk):
            b1 = min(batchSize, b0 + bChunk)
            res = larshFmRateActivationOde(
                flat2d[b0:b1],
                vDc=self.vDc,
                vScale=self.vScale,
                vDram=self.vDram,
                vdd=self.operatingConfig.vdd,
                mismatch=mismatch,
                tStopNs=float(tStopNs),
            )
            rates = _extractOutputArray(res, "ratesGhz", "rates_ghz")
            out[b0:b1] = rates / max(self.fMaxGhz, 1.0e-6)
        return out.reshape(origShape)


class LarshDiff26tAct(LarshFamilyModule):
    """Calibrated 26T zero-centered differential odd activation in ``[-1, +1]``."""

    def __init__(
        self,
        fmCal: Optional[Mapping[str, Any]] = None,
        *,
        vdd: float = 0.75,
        device: Optional[Any] = None,
        leak: float = 0.02,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshDiff26tAct")
        cal = resolveFmCalibration(fmCal, vdd=vdd)
        calVdd = float(cal.get("vdd", vdd))
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=calVdd,
            differential26t=True,
        )
        zg = np.asarray(_getKey(cal, "zDiffGrid", "z_diff_grid"), dtype=np.float32)
        gd = np.asarray(_getKey(cal, "gDiffRaw", "g_diff_raw"), dtype=np.float32)
        self.gDiffMax = float(_getKey(cal, "gDiffMax", "g_diff_max"))
        self.fMaxGhz = float(_getKey(cal, "fMaxGhz", "f_max_ghz"))
        self.vMidDiff = float(_getKey(cal, "vMidDiff", "v_mid_diff"))
        self.vScaleDiff = float(_getKey(cal, "vScaleDiff", "v_scale_diff"))
        self.vDram = float(_getKey(cal, "vDram", "v_dram", default=0.72))
        gdNorm = gd / max(self.gDiffMax, 1.0e-6)
        gdDeriv = np.gradient(gdNorm, zg).astype(np.float32)
        self.z0 = float(zg[0])
        self.invDz = float((len(zg) - 1) / max(float(zg[-1] - zg[0]), 1.0e-6))
        self.leak = float(leak)
        self.register_buffer("yTbl", torch.tensor(gdNorm, dtype=torch.float32, device=device))
        self.register_buffer("dyTbl", torch.tensor(gdDeriv, dtype=torch.float32, device=device))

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

    def forwardWithDeriv(self, z: Any, minDeriv: float = 0.04) -> Tuple[Any, Any]:
        """Return ``(activation, dAct_dz)`` for explicit local DFA updates without autograd."""
        nM1 = self.yTbl.shape[0] - 1
        u = (z - self.z0) * self.invDz
        idx = torch.clamp(torch.floor(u).long(), 0, nM1 - 1)
        frac = torch.clamp(u - idx.to(z.dtype), 0.0, 1.0)
        act = self.yTbl[idx] + frac * (self.yTbl[idx + 1] - self.yTbl[idx])
        dAct = self.dyTbl[idx] + frac * (self.dyTbl[idx + 1] - self.dyTbl[idx])
        return act, torch.clamp(dAct, min=float(minDeriv))

    def forward(self, z: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(z.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=z.dtype, device=z.device)
        return _PiecewiseLinearOdeAct.apply(z, self.z0, self.invDz, self.yTbl, self.leak)

    def forwardOde(
        self,
        zNumpy: np.ndarray,
        *,
        mismatch: Optional[np.ndarray] = None,
        tStopNs: float = 1.5,
        maxCells: int = 32768,
        **kwargs: Any,
    ) -> np.ndarray:
        from ..core.primitives import larshFmRateActivationOde

        z64 = np.asarray(zNumpy, dtype=np.float64)
        origShape = z64.shape
        batchSize = origShape[0] if z64.ndim >= 1 else 1
        nCols = int(np.prod(origShape[1:])) if z64.ndim >= 2 else 1
        flat2d = z64.reshape(batchSize, nCols)
        pair = np.concatenate([flat2d, -flat2d], axis=1)
        denom = max(self.fMaxGhz * self.gDiffMax, 1.0e-6)
        bChunk = max(1, min(batchSize, int(maxCells) // max(2 * nCols, 1)))
        out = np.empty_like(flat2d)
        for b0 in range(0, batchSize, bChunk):
            b1 = min(batchSize, b0 + bChunk)
            res = larshFmRateActivationOde(
                pair[b0:b1],
                vDc=self.vMidDiff,
                vScale=self.vScaleDiff,
                vDram=self.vDram,
                vdd=self.operatingConfig.vdd,
                mismatch=mismatch,
                tStopNs=float(tStopNs),
            )
            rates = _extractOutputArray(res, "ratesGhz", "rates_ghz")
            out[b0:b1] = (rates[:, :nCols] - rates[:, nCols:]) / denom
        return out.reshape(origShape)


class LarshDivNorm(LarshFamilyModule):
    """Zero-transistor Carandini-Heeger divisive normalization via shared-bus shunting."""

    def __init__(
        self,
        targetRms: float = 0.55,
        eps: float = 1.0e-3,
        vdd: float = 0.75,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshDivNorm")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        self.targetRms = float(targetRms)
        self.eps = float(eps)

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

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        return divNorm0t(x, targetRms=self.targetRms, eps=self.eps)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        from ..core.primitives import larshDivNormOde

        arr = np.asarray(xNumpy, dtype=np.float64)
        origShape = arr.shape
        flat = arr.reshape(origShape[0], -1)
        res = larshDivNormOde(flat, vdd=self.operatingConfig.vdd, rmsTarget=self.targetRms)
        xNorm = _extractOutputArray(res, "xNorm", "X_norm")
        return xNorm.reshape(origShape)


class LarshAntiPhaseError(LarshFamilyModule):
    """Zero-transistor shared-bus anti-phase predictive error cancellation (``XERR``).

    Shorting sensory and predicted anti-phase cells onto a shared bus cancels matching
    inputs to a quiet null while mismatches break cancellation and drive an anomaly
    score. Contributes strictly 0 extra bridge transistors to active core count.
    """

    def __init__(
        self,
        errorLow: float = 0.0,
        errorHigh: float = 1.0,
        maxRateGhz: float = 40.0,
        vdd: float = 0.90,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshAntiPhaseError")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        self.errorLow = float(errorLow)
        self.errorHigh = float(max(errorHigh, errorLow + 1.0e-6))
        self.maxRateGhz = float(maxRateGhz)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        return {
            "coreTransistors": 0,
            "timeMuxTransistors": 0,
            "unrolledTransistors": 0,
            "numD16Tiles": 0,
            "numMacs": 0,
            "numCapacitors": 0,
            "bridgeTransistors": 0,
            "standaloneSensorRefTransistors": 39,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def calibrateErrorBounds(self, cleanErrors: np.ndarray, anomalyErrors: np.ndarray) -> None:
        """Fit ``[errorLow, errorHigh]`` from clean 70th and anomalous 95th percentiles."""
        self.errorLow = float(np.percentile(cleanErrors, 70))
        self.errorHigh = max(float(np.percentile(anomalyErrors, 95)), self.errorLow + 1.0e-6)

    def normalizedResidual(self, xSensory: Any, xPredicted: Optional[Any] = None) -> Any:
        diff = xSensory if xPredicted is None else (xSensory - xPredicted)
        if hasTorch and torch is not None and isinstance(diff, torch.Tensor):
            if diff.ndim == 1:
                err = diff.abs()
            else:
                err = torch.linalg.norm(diff.reshape(diff.shape[0], -1), dim=1)
            return torch.clamp((err - self.errorLow) / (self.errorHigh - self.errorLow), 0.0, 1.0)
        arr = np.asarray(diff, dtype=np.float64)
        err = np.abs(arr) if arr.ndim == 1 else np.linalg.norm(arr.reshape(arr.shape[0], -1), axis=1)
        return np.clip((err - self.errorLow) / (self.errorHigh - self.errorLow), 0.0, 1.0)

    def forward(self, xSensory: Any, xPredicted: Optional[Any] = None) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            predNp = None if xPredicted is None else xPredicted.detach().cpu().numpy()
            outNp = self.forwardOde(xSensory.detach().cpu().numpy(), xPredicted=predNp)
            return torch.as_tensor(outNp, dtype=xSensory.dtype, device=xSensory.device)
        eNorm = self.normalizedResidual(xSensory, xPredicted)
        # Smooth null floor near eNorm = 0 rising sharply once anti-phase lock breaks.
        return self.maxRateGhz * torch.sigmoid(8.0 * (eNorm - 0.30))

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        xPredicted: Optional[np.ndarray] = None,
        returnDetails: bool = False,
        **kwargs: Any,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        from ..core.primitives import larshPredictiveAnomalyOde

        eNorm = self.normalizedResidual(xNumpy, xPredicted)
        res = larshPredictiveAnomalyOde(eNorm, vdd=self.operatingConfig.vdd)
        if returnDetails:
            return dict(res)
        return _extractOutputArray(res, "xerrGhz", "xerr_ghz")


class LarshMod6Linear(LarshFamilyModule):
    """Family 1 Mod-6 D=16 I/Q tiled dense linear layer."""

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        bias: bool = True,
        vdd: float = 0.75,
        differential26t: bool = True,
        memoryMode: Union[str, MemoryMode] = MemoryMode.modeBLiveAc,
        sigmaRel: float = 0.006,
        tWinScale: Optional[float] = None,
        gainCal: float = 1.0,
        tileDim: int = mod6TileDim,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshMod6Linear")
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=memoryMode,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.tileDim = int(tileDim)
        self.sigmaRel = float(sigmaRel)
        self.gainCal = float(gainCal)
        self.weight = nn.Parameter(torch.empty(self.outFeatures, self.inFeatures, dtype=torch.float32))
        if bias:
            self.bias: Optional[Any] = nn.Parameter(torch.zeros(self.outFeatures, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def clampTiles(self, nSigma: float = 3.0) -> None:
        clampD16TilesInplace(self.weight, nSigma=nSigma)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        tiles = ((self.inFeatures + self.tileDim - 1) // self.tileDim) * self.outFeatures
        coreT = tiles * self.operatingConfig.transistorsPerUnit
        caps = tiles * self.operatingConfig.capacitorsPerUnit
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": self.inFeatures * self.outFeatures,
            "numCapacitors": caps,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        y = F.linear(x, self.weight, self.bias)
        return injectMod6Noise(y, self.sigmaRel, self.training)

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        mismatchTiles: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        wNp = self.weight.detach().cpu().numpy().astype(np.float64)
        y = _scaledTiledMatvecOde(
            xNumpy,
            wNp,
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            tWinScale=self.operatingConfig.tWinScale,
            gainCal=self.gainCal,
            mismatchTiles=mismatchTiles,
        )
        if self.bias is not None:
            y = y + self.bias.detach().cpu().numpy().astype(np.float64)[None, :]
        return y


class LarshMod6Conv2d(LarshFamilyModule):
    """Family 1 D=16 Mod-6 standard 2D convolutional layer."""

    def __init__(
        self,
        inChannels: int,
        outChannels: int,
        kernelSize: Union[int, Tuple[int, int]] = 4,
        *,
        stride: Union[int, Tuple[int, int]] = 3,
        padding: Union[int, Tuple[int, int]] = 1,
        bias: bool = True,
        inputSize: Optional[Union[int, Tuple[int, int]]] = None,
        vdd: float = 0.75,
        differential26t: bool = True,
        sigmaRel: float = 0.006,
        tWinScale: Optional[float] = None,
        gainCal: float = 1.0,
        tileDim: int = mod6TileDim,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshMod6Conv2d")
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.inChannels = int(inChannels)
        self.outChannels = int(outChannels)
        self.kernelSize = _asPair(kernelSize)
        self.stride = _asPair(stride)
        self.padding = _asPair(padding)
        self.tileDim = int(tileDim)
        self.sigmaRel = float(sigmaRel)
        self.gainCal = float(gainCal)
        self.spatialOut: Optional[Tuple[int, int]] = None
        if inputSize is not None:
            hIn, wIn = _asPair(inputSize)
            self.spatialOut = (
                (hIn + 2 * self.padding[0] - self.kernelSize[0]) // self.stride[0] + 1,
                (wIn + 2 * self.padding[1] - self.kernelSize[1]) // self.stride[1] + 1,
            )

        self.weight = nn.Parameter(
            torch.empty(self.outChannels, self.inChannels, self.kernelSize[0], self.kernelSize[1], dtype=torch.float32)
        )
        if bias:
            self.bias: Optional[Any] = nn.Parameter(torch.zeros(self.outChannels, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def clampTiles(self, nSigma: float = 3.0) -> None:
        clampD16TilesInplace(self.weight, nSigma=nSigma)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        dIn = self.inChannels * self.kernelSize[0] * self.kernelSize[1]
        tIn = (dIn + self.tileDim - 1) // self.tileDim
        muxTiles = tIn * self.outChannels
        nPos = (self.spatialOut[0] * self.spatialOut[1]) if self.spatialOut is not None else 1
        unrollTiles = muxTiles * nPos
        unitT = self.operatingConfig.transistorsPerUnit
        return {
            "coreTransistors": muxTiles * unitT,
            "timeMuxTransistors": muxTiles * unitT,
            "unrolledTransistors": unrollTiles * unitT,
            "numD16Tiles": muxTiles,
            "numTilesUnrolled": unrollTiles,
            "numMacs": dIn * self.outChannels * nPos,
            "numCapacitors": muxTiles * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        y = F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)
        self.spatialOut = (int(y.shape[2]), int(y.shape[3]))
        return injectMod6Noise(y, self.sigmaRel, self.training)

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        mismatchTiles: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        n = arr.shape[0]
        cols, hOut, wOut = _im2colNumpy(
            arr,
            self.kernelSize[0],
            self.kernelSize[1],
            self.stride[0],
            self.stride[1],
            self.padding[0],
            self.padding[1],
        )
        self.spatialOut = (hOut, wOut)
        wFlat = self.weight.detach().cpu().numpy().astype(np.float64).reshape(self.outChannels, -1)
        y = _scaledTiledMatvecOde(
            cols.reshape(n * hOut * wOut, -1),
            wFlat,
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            tWinScale=self.operatingConfig.tWinScale,
            gainCal=self.gainCal,
            mismatchTiles=mismatchTiles,
        )
        if self.bias is not None:
            y = y + self.bias.detach().cpu().numpy().astype(np.float64)[None, :]
        return np.ascontiguousarray(np.transpose(y.reshape(n, hOut, wOut, self.outChannels), (0, 3, 1, 2)))


class LarshDepthwiseConv2d(LarshFamilyModule):
    """Family 1 D=16 depthwise 2D convolution (3x3 or 4x4 kernel fits inside 1 tile)."""

    def __init__(
        self,
        channels: int,
        kernelSize: Union[int, Tuple[int, int]] = 4,
        *,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 1,
        bias: bool = True,
        inputSize: Optional[Union[int, Tuple[int, int]]] = None,
        vdd: float = 0.75,
        differential26t: bool = True,
        sigmaRel: float = 0.006,
        tWinScale: Optional[float] = None,
        gainCal: float = 1.0,
        tileDim: int = mod6TileDim,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshDepthwiseConv2d")
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.channels = int(channels)
        self.kernelSize = _asPair(kernelSize)
        self.stride = _asPair(stride)
        self.padding = _asPair(padding)
        self.tileDim = int(tileDim)
        self.sigmaRel = float(sigmaRel)
        self.gainCal = float(gainCal)
        self.spatialOut: Optional[Tuple[int, int]] = None
        if inputSize is not None:
            hIn, wIn = _asPair(inputSize)
            self.spatialOut = (
                (hIn + 2 * self.padding[0] - self.kernelSize[0]) // self.stride[0] + 1,
                (wIn + 2 * self.padding[1] - self.kernelSize[1]) // self.stride[1] + 1,
            )

        self.weight = nn.Parameter(
            torch.empty(self.channels, 1, self.kernelSize[0], self.kernelSize[1], dtype=torch.float32)
        )
        if bias:
            self.bias: Optional[Any] = nn.Parameter(torch.zeros(self.channels, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def clampTiles(self, nSigma: float = 3.0) -> None:
        clampD16TilesInplace(self.weight, nSigma=nSigma)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        dIn = self.kernelSize[0] * self.kernelSize[1]
        tIn = (dIn + self.tileDim - 1) // self.tileDim
        muxTiles = tIn * self.channels
        nPos = (self.spatialOut[0] * self.spatialOut[1]) if self.spatialOut is not None else 1
        unrollTiles = muxTiles * nPos
        unitT = self.operatingConfig.transistorsPerUnit
        return {
            "coreTransistors": muxTiles * unitT,
            "timeMuxTransistors": muxTiles * unitT,
            "unrolledTransistors": unrollTiles * unitT,
            "numD16Tiles": muxTiles,
            "numTilesUnrolled": unrollTiles,
            "numMacs": dIn * self.channels * nPos,
            "numCapacitors": muxTiles * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        y = F.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.channels,
        )
        self.spatialOut = (int(y.shape[2]), int(y.shape[3]))
        return injectMod6Noise(y, self.sigmaRel, self.training)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        n, c, h, w = arr.shape
        kH, kW = self.kernelSize
        hOut = (h + 2 * self.padding[0] - kH) // self.stride[0] + 1
        wOut = (w + 2 * self.padding[1] - kW) // self.stride[1] + 1
        self.spatialOut = (hOut, wOut)
        wNp = self.weight.detach().cpu().numpy().astype(np.float64)
        bNp = self.bias.detach().cpu().numpy().astype(np.float64) if self.bias is not None else None
        out = np.empty((n, c, hOut, wOut), dtype=np.float64)
        for ci in range(c):
            cols, _, _ = _im2colNumpy(
                arr[:, ci:ci + 1],
                kH,
                kW,
                self.stride[0],
                self.stride[1],
                self.padding[0],
                self.padding[1],
            )
            yC = _scaledTiledMatvecOde(
                cols.reshape(n * hOut * wOut, kH * kW),
                wNp[ci:ci + 1].reshape(1, kH * kW),
                vdd=self.operatingConfig.vdd,
                differential26t=self.operatingConfig.differential26t,
                tWinScale=self.operatingConfig.tWinScale,
                gainCal=self.gainCal,
            )
            biasVal = bNp[ci] if bNp is not None else 0.0
            out[:, ci] = (yC[:, 0] + biasVal).reshape(n, hOut, wOut)
        return out


class LarshPointwiseConv2d(LarshFamilyModule):
    """Family 1 1x1 pointwise channel-mixing convolution tiled across ``ceil(cIn/16)`` cells."""

    def __init__(
        self,
        inChannels: int,
        outChannels: int,
        *,
        bias: bool = True,
        inputSize: Optional[Union[int, Tuple[int, int]]] = None,
        vdd: float = 0.75,
        differential26t: bool = True,
        sigmaRel: float = 0.006,
        tWinScale: Optional[float] = None,
        gainCal: float = 1.0,
        tileDim: int = mod6TileDim,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshPointwiseConv2d")
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.inChannels = int(inChannels)
        self.outChannels = int(outChannels)
        self.tileDim = int(tileDim)
        self.sigmaRel = float(sigmaRel)
        self.gainCal = float(gainCal)
        self.spatialOut: Optional[Tuple[int, int]] = _asPair(inputSize) if inputSize is not None else None
        self.weight = nn.Parameter(
            torch.empty(self.outChannels, self.inChannels, 1, 1, dtype=torch.float32)
        )
        if bias:
            self.bias: Optional[Any] = nn.Parameter(torch.zeros(self.outChannels, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def clampTiles(self, nSigma: float = 3.0) -> None:
        clampD16TilesInplace(self.weight, nSigma=nSigma)

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        tIn = (self.inChannels + self.tileDim - 1) // self.tileDim
        muxTiles = tIn * self.outChannels
        nPos = (self.spatialOut[0] * self.spatialOut[1]) if self.spatialOut is not None else 1
        unrollTiles = muxTiles * nPos
        unitT = self.operatingConfig.transistorsPerUnit
        return {
            "coreTransistors": muxTiles * unitT,
            "timeMuxTransistors": muxTiles * unitT,
            "unrolledTransistors": unrollTiles * unitT,
            "numD16Tiles": muxTiles,
            "numTilesUnrolled": unrollTiles,
            "numMacs": self.inChannels * self.outChannels * nPos,
            "numCapacitors": muxTiles * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        y = F.conv2d(x, self.weight, self.bias, stride=1, padding=0)
        self.spatialOut = (int(y.shape[2]), int(y.shape[3]))
        return injectMod6Noise(y, self.sigmaRel, self.training)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        n, cIn, h, w = arr.shape
        self.spatialOut = (h, w)
        xFlat = np.transpose(arr, (0, 2, 3, 1)).reshape(n * h * w, cIn)
        wFlat = self.weight.detach().cpu().numpy().astype(np.float64).reshape(self.outChannels, cIn)
        y = _scaledTiledMatvecOde(
            xFlat,
            wFlat,
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            tWinScale=self.operatingConfig.tWinScale,
            gainCal=self.gainCal,
        )
        if self.bias is not None:
            y = y + self.bias.detach().cpu().numpy().astype(np.float64)[None, :]
        return np.ascontiguousarray(np.transpose(y.reshape(n, h, w, self.outChannels), (0, 3, 1, 2)))


class LarshPassiveAvgPool2d(LarshFamilyModule):
    """4-wire passive resistive/current average pooling (0 extra active transistors)."""

    def __init__(
        self,
        kernelSize: Union[int, Tuple[int, int]] = 2,
        stride: Optional[Union[int, Tuple[int, int]]] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshPassiveAvgPool2d")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=0.75,
            differential26t=False,
        )
        self.kernelSize = _asPair(kernelSize)
        self.stride = self.kernelSize if stride is None else _asPair(stride)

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

    def forward(self, x: Any) -> Any:
        return F.avg_pool2d(x, kernel_size=self.kernelSize, stride=self.stride)

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if self.kernelSize == (2, 2) and self.stride == (2, 2):
            return passiveAvgPool2x2(arr)
        kH, kW = self.kernelSize
        sH, sW = self.stride
        n, c, h, w = arr.shape
        hOut = (h - kH) // sH + 1
        wOut = (w - kW) // sW + 1
        out = np.empty((n, c, hOut, wOut), dtype=np.float64)
        for r in range(hOut):
            for col in range(wOut):
                out[:, :, r, col] = np.mean(
                    arr[:, :, r * sH:r * sH + kH, col * sW:col * sW + kW],
                    axis=(2, 3),
                )
        return out


class LarshPhaseLinear(LarshFamilyModule):
    """Family 1 26T 4-quadrant complex polar linear layer (1:1 VDD-locked Adler window)."""

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        phaseCal: Optional[Mapping[str, Any]] = None,
        differential26t: bool = True,
        applyCardioid: bool = False,
        noiseStd: float = 0.015,
        vdd: float = 0.90,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshPhaseLinear")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
        )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.applyCardioid = bool(applyCardioid)
        self.noiseStd = float(noiseStd)

        pp = resolvePhasePropCalibration(phaseCal)
        wGrid = np.asarray(_getKey(pp, "wGrid", "w_grid"), dtype=np.float64)
        phiGrid = np.asarray(_getKey(pp, "phiRad", "phi_rad"), dtype=np.float64)
        if len(wGrid) >= 6:
            # Trim outermost lock-band edges to preserve full injection-lock margin.
            wGrid = wGrid[1:-1]
            phiGrid = phiGrid[1:-1]
        halfSpan = float(0.92 * min(abs(phiGrid.min()), abs(phiGrid.max())))
        self.halfSpanRad = min(max(halfSpan, math.radians(55.0)), math.radians(89.0))
        self.register_buffer("wGrid", torch.tensor(wGrid, dtype=torch.float32))
        self.register_buffer("phiGrid", torch.tensor(phiGrid, dtype=torch.float32))

        self.theta = nn.Parameter(
            (torch.rand(self.outFeatures, self.inFeatures, dtype=torch.float32) * 2.0 - 1.0) * math.pi
        )
        self.amp = nn.Parameter(
            torch.full(
                (self.outFeatures, self.inFeatures),
                1.0 / math.sqrt(max(self.inFeatures, 1)),
                dtype=torch.float32,
            )
        )
        self.biasReal = nn.Parameter(torch.zeros(self.outFeatures, dtype=torch.float32))
        self.biasImag = nn.Parameter(torch.zeros(self.outFeatures, dtype=torch.float32))

    def _ampCap(self) -> float:
        return 5.0 / math.sqrt(max(self.inFeatures, 1))

    def exportDramVoltages(self) -> Dict[str, np.ndarray]:
        """Map trained angles onto physical eDRAM voltages ``vDram`` inside the Adler span."""
        thNp = self.theta.detach().cpu().numpy().astype(np.float64)
        tw = np.arctan2(np.sin(thNp), np.cos(thNp))
        flip = np.abs(tw) > (0.5 * math.pi)
        sgnNp = np.where(flip, -1.0, 1.0)
        phiRaw = np.where(flip, np.arctan2(np.sin(tw - math.pi), np.cos(tw - math.pi)), tw)
        phiClamped = np.clip(phiRaw, -self.halfSpanRad, self.halfSpanRad)
        wG = self.wGrid.detach().cpu().numpy().astype(np.float64)
        pG = self.phiGrid.detach().cpu().numpy().astype(np.float64)
        order = np.argsort(pG)
        vDram = np.interp(phiClamped, pG[order], wG[order])
        ampClamped = np.clip(np.abs(self.amp.detach().cpu().numpy().astype(np.float64)), 0.0, self._ampCap())
        return {"sgn": sgnNp, "phiRad": phiClamped, "vDram": vDram, "amp": ampClamped}

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        numCells = self.inFeatures * self.outFeatures
        unitT = self.operatingConfig.transistorsPerUnit
        coreT = numCells * unitT
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": 4 * numCells,
            "numCapacitors": numCells * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def _splitComplex(self, x: Any) -> Tuple[Any, Any]:
        if isinstance(x, tuple):
            return x[0], x[1]
        if torch.is_complex(x):
            return x.real.to(self.theta.dtype), x.imag.to(self.theta.dtype)
        if x.shape[-1] == 2 * self.inFeatures:
            return x[..., :self.inFeatures], x[..., self.inFeatures:]
        return x, torch.zeros_like(x)

    def _cardioidTorch(self, zr: Any, zi: Any) -> Tuple[Any, Any]:
        mag = torch.sqrt(zr * zr + zi * zi + 0.08)
        gate = 0.5 * (1.0 + zr / mag)
        scale = (1.0 / (mag + 0.45)) * (0.35 + 0.65 * gate)
        return zr * scale, zi * scale

    def forward(self, x: Any) -> Tuple[Any, Any]:
        xr, xi = self._splitComplex(x)
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            zNp = xr.detach().cpu().numpy() + 1j * xi.detach().cpu().numpy()
            outC = self.forwardOde(zNp)
            return (
                torch.as_tensor(outC.real, dtype=xr.dtype, device=xr.device),
                torch.as_tensor(outC.imag, dtype=xi.dtype, device=xi.device),
            )
        wr, wi, _ = _projectAdler26tSte(self.theta, self.halfSpanRad)
        gain = torch.clamp(self.amp.abs(), 0.0, self._ampCap())
        wrg = wr * gain
        wig = wi * gain
        zr = xr @ wrg.T - xi @ wig.T + self.biasReal
        zi = xr @ wig.T + xi @ wrg.T + self.biasImag
        if self.training and self.noiseStd > 0.0:
            zr = zr + torch.randn_like(zr) * self.noiseStd
            zi = zi + torch.randn_like(zi) * self.noiseStd
        if self.applyCardioid:
            return self._cardioidTorch(zr, zi)
        return zr, zi

    def forwardOde(
        self,
        xNumpy: Any,
        *,
        mismatch: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        from ..core.primitives import larshPhasePropEvalWeightsOde

        if isinstance(xNumpy, tuple):
            zIn = np.asarray(xNumpy[0], dtype=np.float64) + 1j * np.asarray(xNumpy[1], dtype=np.float64)
        else:
            arr = np.asarray(xNumpy)
            if np.iscomplexobj(arr):
                zIn = arr.astype(np.complex128)
            elif arr.shape[-1] == 2 * self.inFeatures:
                zIn = arr[..., :self.inFeatures].astype(np.float64) + 1j * arr[..., self.inFeatures:].astype(np.float64)
            else:
                zIn = arr.astype(np.float64) + 0j

        hw = self.exportDramVoltages()
        res = larshPhasePropEvalWeightsOde(hw["vDram"], mismatch=mismatch)
        phasors = np.asarray(res["phasors"], dtype=np.complex128)
        wComplex = hw["sgn"] * hw["amp"] * phasors
        bComplex = (
            self.biasReal.detach().cpu().numpy().astype(np.float64)
            + 1j * self.biasImag.detach().cpu().numpy().astype(np.float64)
        )
        zOut = zIn @ wComplex.T + bComplex[None, :]
        if self.applyCardioid:
            mag = np.sqrt(zOut.real ** 2 + zOut.imag ** 2 + 0.08)
            gate = 0.5 * (1.0 + zOut.real / mag)
            scale = (1.0 / (mag + 0.45)) * (0.35 + 0.65 * gate)
            zOut = zOut * scale
        return zOut


class LarshVsaBundle(LarshFamilyModule):
    """Family 1 bipolar Random Fourier Feature encoder + 13T holographic VSA memory."""

    def __init__(
        self,
        inFeatures: int,
        hyperDim: int = 2048,
        numPrototypes: int = 10,
        *,
        useRff: bool = True,
        rffGamma: float = 1.6,
        differential26t: bool = False,
        vdd: float = 0.75,
        tWinScale: float = 0.75,
        seed: int = 42,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshVsaBundle")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=tWinScale,
        )
        self.inFeatures = int(inFeatures)
        self.useRff = bool(useRff)
        self.hyperDim = int(hyperDim) if self.useRff else int(inFeatures)
        self.numPrototypes = int(numPrototypes)
        self.rffGamma = float(rffGamma)

        rng = np.random.default_rng(int(seed))
        if self.useRff:
            omega = rng.normal(
                0.0,
                self.rffGamma / math.sqrt(max(self.inFeatures, 1)),
                size=(self.hyperDim, self.inFeatures),
            ).astype(np.float32)
            bRff = rng.uniform(0.0, 2.0 * math.pi, size=(self.hyperDim,)).astype(np.float32)
            self.register_buffer("omega", torch.tensor(omega, dtype=torch.float32))
            self.register_buffer("bRff", torch.tensor(bRff, dtype=torch.float32))
        else:
            self.omega = None
            self.bRff = None

        protoInit = torch.randn(self.numPrototypes, self.hyperDim, dtype=torch.float32)
        protoInit = protoInit / (torch.norm(protoInit, dim=1, keepdim=True) + 1.0e-8)
        self.prototypes = nn.Parameter(protoInit)

    def encodeHypervector(self, x: Any) -> Any:
        """Map ``[B, inFeatures]`` to bipolar ``{-1, +1}^hyperDim`` using STE if training."""
        if not self.useRff:
            return x
        z = torch.cos(x @ self.omega.T + self.bRff)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        return z + (hard - z).detach()

    def bundlePrototypes(self, x: Any, labels: Any) -> None:
        """Single-pass centroid bundling into ``self.prototypes`` (no backpropagation)."""
        with torch.no_grad():
            h = self.encodeHypervector(x)
            acc = torch.zeros_like(self.prototypes)
            for clsIdx in range(self.numPrototypes):
                mask = labels == clsIdx
                if mask.any():
                    acc[clsIdx] = h[mask].sum(dim=0)
            norms = torch.norm(acc, dim=1, keepdim=True)
            valid = (norms.squeeze(1) > 1.0e-8)
            updated = self.prototypes.clone()
            updated[valid] = acc[valid] / norms[valid]
            self.prototypes.copy_(updated)

    def onlineHdStep(self, x: Any, labels: Any, lr: float = 0.08) -> float:
        """One margin-weighted additive OnlineHD prototype update; returns batch error rate."""
        with torch.no_grad():
            h = self.encodeHypervector(x)
            pNorm = self.prototypes / (torch.norm(self.prototypes, dim=1, keepdim=True) + 1.0e-8)
            sims = (h @ pNorm.T) / math.sqrt(float(self.hyperDim))
            preds = sims.argmax(dim=1)
            wrong = preds != labels
            if wrong.any():
                hw = h[wrong]
                yt = labels[wrong]
                yp = preds[wrong]
                wt = (1.0 - sims[wrong, yt]).clamp(0.1, 2.0).unsqueeze(1) * float(lr)
                wp = (1.0 + sims[wrong, yp]).clamp(0.1, 2.0).unsqueeze(1) * float(lr)
                self.prototypes.index_add_(0, yt, hw * wt)
                self.prototypes.index_add_(0, yp, -hw * wp)
            return float(wrong.float().mean().item())

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        # VSA readout uses ceil(hyperDim / 16) * numPrototypes bare 13T (or 26T) Mod-6 cells.
        tiles = ((self.hyperDim + mod6TileDim - 1) // mod6TileDim) * self.numPrototypes
        unitT = self.operatingConfig.transistorsPerUnit
        coreT = tiles * unitT
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": self.hyperDim * self.numPrototypes,
            "numCapacitors": tiles * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        h = self.encodeHypervector(x)
        pNorm = self.prototypes / (torch.norm(self.prototypes, dim=1, keepdim=True) + 1.0e-8)
        if self.useRff:
            return (h @ pNorm.T) / math.sqrt(float(self.hyperDim))
        hNorm = h / (torch.norm(h, dim=1, keepdim=True) + 1.0e-8)
        return hNorm @ pNorm.T

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        mismatch: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        from ..core.primitives import larshVsaQueryOde

        x = np.asarray(xNumpy, dtype=np.float64)
        if self.useRff:
            om = self.omega.detach().cpu().numpy().astype(np.float64)
            br = self.bRff.detach().cpu().numpy().astype(np.float64)
            z = np.cos(x @ om.T + br[None, :])
            h = np.where(z >= 0.0, 1.0, -1.0)
        else:
            h = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1.0e-8)

        p = self.prototypes.detach().cpu().numpy().astype(np.float64)
        pNorm = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1.0e-8)
        if self.hyperDim == mod6TileDim:
            res = larshVsaQueryOde(
                h,
                pNorm,
                vdd=self.operatingConfig.vdd,
                differential26t=self.operatingConfig.differential26t,
                mismatch=mismatch,
            )
            y = _extractOutputArray(res, "Y", "y")
            return y / math.sqrt(float(self.hyperDim))
        y = _scaledTiledMatvecOde(
            h,
            pNorm,
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            tWinScale=self.operatingConfig.tWinScale,
            mismatchTiles=mismatch,
        )
        return y / math.sqrt(float(self.hyperDim)) if self.useRff else y


class LarshDuplexLinear(LarshFamilyModule):
    """Family 2 full-duplex linear layer (forward FM rate + backward AM error on ``vbias``)."""

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        feedbackDim: Optional[int] = None,
        zeroInit: bool = False,
        rSynOhm: float = 50.0e3,
        cSynF: float = 6.0e-15,
        vB0: float = defaultVb0BiasV,
        sigmaFwd: float = 0.006,
        sigmaAm: float = 0.012,
        vdd: float = 0.75,
        differential26t: bool = True,
        tWinScale: Optional[float] = None,
        seed: int = 42,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshDuplexLinear")
        resolvedTWin = (0.50 if differential26t else 0.75) if tWinScale is None else float(tWinScale)
        super().__init__(
            wiringFamily=WiringFamily.family2RcSynapse,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=resolvedTWin,
        )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.feedbackDim = None if feedbackDim is None else int(feedbackDim)
        self.rSynOhm = float(rSynOhm)
        self.cSynF = float(cSynF)
        self.vB0 = float(vB0)
        self.sigmaFwd = float(sigmaFwd)
        self.sigmaAm = float(sigmaAm)

        rng = np.random.default_rng(int(seed))
        if zeroInit:
            wInit = np.zeros((self.outFeatures, self.inFeatures), dtype=np.float32)
        else:
            wInit = rng.normal(
                0.0,
                math.sqrt(1.5 / max(self.inFeatures, 1)),
                size=(self.outFeatures, self.inFeatures),
            ).astype(np.float32)
        self.weight = nn.Parameter(torch.tensor(wInit, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.outFeatures, dtype=torch.float32))

        if self.feedbackDim is not None:
            dimMax = max(self.outFeatures, self.feedbackDim)
            qMat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dimMax, dimMax)))
            bMat = (
                qMat[:self.outFeatures, :self.feedbackDim]
                * math.sqrt(dimMax / float(max(self.outFeatures, 1)))
            ).astype(np.float32)
            self.register_buffer("feedbackMatrix", torch.tensor(bMat, dtype=torch.float32))
        else:
            self.feedbackMatrix = None

    def clampTiles(self, nSigma: float = 3.0) -> None:
        clampD16TilesInplace(self.weight, nSigma=nSigma)

    def injectAmFeedbackNoise(self, errorVec: Any) -> Any:
        """Corrupt backward error vector with calibrated 0.75 V AM envelope noise."""
        if self.sigmaAm <= 0.0:
            return errorVec
        eRms = torch.sqrt(torch.mean(errorVec * errorVec, dim=1, keepdim=True) + 1.0e-6)
        return errorVec + torch.randn_like(errorVec) * (self.sigmaAm * eRms)

    def computeDfaGrad(
        self,
        xIn: Any,
        errorVec: Any,
        actDeriv: Optional[Any] = None,
        weightDecay: float = 1.0e-4,
        addAmNoise: bool = True,
    ) -> Tuple[Any, Any]:
        """Compute local Direct Feedback Alignment ``(gradW, gradB)`` without weight transpose."""
        with torch.no_grad():
            bsz = float(max(xIn.shape[0], 1))
            if self.feedbackMatrix is None:
                delta = errorVec
            else:
                eAm = self.injectAmFeedbackNoise(errorVec) if addAmNoise else errorVec
                delta = eAm @ self.feedbackMatrix.T
                if actDeriv is not None:
                    delta = delta * actDeriv
            gW = (delta.T @ xIn) / bsz + float(weightDecay) * self.weight
            gB = delta.mean(dim=0)
            return gW, gB

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        tiles = ((self.inFeatures + mod6TileDim - 1) // mod6TileDim) * self.outFeatures
        coreT = tiles * self.operatingConfig.transistorsPerUnit
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": self.inFeatures * self.outFeatures,
            "numCapacitors": tiles * self.operatingConfig.capacitorsPerUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        z = F.linear(x, self.weight, self.bias)
        return injectMod6Noise(z, self.sigmaFwd, self.training)

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        mismatchTiles: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        wNp = self.weight.detach().cpu().numpy().astype(np.float64)
        y = _scaledTiledMatvecOde(
            xNumpy,
            wNp,
            vdd=self.operatingConfig.vdd,
            differential26t=self.operatingConfig.differential26t,
            tWinScale=self.operatingConfig.tWinScale,
            mismatchTiles=mismatchTiles,
        )
        return y + self.bias.detach().cpu().numpy().astype(np.float64)[None, :]


class LarshIsingGrid(LarshFamilyModule):
    """Family 3 ``L x L`` 2:1 SHIL coupled-oscillator Ising MRF denoiser (13T/spin)."""

    def __init__(
        self,
        gridSize: int = 8,
        *,
        mode: str = "annealed",
        numSteps: int = 6,
        betaShil: float = 2.4,
        fieldWeight: float = 0.42,
        neighborWeight: float = 0.38,
        damping: float = 0.55,
        rFerroOhm: float = 24.0e3,
        rFieldOhm: float = 30.0e3,
        aShilV: float = 0.055,
        cCoupF: float = defaultRingCapF,
        gBudgetUs: float = defaultGBudgetUs,
        tStopNs: float = 4.2,
        vdd: float = 0.90,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshIsingGrid")
        super().__init__(
            wiringFamily=WiringFamily.family3RingCoupled,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        if int(gridSize) <= 0:
            raise ValueError(f"gridSize must be positive, got {gridSize}.")
        if mode not in ("annealed", "static"):
            raise ValueError(f"mode must be 'annealed' or 'static', got {mode!r}.")
        self.gridSize = int(gridSize)
        self.mode = str(mode)
        self.numSteps = int(numSteps)
        self.betaShil = float(betaShil)
        self.fieldWeight = float(fieldWeight)
        self.neighborWeight = float(neighborWeight)
        self.damping = float(damping)
        self.rFerroOhm = float(rFerroOhm)
        self.rFieldOhm = float(rFieldOhm)
        self.aShilV = float(aShilV)
        self.cCoupF = float(cCoupF)
        self.gBudgetUs = float(gBudgetUs)
        self.tStopNs = float(tStopNs)

    @property
    def numSpins(self) -> int:
        return self.gridSize * self.gridSize

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        spins = self.numSpins
        coreT = spins * transistorsPerCell
        edges = 2 * self.gridSize * (self.gridSize - 1)
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": 2 * edges,
            "numCapacitors": spins,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, noisySpins: Any, binarize: bool = False) -> Any:
        """Relax continuous magnetization ``m = cos(phi)`` in ``[-1, +1]``.

        Accepts ``[B, L, L]`` or ``[B, 1, L, L]`` and preserves input tensor rank.
        Uses ``-1.0`` background boundary padding matching the annealed SHIL surrogate.
        """
        squeezeChan = noisySpins.ndim == 3
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            arr = noisySpins[:, 0] if noisySpins.ndim == 4 else noisySpins
            outNp = self.forwardOde(arr.detach().cpu().numpy())
            outT = torch.as_tensor(outNp, dtype=noisySpins.dtype, device=noisySpins.device)
            return outT if squeezeChan else outT.unsqueeze(1)

        y = noisySpins.unsqueeze(1) if squeezeChan else noisySpins
        m = y
        for step in range(self.numSteps):
            # Linear SHIL temperature ramp in annealed mode vs constant gain in static mode.
            betaCur = (
                self.betaShil * (0.45 + 0.55 * float(step + 1) / float(max(self.numSteps, 1)))
                if self.mode == "annealed"
                else self.betaShil
            )
            mp = F.pad(m, (1, 1, 1, 1), mode="constant", value=-1.0)
            nb = (
                mp[:, :, :-2, 1:-1]
                + mp[:, :, 2:, 1:-1]
                + mp[:, :, 1:-1, :-2]
                + mp[:, :, 1:-1, 2:]
            )
            drive = self.fieldWeight * y + self.neighborWeight * nb
            m = (1.0 - self.damping) * m + self.damping * torch.tanh(betaCur * drive)
        if binarize:
            hard = torch.where(m >= 0.0, torch.ones_like(m), -torch.ones_like(m))
            m = m + (hard - m).detach()
        return m.squeeze(1) if squeezeChan else m

    def forwardOde(
        self,
        noisyGrids: np.ndarray,
        *,
        dt: float = 0.45e-12,
        captureSnapshotsNs: Optional[Sequence[float]] = None,
        returnDetails: bool = False,
        **kwargs: Any,
    ) -> Union[np.ndarray, Dict[str, Any]]:
        from ..core.primitives import larshIsingMrfDenoiseOde

        arr = np.asarray(noisyGrids, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        res = larshIsingMrfDenoiseOde(
            arr,
            mode=self.mode,
            rFerroOhm=self.rFerroOhm,
            rFieldOhm=self.rFieldOhm,
            aShil=self.aShilV,
            tStopNs=self.tStopNs,
            dt=float(dt),
            captureSnapshotsNs=captureSnapshotsNs,
        )
        if returnDetails:
            return dict(res)
        return _extractOutputArray(res, "denoisedGrids", "denoised_grids")


class LarshKuramotoEpLayer(LarshFamilyModule):
    """Family 3 reciprocal Kuramoto Equilibrium Propagation layer under ``gBudgetUs``."""

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        gBudgetUs: float = defaultGBudgetUs,
        gBiasUs: float = 20.0,
        cCoupFf: float = 1.2,
        tempScale: float = 7.0,
        includeInputOscillators: bool = True,
        returnSinPhase: bool = True,
        vdd: float = 0.90,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshKuramotoEpLayer")
        super().__init__(
            wiringFamily=WiringFamily.family3RingCoupled,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.gBudgetUs = float(gBudgetUs)
        self.gBiasUs = float(gBiasUs)
        self.cCoupFf = float(cCoupFf)
        self.tempScale = float(tempScale)
        self.includeInputOscillators = bool(includeInputOscillators)
        self.returnSinPhase = bool(returnSinPhase)

        avail = max(self.gBudgetUs - self.gBiasUs, 10.0)
        self.gMaxPerSynUs = min(48.0, max(3.5, avail / float(max(self.inFeatures, 1)) * 1.45))
        cTotFf = (self.inFeatures + 1) * self.cCoupFf
        self.lockMargin = 1.0 / (1.0 + max(0.0, (cTotFf - 26.0) / 18.0) ** 2)
        self.phaseNoiseRad = 0.015 + 0.14 * max(0.0, (cTotFf - 24.0) / 28.0) ** 1.6

        initScale = min(8.0, 0.35 * self.gMaxPerSynUs)
        self.gWeights = nn.Parameter(
            torch.randn(self.outFeatures, self.inFeatures, dtype=torch.float32) * initScale
        )
        self.projectBudget()

    def projectBudget(self) -> None:
        """Enforce exact row-wise conductance budget ``sum_j |G_ij| + gBias <= gBudget``."""
        with torch.no_grad():
            self.gWeights.clamp_(-self.gMaxPerSynUs, self.gMaxPerSynUs)
            rowSum = self.gWeights.abs().sum(dim=1, keepdim=True)
            lim = max(self.gBudgetUs - self.gBiasUs, 10.0)
            scale = torch.clamp(lim / rowSum.clamp(min=1.0e-6), max=1.0)
            self.gWeights.mul_(scale)

    def equilibriumPhase(self, x: Any, addNoise: bool = False) -> Any:
        """Compute steady-state locked oscillator phases ``phi in [-pi/2, +pi/2]``."""
        psi = 0.5 * math.pi * torch.clamp(x, -1.0, 1.0)
        sp = torch.sin(psi)
        cp = torch.abs(torch.cos(psi))
        num = sp @ self.gWeights.T
        den = cp @ self.gWeights.abs().T + self.gBiasUs
        phi = torch.atan2(num, den)
        if addNoise and self.phaseNoiseRad > 0.0:
            phi = phi + torch.randn_like(phi) * self.phaseNoiseRad
        return phi

    def computeEpGrad(
        self,
        x: Any,
        phiPos: Any,
        phiNeg: Any,
        beta: float = 0.10,
        weightDecay: float = 5.0e-4,
    ) -> Any:
        """Exact symmetric +/-beta Kuramoto EP gradient including ``sign(G)`` and ``|cos(psi)|``."""
        with torch.no_grad():
            psi = 0.5 * math.pi * torch.clamp(x, -1.0, 1.0)
            sp = torch.sin(psi)
            cp = torch.abs(torch.cos(psi))
            dCos = (torch.cos(phiPos) - torch.cos(phiNeg)) / (2.0 * float(beta))
            dSin = (torch.sin(phiPos) - torch.sin(phiNeg)) / (2.0 * float(beta))
            sgnG = torch.where(self.gWeights >= 0.0, 1.0, -1.0)
            bsz = float(max(x.shape[0], 1))
            return -((dCos.T @ cp) * sgnG + (dSin.T @ sp)) / bsz + float(weightDecay) * self.gWeights

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        numOsc = self.outFeatures + (self.inFeatures if self.includeInputOscillators else 0)
        coreT = numOsc * transistorsPerCell
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": self.inFeatures * self.outFeatures,
            "numCapacitors": numOsc,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        phi = self.equilibriumPhase(x, addNoise=self.training)
        if self.returnSinPhase:
            return self.tempScale * torch.sin(phi)
        return phi

    def forwardOde(
        self,
        xNumpy: np.ndarray,
        *,
        tStopNs: float = 3.2,
        dt: float = 0.40e-12,
        mismatch: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Build and simulate the coupled Family 3 oscillator bank in the 8-node ODE solver."""
        from ..core.circuit import Circuit, pulse, simulateEnsemble
        from ..core.primitives import measureFreeSpinF0
        from ..core.processes import idxV1

        x = np.asarray(xNumpy, dtype=np.float64)
        batchSize, nIn = x.shape
        nOut = self.outFeatures
        nTot = nIn + nOut
        gW = self.gWeights.detach().cpu().numpy().astype(np.float64)
        fRefHz = float(measureFreeSpinF0(0.70, self.operatingConfig.vdd))
        tStop = float(tStopNs) * 1.0e-9
        tRef = 0.25e-9
        cF = max(self.cCoupFf * 1.0e-15, 1.0e-15)
        gBudget = max(self.gBudgetUs, float(np.max(np.sum(np.abs(gW), axis=1))) + 15.0)

        def _extractPhi(resObj: Any) -> np.ndarray:
            mask = resObj.t >= (tStop - 0.9e-9)
            ts = resObj.t[mask]
            osc = np.exp(-1j * 2.0 * np.pi * fRefHz * (ts - tRef))
            v1 = resObj.y[mask, :, idxV1]
            z = np.mean((v1 - np.mean(v1, axis=0, keepdims=True)) * osc[:, None], axis=0)
            return np.angle(z)

        cRef = Circuit(process=self.operatingConfig.processName, vdd=self.operatingConfig.vdd)
        cRef.addStimulus("s0", pulse(self.operatingConfig.vdd, delay=0.08e-9, width=tStop + 1.0e-9, rise=1.0e-12, fall=1.0e-12))
        cRef.addNeuron("R0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cRef.addAcInjection(
            0, "v1",
            lambda t: np.where(t >= tRef, 0.42 * np.cos(2.0 * np.pi * fRefHz * (t - tRef)), 0.0),
            rOhm=5.0e3, cF=cF,
        )
        cRef.addAcShunt(0, "v1", rOhm=1.0e6 / gBudget, vRef=0.0, cF=cF)
        rRef = cRef.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        phi0 = float(_extractPhi(rRef)[0])

        gPos = np.clip(np.maximum(gW, 0.0), 1.0, 55.0)
        gNeg = np.clip(np.maximum(-gW, 0.0), 1.0, 55.0)
        circs = []
        for b in range(batchSize):
            circ = Circuit(process=self.operatingConfig.processName, vdd=self.operatingConfig.vdd)
            circ.addStimulus("sAll", pulse(self.operatingConfig.vdd, delay=0.08e-9, width=tStop + 1.0e-9, rise=1.0e-12, fall=1.0e-12))
            for i in range(nTot):
                circ.addNeuron(f"X{i}", inp="sAll", out=f"o{i}", vDram=0.70, vbias=0.50)
            for i in range(nIn):
                psiI = 0.5 * math.pi * float(np.clip(x[b, i], -1.0, 1.0))
                circ.addAcInjection(
                    i, "v1",
                    lambda t, p=psiI: np.where(t >= tRef, 0.42 * np.cos(2.0 * np.pi * fRefHz * (t - tRef) + p), 0.0),
                    rOhm=4.5e3, cF=cF,
                )
            nodeG = np.zeros(nTot, dtype=np.float64)
            for o in range(nOut):
                dst = nIn + o
                for i in range(nIn):
                    gp = float(gPos[o, i])
                    gn = float(gNeg[o, i])
                    circ.addAcCoupler(i, "v1", dst, "v1", rOhm=1.0e6 / gp, cF=cF)
                    circ.addAcCoupler(i, "v1", dst, "v2", rOhm=1.0e6 / gn, cF=cF)
                    nodeG[i] += gp + gn
                    nodeG[dst] += gp + gn
            for nid in range(nTot):
                gSh = max(10.0, gBudget - nodeG[nid])
                circ.addAcShunt(nid, "v1", rOhm=1.0e6 / gSh, vRef=0.0, cF=cF)
            if mismatch is not None:
                circ.setMismatch(mismatch[:nTot])
            circs.append(circ)

        out = np.empty((batchSize, nOut), dtype=np.float64)
        for st in range(0, batchSize, 32):
            en = min(st + 32, batchSize)
            results = simulateEnsemble(circs[st:en], tStop=tStop, dt=dt, recordStride=4)
            for locI, res in enumerate(results):
                phi = _extractPhi(res)[nIn:] - phi0
                out[st + locI] = (self.tempScale * np.sin(phi)) if self.returnSinPhase else phi
        return out


class LarshJeffressDelayBank(LarshFamilyModule):
    """Family 4 bank of 52T ``v1``-Adler Jeffress picosecond coincidence units."""

    def __init__(
        self,
        numBins: int = 1,
        *,
        maxLagPs: float = 6.0,
        tuningWidthPs: float = 1.6,
        fInGhz: float = defaultInjectFreqGhz,
        vTh1: float = defaultVth1V,
        vTh2: float = defaultVth2V,
        zIsoOhm: float = defaultZIsoOhm,
        wRefV: float = 0.68,
        delaySensitivityPsPerV: float = 25.9,
        vdd: float = 0.90,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshJeffressDelayBank")
        super().__init__(
            wiringFamily=WiringFamily.family4TemporalT,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=False,
        )
        if int(numBins) <= 0:
            raise ValueError(f"numBins must be positive, got {numBins}.")
        self.numBins = int(numBins)
        self.maxLagPs = float(maxLagPs)
        self.tuningWidthPs = float(tuningWidthPs)
        self.fInGhz = float(fInGhz)
        self.vTh1 = float(vTh1)
        self.vTh2 = float(vTh2)
        self.zIsoOhm = float(zIsoOhm)
        self.wRefV = float(wRefV)
        # 10.1 ps single-ended sweep across 0.49..0.88 V -> ~25.9 ps/V around wRefV.
        self.delaySensitivityPsPerV = float(delaySensitivityPsPerV)

        if self.numBins == 1:
            initTargets = np.array([0.0], dtype=np.float32)
        else:
            initTargets = np.linspace(-self.maxLagPs, self.maxLagPs, self.numBins, dtype=np.float32)
        w1Init = np.clip(self.wRefV + initTargets / self.delaySensitivityPsPerV, 0.49, 0.88)
        self.register_buffer("w0", torch.full((self.numBins,), self.wRefV, dtype=torch.float32))
        self.w1 = nn.Parameter(torch.tensor(w1Init, dtype=torch.float32))
        self.maxSwingV = 0.78

    @property
    def tunedLagsPs(self) -> Any:
        """Effective tuned inter-tap lag (ps) per coincidence bin."""
        return (self.w1 - self.w0) * self.delaySensitivityPsPerV

    def stdpDelayStep(self, lagPs: float, targetBin: int, lrVPerPs: float = 0.008) -> float:
        """Closed-loop local STDP delay update steering ``w1[targetBin]`` toward ``lagPs``."""
        with torch.no_grad():
            curLag = float((self.w1[targetBin] - self.w0[targetBin]).item() * self.delaySensitivityPsPerV)
            errPs = float(lagPs) - curLag
            newW1 = float(self.w1[targetBin].item()) + float(lrVPerPs) * errPs
            self.w1[targetBin].fill_(max(0.49, min(0.88, newW1)))
            return errPs

    def _toLagScalarTorch(self, x: Any) -> Any:
        if x.ndim == 1:
            return x.unsqueeze(1)
        if x.ndim == 2 and x.shape[1] == 1:
            return x
        if x.ndim == 2:
            half = max(1, x.shape[1] // 2)
            diff = x[:, :half].mean(dim=1, keepdim=True) - x[:, half:].mean(dim=1, keepdim=True)
            return torch.clamp(diff * self.maxLagPs * 2.0, -self.maxLagPs, self.maxLagPs)
        if x.ndim in (3, 4):
            img = x[:, 0] if x.ndim == 4 else x
            half = max(1, img.shape[2] // 2)
            diff = img[:, :, :half].mean(dim=(1, 2)) - img[:, :, half:].mean(dim=(1, 2))
            return torch.clamp(25.0 * diff, -self.maxLagPs, self.maxLagPs).unsqueeze(1)
        raise ValueError(f"Unsupported input shape {tuple(x.shape)} for LarshJeffressDelayBank.")

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        coreT = self.numBins * transistorsPerJeffressUnit
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": 0,
            "numCapacitors": self.numBins * cellsPerJeffressUnit,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "perLayer": [],
        }

    def forward(self, x: Any) -> Any:
        """Return predicted ``XOUT`` swing voltages ``[B, numBins]`` (V)."""
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        lags = self._toLagScalarTorch(x)
        delta = lags - self.tunedLagsPs.unsqueeze(0)
        return self.maxSwingV * torch.exp(-0.5 * (delta / self.tuningWidthPs) ** 2)

    def forwardOde(
        self,
        lagsInput: np.ndarray,
        *,
        tStopNs: float = 2.8,
        dt: float = 0.25e-12,
        mismatch: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        from ..core.circuit import simulateEnsemble
        from ..core.primitives import build52tJeffressCircuit, parseJeffressResult

        arr = np.asarray(lagsInput, dtype=np.float64)
        if arr.ndim == 1:
            lags = arr
        elif arr.ndim == 2 and arr.shape[1] == 1:
            lags = arr[:, 0]
        elif arr.ndim == 2:
            half = max(1, arr.shape[1] // 2)
            lags = np.clip((arr[:, :half].mean(axis=1) - arr[:, half:].mean(axis=1)) * self.maxLagPs * 2.0, -self.maxLagPs, self.maxLagPs)
        else:
            img = arr[:, 0] if arr.ndim == 4 else arr
            half = max(1, img.shape[2] // 2)
            lags = np.clip(25.0 * (img[:, :, :half].mean(axis=(1, 2)) - img[:, :, half:].mean(axis=(1, 2))), -self.maxLagPs, self.maxLagPs)

        w0Np = self.w0.detach().cpu().numpy().astype(np.float64)
        w1Np = np.clip(self.w1.detach().cpu().numpy().astype(np.float64), 0.49, 0.88)
        circs = []
        meta = []
        for bIdx, lagVal in enumerate(lags):
            for k in range(self.numBins):
                mmBin = None
                if mismatch is not None:
                    start = (4 * k) % mismatch.shape[0]
                    mmBin = mismatch[(start + np.arange(4)) % mismatch.shape[0]]
                circs.append(
                    build52tJeffressCircuit(
                        float(w0Np[k]),
                        float(w1Np[k]),
                        float(lagVal),
                        vTh1=self.vTh1,
                        vTh2=self.vTh2,
                        fInGhz=self.fInGhz,
                        mismatch=mmBin,
                    )
                )
                meta.append((bIdx, k, float(lagVal)))

        swings = np.zeros((len(lags), self.numBins), dtype=np.float64)
        results = simulateEnsemble(circs, tStop=float(tStopNs) * 1.0e-9, dt=float(dt), recordStride=4)
        for res, (bIdx, k, lagVal) in zip(results, meta):
            parsed = parseJeffressResult(res, lagVal, fInGhz=self.fInGhz)
            swings[bIdx, k] = float(_getKey(parsed, "swBus2V", "sw_bus2_V"))
        return swings


__all__ = [
    "resolveFmCalibration",
    "resolvePhasePropCalibration",
    "divNorm0t",
    "injectMod6Noise",
    "clampD16TilesInplace",
    "_projectAdler26tSte",
    "projectAdler26tSte",
    "_PiecewiseLinearOdeAct",
    "LarshFmHopfAct",
    "LarshDiff26tAct",
    "LarshDivNorm",
    "LarshAntiPhaseError",
    "LarshMod6Linear",
    "LarshMod6Conv2d",
    "LarshDepthwiseConv2d",
    "LarshPointwiseConv2d",
    "LarshPassiveAvgPool2d",
    "LarshPhaseLinear",
    "LarshVsaBundle",
    "LarshDuplexLinear",
    "LarshIsingGrid",
    "LarshKuramotoEpLayer",
    "LarshJeffressDelayBank",
]
