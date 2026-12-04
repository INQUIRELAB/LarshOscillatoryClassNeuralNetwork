# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Tier-2 continuous 8-node 16 nm FinFET ODE verification evaluators."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import DispatchTracker, getDefault16nmCalibration, getMod6Key, pickFmCal
from .surrogateTrainer import _countConvFallback


def _arrayWaveform(col: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Return a zero-overhead callable returning a precomputed waveform column."""
    v0 = float(col[0])
    n0 = len(col)

    def _fn(t: np.ndarray) -> np.ndarray:
        if len(t) == n0:
            return col
        return np.full_like(t, v0, dtype=np.float64)

    return _fn


def _rocAucScore(yTrue: np.ndarray, yScore: np.ndarray) -> float:
    """Compute exact ROC-AUC via sklearn when installed or Mann-Whitney rank fallback."""
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(yTrue, yScore))
    except ImportError:
        yt = np.asarray(yTrue, dtype=np.int64)
        ys = np.asarray(yScore, dtype=np.float64)
        order = np.argsort(ys)
        ytSorted = yt[order]
        nPos = int(np.sum(ytSorted == 1))
        nNeg = len(ytSorted) - nPos
        if nPos == 0 or nNeg == 0:
            return 0.5
        ranks = np.arange(1, len(ytSorted) + 1, dtype=np.float64)
        # Handle tied scores with average ranks
        ysSorted = ys[order]
        i = 0
        while i < len(ysSorted):
            j = i + 1
            while j < len(ysSorted) and ysSorted[j] == ysSorted[i]:
                j += 1
            if j - i > 1:
                ranks[i:j] = 0.5 * (i + 1 + j)
            i = j
        sumPosRanks = float(np.sum(ranks[ytSorted == 1]))
        return (sumPosRanks - 0.5 * nPos * (nPos + 1)) / float(nPos * nNeg)


def _ridgeFitPredict(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xTe: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Fit multi-class ridge classifier via sklearn or closed-form normal equations."""
    try:
        from sklearn.linear_model import RidgeClassifier
        return RidgeClassifier(alpha=alpha).fit(xTr, yTr).predict(xTe)
    except ImportError:
        classes = np.unique(yTr)
        nCls = len(classes)
        yMat = -np.ones((len(yTr), nCls), dtype=np.float64)
        for ci, clsVal in enumerate(classes):
            yMat[yTr == clsVal, ci] = 1.0
        xTrA = np.hstack([xTr, np.ones((len(xTr), 1), dtype=np.float64)])
        xTeA = np.hstack([xTe, np.ones((len(xTe), 1), dtype=np.float64)])
        reg = np.eye(xTrA.shape[1], dtype=np.float64) * float(alpha)
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(xTrA.T @ xTrA + reg, xTrA.T @ yMat)
        return classes[np.argmax(xTeA @ coef, axis=1)]


def _extractPatches4x4S3P1(imgs28: np.ndarray) -> np.ndarray:
    """Extract overlapping 4x4 patches (stride=3, pad=1) -> [N, 9, 9, 16]."""
    imgs = np.asarray(imgs28, dtype=np.float32)
    n = imgs.shape[0]
    padded = np.pad(imgs, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    out = np.empty((n, 9, 9, 16), dtype=np.float32)
    for r in range(9):
        r0 = 3 * r
        for c in range(9):
            c0 = 3 * c
            out[:, r, c, :] = padded[:, r0:r0 + 4, c0:c0 + 4].reshape(n, 16)
    return out


def _passiveAvgPool2x2Np(x: np.ndarray) -> np.ndarray:
    """Passive 2x2 average pooling over [N, C, H, W] -> [N, C, H//2, W//2]."""
    h2 = (x.shape[2] // 2) * 2
    w2 = (x.shape[3] // 2) * 2
    return 0.25 * (
        x[:, :, 0:h2:2, 0:w2:2]
        + x[:, :, 0:h2:2, 1:w2:2]
        + x[:, :, 1:h2:2, 0:w2:2]
        + x[:, :, 1:h2:2, 1:w2:2]
    )


def _generateAoaBins(
    nBins: int,
    maxLagPs: float = 6.0,
    nPerAngle: int = 10,
    jitterPs: float = 0.25,
    seed: int = 314,
) -> Dict[str, Any]:
    angles = np.linspace(-60.0, 60.0, int(nBins), dtype=np.float64)
    lagsNom = maxLagPs * np.sin(np.radians(angles)) / np.sin(np.radians(60.0))
    rng = np.random.default_rng(seed + int(nBins))
    lagsAll: List[float] = []
    yAll: List[int] = []
    angAll: List[float] = []
    for ci, (ang, ln) in enumerate(zip(angles, lagsNom)):
        for _ in range(nPerAngle):
            lagsAll.append(float(ln + rng.normal(0.0, jitterPs)))
            yAll.append(ci)
            angAll.append(float(ang))
    return {
        "nBins": int(nBins),
        "anglesDeg": angles,
        "lagsNomPs": lagsNom,
        "lagsPs": np.array(lagsAll, dtype=np.float64),
        "y": np.array(yAll, dtype=np.int64),
        "anglesSampleDeg": np.array(angAll, dtype=np.float64),
        "jitterPs": float(jitterPs),
    }


def divNorm0tNp(x: np.ndarray, targetRms: float = 0.55, eps: float = 1e-3) -> np.ndarray:
    """Zero-transistor shared-bus and series-stacked tail per-sample RMS normalization."""
    if x.ndim == 2:
        rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps * eps)
    else:
        rms = np.sqrt(np.mean(x * x, axis=(1, 2, 3), keepdims=True) + eps * eps)
    gain = np.clip(targetRms / rms, 0.15, 4.5)
    return x * gain


def _getGainFit(cal: Dict[str, Any], vdd: float, diff26t: bool, tWinScale: float) -> float:
    entry = cal.get(getMod6Key(vdd, diff26t, tWinScale))
    if entry is None:
        return 1.0
    g = float(entry.get("gainFit", 1.0))
    return g if (0.6 <= g <= 1.5) else 1.0


def tiledMatvecScaledOde(
    x: np.ndarray,
    weight: np.ndarray,
    cal: Optional[Dict[str, Any]] = None,
    vdd: float = 0.75,
    diff26t: bool = True,
    mismatchTiles: Optional[np.ndarray] = None,
    tWinScale: float = 0.50,
    maxCells: int = 0,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "matvec",
    xScaleOverrides: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Per-tile D=16 rail-normalized Mod-6 continuous ODE matrix multiply ``Y = X @ W.T``.

    Applies constant-L2 RF PAPR back-off (``||X_tile||_2 <= 1.05``, ``||W_tile||_2 <= 1.25``)
    so unipolar spatial patches and FM activations stay in the linear mixing window of
    the series-stacked tail.
    """
    from larshNeuron.core.primitives import larshMod6DotBatchOde

    calDict = getDefault16nmCalibration() if cal is None else cal
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    w64 = np.ascontiguousarray(weight, dtype=np.float64)
    batchSize, inDim = x64.shape
    outDim, wInDim = w64.shape
    if inDim != wInDim:
        raise ValueError(f"Dimension mismatch: X {x64.shape} vs W {w64.shape}")
    nTiles = (inDim + 15) // 16
    nSgn = 2 if diff26t else 1
    gpuChunk = int(maxCells) if (maxCells is not None and int(maxCells) > 0) else None
    bOuter = (
        min(batchSize, 2048)
        if (gpuChunk is None or gpuChunk >= 4096)
        else max(1, min(batchSize, maxCells // max(outDim * nSgn, 1)))
    )
    gainCal = _getGainFit(calDict, vdd, diff26t, tWinScale)

    yTot = np.zeros((batchSize, outDim), dtype=np.float64)
    eTotFj = 0.0
    pVals: List[float] = []
    tCore = 0
    firstRecorded = False

    for ti in range(nTiles):
        c0 = 16 * ti
        c1 = min(inDim, c0 + 16)
        xt = x64[:, c0:c1]
        wt = w64[:, c0:c1]
        if xScaleOverrides is not None:
            xSc = float(xScaleOverrides[ti])
        else:
            xL2 = np.linalg.norm(xt, axis=1)
            xSc = max(
                float(np.percentile(np.abs(xt), 99.7)),
                float(np.percentile(xL2, 99.0)) / 1.05,
                1e-6,
            )
        xn = np.clip(xt / xSc, -1.0, 1.0)
        wL2 = np.linalg.norm(wt, axis=1)
        wSc = np.maximum(np.maximum(np.max(np.abs(wt), axis=1), wL2 / 1.25), 1e-6)
        wn = wt / wSc[:, None]

        mmT = None
        if mismatchTiles is not None:
            strideM = nSgn * outDim
            lo = (ti * strideM) % mismatchTiles.shape[0]
            idxM = (lo + np.arange(strideM)) % mismatchTiles.shape[0]
            mmT = mismatchTiles[idxM]

        tileESum = 0.0
        tileNSum = 0
        for b0 in range(0, batchSize, bOuter):
            b1 = min(batchSize, b0 + bOuter)
            res = larshMod6DotBatchOde(
                xn[b0:b1], wn, vdd=vdd, differential26t=diff26t,
                mismatchPerOut=mmT, tWinScale=tWinScale, gpuChunkCells=gpuChunk,
            )
            if tracker is not None and not firstRecorded and (b1 - b0) * outDim * nSgn >= 384:
                tracker.record(tag, requireGpu=False)
                firstRecorded = True
            yTot[b0:b1] += (res["Y"] / gainCal) * (xSc * wSc[None, :])
            nb = b1 - b0
            tileESum += float(res["energyFjPerSample"]) * nb
            tileNSum += nb
            pVals.append(float(res["powerUwPerCell"]))
        eTotFj += tileESum / max(tileNSum, 1)
        tCore += 13 * nSgn * outDim

    return {
        "Y": yTot,
        "energyFjPerSample": eTotFj,
        "powerUwPerCell": float(np.mean(pVals)) if pVals else 0.0,
        "nCoreTransistors": int(tCore),
        "nTiles": int(nTiles * outDim),
    }


def fmActOde(
    z: np.ndarray,
    fmCal: Dict[str, Any],
    mismatch: Optional[np.ndarray] = None,
    maxCells: int = 32768,
) -> Tuple[np.ndarray, float]:
    """Evaluate 13T FM Hopf-knee firing-rate activation via 8-node continuous ODE."""
    from larshNeuron.core.primitives import larshFmRateActivationOde

    z64 = np.asarray(z, dtype=np.float64)
    shape = z64.shape
    batchSize = shape[0]
    nCols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    flat2d = z64.reshape(batchSize, nCols)
    vdd = float(fmCal["vdd"])
    vDram = float(fmCal["vDram"])
    vDc = float(fmCal["vDcOp"])
    vSc = float(fmCal["vScaleOp"])
    fMax = float(fmCal["fMaxGhz"])

    bChunk = max(1, min(batchSize, maxCells // max(nCols, 1)))
    out = np.empty_like(flat2d)
    eSum = 0.0
    nSum = 0
    for b0 in range(0, batchSize, bChunk):
        b1 = min(batchSize, b0 + bChunk)
        res = larshFmRateActivationOde(
            flat2d[b0:b1], vDc=vDc, vScale=vSc, vDram=vDram, vdd=vdd,
            mismatch=mismatch, tStopNs=1.5,
        )
        out[b0:b1] = res["ratesGhz"] / fMax
        nb = b1 - b0
        eSum += float(res["energyFjPerSample"]) * nb
        nSum += nb
    return out.reshape(shape), eSum / max(nSum, 1)


def diff26tActOde(
    z: np.ndarray,
    fmCal: Dict[str, Any],
    mismatch: Optional[np.ndarray] = None,
    maxCells: int = 32768,
) -> Tuple[np.ndarray, float]:
    """Evaluate 26T zero-centered differential odd activation in a single ODE batch."""
    from larshNeuron.core.primitives import larshFmRateActivationOde

    z64 = np.asarray(z, dtype=np.float64)
    shape = z64.shape
    batchSize = shape[0]
    nCols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    flat2d = z64.reshape(batchSize, nCols)
    vdd = float(fmCal["vdd"])
    vDram = float(fmCal["vDram"])
    vMid = float(fmCal["vMidDiff"])
    vSc = float(fmCal["vScaleDiff"])
    denom = float(fmCal["fMaxGhz"]) * float(fmCal["gDiffMax"])

    pair = np.concatenate([flat2d, -flat2d], axis=1)
    bChunk = max(1, min(batchSize, maxCells // max(2 * nCols, 1)))
    out = np.empty_like(flat2d)
    eFj = 0.0
    for b0 in range(0, batchSize, bChunk):
        b1 = min(batchSize, b0 + bChunk)
        res = larshFmRateActivationOde(
            pair[b0:b1], vDc=vMid, vScale=vSc, vDram=vDram, vdd=vdd,
            mismatch=mismatch, tStopNs=1.5,
        )
        rg = res["ratesGhz"]
        out[b0:b1] = (rg[:, :nCols] - rg[:, nCols:]) / max(denom, 1e-6)
        eFj = float(res["energyFjPerSample"])
    return out.reshape(shape), eFj


def evalSpecNetOde(
    x: np.ndarray,
    weights: Dict[str, np.ndarray],
    cal: Optional[Dict[str, Any]] = None,
    vdd: float = 0.75,
    diff26t: bool = True,
    useDivNorm: bool = True,
    useSkip: bool = True,
    mismatchDie: Optional[np.ndarray] = None,
    tWinScale: Optional[float] = None,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "M2",
) -> Dict[str, Any]:
    """Run continuous 8-node ODE forward pass for dense M2/M4/M9/LarshOmni weights."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    dims = [int(d) for d in weights["dims"]]
    nLayers = len(dims) - 1
    tw = (0.50 if diff26t else 0.75) if tWinScale is None else float(tWinScale)
    fmCal = pickFmCal(calDict, vdd)
    h = np.asarray(x[:, :dims[0]], dtype=np.float64)
    prevH: Optional[np.ndarray] = None
    eTot = 0.0
    tTot = 0
    hLast = h
    mmOff = 0
    for i in range(nLayers):
        wi = weights[f"W{i + 1}"]
        bi = weights[f"b{i + 1}"]
        mmL = None
        if mismatchDie is not None:
            nNeed = ((dims[i] + 15) // 16) * dims[i + 1] * (2 if diff26t else 1)
            idx = (mmOff + np.arange(nNeed)) % mismatchDie.shape[0]
            mmL = mismatchDie[idx]
            mmOff += nNeed
        res = tiledMatvecScaledOde(
            h, wi, calDict, vdd=vdd, diff26t=diff26t,
            mismatchTiles=mmL, tWinScale=tw, maxCells=maxCells,
            tracker=tracker, tag=f"{tag}_L{i + 1}",
        )
        z = res["Y"] + bi[None, :]
        eTot += res["energyFjPerSample"]
        tTot += res["nCoreTransistors"]
        if i < nLayers - 1:
            mmA = None
            if mismatchDie is not None:
                idxA = (mmOff + np.arange(dims[i + 1])) % mismatchDie.shape[0]
                mmA = mismatchDie[idxA]
                mmOff += dims[i + 1]
            a, _ = fmActOde(z, fmCal, mismatch=mmA, maxCells=maxCells * 2)
            if useSkip and nLayers >= 3 and prevH is not None and prevH.shape[1] == a.shape[1]:
                a = 0.5 * (a + prevH)
            if useDivNorm:
                a = divNorm0tNp(a, targetRms=0.55)
            prevH = a
            h = a
            hLast = a
        else:
            h = z
    return {
        "logitsOde": h.astype(np.float32),
        "hLast": hLast.astype(np.float32),
        "energyFjPerSample": float(eTot),
        "nCoreTransistors": int(tTot),
    }


def _im2colNp(xNchw: np.ndarray, k: int, stride: int, pad: int) -> Tuple[np.ndarray, int, int]:
    """Extract [N, hOut, wOut, C*k*k] patches from [N, C, H, W]."""
    n, ch, height, width = xNchw.shape
    if pad > 0:
        xp = np.pad(xNchw, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    else:
        xp = xNchw
    ho = (height + 2 * pad - k) // stride + 1
    wo = (width + 2 * pad - k) // stride + 1
    out = np.empty((n, ho, wo, ch, k, k), dtype=np.float64)
    for r in range(ho):
        r0 = r * stride
        for c in range(wo):
            c0 = c * stride
            out[:, r, c] = xp[:, :, r0:r0 + k, c0:c0 + k]
    return out.reshape(n, ho, wo, ch * k * k), ho, wo


def evalConvSpecNetOde(
    imgs28: np.ndarray,
    weights: Dict[str, np.ndarray],
    spec: Dict[str, Any],
    layersMeta: Sequence[Dict[str, int]],
    cal: Optional[Dict[str, Any]] = None,
    vdd: float = 0.75,
    diff26t: bool = True,
    tWinScale: float = 0.50,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "M2C",
) -> Dict[str, Any]:
    """Run continuous 8-node ODE forward pass for M2C ConvSpecNet (depth 1..3)."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    n = imgs28.shape[0]
    depth = int(spec["depth"])
    s1 = int(spec.get("s1", 3))
    fmCal = pickFmCal(calDict, vdd)
    eTot = 0.0

    def _convStandard(xNchw, wOikk, bO, k, s, p, lt):
        nonlocal eTot
        cols, ho, wo = _im2colNp(xNchw, k, s, p)
        cOut = wOikk.shape[0]
        res = tiledMatvecScaledOde(
            cols.reshape(n * ho * wo, -1), wOikk.reshape(cOut, -1),
            calDict, vdd=vdd, diff26t=diff26t, tWinScale=tWinScale,
            maxCells=maxCells, tracker=tracker, tag=lt,
        )
        eTot += res["energyFjPerSample"] * (ho * wo)
        y = (res["Y"] + bO[None, :]).reshape(n, ho, wo, cOut)
        return np.transpose(y, (0, 3, 1, 2))

    def _convDw(xNchw, wC1kk, bC, k, p, lt):
        nonlocal eTot
        ch = xNchw.shape[1]
        ho = xNchw.shape[2] + 2 * p - k + 1
        wo = xNchw.shape[3] + 2 * p - k + 1
        out = np.empty((n, ch, ho, wo), dtype=np.float64)
        for ci in range(ch):
            colsC, _, _ = _im2colNp(xNchw[:, ci:ci + 1], k, 1, p)
            res = tiledMatvecScaledOde(
                colsC.reshape(n * ho * wo, k * k), wC1kk[ci:ci + 1].reshape(1, k * k),
                calDict, vdd=vdd, diff26t=diff26t, tWinScale=tWinScale,
                maxCells=maxCells, tracker=tracker if ci == 0 else None, tag=lt,
            )
            out[:, ci] = (res["Y"][:, 0] + bC[ci]).reshape(n, ho, wo)
            eTot += res["energyFjPerSample"] * (ho * wo)
        return out

    def _convPw(xNchw, wOi11, bO, lt):
        nonlocal eTot
        _, ci, height, width = xNchw.shape
        co = wOi11.shape[0]
        xFlat = np.transpose(xNchw, (0, 2, 3, 1)).reshape(n * height * width, ci)
        res = tiledMatvecScaledOde(
            xFlat, wOi11.reshape(co, ci),
            calDict, vdd=vdd, diff26t=diff26t, tWinScale=tWinScale,
            maxCells=maxCells, tracker=tracker, tag=lt,
        )
        eTot += res["energyFjPerSample"] * (height * width)
        return np.transpose((res["Y"] + bO[None, :]).reshape(n, height, width, co), (0, 3, 1, 2))

    x = imgs28[:, None, :, :].astype(np.float64)
    z1 = _convStandard(x, weights["conv1_weight"], weights["conv1_bias"], k=4, s=s1, p=1, lt=f"{tag}_c1")
    h, _ = fmActOde(z1, fmCal, maxCells=maxCells * 2)

    if depth == 1:
        h = divNorm0tNp(_passiveAvgPool2x2Np(h), targetRms=0.55)
    elif depth == 2:
        if s1 == 2:
            h = _passiveAvgPool2x2Np(h)
        h = divNorm0tNp(h, targetRms=0.55)
        h = _convDw(h, weights["dw2_weight"], weights["dw2_bias"], k=4, p=1, lt=f"{tag}_dw2")
        z2 = _convPw(h, weights["pw2_weight"], weights["pw2_bias"], lt=f"{tag}_pw2")
        h, _ = fmActOde(z2, fmCal, maxCells=maxCells * 2)
        h = divNorm0tNp(_passiveAvgPool2x2Np(h), targetRms=0.55)
    else:
        if s1 == 2:
            h = _passiveAvgPool2x2Np(h)
        h = divNorm0tNp(h, targetRms=0.55)
        h = _convDw(h, weights["dw2_weight"], weights["dw2_bias"], k=4, p=1, lt=f"{tag}_dw2")
        z2 = _convPw(h, weights["pw2_weight"], weights["pw2_bias"], lt=f"{tag}_pw2")
        h, _ = fmActOde(z2, fmCal, maxCells=maxCells * 2)
        h = divNorm0tNp(_passiveAvgPool2x2Np(h), targetRms=0.55)
        h = _convDw(h, weights["dw3_weight"], weights["dw3_bias"], k=3, p=1, lt=f"{tag}_dw3")
        z3 = _convPw(h, weights["pw3_weight"], weights["pw3_bias"], lt=f"{tag}_pw3")
        h, _ = fmActOde(z3, fmCal, maxCells=maxCells * 2)
        if h.shape[-1] >= 4:
            h = _passiveAvgPool2x2Np(h)
        h = divNorm0tNp(h, targetRms=0.55)

    hf = h.reshape(n, -1)
    if "fc1_weight" in weights:
        rf1 = tiledMatvecScaledOde(
            hf, weights["fc1_weight"], calDict, vdd=vdd, diff26t=diff26t,
            tWinScale=tWinScale, maxCells=maxCells, tracker=tracker, tag=f"{tag}_fc1",
        )
        eTot += rf1["energyFjPerSample"]
        hf, _ = fmActOde(rf1["Y"] + weights["fc1_bias"][None, :], fmCal, maxCells=maxCells * 2)
        hf = divNorm0tNp(hf, targetRms=0.55)

    fcOutW = weights["fcOut_weight"] if "fcOut_weight" in weights else weights["fc_out_weight"]
    fcOutB = weights["fcOut_bias"] if "fcOut_bias" in weights else weights["fc_out_bias"]
    rfo = tiledMatvecScaledOde(
        hf, fcOutW, calDict, vdd=vdd, diff26t=diff26t,
        tWinScale=tWinScale, maxCells=maxCells, tracker=tracker, tag=f"{tag}_fco",
    )
    eTot += rfo["energyFjPerSample"]
    logits = rfo["Y"] + fcOutB[None, :]
    tc = _countConvFallback(layersMeta, diff26t=diff26t)
    return {
        "logitsOde": logits.astype(np.float32),
        "energyFjPerSample": float(eTot),
        **tc,
    }


def evalSharedPatchFrontendOde(
    imgs28: np.ndarray,
    wFe: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    cal: Optional[Dict[str, Any]] = None,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
) -> Tuple[np.ndarray, float]:
    """Evaluate fixed 4x4 zero-backprop spatial patch front-end in 26T Mod-6 ODE."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    patches = _extractPatches4x4S3P1(imgs28)
    n = patches.shape[0]
    cOut = wFe.shape[0]
    res = tiledMatvecScaledOde(
        patches.reshape(n * 81, 16), wFe, calDict,
        vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells,
        tracker=tracker, tag="sharedPatch4x4Fe",
    )
    z = res["Y"].reshape(n, 9, 9, cOut)
    a, _ = fmActOde(z, calDict["fm0p75"], maxCells=maxCells * 2)
    aChw = np.transpose(a, (0, 3, 1, 2))
    p2 = _passiveAvgPool2x2Np(_passiveAvgPool2x2Np(aChw)).reshape(n, cOut * 4)
    featStd = np.clip((p2 - mu[None, :]) / sd[None, :], -3.0, 3.0) / 3.0
    return featStd.astype(np.float64), float(res["energyFjPerSample"] * 81)


def evalDuplexDfaOde(
    x: np.ndarray,
    weights: Dict[str, np.ndarray],
    cal: Optional[Dict[str, Any]] = None,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "M3",
) -> Dict[str, Any]:
    """Evaluate M3 full-duplex DFA network with 26T differential odd activations in ODE."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    dims = [int(d) for d in weights["dims"]]
    nLayers = len(dims) - 1
    fmCal = calDict["fm0p75"]
    h = np.asarray(x[:, :dims[0]], dtype=np.float64)
    eTot = 0.0
    tTot = 0
    for i in range(nLayers):
        res = tiledMatvecScaledOde(
            h, weights[f"W{i + 1}"], calDict, vdd=0.75, diff26t=True,
            tWinScale=0.50, maxCells=maxCells, tracker=tracker, tag=f"{tag}_L{i + 1}",
        )
        z = res["Y"] + weights[f"b{i + 1}"][None, :]
        eTot += res["energyFjPerSample"]
        tTot += res["nCoreTransistors"]
        if i < nLayers - 1:
            h, _ = diff26tActOde(z, fmCal, maxCells=maxCells * 2)
        else:
            h = z
    return {
        "logitsOde": h.astype(np.float32),
        "energyFjPerSample": float(eTot),
        "nCoreTransistors": int(tTot),
    }


def evalSpectralFfOde(
    x: np.ndarray,
    weights: Dict[str, np.ndarray],
    numClasses: int = 10,
    cal: Optional[Dict[str, Any]] = None,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "M6",
) -> Dict[str, Any]:
    """Evaluate M6 C-pass summed multi-layer goodness and 1-pass readout in 26T ODE."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    n = x.shape[0]
    hDims = [int(v) for v in weights["hDims"]]
    nLayers = len(hDims)
    lblScale = float(weights["lblScale"][0])
    fmCal = calDict["fm0p75"]

    # Reuse identical pure-image D=16 tiles across all numClasses overlays in Layer 1
    dX = int(x.shape[1])
    sharedCols = 16 * (dX // 16)
    xRep = np.repeat(x.astype(np.float64), numClasses, axis=0)
    oh = np.tile(np.eye(numClasses, dtype=np.float64) * lblScale, (n, 1))
    h = divNorm0tNp(np.concatenate([xRep, oh], axis=1), targetRms=0.55)
    gTot = np.zeros(n * numClasses, dtype=np.float64)
    e1Sweep = 0.0
    tTot = 0
    for li in range(nLayers):
        wLi = weights[f"W{li + 1}"]
        didReuse = False
        if li == 0 and 0 < sharedCols < h.shape[1] and numClasses > 1:
            h3d = h.reshape(n, numClasses, h.shape[1])
            if float(np.max(np.abs(h3d[:, :, :sharedCols] - h3d[:, :1, :sharedCols]))) <= 1e-13:
                nShT = sharedCols // 16
                shXSc: List[float] = []
                for ti in range(nShT):
                    xtFull = h[:, 16 * ti:16 * (ti + 1)]
                    xl2 = np.linalg.norm(xtFull, axis=1)
                    shXSc.append(max(
                        float(np.percentile(np.abs(xtFull), 99.7)),
                        float(np.percentile(xl2, 99.0)) / 1.05,
                        1e-6,
                    ))
                rSh = tiledMatvecScaledOde(
                    h3d[:, 0, :sharedCols], wLi[:, :sharedCols], calDict,
                    vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells,
                    tracker=tracker, tag=f"{tag}_L1_img", xScaleOverrides=shXSc,
                )
                rLbl = tiledMatvecScaledOde(
                    h[:, sharedCols:], wLi[:, sharedCols:], calDict,
                    vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells,
                    tracker=tracker, tag=f"{tag}_L1_lbl",
                )
                res = {
                    "Y": np.repeat(rSh["Y"], numClasses, axis=0) + rLbl["Y"],
                    "energyFjPerSample": rSh["energyFjPerSample"] + rLbl["energyFjPerSample"],
                    "nCoreTransistors": rSh["nCoreTransistors"] + rLbl["nCoreTransistors"],
                }
                didReuse = True
        if not didReuse:
            res = tiledMatvecScaledOde(
                h, wLi, calDict, vdd=0.75, diff26t=True,
                tWinScale=0.50, maxCells=maxCells, tracker=tracker, tag=f"{tag}_L{li + 1}",
            )
        z = res["Y"] + weights[f"b{li + 1}"][None, :]
        a, _ = fmActOde(z, fmCal, maxCells=maxCells * 2)
        gTot += np.mean(a * a, axis=1)
        e1Sweep += res["energyFjPerSample"]
        tTot += res["nCoreTransistors"]
        if li < nLayers - 1:
            h = divNorm0tNp(a, targetRms=0.55)
    scoresCpass = gTot.reshape(n, numClasses)

    neu = np.full((n, numClasses), lblScale / float(numClasses), dtype=np.float64)
    hn = divNorm0tNp(np.concatenate([x.astype(np.float64), neu], axis=1), targetRms=0.55)
    feats = []
    for li in range(nLayers):
        res = tiledMatvecScaledOde(
            hn, weights[f"W{li + 1}"], calDict, vdd=0.75, diff26t=True,
            tWinScale=0.50, maxCells=maxCells,
        )
        a, _ = fmActOde(res["Y"] + weights[f"b{li + 1}"][None, :], fmCal, maxCells=maxCells * 2)
        feats.append(a)
        if li < nLayers - 1:
            hn = divNorm0tNp(a, targetRms=0.55)
    fCat = np.concatenate(feats, axis=1)
    rRo = tiledMatvecScaledOde(
        fCat, weights["wReadout1pass"], calDict, vdd=0.75, diff26t=True,
        tWinScale=0.50, maxCells=maxCells,
    )
    logits1p = rRo["Y"] + weights["bReadout1pass"][None, :]
    return {
        "logitsOde": scoresCpass.astype(np.float32),
        "logitsOde1pass": logits1p.astype(np.float32),
        "energyFjPerSample": float(e1Sweep * numClasses),
        "energyFj1pass": float(e1Sweep + rRo["energyFjPerSample"]),
        "nCoreTransistors": int(tTot),
    }


def evalPhaseNetOde(
    fCplx: np.ndarray,
    weights: Dict[str, np.ndarray],
    cal: Optional[Dict[str, Any]] = None,
    mismatchDie: Optional[np.ndarray] = None,
    vblTrim: bool = False,
) -> Dict[str, Any]:
    """Evaluate M7 PhaseNet using 1:1 VDD-locked ODE phase shifts with optional V_BL trim."""
    from larshNeuron.core.primitives import larshFmRateActivationOde, larshPhasePropEvalWeightsOde

    calDict = getDefault16nmCalibration() if cal is None else cal
    cdims = [int(d) for d in weights["cdims"]]
    nLayers = len(cdims) - 1
    temp = float(weights["temp"][0])
    fLockGhz = float(calDict["phaseProp"]["fLockHz"]) * 1e-9

    h = np.asarray(fCplx[:, :cdims[0]], dtype=np.complex128)
    lockFracs: List[float] = []
    powSum = 0.0
    nCellsTot = 0
    mmOff = 0

    for i in range(nLayers):
        vd = weights[f"vdram{i + 1}"].copy()
        sgn = weights[f"sgn{i + 1}"]
        amp = weights[f"amp{i + 1}"]
        br = weights[f"br{i + 1}"]
        bi = weights[f"bi{i + 1}"]
        nW = vd.size
        mmL = None
        if mismatchDie is not None:
            idx = (mmOff + np.arange(nW)) % mismatchDie.shape[0]
            mmL = mismatchDie[idx]
            mmOff += nW
            if vblTrim:
                rNom = larshFmRateActivationOde(
                    np.full((nW,), 0.90), vDc=0.0, vScale=1.0, vDram=0.76, vdd=0.90,
                    mismatch=mmL, tStopNs=1.6,
                )
                rHi = larshFmRateActivationOde(
                    np.full((min(16, nW),), 0.90), vDc=0.0, vScale=1.0, vDram=0.79, vdd=0.90,
                    tStopNs=1.6,
                )
                rLo = larshFmRateActivationOde(
                    np.full((min(16, nW),), 0.90), vDc=0.0, vScale=1.0, vDram=0.73, vdd=0.90,
                    tStopNs=1.6,
                )
                slope = float(np.mean(rHi["ratesGhz"]) - np.mean(rLo["ratesGhz"])) / 0.06
                if abs(slope) > 1.0:
                    dvTrim = np.clip((fLockGhz - rNom["ratesGhz"]) / slope, -0.10, 0.10)
                    vd = np.clip(vd + dvTrim.reshape(vd.shape), 0.56, 0.92)

        rPp = larshPhasePropEvalWeightsOde(vd, mismatch=mmL)
        wCplx = sgn * amp * rPp["phasors"]
        lockFracs.append(float(rPp["lockedFrac"]))
        powSum += float(rPp["powerUwPerCell"]) * nW * 2.0
        nCellsTot += nW
        z = h @ wCplx.T + (br + 1j * bi)[None, :]
        if i < nLayers - 1:
            mag = np.sqrt(z.real ** 2 + z.imag ** 2 + 0.08)
            gate = 0.5 * (1.0 + z.real / mag)
            scale = (1.0 / (mag + 0.45)) * (0.35 + 0.65 * gate)
            h = z * scale
        else:
            h = z

    logits = temp * h.real
    return {
        "logitsOde": logits.astype(np.float32),
        "lockedFrac": float(np.mean(lockFracs)),
        "energyFjPerSample": float(powSum * 3.2),
        "nCoreTransistors": int(nCellsTot * 26),
    }


def evalVsaOde(
    x: np.ndarray,
    weights: Dict[str, np.ndarray],
    cal: Optional[Dict[str, Any]] = None,
    mismatchDie: Optional[np.ndarray] = None,
    maxCells: int = 16384,
    tracker: Optional[DispatchTracker] = None,
    tag: str = "M8",
) -> Dict[str, Any]:
    """Evaluate M8 13T D=16 Mod-6 holographic VSA similarity readout in ODE."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    om = weights["omega"]
    br = weights["bRff"]
    cp = weights["cProto"]
    z = np.cos(x.astype(np.float64) @ om.T + br[None, :])
    hBip = np.where(z >= 0.0, 1.0, -1.0)
    res = tiledMatvecScaledOde(
        hBip, cp, calDict, vdd=0.75, diff26t=False,
        mismatchTiles=mismatchDie, tWinScale=0.75, maxCells=maxCells,
        tracker=tracker, tag=tag,
    )
    dimD = hBip.shape[1]
    return {
        "logitsOde": (res["Y"] / math.sqrt(float(dimD))).astype(np.float32),
        "energyFjPerSample": float(res["energyFjPerSample"]),
        "nCoreTransistors": int(res["nCoreTransistors"]),
    }


_f3CalCache: Dict[Tuple[int, float, float], Tuple[float, float]] = {}


def evalOimEpLayerOde(
    xIn: np.ndarray,
    gW: np.ndarray,
    gBudgetUs: float = 400.0,
    gBiasUs: float = 35.0,
    cCoupFf: float = 1.2,
    tStopNs: float = 2.6,
    dt: float = 0.45e-12,
    chunkCircs: int = 256,
) -> Dict[str, Any]:
    """Evaluate constant-gBudget Family-3 OIM-EP layer via TR-BDF2 8-node ODE."""
    from larshNeuron.core.circuit import Circuit, pulse, simulateEnsemble
    from larshNeuron.core.primitives import fastCycleSeries
    from larshNeuron.core.processes import idxV1

    x = np.clip(np.asarray(xIn, dtype=np.float64), -1.0, 1.0)
    batchSize, nIn = x.shape
    nOut = gW.shape[0]
    cTot = (nIn + 1) * cCoupFf * 1e-15
    tStop = tStopNs * 1e-9
    tRef = 0.20e-9
    nSteps = int(round(tStop / dt)) + 1
    tGrid = np.arange(nSteps, dtype=np.float64) * dt
    tAc = tGrid - tRef
    maskOn = tGrid >= tRef

    cKey = (nIn, round(gBudgetUs, 1), round(cCoupFf, 2))
    if cKey in _f3CalCache:
        fRefHz, phi0 = _f3CalCache[cKey]
    else:
        cF0 = Circuit(process="16nmFINFET", vdd=0.90)
        cF0.addStimulus("s0", 0.90)
        cF0.addNeuron("R0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cF0.addAcShunt(0, "v1", rOhm=1e6 / gBudgetUs, vRef=0.0, cF=cTot)
        rF0 = cF0.simulate(tStop=1.9e-9, dt=dt, method="trbdf2", backend="numba", recordStride=2)
        fRefHz = fastCycleSeries(rF0.t, rF0.y[:, 0, idxV1], 0.5e-9, 1.9e-9)["fMeanGhz"] * 1e9
        cos0 = np.where(maskOn, 0.42 * np.cos(2.0 * np.pi * fRefHz * tAc), 0.0)
        cRef = Circuit(process="16nmFINFET", vdd=0.90)
        cRef.addStimulus("s0", pulse(0.90, delay=0.06e-9, width=tStop + 1e-9, rise=1e-12, fall=1e-12))
        cRef.addNeuron("R0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        gCalInj = min(60.0, 0.5 * gBudgetUs)
        cRef.addAcInjection(0, "v1", _arrayWaveform(cos0), rOhm=1e6 / gCalInj, cF=cTot * 0.5)
        cRef.addAcShunt(0, "v1", rOhm=1e6 / max(gBudgetUs - gCalInj, 20.0), vRef=0.0, cF=cTot * 0.5)
        rRef = cRef.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        mr = rRef.t >= (tStop - 0.7e-9)
        oscR = np.exp(-1j * 2.0 * np.pi * fRefHz * (rRef.t[mr] - tRef))
        v1r = rRef.y[mr, 0, idxV1]
        phi0 = float(np.angle(np.mean((v1r - np.mean(v1r)) * oscR)))
        _f3CalCache[cKey] = (fRefHz, phi0)

    gAbs = np.abs(gW)
    psi = 0.5 * math.pi * x
    reDrv = (np.abs(np.cos(psi)) @ gAbs.T) + gBiasUs
    imDrv = np.sin(psi) @ gW.T
    gSumO = np.maximum(np.sum(gAbs, axis=1) + gBiasUs, 1.0)
    cosT = np.where(maskOn, np.cos(2.0 * np.pi * fRefHz * tAc), 0.0)
    sinT = np.where(maskOn, np.sin(2.0 * np.pi * fRefHz * tAc), 0.0)
    stimWf = pulse(0.90, delay=0.06e-9, width=tStop + 1e-9, rise=1e-12, fall=1e-12)

    total = batchSize * nOut
    phiOut = np.empty((batchSize, nOut), dtype=np.float64)
    lockedCnt = 0
    powSum = 0.0
    fRefGhz = fRefHz * 1e-9

    for st in range(0, total, chunkCircs):
        en = min(st + chunkCircs, total)
        circs = []
        for gi in range(st, en):
            bi, oi = divmod(gi, nOut)
            gs = float(gSumO[oi])
            gInj = min(gs, gBudgetUs - 10.0)
            gSh = max(gBudgetUs - gInj, 10.0)
            sc = 0.42 / max(gInj, 1e-6)
            vEq = sc * (float(reDrv[bi, oi]) * cosT - float(imDrv[bi, oi]) * sinT)
            c = Circuit(process="16nmFINFET", vdd=0.90)
            c.addStimulus("s0", stimWf)
            c.addNeuron("O0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
            c.addAcInjection(0, "v1", _arrayWaveform(vEq), rOhm=1e6 / gInj, cF=cTot * (gInj / gBudgetUs))
            c.addAcShunt(0, "v1", rOhm=1e6 / gSh, vRef=0.0, cF=cTot * (gSh / gBudgetUs))
            circs.append(c)
        rl = simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)
        tR = rl[0].t
        mW = tR >= (tStop - 0.7e-9)
        oscW = np.exp(-1j * 2.0 * np.pi * fRefHz * (tR[mW] - tRef))
        for li, res in enumerate(rl):
            bi, oi = divmod(st + li, nOut)
            v1 = res.y[mW, 0, idxV1]
            ph = float(np.angle(np.mean((v1 - np.mean(v1)) * oscW))) - phi0
            phiOut[bi, oi] = (ph + math.pi) % (2.0 * math.pi) - math.pi
            cs = fastCycleSeries(res.t, res.y[:, 0, idxV1], tStop - 0.7e-9, tStop)
            if abs(cs["fMeanGhz"] - fRefGhz) / max(fRefGhz, 1.0) < 0.015:
                lockedCnt += 1
            powSum += float(np.mean(res.iVdd[mW, 0])) * 0.90 * 1e6

    meanP = powSum / max(total, 1)
    return {
        "phiRad": phiOut,
        "logitsOde": (7.0 * np.sin(phiOut)).astype(np.float32),
        "lockedFrac": float(lockedCnt / max(total, 1)),
        "energyFjPerSample": float(meanP * (nIn + nOut) * tStopNs),
        "nCoreTransistors": int((nIn + nOut) * 13),
    }


_isingCalCache: Dict[Tuple[int, float, float, str], Dict[str, Any]] = {}


def evalIsingMrfOde(
    noisyGrids: np.ndarray,
    mode: str = "annealed",
    rFerroOhm: float = 36e3,
    rFieldOhm: float = 44e3,
    aShil: float = 0.055,
    tStopNs: float = 4.0,
    dt: float = 0.45e-12,
    batchGpu: int = 16,
    captureSnapshotsNs: Optional[Sequence[float]] = None,
    tracker: Optional[DispatchTracker] = None,
) -> Dict[str, Any]:
    """Run generalized L x L Family-3 2:1 SHIL Ising MRF denoiser in 8-node ODE.

    Corner and edge spins include compensating dummy AC shunts so every site
    shares an identical loaded oscillation frequency.
    """
    from larshNeuron.core.circuit import Circuit, pulse, simulateEnsemble
    from larshNeuron.core.primitives import fastCycleSeries
    from larshNeuron.core.processes import idxV1

    grids = np.asarray(noisyGrids, dtype=np.float64)
    batchSize, side, sideW = grids.shape
    if side != sideW:
        raise ValueError(f"Expected square grids [B, L, L], got {grids.shape}")
    kSpins = side * side
    tStop = tStopNs * 1e-9
    tInj0 = 0.25e-9
    dlyBase = 0.12e-9

    def _phWin(resObj, f0Val, t0S, t1S, oscFull=None):
        i0 = int(np.searchsorted(resObj.t, t0S, side="left"))
        i1 = int(np.searchsorted(resObj.t, t1S, side="right"))
        osc = (
            np.exp(-1j * 2.0 * np.pi * f0Val * (resObj.t[i0:i1] - tInj0))
            if oscFull is None
            else oscFull[i0:i1]
        )
        v1 = resObj.y[i0:i1, :, idxV1]
        z = np.mean((v1 - np.mean(v1, axis=0, keepdims=True)) * osc[:, None], axis=0)
        return np.angle(z)

    key = (side, float(rFerroOhm), float(rFieldOhm), str(mode))
    cc = _isingCalCache.get(key)
    if cc is None:
        nSteps = int(round(tStop / dt)) + 1
        tGrid = np.arange(nSteps, dtype=np.float64) * dt
        cF0 = Circuit(process="16nmFINFET", vdd=0.90)
        cF0.addStimulus("s0", 0.90)
        cF0.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cF0.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cF0.addAcShunt(0, "v1", rOhm=rFieldOhm, vRef=0.0, cF=20e-15)
        rF0 = cF0.simulate(tStop=2.0e-9, dt=dt, method="trbdf2", backend="numba", recordStride=2)
        f0Hz = fastCycleSeries(rF0.t, rF0.y[:, 0, idxV1], 0.5e-9, 2.0e-9)["fMeanGhz"] * 1e9
        fShil = 2.0 * f0Hz
        periodS = 1.0 / f0Hz

        vddSh = 0.90 + np.where(tGrid >= 0.05e-9, aShil, 0.0) * np.sin(2.0 * np.pi * fShil * tGrid)
        injRaw = np.where(tGrid >= tInj0, 0.26 * np.cos(2.0 * np.pi * f0Hz * (tGrid - tInj0)), 0.0)
        stCal = pulse(0.90, delay=dlyBase, width=tStop + 1e-9, rise=1e-12, fall=1e-12)

        cs = Circuit(process="16nmFINFET", vdd=_arrayWaveform(vddSh))
        cs.addStimulus("s0", stCal)
        cs.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cs.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cs.addAcShunt(0, "v1", rOhm=rFieldOhm, vRef=0.0, cF=20e-15)

        ci = Circuit(process="16nmFINFET", vdd=0.90)
        ci.addStimulus("s0", stCal)
        ci.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        ci.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        ci.addAcInjection(0, "v1", _arrayWaveform(injRaw), rOhm=rFieldOhm, cF=20e-15)
        rs = cs.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        ri = ci.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        dphi = float(
            _phWin(rs, f0Hz, tStop - 0.75e-9, tStop)[0]
            - _phWin(ri, f0Hz, tStop - 0.75e-9, tStop)[0]
        )
        injPos = np.where(
            tGrid >= tInj0, 0.26 * np.cos(2.0 * np.pi * f0Hz * (tGrid - tInj0) + dphi), 0.0
        )
        injPosWf = _arrayWaveform(injPos)
        injNegWf = _arrayWaveform(-injPos)

        if mode == "annealed":
            env = aShil * np.clip((tGrid - 1.7e-9) / 1.3e-9, 0.0, 1.0)
        else:
            env = np.where(tGrid >= 0.05e-9, aShil, 0.0)
        vddWf = _arrayWaveform(0.90 + env * np.sin(2.0 * np.pi * fShil * tGrid))
        stPos = pulse(0.90, delay=dlyBase, width=tStop + 1e-9, rise=1e-12, fall=1e-12)
        stNeg = pulse(0.90, delay=dlyBase + 0.5 * periodS, width=tStop + 1e-9, rise=1e-12, fall=1e-12)

        chk = Circuit(process="16nmFINFET", vdd=vddWf)
        chk.addStimulus("s0", stPos)
        chk.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        chk.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        chk.addAcInjection(0, "v1", injPosWf, rOhm=rFieldOhm, cF=20e-15)
        rchk = chk.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        phiRef = float(_phWin(rchk, f0Hz, tStop - 0.75e-9, tStop)[0])

        edges: List[Tuple[int, int]] = []
        deg = np.zeros(kSpins, dtype=np.int64)
        for r in range(side):
            for col in range(side):
                u = side * r + col
                if col + 1 < side:
                    edges.append((u, u + 1))
                    deg[u] += 1
                    deg[u + 1] += 1
                if r + 1 < side:
                    edges.append((u, u + side))
                    deg[u] += 1
                    deg[u + side] += 1
        cc = {
            "f0Hz": f0Hz,
            "vddWf": vddWf,
            "phiRef": phiRef,
            "injPosWf": injPosWf,
            "injNegWf": injNegWf,
            "stPos": stPos,
            "stNeg": stNeg,
            "edges": edges,
            "deg": deg,
        }
        _isingCalCache[key] = cc

    bStep = max(4, min(batchGpu, 1024 // max(kSpins, 16)))
    softOut = np.empty((batchSize, side, side), dtype=np.float64)
    binOut = np.empty((batchSize, side, side), dtype=np.float64)
    snaps: List[Any] = []
    powTot = 0.0
    oscFull = None
    ip0 = 0

    for b0 in range(0, batchSize, bStep):
        b1 = min(batchSize, b0 + bStep)
        circs = []
        for b in range(b0, b1):
            yf = grids[b].reshape(kSpins)
            c = Circuit(process="16nmFINFET", vdd=cc["vddWf"])
            for i in range(kSpins):
                isPos = yf[i] > 0.0
                c.addStimulus(f"s{i}", cc["stPos"] if isPos else cc["stNeg"])
                c.addNeuron(f"X{i}", inp=f"s{i}", out=f"o{i}", vDram=0.70, vbias=0.50)
                c.addAcInjection(
                    i, "v1", cc["injPosWf"] if isPos else cc["injNegWf"], rOhm=rFieldOhm, cF=20e-15
                )
                miss = int(4 - cc["deg"][i])
                if miss > 0:
                    c.addAcShunt(
                        i, "v1", rOhm=rFerroOhm / float(miss), vRef=0.0, cF=float(miss) * 20e-15
                    )
            for (u, v) in cc["edges"]:
                c.addAcCoupler(u, "v1", v, "v1", rOhm=rFerroOhm, cF=20e-15)
            circs.append(c)
        resL = simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)
        if tracker is not None and b0 == 0:
            tracker.record(f"ising_{side}x{side}_{mode}", requireGpu=False)
        if oscFull is None:
            tR = resL[0].t
            oscFull = np.exp(-1j * 2.0 * np.pi * cc["f0Hz"] * (tR - tInj0))
            ip0 = int(np.searchsorted(tR, 0.5e-9, side="left"))
        for li, res in enumerate(resL):
            gb = b0 + li
            ph = _phWin(res, cc["f0Hz"], tStop - 0.75e-9, tStop, oscFull=oscFull) - cc["phiRef"]
            pw = (ph + math.pi) % (2.0 * math.pi) - math.pi
            mSoft = np.cos(pw)
            softOut[gb] = mSoft.reshape(side, side)
            binOut[gb] = np.where(mSoft >= 0.0, 1.0, -1.0).reshape(side, side)
            powTot += float(np.sum(np.mean(res.iVdd[ip0:], axis=0))) * 0.90 * 1e6
            if captureSnapshotsNs is not None and gb < 4:
                sB = []
                for tn in captureSnapshotsNs:
                    ps = _phWin(
                        res, cc["f0Hz"],
                        max(0.25e-9, (tn - 0.16) * 1e-9),
                        min(tStop, (tn + 0.16) * 1e-9),
                        oscFull=oscFull,
                    ) - cc["phiRef"]
                    sB.append(np.cos(ps).reshape(side, side).astype(np.float32).tolist())
                snaps.append(sB)

    meanP = powTot / max(batchSize, 1)
    return {
        "gridSize": int(side),
        "mode": mode,
        "softCosPhi": softOut.astype(np.float32),
        "denoisedBin": binOut.astype(np.float32),
        "snapshotsCosPhi": snaps,
        "arrayPowerUw": float(meanP),
        "energyFjPerImage": float(meanP * tStopNs),
        "nCoreTransistors": int(kSpins * 13),
    }


def evalPredCodeBankOde(
    xId: np.ndarray,
    xCorr: np.ndarray,
    xOod: np.ndarray,
    predTmpl: np.ndarray,
    bankSizes: Sequence[int] = (1, 2, 4, 8, 16),
) -> List[Dict[str, Any]]:
    """Evaluate 0-T anti-phase predictive coding XERR anomaly bank scaling in ODE."""
    from larshNeuron.core.primitives import larshPredictiveAnomalyOde

    def _minResid(xArr: np.ndarray) -> np.ndarray:
        dists = np.sum((xArr[:, None, :] - predTmpl[None, :, :]) ** 2, axis=2)
        bestC = np.argmin(dists, axis=1)
        return xArr - predTmpl[bestC]

    resId = _minResid(xId)
    resCo = _minResid(xCorr)
    resOo = _minResid(xOod)
    featDim = resId.shape[1]

    rows: List[Dict[str, Any]] = []
    for mCh in bankSizes:
        mChI = int(mCh)
        edges = np.linspace(0, featDim, mChI + 1, dtype=int)

        def _subErrs(rMat: np.ndarray) -> np.ndarray:
            se = np.empty((len(rMat), mChI), dtype=np.float64)
            for k in range(mChI):
                a, b = int(edges[k]), max(int(edges[k + 1]), int(edges[k]) + 1)
                se[:, k] = np.sqrt(np.mean(rMat[:, a:b] ** 2, axis=1))
            return se

        eIdRaw = _subErrs(resId)
        eCoRaw = _subErrs(resCo)
        eOoRaw = _subErrs(resOo)
        refScale = np.maximum(np.percentile(eIdRaw, 92, axis=0) * 2.2, 1e-4)
        eAll = np.clip(np.vstack([eIdRaw, eCoRaw, eOoRaw]) / refScale[None, :], 0.0, 1.0)
        rOde = larshPredictiveAnomalyOde(eAll.ravel(), vdd=0.90)
        xerrMat = rOde["xerrGhz"].reshape(eAll.shape)
        scoreAll = 0.65 * np.mean(xerrMat, axis=1) + 0.35 * np.max(xerrMat, axis=1)
        nId, nCo = len(xId), len(xCorr)
        sId = scoreAll[:nId]
        sCo = scoreAll[nId:nId + nCo]
        sOo = scoreAll[nId + nCo:]

        aurocCo = _rocAucScore(np.concatenate([np.zeros(nId), np.ones(nCo)]), np.concatenate([sId, sCo]))
        aurocOo = _rocAucScore(np.concatenate([np.zeros(nId), np.ones(len(sOo))]), np.concatenate([sId, sOo]))
        aurocComb = _rocAucScore(
            np.concatenate([np.zeros(nId), np.ones(nCo + len(sOo))]),
            np.concatenate([sId, sCo, sOo]),
        )
        rows.append({
            "mChannels": mChI,
            "nCoreTransistors": int(mChI * 39),
            "aurocCorrupted": aurocCo,
            "aurocOod": aurocOo,
            "aurocCombined": aurocComb,
            "meanXerrIdGhz": float(np.mean(sId)),
            "meanXerrCorrGhz": float(np.mean(sCo)),
            "meanXerrOodGhz": float(np.mean(sOo)),
            "powerUwBank": float(np.mean(rOde["xerrPowerUw"]) * mChI),
        })
    return rows


def evalFewShotH1Ode(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    cal: Optional[Dict[str, Any]] = None,
    widths: Sequence[int] = (4, 8, 16, 32, 64, 128, 256),
    shots: Sequence[int] = (1, 5, 10, 25, 100),
    numClasses: int = 10,
    seed: int = 42,
    maxCells: int = 16384,
) -> List[Dict[str, Any]]:
    """Compare pure VSA, cold-start DFA, and H1 VSA-Duplex few-shot heads in ODE."""
    calDict = getDefault16nmCalibration() if cal is None else cal
    rng = np.random.default_rng(seed)
    dIn = xTr.shape[1]
    fmCal = calDict["fm0p75"]
    vg = np.asarray(fmCal["vGrid"], dtype=np.float64)
    fn = np.asarray(fmCal["fGhz"], dtype=np.float64) / float(fmCal["fMaxGhz"])
    vDc, vSc = float(fmCal["vDcOp"]), float(fmCal["vScaleOp"])

    rows: List[Dict[str, Any]] = []
    for width in widths:
        hI = int(width)
        wProj = rng.normal(0.0, math.sqrt(1.6 / dIn), size=(hI, dIn))
        rP = tiledMatvecScaledOde(
            xTe, wProj, calDict, vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells
        )
        aTeOde, _ = fmActOde(rP["Y"], fmCal, maxCells=maxCells * 2)
        aTeN = aTeOde / np.maximum(np.linalg.norm(aTeOde, axis=1, keepdims=True), 1e-8)

        nT = ((dIn + 15) // 16) * hI * 26 + ((hI + 15) // 16) * numClasses * 26
        perShot: Dict[str, Dict[str, float]] = {}
        for shot in shots:
            kI = int(shot)
            idxK = np.concatenate([
                rng.choice(np.where(yTr == cls)[0], size=kI, replace=False) for cls in range(numClasses)
            ])
            xk, yk = xTr[idxK].astype(np.float64), yTr[idxK]
            ak = np.interp(np.clip(vDc + vSc * (xk @ wProj.T), vg[0], vg[-1]), vg, fn)
            akN = ak / np.maximum(np.linalg.norm(ak, axis=1, keepdims=True), 1e-8)

            cVsa = np.zeros((numClasses, hI), dtype=np.float64)
            for cls in range(numClasses):
                pc = akN[yk == cls].mean(axis=0)
                cVsa[cls] = pc / max(float(np.linalg.norm(pc)), 1e-8)

            def _fitDelta(wInit: np.ndarray, steps: int = 45, lr: float = 0.25) -> np.ndarray:
                w = wInit.copy()
                for st in range(steps):
                    lg = 8.0 * (akN @ w.T)
                    lg -= lg.max(axis=1, keepdims=True)
                    pr = np.exp(lg)
                    pr /= pr.sum(axis=1, keepdims=True)
                    err = pr
                    err[np.arange(len(yk)), yk] -= 1.0
                    gW = (err.T @ akN) / len(yk) + 0.008 * w
                    w -= (lr * (0.96 ** st)) * gW
                return w

            wCold = _fitDelta(np.zeros((numClasses, hI), dtype=np.float64), steps=20, lr=0.22)
            wH1 = _fitDelta(cVsa.copy(), steps=30, lr=0.14 if kI <= 10 else 0.22)

            lv = tiledMatvecScaledOde(aTeN, cVsa, calDict, vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells)["Y"]
            lc = tiledMatvecScaledOde(aTeN, wCold, calDict, vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells)["Y"]
            lh = tiledMatvecScaledOde(aTeN, wH1, calDict, vdd=0.75, diff26t=True, tWinScale=0.50, maxCells=maxCells)["Y"]
            perShot[str(kI)] = {
                "vsaAccOde": 100.0 * float(np.mean(lv.argmax(axis=1) == yTe)),
                "coldDuplexAccOde": 100.0 * float(np.mean(lc.argmax(axis=1) == yTe)),
                "h1VsaDuplexAccOde": 100.0 * float(np.mean(lh.argmax(axis=1) == yTe)),
            }
        key10 = "10" if "10" in perShot else str(int(shots[0]))
        rows.append({
            "nHidden": hI,
            "nCoreTransistors": int(nT),
            "acc10ShotH1": float(perShot[key10]["h1VsaDuplexAccOde"]),
            "perShot": perShot,
        })
    return rows


def evalVsaAndCfcOde(
    cal: Optional[Dict[str, Any]] = None,
    dimsD: Sequence[int] = (8, 16, 32, 64),
    kItemsList: Sequence[int] = (2, 4, 6, 8),
    nTrials: int = 24,
    nMcDies: int = 10,
    seed: int = 777,
    maxCells: int = 16384,
) -> Dict[str, Any]:
    """Evaluate 13T VSA Kanerva capacity (TT + Pelgrom MC) and 26T Theta-Gamma CFC link."""
    from larshNeuron.core.primitives import larshCfcStream4x4Ode, samplePelgromChip

    calDict = getDefault16nmCalibration() if cal is None else cal
    rng = np.random.default_rng(seed)

    def _hadamard(n: int) -> np.ndarray:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return h

    nFillers = 8
    vsaRows: List[Dict[str, Any]] = []
    for dim in dimsD:
        dI = int(dim)
        hMat = _hadamard(max(dI, 8))
        fillers = hMat[:nFillers, :dI].copy()
        if dI >= 16:
            roles = hMat[nFillers:nFillers + 8, :dI].copy()
        else:
            roles = rng.choice([-1.0, 1.0], size=(8, dI))

        nTilesPerQ = (dI + 15) // 16
        nCoreT = nTilesPerQ * nFillers * 13

        kMap: Dict[str, Dict[str, Any]] = {}
        for kItems in kItemsList:
            kI = int(kItems)
            qList: List[np.ndarray] = []
            yList: List[int] = []
            for _ in range(nTrials):
                fPick = rng.choice(nFillers, size=kI, replace=(kI > nFillers))
                bundle = np.zeros(dI, dtype=np.float64)
                for rI in range(kI):
                    bundle += roles[rI] * fillers[fPick[rI]]
                bundle /= max(math.sqrt(float(kI)), 1.0)
                for rI in range(kI):
                    qList.append(bundle * roles[rI])
                    yList.append(int(fPick[rI]))
            qArr = np.asarray(qList, dtype=np.float64)
            yArr = np.asarray(yList, dtype=np.int64)

            rTt = tiledMatvecScaledOde(
                qArr, fillers, calDict, vdd=0.75, diff26t=False,
                tWinScale=0.75, maxCells=maxCells,
            )
            accTt = 100.0 * float(np.mean(rTt["Y"].argmax(axis=1) == yArr))

            nMcQ = min(len(yArr), 48)
            mcAccs: List[float] = []
            for di in range(nMcDies):
                mm = samplePelgromChip(nTilesPerQ * nFillers, seed=9100 + dI * 100 + kI * 10 + di)
                rMc = tiledMatvecScaledOde(
                    qArr[:nMcQ], fillers, calDict, vdd=0.75, diff26t=False,
                    mismatchTiles=mm, tWinScale=0.75, maxCells=maxCells,
                )
                mcAccs.append(100.0 * float(np.mean(rMc["Y"].argmax(axis=1) == yArr[:nMcQ])))

            kMap[str(kI)] = {
                "accTtOde": accTt,
                "accMc10MeanOde": float(np.mean(mcAccs)) if mcAccs else accTt,
                "accMc10MinOde": float(np.min(mcAccs)) if mcAccs else accTt,
                "accMc10StdOde": float(np.std(mcAccs)) if mcAccs else 0.0,
                "nQueriesTt": int(len(yArr)),
            }
        kRef = "4" if "4" in kMap else str(int(kItemsList[0]))
        vsaRows.append({
            "dimD": dI,
            "nCoreTransistors": int(nCoreT),
            "nCoreTransistorsCellEquiv": int(dI * 13),
            "accK4Tt": float(kMap[kRef]["accTtOde"]),
            "accK4Mc10": float(kMap[kRef]["accMc10MeanOde"]),
            "byKItems": kMap,
        })

    mats = rng.uniform(-0.9, 0.9, size=(16, 4, 4))
    cfcRes = larshCfcStream4x4Ode(mats, vdd=0.90, fastMode=False)
    cfcSummary = {
        "nScenes": 16,
        "itemR2": float(cfcRes["itemR2"]),
        "nrmsePct": float(cfcRes["nrmsePct"]),
        "power26tUw": float(cfcRes["power26tUw"]),
        "fjPerItem": float(cfcRes["fjPerItem"]),
        "throughputGitemsS": float(cfcRes["throughputGitemsS"]),
    }
    return {"vsaKanerva": vsaRows, "cfc26tLink": cfcSummary}


def evalReservoirVowelsOde(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    nResList: Sequence[int] = (4, 8, 16, 32, 64, 128),
    numClasses: int = 7,
    seed: int = 42,
    maxCells: int = 16384,
) -> List[Dict[str, Any]]:
    """Evaluate heterogeneous nonlinear oscillator reservoir ladder on spoken vowels."""
    from larshNeuron.core.circuit import Circuit
    from larshNeuron.core.primitives import fastCycleSeries
    from larshNeuron.core.processes import idxVout

    rng = np.random.default_rng(seed)
    dIn = xTr.shape[1]
    maxR = max(int(v) for v in nResList)
    wAll = rng.normal(0.0, 1.0 / math.sqrt(dIn), size=(maxR, dIn))
    vDrams = np.linspace(0.54, 0.86, maxR)

    def _extractOde(xArr: np.ndarray, nR: int) -> Tuple[np.ndarray, float]:
        batchSize = xArr.shape[0]
        zMat = xArr.astype(np.float64) @ wAll[:nR].T
        tot = batchSize * nR
        zf = zMat.reshape(-1)
        rates = np.empty(tot, dtype=np.float64)
        swings = np.empty(tot, dtype=np.float64)
        pVals: List[float] = []
        chunk = min(2048, maxCells)
        for st in range(0, tot, chunk):
            en = min(tot, st + chunk)
            ckt = Circuit(process="16nmFINFET", vdd=0.90)
            for li, gi in enumerate(range(st, en)):
                ri = gi % nR
                vs = float(np.clip(0.46 + 0.28 * zf[gi], 0.08, 0.90))
                ckt.addStimulus(f"s{li}", vs)
                ckt.addNeuron(f"R{li}", inp=f"s{li}", out=f"o{li}", vDram=float(vDrams[ri]), vbias=0.50)
            res = ckt.simulate(
                tStop=1.6e-9, dt=0.20e-12, method="rk4", backend="numba", parallel=True, recordStride=4
            )
            mw = res.t >= 0.5e-9
            for li in range(en - st):
                cs = fastCycleSeries(res.t, res.y[:, li, idxVout], 0.5e-9, 1.6e-9, minSwing=0.05)
                rates[st + li] = cs["fMeanGhz"]
                swings[st + li] = cs["swingMeanV"]
            pVals.append(float(np.mean(res.iVdd[mw])) * 0.90 * 1e6)
        feats = np.hstack([rates.reshape(batchSize, nR), swings.reshape(batchSize, nR)])
        return feats, float(np.mean(pVals)) * nR * 1.1

    fTrFull, _ = _extractOde(xTr, maxR)
    fTeFull, eMax = _extractOde(xTe, maxR)
    rows: List[Dict[str, Any]] = []
    for nr in nResList:
        nrI = int(nr)
        idxR = np.linspace(0, maxR - 1, nrI, dtype=int)
        ftr = np.hstack([fTrFull[:, idxR], fTrFull[:, maxR + idxR]])
        fte = np.hstack([fTeFull[:, idxR], fTeFull[:, maxR + idxR]])
        mu = ftr.mean(axis=0)
        sd = ftr.std(axis=0) + 1e-6
        ftrN = (ftr - mu) / sd
        fteN = (fte - mu) / sd
        bestA, bestS = 1.0, -1.0
        for alpha in (0.1, 0.5, 2.0, 8.0, 25.0):
            scL: List[float] = []
            for fi in range(5):
                vm = np.arange(len(yTr)) % 5 == fi
                pr = _ridgeFitPredict(ftrN[~vm], yTr[~vm], ftrN[vm], alpha=alpha)
                scL.append(float(np.mean(pr == yTr[vm])))
            meanCv = float(np.mean(scL))
            if meanCv > bestS:
                bestS = meanCv
                bestA = alpha
        preds = _ridgeFitPredict(ftrN, yTr, fteN, alpha=bestA)
        acc = 100.0 * float(np.mean(preds == yTe))
        nRoT = ((2 * nrI + 15) // 16) * numClasses * 13
        rows.append({
            "nRes": nrI,
            "nCoreTransistors": int(nrI * 13 + nRoT),
            "valCvAcc": 100.0 * bestS,
            "testAccOde": acc,
            "ridgeAlpha": bestA,
            "energyFjPerSample": float(eMax * (nrI / float(maxR))),
        })
    return rows


def evalEqualRmsMorphOde(
    nCellsList: Sequence[int] = (1, 2, 4, 8, 16),
    nTrPerClass: int = 30,
    nTePerClass: int = 40,
) -> Dict[str, Any]:
    """Evaluate 4-class equal-RMS asymmetric pulse morphology classification (no FFT)."""
    from larshNeuron.core.circuit import Circuit
    from larshNeuron.core.primitives import exactRmsShapeWf, fastCycleSeries
    from larshNeuron.core.processes import idxVout

    shapes = ["saw_fall", "saw_rise", "square50", "spike15"]
    maxN = max(int(v) for v in nCellsList)
    vdcs = np.linspace(0.36, 0.56, maxN)
    wds = np.tile(np.array([0.64, 0.72, 0.78, 0.68]), (maxN + 3) // 4)[:maxN]
    nTotC = nTrPerClass + nTePerClass
    tStop, tW0, dt = 1.4e-9, 0.40e-9, 0.20e-12

    featAll = np.zeros((4, nTotC, maxN), dtype=np.float64)
    rmsPerShape: List[List[float]] = [[] for _ in range(4)]
    pCellList: List[float] = []

    jobs = [(si, ti, ni) for si in range(4) for ti in range(nTotC) for ni in range(maxN)]
    for st in range(0, len(jobs), 512):
        sub = jobs[st:st + 512]
        ckt = Circuit(process="16nmFINFET", vdd=0.90)
        for li, (si, ti, ni) in enumerate(sub):
            wf = exactRmsShapeWf(
                shapes[si], fInGhz=64.0, vDc=float(vdcs[ni]),
                noiseStd=0.014, seed=5000 + si * 1000 + ti * 29 + ni,
            )
            ckt.addStimulus(f"s{li}", wf)
            ckt.addNeuron(f"M{li}", inp=f"s{li}", out=f"o{li}", vDram=float(wds[ni]), vbias=0.50)
        res = ckt.simulate(
            tStop=tStop, dt=dt, method="rk4", backend="numba", parallel=True, recordStride=2
        )
        mw = res.t >= tW0
        for li, (si, ti, ni) in enumerate(sub):
            cs = fastCycleSeries(res.t, res.y[:, li, idxVout], tW0, tStop, minSwing=0.04)
            featAll[si, ti, ni] = cs["fMeanGhz"]
            if ni == 0:
                rmsPerShape[si].append(float(np.std(res.vStimEff[mw, li])))
        pCellList.append(float(np.mean(res.iVdd[mw])) * 0.90 * 1e6)

    meanRms = [float(np.mean(r)) for r in rmsPerShape]
    rmsSpreadPct = 100.0 * (max(meanRms) - min(meanRms)) / max(float(np.mean(meanRms)), 1e-9)
    pPerCell = float(np.mean(pCellList))

    rows: List[Dict[str, Any]] = []
    yTr = np.repeat(np.arange(4), nTrPerClass)
    yTe = np.repeat(np.arange(4), nTePerClass)
    for nc in nCellsList:
        ncI = int(nc)
        idxC = np.linspace(0, maxN - 1, ncI, dtype=int)
        xtr = featAll[:, :nTrPerClass, :][:, :, idxC].reshape(-1, ncI)
        xte = featAll[:, nTrPerClass:, :][:, :, idxC].reshape(-1, ncI)
        mu, sd = xtr.mean(axis=0), xtr.std(axis=0) + 1e-6
        preds = _ridgeFitPredict((xtr - mu) / sd, yTr, (xte - mu) / sd, alpha=0.2)
        rows.append({
            "nCells": ncI,
            "nCoreTransistors": int(ncI * 13),
            "testAccOde": 100.0 * float(np.mean(preds == yTe)),
            "nTest": int(len(yTe)),
            "powerUw": float(pPerCell * ncI),
            "energyFjPerSample": float(pPerCell * ncI * 1.0),
        })
    return {
        "shapes": shapes,
        "rmsSpreadPct": rmsSpreadPct,
        "powerDetectorChancePct": 25.0,
        "rungs": rows,
    }


def evalJeffressAoaOde(
    binCounts: Sequence[int] = (3, 5, 7, 9, 11, 15),
    nPerAngle: int = 10,
    jitterPs: float = 0.25,
) -> List[Dict[str, Any]]:
    """Evaluate Family-4 52T Jeffress-STDP spatial AoA scaling ladder over [-60, +60] deg."""
    from larshNeuron.core.circuit import simulateEnsemble
    from larshNeuron.core.primitives import build52tJeffressCircuit, parseJeffressResult

    dt, tStop, vTh1 = 0.25e-12, 2.8e-9, 0.35
    wCal = np.linspace(0.54, 0.86, 9)
    rc = simulateEnsemble(
        [build52tJeffressCircuit(0.68, float(w1), 0.0, vTh1=vTh1) for w1 in wCal],
        tStop=tStop, dt=dt, recordStride=4,
    )
    dtCal = np.array([parseJeffressResult(r, 0.0)["dtArrPs"] for r in rc])
    slopePsV = float(np.polyfit(wCal, dtCal, 1)[0])

    rows: List[Dict[str, Any]] = []
    for nb in binCounts:
        nbI = int(nb)
        aoa = _generateAoaBins(nbI, maxLagPs=6.0, nPerAngle=nPerAngle, jitterPs=jitterPs, seed=314)
        angles = aoa["anglesDeg"]
        lagsNom = aoa["lagsNomPs"]

        w0 = np.full(nbI, 0.68, dtype=np.float64)
        w1 = np.full(nbI, 0.68, dtype=np.float64)
        lrs = np.full(nbI, 0.45 / max(abs(slopePsV), 5.0), dtype=np.float64)
        prev = np.zeros(nbI, dtype=np.float64)
        for ep in range(8):
            rTr = simulateEnsemble(
                [build52tJeffressCircuit(float(w0[k]), float(w1[k]), float(lagsNom[k]), vTh1=vTh1) for k in range(nbI)],
                tStop=tStop, dt=dt, recordStride=4,
            )
            errs = np.array([parseJeffressResult(rTr[k], float(lagsNom[k]))["dtArrPs"] for k in range(nbI)])
            for k in range(nbI):
                if ep > 0 and errs[k] * prev[k] < 0.0:
                    lrs[k] *= 0.55
                dw = float(np.clip(-np.sign(slopePsV) * lrs[k] * errs[k], -0.07, 0.07))
                dw1 = dw * (0.45 if (w1[k] < 0.65 and dw < 0) else 1.40)
                dw0 = (-dw) * (0.45 if (w0[k] < 0.65 and (-dw) < 0) else 1.40)
                w1[k] = float(np.clip(w1[k] + dw1, 0.53, 0.88))
                w0[k] = float(np.clip(w0[k] + dw0, 0.53, 0.88))
            prev = errs.copy()
        maxResDt = float(np.max(np.abs(prev)))

        lagsTe = aoa["lagsPs"]
        yTe = aoa["y"]
        angTe = aoa["anglesSampleDeg"]
        scMat = np.zeros((len(lagsTe), nbI), dtype=np.float64)
        circsAll = [
            build52tJeffressCircuit(float(w0[dj]), float(w1[dj]), float(lg), vTh1=vTh1)
            for lg in lagsTe for dj in range(nbI)
        ]
        for s0 in range(0, len(circsAll), 128):
            rl = simulateEnsemble(
                circsAll[s0:min(s0 + 128, len(circsAll))], tStop=tStop, dt=dt, recordStride=4
            )
            for li, r in enumerate(rl):
                si, dj = divmod(s0 + li, nbI)
                p = parseJeffressResult(r, float(lagsTe[si]))
                mw = r.t >= 0.8e-9
                vRc = getattr(r, "vRc", None)
                vs = float(np.max(vRc[mw, 0])) if (vRc is not None and vRc.size > 0) else p["swBus2V"]
                scMat[si, dj] = vs + 0.05 * p["swBus2V"]
        preds = np.argmax(scMat, axis=1)
        acc = 100.0 * float(np.mean(preds == yTe))
        mae = float(np.mean(np.abs(angles[preds] - angTe)))
        wSm = np.exp((scMat - scMat.max(axis=1, keepdims=True)) * 40.0)
        wSm /= np.sum(wSm, axis=1, keepdims=True)
        angCont = wSm @ angles
        maeCont = float(np.mean(np.abs(angCont - angTe)))
        rows.append({
            "nBins": nbI,
            "binSpacingDeg": float(120.0 / max(nbI - 1, 1)),
            "nCoreTransistors": int(nbI * 52),
            "nTest": int(len(yTe)),
            "binAccOde": acc,
            "maeDegOde": mae,
            "maeInterpDegOde": maeCont,
            "stdpMaxResidDtPs": maxResDt,
            "energyFjPerSample": float(nbI * 75.0 * 2.8),
        })
    return rows


__all__ = [
    "diff26tActOde",
    "divNorm0tNp",
    "evalConvSpecNetOde",
    "evalDuplexDfaOde",
    "evalEqualRmsMorphOde",
    "evalFewShotH1Ode",
    "evalIsingMrfOde",
    "evalJeffressAoaOde",
    "evalOimEpLayerOde",
    "evalPhaseNetOde",
    "evalPredCodeBankOde",
    "evalReservoirVowelsOde",
    "evalSharedPatchFrontendOde",
    "evalSpecNetOde",
    "evalSpectralFfOde",
    "evalVsaAndCfcOde",
    "evalVsaOde",
    "fmActOde",
    "tiledMatvecScaledOde",
]
