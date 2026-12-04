# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Backprop-free and local learning-rule trainers (M3, M4, M6, M7, M8, M9)."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import getDefault16nmCalibration, getMod6Sigma, pickFmCal
from .surrogateTrainer import (
    _countDenseFallback,
    buildValGatedMeta,
    clampD16TilesInplace,
    computeLast10Slope,
    divNorm0tTorch,
    hasTorch,
    injectMod6Noise,
    requireTorch,
    resolveDevice,
    seedEverything,
)

if hasTorch:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .surrogateTrainer import CalibratedFmHopfAct


def sylvesterHadamard(k: int) -> np.ndarray:
    """Return an orthogonal k x k Sylvester-Hadamard matrix in {-1, +1} (k power of 2)."""
    hMat = np.array([[1.0]], dtype=np.float32)
    while hMat.shape[0] < k:
        hMat = np.block([[hMat, hMat], [hMat, -hMat]])
    return hMat


def projectAdler26tSte(
    theta: Any,
    halfSpanRad: float,
) -> Tuple[Any, Any, Any]:
    """Map unconstrained angle onto 26T 4-quadrant phasor ``s * exp(j * phi)`` via STE.

    ``s in {-1, +1}`` selects the 26T differential polarity (0/180 deg) while
    ``phi in [-halfSpanRad, +halfSpanRad]`` stays inside the 1:1 VDD-locked
    Adler injection window.
    """
    requireTorch("projectAdler26tSte")
    tw = torch.atan2(torch.sin(theta), torch.cos(theta))
    flip = tw.abs() > (0.5 * math.pi)
    sgn = torch.where(flip, -torch.ones_like(tw), torch.ones_like(tw))
    phiRaw = torch.where(flip, torch.atan2(torch.sin(tw - math.pi), torch.cos(tw - math.pi)), tw)
    phiC = torch.clamp(phiRaw, -halfSpanRad, halfSpanRad)
    wrHw = sgn * torch.cos(phiC)
    wiHw = sgn * torch.sin(phiC)
    wr = torch.cos(theta) + (wrHw - torch.cos(theta)).detach()
    wi = torch.sin(theta) + (wiHw - torch.sin(theta)).detach()
    return wr, wi, phiC


def trainDuplexDfa(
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
    maxEpochs: int = 160,
    patience: int = 18,
    batchSize: int = 512,
    lr: float = 3.2e-3,
    weightDecay: float = 1e-4,
    seed: int = 42,
    frontendName: str = "dct64",
    frontendExtraT: int = 0,
) -> Dict[str, Any]:
    """Train M3 full-duplex FM/AM Direct Feedback Alignment without backpropagation.

    Uses a 26T differential odd forward activation at ``vdd``, calibrated 0.75 V
    AM backward channel error noise, Nokland zero initialization on the final
    layer, and fixed QR-orthogonal feedback matrices ``bDfa``.
    """
    requireTorch("trainDuplexDfa")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    dimsI = [int(d) for d in dims]
    nLayers = len(dimsI) - 1
    numClasses = dimsI[-1]
    fmCal = pickFmCal(calDict, vdd)
    sigmaFwd = getMod6Sigma(calDict, vdd, diff26t=True)
    amCal = calDict["amBwd0p75"]
    sigmaAm = float(amCal["amNoiseRel"])

    zg = np.asarray(fmCal["zDiffGrid"], dtype=np.float32)
    gd = np.asarray(fmCal["gDiffRaw"], dtype=np.float32) / float(fmCal["gDiffMax"])
    gdDeriv = np.gradient(gd, zg).astype(np.float32)
    z0 = float(zg[0])
    invDz = float((len(zg) - 1) / max(zg[-1] - zg[0], 1e-6))
    yTbl = torch.tensor(gd, dtype=torch.float32, device=dev)
    dyTbl = torch.tensor(gdDeriv, dtype=torch.float32, device=dev)

    def _actAndDeriv(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nM1 = yTbl.shape[0] - 1
        u = (z - z0) * invDz
        idx = torch.clamp(torch.floor(u).long(), 0, nM1 - 1)
        frac = torch.clamp(u - idx.to(z.dtype), 0.0, 1.0)
        actVal = yTbl[idx] + frac * (yTbl[idx + 1] - yTbl[idx])
        dAct = dyTbl[idx] + frac * (dyTbl[idx + 1] - dyTbl[idx])
        return actVal, torch.clamp(dAct, min=0.04)

    rng = np.random.default_rng(seed)
    ws: List[torch.Tensor] = []
    bs: List[torch.Tensor] = []
    bMats: List[torch.Tensor] = []
    for i in range(nLayers):
        di, do = dimsI[i], dimsI[i + 1]
        if i == nLayers - 1:
            wNp = np.zeros((do, di), dtype=np.float32)
        else:
            wNp = rng.normal(0.0, math.sqrt(1.5 / di), size=(do, di)).astype(np.float32)
        ws.append(torch.tensor(wNp, dtype=torch.float32, device=dev))
        bs.append(torch.zeros(do, dtype=torch.float32, device=dev))
        if i < nLayers - 1:
            span = max(do, numClasses)
            rawB = rng.normal(0.0, 1.0, size=(span, span))
            qMat, _ = np.linalg.qr(rawB)
            bMat = (qMat[:do, :numClasses] * math.sqrt(span / float(max(do, 1)))).astype(np.float32)
            bMats.append(torch.tensor(bMat, dtype=torch.float32, device=dev))

    mW = [torch.zeros_like(w) for w in ws]
    vW = [torch.zeros_like(w) for w in ws]
    mB = [torch.zeros_like(b) for b in bs]
    vB = [torch.zeros_like(b) for b in bs]
    beta1, beta2, epsA = 0.9, 0.999, 1e-8
    stepT = 0

    xTrT = torch.tensor(xTr[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe[:, :dimsI[0]], dtype=torch.float32, device=dev)
    nTr = len(yTr)

    @torch.no_grad()
    def _fwd(x: torch.Tensor, noisy: bool = False):
        hs = [x]
        das: List[torch.Tensor] = []
        h = x
        for i in range(nLayers):
            z = h @ ws[i].T + bs[i]
            if noisy:
                z = injectMod6Noise(z, sigmaFwd, True)
            if i < nLayers - 1:
                a, da = _actAndDeriv(z)
                h = a
                hs.append(h)
                das.append(da)
            else:
                hs.append(z)
        return hs, das

    bestVal = -1.0
    bestEp = 0
    bestW = [w.clone() for w in ws]
    bestB = [b.clone() for b in bs]
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    alignCosHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0

    with torch.no_grad():
        while ep < curMax:
            lrEp = lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(ep, curMax) / max(curMax, 1))))
            perm = torch.randperm(nTr, device=dev)
            lossS = 0.0
            nb = 0
            for st in range(0, nTr, batchSize):
                idx = perm[st:st + batchSize]
                xb, yb = xTrT[idx], yTrT[idx]
                bsz = float(len(idx))
                hs, das = _fwd(xb, noisy=True)
                probs = torch.softmax(hs[-1], dim=1)
                lossS += float(
                    -torch.log(probs[torch.arange(len(idx), device=dev), yb].clamp(min=1e-7)).mean().item()
                )
                nb += 1

                err = probs.clone()
                err.sub_(0.05 / float(numClasses))
                err[torch.arange(len(idx), device=dev), yb] -= 0.95
                errRms = torch.sqrt(torch.mean(err * err, dim=1, keepdim=True) + 1e-6)
                errAm = err + torch.randn_like(err) * (sigmaAm * errRms)

                stepT += 1
                bc1 = 1.0 - beta1 ** stepT
                bc2 = 1.0 - beta2 ** stepT
                for i in range(nLayers):
                    if i == nLayers - 1:
                        delta = err
                    else:
                        delta = (errAm @ bMats[i].T) * das[i]
                    gW = (delta.T @ hs[i]) / bsz + weightDecay * ws[i]
                    gB = delta.mean(dim=0)
                    mW[i].mul_(beta1).add_(gW, alpha=1.0 - beta1)
                    vW[i].mul_(beta2).addcmul_(gW, gW, value=1.0 - beta2)
                    mB[i].mul_(beta1).add_(gB, alpha=1.0 - beta1)
                    vB[i].mul_(beta2).addcmul_(gB, gB, value=1.0 - beta2)
                    ws[i].addcdiv_(mW[i] / bc1, torch.sqrt(vW[i] / bc2) + epsA, value=-lrEp)
                    bs[i].addcdiv_(mB[i] / bc1, torch.sqrt(vB[i] / bc2) + epsA, value=-lrEp)
                    clampD16TilesInplace(ws[i], nSigma=3.0)

            trLossHist.append(lossS / max(nb, 1))
            hv, _ = _fwd(xValT, noisy=False)
            va = 100.0 * float((hv[-1].argmax(dim=1) == yValT).float().mean().item())
            valAccHist.append(va)

            if nLayers >= 2:
                wLast = ws[-1].T
                bLast = bMats[-1]
                cosVal = float(
                    (torch.sum(wLast * bLast) / (torch.norm(wLast) * torch.norm(bLast) + 1e-9)).item()
                )
                alignCosHist.append(cosVal)

            ep += 1
            if va > bestVal + 0.02:
                bestVal = va
                bestEp = ep
                bestW = [w.clone() for w in ws]
                bestB = [b.clone() for b in bs]
                noImp = 0
            else:
                noImp += 1
                if noImp >= patience and ep >= min(35, maxEpochs // 2):
                    break
            if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
                curMax += 40
                nExt += 1
                noImp = 0

        ws, bs = bestW, bestB
        hte, _ = _fwd(xTeT, noisy=False)
        hv, _ = _fwd(xValT, noisy=False)
        logitsTeNp = hte[-1].cpu().numpy().astype(np.float32)
        logitsValNp = hv[-1].cpu().numpy().astype(np.float32)
        hidSat = (
            float(np.mean([float((h.abs() > 0.95).float().mean().item()) for h in hte[1:-1]]))
            if nLayers >= 2
            else 0.0
        )

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    tc = _countDenseFallback(dimsI, diff26t=True)
    tc["nCoreTransistorsClassifier"] = tc["nCoreTransistors"]
    tc["nCoreTransistors"] = tc["nCoreTransistors"] + int(frontendExtraT)
    wExp: Dict[str, np.ndarray] = {"dims": np.asarray(dimsI, dtype=np.int64)}
    for i in range(nLayers):
        wExp[f"W{i + 1}"] = ws[i].cpu().numpy().astype(np.float64)
        wExp[f"b{i + 1}"] = bs[i].cpu().numpy().astype(np.float64)
    for i, bm in enumerate(bMats):
        wExp[f"bDfa{i + 1}"] = bm.cpu().numpy().astype(np.float64)
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    estEnergyFj = tc["nD16Tiles"] * float(calDict["mod60p7526tTw050"]["energyFjPerD16Tile"])
    r2Am = amCal.get("linearR2")
    return {
        "dims": dimsI,
        "frontend": frontendName,
        "vdd": float(vdd),
        "diff26t": True,
        "activation": "26tDiffOdd",
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": wExp,
        "health": {
            "dfaAlignCosFinal": float(alignCosHist[-1]) if alignCosHist else 0.0,
            "dfaAlignCosMax": float(max(alignCosHist)) if alignCosHist else 0.0,
            "amBwdR20p75V": float(r2Am) if r2Am is not None else None,
            "diffSatFrac": hidSat,
        },
        "estEnergyFj": float(estEnergyFj),
        **tc,
        **meta,
    }


def trainWalshMgd(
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
    kProbes: int = 32,
    deltaPert: float = 0.015,
    maxEpochs: int = 100,
    patience: int = 14,
    batchSize: int = 512,
    lr: float = 0.012,
    weightDecay: float = 2e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train M4 via centered +/-delta orthogonal Walsh-Hadamard FDM-MGD (zero backprop)."""
    requireTorch("trainWalshMgd")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    dimsI = [int(d) for d in dims]
    nLayers = len(dimsI) - 1
    if nLayers not in (1, 2):
        raise ValueError(f"trainWalshMgd supports 1 or 2 layers, got dims={dimsI}")
    fmCal = pickFmCal(calDict, vdd)
    sigmaFwd = getMod6Sigma(calDict, vdd, diff26t=True)
    act = CalibratedFmHopfAct(fmCal, device=dev)

    rng = np.random.default_rng(seed)
    shapes: List[Tuple[int, ...]] = []
    initChunks: List[np.ndarray] = []
    for i in range(nLayers):
        di, do = dimsI[i], dimsI[i + 1]
        shapes.append((do, di))
        initChunks.append(rng.normal(0.0, math.sqrt(1.6 / di), size=(do, di)).astype(np.float32).ravel())
        shapes.append((do,))
        initChunks.append(np.zeros(do, dtype=np.float32))
    theta = torch.tensor(np.concatenate(initChunks), dtype=torch.float32, device=dev)
    nParams = int(theta.numel())

    kp = 1
    while kp < kProbes:
        kp *= 2
    hMat = torch.tensor(sylvesterHadamard(kp), dtype=torch.float32, device=dev)
    nRep = (nParams + kp - 1) // kp

    slices: List[Tuple[int, int, Tuple[int, ...]]] = []
    pos = 0
    for sh in shapes:
        sz = int(np.prod(sh))
        slices.append((pos, pos + sz, sh))
        pos += sz

    def _unpackSingle(th: torch.Tensor) -> List[torch.Tensor]:
        return [th[a:b].view(sh) for a, b, sh in slices]

    @torch.no_grad()
    def _lossBatchedProbes(thBatch: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        pCnt = thBatch.shape[0]
        bsz = xb.shape[0]
        if nLayers == 1:
            a0, b0, (do, di) = slices[0]
            a1, b1, _ = slices[1]
            w1 = thBatch[:, a0:b0].view(pCnt, do, di)
            bv1 = thBatch[:, a1:b1].view(pCnt, 1, do)
            logits = torch.einsum("bd,pod->pbo", xb, w1) + bv1
        else:
            a0, b0, (h1, di) = slices[0]
            a1, b1, _ = slices[1]
            a2, b2, (do, _) = slices[2]
            a3, b3, _ = slices[3]
            w1 = thBatch[:, a0:b0].view(pCnt, h1, di)
            bv1 = thBatch[:, a1:b1].view(pCnt, 1, h1)
            w2 = thBatch[:, a2:b2].view(pCnt, do, h1)
            bv2 = thBatch[:, a3:b3].view(pCnt, 1, do)
            z1 = torch.einsum("bd,phd->pbh", xb, w1) + bv1
            if sigmaFwd > 0:
                rms1 = torch.sqrt(torch.mean(z1 * z1, dim=2, keepdim=True) + 1e-6)
                z1 = z1 + torch.randn_like(z1) * (sigmaFwd * rms1)
            aH = act(z1)
            logits = torch.einsum("pbh,poh->pbo", aH, w2) + bv2
        if sigmaFwd > 0:
            rmsL = torch.sqrt(torch.mean(logits * logits, dim=2, keepdim=True) + 1e-6)
            logits = logits + torch.randn_like(logits) * (sigmaFwd * rmsL)
        logP = F.log_softmax(logits, dim=2)
        yExp = yb.view(1, bsz, 1).expand(pCnt, bsz, 1)
        return -logP.gather(2, yExp).squeeze(2).mean(dim=1)

    @torch.no_grad()
    def _evalLogits(th: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        ps = _unpackSingle(th)
        if nLayers == 1:
            return x @ ps[0].T + ps[1], 1.0
        aH = act(x @ ps[0].T + ps[1])
        af = float((aH > 0.05).float().mean().item())
        return aH @ ps[2].T + ps[3], af

    xTrT = torch.tensor(xTr[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe[:, :dimsI[0]], dtype=torch.float32, device=dev)
    nTr = len(yTr)

    # Bound parallel probe count so memory stays well inside 8 GB GPUs
    probeSub = min(kp, 16 if nParams > 2000 else 32)
    mAdam = torch.zeros_like(theta)
    vAdam = torch.zeros_like(theta)
    stepT = 0

    bestVal = -1.0
    bestEp = 0
    bestTh = theta.clone()
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0
    stepsPerEp = max(20, min(60, nTr // batchSize))

    with torch.no_grad():
        while ep < curMax:
            lrEp = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(ep, curMax) / max(curMax, 1))))
            dEp = deltaPert * (0.4 + 0.6 * (1.0 - min(ep, curMax) / max(curMax, 1)))
            lossS = 0.0
            for _ in range(stepsPerEp):
                idx = torch.randint(0, nTr, (batchSize,), device=dev)
                xb, yb = xTrT[idx], yTrT[idx]
                signs = torch.randint(0, 2, (nParams,), device=dev, dtype=torch.float32) * 2.0 - 1.0
                permCols = torch.randperm(kp, device=dev)
                hPerm = hMat[:, permCols].repeat(1, nRep)[:, :nParams]
                uMat = hPerm * signs.unsqueeze(0)

                diffs = torch.empty(kp, dtype=torch.float32, device=dev)
                lAcc = 0.0
                for p0 in range(0, kp, probeSub):
                    p1 = min(kp, p0 + probeSub)
                    up = uMat[p0:p1]
                    lpVal = _lossBatchedProbes(theta.unsqueeze(0) + dEp * up, xb, yb)
                    lmVal = _lossBatchedProbes(theta.unsqueeze(0) - dEp * up, xb, yb)
                    diffs[p0:p1] = (lpVal - lmVal) / (2.0 * dEp)
                    lAcc += float(0.5 * (lpVal.sum() + lmVal.sum()).item())
                lossS += lAcc / float(kp)

                gHat = (diffs.unsqueeze(1) * uMat).mean(dim=0) + weightDecay * theta
                gNorm = float(torch.norm(gHat).item())
                if gNorm > 15.0:
                    gHat.mul_(15.0 / gNorm)
                stepT += 1
                mAdam.mul_(0.9).add_(gHat, alpha=0.1)
                vAdam.mul_(0.999).addcmul_(gHat, gHat, value=0.001)
                mHat = mAdam / (1.0 - 0.9 ** stepT)
                vHat = vAdam / (1.0 - 0.999 ** stepT)
                theta.addcdiv_(mHat, torch.sqrt(vHat) + 1e-8, value=-lrEp)
                for ki in range(0, len(slices), 2):
                    a, b, sh = slices[ki]
                    clampD16TilesInplace(theta[a:b].view(sh), nSigma=3.0)

            trLossHist.append(lossS / float(stepsPerEp))
            lv, _ = _evalLogits(theta, xValT)
            va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
            valAccHist.append(va)
            ep += 1
            if va > bestVal + 0.02:
                bestVal = va
                bestEp = ep
                bestTh = theta.clone()
                noImp = 0
            else:
                noImp += 1
                if noImp >= patience and ep >= 30:
                    break
            if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
                curMax += 35
                nExt += 1
                noImp = 0

        lte, af = _evalLogits(bestTh, xTeT)
        lv, _ = _evalLogits(bestTh, xValT)
        logitsTeNp = lte.cpu().numpy().astype(np.float32)
        logitsValNp = lv.cpu().numpy().astype(np.float32)

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    tc = _countDenseFallback(dimsI, diff26t=True)
    ps = _unpackSingle(bestTh)
    wExp: Dict[str, np.ndarray] = {"dims": np.asarray(dimsI, dtype=np.int64)}
    for i in range(nLayers):
        wExp[f"W{i + 1}"] = ps[2 * i].cpu().numpy().astype(np.float64)
        wExp[f"b{i + 1}"] = ps[2 * i + 1].cpu().numpy().astype(np.float64)
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    estEnergyFj = tc["nD16Tiles"] * float(calDict["mod60p7526tTw050"]["energyFjPerD16Tile"])
    return {
        "dims": dimsI,
        "vdd": float(vdd),
        "diff26t": True,
        "kWalshProbes": int(kp),
        "nParams": int(nParams),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": wExp,
        "health": {"fmActiveFrac": af, "orthogonalWalshHadamard": True},
        "estEnergyFj": float(estEnergyFj),
        **tc,
        **meta,
    }


def trainSpectralFf(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xVal: np.ndarray,
    yVal: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    hiddenDims: Sequence[int],
    numClasses: int = 10,
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    vdd: float = 0.75,
    maxEpochs: int = 120,
    patience: int = 15,
    batchSize: int = 512,
    lr: float = 5e-3,
    seed: int = 42,
    frontendName: str = "dct64",
    frontendExtraT: int = 0,
) -> Dict[str, Any]:
    """Train M6 stacked local Forward-Forward layers using 3f0/squared goodness.

    Inter-layer activations are detached so no gradients cross layer boundaries.
    Uses 0-T DivNorm between layers, SymBa symmetric margin loss, and mixed
    hard-negative / random-negative label overlays. Returns both C-pass summed
    goodness accuracy and 1-pass neutral-label readout accuracy.
    """
    requireTorch("trainSpectralFf")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    hDims = [int(h) for h in hiddenDims]
    dIn = int(xTr.shape[1])
    nLayers = len(hDims)
    fmCal = pickFmCal(calDict, vdd)
    sigmaFwd = getMod6Sigma(calDict, vdd, diff26t=True)
    act = CalibratedFmHopfAct(fmCal, device=dev)
    lblScale = 0.85

    def _overlay(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(y, num_classes=numClasses).to(x.dtype) * lblScale
        return torch.cat([x, oh], dim=1)

    xTrT = torch.tensor(xTr, dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal, dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe, dtype=torch.float32, device=dev)
    nTr = len(yTr)

    inDims = [dIn + numClasses] + hDims[:-1]
    layers = nn.ModuleList([nn.Linear(inDims[i], hDims[i], bias=True) for i in range(nLayers)]).to(dev)
    for lin in layers:
        nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        nn.init.zeros_(lin.bias)

    opts = [torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=1e-4) for lin in layers]
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=maxEpochs, eta_min=lr * 0.02) for o in opts]
    alphaSymba = 6.0

    @torch.no_grad()
    def _evalCpass(x: torch.Tensor) -> torch.Tensor:
        nSamp = x.shape[0]
        scores = torch.zeros(nSamp, numClasses, dtype=torch.float32, device=dev)
        for cls in range(numClasses):
            yc = torch.full((nSamp,), cls, dtype=torch.long, device=dev)
            h = divNorm0tTorch(_overlay(x, yc), targetRms=0.55)
            gTot = torch.zeros(nSamp, dtype=torch.float32, device=dev)
            for li, lin in enumerate(layers):
                a = act(lin(h))
                gTot = gTot + torch.mean(a * a, dim=1)
                if li < nLayers - 1:
                    h = divNorm0tTorch(a, targetRms=0.55)
            scores[:, cls] = gTot
        return scores

    bestVal = -1.0
    bestEp = 0
    bestStates = [copy.deepcopy(lin.state_dict()) for lin in layers]
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    gapLast = 0.0
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0

    while ep < curMax:
        perm = torch.randperm(nTr, device=dev)
        lossS = 0.0
        gapS = 0.0
        nb = 0
        for st in range(0, nTr, batchSize):
            idx = perm[st:st + batchSize]
            xb, yb = xTrT[idx], yTrT[idx]
            bsz = len(idx)

            with torch.no_grad():
                rndOff = torch.randint(1, numClasses, (bsz,), device=dev)
                yRnd = (yb + rndOff) % numClasses
                if ep >= 2:
                    sc = _evalCpass(xb)
                    sc[torch.arange(bsz, device=dev), yb] = -1e9
                    yHard = sc.argmax(dim=1)
                    useHard = torch.rand(bsz, device=dev) < 0.55
                    yNeg = torch.where(useHard, yHard, yRnd)
                else:
                    yNeg = yRnd

            hp = divNorm0tTorch(_overlay(xb, yb), targetRms=0.55)
            hn = divNorm0tTorch(_overlay(xb, yNeg), targetRms=0.55)
            lEpB = 0.0
            gEpB = 0.0
            for li, (lin, opt) in enumerate(zip(layers, opts)):
                opt.zero_grad(set_to_none=True)
                hpIn = hp.detach()
                hnIn = hn.detach()
                ap = act(injectMod6Noise(lin(hpIn), sigmaFwd, True))
                an = act(injectMod6Noise(lin(hnIn), sigmaFwd, True))
                gp = torch.mean(ap * ap, dim=1)
                gn = torch.mean(an * an, dim=1)
                lossL = F.softplus(-alphaSymba * (gp - gn)).mean() + 0.05 * ((gp + gn - 0.55) ** 2).mean()
                lossL.backward()
                opt.step()
                clampD16TilesInplace(lin.weight, nSigma=3.0)
                lEpB += float(lossL.item())
                gEpB += float((gp - gn).mean().item())
                if li < nLayers - 1:
                    hp = divNorm0tTorch(ap.detach(), targetRms=0.55)
                    hn = divNorm0tTorch(an.detach(), targetRms=0.55)
            lossS += lEpB / float(nLayers)
            gapS += gEpB / float(nLayers)
            nb += 1

        for sc in scheds:
            sc.step()
        trLossHist.append(lossS / max(nb, 1))
        gapLast = gapS / max(nb, 1)

        lv = _evalCpass(xValT)
        va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
        valAccHist.append(va)
        ep += 1
        if va > bestVal + 0.02:
            bestVal = va
            bestEp = ep
            bestStates = [copy.deepcopy(lin.state_dict()) for lin in layers]
            noImp = 0
        else:
            noImp += 1
            if noImp >= patience and ep >= 28:
                break
        if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
            curMax += 35
            nExt += 1
            for o in opts:
                for pg in o.param_groups:
                    pg["lr"] = max(pg["lr"], lr * 0.12)
            scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=35, eta_min=lr * 0.01) for o in opts]
            noImp = 0

    for lin, st in zip(layers, bestStates):
        lin.load_state_dict(st)

    logitsTeNp = _evalCpass(xTeT).cpu().numpy().astype(np.float32)
    logitsValNp = _evalCpass(xValT).cpu().numpy().astype(np.float32)
    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))

    @torch.no_grad()
    def _neutralFeats(x: torch.Tensor) -> torch.Tensor:
        nSamp = x.shape[0]
        neu = torch.full((nSamp, numClasses), lblScale / float(numClasses), dtype=torch.float32, device=dev)
        h = divNorm0tTorch(torch.cat([x, neu], dim=1), targetRms=0.55)
        feats = []
        for li, lin in enumerate(layers):
            a = act(lin(h))
            feats.append(a)
            if li < nLayers - 1:
                h = divNorm0tTorch(a, targetRms=0.55)
        return torch.cat(feats, dim=1)

    fTr = _neutralFeats(xTrT)
    fVal = _neutralFeats(xValT)
    fTe = _neutralFeats(xTeT)
    readout = nn.Linear(fTr.shape[1], numClasses, bias=True).to(dev)
    optR = torch.optim.AdamW(readout.parameters(), lr=8e-3, weight_decay=2e-4)
    bestRVal = -1.0
    bestRState = copy.deepcopy(readout.state_dict())
    for _ in range(35):
        perm = torch.randperm(nTr, device=dev)
        for st in range(0, nTr, 512):
            idx = perm[st:st + 512]
            optR.zero_grad(set_to_none=True)
            F.cross_entropy(readout(fTr[idx]), yTrT[idx]).backward()
            optR.step()
        with torch.no_grad():
            vr = 100.0 * float((readout(fVal).argmax(dim=1) == yValT).float().mean().item())
            if vr > bestRVal:
                bestRVal = vr
                bestRState = copy.deepcopy(readout.state_dict())
    readout.load_state_dict(bestRState)
    with torch.no_grad():
        te1passLg = readout(fTe).cpu().numpy().astype(np.float32)
    teAcc1pass = 100.0 * float(np.mean(te1passLg.argmax(axis=1) == yTe))

    fullDims = [dIn + numClasses] + hDims
    tc = _countDenseFallback(fullDims, diff26t=True)
    tc["nCoreTransistorsFf"] = tc["nCoreTransistors"]
    tc["nCoreTransistors"] = tc["nCoreTransistors"] + int(frontendExtraT)
    wExp: Dict[str, np.ndarray] = {
        "inDims": np.asarray(inDims, dtype=np.int64),
        "hDims": np.asarray(hDims, dtype=np.int64),
        "lblScale": np.asarray([lblScale], dtype=np.float64),
        "wReadout1pass": readout.weight.detach().cpu().numpy().astype(np.float64),
        "bReadout1pass": readout.bias.detach().cpu().numpy().astype(np.float64),
    }
    for i, lin in enumerate(layers):
        wExp[f"W{i + 1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
        wExp[f"b{i + 1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    e1Sweep = tc["nD16Tiles"] * float(calDict["mod60p7526tTw050"]["energyFjPerD16Tile"])
    return {
        "hiddenDims": hDims,
        "depthFf": nLayers,
        "frontend": frontendName,
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "valAcc1pass": float(bestRVal),
        "testAcc1pass": teAcc1pass,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "logitsTe1pass": te1passLg,
        "weights": wExp,
        "health": {"ffGoodnessGap": float(gapLast), "nLayers": nLayers},
        "estEnergyFj": float(e1Sweep * numClasses),
        "estEnergyFj1pass": float(e1Sweep),
        **tc,
        **meta,
    }


def trainPhaseNet(
    fTr: np.ndarray,
    yTr: np.ndarray,
    fVal: np.ndarray,
    yVal: np.ndarray,
    fTe: np.ndarray,
    yTe: np.ndarray,
    complexDims: Sequence[int],
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    maxEpochs: int = 100,
    patience: int = 14,
    batchSize: int = 256,
    lr: float = 0.015,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train M7 Adler PhaseProp complex polar network (1..3 complex layers)."""
    requireTorch("trainPhaseNet")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    cdims = [int(d) for d in complexDims]
    kIn = cdims[0]
    nLayers = len(cdims) - 1
    pp = calDict["phaseProp"]
    wGrid = np.asarray(pp["wGrid"], dtype=np.float64)
    phiGrid = np.asarray(pp["phiRad"], dtype=np.float64)
    # Trim outermost edge sample on each side to stay inside the 1:1 lock band
    if len(wGrid) >= 6:
        wGrid = wGrid[1:-1]
        phiGrid = phiGrid[1:-1]
    halfSpan = float(0.92 * min(abs(phiGrid.min()), abs(phiGrid.max())))
    halfSpan = min(max(halfSpan, math.radians(55.0)), math.radians(89.0))

    xrTr = torch.tensor(fTr[:, :kIn].real, dtype=torch.float32, device=dev)
    xiTr = torch.tensor(fTr[:, :kIn].imag, dtype=torch.float32, device=dev)
    xrVa = torch.tensor(fVal[:, :kIn].real, dtype=torch.float32, device=dev)
    xiVa = torch.tensor(fVal[:, :kIn].imag, dtype=torch.float32, device=dev)
    xrTe = torch.tensor(fTe[:, :kIn].real, dtype=torch.float32, device=dev)
    xiTe = torch.tensor(fTe[:, :kIn].imag, dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)

    thetas = nn.ParameterList([
        nn.Parameter((torch.rand(cdims[i + 1], cdims[i], device=dev) * 2.0 - 1.0) * math.pi)
        for i in range(nLayers)
    ])
    amps = nn.ParameterList([
        nn.Parameter(torch.full((cdims[i + 1], cdims[i]), 1.0 / math.sqrt(cdims[i]), device=dev))
        for i in range(nLayers)
    ])
    br = nn.ParameterList([nn.Parameter(torch.zeros(cdims[i + 1], device=dev)) for i in range(nLayers)])
    bi = nn.ParameterList([nn.Parameter(torch.zeros(cdims[i + 1], device=dev)) for i in range(nLayers)])
    logTemp = nn.Parameter(torch.tensor(1.2, device=dev))

    params = list(thetas) + list(amps) + list(br) + list(bi) + [logTemp]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=maxEpochs, eta_min=lr * 0.02)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    def _fwd(xr: torch.Tensor, xi: torch.Tensor, noisy: bool = False) -> torch.Tensor:
        hr, hi = xr, xi
        for i in range(nLayers):
            wr, wi, _ = projectAdler26tSte(thetas[i], halfSpan)
            g = torch.clamp(amps[i].abs(), 0.0, 2.0 / math.sqrt(cdims[i]) * 2.5)
            wrg, wig = wr * g, wi * g
            zr = hr @ wrg.T - hi @ wig.T + br[i]
            zi = hr @ wig.T + hi @ wrg.T + bi[i]
            if noisy:
                zr = zr + torch.randn_like(zr) * 0.015
                zi = zi + torch.randn_like(zi) * 0.015
            if i < nLayers - 1:
                mag = torch.sqrt(zr * zr + zi * zi + 0.08)
                gate = 0.5 * (1.0 + zr / mag)
                scale = (1.0 / (mag + 0.45)) * (0.35 + 0.65 * gate)
                hr, hi = zr * scale, zi * scale
            else:
                hr, hi = zr, zi
        temp = torch.exp(logTemp.clamp(-1.0, 3.0))
        return temp * hr

    bestVal = -1.0
    bestEp = 0
    bestSnap = [p.detach().clone() for p in params]
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0
    nTr = len(yTr)

    while ep < curMax:
        perm = torch.randperm(nTr, device=dev)
        lossSum = 0.0
        nb = 0
        for st in range(0, nTr, batchSize):
            idx = perm[st:st + batchSize]
            opt.zero_grad(set_to_none=True)
            loss = crit(_fwd(xrTr[idx], xiTr[idx], noisy=True), yTrT[idx])
            loss.backward()
            opt.step()
            lossSum += float(loss.item())
            nb += 1
        sched.step()
        trLossHist.append(lossSum / max(nb, 1))
        with torch.no_grad():
            lv = _fwd(xrVa, xiVa, noisy=False)
            va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
        valAccHist.append(va)
        ep += 1
        if va > bestVal + 0.02:
            bestVal = va
            bestEp = ep
            bestSnap = [p.detach().clone() for p in params]
            noImp = 0
        else:
            noImp += 1
            if noImp >= patience and ep >= 28:
                break
        if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
            curMax += 35
            nExt += 1
            for pg in opt.param_groups:
                pg["lr"] = max(pg["lr"], lr * 0.12)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=lr * 0.01)
            noImp = 0

    with torch.no_grad():
        for p, s in zip(params, bestSnap):
            p.copy_(s)
        logitsTeNp = _fwd(xrTe, xiTe, noisy=False).cpu().numpy().astype(np.float32)
        logitsValNp = _fwd(xrVa, xiVa, noisy=False).cpu().numpy().astype(np.float32)

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))

    ordP = np.argsort(phiGrid)
    phiSorted = phiGrid[ordP]
    wSorted = wGrid[ordP]
    wExp: Dict[str, np.ndarray] = {
        "cdims": np.asarray(cdims, dtype=np.int64),
        "temp": np.asarray([float(torch.exp(logTemp.clamp(-1.0, 3.0)).item())], dtype=np.float64),
        "halfSpanRad": np.asarray([halfSpan], dtype=np.float64),
    }
    n26tCells = 0
    for i in range(nLayers):
        thNp = thetas[i].detach().cpu().numpy().astype(np.float64)
        tw = np.arctan2(np.sin(thNp), np.cos(thNp))
        flip = np.abs(tw) > (0.5 * math.pi)
        sgnNp = np.where(flip, -1.0, 1.0)
        phiRaw = np.where(flip, np.arctan2(np.sin(tw - math.pi), np.cos(tw - math.pi)), tw)
        phiC = np.clip(phiRaw, -halfSpan, halfSpan)
        vDramNp = np.interp(phiC, phiSorted, wSorted)
        gNp = np.clip(
            np.abs(amps[i].detach().cpu().numpy().astype(np.float64)),
            0.0,
            2.0 / math.sqrt(cdims[i]) * 2.5,
        )
        wExp[f"sgn{i + 1}"] = sgnNp
        wExp[f"phi{i + 1}"] = phiC
        wExp[f"vdram{i + 1}"] = vDramNp
        wExp[f"amp{i + 1}"] = gNp
        wExp[f"br{i + 1}"] = br[i].detach().cpu().numpy().astype(np.float64)
        wExp[f"bi{i + 1}"] = bi[i].detach().cpu().numpy().astype(np.float64)
        n26tCells += cdims[i] * cdims[i + 1]

    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    return {
        "complexDims": cdims,
        "depthComplex": nLayers,
        "n26tPhaseCells": int(n26tCells),
        "nCoreTransistors": int(n26tCells * 26),
        "effectiveSpanDeg": float(2.0 * math.degrees(2.0 * halfSpan)),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": wExp,
        "health": {
            "adlerSingleSpanDeg": float(pp["spanDeg"]),
            "quadrant4CoveragePct": min(100.0, 100.0 * 4.0 * halfSpan / (2.0 * math.pi)),
            "polarityNegFrac": float(np.mean(wExp["sgn1"] < 0)),
        },
        "estEnergyFj": float(n26tCells * 2 * 18.0 * 3.2),
        **meta,
    }


def trainVsaOnlineHd(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xVal: np.ndarray,
    yVal: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    dimD: int,
    numClasses: int = 10,
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    rffGamma: float = 1.6,
    nRetrainPasses: int = 8,
    seed: int = 42,
    frontendName: str = "dct64",
    frontendExtraT: int = 0,
) -> Dict[str, Any]:
    """Train M8 via bipolar Random Fourier Features and OnlineHD prototype bundling."""
    requireTorch("trainVsaOnlineHd")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    dIn = int(xTr.shape[1])
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, rffGamma / math.sqrt(max(dIn, 1)), size=(dimD, dIn)).astype(np.float32)
    bRff = rng.uniform(0.0, 2.0 * math.pi, size=(dimD,)).astype(np.float32)

    omT = torch.tensor(omega, dtype=torch.float32, device=dev)
    brT = torch.tensor(bRff, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _encodeBipolar(xArr: np.ndarray) -> torch.Tensor:
        out = torch.empty((len(xArr), dimD), dtype=torch.float32, device=dev)
        for s in range(0, len(xArr), 4096):
            xb = torch.tensor(xArr[s:s + 4096], dtype=torch.float32, device=dev)
            z = torch.cos(xb @ omT.T + brT)
            out[s:s + 4096] = torch.where(z >= 0.0, 1.0, -1.0)
        return out

    hTr = _encodeBipolar(xTr)
    hVal = _encodeBipolar(xVal)
    hTe = _encodeBipolar(xTe)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)

    with torch.no_grad():
        protos = torch.zeros(numClasses, dimD, dtype=torch.float32, device=dev)
        for cls in range(numClasses):
            mask = yTrT == cls
            if mask.any():
                protos[cls] = hTr[mask].sum(dim=0)

        def _cosLogits(hMat: torch.Tensor, pMat: torch.Tensor) -> torch.Tensor:
            pNorm = pMat / (torch.norm(pMat, dim=1, keepdim=True) + 1e-8)
            return (hMat @ pNorm.T) / math.sqrt(float(dimD))

        val1pass = 100.0 * float((_cosLogits(hVal, protos).argmax(dim=1) == yValT).float().mean().item())
        te1pass = 100.0 * float((_cosLogits(hTe, protos).argmax(dim=1).cpu().numpy() == yTe).mean())

        bestVal = val1pass
        bestEp = 1
        bestProtos = protos.clone()
        valHist = [val1pass]

        for ep in range(1, nRetrainPasses + 1):
            lrHd = 0.08 * (0.78 ** (ep - 1)) * float(len(yTr)) / 5000.0
            perm = torch.randperm(len(yTr), device=dev)
            for s in range(0, len(yTr), 512):
                idx = perm[s:s + 512]
                hb, yb = hTr[idx], yTrT[idx]
                pNorm = protos / (torch.norm(protos, dim=1, keepdim=True) + 1e-8)
                sims = (hb @ pNorm.T) / math.sqrt(float(dimD))
                pred = sims.argmax(dim=1)
                wrong = pred != yb
                if wrong.any():
                    hw = hb[wrong]
                    yt = yb[wrong]
                    yp = pred[wrong]
                    wt = (1.0 - sims[wrong, yt]).clamp(0.1, 2.0).unsqueeze(1) * lrHd
                    wp = (1.0 + sims[wrong, yp]).clamp(0.1, 2.0).unsqueeze(1) * lrHd
                    protos.index_add_(0, yt, hw * wt)
                    protos.index_add_(0, yp, -hw * wp)
            va = 100.0 * float((_cosLogits(hVal, protos).argmax(dim=1) == yValT).float().mean().item())
            valHist.append(va)
            if va > bestVal + 0.01:
                bestVal = va
                bestEp = ep + 1
                bestProtos = protos.clone()

        cNorm = bestProtos / (torch.norm(bestProtos, dim=1, keepdim=True) + 1e-8)
        logitsTeNp = _cosLogits(hTe, cNorm).cpu().numpy().astype(np.float32)
        logitsValNp = _cosLogits(hVal, cNorm).cpu().numpy().astype(np.float32)

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    nTiles = ((dimD + 15) // 16) * numClasses
    nCoreT = nTiles * 13 + int(frontendExtraT)
    eFj = nTiles * float(calDict["mod60p7513tTw075"]["energyFjPerD16Tile"])
    return {
        "dimD": int(dimD),
        "frontend": frontendName,
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "valAcc1pass": float(val1pass),
        "testAcc1pass": float(te1pass),
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "nD16Tiles": int(nTiles),
        "nCoreTransistors": int(nCoreT),
        "estEnergyFj": float(eFj),
        "weights": {
            "omega": omega.astype(np.float64),
            "bRff": bRff.astype(np.float64),
            "cProto": cNorm.cpu().numpy().astype(np.float64),
        },
        "health": {
            "rffBalanceMean": float(hVal.mean().item()),
            "onlineHdGainPp": float(teAcc - te1pass),
        },
        "bestValAcc": float(bestVal),
        "bestEpoch": int(bestEp),
        "epochsRun": int(len(valHist)),
        "autoExtended": False,
        "last10SlopePp": computeLast10Slope(valHist),
        "undertrainedFlag": False,
        "trainLossHist": np.zeros(len(valHist), dtype=np.float32),
        "valAccHist": np.asarray(valHist, dtype=np.float32),
        "wallS": round(time.perf_counter() - t0, 2),
    }


def trainReward3f(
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
    maxEpochs: int = 100,
    patience: int = 15,
    batchSize: int = 512,
    lr: float = 4.5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train M9 using global scalar reward-modulated 3-factor eligibility (zero backprop)."""
    requireTorch("trainReward3f")
    t0 = time.perf_counter()
    seedEverything(seed)
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    dimsI = [int(d) for d in dims]
    nLayers = len(dimsI) - 1
    if nLayers not in (1, 2):
        raise ValueError(f"trainReward3f supports 1 or 2 layers, got dims={dimsI}")
    fmCal = pickFmCal(calDict, vdd)
    act = CalibratedFmHopfAct(fmCal, device=dev)

    rng = np.random.default_rng(seed)
    ws = [
        torch.tensor(
            rng.normal(0.0, math.sqrt(1.2 / dimsI[i]), (dimsI[i + 1], dimsI[i])).astype(np.float32),
            device=dev,
        )
        for i in range(nLayers)
    ]
    bs = [torch.zeros(dimsI[i + 1], dtype=torch.float32, device=dev) for i in range(nLayers)]
    mW = [torch.zeros_like(w) for w in ws]
    vW = [torch.zeros_like(w) for w in ws]
    mB = [torch.zeros_like(b) for b in bs]
    vB = [torch.zeros_like(b) for b in bs]
    stepT = 0
    bEma = 0.10

    xTrT = torch.tensor(xTr[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    xValT = torch.tensor(xVal[:, :dimsI[0]], dtype=torch.float32, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)
    xTeT = torch.tensor(xTe[:, :dimsI[0]], dtype=torch.float32, device=dev)
    nTr = len(yTr)

    @torch.no_grad()
    def _eval(x: torch.Tensor) -> torch.Tensor:
        if nLayers == 1:
            return x @ ws[0].T + bs[0]
        h = act(x @ ws[0].T + bs[0])
        return h @ ws[1].T + bs[1]

    bestVal = -1.0
    bestEp = 0
    bestW = [w.clone() for w in ws]
    bestB = [b.clone() for b in bs]
    noImp = 0
    rewHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0
    sigNode = 0.14

    with torch.no_grad():
        while ep < curMax:
            lrEp = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(ep, curMax) / max(curMax, 1))))
            perm = torch.randperm(nTr, device=dev)
            rSum = 0.0
            nb = 0
            for st in range(0, nTr, batchSize):
                idx = perm[st:st + batchSize]
                xb, yb = xTrT[idx], yTrT[idx]
                bsz = len(idx)
                if nLayers == 1:
                    hIn = xb
                    xiH = None
                    logits = xb @ ws[0].T + bs[0]
                else:
                    z1 = xb @ ws[0].T + bs[0]
                    xiH = torch.randn_like(z1) * sigNode
                    hIn = act(z1 + xiH)
                    logits = hIn @ ws[1].T + bs[1]

                probs = torch.softmax(logits, dim=1)
                actS = torch.multinomial(probs, num_samples=1).squeeze(1)
                rew = (actS == yb).float()
                rMean = float(rew.mean().item())
                bEma = 0.96 * bEma + 0.04 * rMean
                adv = rew - bEma
                rSum += rMean
                nb += 1

                ohA = F.one_hot(actS, num_classes=dimsI[-1]).float()
                eligO = (ohA - probs) * adv.unsqueeze(1)
                gWO = -(eligO.T @ hIn) / float(bsz) + 2e-4 * ws[-1]
                gBO = -eligO.mean(dim=0)

                stepT += 1
                bc1 = 1.0 - 0.9 ** stepT
                bc2 = 1.0 - 0.999 ** stepT
                mW[-1].mul_(0.9).add_(gWO, alpha=0.1)
                vW[-1].mul_(0.999).addcmul_(gWO, gWO, value=0.001)
                mB[-1].mul_(0.9).add_(gBO, alpha=0.1)
                vB[-1].mul_(0.999).addcmul_(gBO, gBO, value=0.001)
                ws[-1].addcdiv_(mW[-1] / bc1, torch.sqrt(vW[-1] / bc2) + 1e-8, value=-lrEp)
                bs[-1].addcdiv_(mB[-1] / bc1, torch.sqrt(vB[-1] / bc2) + 1e-8, value=-lrEp)
                clampD16TilesInplace(ws[-1], nSigma=3.0)

                if nLayers == 2 and xiH is not None:
                    eligH = (xiH / (sigNode * sigNode)) * adv.unsqueeze(1)
                    gWH = -(eligH.T @ xb) / float(bsz) + 2e-4 * ws[0]
                    gBH = -eligH.mean(dim=0)
                    gn = float(torch.norm(gWH).item())
                    if gn > 5.0:
                        gWH.mul_(5.0 / gn)
                    mW[0].mul_(0.9).add_(gWH, alpha=0.1)
                    vW[0].mul_(0.999).addcmul_(gWH, gWH, value=0.001)
                    mB[0].mul_(0.9).add_(gBH, alpha=0.1)
                    vB[0].mul_(0.999).addcmul_(gBH, gBH, value=0.001)
                    ws[0].addcdiv_(mW[0] / bc1, torch.sqrt(vW[0] / bc2) + 1e-8, value=-lrEp * 0.35)
                    bs[0].addcdiv_(mB[0] / bc1, torch.sqrt(vB[0] / bc2) + 1e-8, value=-lrEp * 0.35)
                    clampD16TilesInplace(ws[0], nSigma=3.0)

            rewHist.append(1.0 - rSum / max(nb, 1))
            lv = _eval(xValT)
            va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
            valAccHist.append(va)
            ep += 1
            if va > bestVal + 0.02:
                bestVal = va
                bestEp = ep
                bestW = [w.clone() for w in ws]
                bestB = [b.clone() for b in bs]
                noImp = 0
            else:
                noImp += 1
                if noImp >= patience and ep >= 35:
                    break
            if ep == curMax and nExt < 2 and computeLast10Slope(valAccHist) >= 0.30:
                curMax += 35
                nExt += 1
                noImp = 0

        ws, bs = bestW, bestB
        logitsTeNp = _eval(xTeT).cpu().numpy().astype(np.float32)
        logitsValNp = _eval(xValT).cpu().numpy().astype(np.float32)

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    tc = _countDenseFallback(dimsI, diff26t=True)
    wExp: Dict[str, np.ndarray] = {"dims": np.asarray(dimsI, dtype=np.int64)}
    for i in range(nLayers):
        wExp[f"W{i + 1}"] = ws[i].cpu().numpy().astype(np.float64)
        wExp[f"b{i + 1}"] = bs[i].cpu().numpy().astype(np.float64)
    meta = buildValGatedMeta(rewHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    estEnergyFj = tc["nD16Tiles"] * float(calDict["mod60p7526tTw050"]["energyFjPerD16Tile"])
    return {
        "dims": dimsI,
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "weights": wExp,
        "health": {"finalEmaReward": float(bEma)},
        "estEnergyFj": float(estEnergyFj),
        **tc,
        **meta,
    }


__all__ = [
    "projectAdler26tSte",
    "sylvesterHadamard",
    "trainDuplexDfa",
    "trainPhaseNet",
    "trainReward3f",
    "trainSpectralFf",
    "trainVsaOnlineHd",
    "trainWalshMgd",
]
