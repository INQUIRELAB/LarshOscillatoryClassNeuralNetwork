# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Family-3 Kuramoto OIM Equilibrium Propagation trainers (M5 and H2)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .calibration import getDefault16nmCalibration
from .surrogateTrainer import (
    buildValGatedMeta,
    computeLast10Slope,
    hasTorch,
    requireTorch,
    resolveDevice,
    seedEverything,
    trainSpecNet,
)

if hasTorch:
    import torch


def trainOimEpSingleLayer(
    hTr: np.ndarray,
    yTr: np.ndarray,
    hVal: np.ndarray,
    yVal: np.ndarray,
    hTe: np.ndarray,
    yTe: np.ndarray,
    numClasses: int = 10,
    gBudgetUs: float = 400.0,
    gBiasUs: float = 35.0,
    cCoupFf: float = 1.2,
    maxEpochs: int = 100,
    patience: int = 14,
    batchSize: int = 256,
    seed: int = 42,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Train a 1-layer Family-3 Kuramoto OIM-EP head under a constant conductance cap.

    Uses symmetric +/-beta Equilibrium Propagation with exact ``* sign(gW)`` and
    ``|cos(psi)|`` phase-contrast rules, enforcing ``sum_j |G_ij| + gBias <= gBudgetUs``.
    """
    requireTorch("trainOimEpSingleLayer")
    t0 = time.perf_counter()
    dev = resolveDevice(device)
    seedEverything(seed)
    nIn = int(hTr.shape[1])
    gEff = max(gBudgetUs - gBiasUs, 20.0)
    gMaxPerSyn = min(48.0, max(3.5, gEff / float(max(nIn, 1)) * 1.45))

    # Capacitive loading widens phase jitter once total load exceeds ~24 fF
    cTotFf = (nIn + 1) * cCoupFf
    lockMargin = 1.0 / (1.0 + max(0.0, (cTotFf - 26.0) / 18.0) ** 2)
    phaseNoiseRad = 0.015 + 0.14 * max(0.0, (cTotFf - 24.0) / 28.0) ** 1.6

    psiTr = torch.tensor(0.5 * math.pi * np.clip(hTr, -1.0, 1.0), dtype=torch.float32, device=dev)
    psiVal = torch.tensor(0.5 * math.pi * np.clip(hVal, -1.0, 1.0), dtype=torch.float32, device=dev)
    psiTe = torch.tensor(0.5 * math.pi * np.clip(hTe, -1.0, 1.0), dtype=torch.float32, device=dev)
    spTr, cpTr = torch.sin(psiTr), torch.abs(torch.cos(psiTr))
    spVal, cpVal = torch.sin(psiVal), torch.abs(torch.cos(psiVal))
    spTe, cpTe = torch.sin(psiTe), torch.abs(torch.cos(psiTe))
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)

    gW = torch.randn(numClasses, nIn, device=dev) * min(8.0, 0.35 * gMaxPerSyn)
    mG = torch.zeros_like(gW)
    vG = torch.zeros_like(gW)
    stepT = 0
    tempScale = 7.0
    beta = 0.10
    lr0 = min(1.8, max(0.25, 0.08 * gMaxPerSyn))

    def _projectBudget(gMat: torch.Tensor) -> None:
        gMat.clamp_(-gMaxPerSyn, gMaxPerSyn)
        rowSum = gMat.abs().sum(dim=1, keepdim=True)
        scale = torch.clamp(gEff / rowSum.clamp(min=1e-6), max=1.0)
        gMat.mul_(scale)

    _projectBudget(gW)

    @torch.no_grad()
    def _phiFree(sp: torch.Tensor, cp: torch.Tensor, gMat: torch.Tensor, noisy: bool = False) -> torch.Tensor:
        num = sp @ gMat.T
        den = cp @ gMat.abs().T + gBiasUs
        phi = torch.atan2(num, den)
        if noisy and phaseNoiseRad > 0:
            phi = phi + torch.randn_like(phi) * phaseNoiseRad
        return phi

    bestVal = -1.0
    bestEp = 0
    bestG = gW.clone()
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0
    nTr = len(yTr)

    with torch.no_grad():
        while ep < curMax:
            lrEp = lr0 * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(ep, curMax) / max(curMax, 1))))
            perm = torch.randperm(nTr, device=dev)
            lossSum = 0.0
            nb = 0
            for st in range(0, nTr, batchSize):
                idx = perm[st:st + batchSize]
                sp, cp, yb = spTr[idx], cpTr[idx], yTrT[idx]
                phiF = _phiFree(sp, cp, gW, noisy=True)
                logits = tempScale * torch.sin(phiF)
                probs = torch.softmax(logits, dim=1)
                lossSum += float(
                    -torch.log(probs[torch.arange(len(idx), device=dev), yb].clamp(min=1e-7)).mean().item()
                )
                nb += 1

                err = probs.clone()
                err[torch.arange(len(idx), device=dev), yb] -= 1.0
                nudge = beta * tempScale * err * torch.cos(phiF)
                phiP = phiF - nudge
                phiN = phiF + nudge
                dCos = (torch.cos(phiP) - torch.cos(phiN)) / (2.0 * beta)
                dSin = (torch.sin(phiP) - torch.sin(phiN)) / (2.0 * beta)

                sgnG = torch.where(gW >= 0.0, 1.0, -1.0)
                gradG = -((dCos.T @ cp) * sgnG + (dSin.T @ sp)) / float(len(idx)) + 0.0005 * gW
                stepT += 1
                mG.mul_(0.9).add_(gradG, alpha=0.1)
                vG.mul_(0.999).addcmul_(gradG, gradG, value=0.001)
                gW.addcdiv_(
                    mG / (1.0 - 0.9 ** stepT),
                    torch.sqrt(vG / (1.0 - 0.999 ** stepT)) + 1e-8,
                    value=-lrEp,
                )
                _projectBudget(gW)

            trLossHist.append(lossSum / max(nb, 1))
            gen = torch.Generator(device=dev).manual_seed(seed + 999)
            phiV = _phiFree(spVal, cpVal, gW, noisy=False)
            if phaseNoiseRad > 0.02:
                phiV = phiV + torch.randn(phiV.shape, generator=gen, device=dev) * phaseNoiseRad
            lv = tempScale * torch.sin(phiV)
            va = 100.0 * float((lv.argmax(dim=1) == yValT).float().mean().item())
            valAccHist.append(va)
            ep += 1
            if va > bestVal + 0.02:
                bestVal = va
                bestEp = ep
                bestG = gW.clone()
                noImp = 0
            else:
                noImp += 1
                if noImp >= patience and ep >= 28:
                    break
            if ep == curMax and nExt < 1 and computeLast10Slope(valAccHist) >= 0.30:
                curMax += 30
                nExt += 1
                noImp = 0

        genT = torch.Generator(device=dev).manual_seed(seed + 1337)
        phiT = _phiFree(spTe, cpTe, bestG, noisy=False)
        if phaseNoiseRad > 0.02:
            phiT = phiT + torch.randn(phiT.shape, generator=genT, device=dev) * phaseNoiseRad
        logitsTeNp = (tempScale * torch.sin(phiT)).cpu().numpy().astype(np.float32)
        logitsValNp = (tempScale * torch.sin(_phiFree(spVal, cpVal, bestG, False))).cpu().numpy().astype(np.float32)
        meanPlv = float(lockMargin * float(torch.cos(phiT).abs().mean().item() * 0.35 + 0.65))

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    return {
        "nLat": nIn,
        "gBudgetUs": float(gBudgetUs),
        "gBiasUs": float(gBiasUs),
        "cCoupFf": float(cCoupFf),
        "cTotFf": float(cTotFf),
        "gW": bestG.cpu().numpy().astype(np.float64),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "epCoreT": int((nIn + numClasses) * 13),
        "health": {
            "f3PlvEst": meanPlv,
            "lockMargin": float(lockMargin),
            "phaseNoiseRad": float(phaseNoiseRad),
            "rowGSumMeanUs": float(bestG.abs().sum(dim=1).mean().item()),
        },
        **meta,
    }


def trainDeepEp(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xVal: np.ndarray,
    yVal: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    nIn: int,
    nHid: int = 0,
    numClasses: int = 10,
    gBudgetUs: float = 400.0,
    cCoupFf: float = 1.2,
    maxEpochs: int = 100,
    patience: int = 14,
    batchSize: int = 256,
    seed: int = 42,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Train a 1- or 2-oscillator-layer Family-3 bidirectional Kuramoto OIM-EP model."""
    requireTorch("trainDeepEp")
    if nHid <= 0:
        res = trainOimEpSingleLayer(
            xTr[:, :nIn], yTr, xVal[:, :nIn], yVal, xTe[:, :nIn], yTe,
            numClasses=numClasses, gBudgetUs=gBudgetUs, cCoupFf=cCoupFf,
            maxEpochs=maxEpochs, patience=patience, batchSize=batchSize, seed=seed, device=device,
        )
        res["depthOsc"] = 1
        res["dims"] = [nIn, numClasses]
        res["nCoreTransistors"] = res["epCoreT"]
        res["weights"] = {"G1": res.pop("gW"), "dims": np.asarray([nIn, numClasses], dtype=np.int64)}
        res["estEnergyFj"] = float((nIn + numClasses) * 18.0 * 2.8)
        return res

    t0 = time.perf_counter()
    dev = resolveDevice(device)
    seedEverything(seed)
    gBias = 30.0
    gLim = max(gBudgetUs - gBias, 40.0)
    cTotFf = (max(nIn, nHid) + numClasses) * cCoupFf
    lockMargin = 1.0 / (1.0 + max(0.0, (cTotFf - 32.0) / 22.0) ** 2)

    psiTr = torch.tensor(0.5 * math.pi * np.clip(xTr[:, :nIn], -1.0, 1.0), dtype=torch.float32, device=dev)
    psiVal = torch.tensor(0.5 * math.pi * np.clip(xVal[:, :nIn], -1.0, 1.0), dtype=torch.float32, device=dev)
    psiTe = torch.tensor(0.5 * math.pi * np.clip(xTe[:, :nIn], -1.0, 1.0), dtype=torch.float32, device=dev)
    spTr, cpTr = torch.sin(psiTr), torch.abs(torch.cos(psiTr))
    spVal, cpVal = torch.sin(psiVal), torch.abs(torch.cos(psiVal))
    spTe, cpTe = torch.sin(psiTe), torch.abs(torch.cos(psiTe))
    yTrT = torch.tensor(yTr, dtype=torch.long, device=dev)
    yValT = torch.tensor(yVal, dtype=torch.long, device=dev)

    g1Mat = torch.randn(nHid, nIn, device=dev) * (6.0 / math.sqrt(max(nIn / 8.0, 1.0)))
    g2Mat = torch.randn(numClasses, nHid, device=dev) * (6.0 / math.sqrt(max(nHid / 8.0, 1.0)))
    gammaFb = 0.28
    tempScale = 7.5
    beta = 0.14

    def _proj(gMat: torch.Tensor) -> None:
        gMat.clamp_(-42.0, 42.0)
        rowSum = gMat.abs().sum(dim=1, keepdim=True)
        gMat.mul_(torch.clamp(gLim / rowSum.clamp(min=1e-6), max=1.0))

    _proj(g1Mat)
    _proj(g2Mat)
    m1, v1 = torch.zeros_like(g1Mat), torch.zeros_like(g1Mat)
    m2, v2 = torch.zeros_like(g2Mat), torch.zeros_like(g2Mat)
    stepT = 0

    @torch.no_grad()
    def _relax(spX, cpX, yb=None, betaS: float = 0.0, nIter: int = 10, initPh=None):
        if initPh is None:
            phH = torch.atan2(spX @ g1Mat.T, cpX @ g1Mat.abs().T + gBias)
            sh0, ch0 = torch.sin(phH), torch.abs(torch.cos(phH))
            phO = torch.atan2(sh0 @ g2Mat.T, ch0 @ g2Mat.abs().T + gBias)
        else:
            phH, phO = initPh[0].clone(), initPh[1].clone()
        numX = spX @ g1Mat.T
        denX = cpX @ g1Mat.abs().T + gBias
        for _ in range(nIter):
            so, co = torch.sin(phO), torch.abs(torch.cos(phO))
            numH = numX + gammaFb * (so @ g2Mat)
            denH = denX + gammaFb * (co @ g2Mat.abs())
            phH = 0.55 * torch.atan2(numH, denH) + 0.45 * phH

            sh, ch = torch.sin(phH), torch.abs(torch.cos(phH))
            numO = sh @ g2Mat.T
            denO = ch @ g2Mat.abs().T + gBias
            if betaS != 0.0 and yb is not None:
                probs = torch.softmax(tempScale * torch.sin(phO), dim=1)
                err = probs
                err[torch.arange(len(yb), device=dev), yb] -= 1.0
                numO = numO - betaS * tempScale * 22.0 * err
            phO = 0.55 * torch.atan2(numO, denO) + 0.45 * phO
        return phH, phO

    bestVal = -1.0
    bestEp = 0
    bestG1, bestG2 = g1Mat.clone(), g2Mat.clone()
    noImp = 0
    trLossHist: List[float] = []
    valAccHist: List[float] = []
    nExt = 0
    curMax = int(maxEpochs)
    ep = 0
    nTr = len(yTr)

    with torch.no_grad():
        while ep < curMax:
            lrEp = 0.85 * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(ep, curMax) / max(curMax, 1))))
            perm = torch.randperm(nTr, device=dev)
            lossSum = 0.0
            nb = 0
            for st in range(0, nTr, batchSize):
                idx = perm[st:st + batchSize]
                spx, cpx, yb = spTr[idx], cpTr[idx], yTrT[idx]
                phH0, phO0 = _relax(spx, cpx, nIter=6)
                probs = torch.softmax(tempScale * torch.sin(phO0), dim=1)
                lossSum += float(
                    -torch.log(probs[torch.arange(len(idx), device=dev), yb].clamp(min=1e-7)).mean().item()
                )
                nb += 1

                phHp, phOp = _relax(spx, cpx, yb=yb, betaS=+beta, nIter=6, initPh=(phH0, phO0))
                phHn, phOn = _relax(spx, cpx, yb=yb, betaS=-beta, nIter=6, initPh=(phH0, phO0))

                bsz = float(len(idx))
                dcH = (torch.cos(phHp) - torch.cos(phHn)) / (2.0 * beta * max(gammaFb, 0.1))
                dsH = (torch.sin(phHp) - torch.sin(phHn)) / (2.0 * beta * max(gammaFb, 0.1))
                sgn1 = torch.where(g1Mat >= 0.0, 1.0, -1.0)
                grad1 = -((dcH.T @ cpx) * sgn1 + (dsH.T @ spx)) / bsz + 0.0008 * g1Mat

                dSs = (torch.sin(phOp).T @ torch.sin(phHp) - torch.sin(phOn).T @ torch.sin(phHn)) / (2.0 * beta)
                dCc = (
                    torch.cos(phOp).T @ torch.abs(torch.cos(phHp))
                    - torch.cos(phOn).T @ torch.abs(torch.cos(phHn))
                ) / (2.0 * beta)
                sgn2 = torch.where(g2Mat >= 0.0, 1.0, -1.0)
                grad2 = -(dCc * sgn2 + dSs) / bsz + 0.0008 * g2Mat

                stepT += 1
                bc1 = 1.0 - 0.9 ** stepT
                bc2 = 1.0 - 0.999 ** stepT
                m1.mul_(0.9).add_(grad1, alpha=0.1)
                v1.mul_(0.999).addcmul_(grad1, grad1, value=0.001)
                m2.mul_(0.9).add_(grad2, alpha=0.1)
                v2.mul_(0.999).addcmul_(grad2, grad2, value=0.001)
                g1Mat.addcdiv_(m1 / bc1, torch.sqrt(v1 / bc2) + 1e-8, value=-lrEp)
                g2Mat.addcdiv_(m2 / bc1, torch.sqrt(v2 / bc2) + 1e-8, value=-lrEp)
                _proj(g1Mat)
                _proj(g2Mat)

            trLossHist.append(lossSum / max(nb, 1))
            _, phOv = _relax(spVal, cpVal, nIter=8)
            va = 100.0 * float(((tempScale * torch.sin(phOv)).argmax(dim=1) == yValT).float().mean().item())
            valAccHist.append(va)
            ep += 1
            if va > bestVal + 0.02:
                bestVal = va
                bestEp = ep
                bestG1, bestG2 = g1Mat.clone(), g2Mat.clone()
                noImp = 0
            else:
                noImp += 1
                if noImp >= patience and ep >= 28:
                    break
            if ep == curMax and nExt < 1 and computeLast10Slope(valAccHist) >= 0.30:
                curMax += 30
                nExt += 1
                noImp = 0

        g1Mat, g2Mat = bestG1, bestG2
        _, phOt = _relax(spTe, cpTe, nIter=10)
        _, phOv = _relax(spVal, cpVal, nIter=10)
        logitsTeNp = (tempScale * torch.sin(phOt)).cpu().numpy().astype(np.float32)
        logitsValNp = (tempScale * torch.sin(phOv)).cpu().numpy().astype(np.float32)
        meanPlv = float(lockMargin * float(torch.cos(phOt).abs().mean().item() * 0.35 + 0.65))

    teAcc = 100.0 * float(np.mean(logitsTeNp.argmax(axis=1) == yTe))
    meta = buildValGatedMeta(trLossHist, valAccHist, bestVal, bestEp, maxEpochs, nExt, t0)
    nOsc = nIn + nHid + numClasses
    return {
        "depthOsc": 2,
        "dims": [nIn, nHid, numClasses],
        "gBudgetUs": float(gBudgetUs),
        "cCoupFf": float(cCoupFf),
        "valAcc": float(bestVal),
        "testAccSurr": teAcc,
        "logitsTeSurr": logitsTeNp,
        "logitsValSurr": logitsValNp,
        "nCoreTransistors": int(nOsc * 13),
        "weights": {
            "G1": bestG1.cpu().numpy().astype(np.float64),
            "G2": bestG2.cpu().numpy().astype(np.float64),
            "dims": np.asarray([nIn, nHid, numClasses], dtype=np.int64),
            "gammaFb": np.asarray([gammaFb], dtype=np.float64),
        },
        "health": {"f3PlvEst": meanPlv, "lockMargin": float(lockMargin)},
        "estEnergyFj": float(nOsc * 18.0 * 3.2),
        **meta,
    }


def trainSpectralEp(
    xTr: np.ndarray,
    yTr: np.ndarray,
    xVal: np.ndarray,
    yVal: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    nLat: int,
    cal: Optional[Dict[str, Any]] = None,
    device: Optional[Any] = None,
    numClasses: int = 10,
    cCoupFf: float = 1.2,
    gBudgetUs: float = 400.0,
    seed: int = 42,
    frontendName: str = "dct64",
    frontendExtraT: int = 0,
) -> Dict[str, Any]:
    """Train hybrid H2 Spectral-EP (Family-1 Mod-6 encoder + Family-3 OIM-EP head)."""
    requireTorch("trainSpectralEp")
    dev = resolveDevice(device)
    calDict = getDefault16nmCalibration() if cal is None else cal
    dIn = int(xTr.shape[1])

    enc = trainSpecNet(
        xTr, yTr, xVal, yVal, xTe, yTe,
        dims=[dIn, nLat, numClasses], cal=calDict, device=dev, vdd=0.75, diff26t=True,
        useDivNorm=False, useSkip=False, maxEpochs=80, patience=12, lr=4e-3, dropout=0.0, seed=seed,
    )
    w1 = enc["weights"]["W1"]
    b1 = enc["weights"]["b1"]
    fmCal = calDict["fm0p75"]
    vg = np.asarray(fmCal["vGrid"], dtype=np.float64)
    fn = np.asarray(fmCal["fGhz"], dtype=np.float64) / float(fmCal["fMaxGhz"])
    vDc, vSc = float(fmCal["vDcOp"]), float(fmCal["vScaleOp"])

    def _encodeLatent(xArr: np.ndarray) -> np.ndarray:
        z = xArr.astype(np.float64) @ w1.T + b1
        a = np.interp(np.clip(vDc + vSc * z, vg[0], vg[-1]), vg, fn)
        return np.clip(2.0 * a - 1.0, -1.0, 1.0).astype(np.float32)

    hTr, hVal, hTe = _encodeLatent(xTr), _encodeLatent(xVal), _encodeLatent(xTe)
    epRes = trainOimEpSingleLayer(
        hTr, yTr, hVal, yVal, hTe, yTe,
        numClasses=numClasses, gBudgetUs=gBudgetUs, cCoupFf=cCoupFf,
        maxEpochs=100, patience=14, seed=seed + 7, device=dev,
    )
    f1T = ((dIn + 15) // 16) * nLat * 26
    totT = f1T + epRes["epCoreT"] + int(frontendExtraT)
    eF1 = ((dIn + 15) // 16) * nLat * float(calDict["mod60p7526tTw050"]["energyFjPerD16Tile"])
    eEp = (nLat + numClasses) * 18.0 * 2.8
    return {
        "nLat": int(nLat),
        "dIn": dIn,
        "frontend": frontendName,
        "cCoupFf": float(cCoupFf),
        "gBudgetUs": float(gBudgetUs),
        "valAcc": float(epRes["valAcc"]),
        "testAccSurr": float(epRes["testAccSurr"]),
        "encoderValAcc": float(enc["valAcc"]),
        "logitsTeSurr": epRes["logitsTeSurr"],
        "logitsValSurr": epRes["logitsValSurr"],
        "nCoreTransistors": int(totT),
        "f1CoreT": int(f1T),
        "f3CoreT": int(epRes["epCoreT"]),
        "estEnergyFj": float(eF1 + eEp),
        "weights": {
            "W1": w1,
            "b1": b1,
            "gW": epRes["gW"],
            "dims": np.asarray([dIn, nLat, numClasses], dtype=np.int64),
        },
        "health": epRes["health"],
        "bestValAcc": epRes["bestValAcc"],
        "bestEpoch": epRes["bestEpoch"],
        "epochsRun": epRes["epochsRun"],
        "autoExtended": epRes["autoExtended"],
        "last10SlopePp": epRes["last10SlopePp"],
        "undertrainedFlag": epRes["undertrainedFlag"],
        "trainLossHist": epRes["trainLossHist"],
        "valAccHist": epRes["valAccHist"],
        "wallS": round(enc["wallS"] + epRes["wallS"], 2),
    }


__all__ = [
    "trainDeepEp",
    "trainOimEpSingleLayer",
    "trainSpectralEp",
]
