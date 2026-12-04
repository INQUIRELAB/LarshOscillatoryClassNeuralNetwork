# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
Circuit-level spike detection and energy metric extraction.

Implements stimulus-gated (Vstim > 0.05 V), trough-to-trough (min-to-min)
spike bounding validated against Spectre transient waveforms:
  - Active window strictly gated on V(stim) > 0.05 V.
  - VDD-anchored local sliding peak-valley hysteresis with minimum local cycle
    amplitude and refractory/glitch merging to track variable-amplitude cycles.
  - Exact cycle minima (troughs) bound each spike from min[k] to min[k+1].
  - Energy per spike (EPS) is integrated strictly between consecutive minima.
  - Static standby power is integrated strictly where V(stim) <= 0.05 V.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .devices import hasNumba, njit


@njit(cache=True, error_model="numpy")
def _extractLocalCyclesCoreNb(
    tAct: np.ndarray,
    vDetAct: np.ndarray,
    hyst: float,
    minAmpReq: float,
    minPeriodS: float,
):
    """
    Numba-compiled bit-exact core of ``_extractLocalCycles``.
    Returns three int64 arrays ``(vlOut, pkOut, vrOut)`` of valid local spike cycles.
    """
    nAct = vDetAct.shape[0]
    empty = np.empty(0, dtype=np.int64)
    if nAct < 3:
        return empty, empty, empty

    # Worst-case alternating extrema count <= nAct + 1
    extKind = np.empty(nAct + 1, dtype=np.int8)
    extIdx = np.empty(nAct + 1, dtype=np.int64)
    nExt = 0

    mode = 0  # 0 = undecided, 1 = tracking peak, -1 = tracking valley
    hiVal = vDetAct[0]
    hiIdx = 0
    loVal = vDetAct[0]
    loIdx = 0

    for k in range(1, nAct):
        vk = vDetAct[k]
        if mode == 0:
            if vk > hiVal:
                hiVal = vk
                hiIdx = k
            if vk < loVal:
                loVal = vk
                loIdx = k
            if vk >= loVal + hyst and k > loIdx:
                extKind[nExt] = -1
                extIdx[nExt] = loIdx
                nExt += 1
                mode = 1
                hiVal = vk
                hiIdx = k
            elif vk <= hiVal - hyst and k > hiIdx:
                extKind[nExt] = 1
                extIdx[nExt] = hiIdx
                nExt += 1
                mode = -1
                loVal = vk
                loIdx = k
        elif mode == 1:
            if vk > hiVal:
                hiVal = vk
                hiIdx = k
            elif vk <= hiVal - hyst:
                extKind[nExt] = 1
                extIdx[nExt] = hiIdx
                nExt += 1
                mode = -1
                loVal = vk
                loIdx = k
        else:
            if vk < loVal:
                loVal = vk
                loIdx = k
            elif vk >= loVal + hyst:
                extKind[nExt] = -1
                extIdx[nExt] = loIdx
                nExt += 1
                mode = 1
                hiVal = vk
                hiIdx = k

    # Close a trailing falling edge so the final confirmed peak gets its right valley
    if mode == -1 and nExt > 0 and extKind[nExt - 1] == 1:
        extKind[nExt] = -1
        extIdx[nExt] = loIdx
        nExt += 1

    if nExt < 3:
        return empty, empty, empty

    maxCyc = (nExt // 2) + 1
    mVl = np.empty(maxCyc, dtype=np.int64)
    mPk = np.empty(maxCyc, dtype=np.int64)
    mVr = np.empty(maxCyc, dtype=np.int64)
    nM = 0

    # Form strictly bracketed candidate cycles and stack-merge in one pass
    for j in range(1, nExt - 1):
        if extKind[j] == 1 and extKind[j - 1] == -1 and extKind[j + 1] == -1:
            vL2 = extIdx[j - 1]
            pk2 = extIdx[j]
            vR2 = extIdx[j + 1]
            while nM > 0:
                vL1 = mVl[nM - 1]
                pk1 = mPk[nM - 1]
                vR1 = mVr[nM - 1]
                dtPk = tAct[pk2] - tAct[pk1]
                vPk1 = vDetAct[pk1]
                vPk2 = vDetAct[pk2]
                vMid = vDetAct[vR1]
                if vMid < 0.0:
                    vMid = 0.0
                vMinPk = vPk1 if vPk1 < vPk2 else vPk2
                notch = vMinPk - vMid
                if (minPeriodS > 0.0 and dtPk < minPeriodS) or (notch < minAmpReq):
                    nM -= 1
                    pk2 = pk1 if vPk1 >= vPk2 else pk2
                    vL2 = vL1
                else:
                    break
            mVl[nM] = vL2
            mPk[nM] = pk2
            mVr[nM] = vR2
            nM += 1

    if nM == 0:
        return empty, empty, empty

    # Enforce minimum local cycle amplitude above ground on both edges
    nValid = 0
    for c in range(nM):
        vL = mVl[c]
        pk = mPk[c]
        vR = mVr[c]
        vPk = vDetAct[pk]
        vlC = vDetAct[vL]
        if vlC < 0.0:
            vlC = 0.0
        vrC = vDetAct[vR]
        if vrC < 0.0:
            vrC = 0.0
        a1 = vPk - vlC
        a2 = vPk - vrC
        amp = a1 if a1 < a2 else a2
        if amp >= minAmpReq:
            mVl[nValid] = vL
            mPk[nValid] = pk
            mVr[nValid] = vR
            nValid += 1

    return mVl[:nValid], mPk[:nValid], mVr[:nValid]


@njit(cache=True, error_model="numpy")
def _countFullSwingAndTroughsNb(
    vAct: np.ndarray,
    vDetAct: np.ndarray,
    vlArr: np.ndarray,
    pkArr: np.ndarray,
    vrArr: np.ndarray,
    useVDetect: bool,
    fullSwingReq: float,
):
    """Compiled full-rail spike counter and inter-peak exact trough finder."""
    nCyc = pkArr.shape[0]
    fullSwingCount = 0
    for c in range(nCyc):
        vL = vlArr[c]
        pk = pkArr[c]
        vR = vrArr[c]
        if not useVDetect:
            vPk = vAct[pk]
            a1 = vPk - vAct[vL]
            a2 = vPk - vAct[vR]
            ampOut = a1 if a1 < a2 else a2
        else:
            # Phase-invariant two-sided excursion on vAct[vL : vR + 1]
            kHi = vL
            vHi = vAct[vL]
            kLo = vL
            vLo = vHi
            for k in range(vL + 1, vR + 1):
                vk = vAct[k]
                if vk > vHi:
                    vHi = vk
                    kHi = k
                if vk < vLo:
                    vLo = vk
                    kLo = k
            minL = vAct[vL]
            for k in range(vL + 1, kHi + 1):
                vk = vAct[k]
                if vk < minL:
                    minL = vk
            minR = vAct[kHi]
            for k in range(kHi + 1, vR + 1):
                vk = vAct[k]
                if vk < minR:
                    minR = vk
            p1 = vHi - minL
            p2 = vHi - minR
            posProm = p1 if p1 < p2 else p2

            maxL = vAct[vL]
            for k in range(vL + 1, kLo + 1):
                vk = vAct[k]
                if vk > maxL:
                    maxL = vk
            maxR = vAct[kLo]
            for k in range(kLo + 1, vR + 1):
                vk = vAct[k]
                if vk > maxR:
                    maxR = vk
            n1 = maxL - vLo
            n2 = maxR - vLo
            negProm = n1 if n1 < n2 else n2
            ampOut = posProm if posProm > negProm else negProm

        if ampOut >= fullSwingReq:
            fullSwingCount += 1

    if nCyc < 2:
        return fullSwingCount, np.empty(0, dtype=np.int64)

    troughs = np.empty(nCyc - 1, dtype=np.int64)
    nTr = 0
    for c in range(nCyc - 1):
        a = pkArr[c]
        b = pkArr[c + 1]
        if b > a:
            bestK = a
            bestV = vDetAct[a]
            for k in range(a + 1, b + 1):
                vk = vDetAct[k]
                if vk < bestV:
                    bestV = vk
                    bestK = k
            troughs[nTr] = bestK
            nTr += 1

    return fullSwingCount, troughs[:nTr]


def _extractLocalCycles(
    tAct: np.ndarray,
    vDetAct: np.ndarray,
    hyst: float,
    minAmpReq: float,
    minPeriodS: float,
) -> List[Tuple[int, int, int]]:
    """
    Detect local spike cycles ``(vLeftIdx, pkIdx, vRightIdx)`` via sliding
    peak-valley hysteresis, merging sub-refractory glitches and shallow
    intra-spike notches before applying the minimum local cycle amplitude check.
    """
    tA = np.asarray(tAct, dtype=np.float64)
    vA = np.asarray(vDetAct, dtype=np.float64)
    vl, pk, vr = _extractLocalCyclesCoreNb(
        tA, vA, float(hyst), float(minAmpReq), float(minPeriodS)
    )
    return [(int(vl[k]), int(pk[k]), int(vr[k])) for k in range(len(pk))]


def analyzeNeuronWaveform(
    t: np.ndarray,
    vOut: np.ndarray,
    iVdd: np.ndarray,
    vStim: np.ndarray,
    vdd: float,
    vCap: np.ndarray | None = None,
    stimGateV: float = 0.05,
    vDetect: np.ndarray | None = None,
    hystV: float | None = None,
    minPeriodS: float = 5e-12,
) -> Dict[str, float]:
    """
    Extract spike frequency, min-to-min EPS, voltage swing, latency,
    eDRAM ripple, static standby power, and full-rail vs. total spike counts
    from a single neuron's transient traces.

    Parameters
    ----------
    vDetect : np.ndarray | None
        Optional alternate waveform (e.g. internal ring node ``v1``) on which
        to perform cycle/timing detection while still reporting ``vOut``
        swing metrics and trough-to-trough EPS.
    hystV : float | None
        Optional override for sliding peak-valley hysteresis in volts. Defaults
        to ``max(0.055, 0.08 * vdd)`` (72 mV at VDD = 0.90 V).
    minPeriodS : float
        Minimum peak-to-peak refractory/glitch guard in seconds (default 5 ps).
    """
    t = np.asarray(t, dtype=np.float64)
    vOut = np.asarray(vOut, dtype=np.float64)
    iVdd = np.asarray(iVdd, dtype=np.float64)
    vStim = np.asarray(vStim, dtype=np.float64)
    vDet = vOut if vDetect is None else np.asarray(vDetect, dtype=np.float64)

    # Signed instantaneous supply power preserves zero-integral displacement current
    pInst = vdd * iVdd
    activeMask = vStim > stimGateV
    staticMask = ~activeMask

    # Static standby power and energy (strictly Vstim <= stimGateV)
    dt = np.diff(t)
    pMid = 0.5 * (pInst[:-1] + pInst[1:])
    segStatic = staticMask[:-1] & staticMask[1:]
    tStatic = float(np.sum(dt[segStatic]))
    eStaticJ = float(np.sum(pMid[segStatic] * dt[segStatic]))
    pStandbyNw = (eStaticJ / tStatic * 1e9) if tStatic > 0.0 else 0.0

    # Active stimulus energy
    segActive = activeMask[:-1] & activeMask[1:]
    tActive = float(np.sum(dt[segActive]))
    eStimTotalJ = float(np.sum(pMid[segActive] * dt[segActive]))

    hasActive = bool(np.any(activeMask))
    if hasActive:
        vOutAct = vOut[activeMask]
        vPeakInit = float(np.max(vOutAct))
        vTroughInit = float(np.min(vOutAct))
    else:
        vPeakInit = float(np.max(vOut))
        vTroughInit = float(np.min(vOut))

    out: Dict[str, float] = {
        "spikeCount": 0.0,
        "fullSwingSpikeCount": 0.0,
        "freqGhz": 0.0,
        "epsFj": np.nan,
        "vOutPeakV": vPeakInit,
        "vOutTroughV": vTroughInit,
        "vOutSwingV": vPeakInit - vTroughInit,
        "firstSpikeLatencyPs": np.nan,
        "pStandbyNw": pStandbyNw,
        "eStimTotalFj": eStimTotalJ * 1e15,
        "eStaticFj": eStaticJ * 1e15,
        "spikingEffPct": 0.0,
        "vCapRippleMv": np.nan,
    }

    if vCap is not None and hasActive:
        vcAct = np.asarray(vCap, dtype=np.float64)[activeMask]
        out["vCapRippleMv"] = float((np.max(vcAct) - np.min(vcAct)) * 1e3)

    if not hasActive or tActive <= 0.0:
        return out

    actIdx = np.flatnonzero(activeMask)
    i0, i1 = int(actIdx[0]), int(actIdx[-1])
    tAct = t[i0 : i1 + 1]
    vAct = vOut[i0 : i1 + 1]
    vDetAct = vDet[i0 : i1 + 1]
    pAct = pInst[i0 : i1 + 1]

    # VDD-anchored local hysteresis and minimum local cycle amplitude
    defaultMinAmp = max(0.06, 0.10 * vdd)
    if hystV is None:
        hyst = max(0.055, 0.08 * vdd)
        minAmpReq = defaultMinAmp
    else:
        hyst = max(1e-6, float(hystV))
        minAmpReq = max(hyst, min(defaultMinAmp, 1.25 * hyst))

    swingTot = float(np.max(vDetAct) - np.min(vDetAct))
    if swingTot < minAmpReq:
        return out

    vlArr, pkArr, vrArr = _extractLocalCyclesCoreNb(
        tAct, vDetAct, float(hyst), float(minAmpReq), float(minPeriodS)
    )
    nPeaks = len(pkArr)
    if nPeaks == 0:
        return out

    fullSwingReq = 0.40 * vdd
    fullSwingCount, troughArr = _countFullSwingAndTroughsNb(
        vAct, vDetAct, vlArr, pkArr, vrArr, vDetect is not None, fullSwingReq
    )

    out["spikeCount"] = float(nPeaks)
    out["fullSwingSpikeCount"] = float(fullSwingCount)
    out["firstSpikeLatencyPs"] = float((tAct[pkArr[0]] - tAct[0]) * 1e12)

    if nPeaks < 2 or len(troughArr) < 2:
        return out

    # Skip initial ~5% startup transient cycles when >= 6 troughs exist so steady-state
    # peak/trough, frequency, and EPS align with Spectre's settled window, while
    # spikeCount and fullSwingSpikeCount count every detected cycle.
    nTr = len(troughArr)
    sSteady = max(1, int(0.05 * nTr)) if nTr >= 6 else 0
    trSteady = troughArr[sSteady:]

    tTroughs = tAct[trSteady]
    isis = np.diff(tTroughs)
    meanIsi = float(np.mean(isis))
    freqGhz = (1.0 / meanIsi) * 1e-9 if meanIsi > 0.0 else 0.0

    # Integrate energy strictly between first and last steady trough (min-to-min)
    kStart = int(trSteady[0])
    kEnd = int(trSteady[-1])
    eCyclesJ = float(np.trapezoid(pAct[kStart : kEnd + 1], tAct[kStart : kEnd + 1]))
    nCycles = len(trSteady) - 1
    epsFj = (eCyclesJ / nCycles) * 1e15

    # Steady-state peak and trough over complete bounded cycles (always reported on vOut)
    vCyc = vAct[kStart : kEnd + 1]
    out["freqGhz"] = freqGhz
    out["epsFj"] = epsFj
    out["vOutPeakV"] = float(np.max(vCyc))
    out["vOutTroughV"] = float(np.min(vCyc))
    out["vOutSwingV"] = out["vOutPeakV"] - out["vOutTroughV"]

    # Spiking efficiency = dynamic active power / (dynamic active + static standby)
    pActAvg = eStimTotalJ / tActive
    pStatAvg = eStaticJ / tStatic if tStatic > 0.0 else 0.0
    if pActAvg > 0.0:
        out["spikingEffPct"] = float(max(0.0, (pActAvg - pStatAvg) / pActAvg) * 100.0)

    return out
