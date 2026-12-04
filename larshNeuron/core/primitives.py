# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
16 nm FinFET physical-ODE compute primitives built directly on ``larshNeuron.core``.

Every neural inference, coupling relaxation, normalization, anomaly check, and
power measurement is computed by 8-node continuous physical ODE integration.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .circuit import Circuit, SimulationResult, pulse, simulateEnsemble, sine
from .devices import hasNumba, njit
from .ode import _isLarshSparseCmatNb, _larshNeuronRhsCachedNb
from .processes import (
    getProcess,
    idxV1,
    idxV2,
    idxV3,
    idxVcap,
    idxVout,
    idxVvgnd,
    numStates,
)

if hasNumba:
    from numba import prange
else:  # pragma: no cover
    prange = range


def _getGpuBackend() -> Optional[Any]:
    """Return ``larshNeuron.gpuExt.gpuBackend`` if available, otherwise None."""
    try:
        from ..gpuExt import gpuBackend as gbMod
        return gbMod
    except ImportError:
        return None


def _fitMultiFreq(
    tPts: np.ndarray,
    yPts: np.ndarray,
    freqsHz: Sequence[float],
    tPhaseRef: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Non-uniform simultaneous multi-tone ordinary least-squares demodulator
    without uniform-grid interpolation leakage between carriers and IF tones.
    Returns ``(dcVal, aCos, bSin, mag)``.
    """
    t = np.asarray(tPts, dtype=np.float64)
    y = np.asarray(yPts, dtype=np.float64)
    nF = len(freqsHz)
    if len(t) < 2 * nF + 2:
        return 0.0, np.zeros(nF), np.zeros(nF), np.zeros(nF)
    tau = t - float(tPhaseRef)
    w = (2.0 * np.pi) * np.asarray(freqsHz, dtype=np.float64)
    ang = tau[:, None] * w[None, :]
    designMat = np.empty((len(tau), 1 + 2 * nF), dtype=np.float64)
    designMat[:, 0] = 1.0
    designMat[:, 1::2] = np.cos(ang)
    designMat[:, 2::2] = np.sin(ang)
    beta, _, _, _ = np.linalg.lstsq(designMat, y, rcond=None)
    dcVal = float(beta[0])
    aCos = beta[1::2]
    bSin = beta[2::2]
    return dcVal, aCos, bSin, np.hypot(aCos, bSin)


# Operating grids and multi-VDD presets

hetMod68Ghz = np.array([0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4], dtype=np.float64)
hetMod64Ghz = np.array([0.8, 2.0, 3.8, 6.2], dtype=np.float64)

vddMod6Presets = {
    0.90: {
        "vdd": 0.90, "vbias": 0.50, "vDc": 0.60, "vWl": 1.25,
        "fStim8Ghz": hetMod68Ghz,
        "fIfGhz": 0.30,
        "aX": 0.0046, "aW": 0.0046,
        "tSettleNs": 0.85, "tWinNs": 6.6666666667,   # 0.5x = 3.333 ns (1 IF cycle)
        "dt": 0.20e-12, "stride": 4,
    },
    0.75: {
        "vdd": 0.75, "vbias": 0.46, "vDc": 0.54, "vWl": 1.15,
        "fStim8Ghz": hetMod68Ghz * 0.75,             # 0.75x scaled Mod-6 (< fc/4 Nyquist)
        "fIfGhz": 0.225,
        "aX": 0.0038, "aW": 0.0038,
        "tSettleNs": 0.95, "tWinNs": 8.8888888889,   # 0.5x = 4.444 ns
        "dt": 0.25e-12, "stride": 4,
    },
    0.60: {
        "vdd": 0.60, "vbias": 0.43, "vDc": 0.50, "vWl": 1.05,
        "fStim8Ghz": hetMod68Ghz * 0.50,             # 0.50x scaled Mod-6 (< fc/4 Nyquist)
        "fIfGhz": 0.15,
        "aX": 0.0028, "aW": 0.0028,
        "tSettleNs": 0.85, "tWinNs": 13.3333333333,  # 0.5x = 6.667 ns
        "dt": 0.25e-12, "stride": 4,
    },
}

_hmixCache: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray, float, float]] = {}
_mod6BasisCache: Dict[Tuple[float, float], Dict[str, Any]] = {}
_fmProcCache: Dict[float, Tuple[Any, ...]] = {}
_isingBaseCalCache: Dict[Tuple[float, float, float, float], Dict[str, Any]] = {}
_isingModeCalCache: Dict[Tuple[str, float, float, float, float, float], Tuple[np.ndarray, float]] = {}
_cfcBasisCache: Dict[Tuple[float, bool], Dict[str, Any]] = {}
_cfcCalGainCache: Dict[Tuple[float, bool], np.ndarray] = {}


# Numba-JIT hysteresis cycle extractor

@njit(cache=True, error_model="numpy")
def _extractCyclesCoreNb(
    ts: np.ndarray,
    vs: np.ndarray,
    hystFrac: float,
    minSwing: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bit-exact Numba implementation of local peak-valley hysteresis
    rising-edge cycle extractor.
    Returns ``(tCross, tMid, fInstGhz, tPk, vSwing)``.
    """
    n = len(ts)
    empty = np.empty(0, dtype=np.float64)
    if n < 20:
        return empty, empty, empty, empty, empty

    vmin = vs[0]
    vmax = vs[0]
    for i in range(1, n):
        vi = vs[i]
        if vi < vmin:
            vmin = vi
        if vi > vmax:
            vmax = vi
    swingTot = vmax - vmin
    if swingTot < minSwing:
        return empty, empty, empty, empty, empty

    hyst = max(0.015, hystFrac * swingTot)
    maxEv = n // 2 + 2
    peaksI = np.empty(maxEv, dtype=np.int64)
    valleysI = np.empty(maxEv, dtype=np.int64)
    nPk = 0
    nVl = 0

    state = 0
    cmaxV = vs[0]
    cmaxI = 0
    cminV = vs[0]
    cminI = 0

    for i in range(1, n):
        vi = vs[i]
        if state == 0:
            if vi > cmaxV:
                cmaxV = vi
                cmaxI = i
            if vi < cminV:
                cminV = vi
                cminI = i
            if cmaxV - vi >= hyst:
                peaksI[nPk] = cmaxI
                nPk += 1
                state = -1
                cminV = vi
                cminI = i
            elif vi - cminV >= hyst:
                valleysI[nVl] = cminI
                nVl += 1
                state = 1
                cmaxV = vi
                cmaxI = i
        elif state == 1:
            if vi >= cmaxV:
                cmaxV = vi
                cmaxI = i
            elif cmaxV - vi >= hyst:
                peaksI[nPk] = cmaxI
                nPk += 1
                state = -1
                cminV = vi
                cminI = i
        else:
            if vi <= cminV:
                cminV = vi
                cminI = i
            elif vi - cminV >= hyst:
                valleysI[nVl] = cminI
                nVl += 1
                state = 1
                cmaxV = vi
                cmaxI = i

    tCross = np.empty(nVl, dtype=np.float64)
    tPk = np.empty(nVl, dtype=np.float64)
    vSw = np.empty(nVl, dtype=np.float64)
    nCr = 0
    pPtr = 0
    for j in range(nVl):
        viIdx = valleysI[j]
        while pPtr < nPk and peaksI[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= nPk:
            break
        piIdx = peaksI[pPtr]
        vp = vs[piIdx]
        vv = vs[viIdx]
        amp = vp - vv
        if amp < minSwing * 0.5:
            continue
        mid = 0.5 * (vp + vv)
        tr = ts[viIdx]
        for k in range(viIdx, piIdx):
            if vs[k] <= mid and vs[k + 1] >= mid:
                dv = vs[k + 1] - vs[k]
                frac = (mid - vs[k]) / dv if dv > 1e-12 else 0.5
                tr = ts[k] + frac * (ts[k + 1] - ts[k])
                break
        tCross[nCr] = tr
        tPk[nCr] = ts[piIdx]
        vSw[nCr] = amp
        nCr += 1

    if nCr < 2:
        return tCross[:nCr], empty, empty, tPk[:nCr], vSw[:nCr]

    tMid = np.empty(nCr - 1, dtype=np.float64)
    fInst = np.empty(nCr - 1, dtype=np.float64)
    nV = 0
    for i in range(nCr - 1):
        dtIsi = tCross[i + 1] - tCross[i]
        if dtIsi > 1e-13:
            tMid[nV] = 0.5 * (tCross[i] + tCross[i + 1])
            fInst[nV] = 1e-9 / dtIsi
            nV += 1
    return tCross[:nCr], tMid[:nV], fInst[:nV], tPk[:nCr], vSw[:nCr]


def fastCycleSeries(
    t: np.ndarray,
    v: np.ndarray,
    tStart: float,
    tEnd: Optional[float] = None,
    hystFrac: float = 0.15,
    minSwing: float = 0.04,
) -> Dict[str, Any]:
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if tEnd is None:
        tEnd = float(t[-1])
    i0 = int(np.searchsorted(t, tStart, side="left"))
    i1 = int(np.searchsorted(t, tEnd, side="right"))
    ts = np.ascontiguousarray(t[i0:i1])
    vs = np.ascontiguousarray(v[i0:i1])
    tCross, tMid, fInst, tPk, vSw = _extractCyclesCoreNb(ts, vs, float(hystFrac), float(minSwing))
    return {
        "tCross": tCross,
        "tMid": tMid,
        "fInstGhz": fInst,
        "tPk": tPk,
        "vSwing": vSw,
        "fMeanGhz": float(np.mean(fInst)) if len(fInst) else 0.0,
        "swingMeanV": float(np.mean(vSw)) if len(vSw) else (float(np.max(vs) - np.min(vs)) if len(vs) else 0.0),
        "nCycles": int(len(fInst)),
    }


@njit(cache=True, error_model="numpy")
def _olsIfLstsqNb(
    tMid: np.ndarray,
    fInst: np.ndarray,
    freqs: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Numba-compiled bit-exact LAPACK dgelsd multi-tone OLS demodulator
    (0.0 ULP vs ``np.linalg.lstsq``, safe inside ``prange``).
    Returns (ifCos, ifSin, dc).
    """
    n = tMid.shape[0]
    nTones = freqs.shape[0]
    if n < 2 * nTones + 2:
        if n == 0:
            return 0.0, 0.0, 0.0
        return 0.0, 0.0, float(np.mean(fInst))

    X = np.empty((n, 1 + 2 * nTones), dtype=np.float64)
    twoPi = 2.0 * math.pi
    for i in range(n):
        ti = tMid[i]
        X[i, 0] = 1.0
        for k in range(nTones):
            ang = twoPi * (ti * freqs[k])
            X[i, 1 + 2 * k] = math.cos(ang)
            X[i, 2 + 2 * k] = math.sin(ang)

    beta, _, _, _ = np.linalg.lstsq(X, fInst, rcond=-1.0)
    return beta[1], beta[2], beta[0]


def fastOlsIfExtract(
    tMid: np.ndarray,
    fInstGhz: np.ndarray,
    fIfHz: float,
    fStimHz: np.ndarray,
    fBlHz: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Simultaneous OLS projection returning ``(ifCosGhz, ifSinGhz, dcGhz)``
    without uniform-grid interpolation leakage.
    """
    tM = np.ascontiguousarray(tMid, dtype=np.float64)
    fI = np.ascontiguousarray(fInstGhz, dtype=np.float64)
    nT = len(tM)
    nSt = len(fStimHz)
    nTones = 1 + nSt + len(fBlHz)
    if nT < 2 * nTones + 2:
        return 0.0, 0.0, float(np.mean(fI)) if nT else 0.0
    freqs = np.empty(nTones, dtype=np.float64)
    freqs[0] = fIfHz
    freqs[1:1 + nSt] = fStimHz
    freqs[1 + nSt:] = fBlHz
    cVal, sVal, dcVal = _olsIfLstsqNb(tM, fI, freqs)
    return float(cVal), float(sVal), float(dcVal)


def _arrWf(col: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Zero-overhead callable returning precomputed waveform column for Circuit._compile."""
    v0 = float(col[0])
    n0 = len(col)
    def _fn(t):
        if len(t) == n0:
            return col
        return np.full_like(t, v0, dtype=np.float64)
    return _fn


# 1. Pelgrom 16 nm FinFET local mismatch generator

def samplePelgromChip(nNeurons: int, seed: int = 1001) -> np.ndarray:
    """Return ``[nNeurons, 8]`` calibrated 16 nm FinFET Pelgrom local mismatch array."""
    c = Circuit(process="16nmFINFET", vdd=0.90)
    for j in range(nNeurons):
        c.addStimulus(f"s{j}", 0.5)
        c.addNeuron(f"N{j}", inp=f"s{j}", out=f"o{j}", vDram=0.7)
    return c.applyPelgromMismatch(seed=seed)


# 2. One-shot active Hmix calibration for Mod-6 D=16 I/Q (VDD = 0.60/0.75/0.90 V)

def getMod6Calibration(vdd: float = 0.90, kTones: int = 8) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Calibrate active M11+C0 + M12 C_gd heterodyne transfer H_mix(f_k) and scalar
    mixing gain `gammaGhzPerV2` once per (vdd, kTones). Cached for reuse.
    Returns (hMagRel [kTones], hPhRad [kTones], gammaGhzPerV2, pCellUw).
    """
    key = (round(float(vdd), 2), int(kTones))
    if key in _hmixCache:
        return _hmixCache[key]

    cfg = vddMod6Presets[key[0]]
    fStim = cfg["fStim8Ghz"][:kTones] * 1e9
    fIf = cfg["fIfGhz"] * 1e9
    vDc = cfg["vDc"]
    aCal = 0.012 * (key[0] / 0.90)
    dt = cfg["dt"]
    tW0 = cfg["tSettleNs"] * 1e-9
    tW1 = tW0 + cfg["tWinNs"] * 1e-9
    tStop = tW1 + 0.10e-9

    c = Circuit(process="16nmFINFET", vdd=cfg["vdd"], dynamicDram=True)
    for k, fk in enumerate(fStim):
        fb = fk + fIf
        c.addStimulus(f"s{k}", lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t))
        c.addNeuron(
            f"C{k}", inp=f"s{k}", out=f"o{k}",
            vDram=vDc, vbias=cfg["vbias"], vWl=cfg["vWl"],
            vBl=lambda t, f=fb: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
    res = c.simulate(tStop=tStop, dt=dt, method="rk4", backend="numba", parallel=True, recordStride=cfg["stride"])
    mags = np.empty(kTones, dtype=np.float64)
    phs = np.empty(kTones, dtype=np.float64)
    ps = []
    mWin = (res.t >= tW0) & (res.t <= tW1)
    for k, fk in enumerate(fStim):
        cs = fastCycleSeries(res.t, res.y[:, k, idxVout], tW0, tW1)
        ac, bs, _ = fastOlsIfExtract(cs["tMid"], cs["fInstGhz"], fIf, np.array([fk]), np.array([fk + fIf]))
        mags[k] = math.hypot(ac, bs)
        phs[k] = math.atan2(-bs, ac)
        ps.append(float(np.mean(res.iVdd[mWin, k])) * cfg["vdd"] * 1e6)

    hMagRel = mags / max(float(mags[0]), 1e-12)
    # cos(ws*t)*cos((ws+wif)*t) -> 0.5*gamma*(aCal^2)*cos(wif*t), so mags[0] maps to aCal^2
    gammaDot = float(mags[0]) / (aCal * aCal)
    pCellUw = float(np.mean(ps))
    _hmixCache[key] = (hMagRel, phs, gammaDot, pCellUw)
    return _hmixCache[key]


# 3. 13T Mod-6 D=16 I/Q and 26T differential pair matrix-vector engine

def _getMod6Basis(vddK: float, tWinScale: float) -> Dict[str, Any]:
    """Cache invariant Mod-6 trig bases, time grid, and 16nm FinFET process matrices."""
    key = (vddK, round(float(tWinScale), 8))
    cached = _mod6BasisCache.get(key)
    if cached is not None:
        return cached

    cfg = vddMod6Presets[vddK]
    fSt = cfg["fStim8Ghz"] * 1e9
    fIf = cfg["fIfGhz"] * 1e9
    fBl = fSt + fIf
    dt = cfg["dt"]
    stride = int(cfg["stride"])
    tW0 = cfg["tSettleNs"] * 1e-9
    tW1 = tW0 + (cfg["tWinNs"] * float(tWinScale)) * 1e-9
    tStop = tW1 + 0.08e-9

    nSteps = int(round(tStop / dt)) + 1
    tGridWf = np.arange(nSteps, dtype=np.float64) * dt
    tGrid = np.linspace(0.0, float(tStop), nSteps, dtype=np.float64)

    angS = (2.0 * np.pi) * np.outer(tGridWf, fSt)
    cosS = np.ascontiguousarray(np.cos(angS))
    sinS = np.ascontiguousarray(np.sin(angS))
    angB = (2.0 * np.pi) * np.outer(tGridWf, fBl)
    cosB = np.ascontiguousarray(np.cos(angB))
    sinB = np.ascontiguousarray(np.sin(angB))

    nRec = (nSteps - 1) // stride + 1
    recSteps = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
    tRec = np.ascontiguousarray(tGrid[recSteps])
    winI0 = int(np.searchsorted(tRec, tW0, side="left"))
    winI1 = int(np.searchsorted(tRec, tW1, side="right"))
    tWin = np.ascontiguousarray(tRec[winI0:winI1])

    freqsAll = np.empty(1 + len(fSt) + len(fBl), dtype=np.float64)
    freqsAll[0] = fIf
    freqsAll[1:1 + len(fSt)] = fSt
    freqsAll[1 + len(fSt):] = fBl

    proc = getProcess("16nmFINFET")
    vddVal = float(cfg["vdd"])
    cMat, cInv, cVdd, _ = proc.buildCapacitanceMatrices(vdd=vddVal, fanoutLoadF=0.0)
    par = proc.parasitics
    gidlP = np.ascontiguousarray(proc.gidlParams(), dtype=np.float64)
    hasGidl = bool(gidlP[0] > 0.0 or gidlP[2] > 0.0)

    bundle = {
        "tGrid": tGrid,
        "tWin": tWin,
        "winI0": winI0,
        "winI1": winI1,
        "nRec": nRec,
        "stride": stride,
        "tW0": tW0,
        "tW1": tW1,
        "tStop": tStop,
        "cosS": cosS,
        "sinS": sinS,
        "cosB": cosB,
        "sinB": sinB,
        "fSt": fSt,
        "fIf": fIf,
        "fBl": fBl,
        "freqsAll": freqsAll,
        "nmosP": np.ascontiguousarray(proc.nmosIvArray(), dtype=np.float64),
        "pmosP": np.ascontiguousarray(proc.pmosIvArray(), dtype=np.float64),
        "cMat": np.ascontiguousarray(cMat, dtype=np.float64),
        "cInv": np.ascontiguousarray(cInv, dtype=np.float64),
        "cVdd": np.ascontiguousarray(cVdd, dtype=np.float64),
        "isSparse": bool(_isLarshSparseCmatNb(cMat)),
        "vt": float(proc.thermalVoltage()),
        "gLeak": float(par.gLeakDram),
        "cOd": float(par.cRingOdCoeff),
        "cTp": float(par.cTriodeP),
        "cTn": float(par.cTriodeN),
        "cIp": float(par.cInvP),
        "cIn": float(par.cInvN),
        "gidlP": gidlP,
        "hasGidl": hasGidl,
    }
    _mod6BasisCache[key] = bundle
    return bundle


@njit(cache=True, error_model="numpy", inline="never")
def _mod6NeuronWorkerNb(
    gIdx: int,
    M: int,
    nSgn: int,
    differential26t: bool,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    nRec: int,
    stride: int,
    stDeltaT: np.ndarray,
    blMatT: np.ndarray,
    vDc: float,
    vWl: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    tMidBuf: np.ndarray,
    fInstBuf: np.ndarray,
    nCycOut: np.ndarray,
    ivMeanOut: np.ndarray,
) -> None:
    """Fused zero-copy bit-exact Mod-6 RK4 + cycle extraction worker (zero BLAS calls inside prange)."""
    sgnI = gIdx % nSgn
    tmp = gIdx // nSgn
    mIdx = tmp % M
    bIdx = tmp // M
    sgn = 1.0 if sgnI == 0 else -1.0

    stRow = stDeltaT[bIdx]
    blRow = blMatT[mIdx]
    nSteps = tGrid.shape[0]
    nWin = winI1 - winI0

    y = np.zeros(numStates, dtype=np.float64)
    y[idxV1] = vdd
    y[idxV2] = vdd
    v3Init = vdd - 0.28
    y[idxV3] = v3Init if v3Init > 0.0 else 0.0
    y[idxVvgnd] = 0.84 * vdd
    # dynamicDram=True and vWl is not None => y[idxVcap] = 0.0

    yt = np.empty(numStates, dtype=np.float64)
    k1 = np.empty(numStates, dtype=np.float64)
    k2 = np.empty(numStates, dtype=np.float64)
    k3 = np.empty(numStates, dtype=np.float64)
    k4 = np.empty(numStates, dtype=np.float64)
    z8 = np.zeros(numStates, dtype=np.float64)
    dm = np.empty(13, dtype=np.float64)
    df = np.empty(7, dtype=np.float64)
    vOutWin = np.empty(nWin if nWin > 0 else 1, dtype=np.float64)

    if hasMm:
        mmRows = mmArr.shape[0]
        if differential26t and mmRows >= 2 * M:
            mmRow = 2 * mIdx + sgnI
        else:
            mmRow = mIdx % mmRows
        mmI = mmArr[mmRow]
    else:
        mmI = z8

    s0 = vDc + sgn * stRow[0]
    b0 = blRow[0]
    ivSum = 0.0
    recIdx = 0

    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        hdt = 0.5 * dt
        s1 = vDc + sgn * stRow[step + 1]
        b1 = blRow[step + 1]

        sm = 0.5 * (s0 + s1)
        bm = 0.5 * (b0 + b1)
        s0C = s0 if s0 > 0.0 else 0.0
        smC = sm if sm > 0.0 else 0.0
        s1C = s1 if s1 > 0.0 else 0.0

        iv = _larshNeuronRhsCachedNb(
            y, s0C, b0, vWl, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, True, k1, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        if step % stride == 0:
            if recIdx >= winI0 and recIdx < winI1:
                vOutWin[recIdx - winI0] = y[idxVout]
                ivSum += iv
            recIdx += 1

        for s in range(numStates):
            yt[s] = y[s] + hdt * k1[s]
        _larshNeuronRhsCachedNb(
            yt, smC, bm, vWl, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, True, k2, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        for s in range(numStates):
            yt[s] = y[s] + hdt * k2[s]
        _larshNeuronRhsCachedNb(
            yt, smC, bm, vWl, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, True, k3, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        for s in range(numStates):
            yt[s] = y[s] + dt * k3[s]
        _larshNeuronRhsCachedNb(
            yt, s1C, b1, vWl, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, True, k4, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )

        c6 = dt / 6.0
        for s in range(numStates):
            y[s] += c6 * (k1[s] + 2.0 * k2[s] + 2.0 * k3[s] + k4[s])
        s0 = s1
        b0 = b1

    if recIdx < nRec:
        s0C = s0 if s0 > 0.0 else 0.0
        iv = _larshNeuronRhsCachedNb(
            y, s0C, b0, vWl, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, True, k1, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        if recIdx >= winI0 and recIdx < winI1:
            vOutWin[recIdx - winI0] = y[idxVout]
            ivSum += iv

    ivMeanOut[gIdx] = (ivSum / float(nWin)) if nWin > 0 else 0.0

    if nWin >= 20:
        _, tMid, fInst, _, _ = _extractCyclesCoreNb(tWin, vOutWin[:nWin], 0.15, 0.04)
        nc = tMid.shape[0]
        nCycOut[gIdx] = nc
        for j in range(nc):
            tMidBuf[gIdx, j] = tMid[j]
            fInstBuf[gIdx, j] = fInst[j]
    else:
        nCycOut[gIdx] = 0


@njit(parallel=True, cache=True, error_model="numpy")
def _mod6RunBatchNb(
    totalPairs: int,
    M: int,
    nSgn: int,
    differential26t: bool,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    nRec: int,
    stride: int,
    stDeltaT: np.ndarray,
    blMatT: np.ndarray,
    vDc: float,
    vWl: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
):
    nWin = winI1 - winI0
    maxCyc = (nWin // 2 + 2) if nWin > 0 else 1
    tMidBuf = np.empty((totalPairs, maxCyc), dtype=np.float64)
    fInstBuf = np.empty((totalPairs, maxCyc), dtype=np.float64)
    nCycOut = np.empty(totalPairs, dtype=np.int64)
    ivMeanOut = np.empty(totalPairs, dtype=np.float64)
    for gIdx in prange(totalPairs):
        _mod6NeuronWorkerNb(
            gIdx, M, nSgn, differential26t, tGrid, tWin, winI0, winI1,
            nRec, stride, stDeltaT, blMatT, vDc, vWl, vbias, vdd,
            nmosP, pmosP, cInv, cMat, cVdd, isSparse, vt, gLeak,
            cOd, cTp, cTn, cIp, cIn, mmArr, hasMm, gidlP, hasGidl,
            tMidBuf, fInstBuf, nCycOut, ivMeanOut,
        )
    return tMidBuf, fInstBuf, nCycOut, ivMeanOut


@njit(parallel=True, cache=True, error_model="numpy")
def _mod6BuildOlsDesignNb(
    tMidChunk: np.ndarray,
    nCycChunk: np.ndarray,
    maxN: int,
    freqsAll: np.ndarray,
) -> np.ndarray:
    """Build multi-tone OLS design matrices for a chunk in parallel (zero BLAS calls)."""
    nC = nCycChunk.shape[0]
    nTones = freqsAll.shape[0]
    p = 1 + 2 * nTones
    xAll = np.empty((nC, maxN, p), dtype=np.float64)
    twoPi = 2.0 * math.pi
    for g in prange(nC):
        nc = nCycChunk[g]
        for i in range(nc):
            ti = tMidChunk[g, i]
            xAll[g, i, 0] = 1.0
            for k in range(nTones):
                ang = twoPi * (ti * freqsAll[k])
                xAll[g, i, 1 + 2 * k] = math.cos(ang)
                xAll[g, i, 2 + 2 * k] = math.sin(ang)
    return xAll


def larshMod6DotBatchOde(
    x16: np.ndarray,
    w16: np.ndarray,
    vdd: float = 0.90,
    differential26t: bool = False,
    mismatchPerOut: Optional[np.ndarray] = None,
    chunkCells: int = 512,
    tWinScale: float = 1.0,
    gpuChunkCells: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute 16 nm FinFET 8-node ODE matrix-vector product ``Y = x16 @ w16.T``
    inside 13T Mod-6 D=16 I/Q heterodyne cells (or 26T differential pairs canceling IMD2).

    Parameters
    ----------
    x16 : [B, D] (D <= 16; zero-padded to 16 internally, roughly in [-1, +1])
    w16 : [M, D] (M output neurons, each with D <= 16 weights roughly in [-1, +1])
    vdd : 0.60, 0.75, or 0.90 V
    differential26t : if True, runs (+X, +W) and (-X, +W) paired 26T cells and takes 0.5*(y+ - y-)
    mismatchPerOut : optional [M, 8] (13T) or [2*M, 8] (26T) Pelgrom local mismatch array

    Returns
    -------
    dict with:
      - 'y': [B, M] physical ODE dot-product estimates (dimensionless X @ W.T scale)
      - 'powerUwPerCell': mean simulated cell power (uW)
      - 'energyFjPerSample': simulated core cell energy per sample (fJ)
      - 'nCoreTransistors': active core transistors (13*M or 26*M)
    """
    X = np.asarray(x16, dtype=np.float64)
    W = np.asarray(w16, dtype=np.float64)
    B, D = X.shape
    M, Dw = W.shape
    assert D == Dw and D <= 16, f"Mod-6 D=16 cell supports D<=16, got X:{X.shape}, W:{W.shape}"

    if D < 16:
        Xp = np.zeros((B, 16), dtype=np.float64)
        Wp = np.zeros((M, 16), dtype=np.float64)
        Xp[:, :D] = X
        Wp[:, :D] = W
    else:
        Xp, Wp = X, W

    vddK = round(float(vdd), 2)
    cfg = vddMod6Presets[vddK]
    hMag, hPh, gammaDot, _ = getMod6Calibration(vddK, kTones=8)
    basis = _getMod6Basis(vddK, tWinScale)

    vDc = float(cfg["vDc"])
    aX = float(cfg["aX"])
    aW = float(cfg["aW"])

    # Precompute phase-lead equalized tone coefficients (8 I/Q pairs)
    wAc = np.empty((M, 8), dtype=np.float64)
    wBs = np.empty((M, 8), dtype=np.float64)
    for k in range(8):
        sc = aW / max(float(hMag[k]), 0.15)
        cp = math.cos(-float(hPh[k]))
        sp = math.sin(-float(hPh[k]))
        wi = Wp[:, 2 * k]
        wq = Wp[:, 2 * k + 1]
        wAc[:, k] = (wi * cp + wq * sp) * sc
        wBs[:, k] = (-wi * sp + wq * cp) * sc

    nSgn = 2 if differential26t else 1
    totalPairs = B * M * nSgn

    if mismatchPerOut is not None and np.any(mismatchPerOut):
        mmArr = np.ascontiguousarray(mismatchPerOut, dtype=np.float64)
        hasMm = True
    else:
        mmArr = np.zeros((1, 8), dtype=np.float64)
        hasMm = False

    freqsAll = basis["freqsAll"]
    blMat = vDc + (basis["cosB"] @ wAc.T) + (basis["sinB"] @ wBs.T)
    stDelta = aX * ((basis["cosS"] @ Xp[:, 0::2].T) + (basis["sinS"] @ Xp[:, 1::2].T))

    gb = _getGpuBackend()
    ranGpu = False
    rawIf: Optional[np.ndarray] = None
    ivMeans: Optional[np.ndarray] = None

    if gb is not None and gb.shouldUseGpu("mod6MinCells", totalPairs):
        try:
            gpuRes = gb.runMod6Gpu(
                totalPairs, B, M, nSgn, bool(differential26t),
                basis["tGrid"], basis["tWin"], basis["winI0"], basis["winI1"],
                basis["nRec"], basis["stride"],
                stDelta, blMat,
                vDc, float(cfg["vWl"]), float(cfg["vbias"]), float(cfg["vdd"]),
                basis["nmosP"], basis["pmosP"], basis["cInv"], basis["cMat"], basis["cVdd"],
                basis["isSparse"], basis["vt"], basis["gLeak"],
                basis["cOd"], basis["cTp"], basis["cTn"], basis["cIp"], basis["cIn"],
                mmArr, hasMm, basis["gidlP"], basis["hasGidl"],
                freqsAll=freqsAll,
                cycleMode="gpuOls",
                chunkCellsOverride=gpuChunkCells,
            )
            gpuRawIf = gpuRes.get("rawIf")
            if gpuRawIf is not None:
                rawIf = gpuRawIf
                ivMeans = gpuRes.get("ivMeans")
                ranGpu = True
        except Exception as gpuExc:
            dbg = getattr(gb, "_debugLog", None)
            if dbg is not None:
                dbg(f"GPU mod6 fallback to CPU: {type(gpuExc).__name__}: {gpuExc}")
            ranGpu = False

    if not ranGpu:
        if gb is not None:
            gb.recordBackendUsed("cpu")
        blMatT = np.ascontiguousarray(blMat.T)
        stDeltaT = np.ascontiguousarray(stDelta.T)

        tMidBuf, fInstBuf, nCycOut, ivMeans = _mod6RunBatchNb(
            totalPairs, M, nSgn, bool(differential26t),
            basis["tGrid"], basis["tWin"], basis["winI0"], basis["winI1"],
            basis["nRec"], basis["stride"], stDeltaT, blMatT,
            vDc, float(cfg["vWl"]), float(cfg["vbias"]), float(cfg["vdd"]),
            basis["nmosP"], basis["pmosP"], basis["cInv"], basis["cMat"], basis["cVdd"],
            basis["isSparse"], basis["vt"], basis["gLeak"],
            basis["cOd"], basis["cTp"], basis["cTn"], basis["cIp"], basis["cIn"],
            mmArr, hasMm, basis["gidlP"], basis["hasGidl"],
        )

        # Parallel OLS design-matrix synthesis and LAPACK lstsq (avoids OpenMP/TBB contention)
        minCyc = 2 * len(freqsAll) + 2
        rawIf = np.zeros(totalPairs, dtype=np.float64)
        olsChunk = max(1, int(chunkCells))
        for s0 in range(0, totalPairs, olsChunk):
            s1 = min(s0 + olsChunk, totalPairs)
            ncCh = nCycOut[s0:s1]
            maxN = int(np.max(ncCh)) if (s1 > s0) else 0
            if maxN < minCyc:
                continue
            xCh = _mod6BuildOlsDesignNb(tMidBuf[s0:s1], ncCh, maxN, freqsAll)
            for locI in range(s1 - s0):
                nc = int(ncCh[locI])
                if nc >= minCyc:
                    beta, _, _, _ = np.linalg.lstsq(xCh[locI, :nc], fInstBuf[s0 + locI, :nc], rcond=None)
                    rawIf[s0 + locI] = float(beta[1])

    scaleToDot = gammaDot * aX * aW
    if differential26t:
        raw3 = rawIf.reshape(B, M, 2)
        yDot = 0.5 * (raw3[:, :, 0] - raw3[:, :, 1]) / max(scaleToDot, 1e-12)
    else:
        yDot = rawIf.reshape(B, M) / max(scaleToDot, 1e-12)

    pCellUw = (float(np.sum(ivMeans)) / max(totalPairs, 1)) * float(cfg["vdd"]) * 1e6
    nCellsPerSample = M * nSgn
    tActiveNs = cfg["tWinNs"] * float(tWinScale)
    energyFj = pCellUw * nCellsPerSample * tActiveNs  # uW * ns = fJ
    return {
        "y": yDot,
        "powerUwPerCell": pCellUw,
        "energyFjPerSample": energyFj,
        "nCoreTransistors": 13 * nCellsPerSample,
        "nCells": nCellsPerSample,
        "tWinNs": tActiveNs,
    }


def larshTiledMatvecOde(
    X: np.ndarray,
    W: np.ndarray,
    vdd: float = 0.90,
    differential26t: bool = False,
    mismatchTiles: Optional[np.ndarray] = None,
    chunkCells: int = 512,
    tWinScale: float = 0.75,
) -> Dict[str, Any]:
    """
    Tile arbitrary dimension D > 16 into ceil(D / 16) Mod-6 D=16 I/Q physical ODE cells
    and sum their outputs (exact hardware tiling: e.g. D=32 -> 2 cells/out, D=64 -> 4 cells/out).
    Default tWinScale=0.75 gives 5.000 ns at 0.90 V (integer cycles for all 0.2 GHz
    Mod-6 carriers and pairwise IMD2 beats).
    """
    B, D = X.shape
    M = W.shape[0]
    nTiles = (D + 15) // 16
    yTot = np.zeros((B, M), dtype=np.float64)
    eTot = 0.0
    pList = []
    tCore = 0
    for ti in range(nTiles):
        c0 = 16 * ti
        c1 = min(D, c0 + 16)
        mmT = None
        if mismatchTiles is not None:
            strideM = 2 * M if differential26t else M
            lo = (ti * strideM) % mismatchTiles.shape[0]
            idx = (lo + np.arange(strideM)) % mismatchTiles.shape[0]
            mmT = mismatchTiles[idx]
        r = larshMod6DotBatchOde(
            X[:, c0:c1], W[:, c0:c1], vdd=vdd,
            differential26t=differential26t, mismatchPerOut=mmT,
            chunkCells=chunkCells, tWinScale=tWinScale,
        )
        yTot += r["y"]
        eTot += r["energyFjPerSample"]
        pList.append(r["powerUwPerCell"])
        tCore += r["nCoreTransistors"]
    return {
        "y": yTot,
        "powerUwPerCell": float(np.mean(pList)),
        "energyFjPerSample": eTot,
        "nCoreTransistors": tCore,
        "nTiles": nTiles,
    }


# 4. Bare 13T FM rate-coded layer (LarshRateNet fused nonlinearity)

def _getFmProcPack(vdd: float) -> Tuple[Any, ...]:
    """Cache 16nm FinFET process and capacitance matrices for direct FM-rate RK4 runs."""
    key = round(float(vdd), 6)
    cached = _fmProcCache.get(key)
    if cached is not None:
        return cached
    proc = getProcess("16nmFINFET")
    vddVal = float(vdd)
    cMat, cInv, cVdd, _ = proc.buildCapacitanceMatrices(vdd=vddVal, fanoutLoadF=0.0)
    par = proc.parasitics
    pack = (
        np.ascontiguousarray(proc.nmosIvArray(), dtype=np.float64),
        np.ascontiguousarray(proc.pmosIvArray(), dtype=np.float64),
        np.ascontiguousarray(cInv, dtype=np.float64),
        np.ascontiguousarray(cMat, dtype=np.float64),
        np.ascontiguousarray(cVdd, dtype=np.float64),
        bool(_isLarshSparseCmatNb(cMat)),
        float(proc.thermalVoltage()),
        float(par.gLeakDram),
        float(par.cRingOdCoeff),
        float(par.cTriodeP),
        float(par.cTriodeN),
        float(par.cInvP),
        float(par.cInvN),
        np.zeros(5, dtype=np.float64),
    )
    _fmProcCache[key] = pack
    return pack


@njit(cache=True, error_model="numpy", inline="never")
def _fmRateWorkerNb(
    gIdx: int,
    nCols: int,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    powI0: int,
    powI1: int,
    nRec: int,
    stride: int,
    vsArr: np.ndarray,
    vDram: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    ratesOut: np.ndarray,
    ivMeanOut: np.ndarray,
) -> None:
    """Zero-copy bit-exact constant-DC RK4 + parallel cycle rate worker for bare 13T FM cells."""
    nSteps = tGrid.shape[0]
    nWin = winI1 - winI0
    nPow = powI1 - powI0

    vs = vsArr[gIdx]
    vsC = vs if vs > 0.0 else 0.0

    y = np.zeros(numStates, dtype=np.float64)
    y[idxV1] = vdd
    y[idxV2] = vdd
    v3Init = vdd - 0.28
    y[idxV3] = v3Init if v3Init > 0.0 else 0.0
    y[idxVvgnd] = 0.84 * vdd
    y[idxVcap] = vDram

    yt = np.empty(numStates, dtype=np.float64)
    k1 = np.empty(numStates, dtype=np.float64)
    k2 = np.empty(numStates, dtype=np.float64)
    k3 = np.empty(numStates, dtype=np.float64)
    k4 = np.empty(numStates, dtype=np.float64)
    z8 = np.zeros(numStates, dtype=np.float64)
    dm = np.empty(13, dtype=np.float64)
    df = np.empty(7, dtype=np.float64)
    vOutWin = np.empty(nWin if nWin > 0 else 1, dtype=np.float64)

    if hasMm:
        mmRow = (gIdx % nCols) % mmArr.shape[0]
        mmI = mmArr[mmRow]
    else:
        mmI = z8

    ivSum = 0.0
    recIdx = 0

    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        hdt = 0.5 * dt

        iv = _larshNeuronRhsCachedNb(
            y, vsC, vDram, 0.0, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, False, k1, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, False, False, dm, df,
        )
        if step % stride == 0:
            if recIdx >= powI0 and recIdx < powI1:
                ivSum += iv
            if recIdx >= winI0 and recIdx < winI1:
                vOutWin[recIdx - winI0] = y[idxVout]
            recIdx += 1

        for s in range(numStates):
            yt[s] = y[s] + hdt * k1[s]
        _larshNeuronRhsCachedNb(
            yt, vsC, vDram, 0.0, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, False, k2, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, False, False, dm, df,
        )
        for s in range(numStates):
            yt[s] = y[s] + hdt * k2[s]
        _larshNeuronRhsCachedNb(
            yt, vsC, vDram, 0.0, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, False, k3, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, False, False, dm, df,
        )
        for s in range(numStates):
            yt[s] = y[s] + dt * k3[s]
        _larshNeuronRhsCachedNb(
            yt, vsC, vDram, 0.0, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, False, k4, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, False, False, dm, df,
        )

        c6 = dt / 6.0
        for s in range(numStates):
            y[s] += c6 * (k1[s] + 2.0 * k2[s] + 2.0 * k3[s] + k4[s])

    if recIdx < nRec:
        iv = _larshNeuronRhsCachedNb(
            y, vsC, vDram, 0.0, vbias, vdd, 0.0, nmosP, pmosP, cInv, cMat, cVdd,
            isSparse, vt, gLeak, False, k1, cOd, cTp, cTn, cIp, cIn,
            z8, False, mmI, hasMm, gidlP, False, False, dm, df,
        )
        if recIdx >= powI0 and recIdx < powI1:
            ivSum += iv
        if recIdx >= winI0 and recIdx < winI1:
            vOutWin[recIdx - winI0] = y[idxVout]

    ivMeanOut[gIdx] = (ivSum / float(nPow)) if nPow > 0 else 0.0

    if nWin >= 20:
        _, _, fInst, _, _ = _extractCyclesCoreNb(tWin, vOutWin[:nWin], 0.15, 0.10)
        nf = fInst.shape[0]
        if nf > 0:
            sF = 0.0
            for j in range(nf):
                sF += fInst[j]
            ratesOut[gIdx] = sF / float(nf)
        else:
            ratesOut[gIdx] = 0.0
    else:
        ratesOut[gIdx] = 0.0


@njit(parallel=True, cache=True, error_model="numpy")
def _fmRateRunBatchNb(
    nTot: int,
    nCols: int,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    powI0: int,
    powI1: int,
    nRec: int,
    stride: int,
    vsArr: np.ndarray,
    vDram: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
):
    ratesOut = np.empty(nTot, dtype=np.float64)
    ivMeanOut = np.empty(nTot, dtype=np.float64)
    for gIdx in prange(nTot):
        _fmRateWorkerNb(
            gIdx, nCols, tGrid, tWin, winI0, winI1, powI0, powI1,
            nRec, stride, vsArr, vDram, vbias, vdd,
            nmosP, pmosP, cInv, cMat, cVdd, isSparse, vt, gLeak,
            cOd, cTp, cTn, cIp, cIn, mmArr, hasMm, gidlP,
            ratesOut, ivMeanOut,
        )
    return ratesOut, ivMeanOut


def larshFmRateActivationOde(
    zIn: np.ndarray,
    vDc: float = 0.52,
    vScale: float = 0.14,
    vDram: float = 0.72,
    vdd: float = 0.90,
    mismatch: Optional[np.ndarray] = None,
    tStopNs: float = 1.6,
    dt: float = 0.20e-12,
    chunkCells: int = 1024,
) -> Dict[str, Any]:
    """
    Drive bare 13T Larsh neurons with DC stimulus ``vStim = clip(vDc + vScale * zIn, 0.05, vdd)``
    and measure physical 16 nm FinFET FM firing rate (GHz), implementing a zero-overhead
    threshold-saturating activation (cutoff below ~0.34 V, saturation above ~0.75 V).
    """
    Z = np.asarray(zIn, dtype=np.float64)
    origShape = Z.shape
    flat = Z.reshape(-1)
    nTot = len(flat)
    nCols = origShape[-1] if Z.ndim >= 2 else 1
    tStop = tStopNs * 1e-9
    tW0 = 0.50e-9
    stride = 4

    nSteps = int(round(tStop / dt)) + 1
    tGrid = np.linspace(0.0, float(tStop), nSteps, dtype=np.float64)
    nRec = (nSteps - 1) // stride + 1
    recSteps = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
    tRec = tGrid[recSteps]
    winI0 = int(np.searchsorted(tRec, tW0, side="left"))
    winI1 = int(np.searchsorted(tRec, tStop, side="right"))
    tWin = np.ascontiguousarray(tRec[winI0:winI1])
    powI0 = winI0
    powI1 = nRec

    vsArr = np.ascontiguousarray(np.clip(vDc + vScale * flat, 0.05, vdd), dtype=np.float64)
    if mismatch is not None and np.any(mismatch):
        mmArr = np.ascontiguousarray(mismatch, dtype=np.float64)
        hasMm = True
    else:
        mmArr = np.zeros((1, 8), dtype=np.float64)
        hasMm = False

    (
        nmosP, pmosP, cInv, cMat, cVdd, isSparse,
        vt, gLeak, cOd, cTp, cTn, cIp, cIn, gidlP,
    ) = _getFmProcPack(vdd)

    gb = _getGpuBackend()
    ranGpu = False
    rates: Optional[np.ndarray] = None
    ivMeans: Optional[np.ndarray] = None
    if gb is not None and gb.shouldUseGpu("fmRateMinCells", nTot):
        try:
            rates, ivMeans = gb.runFmRateGpu(
                vsArr, nCols, tGrid, tWin, winI0, winI1, powI0, powI1,
                nRec, stride, float(vDram), 0.50, float(vdd),
                nmosP, pmosP, cInv, cMat, cVdd, isSparse,
                vt, gLeak, cOd, cTp, cTn, cIp, cIn,
                mmArr, hasMm,
            )
            ranGpu = True
        except Exception as gpuExc:
            dbg = getattr(gb, "_debugLog", None)
            if dbg is not None:
                dbg(f"GPU fmRate fallback to CPU: {type(gpuExc).__name__}: {gpuExc}")
            ranGpu = False

    if not ranGpu:
        if gb is not None:
            gb.recordBackendUsed("cpu")
        rates, ivMeans = _fmRateRunBatchNb(
            nTot, nCols, tGrid, tWin, winI0, winI1, powI0, powI1,
            nRec, stride, vsArr, float(vDram), 0.50, float(vdd),
            nmosP, pmosP, cInv, cMat, cVdd, isSparse,
            vt, gLeak, cOd, cTp, cTn, cIp, cIn,
            mmArr, hasMm, gidlP,
        )

    pCell = (float(np.sum(ivMeans)) / max(nTot, 1)) * float(vdd) * 1e6
    return {
        "ratesGhz": rates.reshape(origShape),
        "powerUwPerCell": pCell,
        "energyFjPerSample": pCell * nCols * (tStopNs - 0.5),
    }


# 5. Shared-bus Carandini-Heeger divisive normalization (xShunt)

_divNormCache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def larshDivNormOde(
    xBatch: np.ndarray,
    vdd: float = 0.90,
    rmsTarget: float = 0.36,
) -> Dict[str, Any]:
    """
    Dual Carandini-Heeger divisive normalization centered around ``rmsTarget`` so
    dim inputs (0.25x) are boosted (shunt off, M12 open) and bright inputs (2.5x)
    are compressed (shunt high, M12 throttled) across a 10x dynamic range:
      1. Shared-bus shunting (X0 + XSHUNT -> bus -> XLOAD, vShunt in [0.42, 0.86 V])
      2. In-cell series-stacked tail M10-M12 gain control (wPool in [0.42, 0.90 V])
    All gain curves are evaluated via 16 nm FinFET ODE simulation.
    """
    X = np.asarray(xBatch, dtype=np.float64)
    rms = np.sqrt(np.mean(X ** 2, axis=1) + 1e-12)
    sGrid = np.linspace(0.0, 1.0, 25)
    vShGrid = 0.42 + 0.44 * sGrid
    wM12Grid = 0.90 - 0.46 * sGrid

    vkey = round(float(vdd), 2)
    if vkey in _divNormCache:
        gBusGrid, gM12Grid, gRelGrid, _ = _divNormCache[vkey]
    else:
        # 1. Shared-bus shunting ODE curve (25 parallel circuits)
        circs = []
        for pvb in vShGrid:
            c = Circuit(process="16nmFINFET", vdd=vdd)
            c.addStimulus("s0", sine(0.62 * (vdd / 0.90), 0.035, 1.3e9))
            c.addStimulus("sz", 0.0)
            c.addNeuron("X0", inp="s0", out="bus", vDram=0.75 * (vdd / 0.90), vbias=0.50 * (vdd / 0.90))
            c.addNeuron("XSHUNT", inp="sz", out="bus", vDram=0.75 * (vdd / 0.90), vbias=float(pvb))
            c.addNeuron("XLOAD", inp="bus", out="ol", vDram=0.75 * (vdd / 0.90), vbias=0.50 * (vdd / 0.90))
            circs.append(c)
        resSh = simulateEnsemble(circs, tStop=2.2e-9, dt=0.25e-12, recordStride=4)
        envGrid = np.array([
            fastCycleSeries(r.t, r.y[:, 0, idxVout], 0.8e-9, 2.2e-9)["swingMeanV"]
            for r in resSh
        ], dtype=np.float64)
        gBusGrid = envGrid / max(float(envGrid[0]), 1e-6)

        # 2. In-cell M10-M12 stacked-tail ODE gain curve (25 parallel cells)
        cM12 = Circuit(process="16nmFINFET", vdd=vdd)
        for k, wp in enumerate(wM12Grid):
            cM12.addStimulus(f"s{k}", sine(0.60 * (vdd / 0.90), 0.030, 1.3e9))
            cM12.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(wp), vbias=0.50 * (vdd / 0.90))
        rM12 = cM12.simulate(tStop=2.6e-9, dt=0.20e-12, method="rk4", backend="numba", parallel=True, recordStride=4)
        fmGrid = np.empty(len(wM12Grid), dtype=np.float64)
        for k in range(len(wM12Grid)):
            cs = fastCycleSeries(rM12.t, rM12.y[:, k, idxVout], 0.8e-9, 2.6e-9)
            _, _, _, mg = _fitMultiFreq(cs["tMid"], cs["fInstGhz"], [1.3e9])
            fmGrid[k] = float(mg[0])
        gM12Grid = fmGrid / max(float(fmGrid[0]), 1e-6)

        gComb = gBusGrid * gM12Grid
        gNom = float(np.interp(0.58, sGrid, gComb))
        gRelGrid = gComb / max(gNom, 1e-9)
        _divNormCache[vkey] = (gBusGrid, gM12Grid, gRelGrid, gComb)

    # Closed-loop divisive AGC: desired relative gain clamped to physical [min, max]
    gDes = rmsTarget / np.maximum(rms, 1e-6)
    # gRelGrid decreases monotonically with s; sort ascending before np.interp
    order = np.argsort(gRelGrid)
    sCtrl = np.interp(gDes, gRelGrid[order], sGrid[order])
    gPhys = np.interp(sCtrl, sGrid, gRelGrid)
    gBus = np.interp(sCtrl, sGrid, gBusGrid)
    gM12 = np.interp(sCtrl, sGrid, gM12Grid)

    xNorm = X * gPhys[:, None]
    return {
        "xNorm": xNorm,
        "gBus": gBus,
        "gM12": gM12,
        "gTot": gPhys,
        "vShunt": 0.42 + 0.44 * sCtrl,
        "wPool": 0.90 - 0.46 * sCtrl,
        "rmsIn": rms,
        "dynamicRangeX": float(gRelGrid[0] / max(gRelGrid[-1], 1e-9)),
    }


# 6. Anti-phase predictive coding anomaly shield (XERR)

def larshPredictiveAnomalyOde(
    errNorms: np.ndarray,
    vdd: float = 0.90,
) -> Dict[str, Any]:
    """
    Map reconstruction/prediction mismatch ``errNorms`` (normalized in [0, 1]) onto
    the shared-bus anti-phase predictive cancellation circuit:
      Cell A (sensory weight wA = 0.70 V) + Cell B (predictive weight wB = 0.70 + dw(err))
      shorted onto a shared bus driving an AC-coupled 13T XERR error detector.
    When prediction matches sensory input (err ~ 0), anti-phase cancellation silences
    XERR to 0.00 GHz; when mismatch exceeds threshold, XERR erupts (10-40 GHz).
    """
    e = np.clip(np.asarray(errNorms, dtype=np.float64), 0.0, 1.0)
    # Quantize to 2 mV steps for deduplicated exact coupled ODE execution
    dw = np.round((0.12 * e) * 500.0) / 500.0
    uniqDw, inv = np.unique(dw, return_inverse=True)

    saWf = pulse(0.90 * (vdd / 0.90), delay=0.050e-9, width=3.5e-9)
    sbWf = pulse(0.90 * (vdd / 0.90), delay=0.056e-9, width=3.5e-9)
    circs = []
    for d in uniqDw:
        c = Circuit(process="16nmFINFET", vdd=vdd)
        c.addStimulus("sa", saWf)
        c.addStimulus("sb", sbWf)
        c.addNeuron("A", inp="sa", out="bus", vDram=0.70, vbias=0.50)
        c.addNeuron("B", inp="sb", out="bus", vDram=float(0.70 + d), vbias=0.50)
        c.addRcNode("st_err", rBiasOhm=4e3, vRef=0.39)
        c.connectToRc("A", "st_err", cF=2.0e-15)
        c.addNeuron("XERR", inp="st_err", out="o_err", vDram=0.75, vbias=0.50)
        circs.append(c)

    resL = simulateEnsemble(circs, tStop=2.6e-9, dt=0.25e-12, recordStride=2)
    xerrGhzU = np.empty(len(uniqDw), dtype=np.float64)
    busF0MvU = np.empty(len(uniqDw), dtype=np.float64)
    xerrPowUwU = np.empty(len(uniqDw), dtype=np.float64)

    tRef = resL[0].t
    i0 = int(np.searchsorted(tRef, 1.2e-9, side="left"))
    i1 = int(np.searchsorted(tRef, 2.6e-9, side="right"))
    tWin = tRef[i0:i1]
    for k, res in enumerate(resL):
        csE = fastCycleSeries(res.t, res.y[:, 2, idxVout], 1.2e-9, 2.6e-9, minSwing=0.20)
        xerrGhzU[k] = csE["fMeanGhz"]
        csA = fastCycleSeries(res.t, res.y[:, 0, idxV1], 1.2e-9, 2.6e-9)
        fa = max(csA["fMeanGhz"], 10.0) * 1e9
        _, _, _, mg = _fitMultiFreq(tWin, res.y[i0:i1, 0, idxVout], [fa])
        busF0MvU[k] = float(mg[0]) * 1e3
        xerrPowUwU[k] = float(np.mean(res.iVdd[i0:i1, 2])) * vdd * 1e6

    return {
        "xerrGhz": xerrGhzU[inv],
        "busF0Mv": busF0MvU[inv],
        "xerrPowerUw": xerrPowUwU[inv],
    }


# 7. Family 3 annealed vs. static 2:1 SHIL 8x8 Ising MRF image denoiser (64 coupled cells)

_freeF0Cache: Dict[float, float] = {}


def measureFreeSpinF0(vDram: float = 0.70, vdd: float = 0.90) -> float:
    key = round(float(vDram), 4)
    if key in _freeF0Cache:
        return _freeF0Cache[key]
    c = Circuit(process="16nmFINFET", vdd=vdd)
    c.addStimulus("s", 0.90)
    c.addNeuron("N0", inp="s", out="o0", vDram=vDram, vbias=0.50)
    r = c.simulate(tStop=2.0e-9, dt=0.25e-12, method="trbdf2", backend="numba", recordStride=2)
    f0Hz = fastCycleSeries(r.t, r.y[:, 0, idxV1], 0.5e-9, 2.0e-9)["fMeanGhz"] * 1e9
    _freeF0Cache[key] = f0Hz
    return f0Hz


def larshIsingMrfDenoiseOde(
    noisyGrids: np.ndarray,
    mode: str = "annealed",
    rFerroOhm: float = 36e3,
    rFieldOhm: float = 44e3,
    aShil: float = 0.055,
    tStopNs: float = 4.2,
    dt: float = 0.45e-12,
    captureSnapshotsNs: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    64-oscillator (832T = 64 x 13T) Family 3 coupled-oscillator Ising MRF denoiser
    for corrupted 8x8 binary images (``noisyGrids`` in {-1, +1}, shape [B, 8, 8]).

    Physical wiring (constant-conductance KCL equalization):
      - 4-neighbor ferromagnetic AC couplers ``n1_i <-> n1_j`` (rFerroOhm, C = 20 fF)
        minimize ``-J * sum cos(phi_i - phi_j)``.
      - Corner/edge dummy AC shunts (``4 - deg(i)`` matched branches) equalize loaded
        natural frequency ``fLoaded`` across interior, edge, and corner cells.
      - Phase-aligned external data-fidelity field injection on each pixel's ``v1``
        node (rFieldOhm, C = 20 fF), calibrated to the 2:1 SHIL 0/180 deg wells.
      - Global 2:1 SHIL pump on VDD at ``fShil = 2 * fLoaded``:
        ``'annealed'`` ramps smoothly from 0 to ``aShil`` over [1.8, 3.2 ns];
        ``'static'`` applies ``aShil`` at t = 0.05 ns as a local-minimum control.
    """
    grids = np.asarray(noisyGrids, dtype=np.float64)
    B = grids.shape[0]
    tStop = tStopNs * 1e-9
    tInj0 = 0.25e-9
    dlyBase = 0.12e-9

    def _extractPhasesWindow(resObj, f0Val, t0S, t1S, oscFull=None):
        i0 = int(np.searchsorted(resObj.t, t0S, side="left"))
        i1 = int(np.searchsorted(resObj.t, t1S, side="right"))
        if oscFull is None:
            ts = resObj.t[i0:i1]
            osc = np.exp(-1j * 2.0 * np.pi * f0Val * (ts - tInj0))
        else:
            osc = oscFull[i0:i1]
        v1 = resObj.y[i0:i1, :, idxV1]
        v1Ac = v1 - np.mean(v1, axis=0, keepdims=True)
        z = np.mean(v1Ac * osc[:, None], axis=0)
        return np.angle(z)

    baseKey = (float(rFerroOhm), float(rFieldOhm), float(tStopNs), float(dt))
    baseCal = _isingBaseCalCache.get(baseKey)
    if baseCal is None:
        nSteps = int(round(tStop / dt)) + 1
        tGrid = np.arange(nSteps, dtype=np.float64) * dt

        # Measure loaded natural frequency fLoaded with degree-4 neighbor + 1 field AC loading
        cF0 = Circuit(process="16nmFINFET", vdd=0.90)
        cF0.addStimulus("s0", 0.90)
        cF0.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cF0.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cF0.addAcShunt(0, "v1", rOhm=rFieldOhm, vRef=0.0, cF=20e-15)
        rF0 = cF0.simulate(tStop=2.2e-9, dt=dt, method="trbdf2", backend="numba", recordStride=2)
        f0Hz = fastCycleSeries(rF0.t, rF0.y[:, 0, idxV1], 0.6e-9, 2.2e-9)["fMeanGhz"] * 1e9
        fShil = 2.0 * f0Hz
        t0SPeriod = 1.0 / f0Hz

        # Step 0B: Phase-align 1:1 data field into loaded 2:1 SHIL 0/180 deg wells
        vddShilOnly = 0.90 + np.where(tGrid >= 0.05e-9, 0.055, 0.0) * np.sin(2.0 * np.pi * fShil * tGrid)
        injRaw = np.where(tGrid >= tInj0, 0.26 * np.cos(2.0 * np.pi * f0Hz * (tGrid - tInj0)), 0.0)
        stimCalWf = pulse(0.90, delay=dlyBase, width=tStop + 1e-9, rise=1e-12, fall=1e-12)

        cShCal = Circuit(process="16nmFINFET", vdd=_arrWf(vddShilOnly))
        cShCal.addStimulus("s0", stimCalWf)
        cShCal.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cShCal.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cShCal.addAcShunt(0, "v1", rOhm=rFieldOhm, vRef=0.0, cF=20e-15)

        cInCal = Circuit(process="16nmFINFET", vdd=0.90)
        cInCal.addStimulus("s0", stimCalWf)
        cInCal.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cInCal.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cInCal.addAcInjection(0, "v1", _arrWf(injRaw), rOhm=rFieldOhm, cF=20e-15)

        rShCal = cShCal.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        rInCal = cInCal.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        phiShilBasin = float(_extractPhasesWindow(rShCal, f0Hz, tStop - 0.8e-9, tStop)[0])
        phiInj0 = float(_extractPhasesWindow(rInCal, f0Hz, tStop - 0.8e-9, tStop)[0])
        dphiAlign = phiShilBasin - phiInj0
        injPos = np.where(tGrid >= tInj0, 0.26 * np.cos(2.0 * np.pi * f0Hz * (tGrid - tInj0) + dphiAlign), 0.0)
        injNeg = -injPos

        edges = []
        deg = np.zeros(64, dtype=np.int64)
        for r in range(8):
            for col in range(8):
                u = 8 * r + col
                if col + 1 < 8:
                    edges.append((u, u + 1))
                    deg[u] += 1
                    deg[u + 1] += 1
                if r + 1 < 8:
                    edges.append((u, u + 8))
                    deg[u] += 1
                    deg[u + 8] += 1
        edgeU = np.array([e[0] for e in edges], dtype=np.int64)
        edgeV = np.array([e[1] for e in edges], dtype=np.int64)

        baseCal = {
            "tGrid": tGrid,
            "f0Hz": f0Hz,
            "fShil": fShil,
            "t0SPeriod": t0SPeriod,
            "injPos": injPos,
            "injNeg": injNeg,
            "injPosWf": _arrWf(injPos),
            "injNegWf": _arrWf(injNeg),
            "stimPosWf": pulse(0.90, delay=dlyBase, width=tStop + 1e-9, rise=1e-12, fall=1e-12),
            "stimNegWf": pulse(0.90, delay=dlyBase + 0.5 * t0SPeriod, width=tStop + 1e-9, rise=1e-12, fall=1e-12),
            "edges": edges,
            "edgeU": edgeU,
            "edgeV": edgeV,
            "deg": deg,
        }
        _isingBaseCalCache[baseKey] = baseCal

    tGrid = baseCal["tGrid"]
    f0Hz = baseCal["f0Hz"]
    fShil = baseCal["fShil"]
    injPosWf = baseCal["injPosWf"]
    injNegWf = baseCal["injNegWf"]
    stimPosWf = baseCal["stimPosWf"]
    stimNegWf = baseCal["stimNegWf"]
    edges = baseCal["edges"]
    edgeU = baseCal["edgeU"]
    edgeV = baseCal["edgeV"]
    deg = baseCal["deg"]

    modeKey = (str(mode), float(rFerroOhm), float(rFieldOhm), float(aShil), float(tStopNs), float(dt))
    modeCal = _isingModeCalCache.get(modeKey)
    if modeCal is None:
        if mode == "annealed":
            env = aShil * np.clip((tGrid - 1.8e-9) / 1.4e-9, 0.0, 1.0)
        else:
            env = np.where(tGrid >= 0.05e-9, aShil, 0.0)
        vddArr = 0.90 + env * np.sin(2.0 * np.pi * fShil * tGrid)
        vddWf = _arrWf(vddArr)

        cChk = Circuit(process="16nmFINFET", vdd=vddWf)
        cChk.addStimulus("s0", stimPosWf)
        cChk.addNeuron("X0", inp="s0", out="o0", vDram=0.70, vbias=0.50)
        cChk.addAcShunt(0, "v1", rOhm=rFerroOhm / 4.0, vRef=0.0, cF=4.0 * 20e-15)
        cChk.addAcInjection(0, "v1", injPosWf, rOhm=rFieldOhm, cF=20e-15)
        rChk = cChk.simulate(tStop=tStop, dt=dt, method="trbdf2", backend="numba", recordStride=4)
        phiRef = float(_extractPhasesWindow(rChk, f0Hz, tStop - 0.8e-9, tStop)[0])
        modeCal = (vddWf, phiRef)
        _isingModeCalCache[modeKey] = modeCal
    vddWf, phiRef = modeCal

    # Build B coupled 64-neuron circuits sharing cached waveform callables
    circs = []
    for b in range(B):
        yFlat = grids[b].reshape(64)
        c = Circuit(process="16nmFINFET", vdd=vddWf)
        for i in range(64):
            isPos = yFlat[i] > 0
            c.addStimulus(f"s{i}", stimPosWf if isPos else stimNegWf)
            c.addNeuron(f"X{i}", inp=f"s{i}", out=f"o{i}", vDram=0.70, vbias=0.50)
            c.addAcInjection(i, "v1", injPosWf if isPos else injNegWf, rOhm=rFieldOhm, cF=20e-15)
            miss = int(4 - deg[i])
            if miss > 0:
                c.addAcShunt(i, "v1", rOhm=rFerroOhm / float(miss), vRef=0.0, cF=float(miss) * 20e-15)
        for (u, v) in edges:
            c.addAcCoupler(u, "v1", v, "v1", rOhm=rFerroOhm, cF=20e-15)
        circs.append(c)

    resList = simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)

    denoised = np.empty((B, 8, 8), dtype=np.float64)
    phasesDeg = np.empty((B, 8, 8), dtype=np.float64)
    energiesT = []
    snapshots = []
    powTot = 0.0

    tEvalNs = np.linspace(0.5, tStopNs - 0.15, 16)
    jRatio = rFieldOhm / rFerroOhm

    tRecRef = resList[0].t
    oscFull = np.exp(-1j * 2.0 * np.pi * f0Hz * (tRecRef - tInj0))
    ipStart = int(np.searchsorted(tRecRef, 0.5e-9, side="left"))

    for b, res in enumerate(resList):
        phiFin = _extractPhasesWindow(res, f0Hz, tStop - 0.8e-9, tStop, oscFull=oscFull) - phiRef
        phiW = (phiFin + np.pi) % (2.0 * np.pi) - np.pi
        spins = np.where(np.cos(phiW) >= 0.0, 1.0, -1.0)
        denoised[b] = spins.reshape(8, 8)
        phasesDeg[b] = np.degrees(phiW).reshape(8, 8)

        powTot += float(np.sum(np.mean(res.iVdd[ipStart:], axis=0))) * 0.90 * 1e6

        yFlat = grids[b].reshape(64)
        eCurve = []
        for tn in tEvalNs:
            phT = _extractPhasesWindow(
                res, f0Hz, max(0.3e-9, (tn - 0.18) * 1e-9), min(tStop, (tn + 0.18) * 1e-9), oscFull=oscFull
            ) - phiRef
            hCoup = -jRatio * float(np.sum(np.cos(phT[edgeU] - phT[edgeV])))
            hFld = -float(np.sum(yFlat * np.cos(phT)))
            eCurve.append(hCoup + hFld)
        energiesT.append(eCurve)

        if captureSnapshotsNs is not None and b < 8:
            snB = []
            for tn in captureSnapshotsNs:
                phS = _extractPhasesWindow(
                    res, f0Hz, max(0.25e-9, (tn - 0.18) * 1e-9), min(tStop, (tn + 0.18) * 1e-9), oscFull=oscFull
                ) - phiRef
                snB.append(np.cos(phS).reshape(8, 8).tolist())
            snapshots.append(snB)

    meanPowUw = powTot / max(B, 1)  # total 64-spin array power (uW)
    return {
        "denoisedGrids": denoised,
        "phasesDeg": phasesDeg,
        "tEnergyNs": tEvalNs.tolist(),
        "energiesH": np.array(energiesT, dtype=np.float64),
        "snapshotsCosPhi": snapshots,
        "arrayPowerUw": meanPowUw,
        "energyFjPerImage": meanPowUw * tStopNs,
        "nCoreTransistors": 64 * 13,
    }


# 8. Family 1 13T D=16 holographic VSA binding/query engine

def makeHadamard16() -> np.ndarray:
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
    return np.kron(H4, H4)


def larshVsaQueryOde(
    queries16: np.ndarray,
    codebook16: np.ndarray,
    vdd: float = 0.90,
    differential26t: bool = False,
    mismatch: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    13T (or 26T) D=16 I/Q holographic VSA similarity readout inside Mod-6 ODE cells.
    Normalizes hypervectors to unit RMS so all 16 I/Q dimensions remain within the
    linear stacked-tail mixing regime.
    """
    Q = np.asarray(queries16, dtype=np.float64)
    C = np.asarray(codebook16, dtype=np.float64)
    qNorm = Q / np.maximum(np.sqrt(np.mean(Q ** 2, axis=1, keepdims=True)), 1e-9)
    cNorm = C / np.maximum(np.sqrt(np.mean(C ** 2, axis=1, keepdims=True)), 1e-9)
    return larshMod6DotBatchOde(
        qNorm, cNorm, vdd=vdd, differential26t=differential26t, mismatchPerOut=mismatch,
    )


# 9. Family 1 26T FO=1 theta-gamma CFC single-wire 4x4 streamer

def larshCfcStream4x4Ode(
    mats4x4: np.ndarray,
    vdd: float = 0.90,
    fastMode: bool = False,
) -> Dict[str, Any]:
    """
    Stream B 4x4 feature matrices over a single shared wire using 26T FO=1
    theta-gamma cross-frequency coupling. Returns recovered 4x4 matrices, NRMSE,
    item R^2, sample waveform trace, and fJ/item.
    """
    mats = np.asarray(mats4x4, dtype=np.float64)
    B = mats.shape[0]
    cfcKey = (round(float(vdd), 4), bool(fastMode))
    basis = _cfcBasisCache.get(cfcKey)
    if basis is None:
        if vdd <= 0.65:
            tSlotNs, fGGhz, aFm, vbMid, vbAmp, stDc, wC = 2.10, [0.5, 1.5, 2.5, 3.5], 0.006, 0.415, 0.025, 0.52, 0.65
        elif fastMode:
            tSlotNs, fGGhz, aFm, vbMid, vbAmp, stDc, wC = 0.60, [2.0, 6.0, 10.0, 14.0], 0.012, 0.485, 0.035, 0.65, 0.80
        else:
            tSlotNs, fGGhz, aFm, vbMid, vbAmp, stDc, wC = 1.10, [1.0, 3.0, 5.0, 7.0], 0.010, 0.485, 0.035, 0.65, 0.80

        guardNs = 0.05
        t0Ns = 0.80
        tThetaNs = 4.0 * tSlotNs
        fThetaHz = 1.0 / (tThetaNs * 1e-9)
        tStop = (t0Ns + tThetaNs + 0.15) * 1e-9
        dt = 0.25e-12
        fHz = [f * 1e9 for f in fGGhz]

        nSteps = int(round(tStop / dt)) + 1
        tGrid = np.arange(nSteps, dtype=np.float64) * dt
        vbArr = vbMid + vbAmp * np.cos(2.0 * np.pi * fThetaHz * (tGrid - t0Ns * 1e-9))

        wins = np.empty((4, nSteps), dtype=np.float64)
        slotCos = np.empty((4, 4, nSteps), dtype=np.float64)
        for s in range(4):
            ts0 = (t0Ns + s * tSlotNs) * 1e-9
            ts1 = ts0 + tSlotNs * 1e-9
            tref = ts0 + guardNs * 1e-9
            wins[s] = 0.5 * (np.tanh((tGrid - ts0) / 12e-12) - np.tanh((tGrid - ts1) / 12e-12))
            for k, fk in enumerate(fHz):
                slotCos[s, k] = np.cos(2.0 * np.pi * fk * (tGrid - tref))

        basis = {
            "tSlotNs": tSlotNs, "aFm": aFm, "stDc": stDc, "wC": wC,
            "guardNs": guardNs, "t0Ns": t0Ns, "tThetaNs": tThetaNs,
            "tStop": tStop, "dt": dt, "fHz": fHz, "nSteps": nSteps,
            "vbWf": _arrWf(vbArr), "wins": wins, "slotCos": slotCos,
        }
        _cfcBasisCache[cfcKey] = basis

    tSlotNs = basis["tSlotNs"]
    aFm = basis["aFm"]
    stDc = basis["stDc"]
    wC = basis["wC"]
    guardNs = basis["guardNs"]
    t0Ns = basis["t0Ns"]
    tThetaNs = basis["tThetaNs"]
    tStop = basis["tStop"]
    dt = basis["dt"]
    fHz = basis["fHz"]
    nSteps = basis["nSteps"]
    vbWf = basis["vbWf"]
    wins = basis["wins"]
    slotCos = basis["slotCos"]

    def _demodOne(res):
        cs = fastCycleSeries(res.t, res.y[:, 0, idxVout], (t0Ns - 0.05) * 1e-9, (t0Ns + tThetaNs + 0.05) * 1e-9, minSwing=0.10)
        tMid = cs["tMid"]
        fInst = cs["fInstGhz"]
        rec = np.zeros((4, 4), dtype=np.float64)
        for s in range(4):
            tIn0 = (t0Ns + s * tSlotNs + guardNs) * 1e-9
            tIn1 = (t0Ns + (s + 1) * tSlotNs - guardNs) * 1e-9
            j0 = int(np.searchsorted(tMid, tIn0, side="left"))
            j1 = int(np.searchsorted(tMid, tIn1, side="right"))
            _, acG, _, _ = _fitMultiFreq(tMid[j0:j1], fInst[j0:j1], fHz, tPhaseRef=tIn0)
            rec[s] = acG
        return rec, cs

    calGain = _cfcCalGainCache.get(cfcKey)
    needCal = calGain is None
    matsAll = np.concatenate([np.ones((1, 4, 4), dtype=np.float64), mats], axis=0) if needCal else mats
    nRun = matsAll.shape[0]
    mClip = np.clip(matsAll, -1.2, 1.2)
    stAll = np.full((nRun, nSteps), stDc, dtype=np.float64)
    for s in range(4):
        stAll += ((aFm * mClip[:, s, :]) @ slotCos[s]) * wins[s]

    circs = []
    vbX1 = 0.50 * (vdd / 0.90)
    for b in range(nRun):
        c = Circuit(process="16nmFINFET", vdd=vdd)
        c.addStimulus("st", _arrWf(stAll[b]))
        c.addNeuron("X0", inp="st", out="out_0", vDram=wC, vbias=vbWf)
        c.addNeuron("X1", inp="out_0", out="out_1", vDram=wC, vbias=vbX1)
        circs.append(c)

    resL = simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=2)

    if needCal:
        calMat, _ = _demodOne(resL[0])
        calGain = np.where(np.abs(calMat) > 1e-4, calMat, np.mean(calMat))
        _cfcCalGainCache[cfcKey] = calGain
        dataRes = resL[1:]
    else:
        dataRes = resL

    recMats = np.empty((B, 4, 4), dtype=np.float64)
    powList = []
    sampleTrace = None
    tRef = dataRes[0].t
    ip0 = int(np.searchsorted(tRef, t0Ns * 1e-9, side="left"))
    ip1 = int(np.searchsorted(tRef, (t0Ns + tThetaNs) * 1e-9, side="right"))
    for b in range(B):
        resB = dataRes[b]
        rawM, cs = _demodOne(resB)
        recMats[b] = rawM / calGain
        powList.append(float(np.sum(np.mean(resB.iVdd[ip0:ip1], axis=0))) * vdd * 1e6)
        if b == 0:
            sampleTrace = {
                "tNs": (resB.t[::4] * 1e9).tolist(),
                "vOut": resB.y[::4, 0, idxVout].tolist(),
                "tPkNs": (cs["tPk"] * 1e9).tolist(),
                "vEnv": cs["vSwing"].tolist(),
                "t0Ns": t0Ns,
                "tSlotNs": tSlotNs,
            }

    err = recMats - mats
    nrmsePct = 100.0 * float(np.sqrt(np.mean(err ** 2)) / max(np.std(mats), 1e-6))
    ssRes = float(np.sum(err ** 2))
    ssTot = float(np.sum((mats - np.mean(mats)) ** 2))
    r2Val = 1.0 - ssRes / max(ssTot, 1e-18)
    meanPow = float(np.mean(powList))
    fjPerItem = meanPow * tThetaNs / 16.0
    return {
        "recovered4x4": recMats,
        "itemR2": r2Val,
        "nrmsePct": nrmsePct,
        "power26tUw": meanPow,
        "fjPerItem": fjPerItem,
        "throughputGitemsS": 16.0 / tThetaNs,
        "sampleTrace": sampleTrace,
    }


# 10. 10 fF eDRAM physical leakage and passive auto-sleep

def measureEdramLeakageAndSleepOde(tempC: float = 85.0) -> Dict[str, Any]:
    """
    Measure 10 fF eDRAM leakage current (BL=0 vs mid-rail BL=0.45 V) and passive
    auto-sleep power cutoff directly from the 8-node physical ODE.
    """
    proc = getProcess("16nmFINFET").withOverrides(tempC=float(tempC))
    vInit = 0.90
    qIc = np.array([0.90, 0.90, 0.62, 0.756, 0.0, 0.0, 0.0, vInit], dtype=np.float64)
    cSb = Circuit(process=proc, vdd=0.90, dynamicDram=True, enableGidl=True)
    cSb.addStimulus("s0", 0.0)
    combos = [("bl0", 0.0, 0.0), ("blMid0p45", 0.0, 0.45)]
    for k, (lbl, wl, bl) in enumerate(combos):
        cSb.addNeuron(f"S{k}", inp="s0", out=f"o{k}", vDram=vInit, vbias=0.50, vWl=wl, vBl=bl, ic=qIc.copy())
    rSb = cSb.simulate(tStop=120.0e-9, dt=0.50e-12, method="trbdf2", backend="numba", parallel=True, recordStride=200)
    mA = int(np.argmin(np.abs(rSb.t - 15.0e-9)))
    mB = int(np.argmin(np.abs(rSb.t - 115.0e-9)))
    dtAb = float(rSb.t[mB] - rSb.t[mA])

    resL = {}
    for k, (lbl, wl, bl) in enumerate(combos):
        va = float(rSb.y[mA, k, idxVcap])
        vb = float(rSb.y[mB, k, idxVcap])
        dvDt = max((va - vb) / max(dtAb, 1e-18), 1e-12)
        iLeakPaVal = 10.0e-15 * dvDt * 1e12
        tauUs = (vInit / dvDt) * 1e6
        resL[lbl] = {"iLeakPa": iLeakPaVal, "tauUs": tauUs}

    # 2. Active vs. Passive Auto-Sleep Power Cutoff (V_cap = 0.90 V -> 0.15 V, 5 ns steady state)
    wSweep = [0.90, 0.65, 0.45, 0.32, 0.22, 0.15]
    cSl = Circuit(process="16nmFINFET", vdd=0.90)
    for k, wv in enumerate(wSweep):
        cSl.addStimulus(f"s{k}", 0.75)
        cSl.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=wv, vbias=0.50)
    rSl = cSl.simulate(tStop=5.0e-9, dt=0.25e-12, method="trbdf2", backend="numba", parallel=True, recordStride=4)
    pUw = []
    fGhz = []
    mSs = rSl.t >= 3.5e-9
    for k in range(len(wSweep)):
        pUw.append(float(np.mean(rSl.iVdd[mSs, k])) * 0.90 * 1e6)
        fGhz.append(fastCycleSeries(rSl.t, rSl.y[:, k, idxVout], 1.0e-9, 2.5e-9)["fMeanGhz"])

    return {
        "tempC": tempC,
        "retention": resL,
        "midrailBoostX": resL["blMid0p45"]["tauUs"] / max(resL["bl0"]["tauUs"], 1e-9),
        "sleepWV": wSweep,
        "sleepPowerUw": pUw,
        "sleepFreqGhz": fGhz,
        "autoSleepCutoffX": pUw[0] / max(pUw[-1], 1e-9),
    }


# 11. Family 1 PhaseProp (1:1 locked polar phase transfer)

_phaseCalCache: Optional[Dict[str, Any]] = None


def getPhasePropCalibration() -> Dict[str, Any]:
    """Calibrate exact 1:1 VDD-locked phase curve phi(w) and analytical Adler Jacobian dphi/dw."""
    global _phaseCalCache
    if _phaseCalCache is not None:
        return _phaseCalCache
    dt = 0.25e-12
    fLock = measureFreeSpinF0(0.76, 0.90)
    aInj = 0.08
    ws = np.linspace(0.732, 0.788, 25)
    cLk = Circuit(process="16nmFINFET", vdd=sine(0.90, aInj, fLock))
    for k, w in enumerate(ws):
        cLk.addStimulus(f"s{k}", 0.90)
        cLk.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(w), vbias=0.50)
    rLk = cLk.simulate(tStop=3.5e-9, dt=dt, method="trbdf2", backend="numba", parallel=True, recordStride=2)

    wOk, phOk = [], []
    m = rLk.t >= 1.8e-9
    ts = rLk.t[m]
    osc = np.exp(-1j * 2.0 * np.pi * fLock * ts)
    for k, w in enumerate(ws):
        cs = fastCycleSeries(rLk.t, rLk.y[:, k, idxV1], 1.8e-9, 3.5e-9)
        if abs(cs["fMeanGhz"] - fLock * 1e-9) / (fLock * 1e-9) < 0.004:
            v1 = rLk.y[m, k, idxV1]
            z = np.mean((v1 - np.mean(v1)) * osc)
            wOk.append(float(w))
            phOk.append(float(np.angle(z)))
    wArr = np.array(wOk, dtype=np.float64)
    phArr = np.unwrap(np.array(phOk, dtype=np.float64))
    phMid = 0.5 * (phArr[0] + phArr[-1])
    phCentered = phArr - phMid
    spanDeg = float(np.degrees(np.max(phCentered) - np.min(phCentered)))
    dphiDw = np.gradient(phCentered, wArr)
    _phaseCalCache = {
        "fLockHz": fLock,
        "aInj": aInj,
        "wGrid": wArr,
        "phiRad": phCentered,
        "phiMidRad": float(phMid),
        "spanDeg": spanDeg,
        "dphiDw": dphiDw,
    }
    return _phaseCalCache


def larshPhasePropEvalWeightsOde(
    wDram: np.ndarray,
    mismatch: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate 1:1 VDD-locked phase shifts phi(wDram) across an array of weights
    directly in the 8-node ODE (with optional Pelgrom mismatch).
    Returns complex polar phasors ``exp(j * phi)`` and lock fraction.
    """
    cal = getPhasePropCalibration()
    fLock = cal["fLockHz"]
    aInj = cal["aInj"]
    W = np.asarray(wDram, dtype=np.float64)
    origShape = W.shape
    wFlat = W.reshape(-1)
    n = len(wFlat)

    c = Circuit(process="16nmFINFET", vdd=sine(0.90, aInj, fLock))
    for k in range(n):
        c.addStimulus(f"s{k}", 0.90)
        c.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(wFlat[k]), vbias=0.50)
    if mismatch is not None:
        mmFull = np.array([mismatch[k % mismatch.shape[0]] for k in range(n)], dtype=np.float64)
        c.setMismatch(mmFull)

    r = c.simulate(tStop=3.2e-9, dt=0.25e-12, method="trbdf2", backend="numba", parallel=True, recordStride=4)
    i0 = int(np.searchsorted(r.t, 1.6e-9, side="left"))
    ts = r.t[i0:]
    osc = np.exp(-1j * 2.0 * np.pi * fLock * ts)
    v1W = r.y[i0:, :, idxV1]
    zAll = np.mean((v1W - np.mean(v1W, axis=0, keepdims=True)) * osc[:, None], axis=0)
    phis = np.angle(zAll) - cal["phiMidRad"]
    locked = np.zeros(n, dtype=bool)
    fLockGhz = fLock * 1e-9
    for k in range(n):
        cs = fastCycleSeries(r.t, r.y[:, k, idxV1], 1.6e-9, 3.2e-9)
        locked[k] = abs(cs["fMeanGhz"] - fLockGhz) / fLockGhz < 0.008
    pUw = float(np.mean(r.iVdd[i0:])) * 0.90 * 1e6
    return {
        "phiRad": phis.reshape(origShape),
        "phasors": np.exp(1j * phis).reshape(origShape),
        "lockedFrac": float(np.mean(locked)),
        "powerUwPerCell": pUw,
    }


# 12. Family 4 52T v1-Adler Jeffress-STDP picosecond delay bank

def build52tJeffressCircuit(
    w0: float,
    w1: float,
    lagPs: float,
    vTh1: float = 0.35,
    vTh2: float = 0.21,
    fInGhz: float = 25.0,
    mismatch: Optional[np.ndarray] = None,
) -> Circuit:
    """52T v1-Adler Jeffress-STDP coincidence circuit with 200.4 kOhm resistive T-summer."""
    fIn = fInGhz * 1e9
    dly0 = 0.30e-9
    dly1 = dly0 + lagPs * 1e-12
    c = Circuit(process="16nmFINFET", vdd=0.90)
    c.addStimulus("stDc", 0.50)
    c.addNeuron("XD0", inp="stDc", out="dly0", vDram=float(w0), vbias=0.50)
    c.addNeuron("XD1", inp="stDc", out="dly1", vDram=float(w1), vbias=0.50)
    c.addAcInjection("XD0", "v1", lambda t: np.where(t >= dly0, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly0)), 0.0), rOhm=30e3, cF=20e-15)
    c.addAcInjection("XD1", "v1", lambda t: np.where(t >= dly1, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly1)), 0.0), rOhm=30e3, cF=20e-15)

    c.addRcNode("ms0", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("ms1", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("bus_1", cGndF=0.08e-15, rBiasOhm=60e3, vRef=vTh1, v0=vTh1)
    c.connectToRc("XD0", "ms0", cF=10e-15)
    c.connectToRc("XD1", "ms1", cF=10e-15)
    c.connectToRc("ms0", "bus_1", rOhm=65e3)
    c.connectToRc("ms1", "bus_1", rOhm=65e3)
    c.addNeuron("XCOINC", inp="bus_1", out="mid_c", vDram=0.72, vbias=0.50)

    c.addRcNode("st_o", cGndF=0.10e-15, rBiasOhm=100e3, vRef=vTh2, v0=vTh2)
    c.connectToRc("XCOINC", "st_o", cF=6.0e-15)
    c.addNeuron("XOUT", inp="st_o", out="bus_2", vDram=0.72, vbias=0.50)
    if mismatch is not None:
        c.setMismatch(mismatch[:4])
    return c


def parseJeffressResult(res: SimulationResult, lagPs: float, fInGhz: float = 25.0, tM0: float = 1.4e-9, tM1: float = 2.8e-9) -> Dict[str, float]:
    tPs = 1000.0 / fInGhz
    perS = tPs * 1e-12
    tRef0 = 0.30e-9
    cs0 = fastCycleSeries(res.t, res.y[:, 0, idxVout], tM0, tM1, minSwing=0.25)
    cs1 = fastCycleSeries(res.t, res.y[:, 1, idxVout], tM0, tM1, minSwing=0.25)

    def _circ(edges, tref):
        if len(edges) < 4:
            return float("nan"), 0.0
        z = np.mean(np.exp(1j * 2.0 * np.pi * ((edges - tref) / perS)))
        ang = float(np.angle(z))
        if ang < 0:
            ang += 2.0 * np.pi
        return (ang / (2.0 * np.pi)) * tPs, float(np.abs(z))

    arr0, plv0 = _circ(cs0["tCross"], tRef0)
    arr1, plv1 = _circ(cs1["tCross"], tRef0)
    dtArr = ((arr1 - arr0 + 0.5 * tPs) % tPs) - 0.5 * tPs if (np.isfinite(arr0) and np.isfinite(arr1)) else 0.0

    m = (res.t >= tM0) & (res.t <= tM1)
    vB2 = res.y[m, 3, idxVout]
    swB2 = float(np.max(vB2) - np.min(vB2)) if len(vB2) else 0.0
    cs2 = fastCycleSeries(res.t, res.y[:, 3, idxVout], tM0, tM1, minSwing=0.06)
    powUw = float(np.sum(np.mean(res.iVdd[m], axis=0))) * 0.90 * 1e6
    return {
        "lagPs": float(lagPs),
        "dtArrPs": float(dtArr),
        "plvMin": float(min(plv0, plv1)),
        "swBus2V": swB2,
        "rateBus2Ghz": cs2["fMeanGhz"],
        "power52tUw": powUw,
    }


# 13. Equal-RMS periodic waveform generator

def exactRmsShapeWf(
    shape: str,
    fInGhz: float = 64.0,
    vDc: float = 0.44,
    sigmaV: float = 0.20 / math.sqrt(2.0),
    noiseStd: float = 0.0,
    seed: int = 0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Exact zero-mean equal-RMS periodic waveform (sawFall, sawRise, square50, spike15)."""
    T = 1.0 / (fInGhz * 1e9)

    def _raw(t):
        ph = (t % T) / T
        if shape == "sawFall":
            return np.where(ph < 0.04, ph / 0.04, 1.0 - (ph - 0.04) / 0.96)
        elif shape == "sawRise":
            return np.where(ph < 0.96, ph / 0.96, 1.0 - (ph - 0.96) / 0.04)
        elif shape == "square50":
            return np.where(ph < 0.03, ph / 0.03, np.where(ph < 0.50, 1.0, np.where(ph < 0.53, 1.0 - (ph - 0.50) / 0.03, 0.0)))
        elif shape == "spike15":
            return np.where(ph < 0.02, ph / 0.02, np.where(ph < 0.15, 1.0, np.where(ph < 0.17, 1.0 - (ph - 0.15) / 0.02, 0.0)))
        return np.sin(2.0 * np.pi * ph)

    tRef = np.linspace(0.0, T, 4096, endpoint=False)
    uRef = _raw(tRef)
    mu, sd = float(np.mean(uRef)), max(float(np.std(uRef)), 1e-12)
    rng = np.random.default_rng(seed)

    def _fn(t):
        y = vDc + sigmaV * ((_raw(t) - mu) / sd)
        if noiseStd > 0.0:
            y = y + rng.normal(0.0, noiseStd, size=len(t))
        return y
    return _fn
