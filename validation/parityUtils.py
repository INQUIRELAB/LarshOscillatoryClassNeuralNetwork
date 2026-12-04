# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Shared signal-processing, optional Spectre reference loading, and JSON utilities
for Python-vs-Spectre parity validation (Stages P0-P6).

Implements the DSP conventions matched to Spectre reference runs (G1-G5):
  - Hysteresis cycle extraction (min-to-min and rising midpoint crossing)
  - Uniform 5 ps resampling over integer-cycle analysis windows
  - Single-tone and multi-tone I/Q magnitude demodulation
  - Phase-lead bitline modulation pre-compensation
  - JSON serialization for validation outputs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

from larshNeuron.core.devices import njit  # noqa: E402

resultsDir = os.path.join(validationDir, "results")
plotsDir = os.path.join(validationDir, "plots")


def resolveSpectreDataDir(cliDir: Optional[str] = None) -> Optional[str]:
    """Return optional external Spectre reference directory from CLI or env var."""
    candidate = cliDir or os.environ.get("LARSH_SPECTRE_DATA_DIR")
    if not candidate:
        return None
    expanded = os.path.expanduser(os.path.expandvars(candidate))
    return expanded if os.path.isdir(expanded) else None


def parseSpectreDataDirArg(argv: Optional[Sequence[str]] = None) -> Optional[str]:
    """Parse optional --spectreDataDir CLI flag without rejecting extra flags."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--spectreDataDir",
        type=str,
        default=None,
        help="Optional directory containing external Spectre reference JSON/CSV files.",
    )
    args, _ = parser.parse_known_args(argv)
    return resolveSpectreDataDir(args.spectreDataDir)


def ensureDirs() -> None:
    os.makedirs(resultsDir, exist_ok=True)
    os.makedirs(plotsDir, exist_ok=True)


def loadSpectreJson(
    relPath: str,
    spectreDataDir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Load an optional external Spectre summary JSON relative to spectreDataDir
    or LARSH_SPECTRE_DATA_DIR. Returns None when proprietary reference files
    are not supplied.
    """
    baseDir = resolveSpectreDataDir(spectreDataDir)
    if baseDir is None:
        return None
    path = os.path.join(baseDir, relPath)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def saveParityJson(filename: str, payload: Dict[str, Any]) -> str:
    ensureDirs()
    outPath = os.path.join(resultsDir, filename)

    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(outPath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_default)
    return outPath


@njit(cache=True, error_model="numpy")
def _extractCycleSeriesCoreNb(
    ts: np.ndarray,
    vs: np.ndarray,
    hystFrac: float,
    minSwing: float,
):
    """Numba-compiled core of extractCycleSeries."""
    n = vs.shape[0]
    empty = np.empty(0, dtype=np.float64)
    if n < 20:
        return empty, empty, empty, empty, 0.0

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
        return empty, empty, empty, empty, swingTot

    hyst = hystFrac * swingTot
    if hyst < 0.015:
        hyst = 0.015

    peaksI = np.empty(n, dtype=np.int64)
    valleysI = np.empty(n, dtype=np.int64)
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

    if nVl == 0 or nPk == 0:
        return empty, empty, empty, empty, swingTot

    crossTimes = np.empty(nVl, dtype=np.float64)
    tPks = np.empty(nVl, dtype=np.float64)
    vPks = np.empty(nVl, dtype=np.float64)
    vTrs = np.empty(nVl, dtype=np.float64)
    nOut = 0
    pPtr = 0
    minAmpHalf = minSwing * 0.5

    for viPos in range(nVl):
        viIdx = valleysI[viPos]
        while pPtr < nPk and peaksI[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= nPk:
            break
        piIdx = peaksI[pPtr]
        vp = vs[piIdx]
        vv = vs[viIdx]
        if (vp - vv) < minAmpHalf:
            continue
        mid = 0.5 * (vp + vv)
        tr = ts[viIdx]
        for k in range(viIdx, piIdx):
            if vs[k] <= mid and vs[k + 1] >= mid:
                dv = vs[k + 1] - vs[k]
                frac = (mid - vs[k]) / dv if dv > 1e-12 else 0.5
                tr = ts[k] + frac * (ts[k + 1] - ts[k])
                break
        crossTimes[nOut] = tr
        tPks[nOut] = ts[piIdx]
        vPks[nOut] = vp
        vTrs[nOut] = vv
        nOut += 1

    return crossTimes[:nOut], tPks[:nOut], vPks[:nOut], vTrs[:nOut], swingTot


def _sliceWindowFast(
    t: np.ndarray,
    v: np.ndarray,
    tStart: float,
    tEnd: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-copy slice for monotonic time grids, falling back to mask otherwise."""
    n = len(t)
    if n >= 2 and t[0] <= t[-1]:
        i0 = int(np.searchsorted(t, tStart, side="left"))
        i1 = int(np.searchsorted(t, tEnd, side="right"))
        return t[i0:i1], v[i0:i1]
    mask = (t >= tStart) & (t <= tEnd)
    return t[mask], v[mask]


def extractCycleSeries(
    t: np.ndarray,
    v: np.ndarray,
    tStart: float,
    tEnd: Optional[float] = None,
    hystFrac: float = 0.12,
    minSwing: float = 0.04,
) -> Dict[str, Any]:
    """
    Local peak-valley hysteresis cycle extractor matched to Spectre post-processing.
    Tracks deep AM waveforms whose trough shifts over time without dropping low-swing cycles.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if tEnd is None:
        tEnd = float(t[-1])
    ts, vs = _sliceWindowFast(t, v, float(tStart), float(tEnd))
    if len(ts) < 20:
        return {
            "tCross": np.empty(0),
            "tMid": np.empty(0),
            "fInstGhz": np.empty(0),
            "vPeak": np.empty(0),
            "vTrough": np.empty(0),
            "vSwing": np.empty(0),
            "tPk": np.empty(0),
            "fMeanGhz": 0.0,
            "swingMeanV": 0.0,
            "nCycles": 0,
        }

    tCross, tPkArr, vPeak, vTrough, swingTot = _extractCycleSeriesCoreNb(
        ts, vs, float(hystFrac), float(minSwing)
    )
    if len(tCross) < 2:
        return {
            "tCross": tCross,
            "tMid": np.empty(0),
            "fInstGhz": np.empty(0),
            "vPeak": vPeak,
            "vTrough": vTrough,
            "vSwing": (vPeak - vTrough) if len(vPeak) else np.empty(0),
            "tPk": tPkArr,
            "fMeanGhz": 0.0,
            "swingMeanV": float(swingTot),
            "nCycles": 0,
        }

    dtIsi = np.diff(tCross)
    valid = dtIsi > 1e-13
    tMid = 0.5 * (tCross[:-1] + tCross[1:])[valid]
    fInstGhz = (1.0 / dtIsi[valid]) * 1e-9
    vSwing = vPeak - vTrough

    return {
        "tCross": tCross,
        "tMid": tMid,
        "fInstGhz": fInstGhz,
        "vPeak": vPeak,
        "vTrough": vTrough,
        "vSwing": vSwing,
        "tPk": tPkArr,
        "fMeanGhz": float(np.mean(fInstGhz)) if len(fInstGhz) else 0.0,
        "swingMeanV": float(np.mean(vSwing)) if len(vSwing) else float(swingTot),
        "nCycles": int(len(fInstGhz)),
    }


def demodUniformIq(
    tPts: np.ndarray,
    yPts: np.ndarray,
    freqsHz: Sequence[float],
    tWinStart: float,
    tWinEnd: float,
    dtResamp: float = 5e-12,
    tPhaseRef: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample a cycle-rate series onto a uniform grid (default 5 ps) over [tWinStart, tWinEnd)
    and project onto cos/sin at each frequency in freqsHz.
    Returns (aCos, bSin, mag) under y(t) ~ dc + sum_k [aCos[k]*cos(...) + bSin[k]*sin(...)].
    """
    if len(tPts) < 4:
        n = len(freqsHz)
        return np.zeros(n), np.zeros(n), np.zeros(n)
    nU = int(round((tWinEnd - tWinStart) / dtResamp))
    tu = tWinStart + np.arange(nU, dtype=np.float64) * dtResamp
    yu = np.interp(tu, tPts, yPts)
    yu = yu - np.mean(yu)
    tau = tu - tPhaseRef
    w = (2.0 * np.pi) * np.asarray(freqsHz, dtype=np.float64)
    ang = w[:, None] * tau[None, :]
    scale = 2.0 / float(nU)
    aCos = scale * (np.cos(ang) @ yu)
    bSin = scale * (np.sin(ang) @ yu)
    mag = np.hypot(aCos, bSin)
    return aCos, bSin, mag


def demodDcAndTones(
    tPts: np.ndarray,
    yPts: np.ndarray,
    freqsHz: Sequence[float],
    tWinStart: float,
    tWinEnd: float,
    dtResamp: float = 5e-12,
    tPhaseRef: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-grid I/Q demodulation that also returns the window DC mean."""
    if len(tPts) < 4:
        n = len(freqsHz)
        return 0.0, np.zeros(n), np.zeros(n), np.zeros(n)
    nU = int(round((tWinEnd - tWinStart) / dtResamp))
    tu = tWinStart + np.arange(nU, dtype=np.float64) * dtResamp
    yu = np.interp(tu, tPts, yPts)
    dcVal = float(np.mean(yu))
    yuAc = yu - dcVal
    tau = tu - tPhaseRef
    w = (2.0 * np.pi) * np.asarray(freqsHz, dtype=np.float64)
    ang = w[:, None] * tau[None, :]
    scale = 2.0 / float(nU)
    aCos = scale * (np.cos(ang) @ yuAc)
    bSin = scale * (np.sin(ang) @ yuAc)
    return dcVal, aCos, bSin, np.hypot(aCos, bSin)


def extractOscillatorPhaseDeg(
    t: np.ndarray,
    vRef: np.ndarray,
    vSig: np.ndarray,
    tStart: float,
    tEnd: Optional[float] = None,
    hystFrac: float = 0.25,
) -> float:
    """
    Mean circular phase difference (deg in [-180, +180]) of vSig relative to vRef
    from rising-edge crossings inside [tStart, tEnd].
    """
    cRef = extractCycleSeries(t, vRef, tStart, tEnd, hystFrac=hystFrac)["tCross"]
    cSig = extractCycleSeries(t, vSig, tStart, tEnd, hystFrac=hystFrac)["tCross"]
    if len(cRef) < 3 or len(cSig) < 3:
        return float("nan")
    per = float(np.median(np.diff(cRef)))
    refMid = cRef[1:-1]
    pos = np.searchsorted(cSig, refMid)
    idxR = np.minimum(pos, len(cSig) - 1)
    idxL = np.maximum(pos - 1, 0)
    useL = np.abs(cSig[idxL] - refMid) <= np.abs(cSig[idxR] - refMid)
    nearest = np.where(useL, cSig[idxL], cSig[idxR])
    dphi = (2.0 * np.pi / per) * (refMid - nearest)
    return float(np.degrees(np.angle(np.mean(np.exp(1j * dphi)))))


def extractShilSpinPhaseDeg(
    t: np.ndarray,
    vN1: np.ndarray,
    fPumpHz: float,
    tStart: float,
    tEnd: Optional[float] = None,
    phaseRefRad: float = 0.0,
) -> float:
    """
    Subharmonic (fPumpHz / 2) phase (deg in [-180, 180]) of internal ring node v1
    relative to sin(2*pi*fPumpHz*t + phaseRefRad). Using v1 avoids output-buffer
    SHIL-ripple double-counting.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(vN1, dtype=np.float64)
    if tEnd is None:
        tEnd = float(t[-1])
    ts, vsRaw = _sliceWindowFast(t, v, float(tStart), float(tEnd))
    vs = vsRaw - np.mean(vsRaw)
    fSub = 0.5 * fPumpHz
    ang = (2.0 * np.pi * fSub) * ts + 0.5 * phaseRefRad
    re = float(np.dot(vs, np.cos(ang)))
    im = -float(np.dot(vs, np.sin(ang)))
    return float(np.degrees(np.arctan2(im, re)))


def r2Linear(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Return (r2, slope, intercept) of ordinary least-squares fit y ~ slope*x + intercept."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return 0.0, 0.0, float(np.mean(y)) if len(y) else 0.0
    slope, intercept = np.polyfit(x, y, 1)
    yHat = slope * x + intercept
    ssRes = float(np.sum((y - yHat) ** 2))
    ssTot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ssRes / max(ssTot, 1e-30)
    return float(r2), float(slope), float(intercept)


def fitMultiFreq(
    tPts: np.ndarray,
    yPts: np.ndarray,
    freqsHz: Sequence[float],
    tPhaseRef: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Non-uniform simultaneous multi-tone ordinary least-squares demodulator
    without uniform-grid interpolation leakage between simultaneous carriers and IF tones.
    Returns (dc, aCos, bSin, mag).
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


def blPhaseLeadCoeffs(
    a: float,
    b: float,
    hPhRad: float,
    scale: float = 1.0,
) -> Tuple[float, float]:
    """
    Phase-lead pre-compensation for the M11+C0 low-pass pole: returns (ac, bs)
    such that after lag +hPhRad the recovered I/Q components align with (a, b).
    """
    ph = -hPhRad
    ac = (a * np.cos(ph) + b * np.sin(ph)) * scale
    bs = (-a * np.sin(ph) + b * np.cos(ph)) * scale
    return float(ac), float(bs)
