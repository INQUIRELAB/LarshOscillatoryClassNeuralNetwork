#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P6 Parity Validation: Stage G5 Nanoscale Reality + CPU/GPU Scaling Benchmark.
Validates larshNeuron (16nmFINFET) against Spectre Stage G5 reference thresholds:
  - P6a: 16 nm Pelgrom local mismatch (N=30 chips):
         * 60-cell f0 / K_VCO dispersion & 26T diff pair raw vs 1-scalar V_BL trim (K=2, K=5)
         * Zero-cal 13T Mod-6 K=4 dot & D=16 I/Q VSA recall (30/30)
         * 52T C4_square annealed 2:1 SHIL Max-Cut (raw R=110k/A=45mV vs hardened R=22k/A=80mV)
         * 5 worst-skew chips online self-healing (52T FDM-MGD & 52T Jeffress-STDP + homeostatic w_coinc)
  - P6b: 10 fF eDRAM C0 retention (27, 55, 85 C; WL in {0, -0.10, -0.18 V}; BL in {0, 0.45 V};
         standby vs active spiking) + passive weight decay auto-cutoff (>3,000x power drop)
  - P6c: Low-VDD speed-energy Pareto (VDD in {0.60, 0.75, 0.90 V}: 13T f0/P/fJ, Het K=4,
         26T diff K=2/K=5, 52T FDM-MGD, and 26T FO=1 Theta-Gamma CFC)
  - P6d: CPU parallelization benchmark vs 16 nm FinFET Spectre (N = 1..4096 neurons)

Optional external Spectre JSON overlay can be enabled via --spectreDataDir
or LARSH_SPECTRE_DATA_DIR. All 9 parity gates run standalone without it.

Outputs:
  - results/p6G5NanoscaleAndScaling.json
  - plots/figP6G5ScalingParity.png
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)
if validationDir not in sys.path:
    sys.path.insert(0, validationDir)

import larshNeuron as ln
from parityUtils import (
    blPhaseLeadCoeffs,
    ensureDirs,
    extractCycleSeries,
    fitMultiFreq,
    loadSpectreJson,
    parseSpectreDataDirArg,
    plotsDir,
    r2Linear,
    saveParityJson,
)

mod6FStim8 = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
mod6FStim4 = [0.8, 2.0, 3.8, 5.0]
mod6FIf90 = 0.30

# Stage G5c per-VDD reference configurations
vddConfigs: Dict[float, Dict[str, Any]] = {
    0.90: {
        "vbias": 0.50, "vDc": 0.60, "vWl": 1.25, "aScHet": 0.020, "aScDiff": 0.025,
        "fStim4": [0.8, 2.0, 3.8, 5.0], "fIf": 0.30, "tWinHet": 10.0,
        "diffK2": [0.7, 1.7], "diffK5": [0.7, 1.3, 2.3, 3.7, 5.3],
        "diffW": 0.80, "diffStDc": 0.65,
        "mgdVbL1": 0.45, "mgdVbL2": 0.50, "mgdStDc": 0.62, "mgdSref": 0.52,
        "mgdWStar": [0.64, 0.52, 0.54, 0.66], "mgdWInit": [0.50, 0.66, 0.66, 0.50],
        "mgdFLive": 0.40, "mgdFPert": [1.1, 1.7, 2.3, 3.7],
        "cfcVbMid": 0.485, "cfcVbAmp": 0.035, "cfcStDc": 0.65, "cfcW": 0.80,
        "cfcTSlot": 1.10, "cfcFGamma": [1.0, 3.0, 5.0, 7.0], "cfcAFm": 0.008,
    },
    0.75: {
        "vbias": 0.46, "vDc": 0.54, "vWl": 1.15, "aScHet": 0.016, "aScDiff": 0.020,
        "fStim4": [0.8, 2.0, 3.8, 5.0], "fIf": 0.30, "tWinHet": 10.0,
        "diffK2": [0.6, 1.4], "diffK5": [0.5, 1.1, 1.7, 2.7, 3.7],
        "diffW": 0.72, "diffStDc": 0.58,
        "mgdVbL1": 0.42, "mgdVbL2": 0.46, "mgdStDc": 0.56, "mgdSref": 0.47,
        "mgdWStar": [0.58, 0.48, 0.50, 0.60], "mgdWInit": [0.46, 0.60, 0.60, 0.46],
        "mgdFLive": 0.30, "mgdFPert": [0.9, 1.3, 1.9, 2.9],
        "cfcVbMid": 0.445, "cfcVbAmp": 0.030, "cfcStDc": 0.58, "cfcW": 0.72,
        "cfcTSlot": 1.10, "cfcFGamma": [1.0, 3.0, 5.0, 7.0], "cfcAFm": 0.007,
    },
    0.60: {
        "vbias": 0.43, "vDc": 0.50, "vWl": 1.05, "aScHet": 0.014, "aScDiff": 0.016,
        "fStim4": [0.4, 1.0, 1.9, 2.5], "fIf": 0.15, "tWinHet": 20.0,
        "diffK2": [0.4, 1.0], "diffK5": [0.4, 0.8, 1.4, 2.2, 3.0],
        "diffW": 0.62, "diffStDc": 0.52,
        "mgdVbL1": 0.39, "mgdVbL2": 0.43, "mgdStDc": 0.50, "mgdSref": 0.42,
        "mgdWStar": [0.54, 0.44, 0.46, 0.56], "mgdWInit": [0.43, 0.56, 0.56, 0.43],
        "mgdFLive": 0.20, "mgdFPert": [0.6, 0.9, 1.4, 2.1],
        "cfcVbMid": 0.415, "cfcVbAmp": 0.025, "cfcStDc": 0.52, "cfcW": 0.65,
        "cfcTSlot": 2.10, "cfcFGamma": [0.5, 1.5, 2.5, 3.5], "cfcAFm": 0.006,
    },
}


def _buildImdLists(primes, fMaxGhz: float = 24.0):
    kTones = len(primes)
    fundHz = [f * 1e9 for f in primes]
    candImd2, candImd3 = [], []
    for i in range(kTones):
        candImd2.append(2.0 * primes[i] * 1e9)
        candImd3.append(3.0 * primes[i] * 1e9)
        for j in range(i + 1, kTones):
            candImd2.append(abs(primes[j] - primes[i]) * 1e9)
            candImd2.append((primes[j] + primes[i]) * 1e9)
            candImd3.append(abs(2.0 * primes[i] - primes[j]) * 1e9)
            candImd3.append(abs(2.0 * primes[j] - primes[i]) * 1e9)
    imd2Hz, imd3Hz, used = [], [], list(fundHz)
    for fc in candImd2:
        if 0.05e9 < fc < fMaxGhz * 1e9 and all(abs(fc - u) > 0.04e9 for u in used):
            imd2Hz.append(fc)
            used.append(fc)
    for fc in candImd3:
        if 0.05e9 < fc < fMaxGhz * 1e9 and all(abs(fc - u) > 0.04e9 for u in used):
            imd3Hz.append(fc)
            used.append(fc)
    return fundHz, imd2Hz, imd3Hz


def _evalSinadPair(tP, fP, tN, fN, primes, aSc: float, fMaxGhz: float = 24.0):
    kTones = len(primes)
    weights = [1.0, 0.85, 0.70, 0.55, 0.45][:kTones]
    fundHz, imd2Hz, imd3Hz = _buildImdLists(primes, fMaxGhz=fMaxGhz)
    allHz = fundHz + imd2Hz + imd3Hz
    n2 = len(imd2Hz)

    if len(tP) < 25 or len(tN) < 25:
        return None

    dcP, cp, sp, ap = fitMultiFreq(tP, fP, allHz)
    dcN, cn, sn, an = fitMultiFreq(tN, fN, allHz)
    ad = 0.5 * np.hypot(cp - cn, sp - sn)

    def _model(ts, dcVal, cc, sc):
        y = np.full_like(ts, dcVal)
        for j, fh in enumerate(allHz):
            ang = 2.0 * np.pi * fh * ts
            y += cc[j] * np.cos(ang) + sc[j] * np.sin(ang)
        return y

    rp = fP - _model(tP, dcP, cp, sp)
    rn = fN - _model(tN, dcN, cn, sn)
    resS = float(np.sqrt(np.mean(rp ** 2)))
    tLo = max(float(tP[0]), float(tN[0]))
    tHi = min(float(tP[-1]), float(tN[-1]))
    m = (tP >= tLo) & (tP <= tHi)
    rnOnP = np.interp(tP[m], tN, rn)
    rd = 0.5 * (rp[m] - rnOnP)
    resD = float(np.sqrt(np.mean(rd ** 2))) if len(rd) else resS

    fS, i2S, i3S = ap[:kTones], ap[kTones:kTones + n2], ap[kTones + n2:]
    fD, i2D, i3D = ad[:kTones], ad[kTones:kTones + n2], ad[kTones + n2:]

    spS = float(np.sum(0.5 * fS ** 2))
    npS = float(np.sum(0.5 * i2S ** 2) + np.sum(0.5 * i3S ** 2)) + resS * resS
    sinadS = 10.0 * math.log10(max(spS, 1e-18) / max(npS, 1e-18))

    spD = float(np.sum(0.5 * fD ** 2))
    npD = float(np.sum(0.5 * i2D ** 2) + np.sum(0.5 * i3D ** 2)) + resD * resD
    sinadD = 10.0 * math.log10(max(spD, 1e-18) / max(npD, 1e-18))

    mI2S = float(np.max(i2S)) if len(i2S) else 0.0
    mI2D = float(np.max(i2D)) if len(i2D) else 0.0
    suppDb = 20.0 * math.log10(max(mI2S, 1e-9) / max(mI2D, 1e-9))

    c2P = float(cp[kTones]) if n2 > 0 else 0.0
    c2N = float(cn[kTones]) if n2 > 0 else 0.0
    return {
        "f0_p": dcP,
        "f0_n": dcN,
        "kvco_p": float(fS[0] / max(weights[0] * aSc, 1e-9)),
        "kvco_n": float(an[0] / max(weights[0] * aSc, 1e-9)),
        "sinad_single_dB": sinadS,
        "sinad_diff_dB": sinadD,
        "gain_dB": sinadD - sinadS,
        "imd2_supp_dB": suppDb,
        "c2_err": c2P - c2N,
    }


def _sampleChipMismatches(nChips: int, nNeurons: int, baseSeed: int = 12345) -> List[np.ndarray]:
    """Generate deterministic per-chip [nNeurons, 8] Pelgrom mismatch arrays."""
    proc = ln.getProcess("16nmFINFET")
    chips = []
    for cid in range(nChips):
        c = ln.Circuit(process=proc, vdd=0.90)
        for j in range(nNeurons):
            c.addStimulus(f"s{j}", 0.5)
            c.addNeuron(f"N{j}", inp=f"s{j}", out=f"o{j}", vDram=0.7)
        chips.append(c.applyPelgromMismatch(seed=baseSeed + 101 * cid))
    return chips


def _calibrateHmix(
    fStimGhz,
    fIfGhz: float,
    vdd: float = 0.90,
    vbias: float = 0.50,
    vDc: float = 0.60,
    vWl: float = 1.25,
    aCal: float = 0.014,
    tWinNs: float = 10.0,
    dt: float = 0.25e-12,
):
    fStim = np.array(fStimGhz, dtype=np.float64) * 1e9
    fIf = fIfGhz * 1e9
    c = ln.Circuit(process="16nmFINFET", vdd=vdd, dynamicDram=True)
    for k, fk in enumerate(fStim):
        fb = fk + fIf
        c.addStimulus(f"s{k}", lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t))
        c.addNeuron(
            f"C{k}",
            inp=f"s{k}",
            out=f"o{k}",
            vDram=vDc,
            vbias=vbias,
            vWl=vWl,
            vBl=lambda t, f=fb: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
    tStop = (1.1 + tWinNs) * 1e-9
    res = c.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)
    mags, phs = np.empty(len(fStim)), np.empty(len(fStim))
    f0s, sws, ps = [], [], []
    tW0, tW1 = 1.0e-9, (1.0 + tWinNs) * 1e-9
    for k, fk in enumerate(fStim):
        cs = extractCycleSeries(res.t, res.y[:, k, ln.idxVout], tW0, tW1)
        dcVal, ac, bs, mg = fitMultiFreq(cs["tMid"], cs["fInstGhz"], [fIf, fk, fk + fIf])
        mags[k] = float(mg[0])
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
        f0s.append(dcVal)
        sws.append(cs["swingMeanV"])
        m = (res.t >= tW0) & (res.t <= tW1)
        ps.append(float(np.mean(res.iVdd[m, k])) * vdd * 1e6)
    return mags / max(float(mags[0]), 1e-12), phs, float(np.mean(f0s)), float(np.mean(sws)), float(np.mean(ps))


def _walshRow(idx: int, bits: int) -> np.ndarray:
    n = 1 << bits
    return np.array([-1.0 if (bin(idx & j).count("1") & 1) else 1.0 for j in range(n)], dtype=np.float64)


def _computePlvAndPhase(eA, eB, tM0: float, tM1: float, nGrid: int = 600):
    ea = eA[(eA >= tM0) & (eA <= tM1)]
    eb = eB[(eB >= tM0) & (eB <= tM1)]
    if len(ea) < 5 or len(eb) < 5:
        return 0.0, 0.0
    tLo = max(float(ea[0]), float(eb[0]))
    tHi = min(float(ea[-1]), float(eb[-1]))
    if tHi <= tLo:
        return 0.0, 0.0
    tg = np.linspace(tLo, tHi, nGrid)
    pa = np.interp(tg, ea, 2.0 * np.pi * np.arange(len(ea), dtype=np.float64))
    pb = np.interp(tg, eb, 2.0 * np.pi * np.arange(len(eb), dtype=np.float64))
    z = np.mean(np.exp(1j * (pa - pb)))
    return float(np.abs(z)), float(np.degrees(np.angle(z)))


def _build52tMgdCircuit(weights, epsVec, hMag, hPh, cfg, vdd: float = 0.90, mm=None):
    c = ln.Circuit(process="16nmFINFET", vdd=vdd, dynamicDram=True)
    fLive = cfg["mgdFLive"] * 1e9
    fPert = [f * 1e9 for f in cfg["mgdFPert"]]
    aLive = 0.045 * (vdd / 0.90)
    stDc = cfg["mgdStDc"]
    c.addStimulus("x0", lambda t: stDc + aLive * np.cos(2.0 * np.pi * fLive * t))
    c.addStimulus("x1", lambda t: stDc + aLive * np.sin(2.0 * np.pi * fLive * t))

    def _makeBl(idx: int):
        w0 = float(weights[idx])
        ep = float(epsVec[idx])
        if abs(ep) <= 1e-9:
            return w0
        sc = 1.0 / max(float(hMag[idx]), 0.15)
        acK, bsK = blPhaseLeadCoeffs(ep, 0.0, float(hPh[idx]), scale=sc)
        fk = fPert[idx]
        return lambda t, w=w0, ac=acK, bs=bsK, f=fk: w + ac * np.cos(2.0 * np.pi * f * t) + bs * np.sin(2.0 * np.pi * f * t)

    wl = cfg["vWl"]
    c.addNeuron("H0", inp="x0", out="oh0", vDram=float(weights[0]), vbias=cfg["mgdVbL1"], vWl=wl, vBl=_makeBl(0))
    c.addNeuron("H1", inp="x1", out="oh1", vDram=float(weights[1]), vbias=cfg["mgdVbL1"], vWl=wl, vBl=_makeBl(1))

    sref = cfg["mgdSref"]
    c.addRcNode("syn0", cGndF=2.5e-15, rBiasOhm=60e3, vRef=sref, v0=sref)
    c.addRcNode("syn1", cGndF=2.5e-15, rBiasOhm=60e3, vRef=sref, v0=sref)
    c.connectToRc("H0", "syn0", rOhm=24e3)
    c.connectToRc("H1", "syn0", rOhm=48e3)
    c.connectToRc("H0", "syn1", rOhm=48e3)
    c.connectToRc("H1", "syn1", rOhm=24e3)

    c.addNeuron("O0", inp="syn0", out="oo0", vDram=float(weights[2]), vbias=cfg["mgdVbL2"], vWl=wl, vBl=_makeBl(2))
    c.addNeuron("O1", inp="syn1", out="oo1", vDram=float(weights[3]), vbias=cfg["mgdVbL2"], vWl=wl, vBl=_makeBl(3))
    if mm is not None:
        c.setMismatch(mm)
    return c


def _calBlCapH(freqsHz, vdd: float = 0.90, vDc: float = 0.60, vWl: float = 1.25, vbias: float = 0.50, dt: float = 0.25e-12):
    aCal = 0.010
    c = ln.Circuit(process="16nmFINFET", vdd=vdd, dynamicDram=True)
    for k, fk in enumerate(freqsHz):
        c.addStimulus(f"s{k}", vDc)
        c.addNeuron(
            f"C{k}",
            inp=f"s{k}",
            out=f"o{k}",
            vDram=vDc,
            vbias=vbias,
            vWl=vWl,
            vBl=lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
    res = c.simulate(tStop=6.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    mags, phs = np.empty(len(freqsHz)), np.empty(len(freqsHz))
    m = res.t >= 1.0e-9
    tm = res.t[m]
    for k, fk in enumerate(freqsHz):
        _, ac, bs, mg = fitMultiFreq(tm, res.y[m, k, ln.idxVcap], [fk])
        mags[k] = float(mg[0]) / aCal
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
    return mags, phs


def _extractMgdTraj(res, vdd: float, tW0: float = 1.0e-9, tW1: float = 11.0e-9):
    cs0 = extractCycleSeries(res.t, res.y[:, 2, ln.idxVout], tW0 - 0.1e-9, tW1 + 0.1e-9)
    cs1 = extractCycleSeries(res.t, res.y[:, 3, ln.idxVout], tW0 - 0.1e-9, tW1 + 0.1e-9)
    nG = 400
    tg = tW0 + np.arange(nG, dtype=np.float64) * 25.0e-12
    y0 = np.interp(tg, cs0["tMid"], cs0["fInstGhz"]) if len(cs0["tMid"]) >= 4 else np.zeros(nG)
    y1 = np.interp(tg, cs1["tMid"], cs1["fInstGhz"]) if len(cs1["tMid"]) >= 4 else np.zeros(nG)
    m = (res.t >= tW0) & (res.t <= tW1)
    pUw = float(np.mean(np.sum(res.iVdd[m], axis=1))) * float(vdd) * 1e6
    return tg, y0, y1, pUw


def _trainMgdBatch(mmList, cfg, vdd: float = 0.90, nEpochs: int = 15, dt: float = 0.25e-12):
    """Train 52T FDM-MGD chips in parallel via simulateEnsemble."""
    fPert = [f * 1e9 for f in cfg["mgdFPert"]]
    fLive = cfg["mgdFLive"] * 1e9
    hMag, hPh = _calBlCapH(fPert, vdd=vdd, vDc=cfg["vDc"], vWl=cfg["vWl"], vbias=cfg["vbias"], dt=dt)
    rTh = 1.0 / (1.0 / 24e3 + 1.0 / 48e3 + 1.0 / 60e3)
    synLag = [
        float(np.arctan(2.0 * np.pi * fPert[0] * rTh * 2.5e-15)),
        float(np.arctan(2.0 * np.pi * fPert[1] * rTh * 2.5e-15)),
        0.0,
        0.0,
    ]
    synInv = [
        float(np.hypot(1.0, 2.0 * np.pi * fPert[0] * rTh * 2.5e-15)),
        float(np.hypot(1.0, 2.0 * np.pi * fPert[1] * rTh * 2.5e-15)),
        1.0,
        1.0,
    ]

    tStop = 11.2e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    rStar = _build52tMgdCircuit(cfg["mgdWStar"], [0, 0, 0, 0], hMag, hPh, cfg, vdd=vdd, mm=None).simulate(
        tStop=tStop, dt=dt, backend="numba", recordStride=4
    )
    tg, tgtY0, tgtY1, _ = _extractMgdTraj(rStar, vdd, tW0, tW1)
    tgtRms = float(np.sqrt(0.5 * (np.mean(tgtY0 ** 2) + np.mean(tgtY1 ** 2))))

    nB = len(mmList)
    ws = [np.array(cfg["mgdWInit"], dtype=np.float64) for _ in range(nB)]
    mV = [np.zeros(4) for _ in range(nB)]
    vV = [np.zeros(4) for _ in range(nB)]
    epsV = 0.010 if vdd >= 0.70 else 0.008
    lr = 0.032 if vdd >= 0.85 else 0.025
    wLo = 0.42 if vdd >= 0.85 else 0.36
    wHi = 0.86 if vdd >= 0.85 else (0.76 if vdd >= 0.70 else 0.68)
    fitF = fPert + [fLive, 2.0 * fLive]

    hist: List[List[Any]] = [[] for _ in range(nB)]
    pLast = [0.0] * nB
    for ep in range(nEpochs + 1):
        circs = [_build52tMgdCircuit(ws[b], [epsV] * 4, hMag, hPh, cfg, vdd=vdd, mm=mmList[b]) for b in range(nB)]
        resL = ln.simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)
        for b, res in enumerate(resL):
            _, y0, y1, pUw = _extractMgdTraj(res, vdd, tW0, tW1)
            lT = 0.5 * ((y0 - tgtY0) ** 2 + (y1 - tgtY1) ** 2)
            lMean = float(np.mean(lT))
            nrmsePct = 100.0 * math.sqrt(lMean) / max(tgtRms, 1e-9)
            hist[b].append((lMean, nrmsePct))
            pLast[b] = pUw
            if ep < nEpochs:
                _, lc, ls, _ = fitMultiFreq(tg, lT, fitF)
                grads = np.array(
                    [(lc[k] * math.cos(synLag[k]) + ls[k] * math.sin(synLag[k])) * synInv[k] / epsV for k in range(4)]
                )
                tStep = ep + 1
                mV[b] = 0.60 * mV[b] + 0.40 * grads
                vV[b] = 0.85 * vV[b] + 0.15 * (grads ** 2)
                mHat = mV[b] / (1.0 - 0.60 ** tStep)
                vHat = vV[b] / (1.0 - 0.85 ** tStep)
                lrEp = lr * (0.90 ** max(0, ep - 5))
                step = np.clip(-lrEp * mHat / (np.sqrt(vHat) + 1e-3), -0.045, 0.045)
                ws[b] = np.clip(ws[b] + step, wLo, wHi)
    out = []
    for b in range(nB):
        l0, nr0 = hist[b][0]
        lf, nrf = hist[b][-1]
        dropPct = 100.0 * (l0 - lf) / max(l0, 1e-9)
        out.append({
            "init_nrmse_pct": nr0,
            "final_nrmse_pct": nrf,
            "loss_drop_pct": dropPct,
            "p_52T_uW": pLast[b],
            "loss_hist": [x[0] for x in hist[b]],
        })
    return out


def _build52tJeffressMc(w0, w1, wc, wo, lagPs, mm=None, vTh1: float = 0.44, vTh2: float = 0.22):
    fIn = 25.0e9
    dly0 = 0.30e-9
    dly1 = dly0 + lagPs * 1e-12
    c = ln.Circuit(process="16nmFINFET", vdd=0.90)
    c.addStimulus("st_dc", 0.50)
    c.addNeuron("XD0", inp="st_dc", out="dly0", vDram=float(w0), vbias=0.50)
    c.addNeuron("XD1", inp="st_dc", out="dly1", vDram=float(w1), vbias=0.50)
    c.addAcInjection(
        "XD0", "v1", lambda t: np.where(t >= dly0, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly0)), 0.0), rOhm=30e3, cF=20e-15
    )
    c.addAcInjection(
        "XD1", "v1", lambda t: np.where(t >= dly1, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly1)), 0.0), rOhm=30e3, cF=20e-15
    )
    c.addRcNode("ms0", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("ms1", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("bus_1", cGndF=0.08e-15, rBiasOhm=60e3, vRef=vTh1, v0=vTh1)
    c.connectToRc("XD0", "ms0", cF=10e-15)
    c.connectToRc("XD1", "ms1", cF=10e-15)
    c.connectToRc("ms0", "bus_1", rOhm=65e3)
    c.connectToRc("ms1", "bus_1", rOhm=65e3)
    c.addNeuron("XCOINC", inp="bus_1", out="mid_c", vDram=float(wc), vbias=0.50)
    c.addRcNode("st_o", cGndF=0.10e-15, rBiasOhm=100e3, vRef=vTh2, v0=vTh2)
    c.connectToRc("XCOINC", "st_o", cF=6.0e-15)
    c.addNeuron("XOUT", inp="st_o", out="bus_2", vDram=float(wo), vbias=0.50)
    if mm is not None:
        c.setMismatch(mm)
    return c


def _parseJeffressMc(res, tM0: float = 1.6e-9, tM1: float = 3.2e-9):
    tPs = 40.0
    perS = 40.0e-12
    tRef0 = 0.30e-9
    cs0 = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], tM0, tM1, minSwing=0.25)
    cs1 = extractCycleSeries(res.t, res.y[:, 1, ln.idxVout], tM0, tM1, minSwing=0.25)
    e0, e1 = cs0["tCross"], cs1["tCross"]
    if len(e0) >= 5 and len(e1) >= 5:
        z0 = np.mean(np.exp(1j * 2.0 * np.pi * ((e0 - tRef0) / perS)))
        z1 = np.mean(np.exp(1j * 2.0 * np.pi * ((e1 - tRef0) / perS)))
        dAng = float(np.angle(z1 * np.conj(z0)))
        dtArr = (dAng / (2.0 * np.pi)) * tPs
    else:
        dtArr = float("nan")
    m = (res.t >= tM0) & (res.t <= tM1)
    vB2 = res.y[m, 3, ln.idxVout]
    swB2 = float(np.max(vB2) - np.min(vB2)) if len(vB2) else 0.0
    return dtArr, swB2


def runP6aPelgromMc() -> Dict[str, Any]:
    print("\nP6a: Stage G5a Pelgrom Local Mismatch & Online Self-Healing (N=30 Chips)")
    dt = 0.25e-12
    nMc = 30
    chips2 = _sampleChipMismatches(nMc, 2, baseSeed=12345)
    chips4 = _sampleChipMismatches(nMc, 4, baseSeed=22345)

    # G5a1: 60-cell dispersion and 26T diff pair raw vs 1-scalar V_BL trim (K=2, K=5)
    g5a1Out: Dict[str, Any] = {}
    cellF0s, cellKvcos = [], []
    df0K2 = [0.0] * nMc
    tStopD = 11.2e-9
    tW0, tW1 = 1.0e-9, 11.0e-9

    for kTones, primes, aSc in ((2, [0.7, 1.7], 0.025), (5, [0.7, 1.3, 2.3, 3.7, 5.3], 0.015)):
        weights = [1.0, 0.85, 0.70, 0.55, 0.45][:kTones]
        wP = 0.80

        def _makeStim(sgn: float):
            def _fn(t):
                y = np.full_like(t, 0.65, dtype=np.float64)
                for mI, fG in enumerate(primes):
                    y += sgn * weights[mI] * aSc * np.cos(2.0 * np.pi * fG * 1e9 * t)
                return y
            return _fn

        # 0.5 ps strobe (recordStride=2 at dt=0.25 ps)
        cRaw = ln.Circuit(process="16nmFINFET", vdd=0.90)
        cRaw.addStimulus("st_p", _makeStim(+1.0))
        cRaw.addStimulus("st_n", _makeStim(-1.0))
        mm60 = np.zeros((2 * nMc, 8), dtype=np.float64)
        for cid in range(nMc):
            cRaw.addNeuron(f"P{cid}", inp="st_p", out=f"op{cid}", vDram=wP, vbias=0.50)
            cRaw.addNeuron(f"N{cid}", inp="st_n", out=f"on{cid}", vDram=wP, vbias=0.50)
            mm60[2 * cid] = chips2[cid][0]
            mm60[2 * cid + 1] = chips2[cid][1]
        cRaw.setMismatch(mm60)
        rRaw = cRaw.simulate(tStop=tStopD, dt=dt, backend="numba", parallel=True, recordStride=2)

        pSeries = []
        rawMets = []
        wN1 = np.empty(nMc)
        for cid in range(nMc):
            csp = extractCycleSeries(rRaw.t, rRaw.y[:, 2 * cid, ln.idxVout], tW0, tW1, hystFrac=0.25)
            csn = extractCycleSeries(rRaw.t, rRaw.y[:, 2 * cid + 1, ln.idxVout], tW0, tW1, hystFrac=0.25)
            pSeries.append((csp["tMid"], csp["fInstGhz"]))
            met = _evalSinadPair(csp["tMid"], csp["fInstGhz"], csn["tMid"], csn["fInstGhz"], primes, aSc)
            rawMets.append(met)
            if kTones == 2:
                cellF0s.extend([met["f0_p"], met["f0_n"]])
                cellKvcos.extend([met["kvco_p"], met["kvco_n"]])
                df0K2[cid] = abs(met["f0_p"] - met["f0_n"])
            dw0 = float(np.clip((met["f0_p"] - met["f0_n"]) / 130.0, -0.10, 0.10))
            if abs(dw0) < 0.008:
                dw0 = 0.015 if met["c2_err"] >= 0 else -0.015
            wN1[cid] = float(np.clip(wP + dw0, 0.62, 0.98))

        def _evalXnBatch(wVec):
            cN = ln.Circuit(process="16nmFINFET", vdd=0.90)
            cN.addStimulus("st_n", _makeStim(-1.0))
            mmN = np.zeros((nMc, 8), dtype=np.float64)
            for cid in range(nMc):
                cN.addNeuron(f"N{cid}", inp="st_n", out=f"on{cid}", vDram=float(wVec[cid]), vbias=0.50)
                mmN[cid] = chips2[cid][1]
            cN.setMismatch(mmN)
            rN = cN.simulate(tStop=tStopD, dt=dt, backend="numba", parallel=True, recordStride=2)
            outM = []
            for cid in range(nMc):
                csn = extractCycleSeries(rN.t, rN.y[:, cid, ln.idxVout], tW0, tW1, hystFrac=0.25)
                tp, fp = pSeries[cid]
                outM.append(_evalSinadPair(tp, fp, csn["tMid"], csn["fInstGhz"], primes, aSc))
            return outM

        # 1-scalar V_BL secant trim on c2_err
        m1 = _evalXnBatch(wN1)
        wN2 = np.empty(nMc)
        for cid in range(nMc):
            dc2 = m1[cid]["c2_err"] - rawMets[cid]["c2_err"]
            if abs(dc2) > 1e-6:
                wN2[cid] = float(np.clip(wP - rawMets[cid]["c2_err"] * (wN1[cid] - wP) / dc2, 0.58, 1.02))
            else:
                wN2[cid] = wN1[cid]
        m2 = _evalXnBatch(wN2)

        bestTrim = [max([rawMets[cid], m1[cid], m2[cid]], key=lambda d: d["sinad_diff_dB"]) for cid in range(nMc)]
        s13 = [m["sinad_single_dB"] for m in rawMets]
        srw = [m["sinad_diff_dB"] for m in rawMets]
        strim = [m["sinad_diff_dB"] for m in bestTrim]
        i2Rw = [m["imd2_supp_dB"] for m in rawMets]
        i2Tr = [m["imd2_supp_dB"] for m in bestTrim]
        g5a1Out[f"K{kTones}"] = {
            "n_chips": nMc,
            "sinad_13t_mean_dB": float(np.mean(s13)),
            "sinad_26t_raw_mean_dB": float(np.mean(srw)),
            "sinad_26t_raw_min_dB": float(np.min(srw)),
            "sinad_26t_trim_mean_dB": float(np.mean(strim)),
            "sinad_26t_trim_std_dB": float(np.std(strim, ddof=1)),
            "sinad_26t_trim_min_dB": float(np.min(strim)),
            "imd2_supp_raw_mean_dB": float(np.mean(i2Rw)),
            "imd2_supp_trim_mean_dB": float(np.mean(i2Tr)),
            "pct_above_35dB_trim": float(100.0 * sum(1 for x in strim if x >= 35.0) / nMc),
        }
        print(
            f"  G5a1 K={kTones} (N=30): 13T={np.mean(s13):.2f} | 26T_raw={np.mean(srw):.2f} (min {np.min(srw):.1f}) "
            f"-> 26T_trim={np.mean(strim):.2f} dB (min {np.min(strim):.1f}, IMD2={np.mean(i2Tr):.1f} dB)"
        )

    f0Arr = np.array(cellF0s)
    kvArr = np.array(cellKvcos)
    g5a1Out["cell_60_dispersion"] = {
        "f0_mean_GHz": float(np.mean(f0Arr)),
        "f0_std_GHz": float(np.std(f0Arr, ddof=1)),
        "f0_cv_pct": float(100.0 * np.std(f0Arr, ddof=1) / np.mean(f0Arr)),
        "kvco_mean_GHz_per_V": float(np.mean(kvArr)),
        "kvco_std_GHz_per_V": float(np.std(kvArr, ddof=1)),
        "kvco_cv_pct": float(100.0 * np.std(kvArr, ddof=1) / np.mean(kvArr)),
    }
    print(
        f"  G5a1 60-cell Dispersion: f0={np.mean(f0Arr):.2f} +/- {np.std(f0Arr, ddof=1):.2f} GHz "
        f"(CV={g5a1Out['cell_60_dispersion']['f0_cv_pct']:.2f}%, Spectre 3.36%), "
        f"K_VCO CV={g5a1Out['cell_60_dispersion']['kvco_cv_pct']:.2f}% (Spectre 8.88%)"
    )

    # G5a2: Zero-cal 13T Mod-6 K=4 dot and D=16 I/Q VSA recall (N=30 chips)
    hm8, hp8, _, _, _ = _calibrateHmix(mod6FStim8, mod6FIf90, vdd=0.90, vbias=0.50, vDc=0.60, vWl=1.25, dt=dt)
    fIfHz = mod6FIf90 * 1e9
    fSt4 = np.array(mod6FStim4) * 1e9
    fBl4 = fSt4 + fIfHz
    dotPairs = [
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
        ([0.8, -0.5, 0.9, -0.4], [0.9, -0.6, 0.5, -0.2]),
        ([-0.7, 0.9, -0.6, 0.8], [0.8, -0.7, 0.6, -0.5]),
    ]
    aDot = 0.020
    cDot = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for pidx, (xv, _) in enumerate(dotPairs):
        def _sx(t, x=xv):
            y = np.full_like(t, 0.60, dtype=np.float64)
            for k in range(4):
                y += aDot * x[k] * np.cos(2.0 * np.pi * fSt4[k] * t)
            return y
        cDot.addStimulus(f"sd_{pidx}", _sx)
    mmDot = np.zeros((nMc * 6, 8), dtype=np.float64)
    for cid in range(nMc):
        for pidx, (_, wv) in enumerate(dotPairs):
            def _wb(t, w=wv):
                y = np.full_like(t, 0.60, dtype=np.float64)
                for k in range(4):
                    acK, bsK = blPhaseLeadCoeffs(aDot * w[k], 0.0, hp8[k], scale=1.0 / max(hm8[k], 0.15))
                    y += acK * np.cos(2.0 * np.pi * fBl4[k] * t) + bsK * np.sin(2.0 * np.pi * fBl4[k] * t)
                return y
            idx = cid * 6 + pidx
            cDot.addNeuron(f"D_{cid}_{pidx}", inp=f"sd_{pidx}", out=f"od_{idx}", vDram=0.60, vbias=0.50, vWl=1.25, vBl=_wb)
            mmDot[idx] = chips2[cid][0]
    cDot.setMismatch(mmDot)
    rDot = cDot.simulate(tStop=11.1e-9, dt=dt, backend="numba", parallel=True, recordStride=4)

    fitDot = [fIfHz] + list(fSt4) + list(fBl4)
    dotR2s, dotB2s, dotGains = [], [], []
    trues6 = np.array([sum(x[k] * w[k] for k in range(4)) for x, w in dotPairs])
    for cid in range(nMc):
        meas = []
        for pidx in range(6):
            cs = extractCycleSeries(rDot.t, rDot.y[:, cid * 6 + pidx, ln.idxVout], 1.0e-9, 11.0e-9)
            _, ac, _, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitDot)
            meas.append(float(ac[0]))
        r2C, _, _ = r2Linear(trues6, np.array(meas))
        fs = 0.5 * (abs(meas[2]) + abs(meas[3]))
        dotR2s.append(r2C)
        dotB2s.append(100.0 * abs(meas[0]) / max(fs, 1e-9))
        dotGains.append((meas[2] - meas[3]) / 8.0)

    # Zero-cal D=16 I/Q VSA (30 chips x 4 candidates = 120 uncoupled neurons)
    roleIds, fillIds = [8, 9, 10, 11], [1, 5, 9, 13]
    rVecs = [_walshRow(i, 4) for i in roleIds]
    vVecs = [_walshRow(i, 4) for i in fillIds]
    mVec = sum(0.5 * rVecs[m] * vVecs[m] for m in range(4))
    aQ, aM = 0.0085, 0.0095
    fSt8 = np.array(mod6FStim8) * 1e9
    fBl8 = fSt8 + fIfHz

    def _blVsa(t):
        y = np.full_like(t, 0.60, dtype=np.float64)
        for k in range(8):
            acK, bsK = blPhaseLeadCoeffs(aM * mVec[k], aM * mVec[k + 8], hp8[k], scale=1.0 / max(hm8[k], 0.15))
            ang = 2.0 * np.pi * fBl8[k] * t
            y += acK * np.cos(ang) + bsK * np.sin(ang)
        return y

    cVsa = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for rI in range(4):
        for cI in range(4):
            qv = rVecs[rI] * vVecs[cI]

            def _sq(t, q=qv):
                y = np.full_like(t, 0.60, dtype=np.float64)
                for k in range(8):
                    ang = 2.0 * np.pi * fSt8[k] * t
                    y += aQ * (q[k] * np.cos(ang) + q[k + 8] * np.sin(ang))
                return y

            cVsa.addStimulus(f"sv_{rI}_{cI}", _sq)
    mmVsa = np.zeros((nMc * 4, 8), dtype=np.float64)
    for cid in range(nMc):
        rI = cid % 4
        for cI in range(4):
            idx = cid * 4 + cI
            cVsa.addNeuron(f"V_{cid}_{cI}", inp=f"sv_{rI}_{cI}", out=f"ov_{idx}", vDram=0.60, vbias=0.50, vWl=1.25, vBl=_blVsa)
            mmVsa[idx] = chips2[cid][0]
    cVsa.setMismatch(mmVsa)
    rVsa = cVsa.simulate(tStop=11.1e-9, dt=dt, backend="numba", parallel=True, recordStride=4)

    fitVsa = [fIfHz] + list(fSt8) + list(fBl8)
    vsaHits, vsaMargins = 0, []
    for cid in range(nMc):
        rI = cid % 4
        scores = []
        for cI in range(4):
            cs = extractCycleSeries(rVsa.t, rVsa.y[:, cid * 4 + cI, ln.idxVout], 1.0e-9, 11.0e-9)
            _, ac, _, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitVsa)
            scores.append(abs(float(ac[0])))
        mv = scores[rI]
        dm = max(scores[j] for j in range(4) if j != rI)
        if mv > dm:
            vsaHits += 1
        vsaMargins.append(20.0 * math.log10(max(mv, 1e-9) / max(dm, 1e-9)))

    g5a2Out = {
        "n_chips": nMc,
        "dot_r2_mean": float(np.mean(dotR2s)),
        "dot_r2_min": float(np.min(dotR2s)),
        "dot_bias_x2_mean_pct": float(np.mean(dotB2s)),
        "dot_gain_cv_pct": float(100.0 * np.std(dotGains, ddof=1) / abs(np.mean(dotGains))),
        "vsa16_recall_count": vsaHits,
        "vsa16_margin_mean_dB": float(np.mean(vsaMargins)),
        "vsa16_margin_min_dB": float(np.min(vsaMargins)),
    }
    print(
        f"  G5a2 Zero-Cal MC (N=30): Dot R2={g5a2Out['dot_r2_mean']:.5f} (min {g5a2Out['dot_r2_min']:.5f}, "
        f"x2={g5a2Out['dot_bias_x2_mean_pct']:.3f}%) | D=16 VSA={vsaHits}/30, "
        f"margin={g5a2Out['vsa16_margin_mean_dB']:.2f} dB (min {g5a2Out['vsa16_margin_min_dB']:.2f} dB)"
    )

    # G5a3: 52T C4_square annealed 2:1 SHIL Max-Cut under mismatch (N=30: raw vs strong)
    cF0 = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cF0.addStimulus("s", 0.90)
    cF0.addNeuron("N0", inp="s", out="o0", vDram=0.70, vbias=0.50)
    rF0 = cF0.simulate(tStop=2.0e-9, dt=dt, backend="numba", recordStride=4)
    f0Shil = extractCycleSeries(rF0.t, rF0.y[:, 0, ln.idxV1], 0.5e-9, 2.0e-9)["fMeanGhz"]
    fShilHz = 2.0 * f0Shil * 1e9
    t0S = 1.0 / (f0Shil * 1e9)
    edgesC4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
    tStopC4, tR0, tR1, tM0, tM1 = 10.5e-9, 3.0e-9, 6.5e-9, 7.5e-9, 10.3e-9

    g5a3Out: Dict[str, Any] = {}
    for reg, rOhm, aShil in (("raw_R110k_A45", 110e3, 0.045), ("strong_R22k_A80", 22e3, 0.080)):
        circsC4 = []
        for cid in range(nMc):
            rng = np.random.default_rng(7000 + 31 * cid)
            dlys = rng.uniform(0.0, t0S, size=4)
            vddFn = lambda t, ash=aShil: 0.90 + ash * np.clip((t - tR0) / (tR1 - tR0), 0.0, 1.0) * np.sin(2.0 * np.pi * fShilHz * t)
            c4 = ln.Circuit(process="16nmFINFET", vdd=vddFn)
            for i in range(4):
                c4.addStimulus(f"s{i}", lambda t, d=float(0.4e-9 + dlys[i]): np.where(t >= d, 0.90, 0.0))
                c4.addNeuron(f"X{i}", inp=f"s{i}", out=f"o{i}", vDram=0.70, vbias=0.50)
            for (u, v) in edgesC4:
                c4.addAcCoupler(f"X{u}", "v1", f"X{v}", "v2", rOhm=rOhm, cF=20e-15)
                c4.addAcCoupler(f"X{u}", "v2", f"X{v}", "v1", rOhm=rOhm, cF=20e-15)
            c4.setMismatch(chips4[cid])
            circsC4.append(c4)
        resC4 = ln.simulateEnsemble(circsC4, tStop=tStopC4, dt=dt, recordStride=8)
        gsCnt, minPlvs, maxBerrs = 0, [], []
        for res in resC4:
            ed = [extractCycleSeries(res.t, res.y[:, i, ln.idxV1], 1.5e-9, tStopC4, minSwing=0.10)["tCross"] for i in range(4)]
            spins, plvs, berrs = [1], [], []
            for i in range(1, 4):
                plv, dphi = _computePlvAndPhase(ed[0], ed[i], tM0, tM1)
                plvs.append(plv)
                if abs(dphi) <= 90.0:
                    spins.append(1)
                    berrs.append(abs(dphi))
                else:
                    spins.append(-1)
                    berrs.append(abs(180.0 - abs(dphi)))
            cutV = sum(1 for (u, v) in edgesC4 if spins[u] != spins[v])
            if cutV == 4:
                gsCnt += 1
            minPlvs.append(min(plvs))
            maxBerrs.append(max(berrs))
        g5a3Out[reg] = {
            "n_chips": nMc,
            "gs_count": gsCnt,
            "gs_yield_pct": 100.0 * gsCnt / nMc,
            "min_plv_mean": float(np.mean(minPlvs)),
            "max_bin_err_mean_deg": float(np.mean(maxBerrs)),
            "max_bin_err_worst_deg": float(np.max(maxBerrs)),
        }
        print(
            f"  G5a3 C4 SHIL {reg:15s}: GS={gsCnt}/30 ({100.0 * gsCnt / nMc:.1f}%), "
            f"min_PLV={np.mean(minPlvs):.4f}, max_bin_err={np.mean(maxBerrs):.2f} deg (worst {np.max(maxBerrs):.1f} deg)"
        )

    # G5a4: 5 worst-skew chips online self-healing (52T FDM-MGD & 52T Jeffress-STDP)
    worstIds = sorted(range(nMc), key=lambda i: df0K2[i], reverse=True)[:5]
    worstMms = [chips4[i] for i in worstIds]

    mgdHeal = _trainMgdBatch(worstMms, vddConfigs[0.90], vdd=0.90, nEpochs=15, dt=dt)
    for k, cid in enumerate(worstIds):
        mgdHeal[k]["chip_id"] = cid
    mgdMeanDrop = float(np.mean([r["loss_drop_pct"] for r in mgdHeal]))
    mgdMaxNrmse = float(np.max([r["final_nrmse_pct"] for r in mgdHeal]))
    print(
        f"  G5a4 52T FDM-MGD Self-Healing (5 worst chips): mean drop={mgdMeanDrop:.2f}%, "
        f"max final NRMSE={mgdMaxNrmse:.2f}% (Spectre: 99.31%, 2.40%)"
    )

    vTh1Mc = 0.310
    vTh2Mc = 0.210
    w0J = [0.72] * 5
    w1J = [0.72] * 5
    wcJ = [0.68] * 5
    woJ = [0.74] * 5
    etaJ = [0.025] * 5
    prevDtJ: List[Optional[float]] = [None] * 5
    initDtJ = [0.0] * 5
    finalJ: List[Dict[str, Any]] = [{} for _ in range(5)]

    for ep in range(13):
        circsJ = []
        for k in range(5):
            circsJ.append(_build52tJeffressMc(w0J[k], w1J[k], wcJ[k], woJ[k], -6.0, mm=worstMms[k], vTh1=vTh1Mc, vTh2=vTh2Mc))
            circsJ.append(_build52tJeffressMc(w0J[k], w1J[k], wcJ[k], woJ[k], +6.0, mm=worstMms[k], vTh1=vTh1Mc, vTh2=vTh2Mc))
        resJ = ln.simulateEnsemble(circsJ, tStop=3.2e-9, dt=dt, recordStride=4)
        for k in range(5):
            dtArr, swT = _parseJeffressMc(resJ[2 * k])
            _, swD = _parseJeffressMc(resJ[2 * k + 1])
            contrast = 20.0 * math.log10(max(swT, 1e-4) / max(swD, 1e-4))
            if ep == 0:
                initDtJ[k] = dtArr
            finalJ[k] = {
                "chip_id": worstIds[k],
                "init_dt_ps": float(initDtJ[k]),
                "final_dt_ps": float(dtArr),
                "final_sw_tgt_V": float(swT),
                "final_sw_dis_V": float(swD),
                "final_contrast_dB": float(contrast),
            }
            if ep < 12 and np.isfinite(dtArr):
                if prevDtJ[k] is not None and (dtArr * prevDtJ[k] < 0.0):
                    etaJ[k] *= 0.45
                prevDtJ[k] = dtArr
                dw = float(np.clip(etaJ[k] * dtArr, -0.07, 0.07))
                w0J[k] = float(np.clip(w0J[k] - dw, 0.49, 0.95))
                w1J[k] = float(np.clip(w1J[k] + dw, 0.49, 0.95))
                if abs(dtArr) < 1.5:
                    if swD > 0.05:
                        wcJ[k] = max(0.35, wcJ[k] - (0.06 if swD > 0.25 else 0.03))
                    elif swT < 0.55:
                        wcJ[k] = min(0.98, wcJ[k] + (0.08 if swT < 0.08 else 0.05))
                        if wcJ[k] >= 0.90 and swT < 0.40:
                            woJ[k] = min(0.98, woJ[k] + 0.06)

    jeffTimingPass = sum(1 for r in finalJ if np.isfinite(r["final_dt_ps"]) and abs(r["final_dt_ps"]) < 0.25)
    jeffReadoutPass = sum(1 for r in finalJ if r["final_contrast_dB"] >= 12.0 and r["final_sw_tgt_V"] >= 0.10)
    jeffMaxDt = max(abs(r["final_dt_ps"]) for r in finalJ if np.isfinite(r["final_dt_ps"]))
    print(
        f"  G5a4 52T Jeffress-STDP Self-Healing (5 worst chips): timing={jeffTimingPass}/5 "
        f"(max|dt|={jeffMaxDt:.3f} ps), readout={jeffReadoutPass}/5, "
        f"contrasts={[round(r['final_contrast_dB'], 1) for r in finalJ]} dB"
    )

    return {
        "G5a1_26T_diff_trim": g5a1Out,
        "G5a2_13T_dot_vsa": g5a2Out,
        "G5a3_C4_SHIL": g5a3Out,
        "G5a4_Self_Healing": {
            "fdm_mgd_chips": mgdHeal,
            "fdm_mgd_mean_drop_pct": mgdMeanDrop,
            "fdm_mgd_max_final_nrmse_pct": mgdMaxNrmse,
            "jeffress_chips": finalJ,
            "jeffress_timing_pass_count": jeffTimingPass,
            "jeffress_readout_pass_count": jeffReadoutPass,
            "jeffress_max_abs_dt_ps": float(jeffMaxDt),
        },
    }


def runP6bEdramRetention() -> Dict[str, Any]:
    print("\nP6b: Stage G5b 10 fF eDRAM Retention (27/55/85 C) & Auto-Cutoff")
    c0F = 10.0e-15
    vInit = 0.90
    qIc = np.array([0.90, 0.90, 0.62, 0.756, 0.0, 0.0, 0.0, vInit], dtype=np.float64)

    keyPts: Dict[str, Any] = {}
    standbyCombos = [
        (0.0, 0.0), (-0.10, 0.0), (-0.18, 0.0),
        (0.0, 0.45), (-0.10, 0.45),
    ]
    activeCombos = [(0.0, 0.0), (-0.10, 0.0)]

    for tempC in (27, 55, 85):
        proc = ln.getProcess("16nmFINFET").withOverrides(tempC=float(tempC))
        cSb = ln.Circuit(process=proc, vdd=0.90, dynamicDram=True, enableGidl=True)
        cSb.addStimulus("st0", 0.0)
        for k, (wl, bl) in enumerate(standbyCombos):
            cSb.addNeuron(f"S{k}", inp="st0", out=f"o{k}", vDram=vInit, vbias=0.50, vWl=wl, vBl=bl, ic=qIc.copy())
        rSb = cSb.simulate(tStop=120.0e-9, dt=0.5e-12, backend="numba", parallel=True, recordStride=200)
        mA = int(np.argmin(np.abs(rSb.t - 15.0e-9)))
        mB = int(np.argmin(np.abs(rSb.t - 115.0e-9)))
        dtAb = float(rSb.t[mB] - rSb.t[mA])
        for k, (wl, bl) in enumerate(standbyCombos):
            va = float(rSb.y[mA, k, ln.idxVcap])
            vb = float(rSb.y[mB, k, ln.idxVcap])
            dvDt = (va - vb) / dtAb
            iPa = c0F * dvDt * 1e12
            tauUs = ((vInit - bl) / max(dvDt, 1e-9)) * 1e6 if bl == 0.0 else (vInit / max(dvDt, 1e-9)) * 1e6
            t1pctUs = (0.01 * vInit / max(dvDt, 1e-9)) * 1e6
            keyPts[f"T{tempC}_WL{wl}_BL{bl}_standby"] = {
                "i_leak_pA": float(iPa),
                "tau_us": float(tauUs),
                "t_1pct_us": float(t1pctUs),
            }

        cAc = ln.Circuit(process=proc, vdd=0.90, dynamicDram=True, enableGidl=True)
        cAc.addStimulus("st1", 0.65)
        for k, (wl, bl) in enumerate(activeCombos):
            cAc.addNeuron(f"A{k}", inp="st1", out=f"oa{k}", vDram=vInit, vbias=0.50, vWl=wl, vBl=bl, ic=qIc.copy())
        rAc = cAc.simulate(tStop=80.0e-9, dt=0.5e-12, backend="numba", parallel=True, recordStride=20)
        win1 = (rAc.t >= 10.0e-9) & (rAc.t <= 20.0e-9)
        win2 = (rAc.t >= 70.0e-9) & (rAc.t <= 80.0e-9)
        for k, (wl, bl) in enumerate(activeCombos):
            v1M = float(np.mean(rAc.y[win1, k, ln.idxVcap]))
            v2M = float(np.mean(rAc.y[win2, k, ln.idxVcap]))
            dvDt = (v1M - v2M) / 60.0e-9
            iPa = c0F * dvDt * 1e12
            tauUs = (vInit / max(dvDt, 1e-9)) * 1e6
            t1pctUs = (0.01 * vInit / max(dvDt, 1e-9)) * 1e6
            keyPts[f"T{tempC}_WL{wl}_BL{bl}_active"] = {
                "i_leak_pA": float(iPa),
                "tau_us": float(tauUs),
                "t_1pct_us": float(t1pctUs),
            }

    gidlTurnover27 = keyPts["T27_WL-0.18_BL0.0_standby"]["i_leak_pA"] > keyPts["T27_WL-0.1_BL0.0_standby"]["i_leak_pA"]
    bl45Boost85 = keyPts["T85_WL0.0_BL0.0_standby"]["i_leak_pA"] / max(keyPts["T85_WL0.0_BL0.45_standby"]["i_leak_pA"], 1e-9)
    actDeltas = []
    for tempC in (27, 55, 85):
        for wl in (0.0, -0.1):
            ia = keyPts[f"T{tempC}_WL{wl}_BL0.0_active"]["i_leak_pA"]
            isb = keyPts[f"T{tempC}_WL{wl}_BL0.0_standby"]["i_leak_pA"]
            actDeltas.append(100.0 * abs(ia - isb) / max(isb, 1e-9))
    maxActDeltaPct = float(max(actDeltas))

    print(
        f"  27C WL=0/-0.10/-0.18 (BL=0): {keyPts['T27_WL0.0_BL0.0_standby']['i_leak_pA']:.1f} / "
        f"{keyPts['T27_WL-0.1_BL0.0_standby']['i_leak_pA']:.1f} / "
        f"{keyPts['T27_WL-0.18_BL0.0_standby']['i_leak_pA']:.1f} pA (GIDL turnover={gidlTurnover27})"
    )
    print(
        f"  85C WL=0 BL=0 vs BL=0.45   : {keyPts['T85_WL0.0_BL0.0_standby']['i_leak_pA']:.1f} vs "
        f"{keyPts['T85_WL0.0_BL0.45_standby']['i_leak_pA']:.1f} pA "
        f"(BL=0.45 boost={bl45Boost85:.2f}x, Spectre 8.18x I / 10.95x tau)"
    )
    print(f"  Active vs Standby max delta: {maxActDeltaPct:.2f}%")

    # Passive weight decay auto-cutoff sweep (0.90 -> 0.15 V)
    vGridAct = [0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35]
    vGridSlp = [0.30, 0.25, 0.20, 0.15]
    cCutA = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cCutA.addStimulus("st", 0.65)
    for k, vc in enumerate(vGridAct):
        cCutA.addNeuron(f"CA{k}", inp="st", out=f"oa{k}", vDram=vc, vbias=0.50)
    rCutA = cCutA.simulate(tStop=4.0e-9, dt=0.25e-12, backend="numba", parallel=True, recordStride=4)

    cCutS = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cCutS.addStimulus("st", 0.65)
    for k, vc in enumerate(vGridSlp):
        cCutS.addNeuron(f"CS{k}", inp="st", out=f"os{k}", vDram=vc, vbias=0.50)
    rCutS = cCutS.simulate(tStop=40.0e-9, dt=0.50e-12, backend="numba", parallel=True, recordStride=20)

    cutoffRows = []
    mCa = (rCutA.t >= 1.5e-9) & (rCutA.t <= 4.0e-9)
    for k, vc in enumerate(vGridAct):
        cs = extractCycleSeries(rCutA.t, rCutA.y[:, k, ln.idxVout], 1.5e-9, 4.0e-9, minSwing=0.10)
        pUw = float(np.mean(rCutA.iVdd[mCa, k])) * 0.90 * 1e6
        cutoffRows.append({"v_cap_V": vc, "rate_GHz": cs["fMeanGhz"], "swing_V": cs["swingMeanV"], "p_uW": pUw, "p_nW": pUw * 1e3})
    mCs = (rCutS.t >= 5.0e-9) & (rCutS.t <= 40.0e-9)
    for k, vc in enumerate(vGridSlp):
        cs = extractCycleSeries(rCutS.t, rCutS.y[:, k, ln.idxVout], 5.0e-9, 40.0e-9, minSwing=0.10)
        pUw = float(np.mean(rCutS.iVdd[mCs, k])) * 0.90 * 1e6
        cutoffRows.append({"v_cap_V": vc, "rate_GHz": cs["fMeanGhz"], "swing_V": cs["swingMeanV"], "p_uW": pUw, "p_nW": pUw * 1e3})

    pActUw = cutoffRows[0]["p_uW"]
    pSlpNw = cutoffRows[-1]["p_nW"]
    ratioCut = (pActUw * 1e3) / max(pSlpNw, 1e-6)
    print(f"  Auto-Cutoff (0.90 -> 0.15 V): {pActUw:.2f} uW -> {pSlpNw:.2f} nW (ratio={ratioCut:.1f}x, Spectre 6471x)")

    return {
        "key_points_V90": keyPts,
        "gidl_turnover_27C": gidlTurnover27,
        "bl45_boost_85C_ratio": float(bl45Boost85),
        "active_vs_standby_max_delta_pct": maxActDeltaPct,
        "auto_cutoff_sweep": cutoffRows,
        "auto_cutoff_active_uW": float(pActUw),
        "auto_cutoff_sleep_nW": float(pSlpNw),
        "power_cutoff_ratio": float(ratioCut),
    }


def runP6cLowVddPareto() -> Dict[str, Any]:
    print("\nP6c: Stage G5c VDD = 0.60 / 0.75 / 0.90 V Speed-Energy Pareto")
    dt = 0.25e-12
    pareto: Dict[str, Any] = {}
    dotPairs = [
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
        ([0.8, -0.5, 0.9, -0.4], [0.9, -0.6, 0.5, -0.2]),
        ([-0.7, 0.9, -0.6, 0.8], [0.8, -0.7, 0.6, -0.5]),
    ]
    trues6 = np.array([sum(x[k] * w[k] for k in range(4)) for x, w in dotPairs])

    cfcMat = np.array([
        [+0.90, -0.60, +0.40, -0.85],
        [-0.75, +0.85, -0.50, +0.65],
        [+0.55, +0.45, -0.90, -0.35],
        [-0.40, -0.80, +0.75, +0.95],
    ], dtype=np.float64)

    for vdd in (0.60, 0.75, 0.90):
        cfg = vddConfigs[vdd]
        tWin = cfg["tWinHet"]
        hm4, hp4, f013, sw13, p13 = _calibrateHmix(
            cfg["fStim4"],
            cfg["fIf"],
            vdd=vdd,
            vbias=cfg["vbias"],
            vDc=cfg["vDc"],
            vWl=cfg["vWl"],
            aCal=cfg["aScHet"] * 0.7,
            tWinNs=tWin,
            dt=dt,
        )
        fjSp = p13 / max(f013, 1e-6)

        # 13T Mod-6 K=4 heterodyne dot
        fIfHz = cfg["fIf"] * 1e9
        fSt4 = np.array(cfg["fStim4"]) * 1e9
        fBl4 = fSt4 + fIfHz
        aH = cfg["aScHet"]
        cH = ln.Circuit(process="16nmFINFET", vdd=vdd, dynamicDram=True)
        for pidx, (xv, wv) in enumerate(dotPairs):
            def _sx(t, x=xv):
                y = np.full_like(t, cfg["vDc"], dtype=np.float64)
                for k in range(4):
                    y += aH * x[k] * np.cos(2.0 * np.pi * fSt4[k] * t)
                return y

            def _wb(t, w=wv):
                y = np.full_like(t, cfg["vDc"], dtype=np.float64)
                for k in range(4):
                    acK, bsK = blPhaseLeadCoeffs(aH * w[k], 0.0, hp4[k], scale=1.0 / max(hm4[k], 0.15))
                    y += acK * np.cos(2.0 * np.pi * fBl4[k] * t) + bsK * np.sin(2.0 * np.pi * fBl4[k] * t)
                return y

            cH.addStimulus(f"s{pidx}", _sx)
            cH.addNeuron(f"H{pidx}", inp=f"s{pidx}", out=f"o{pidx}", vDram=cfg["vDc"], vbias=cfg["vbias"], vWl=cfg["vWl"], vBl=_wb)
        rH = cH.simulate(tStop=(1.1 + tWin) * 1e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
        measH = []
        fitH = [fIfHz] + list(fSt4) + list(fBl4)
        for pidx in range(6):
            cs = extractCycleSeries(rH.t, rH.y[:, pidx, ln.idxVout], 1.0e-9, (1.0 + tWin) * 1e-9, hystFrac=0.25)
            _, ac, _, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitH)
            measH.append(float(ac[0]))
        hetR2, _, _ = r2Linear(trues6, np.array(measH))
        fsH = 0.5 * (abs(measH[2]) + abs(measH[3]))
        hetX2Pct = 100.0 * abs(measH[0]) / max(fsH, 1e-9)

        # 26T diff pair K=2 and K=5 (0.5 ps strobe)
        diffRes: Dict[int, Any] = {}
        for kT, prm in ((2, cfg["diffK2"]), (5, cfg["diffK5"])):
            wts = [1.0, 0.85, 0.70, 0.55, 0.45][:kT]
            aD = cfg["aScDiff"] if kT == 2 else 0.60 * cfg["aScDiff"]
            cD = ln.Circuit(process="16nmFINFET", vdd=vdd)
            for sgn, nm in ((+1.0, "P"), (-1.0, "N")):
                def _sd(t, sg=sgn):
                    y = np.full_like(t, cfg["diffStDc"], dtype=np.float64)
                    for mI, fg in enumerate(prm):
                        y += sg * wts[mI] * aD * np.cos(2.0 * np.pi * fg * 1e9 * t)
                    return y
                cD.addStimulus(f"s_{nm}", _sd)
                cD.addNeuron(nm, inp=f"s_{nm}", out=f"o_{nm}", vDram=cfg["diffW"], vbias=cfg["vbias"])
            rD = cD.simulate(tStop=11.2e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
            csp = extractCycleSeries(rD.t, rD.y[:, 0, ln.idxVout], 1.0e-9, 11.0e-9, hystFrac=0.25)
            csn = extractCycleSeries(rD.t, rD.y[:, 1, ln.idxVout], 1.0e-9, 11.0e-9, hystFrac=0.25)
            diffRes[kT] = _evalSinadPair(
                csp["tMid"], csp["fInstGhz"], csn["tMid"], csn["fInstGhz"], prm, aD,
                fMaxGhz=min(24.0, 12.0 * (vdd / 0.90) + 12.0),
            )

        # 52T FDM-MGD 15-epoch closed-loop training
        mgdR = _trainMgdBatch([None], cfg, vdd=vdd, nEpochs=15, dt=dt)[0]

        # 26T FO=1 Theta-Gamma CFC (4x4 = 16 items)
        tSlot = cfg["cfcTSlot"] * 1e-9
        guard = 0.05e-9
        tInt = tSlot - 2.0 * guard
        t0C = 1.0e-9
        tTheta = 4.0 * tSlot
        fTheta = 1.0 / tTheta
        fGam = [f * 1e9 for f in cfg["cfcFGamma"]]
        aFm = cfg["cfcAFm"]

        def _cfcStim(t):
            y = np.full_like(t, cfg["cfcStDc"], dtype=np.float64)
            for s in range(4):
                ts0 = t0C + s * tSlot
                ts1 = ts0 + tSlot
                tref = ts0 + guard
                win = 0.5 * (np.tanh((t - ts0) / 12e-12) - np.tanh((t - ts1) / 12e-12))
                tones = np.zeros_like(t)
                for k in range(4):
                    tones += (aFm * cfcMat[s, k]) * np.cos(2.0 * np.pi * fGam[k] * (t - tref))
                y += win * tones
            return y

        cCfc = ln.Circuit(process="16nmFINFET", vdd=vdd)
        cCfc.addStimulus("st", _cfcStim)
        vbFn = lambda t: cfg["cfcVbMid"] + np.where(t >= t0C, cfg["cfcVbAmp"] * np.cos(2.0 * np.pi * fTheta * (t - t0C)), 0.0)
        cCfc.addNeuron("X0", inp="st", out="bus", vDram=cfg["cfcW"], vbias=vbFn)
        cCfc.addNeuron("X1", inp="bus", out="o1", vDram=cfg["cfcW"], vbias=cfg["vbias"])
        rCfc = cCfc.simulate(tStop=t0C + tTheta + 0.25e-9, dt=dt, backend="numba", recordStride=4)
        csC = extractCycleSeries(rCfc.t, rCfc.y[:, 0, ln.idxVout], t0C - 0.05e-9, t0C + tTheta + 0.05e-9, hystFrac=0.25)
        mP = (rCfc.t >= t0C) & (rCfc.t <= t0C + tTheta)
        pCfcUw = float(np.mean(np.sum(rCfc.iVdd[mP], axis=1))) * vdd * 1e6

        truesC, measC = [], []
        for s in range(4):
            ti0 = t0C + s * tSlot + guard
            ti1 = ti0 + tInt
            ms = (csC["tMid"] >= ti0) & (csC["tMid"] <= ti1)
            _, cc, _, _ = fitMultiFreq(csC["tMid"][ms], csC["fInstGhz"][ms], fGam, tPhaseRef=ti0)
            for k in range(4):
                truesC.append(float(cfcMat[s, k]))
                measC.append(float(cc[k]))
        tcA, mcA = np.array(truesC), np.array(measC)
        slopeC = float(np.dot(tcA, mcA) / max(np.dot(tcA, tcA), 1e-18))
        predsC = mcA / slopeC
        cfcR2, _, _ = r2Linear(tcA, predsC)
        cfcNrmse = 100.0 * float(np.sqrt(np.mean((predsC - tcA) ** 2))) / 2.0
        thruC = 16.0 / (tTheta * 1e9)
        fjItem = (pCfcUw * (tTheta * 1e9)) / 16.0

        tag = f"VDD_{int(round(vdd * 100)):03d}"
        pareto[tag] = {
            "vdd_V": vdd,
            "f0_13T_GHz": f013,
            "sw_13T_V": sw13,
            "p_13T_uW": p13,
            "fj_per_spike": fjSp,
            "het_k4_r2": hetR2,
            "het_x2_bias_pct": hetX2Pct,
            "diff_k2_sinad_dB": diffRes[2]["sinad_diff_dB"],
            "diff_k5_sinad_dB": diffRes[5]["sinad_diff_dB"],
            "diff_k2_imd2_supp_dB": diffRes[2]["imd2_supp_dB"],
            "mgd_loss_drop_pct": mgdR["loss_drop_pct"],
            "mgd_final_nrmse_pct": mgdR["final_nrmse_pct"],
            "mgd_p_52T_uW": mgdR["p_52T_uW"],
            "cfc_item_r2": cfcR2,
            "cfc_nrmse_pct": cfcNrmse,
            "cfc_throughput_Gitems_s": thruC,
            "cfc_fj_per_item": fjItem,
        }
        print(
            f"  VDD={vdd:.2f}V: f0={f013:.2f}G, P={p13:.2f}uW ({fjSp:.3f} fJ/sp) | "
            f"Het R2={hetR2:.5f} | Diff K2/K5={diffRes[2]['sinad_diff_dB']:.1f}/{diffRes[5]['sinad_diff_dB']:.1f} dB | "
            f"MGD drop={mgdR['loss_drop_pct']:.2f}% ({mgdR['final_nrmse_pct']:.2f}%) | "
            f"CFC R2={cfcR2:.5f} ({cfcNrmse:.2f}%, {fjItem:.2f} fJ/item)"
        )

    pRed13 = pareto["VDD_090"]["p_13T_uW"] / max(pareto["VDD_060"]["p_13T_uW"], 1e-9)
    pRed52 = pareto["VDD_090"]["mgd_p_52T_uW"] / max(pareto["VDD_060"]["mgd_p_52T_uW"], 1e-9)
    pareto["power_reduction_090_to_060_13T"] = float(pRed13)
    pareto["power_reduction_090_to_060_52T_MGD"] = float(pRed52)
    print(f"  0.90 -> 0.60 V Power Reduction: 13T={pRed13:.2f}x (Spectre 4.73x), 52T MGD={pRed52:.2f}x (Spectre 5.21x)")
    return pareto


def runP6dScalingBenchmark() -> Dict[str, Any]:
    print("\nP6d: CPU & GPU Parallelization Benchmark vs 16 nm FinFET Spectre")
    try:
        import torch
        hasTorch = True
        cudaAvail = bool(torch.cuda.is_available())
        torchVer = str(torch.__version__)
    except ImportError:
        hasTorch = False
        cudaAvail = False
        torchVer = "unavailable"
    cpuCores = os.cpu_count() or 1
    dt = 0.25e-12

    cW = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cW.addStimulus("s0", 0.65)
    cW.addNeuron("N0", inp="s0", out="o0", vDram=0.75, vbias=0.50)
    warmList = [("numba", False), ("numba", True), ("numpy", False)]
    if hasTorch:
        warmList.append(("torch", False))
    for bk, par in warmList:
        cW.simulate(tStop=0.05e-9, dt=dt, backend=bk, parallel=par, recordStride=4)
    cW.simulate(tStop=0.05e-9, dt=0.20e-12, method="rk4", backend="numba", parallel=True, recordStride=4)

    def _buildUncoupled(nCount: int):
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        ws = np.linspace(0.55, 0.85, nCount)
        c.addStimulus("s_all", 0.65)
        for i in range(nCount):
            c.addNeuron(f"N{i}", inp="s_all", out=f"o{i}", vDram=float(ws[i]), vbias=0.50)
        return c

    nsList = [1, 16, 64, 256, 1024, 4096]
    rows = []
    # Single-core 16 nm Spectre baseline: 4x4 array (16 neurons, 10 ns) in 33.4 s (4.790 ns-neuron / wall-s)
    spectre4x4RateNsS = 160.0 / 33.4

    for nCount in nsList:
        c = _buildUncoupled(nCount)
        tNbp = 2.0e-9 if nCount <= 1024 else 1.0e-9
        t0 = time.perf_counter()
        _ = c.simulate(tStop=tNbp, dt=dt, backend="numba", parallel=True, recordStride=4)
        wNbp = time.perf_counter() - t0
        rateNbp = (nCount * (tNbp * 1e9)) / max(wNbp, 1e-9)

        tRk4 = 2.0e-9 if nCount <= 1024 else 1.0e-9
        t0 = time.perf_counter()
        _ = c.simulate(tStop=tRk4, dt=0.20e-12, method="rk4", backend="numba", parallel=True, recordStride=4)
        wRk4 = time.perf_counter() - t0
        rateRk4 = (nCount * (tRk4 * 1e9)) / max(wRk4, 1e-9)

        tNb1 = 2.0e-9 if nCount <= 256 else (0.25e-9 if nCount == 1024 else 0.05e-9)
        t0 = time.perf_counter()
        rNb1 = c.simulate(tStop=tNb1, dt=dt, backend="numba", parallel=False, recordStride=4)
        wNb1 = time.perf_counter() - t0
        rateNb1 = (nCount * (tNb1 * 1e9)) / max(wNb1, 1e-9)

        rateNp, maxDiffNp = None, None
        if nCount <= 1024:
            tNp = 1.0e-9 if nCount <= 64 else (0.20e-9 if nCount == 256 else 0.05e-9)
            t0 = time.perf_counter()
            rNp = c.simulate(tStop=tNp, dt=dt, backend="numpy", parallel=False, recordStride=4)
            wNp = time.perf_counter() - t0
            rateNp = (nCount * (tNp * 1e9)) / max(wNp, 1e-9)
            nCmp = min(len(rNp.t), len(rNb1.t))
            maxDiffNp = float(np.max(np.abs(rNp.y[:nCmp] - rNb1.y[:nCmp])))

        rateTh, maxDiffTh = None, None
        if hasTorch and nCount <= 1024:
            tTh = 0.5e-9 if nCount <= 64 else (0.10e-9 if nCount == 256 else 0.04e-9)
            t0 = time.perf_counter()
            rTh = c.simulate(tStop=tTh, dt=dt, backend="torch", device="cpu", recordStride=4)
            wTh = time.perf_counter() - t0
            rateTh = (nCount * (tTh * 1e9)) / max(wTh, 1e-9)
            nCmp = min(len(rTh.t), len(rNb1.t))
            maxDiffTh = float(np.max(np.abs(rTh.y[:nCmp] - rNb1.y[:nCmp])))

        spVsSpec = rateNbp / spectre4x4RateNsS
        spRk4Spec = rateRk4 / spectre4x4RateNsS
        rows.append({
            "N": nCount,
            "numba_par_ns_per_s": rateNbp,
            "numba_rk4_par_ns_per_s": rateRk4,
            "numba_1t_ns_per_s": rateNb1,
            "numpy_ns_per_s": rateNp,
            "torch_cpu_ns_per_s": rateTh,
            "par_vs_1t_speedup": rateNbp / max(rateNb1, 1e-9),
            "speedup_vs_spectre_1core": spVsSpec,
            "rk4_speedup_vs_spectre_1core": spRk4Spec,
            "max_diff_np_nb_V": maxDiffNp,
            "max_diff_th_nb_V": maxDiffTh,
        })
        npStr = f"{rateNp:5.2f}" if rateNp is not None else "  N/A"
        thStr = f"{rateTh:5.2f}" if rateTh is not None else "  N/A"
        print(
            f"  N={nCount:4d}: TRBDF2-Par={rateNbp:7.1f} ({spVsSpec:5.1f}x) | "
            f"RK4-Par={rateRk4:7.1f} ({spRk4Spec:5.1f}x Spectre 1C) | "
            f"1T={rateNb1:5.1f} | NP={npStr} | TH={thStr}"
        )

    ensRows = []
    for batchN in (1, 30, 64):
        circsE = []
        for _ in range(batchN):
            ce = ln.Circuit(process="16nmFINFET", vdd=0.90)
            ce.addStimulus("s", 0.90)
            for j in range(4):
                ce.addNeuron(f"X{j}", inp="s", out=f"o{j}", vDram=0.70, vbias=0.50)
            for (u, v) in ((0, 1), (1, 2), (2, 3), (3, 0)):
                ce.addAcCoupler(f"X{u}", "v1", f"X{v}", "v2", rOhm=50e3, cF=20e-15)
            circsE.append(ce)
        tE = 2.0e-9
        t0 = time.perf_counter()
        _ = ln.simulateEnsemble(circsE, tStop=tE, dt=dt, recordStride=4)
        we = time.perf_counter() - t0
        rateE = (batchN * 4 * (tE * 1e9)) / max(we, 1e-9)
        ensRows.append({
            "B_circuits": batchN,
            "total_neurons": batchN * 4,
            "wall_s": we,
            "ns_neuron_per_s": rateE,
            "speedup_vs_spectre_1core": rateE / spectre4x4RateNsS,
        })
        print(
            f"  Coupled Ensemble B={batchN:2d} x 4N ({batchN * 4:3d}N, 2 ns): "
            f"wall={we:.3f}s -> {rateE:.1f} ns-n/s ({rateE / spectre4x4RateNsS:.1f}x vs Spectre 1C)"
        )

    return {
        "cpu_cores": cpuCores,
        "torch_version": torchVer,
        "cuda_available": cudaAvail,
        "spectre_4x4_1core_ns_per_s": spectre4x4RateNsS,
        "uncoupled_scaling": rows,
        "coupled_ensemble_scaling": ensRows,
    }


def plotP6(
    p6a: Dict[str, Any],
    p6b: Dict[str, Any],
    p6c: Dict[str, Any],
    p6d: Dict[str, Any],
    specG5: Optional[Dict[str, Any]],
) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))

    ax = axes[0, 0]
    cats = ["K=2\n13T", "K=2\n26T Raw", "K=2\n26T Trim", "K=5\n13T", "K=5\n26T Raw", "K=5\n26T Trim"]
    pyV = [
        p6a["G5a1_26T_diff_trim"]["K2"]["sinad_13t_mean_dB"],
        p6a["G5a1_26T_diff_trim"]["K2"]["sinad_26t_raw_mean_dB"],
        p6a["G5a1_26T_diff_trim"]["K2"]["sinad_26t_trim_mean_dB"],
        p6a["G5a1_26T_diff_trim"]["K5"]["sinad_13t_mean_dB"],
        p6a["G5a1_26T_diff_trim"]["K5"]["sinad_26t_raw_mean_dB"],
        p6a["G5a1_26T_diff_trim"]["K5"]["sinad_26t_trim_mean_dB"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, pyV, w, color="C0", label="Python (N=30 MC)")
    if specG5 is not None:
        spA1 = specG5["sub_tests"]["G5a_Pelgrom_MC"]["G5a1_26T_diff_trim"]
        spV = [
            spA1["K2"]["sinad_13t_mean_dB"], spA1["K2"]["sinad_26t_raw_mean_dB"], spA1["K2"]["sinad_26t_trim_mean_dB"],
            spA1["K5"]["sinad_13t_mean_dB"], spA1["K5"]["sinad_26t_raw_mean_dB"], spA1["K5"]["sinad_26t_trim_mean_dB"],
        ]
        ax.bar(x + w / 2, spV, w, color="crimson", alpha=0.85, label="Spectre (N=30 LocalMC)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Mean SINAD (dB)")
    ax.set_ylim(0, 62)
    ax.set_title("P6a-1: Pelgrom MC 26T Diff Trim (N=30)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    c4Py = [
        p6a["G5a3_C4_SHIL"]["raw_R110k_A45"]["max_bin_err_mean_deg"],
        p6a["G5a3_C4_SHIL"]["strong_R22k_A80"]["max_bin_err_mean_deg"],
    ]
    x2 = np.arange(2)
    ax.bar(x2 - 0.18, c4Py, 0.34, color="C0", label="Python (30/30 GS)")
    maxC4 = max(c4Py)
    if specG5 is not None:
        spC4 = specG5["sub_tests"]["G5a_Pelgrom_MC"]["G5a3_C4_SHIL"]
        c4Sp = [spC4["raw_R110k_A45"]["max_bin_err_mean_deg"], spC4["strong_R22k_A80"]["max_bin_err_mean_deg"]]
        ax.bar(x2 + 0.18, c4Sp, 0.34, color="crimson", alpha=0.85, label="Spectre (30/30 GS)")
        maxC4 = max(maxC4, max(c4Sp))
    ax.set_xticks(x2)
    ax.set_xticklabels(["Raw\n(R=110k, 45mV)", "Hardened\n(R=22k, 80mV)"], fontsize=8.5)
    ax.set_ylabel("Mean Max Binary Phase Error (deg)")
    ax.set_ylim(0, maxC4 * 1.35)
    ax.set_title(f"P6a-2: C4 SHIL Tightening & MGD Heal ({p6a['G5a4_Self_Healing']['fdm_mgd_mean_drop_pct']:.1f}%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 2]
    temps = [27, 55, 85]
    pyWl0 = [p6b["key_points_V90"][f"T{t}_WL0.0_BL0.0_standby"]["i_leak_pA"] for t in temps]
    pyBl45 = [p6b["key_points_V90"][f"T{t}_WL0.0_BL0.45_standby"]["i_leak_pA"] for t in temps]
    ax.semilogy(temps, pyWl0, "o-", lw=2, color="C0", label="Py WL=0, BL=0")
    ax.semilogy(temps, pyBl45, "s-", lw=2, color="C2", label="Py WL=0, BL=0.45V")
    if specG5 is not None:
        spB = specG5["sub_tests"]["G5b_eDRAM_Retention"]["key_points_V90"]
        spWl0 = [spB[f"T{t}_WL0.0_BL0.0_standby"]["i_leak_pA"] for t in temps]
        spBl45 = [spB[f"T{t}_WL0.0_BL0.45_standby"]["i_leak_pA"] for t in temps]
        ax.semilogy(temps, spWl0, "o--", lw=1.6, color="C0", alpha=0.65, label="Sp WL=0, BL=0")
        ax.semilogy(temps, spBl45, "s--", lw=1.6, color="C2", alpha=0.65, label="Sp WL=0, BL=0.45V")
    ax.set_xlabel("Temperature (C)")
    ax.set_ylabel("Initial Leakage I_leak (pA)")
    ax.set_xticks(temps)
    ax.set_ylim(15, 1800)
    ax.set_title(f"P6b: 10 fF eDRAM Retention (BL=0.45V: {p6b['bl45_boost_85C_ratio']:.1f}x @ 85C)")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 0]
    vcs = [r["v_cap_V"] for r in p6b["auto_cutoff_sweep"]]
    pNws = [max(r["p_nW"], 0.1) for r in p6b["auto_cutoff_sweep"]]
    ax.semilogy(vcs, pNws, "o-", lw=2, color="C3", label=f"Python ({p6b['power_cutoff_ratio']:.0f}x cutoff)")
    if specG5 is not None:
        ax.axhline(
            specG5["sub_tests"]["G5b_eDRAM_Retention"]["auto_cutoff_sleep_nW"],
            color="gray",
            ls="--",
            lw=1.3,
            label="Spectre sleep (5.56 nW)",
        )
    ax.invert_xaxis()
    ax.set_xlabel("Decaying DRAM Weight vCap (V)")
    ax.set_ylabel("13T Cell Power (nW)")
    ax.set_title("P6b-2: Passive eDRAM Decay Auto-Sleep")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 1]
    vdds = [0.60, 0.75, 0.90]
    tags = ["VDD_060", "VDD_075", "VDD_090"]
    pyK2 = [p6c[t]["diff_k2_sinad_dB"] for t in tags]
    pyP = [p6c[t]["p_13T_uW"] for t in tags]
    ax.plot(vdds, pyK2, "o-", lw=2, color="C0", label="Py 26T K=2 SINAD (dB)")
    ax2 = ax.twinx()
    ax2.plot(vdds, pyP, "s:", lw=1.8, color="C2", label="Py 13T Power (uW)")
    if specG5 is not None:
        spC = specG5["sub_tests"]["G5c_Low_VDD_Pareto"]
        ax.plot(vdds, [spC[t]["diff_k2_sinad_dB"] for t in tags], "o--", lw=1.6, color="crimson", label="Sp 26T K=2 SINAD (dB)")
        ax2.plot(vdds, [spC[t]["p_13T_uW"] for t in tags], "^:", lw=1.6, color="darkgreen", alpha=0.75, label="Sp 13T Power (uW)")
    ax.set_xlabel("Supply Voltage VDD (V)")
    ax.set_ylabel("26T Diff Pair SINAD (dB)", color="C0")
    ax.set_xticks(vdds)
    ax.set_ylim(28, 66)
    ax2.set_ylabel("13T Active Power (uW)", color="C2")
    ax2.set_ylim(0, 34)
    ax.set_title(f"P6c: Low-VDD Pareto ({p6c['power_reduction_090_to_060_13T']:.2f}x P Drop)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    sc = p6d["uncoupled_scaling"]
    ns = [r["N"] for r in sc]
    ax.loglog(ns, [r["numba_rk4_par_ns_per_s"] for r in sc], "P-", lw=2.2, color="C3", label=f"Numba {p6d['cpu_cores']}T RK4 (0.20ps)")
    ax.loglog(ns, [r["numba_par_ns_per_s"] for r in sc], "o-", lw=2.2, color="C0", label=f"Numba {p6d['cpu_cores']}T TR-BDF2")
    ax.loglog(ns, [r["numba_1t_ns_per_s"] for r in sc], "s-", lw=1.7, color="C1", label="Numba 1T TR-BDF2")
    nsNp = [r["N"] for r in sc if r["numpy_ns_per_s"] is not None]
    ax.loglog(nsNp, [r["numpy_ns_per_s"] for r in sc if r["numpy_ns_per_s"] is not None], "^-", lw=1.5, color="C2", label="NumPy")
    nsTh = [r["N"] for r in sc if r["torch_cpu_ns_per_s"] is not None]
    if nsTh:
        ax.loglog(nsTh, [r["torch_cpu_ns_per_s"] for r in sc if r["torch_cpu_ns_per_s"] is not None], "d-", lw=1.5, color="C4", label="PyTorch CPU (fp64)")
    ax.axhline(p6d["spectre_4x4_1core_ns_per_s"], color="black", ls="--", lw=1.6, label="Spectre 16nm (1-core)")
    ax.set_xlabel("Neuron Count N")
    ax.set_ylabel("Throughput (ns-neuron / wall-sec)")
    ax.set_ylim(0.03, 6e3)
    ax.set_title(
        f"P6d: Parallel Scaling (Peak {max(r['rk4_speedup_vs_spectre_1core'] for r in sc):.0f}x RK4 / "
        f"{max(r['speedup_vs_spectre_1core'] for r in sc):.0f}x TR-BDF2)"
    )
    ax.legend(fontsize=6.8, loc="upper left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        "Stage P6 Parity: 16 nm FinFET Nanoscale Reality (G5a-G5c) & CPU/GPU Scaling Benchmark",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP6G5ScalingParity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    spectreDir = parseSpectreDataDirArg()
    specG5 = loadSpectreJson("Gauntlet_G5_Nanoscale_Reality/g5_summary_report.json", spectreDir)
    p6a = runP6aPelgromMc()
    p6b = runP6bEdramRetention()
    p6c = runP6cLowVddPareto()
    p6d = runP6dScalingBenchmark()

    plotP6(p6a, p6b, p6c, p6d, specG5)

    gates = {
        "p6a_dispersion_cv_realistic": (1.5 <= p6a["G5a1_26T_diff_trim"]["cell_60_dispersion"]["f0_cv_pct"] <= 7.0),
        "p6a_26t_trim_k2_ge_40dB_k5_ge_36dB": (
            p6a["G5a1_26T_diff_trim"]["K2"]["sinad_26t_trim_mean_dB"] >= 40.0
            and p6a["G5a1_26T_diff_trim"]["K5"]["sinad_26t_trim_mean_dB"] >= 36.0
        ),
        "p6a_zerocal_dot_r2_ge_0p99_vsa_30of30": (
            p6a["G5a2_13T_dot_vsa"]["dot_r2_mean"] >= 0.99
            and p6a["G5a2_13T_dot_vsa"]["vsa16_recall_count"] == 30
            and p6a["G5a2_13T_dot_vsa"]["vsa16_margin_min_dB"] >= 15.0
        ),
        "p6a_c4_shil_hardened_30of30_and_tighter": (
            p6a["G5a3_C4_SHIL"]["strong_R22k_A80"]["gs_count"] == 30
            and p6a["G5a3_C4_SHIL"]["strong_R22k_A80"]["max_bin_err_mean_deg"]
            < p6a["G5a3_C4_SHIL"]["raw_R110k_A45"]["max_bin_err_mean_deg"]
        ),
        "p6a_self_healing_mgd_and_jeffress": (
            p6a["G5a4_Self_Healing"]["fdm_mgd_mean_drop_pct"] >= 90.0
            and p6a["G5a4_Self_Healing"]["fdm_mgd_max_final_nrmse_pct"] < 5.0
            and p6a["G5a4_Self_Healing"]["jeffress_timing_pass_count"] == 5
        ),
        "p6b_gidl_turnover_and_bl45_boost": (
            p6b["gidl_turnover_27C"]
            and p6b["bl45_boost_85C_ratio"] >= 5.0
            and p6b["active_vs_standby_max_delta_pct"] <= 12.0
        ),
        "p6b_autocutoff_ratio_gt_3000x": p6b["power_cutoff_ratio"] > 3000.0,
        "p6c_low_vdd_pareto_all_3_rails": (
            3.0 <= p6c["power_reduction_090_to_060_13T"] <= 7.0
            and all(p6c[k]["het_k4_r2"] >= 0.99 for k in ("VDD_060", "VDD_075", "VDD_090"))
            and all(p6c[k]["mgd_loss_drop_pct"] >= 94.0 for k in ("VDD_060", "VDD_075", "VDD_090"))
            and all(p6c[k]["cfc_item_r2"] >= 0.985 for k in ("VDD_060", "VDD_075", "VDD_090"))
        ),
        "p6d_parallel_speedup_and_lockstep": (
            max(r["speedup_vs_spectre_1core"] for r in p6d["uncoupled_scaling"]) >= 40.0
            and max(r["rk4_speedup_vs_spectre_1core"] for r in p6d["uncoupled_scaling"]) >= 120.0
            and all((r["max_diff_np_nb_V"] is None or r["max_diff_np_nb_V"] < 1e-8) for r in p6d["uncoupled_scaling"])
            and all((r["max_diff_th_nb_V"] is None or r["max_diff_th_nb_V"] < 1e-8) for r in p6d["uncoupled_scaling"])
        ),
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P6 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    saveParityJson("p6G5NanoscaleAndScaling.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P6a": p6a,
        "P6b": p6b,
        "P6c": p6c,
        "P6d": p6d,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
