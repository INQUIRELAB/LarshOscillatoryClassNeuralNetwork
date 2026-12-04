#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Gauntlet Stage G5: 16 nm FinFET Spectre nanoscale reality check:
  G5a: 16 nm Pelgrom local mismatch (LocalMCOnly_MOS_MOSCAP, N=30 chips)
       - G5a1: 13T dispersion and 26T differential pair raw vs 1-scalar V_BL trim (K=2, K=5)
       - G5a2: 13T Mod-6 K=4 heterodyne dot product and D=16 I/Q VSA zero-cal recall (N=30)
       - G5a3: 52T C4_square annealed 2:1 SHIL Max-Cut under per-transistor mismatch (N=30)
       - G5a4: Closed-loop online self-healing (52T FDM-MGD and 52T n1-Adler Jeffress-STDP)
  G5b: 10 fF eDRAM C0 physical retention and L2 leakage decay (Algorithm 10)
       - T in {27, 55, 85} C, V_init in {0.50, 0.70, 0.90 V}, WL_hold in {0.00, -0.10, -0.18 V},
         BL_hold in {0.00, 0.45 V}, standby vs active-spiking plus auto-cutoff verification
  G5c: Low-voltage VDD = 0.60 V survivability and speed-vs-energy Pareto
       - VDD in {0.60, 0.75, 0.90 V}: 13T Mod-6 K=4 dot, 26T diff pair, 52T FDM-MGD online
         training, and 26T FO=1 theta-gamma CFC 16-item working memory

Pure Python stdlib (no numpy/scipy dependency).
Audit parameters:
  - reltol=1e-4, strobeperiod=0.5p (FDM/diff/VSA/CFC) and 1p-2p (FDM-MGD/Jeffress/SHIL)
  - 25% cycle hysteresis threshold to prevent ripple double-counting
  - Reproducible per-chip freezing via Spectre montecarlo firstrun=k numruns=1 seed=12345
  - Uncalibrated vs mitigated comparisons with explicit negative controls
"""

from __future__ import annotations

import argparse
import cmath
import csv
import math
import os
import random
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

pdkModelPath = os.environ.get(
    "TSMC_N16_PDK_MODEL",
    "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
)
pdkCornerTt = os.environ.get("TSMC_N16_SECTION_TT", "TTMacro_MOS_MOSCAP")
pdkCornerMc = os.environ.get("TSMC_N16_SECTION_MC", "LocalMCOnly_MOS_MOSCAP")
pdkTt = f'include "{pdkModelPath}" section={pdkCornerTt}'
pdkMc = f'include "{pdkModelPath}" section={pdkCornerMc}'
spectreBin = os.environ.get("SPECTRE_BIN", "spectre")
vWl90 = 1.25
mcSeed = 12345

# Mod-6 IMD2/IMD3-free carrier grid at VDD = 0.90 V (Stages G1a/G4b)
mod6FStim8 = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
mod6FStim4 = [0.8, 2.0, 3.8, 5.0]
mod6FIf90 = 0.30
# Nominal TT H_mix calibration from Stage G4b used for zero-cal MC VSA evaluation
mod6HMixNorm8 = [1.0000, 0.9628, 0.8706, 0.8087, 0.7445, 0.6929, 0.6487, 0.5944]
mod6HMixPh8 = [-7.75, -17.50, -30.52, -37.98, -44.20, -49.55, -54.09, -59.54]

# 13T+1C 16 nm FinFET Larsh neuron subcircuits
subcktDef = """subckt larsh_cell (vdd_rail gnd stim bl wl vbias out cap vgnd n1)
    M0  (net2  n1    vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M3  (net9  net2  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M4  (n1    net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M1  (net2  n1    vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M2  (net9  net2  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M5  (n1    net9  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M6  (out   net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M7  (out   n1    net15    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M8  (net15 net15 gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M9  (net15 vbias gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M10 (vgnd  stim  net10    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M12 (net10 cap   gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M11 (cap   wl    bl       gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    C0  (cap   gnd)  capacitor c=10f
ends larsh_cell

subckt larsh_cell_ring (vdd_rail gnd stim bl wl vbias out cap vgnd n1 net2)
    M0  (net2  n1    vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M3  (net9  net2  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M4  (n1    net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M1  (net2  n1    vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M2  (net9  net2  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M5  (n1    net9  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M6  (out   net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M7  (out   n1    net15    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M8  (net15 net15 gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M9  (net15 vbias gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M10 (vgnd  stim  net10    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M12 (net10 cap   gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M11 (cap   wl    bl       gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    C0  (cap   gnd)  capacitor c=10f
ends larsh_cell_ring
"""


def wrapMcAnalysis(tranCmd: str, mcChip: int | None) -> list[str]:
    """Wrap a transient statement in a single-chip Spectre montecarlo block when mcChip >= 1."""
    if mcChip is None or mcChip <= 0:
        return [tranCmd]
    return [
        f"mc1 montecarlo numruns=1 firstrun={mcChip} seed={mcSeed} variations=mismatch donominal=no savefamilyplots=yes {{",
        f"    {tranCmd}",
        "}",
    ]


def pdkLine(mcChip: int | None) -> str:
    return pdkMc if (mcChip is not None and mcChip > 0) else pdkTt


def runSpectreJob(shardDir: str, netlistText: str, timeoutS: int = 300) -> tuple[str, str]:
    os.makedirs(shardDir, exist_ok=True)
    scsPath = os.path.join(shardDir, "sim.scs")
    rawPath = os.path.join(shardDir, "sim.raw")
    logPath = os.path.join(shardDir, "sim.log")
    with open(scsPath, "w", encoding="utf-8", newline="\n") as f:
        f.write(netlistText)
    lastRc = -1
    for attempt in range(3):
        res = subprocess.run(
            [spectreBin, "-format", "nutascii", "sim.scs", "=log", "sim.log"],
            cwd=shardDir,
            capture_output=True,
            text=True,
            timeout=timeoutS,
        )
        lastRc = res.returncode
        if lastRc == 0 and os.path.isfile(rawPath):
            return rawPath, logPath
        time.sleep(1.0 + attempt)
    tail = ""
    if os.path.isfile(logPath):
        with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
            tail = "\n".join(lf.readlines()[-35:])
    raise RuntimeError(f"Spectre failed in {shardDir} (rc={lastRc}):\n{tail}")


def iterNutasciiBlocks(rawPath: str):
    varNames, nVars, inVars, inVals, cols, buf = [], 0, False, False, None, []
    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Plotname:"):
                if cols is not None and varNames:
                    yield {name: cols[idx] for idx, name in enumerate(varNames)}
                varNames, nVars, inVars, inVals, cols, buf = [], 0, False, False, None, []
                continue
            if not inVals:
                if s.startswith("No. Variables:"):
                    nVars = int(s.split(":", 1)[1].strip())
                elif s.startswith("Variables:"):
                    inVars = True
                    rest = s.split("Variables:", 1)[1].strip()
                    if rest:
                        parts = rest.split()
                        if len(parts) >= 2:
                            varNames.append(parts[1])
                elif s.startswith("Values:"):
                    inVars, inVals = False, True
                    cols = [[] for _ in range(nVars)]
                elif inVars and len(varNames) < nVars:
                    parts = s.split()
                    if len(parts) >= 2:
                        varNames.append(parts[1])
            else:
                if s.startswith("Title:") or s.startswith("Date:"):
                    continue
                tokens = s.split()
                if not buf:
                    tokens = tokens[1:]
                buf.extend(tokens)
                if len(buf) >= nVars:
                    for c in range(nVars):
                        cols[c].append(float(buf[c]))
                    buf = []
    if cols is not None and varNames:
        yield {name: cols[idx] for idx, name in enumerate(varNames)}


def resampleUniform(tRaw, vRaw, t0: float, t1: float, dt: float):
    nOut = int(round((t1 - t0) / dt)) + 1
    if nOut < 2 or len(tRaw) < 2:
        return [], []
    tU = [t0 + i * dt for i in range(nOut)]
    vU = [0.0] * nOut
    j = 0
    nIn = len(tRaw)
    for i, tk in enumerate(tU):
        while j < nIn - 2 and tRaw[j + 1] < tk:
            j += 1
        ta, tb = tRaw[j], tRaw[j + 1]
        if tk <= ta or tb <= ta:
            vU[i] = vRaw[j]
        elif tk >= tb:
            vU[i] = vRaw[j + 1]
        else:
            frac = (tk - ta) / (tb - ta)
            vU[i] = vRaw[j] + frac * (vRaw[j + 1] - vRaw[j])
    return tU, vU


def computePowerUw(tRaw, vdd: float, iVddRaw, t0: float, t1: float) -> float:
    acc, dtTot = 0.0, 0.0
    for k in range(len(tRaw) - 1):
        ta, tb = tRaw[k], tRaw[k + 1]
        if tb <= t0 or ta >= t1:
            continue
        a, b = max(ta, t0), min(tb, t1)
        dt = b - a
        if dt <= 0:
            continue
        acc += 0.5 * (-iVddRaw[k] - iVddRaw[k + 1]) * dt
        dtTot += dt
    return ((acc / dtTot) * vdd * 1e6) if dtTot > 0 else 0.0


def writeCsv(path: str, fieldnames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def saveTraceCsv(path: str, colsDict: dict[str, list[float]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(colsDict.keys())
    n = len(colsDict[keys[0]])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([f"{colsDict[k][i]:.9e}" for k in keys])


def _solveLinear(matA, vecB):
    n = len(vecB)
    aug = [row[:] + [vecB[i]] for i, row in enumerate(matA)]
    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(aug[r][k]))
        if piv != k:
            aug[k], aug[piv] = aug[piv], aug[k]
        akk = aug[k][k]
        if abs(akk) < 1e-30:
            return [0.0] * n
        invA = 1.0 / akk
        for i in range(k + 1, n):
            lik = aug[i][k] * invA
            for j in range(k, n + 1):
                aug[i][j] -= lik * aug[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n]
        for j in range(i + 1, n):
            s -= aug[i][j] * x[j]
        x[i] = s / aug[i][i] if abs(aug[i][i]) > 1e-30 else 0.0
    return x


def fitMultiFreq(tPts, yPts, freqsHz: list[float], tRef: float = 0.0):
    m = len(tPts)
    kCnt = len(freqsHz)
    p = 1 + 2 * kCnt
    if m < p + 2 or kCnt == 0:
        dc = (sum(yPts) / m) if m > 0 else 0.0
        z = [0.0] * kCnt
        return dc, z, z, z, 0.0, 0.0
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    wList = [2.0 * math.pi * f for f in freqsHz]
    for idx in range(m):
        dt = tPts[idx] - tRef
        yk = yPts[idx]
        row = [1.0]
        for w in wList:
            ang = w * dt
            row.append(math.cos(ang))
            row.append(math.sin(ang))
        for i in range(p):
            ri = row[i]
            xty[i] += ri * yk
            for j in range(i, p):
                xtx[i][j] += ri * row[j]
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
    c = _solveLinear(xtx, xty)
    dc = c[0]
    cosC = [c[1 + 2 * j] for j in range(kCnt)]
    sinC = [c[2 + 2 * j] for j in range(kCnt)]
    amps = [math.hypot(cosC[j], sinC[j]) for j in range(kCnt)]
    meanY = sum(yPts) / m
    ssTot = sum((y - meanY) ** 2 for y in yPts)
    ssRes = 0.0
    for idx in range(m):
        dt = tPts[idx] - tRef
        yHat = dc
        for j, w in enumerate(wList):
            ang = w * dt
            yHat += cosC[j] * math.cos(ang) + sinC[j] * math.sin(ang)
        err = yPts[idx] - yHat
        ssRes += err * err
    r2 = (1.0 - ssRes / ssTot) if ssTot > 1e-24 else 0.0
    rmsRes = math.sqrt(ssRes / m)
    return dc, amps, cosC, sinC, r2, rmsRes


def _evalModel(tPts, dc, cosC, sinC, freqsHz, tRef: float = 0.0):
    wList = [2.0 * math.pi * f for f in freqsHz]
    out = []
    for t in tPts:
        dt = t - tRef
        y = dc
        for j, w in enumerate(wList):
            ang = w * dt
            y += cosC[j] * math.cos(ang) + sinC[j] * math.sin(ang)
        out.append(y)
    return out


def _interpCubicLagrange(xs, ys, xEval):
    n = len(xs)
    out = []
    j = 1
    for xe in xEval:
        while j < n - 3 and xs[j + 1] < xe:
            j += 1
        i0 = max(0, min(n - 4, j - 1))
        x0, x1, x2, x3 = xs[i0], xs[i0 + 1], xs[i0 + 2], xs[i0 + 3]
        y0, y1, y2, y3 = ys[i0], ys[i0 + 1], ys[i0 + 2], ys[i0 + 3]
        l0 = ((xe - x1) * (xe - x2) * (xe - x3)) / ((x0 - x1) * (x0 - x2) * (x0 - x3))
        l1 = ((xe - x0) * (xe - x2) * (xe - x3)) / ((x1 - x0) * (x1 - x2) * (x1 - x3))
        l2 = ((xe - x0) * (xe - x1) * (xe - x3)) / ((x2 - x0) * (x2 - x1) * (x2 - x3))
        l3 = ((xe - x0) * (xe - x1) * (xe - x2)) / ((x3 - x0) * (x3 - x1) * (x3 - x2))
        out.append(y0 * l0 + y1 * l1 + y2 * l2 + y3 * l3)
    return out


def extractCyclesStrict(
    tWin,
    vWin,
    minSwing: float = 0.05,
    hystFrac: float = 0.25,
    fullSwingThresh: float = 0.40,
):
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], []), 0.0, 0, 0.0
    vMaxAll, vMinAll = max(vWin), min(vWin)
    swAll = vMaxAll - vMinAll
    tDur = tWin[-1] - tWin[0]
    if swAll < minSwing:
        return [], [], [], ([], []), 0.0, 0, swAll
    hyst = max(0.02, hystFrac * swAll)
    peaksI, valleysI = [], []
    state = 0
    cmaxV, cmaxI = vWin[0], 0
    cminV, cminI = vWin[0], 0
    for i in range(1, n):
        vi = vWin[i]
        if state == 0:
            if vi > cmaxV:
                cmaxV, cmaxI = vi, i
            if vi < cminV:
                cminV, cminI = vi, i
            if cmaxV - vi >= hyst:
                peaksI.append(cmaxI)
                state = -1
                cminV, cminI = vi, i
            elif vi - cminV >= hyst:
                valleysI.append(cminI)
                state = 1
                cmaxV, cmaxI = vi, i
        elif state == 1:
            if vi >= cmaxV:
                cmaxV, cmaxI = vi, i
            elif cmaxV - vi >= hyst:
                peaksI.append(cmaxI)
                state = -1
                cminV, cminI = vi, i
        else:
            if vi <= cminV:
                cminV, cminI = vi, i
            elif vi - cminV >= hyst:
                valleysI.append(cminI)
                state = 1
                cmaxV, cmaxI = vi, i

    tRise, tPk, envPp = [], [], []
    nFull = 0
    pPtr = 0
    for viIdx in valleysI:
        while pPtr < len(peaksI) and peaksI[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= len(peaksI):
            break
        piIdx = peaksI[pPtr]
        vp, vv = vWin[piIdx], vWin[viIdx]
        amp = vp - vv
        if amp < minSwing * 0.5:
            continue
        if amp >= fullSwingThresh:
            nFull += 1
        mid = 0.5 * (vp + vv)
        tr = tWin[viIdx]
        for k in range(viIdx, piIdx):
            if vWin[k] <= mid and vWin[k + 1] >= mid:
                dv = vWin[k + 1] - vWin[k]
                frac = (mid - vWin[k]) / dv if dv > 1e-12 else 0.5
                tr = tWin[k] + frac * (tWin[k + 1] - tWin[k])
                break
        tRise.append(tr)
        tPk.append(tWin[piIdx])
        envPp.append(amp)

    tFr, fInst = [], []
    for k in range(len(tRise) - 1):
        dtC = tRise[k + 1] - tRise[k]
        if dtC > 1e-13:
            tFr.append(0.5 * (tRise[k] + tRise[k + 1]))
            fInst.append(1.0 / (dtC * 1e9))

    trueRate = (len(tRise) / (tDur * 1e9)) if (tDur > 0 and len(tRise) >= 1) else 0.0
    return tRise, tPk, envPp, (tFr, fInst), trueRate, nFull, swAll


def pearsonR2(xs, ys) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    den = math.sqrt(dx * dy)
    return (num / den) ** 2 if den > 1e-24 else 0.0


def phaseSeriesFromEdges(tEval, edges):
    nE = len(edges)
    if nE < 4:
        return None
    out = []
    j = 0
    for tk in tEval:
        while j < nE - 2 and edges[j + 1] < tk:
            j += 1
        ta, tb = edges[j], edges[j + 1]
        frac = ((tk - ta) / (tb - ta)) if tb > ta else 0.0
        out.append(2.0 * math.pi * (j + frac))
    return out


def computePlvAndPhase(edgesA, edgesB, tStart: float, tEnd: float, nGrid: int = 1000):
    ea = [t for t in edgesA if tStart <= t <= tEnd]
    eb = [t for t in edgesB if tStart <= t <= tEnd]
    fa = (len(ea) - 1) / ((ea[-1] - ea[0]) * 1e9) if len(ea) >= 4 and ea[-1] > ea[0] else 0.0
    fb = (len(eb) - 1) / ((eb[-1] - eb[0]) * 1e9) if len(eb) >= 4 and eb[-1] > eb[0] else 0.0
    if len(ea) < 5 or len(eb) < 5:
        return 0.0, 0.0, fa, fb
    tLo = max(ea[0], eb[0])
    tHi = min(ea[-1], eb[-1])
    if tHi <= tLo:
        return 0.0, 0.0, fa, fb
    dt = (tHi - tLo) / (nGrid - 1)
    tEval = [tLo + k * dt for k in range(nGrid)]
    pa = phaseSeriesFromEdges(tEval, ea)
    pb = phaseSeriesFromEdges(tEval, eb)
    if pa is None or pb is None:
        return 0.0, 0.0, fa, fb
    z = sum(cmath.exp(1j * (pa[k] - pb[k])) for k in range(nGrid)) / nGrid
    return abs(z), math.degrees(cmath.phase(z)), fa, fb


def buildToneChain(
    prefix: str,
    startNode: str,
    endNode: str,
    terms: list[tuple[float, float, float]],
    tDelayNs: float = 2.5,
):
    """Build chained sinusoidal voltage sources for cos/sin tones: (freqGhz, aCos, bSin)."""
    active = [(f, a, b) for (f, a, b) in terms if math.hypot(a, b) > 1e-9]
    if not active:
        return [f"V_{prefix}_Z ({endNode} {startNode}) vsource dc=0 type=dc"]
    lines = []
    cur = startNode
    for idx, (fGhz, aC, bS) in enumerate(active):
        nxt = endNode if idx == len(active) - 1 else f"{prefix}_m{idx}"
        amp = math.hypot(aC, bS)
        # a*cos(wt) + b*sin(wt) = amp * sin(wt + atan2(a, b))
        phDeg = math.degrees(math.atan2(aC, bS))
        lines.append(
            f"V_{prefix}_{idx} ({nxt} {cur}) vsource type=sine sinedc=0 ampl={amp:.7f} "
            f"freq={fGhz:.6f}G sinephase={phDeg:.4f} delay={tDelayNs:.4f}n"
        )
        cur = nxt
    return lines


def _walshRow(idx: int, bits: int) -> list[float]:
    n = 1 << bits
    out = []
    for j in range(n):
        parity = bin(idx & j).count("1") & 1
        out.append(-1.0 if parity else +1.0)
    return out


# Shared primitive simulators (TT/MC and multi-VDD)

def _buildImdLists(primes: list[float], fMaxGhz: float = 24.0):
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


def _sim26tDiffPair(
    primes: list[float],
    aSc: float,
    wP: float,
    wN: float,
    vdd: float,
    vbias: float,
    vStDc: float,
    vWl: float,
    mcChip: int | None,
    workRoot: str,
    tag: str,
    tDelayNs: float = 2.5,
):
    """Simulate a 26T differential pair (XP, XN) with independent wP and wN eDRAM weights."""
    kTones = len(primes)
    weights = [1.0, 0.85, 0.70, 0.55, 0.45][:kTones]
    fundHz, imd2Hz, imd3Hz = _buildImdLists(primes, fMaxGhz=min(24.0, 12.0 * (vdd / 0.90) + 12.0))
    allHz = fundHz + imd2Hz + imd3Hz
    sd = os.path.join(workRoot, tag)
    termsP = [(primes[m], +weights[m] * aSc, 0.0) for m in range(kTones)]
    termsN = [(primes[m], -weights[m] * aSc, 0.0) for m in range(kTones)]
    lines = (
        [
            f"// G5 26T Diff Pair | {tag} vdd={vdd} w_p={wP:.5f} w_n={wN:.5f} mc={mcChip}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkLine(mcChip),
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vdd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vbias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_BLP  (bl_p 0)  vsource dc={wP:.6f} type=dc",
            f"V_BLN  (bl_n 0)  vsource dc={wN:.6f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vStDc:.4f} delay={tDelayNs:.2f}n rise=10p fall=10p width=20n period=100n",
        ]
        + buildToneChain("STP", "st_0", "stim_p", termsP, tDelayNs)
        + buildToneChain("STN", "st_0", "stim_n", termsN, tDelayNs)
        + [
            "XP (vdd_r 0 stim_p bl_p wl vbias vout_p cap_p vg_p n1_p) larsh_cell",
            "XN (vdd_r 0 stim_n bl_n wl vbias vout_n cap_n vg_n n1_n) larsh_cell",
            f"ic vout_p=0 cap_p={wP:.4f} vg_p=0 n1_p=0 vout_n=0 cap_n={wN:.4f} vg_n=0 n1_n=0",
            "save vout_p vout_n V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        ]
        + wrapMcAnalysis(
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
            mcChip,
        )
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    res = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], vdd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vp = resampleUniform(sig["time"], sig["vout_p"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, vn = resampleUniform(sig["time"], sig["vout_n"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tfP, fiP), _, _, swP = extractCyclesStrict(tu, vp, minSwing=0.04)
        _, _, _, (tfN, fiN), _, _, swN = extractCyclesStrict(tu, vn, minSwing=0.04)
        if len(tfP) < 25 or len(tfN) < 25:
            res = {"ok": False, "f0_p_GHz": 0.0, "f0_n_GHz": 0.0, "sw_p_V": swP, "sw_n_V": swN, "p_total_uW": pUw}
            continue
        dcP, aS, cosP, sinP, _, resS = fitMultiFreq(tfP, fiP, allHz, tRef=tDelayNs * 1e-9)
        dcN, aN, cosN, sinN, _, _ = fitMultiFreq(tfN, fiN, allHz, tRef=tDelayNs * 1e-9)
        aD = [0.5 * math.hypot(cosP[j] - cosN[j], sinP[j] - sinN[j]) for j in range(len(allHz))]

        ypHat = _evalModel(tfP, dcP, cosP, sinP, allHz, tRef=tDelayNs * 1e-9)
        ynHat = _evalModel(tfN, dcN, cosN, sinN, allHz, tRef=tDelayNs * 1e-9)
        rp = [fiP[i] - ypHat[i] for i in range(len(tfP))]
        rn = [fiN[i] - ynHat[i] for i in range(len(tfN))]
        tLo = max(tfP[0], tfN[1])
        tHi = min(tfP[-1], tfN[-2])
        idxIn = [i for i, t in enumerate(tfP) if tLo <= t <= tHi]
        tIn = [tfP[i] for i in idxIn]
        rnOnP = _interpCubicLagrange(tfN, rn, tIn)
        rdVals = [0.5 * (rp[idxIn[k]] - rnOnP[k]) for k in range(len(idxIn))]
        resD = math.sqrt(sum(v * v for v in rdVals) / max(len(rdVals), 1))

        n2 = len(imd2Hz)
        fS, i2S, i3S = aS[:kTones], aS[kTones : kTones + n2], aS[kTones + n2 :]
        fD, i2D, i3D = aD[:kTones], aD[kTones : kTones + n2], aD[kTones + n2 :]

        spS = sum(0.5 * x * x for x in fS)
        npS = sum(0.5 * x * x for x in (i2S + i3S)) + resS * resS
        sinadS = 10.0 * math.log10(max(spS, 1e-18) / max(npS, 1e-18))

        spD = sum(0.5 * x * x for x in fD)
        npD = sum(0.5 * x * x for x in (i2D + i3D)) + resD * resD
        sinadD = 10.0 * math.log10(max(spD, 1e-18) / max(npD, 1e-18))

        mI2S = max(i2S) if i2S else 0.0
        mI2D = max(i2D) if i2D else 0.0
        suppDb = 20.0 * math.log10(max(mI2S, 1e-9) / max(mI2D, 1e-9))

        # Signed 2nd-harmonic cosine on the first IMD2 bin (2*f1) for 1-scalar V_BL trim
        c2P = cosP[kTones] if n2 > 0 else 0.0
        c2N = cosN[kTones] if n2 > 0 else 0.0
        c2Err = c2P - c2N
        res = {
            "ok": True,
            "f0_p_GHz": dcP,
            "f0_n_GHz": dcN,
            "kvco_p_GHz_per_V": fS[0] / max(weights[0] * aSc, 1e-9),
            "kvco_n_GHz_per_V": aN[0] / max(weights[0] * aSc, 1e-9),
            "sw_p_V": swP,
            "sw_n_V": swN,
            "sinad_single_dB": sinadS,
            "sinad_diff_dB": sinadD,
            "sinad_gain_dB": sinadD - sinadS,
            "imd2_max_single_GHz": mI2S,
            "imd2_max_diff_GHz": mI2D,
            "imd2_supp_dB": suppDb,
            "enob_single": (sinadS - 1.76) / 6.02,
            "enob_diff": (sinadD - 1.76) / 6.02,
            "c2_p": c2P,
            "c2_n": c2N,
            "c2_err": c2Err,
            "p_total_uW": pUw,
        }
    shutil.rmtree(sd, ignore_errors=True)
    return res


def _simHeterodyneCell(
    fStimList: list[float],
    fIfGhz: float,
    aStim: list[float],
    bStim: list[float],
    aBl: list[float],
    bBl: list[float],
    hMag: list[float],
    hPhDeg: list[float],
    vdd: float,
    vbias: float,
    vDc: float,
    vWl: float,
    mcChip: int | None,
    workRoot: str,
    tag: str,
    tWinNs: float = 10.0,
):
    """Single 13T cell heterodyne Mod-6 dot product / I/Q VSA engine (TT/MC and multi-VDD)."""
    sd = os.path.join(workRoot, tag)
    tDelay = 2.0
    tM0 = 3.0
    tM1 = tM0 + tWinNs
    tStop = tM1 + 0.15
    kC = len(fStimList)

    termsSt = [(fStimList[m], aStim[m], bStim[m]) for m in range(kC)]
    termsBl = []
    for m in range(kC):
        fb = round(fStimList[m] + fIfGhz, 5)
        scale = 1.0 / max(hMag[m], 0.15)
        phComp = -math.radians(hPhDeg[m])
        # a*cos(wt + ph) + b*sin(wt + ph) = (a*cos(ph)+b*sin(ph))*cos(wt) + (-a*sin(ph)+b*cos(ph))*sin(wt)
        ac = (aBl[m] * math.cos(phComp) + bBl[m] * math.sin(phComp)) * scale
        bs = (-aBl[m] * math.sin(phComp) + bBl[m] * math.cos(phComp)) * scale
        termsBl.append((fb, ac, bs))

    lines = (
        [
            f"// G5 13T Heterodyne Mod-6 | {tag} vdd={vdd} mc={mcChip}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkLine(mcChip),
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vdd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vbias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource dc={vDc:.4f} type=dc",
            f"V_BL0  (bl_0 0)  vsource dc={vDc:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", termsSt, tDelay)
        + buildToneChain("BL", "bl_0", "bl", termsBl, tDelay)
        + [
            "X0 (vdd_r 0 stim bl wl vbias out_p cap_p vg_p n1_p) larsh_cell",
            f"ic out_p=0 cap_p={vDc:.4f} vg_p=0 n1_p=0",
            "save out_p V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        ]
        + wrapMcAnalysis(
            f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=0.5p outputstart=2.5n strobeperiod=0.5p annotate=no maxiters=5",
            mcChip,
        )
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = {"if_cos_GHz": 0.0, "if_sin_GHz": 0.0, "if_mag_GHz": 0.0, "f0_GHz": 0.0, "sw_V": 0.0, "p_uW": 0.0}
    fIfHz = fIfGhz * 1e9
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], tM0 * 1e-9, tM1 * 1e-9)
        tu, vp = resampleUniform(tAll, sig["out_p"], (tM0 - 0.05) * 1e-9, (tM1 + 0.05) * 1e-9, 0.5e-12)
        _, _, _, (tf, fi), _, _, sw = extractCyclesStrict(tu, vp, minSwing=0.08, hystFrac=0.25)
        if len(tf) < 20:
            out = {"if_cos_GHz": 0.0, "if_sin_GHz": 0.0, "if_mag_GHz": 0.0, "f0_GHz": 0.0, "sw_V": sw, "p_uW": pUw}
            continue
        # Uniform 5 ps grid over tWinNs maintains integer-cycle orthogonality for 0.05/0.10 GHz multiples
        dtG = 5.0e-12
        tuF, fiU = resampleUniform(tf, fi, tM0 * 1e-9, tM1 * 1e-9 - dtG, dtG)
        dc, _, cp, sp, _, _ = fitMultiFreq(tuF, fiU, [fIfHz], tRef=tDelay * 1e-9)
        out = {
            "if_cos_GHz": cp[0],
            "if_sin_GHz": sp[0],
            "if_mag_GHz": math.hypot(cp[0], sp[0]),
            "f0_GHz": dc,
            "sw_V": sw,
            "p_uW": pUw,
        }
    shutil.rmtree(sd, ignore_errors=True)
    return out


# G5a1: 13T dispersion and 26T differential pair raw vs 1-scalar V_BL trim

g5a1Fields = [
    "chip_id", "k_tones", "w_p_V", "w_n_raw_V", "w_n_trim_V",
    "f0_p_GHz", "f0_n_raw_GHz", "f0_n_trim_GHz", "df0_raw_GHz", "df0_trim_GHz",
    "kvco_p_GHz_per_V", "kvco_n_raw_GHz_per_V",
    "sinad_single_dB", "sinad_diff_raw_dB", "sinad_diff_trim_dB",
    "gain_raw_dB", "gain_trim_dB",
    "imd2_supp_raw_dB", "imd2_supp_trim_dB",
    "enob_single", "enob_diff_raw", "enob_diff_trim", "p_26T_uW",
]


def _g5a1ChipWorker(args):
    chipId, kTones, workRoot = args
    primes = [0.7, 1.7] if kTones == 2 else [0.7, 1.3, 2.3, 3.7, 5.3]
    aSc = 0.025
    wP = 0.80  # Leaves +/-0.15 V V_BL trim headroom on wN
    raw = _sim26tDiffPair(primes, aSc, wP, wP, 0.90, 0.50, 0.65, vWl90, chipId, workRoot, f"g5a1_k{kTones}_c{chipId:02d}_raw")
    if not raw or not raw.get("ok"):
        return None
    # Initial probe for 1-scalar V_BL trim using df0/dw ~ 130 GHz/V around w = 0.80 V
    dw0 = max(-0.10, min(0.10, (raw["f0_p_GHz"] - raw["f0_n_GHz"]) / 130.0))
    if abs(dw0) < 0.008:
        dw0 = 0.015 if raw["c2_err"] >= 0 else -0.015
    wN1 = max(0.62, min(0.98, wP + dw0))
    p1 = _sim26tDiffPair(primes, aSc, wP, wN1, 0.90, 0.50, 0.65, vWl90, chipId, workRoot, f"g5a1_k{kTones}_c{chipId:02d}_p1")
    best = raw if raw["sinad_diff_dB"] >= (p1["sinad_diff_dB"] if p1 and p1.get("ok") else -999) else p1
    wBest = wP if best is raw else wN1
    if p1 and p1.get("ok"):
        # Secant root targeting c2_err = 0 (2*f1 second-harmonic cancellation)
        dc2 = p1["c2_err"] - raw["c2_err"]
        if abs(dc2) > 1e-6:
            wN2 = wP - raw["c2_err"] * (wN1 - wP) / dc2
            wN2 = max(0.58, min(1.02, wN2))
            if abs(wN2 - wN1) > 0.0015 and abs(wN2 - wP) > 0.0015:
                p2 = _sim26tDiffPair(primes, aSc, wP, wN2, 0.90, 0.50, 0.65, vWl90, chipId, workRoot, f"g5a1_k{kTones}_c{chipId:02d}_p2")
                if p2 and p2.get("ok") and p2["sinad_diff_dB"] > best["sinad_diff_dB"]:
                    best, wBest = p2, wN2
                if p2 and p2.get("ok") and abs(p2["c2_err"]) > 0.002:
                    dc2B = p2["c2_err"] - p1["c2_err"]
                    if abs(dc2B) > 1e-6:
                        wN3 = wN1 - p1["c2_err"] * (wN2 - wN1) / dc2B
                        wN3 = max(0.58, min(1.02, wN3))
                        if abs(wN3 - wN2) > 0.0005:
                            p3 = _sim26tDiffPair(primes, aSc, wP, wN3, 0.90, 0.50, 0.65, vWl90, chipId, workRoot, f"g5a1_k{kTones}_c{chipId:02d}_p3")
                            if p3 and p3.get("ok") and p3["sinad_diff_dB"] > best["sinad_diff_dB"]:
                                best, wBest = p3, wN3
    return {
        "chip_id": chipId,
        "k_tones": kTones,
        "w_p_V": round(wP, 5),
        "w_n_raw_V": round(wP, 5),
        "w_n_trim_V": round(wBest, 5),
        "f0_p_GHz": round(raw["f0_p_GHz"], 4),
        "f0_n_raw_GHz": round(raw["f0_n_GHz"], 4),
        "f0_n_trim_GHz": round(best["f0_n_GHz"], 4),
        "df0_raw_GHz": round(raw["f0_p_GHz"] - raw["f0_n_GHz"], 4),
        "df0_trim_GHz": round(best["f0_p_GHz"] - best["f0_n_GHz"], 4),
        "kvco_p_GHz_per_V": round(raw["kvco_p_GHz_per_V"], 3),
        "kvco_n_raw_GHz_per_V": round(raw["kvco_n_GHz_per_V"], 3),
        "sinad_single_dB": round(raw["sinad_single_dB"], 2),
        "sinad_diff_raw_dB": round(raw["sinad_diff_dB"], 2),
        "sinad_diff_trim_dB": round(best["sinad_diff_dB"], 2),
        "gain_raw_dB": round(raw["sinad_gain_dB"], 2),
        "gain_trim_dB": round(best["sinad_diff_dB"] - raw["sinad_single_dB"], 2),
        "imd2_supp_raw_dB": round(raw["imd2_supp_dB"], 2),
        "imd2_supp_trim_dB": round(best["imd2_supp_dB"], 2),
        "enob_single": round(raw["enob_single"], 2),
        "enob_diff_raw": round(raw["enob_diff"], 2),
        "enob_diff_trim": round(best["enob_diff"], 2),
        "p_26T_uW": round(best["p_total_uW"], 3),
    }


# G5a2: 13T Mod-6 K=4 heterodyne dot and D=16 I/Q VSA zero-cal MC

g5a2DotFields = [
    "chip_id", "f0_GHz", "dot_r2", "dot_gain_GHz_per_unit", "bias_x2_pct_fs",
    "orth_err_pct_fs", "p_13T_uW",
]

g5a2VsaFields = [
    "chip_id", "f0_GHz", "match_if_GHz", "max_distract_if_GHz",
    "worst_margin_dB", "recall_ok", "p_13T_uW",
]


def _g5a2DotChipWorker(args):
    """Evaluate 6 Mod-6 K=4 vector pairs on chipId without per-chip calibration."""
    chipId, workRoot = args
    pairs = [
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),      # pure ||x||^2 bias (dot = 0)
        ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),    # orthogonal (dot = 0)
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),      # +4.0
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),  # -4.0
        ([0.8, -0.5, 0.9, -0.4], [0.9, -0.6, 0.5, -0.2]),  # +1.55
        ([-0.7, 0.9, -0.6, 0.8], [0.8, -0.7, 0.6, -0.5]),  # -1.95
    ]
    aSc = 0.020
    hM = mod6HMixNorm8[:4]
    hP = mod6HMixPh8[:4]
    trues, meas, f0s, ps = [], [], [], []
    for idx, (xv, wv) in enumerate(pairs):
        aSt = [aSc * x for x in xv]
        aBl = [aSc * w for w in wv]
        res = _simHeterodyneCell(
            mod6FStim4, mod6FIf90, aSt, [0.0] * 4, aBl, [0.0] * 4, hM, hP,
            0.90, 0.50, 0.60, vWl90, chipId, workRoot, f"g5a2_dot_c{chipId:02d}_p{idx}",
        )
        trues.append(sum(xv[k] * wv[k] for k in range(4)))
        meas.append(res["if_cos_GHz"])
        f0s.append(res["f0_GHz"])
        ps.append(res["p_uW"])
    fs = 0.5 * (abs(meas[2]) + abs(meas[3]))
    r2 = pearsonR2(trues, meas)
    gain = (meas[2] - meas[3]) / 8.0
    biasX2Pct = 100.0 * abs(meas[0]) / max(fs, 1e-9)
    orthPct = 100.0 * abs(meas[1]) / max(fs, 1e-9)
    return {
        "chip_id": chipId,
        "f0_GHz": round(sum(f0s) / len(f0s), 4),
        "dot_r2": round(r2, 6),
        "dot_gain_GHz_per_unit": round(gain, 5),
        "bias_x2_pct_fs": round(biasX2Pct, 4),
        "orth_err_pct_fs": round(orthPct, 4),
        "p_13T_uW": round(sum(ps) / len(ps), 3),
    }


def _g5a2VsaChipWorker(args):
    """Evaluate a D=16 I/Q VSA role-filler query (1 match + 3 distractors) without per-chip calibration."""
    chipId, workRoot = args
    roleIds = [8, 9, 10, 11]
    fillIds = [1, 5, 9, 13]
    rVecs = [_walshRow(idx, 4) for idx in roleIds]
    vVecs = [_walshRow(idx, 4) for idx in fillIds]
    mVec = [0.0] * 16
    for m in range(4):
        for d in range(16):
            mVec[d] += 0.5 * (rVecs[m][d] * vVecs[m][d])
    rI = chipId % 4  # Rotate queried role across chips
    aQ, aM = 0.0085, 0.0095
    aBl = [aM * mVec[k] for k in range(8)]
    bBl = [aM * mVec[k + 8] for k in range(8)]
    scores = []
    f0s, ps = [], []
    for cI in range(4):
        qVec = [rVecs[rI][d] * vVecs[cI][d] for d in range(16)]
        aSt = [aQ * qVec[k] for k in range(8)]
        bSt = [aQ * qVec[k + 8] for k in range(8)]
        res = _simHeterodyneCell(
            mod6FStim8, mod6FIf90, aSt, bSt, aBl, bBl,
            mod6HMixNorm8, mod6HMixPh8,
            0.90, 0.50, 0.60, vWl90, chipId, workRoot, f"g5a2_vsa_c{chipId:02d}_c{cI}",
        )
        scores.append(abs(res["if_cos_GHz"]))
        f0s.append(res["f0_GHz"])
        ps.append(res["p_uW"])
    matchV = scores[rI]
    disMax = max(scores[j] for j in range(4) if j != rI)
    marginDb = 20.0 * math.log10(max(matchV, 1e-9) / max(disMax, 1e-9))
    return {
        "chip_id": chipId,
        "f0_GHz": round(sum(f0s) / len(f0s), 4),
        "match_if_GHz": round(matchV, 6),
        "max_distract_if_GHz": round(disMax, 6),
        "worst_margin_dB": round(marginDb, 2),
        "recall_ok": 1 if matchV > disMax else 0,
        "p_13T_uW": round(sum(ps) / len(ps), 3),
    }


# G5a3: 52T C4_square annealed 2:1 SHIL Max-Cut under Pelgrom mismatch

g5a3Fields = [
    "chip_id", "regime", "r_coupler_kOhm", "a_shil_V", "f_shil_GHz",
    "f_mean_GHz", "f_spread_GHz", "min_spin_plv", "max_bin_err_deg",
    "cut_value", "is_ground_state", "spin_bits", "p_52T_uW",
]


def _makeShilRailLines(vddOut, vddDcNode, envNode, carNode, vddDc, fShilGhz, aShilMax, tR0Ns, tR1Ns):
    return [
        f"V_{vddDcNode} ({vddDcNode} 0) vsource dc={vddDc:.4f} type=dc",
        f"V_{envNode} ({envNode} 0) vsource type=pwl wave=[0 0 {tR0Ns:.3f}n 0 {tR1Ns:.3f}n {aShilMax:.5f} 40n {aShilMax:.5f}]",
        f"V_{carNode} ({carNode} 0) vsource type=sine sinedc=0 ampl=1.0 freq={fShilGhz:.6f}G sinephase=0",
        f"B_{vddOut} ({vddOut} {vddDcNode}) bsource v=v({envNode})*v({carNode})",
    ]


def _g5a3C4McWorker(args):
    """52T C4_square cross-stage ring_af_R Max-Cut under LocalMCOnly mismatch."""
    chipId, regime, rKohm, aShilV, f0Ghz, workRoot = args
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    fShil = 2.0 * f0Ghz
    t0Ps = 1000.0 / f0Ghz
    rng = random.Random(7000 + 31 * chipId)
    delaysPs = [rng.uniform(0.0, t0Ps) for _ in range(4)]

    tag = f"g5a3_{regime}_r{int(rKohm)}_c{chipId:02d}"
    sd = os.path.join(workRoot, tag)
    tR0, tR1, tStop = 7.0, 11.5, 16.5
    tM0, tM1 = 13.3, 16.2

    lines = (
        [
            f"// G5a3 52T C4_square SHIL Max-Cut MC | {tag}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkLine(chipId),
            subcktDef,
        ]
        + _makeShilRailLines("vdd_r", "vdd_m", "env_shil", "car_shil", 0.90, fShil, aShilV, tR0, tR1)
        + [
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl90:.4f} type=dc",
            "V_BL   (bl 0)    vsource dc=0.70 type=dc",
        ]
    )
    icParts, saveNodes = [], ["V_vdd_m:p"]
    for i in range(4):
        dlyNs = 2.0 + delaysPs[i] * 1e-3
        lines.append(f"V_ST_{i} (st_{i} 0) vsource type=pulse val0=0 val1=0.90 delay={dlyNs:.6f}n rise=2p fall=2p width=30n period=100n")
        lines.append(f"X{i} (vdd_r 0 st_{i} bl wl vbias out_{i} cap_{i} vg_{i} n1_{i} n2_{i}) larsh_cell_ring")
        icParts.append(f"out_{i}=0 cap_{i}=0.70 vg_{i}=0 n1_{i}=0")
        saveNodes.append(f"n1_{i}")
    for eidx, (u, v) in enumerate(edges):
        lines.append(f"C_E{eidx}a (n1_{u} m_{eidx}a) capacitor c=20f")
        lines.append(f"R_E{eidx}a (m_{eidx}a n2_{v}) resistor  r={rKohm:.1f}K")
        lines.append(f"C_E{eidx}b (n2_{u} m_{eidx}b) capacitor c=20f")
        lines.append(f"R_E{eidx}b (m_{eidx}b n1_{v}) resistor  r={rKohm:.1f}K")
    lines.extend(
        [
            "ic " + " ".join(icParts),
            "save " + " ".join(saveNodes),
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        ]
        + wrapMcAnalysis(
            f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=1p outputstart=2.5n strobeperiod=2p annotate=no maxiters=5",
            chipId,
        )
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_vdd_m:p"], tM0 * 1e-9, tM1 * 1e-9)
        ed, freqs = {}, []
        for i in range(4):
            tu, vu = resampleUniform(tAll, sig[f"n1_{i}"], 3.0e-9, (tStop - 0.1) * 1e-9, 2.0e-12)
            el, _, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
            ed[i] = el
            esM = [t for t in el if tM0 * 1e-9 <= t <= tM1 * 1e-9]
            fi = (len(esM) - 1) / ((esM[-1] - esM[0]) * 1e9) if len(esM) >= 5 else 0.0
            freqs.append(fi)
        spins, plvs, binErrs = [1], [], []
        for i in range(1, 4):
            plv, dphiDeg, _, _ = computePlvAndPhase(ed[0], ed[i], tM0 * 1e-9, tM1 * 1e-9, nGrid=1000)
            plvs.append(plv)
            if abs(dphiDeg) <= 90.0:
                spins.append(1)
                binErrs.append(abs(dphiDeg))
            else:
                spins.append(-1)
                binErrs.append(abs(180.0 - abs(dphiDeg)))
        cutVal = sum(1 for (u, v) in edges if spins[u] != spins[v])
        row = {
            "chip_id": chipId,
            "regime": regime,
            "r_coupler_kOhm": rKohm,
            "a_shil_V": aShilV,
            "f_shil_GHz": round(fShil, 4),
            "f_mean_GHz": round(sum(freqs) / 4.0, 4),
            "f_spread_GHz": round(max(freqs) - min(freqs), 4),
            "min_spin_plv": round(min(plvs) if plvs else 0.0, 4),
            "max_bin_err_deg": round(max(binErrs) if binErrs else 0.0, 2),
            "cut_value": cutVal,
            "is_ground_state": 1 if cutVal == 4 else 0,
            "spin_bits": "".join("+" if s > 0 else "-" for s in spins),
            "p_52T_uW": round(pUw, 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return row


# G5a4: closed-loop self-healing on mismatched chips (FDM-MGD and Jeffress-STDP)

g5a4MgdFields = [
    "chip_id", "vdd_V", "epoch", "w0", "w1", "w2", "w3",
    "loss_GHz2", "loss_norm", "traj_nrmse_pct", "p_52T_uW",
]

g5a4JeffFields = [
    "chip_id", "epoch", "w0_V", "w1_V", "w_coinc_V", "dt_arr_ps",
    "sw_tgt_V", "sw_dis_V", "nf_tgt", "nf_dis", "contrast_dB", "p_52T_uW",
]


def _simFdmMgd52t(
    weights: list[float],
    epsVec: list[float],
    hInv4: list[tuple[float, float]],
    vdd: float,
    vbL1: float,
    vbL2: float,
    vStDc: float,
    vSref: float,
    vWl: float,
    fLiveGhz: float,
    fPertGhz: list[float],
    mcChip: int | None,
    workRoot: str,
    tag: str,
):
    """Two-layer 52T FDM-MGD network supporting TT/MC and multi-VDD (0.60, 0.75, 0.90 V)."""
    sd = os.path.join(workRoot, tag)
    tRef = 2.5
    blLines = []
    for k in range(4):
        blLines.append(f"V_BL{k}_DC (bl{k}_0 0) vsource dc={weights[k]:.6f} type=dc")
        if abs(epsVec[k]) > 1e-7:
            invM, leadR = hInv4[k]
            ampEq = epsVec[k] * invM
            terms = [(fPertGhz[k], ampEq * math.cos(leadR), -ampEq * math.sin(leadR))]
            blLines.extend(buildToneChain(f"BL{k}", f"bl{k}_0", f"bl{k}", terms, tRef))
        else:
            blLines.append(f"V_BL{k}_Z (bl{k} bl{k}_0) vsource dc=0 type=dc")

    aLive = 0.045 * (vdd / 0.90)
    lines = (
        [
            f"// G5 52T FDM-MGD | {tag} vdd={vdd} mc={mcChip}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkLine(mcChip),
            subcktDef,
            f"V_VDD   (vdd_r 0) vsource dc={vdd:.4f} type=dc",
            f"V_WL    (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_VB_L1 (vb_l1 0) vsource dc={vbL1:.4f} type=dc",
            f"V_VB_L2 (vb_l2 0) vsource dc={vbL2:.4f} type=dc",
            f"V_ST0_DC (sh0_0 0) vsource type=pulse val0=0 val1={vStDc:.4f} delay={tRef:.2f}n rise=10p fall=10p width=20n period=100n",
            f"V_ST1_DC (sh1_0 0) vsource type=pulse val0=0 val1={vStDc:.4f} delay={tRef:.2f}n rise=10p fall=10p width=20n period=100n",
        ]
        + buildToneChain("SH0", "sh0_0", "stim_h0", [(fLiveGhz, aLive, 0.0)], tRef)
        + buildToneChain("SH1", "sh1_0", "stim_h1", [(fLiveGhz, 0.0, aLive)], tRef)
        + blLines
        + [
            "XH0 (vdd_r 0 stim_h0 bl0 wl vb_l1 out_h0 cap_h0 vg_h0 n1_h0) larsh_cell",
            "XH1 (vdd_r 0 stim_h1 bl1 wl vb_l1 out_h1 cap_h1 vg_h1 n1_h1) larsh_cell",
            f"V_SREF (v_sref 0) vsource dc={vSref:.4f} type=dc",
            "R_00 (out_h0 syn0) resistor r=24k",
            "R_01 (out_h1 syn0) resistor r=48k",
            "R_B0 (syn0   v_sref) resistor r=60k",
            "C_S0 (syn0   0)    capacitor c=2.5f",
            "R_10 (out_h0 syn1) resistor r=48k",
            "R_11 (out_h1 syn1) resistor r=24k",
            "R_B1 (syn1   v_sref) resistor r=60k",
            "C_S1 (syn1   0)    capacitor c=2.5f",
            "XO0 (vdd_r 0 syn0 bl2 wl vb_l2 out_o0 cap_o0 vg_o0 n1_o0) larsh_cell",
            "XO1 (vdd_r 0 syn1 bl3 wl vb_l2 out_o1 cap_o1 vg_o1 n1_o1) larsh_cell",
            f"ic out_h0=0 out_h1=0 out_o0=0 out_o1=0 syn0={vSref:.4f} syn1={vSref:.4f} cap_h0={weights[0]:.4f} cap_h1={weights[1]:.4f} cap_o0={weights[2]:.4f} cap_o1={weights[3]:.4f}",
            "save out_o0 out_o1 syn0 syn1 V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        ]
        + wrapMcAnalysis(
            "tran tran stop=14n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
            mcChip,
        )
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], vdd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, v0 = resampleUniform(sig["time"], sig["out_o0"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, v1 = resampleUniform(sig["time"], sig["out_o1"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, _, _, (tf0, fi0), _, _, _ = extractCyclesStrict(tu, v0, minSwing=0.04)
        _, _, _, (tf1, fi1), _, _, _ = extractCyclesStrict(tu, v1, minSwing=0.04)
        tg, y0 = resampleUniform(tf0, fi0, 4.0e-9, 13.975e-9, 25.0e-12)
        _, y1 = resampleUniform(tf1, fi1, 4.0e-9, 13.975e-9, 25.0e-12)
        out = {"t_grid": tg, "y0": y0, "y1": y1, "p_uw": pUw}
    shutil.rmtree(sd, ignore_errors=True)
    return out


def _trainFdmMgdChip(args):
    """Run closed-loop live FDM-MGD epochs on a frozen MC chip or low-VDD TT chip."""
    chipId, vdd, vbL1, vbL2, vStDc, vSref, vWl, fLive, fPert, wInit, tgtY0, tgtY1, nEpochs, workRoot = args
    # Analytical RC H_cap compensation (f_c ~ 5.81 GHz at 0.90 V; scaled by WL overdrive)
    fCCap = 5.81 if vdd >= 0.85 else (4.2 if vdd >= 0.70 else 2.8)
    hInv4 = [(math.hypot(1.0, fk / fCCap), math.atan(fk / fCCap)) for fk in fPert]
    # Inter-layer synapse RC phase lag (R_eq ~ 12.6k || C=2.5f -> f_syn ~ 5.0 GHz)
    synPh = [math.atan(fPert[0] / 5.0), math.atan(fPert[1] / 5.0), 0.0, 0.0]

    w = list(wInit)
    epsV = 0.010 if vdd >= 0.70 else 0.008
    tgtRms = math.sqrt(sum(y * y for y in tgtY0 + tgtY1) / max(len(tgtY0) + len(tgtY1), 1))
    rows = []
    l0Init = None
    mV = [0.0] * 4
    vV = [0.0] * 4
    lr = 0.032 if vdd >= 0.85 else 0.025
    wLo = 0.42 if vdd >= 0.85 else 0.36
    wHi = 0.86 if vdd >= 0.85 else (0.76 if vdd >= 0.70 else 0.68)

    for ep in range(nEpochs + 1):
        sim = _simFdmMgd52t(
            w, [epsV] * 4, hInv4, vdd, vbL1, vbL2, vStDc, vSref, vWl,
            fLive, fPert, chipId, workRoot, f"mgd_v{int(vdd * 100)}_c{chipId or 0:02d}_e{ep:02d}",
        )
        tg, y0, y1 = sim["t_grid"], sim["y0"], sim["y1"]
        n = len(tg)
        lT = [0.5 * ((y0[i] - tgtY0[i]) ** 2 + (y1[i] - tgtY1[i]) ** 2) for i in range(n)]
        lMean = sum(lT) / n
        if l0Init is None:
            l0Init = max(lMean, 1e-9)
        rmse = math.sqrt(lMean)
        nrmsePct = 100.0 * rmse / max(tgtRms, 1e-9)

        rows.append({
            "chip_id": chipId if chipId is not None else 0,
            "vdd_V": round(vdd, 2),
            "epoch": ep,
            "w0": round(w[0], 5),
            "w1": round(w[1], 5),
            "w2": round(w[2], 5),
            "w3": round(w[3], 5),
            "loss_GHz2": round(lMean, 5),
            "loss_norm": round(lMean / l0Init, 6),
            "traj_nrmse_pct": round(nrmsePct, 3),
            "p_52T_uW": round(sim["p_uw"], 3),
        })

        if ep < nEpochs:
            fitF = [f * 1e9 for f in fPert] + [fLive * 1e9, 2.0 * fLive * 1e9]
            _, _, lc, ls, _, _ = fitMultiFreq(tg, lT, fitF, tRef=2.5e-9)
            grads = [(lc[k] * math.cos(synPh[k]) + ls[k] * math.sin(synPh[k])) / epsV for k in range(4)]
            tStep = ep + 1
            for k in range(4):
                mV[k] = 0.60 * mV[k] + 0.40 * grads[k]
                vV[k] = 0.85 * vV[k] + 0.15 * (grads[k] * grads[k])
                mHat = mV[k] / (1.0 - 0.60 ** tStep)
                vHat = vV[k] / (1.0 - 0.85 ** tStep)
                lrEp = lr * (0.90 ** max(0, ep - 5))
                step = max(-0.045, min(0.045, -lrEp * mHat / (math.sqrt(vHat) + 1e-3)))
                w[k] = max(wLo, min(wHi, w[k] + step))
    return rows


def _simJeffress52tMc(
    w0: float,
    w1: float,
    lagPs: float,
    mcChip: int | None,
    workRoot: str,
    tag: str,
    wCoinc: float = 0.72,
    wOut: float = 0.72,
):
    """52T n1-Adler Jeffress-STDP circuit with MC chip freezing and homeostatic wCoinc/wOut weights."""
    fIn = 25.0
    tPs = 40.0
    sd = os.path.join(workRoot, tag)
    tStopNs, tM0Ns, tM1Ns = 4.8, 2.6, 4.6
    lines = (
        [
            f"// G5a4 52T n1-Adler Jeffress-STDP MC | {tag} w0={w0:.4f} w1={w1:.4f} wc={wCoinc:.4f} wo={wOut:.4f} lag={lagPs:+.2f}p mc={mcChip}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkLine(mcChip),
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            # Series-stacked tail threshold-authority handover: bias global V_th1=0.48 V above M10 V_th+3sigma
            # so XCOINC's 10 fF eDRAM weight w_coinc (M12) retains homeostatic threshold authority.
            "V_TH1  (vth1  0) vsource dc=0.480 type=dc",
            "V_TH2  (vth2  0) vsource dc=0.220 type=dc",
            "V_STDC (st_dc 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl90:.4f} delay=0.2n rise=10p fall=10p width=1.0n period=100n",
            f"V_BL0  (bl0 0)   vsource dc={w0:.5f} type=dc",
            f"V_BL1  (bl1 0)   vsource dc={w1:.5f} type=dc",
            f"V_BLC  (blc 0)   vsource dc={wCoinc:.5f} type=dc",
            f"V_BLO  (blo 0)   vsource dc={wOut:.5f} type=dc",
            f"V_S0   (st0 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay=1.50n",
            f"V_S1   (st1 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay={1.50 + lagPs * 1e-3:.6f}n",
            "C_INJ0 (st0 m_i0) capacitor c=20f",
            "R_INJ0 (m_i0 nd0) resistor r=30.0K",
            "C_INJ1 (st1 m_i1) capacitor c=20f",
            "R_INJ1 (m_i1 nd1) resistor r=30.0K",
            "XD0    (vdd_r 0 st_dc bl0 wl vbias dly0  cd0 vgd0 nd0) larsh_cell",
            "XD1    (vdd_r 0 st_dc bl1 wl vbias dly1  cd1 vgd1 nd1) larsh_cell",
            "C_S0   (dly0 ms0)   capacitor c=10f",
            "R_S0   (ms0  bus_1) resistor  r=65.0K",
            "C_S1   (dly1 ms1)   capacitor c=10f",
            "R_S1   (ms1  bus_1) resistor  r=65.0K",
            "R_TH1  (vth1 bus_1) resistor  r=60.0K",
            "XCOINC (vdd_r 0 bus_1 blc wl vbias mid_c cc vgc nc) larsh_cell",
            "C_O    (mid_c st_o) capacitor c=6.0f",
            "R_TH2  (vth2  st_o) resistor  r=100K",
            "XOUT   (vdd_r 0 st_o  blo wl vbias bus_2 co vgo no) larsh_cell",
            f"ic dly0=0 dly1=0 bus_1=0.33 mid_c=0 st_o=0.18 bus_2=0 nd0=0 nd1=0 nc=0 no=0 cd0={w0:.4f} cd1={w1:.4f} cc={wCoinc:.4f} co={wOut:.4f}",
            "save dly0 dly1 bus_2 V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        ]
        + wrapMcAnalysis(
            f"tran tran stop={tStopNs:.2f}n skipdc=yes maxstep=1p outputstart=2.4n strobeperiod=1p annotate=no maxiters=5",
            mcChip,
        )
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = {"dt_arr_ps": float("nan"), "sw_bus2_V": 0.0, "nf_bus2": 0, "p_uW": 0.0}
    perS = tPs * 1e-12
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], tM0Ns * 1e-9, tM1Ns * 1e-9)
        tu, b2 = resampleUniform(tAll, sig["bus_2"], tM0Ns * 1e-9, tM1Ns * 1e-9, 1.0e-12)
        _, vd0 = resampleUniform(tAll, sig["dly0"], tM0Ns * 1e-9, tM1Ns * 1e-9, 1.0e-12)
        _, vd1 = resampleUniform(tAll, sig["dly1"], tM0Ns * 1e-9, tM1Ns * 1e-9, 1.0e-12)
        _, _, _, _, _, nf2, sw2 = extractCyclesStrict(tu, b2, minSwing=0.06, hystFrac=0.25, fullSwingThresh=0.40)
        e0, _, _, _, _, _, _ = extractCyclesStrict(tu, vd0, minSwing=0.25, hystFrac=0.25)
        e1, _, _, _, _, _, _ = extractCyclesStrict(tu, vd1, minSwing=0.25, hystFrac=0.25)
        if len(e0) >= 5 and len(e1) >= 5:
            z0 = sum(cmath.exp(1j * 2.0 * math.pi * ((t - 1.50e-9) / perS)) for t in e0) / len(e0)
            z1 = sum(cmath.exp(1j * 2.0 * math.pi * ((t - 1.50e-9) / perS)) for t in e1) / len(e1)
            # dt_arr = t_arr(dly1) - t_arr(dly0) wrapped into [-20, +20 ps]
            dAng = cmath.phase(z1 * z0.conjugate())
            dtArr = (dAng / (2.0 * math.pi)) * tPs
        else:
            dtArr = float("nan")
        out = {"dt_arr_ps": dtArr, "sw_bus2_V": sw2, "nf_bus2": nf2, "p_uW": pUw}
    shutil.rmtree(sd, ignore_errors=True)
    return out


def _trainJeffressMcChip(args):
    """
    Closed-loop local STDP with Adler sign-flip damping to suppress 1/cos(phi) saddle-node
    limit cycles, paired with homeostatic excitability adjustment on XCOINC's eDRAM weight
    w_coinc (blc) to compensate both picosecond delay skew and threshold skew.
    """
    chipId, workRoot = args
    w0, w1, wc, wo = 0.630, 0.630, 0.560, 0.720
    lagTgt, lagDis = -6.0, +6.0
    rows = []
    eta = 0.015
    prevDt = None
    for ep in range(13):
        rt = _simJeffress52tMc(w0, w1, lagTgt, chipId, workRoot, f"g5a4_jeff_c{chipId:02d}_e{ep:02d}_t", wCoinc=wc, wOut=wo)
        rd = _simJeffress52tMc(w0, w1, lagDis, chipId, workRoot, f"g5a4_jeff_c{chipId:02d}_e{ep:02d}_d", wCoinc=wc, wOut=wo)
        dtArr = rt["dt_arr_ps"]
        contrast = 20.0 * math.log10(max(rt["sw_bus2_V"], 1e-4) / max(rd["sw_bus2_V"], 1e-4))
        rows.append({
            "chip_id": chipId,
            "epoch": ep,
            "w0_V": round(w0, 5),
            "w1_V": round(w1, 5),
            "w_coinc_V": round(wc, 5),
            "dt_arr_ps": round(dtArr, 4) if not math.isnan(dtArr) else 999.0,
            "sw_tgt_V": round(rt["sw_bus2_V"], 4),
            "sw_dis_V": round(rd["sw_bus2_V"], 4),
            "nf_tgt": rt["nf_bus2"],
            "nf_dis": rd["nf_bus2"],
            "contrast_dB": round(contrast, 2),
            "p_52T_uW": round(rt["p_uW"], 3),
        })
        if ep < 12 and not math.isnan(dtArr):
            if prevDt is not None and (dtArr * prevDt < 0.0):
                eta *= 0.45
            prevDt = dtArr
            dw = max(-0.06, min(0.06, eta * dtArr))
            w0 = max(0.49, min(0.88, w0 - dw))
            w1 = max(0.49, min(0.88, w1 + dw))
            # Adjust XCOINC eDRAM weight w_coinc (M12) once timing aligns within 1.5 ps
            if abs(dtArr) < 1.5:
                if rd["sw_bus2_V"] > 0.06:
                    wc = max(0.30, wc - (0.045 if rd["sw_bus2_V"] > 0.30 else 0.025))
                elif rt["sw_bus2_V"] < 0.55:
                    wc = min(0.98, wc + (0.075 if rt["sw_bus2_V"] < 0.08 else 0.035))
                    if wc >= 0.90 and rt["sw_bus2_V"] < 0.40:
                        wo = min(0.98, wo + 0.06)
    return rows


# G5b: 10 fF eDRAM C0 physical retention and L2 leakage decay (Algorithm 10)

g5bFields = [
    "case_id", "temp_C", "v_init_V", "wl_hold_V", "bl_hold_V", "stim_mode",
    "v_3ns_V", "v_1us_V", "v_10us_V", "v_50us_V", "v_100us_V", "v_end_V", "t_end_us",
    "i_leak_init_pA", "tau_leak_us", "t_1pct_us", "t_10pct_us", "t_cutoff_030V_us",
    "infer_passes_per_1pct_refresh", "refresh_energy_overhead_pct",
]


def _g5bRetentionWorker(args):
    tempC, vInit, wlHold, blHold, stimMode, workRoot, wfDir = args
    tStopUs = 250.0 if tempC == 27 else (150.0 if tempC == 55 else 120.0)
    if stimMode == "active":
        # Simulate 500 ns (~30,000 cycles at ~60 GHz) with 5 ps maxstep to extract dynamic leakage
        tStopUs = 0.50
    maxstepStr = "5p" if stimMode == "active" else f"{tStopUs / 600.0:.3f}u"
    stDc = 0.65 if stimMode == "active" else 0.0
    wlTag = f"m{int(round(abs(wlHold) * 1000))}" if wlHold < 0 else f"p{int(round(wlHold * 1000))}"
    caseId = f"ret_T{tempC}_V{int(round(vInit * 100))}_WL{wlTag}_BL{int(round(blHold * 100))}_{stimMode}"
    sd = os.path.join(workRoot, caseId)

    lines = [
        f"// G5b 10 fF eDRAM Retention | {caseId}",
        "simulator lang=spectre",
        "global 0",
        f"parameters temperature={tempC}",
        pdkTt,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_ST   (stim 0)  vsource type=pwl wave=[0 0 2.5n 0 2.6n {stDc:.4f}]",
        f"V_BL   (bl 0)    vsource type=pwl wave=[0 {vInit:.4f} 2.0n {vInit:.4f} 2.1n {blHold:.4f}]",
        f"V_WL   (wl 0)    vsource type=pwl wave=[0 {vWl90:.4f} 1.5n {vWl90:.4f} 1.6n {wlHold:.4f}]",
        "X0 (vdd_r 0 stim bl wl vbias vout cap vgnd n1) larsh_cell",
        f"ic cap={vInit:.4f} vout=0 vgnd=0 n1=0",
        "save cap V_VDD:p",
        f'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-14 temp={tempC} tnom=27 gmin=1e-14',
        f"tran tran stop={tStopUs:.4f}u maxstep={maxstepStr} annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines), timeoutS=300)
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        ts = sig["time"]
        vc = sig["cap"]

        def _valAt(tTargetS: float) -> float:
            if tTargetS > ts[-1]:
                return float("nan")
            for k in range(len(ts) - 1):
                if ts[k] <= tTargetS <= ts[k + 1]:
                    dt = ts[k + 1] - ts[k]
                    f = (tTargetS - ts[k]) / dt if dt > 0 else 0.0
                    return vc[k] + f * (vc[k + 1] - vc[k])
            return vc[-1]

        def _tCross(vThresh: float) -> float:
            for k in range(len(ts) - 1):
                if ts[k] < 3.0e-9:
                    continue
                if vc[k] >= vThresh >= vc[k + 1] and vc[k] > vc[k + 1]:
                    frac = (vc[k] - vThresh) / (vc[k] - vc[k + 1])
                    return (ts[k] + frac * (ts[k + 1] - ts[k])) * 1e6
            return float("nan")

        v3n = _valAt(3.0e-9)
        v1u = _valAt(1.0e-6)
        v10u = _valAt(10.0e-6)
        v50u = _valAt(50.0e-6)
        v100u = _valAt(100.0e-6)
        vEnd = vc[-1]

        # Initial leakage current I_leak = -C0 * dV/dt (pA, C0 = 10 fF)
        tA = 10.0e-9
        tB = min(0.45e-6 if stimMode == "active" else 2.0e-6, ts[-1])
        va, vb = _valAt(tA), _valAt(tB)
        dvDt = (va - vb) / max(tB - tA, 1e-12)
        iLeakPa = 10.0e-15 * dvDt * 1e12

        # Exponential time constant from empirical 10% drop crossing or initial slope
        vRefEq = blHold
        if abs(v3n - vRefEq) > 0.05 and abs(dvDt) > 1e-3:
            t1pct = _tCross(v3n - 0.01 * v3n)
            t10pct = _tCross(v3n - 0.10 * v3n)
            tCut = _tCross(0.30)
            if not math.isnan(t10pct) and t10pct > 0:
                tauUs = t10pct / (-math.log(0.90))
            else:
                tauUs = ((v3n - vRefEq) / dvDt) * 1e6 if dvDt > 1e-6 else 1e6
            if math.isnan(t1pct) and dvDt > 1e-6:
                t1pct = (0.01 * v3n / dvDt) * 1e6
        else:
            t1pct, t10pct, tCut, tauUs = float("nan"), float("nan"), float("nan"), 1e6

        # Refresh cadence (10 ns inference passes before 1% drift) and energy overhead vs ~30 uW compute
        nPasses = (t1pct / 0.010) if (not math.isnan(t1pct) and t1pct > 0) else 0.0
        eRefreshFj = 10.0 * vInit * (0.01 * vInit) + 1.0  # 10 fF recharge + ~1 fJ WL/BL driver
        eComputeFj = 30.0 * t1pct * 1e3 if (not math.isnan(t1pct) and t1pct > 0) else 1e9
        ohPct = 100.0 * eRefreshFj / max(eComputeFj, 1e-9)

        row = {
            "case_id": caseId,
            "temp_C": tempC,
            "v_init_V": round(vInit, 3),
            "wl_hold_V": round(wlHold, 3),
            "bl_hold_V": round(blHold, 3),
            "stim_mode": stimMode,
            "v_3ns_V": round(v3n, 5),
            "v_1us_V": round(v1u, 5) if not math.isnan(v1u) else "",
            "v_10us_V": round(v10u, 5) if not math.isnan(v10u) else "",
            "v_50us_V": round(v50u, 5) if not math.isnan(v50u) else "",
            "v_100us_V": round(v100u, 5) if not math.isnan(v100u) else "",
            "v_end_V": round(vEnd, 5),
            "t_end_us": round(tStopUs, 3),
            "i_leak_init_pA": round(iLeakPa, 4),
            "tau_leak_us": round(tauUs, 3),
            "t_1pct_us": round(t1pct, 4) if not math.isnan(t1pct) else "",
            "t_10pct_us": round(t10pct, 3) if not math.isnan(t10pct) else "",
            "t_cutoff_030V_us": round(tCut, 3) if not math.isnan(tCut) else "",
            "infer_passes_per_1pct_refresh": round(nPasses, 1),
            "refresh_energy_overhead_pct": round(ohPct, 5),
        }

        if wfDir and stimMode == "standby" and blHold == 0.0 and vInit == 0.90:
            nTot = len(ts)
            step = max(1, nTot // 300)
            tS = [ts[i] for i in range(0, nTot, step)]
            vS = [vc[i] for i in range(0, nTot, step)]
            if tS[-1] != ts[-1]:
                tS.append(ts[-1])
                vS.append(vc[-1])
            saveTraceCsv(os.path.join(wfDir, f"wf_g5b_{caseId}.csv"), {"time_s": tS, "v_cap_V": vS})

    shutil.rmtree(sd, ignore_errors=True)
    return row


def _g5bAutocutoffSweep(workRoot: str) -> list[dict]:
    """Verify smooth L2 frequency decay and nW silent cutoff as V_cap drops from 0.90 to 0.15 V."""
    rows = []
    vGrid = [0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]
    sd = os.path.join(workRoot, "g5b_autocutoff")
    vStr = " ".join(f"{v:.3f}" for v in vGrid)
    lines = [
        "// G5b L2 Decay -> Auto-Cutoff Standby Power Verification",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27 vcap_w=0.90",
        pdkTt,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        "V_ST   (stim 0)  vsource dc=0.65 type=dc",
        "V_BL   (bl 0)    vsource dc=vcap_w type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl90:.4f} type=dc",
        "X0 (vdd_r 0 stim bl wl vbias vout cap vgnd n1) larsh_cell",
        "ic vout=0 vgnd=0 n1=0",
        "save vout cap V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-13 temp=27 tnom=27 gmin=1e-13',
        f"sw_vc sweep param=vcap_w values=[{vStr}] {{",
        "    tran tran stop=5n skipdc=yes maxstep=1p outputstart=1.5n strobeperiod=1p annotate=no maxiters=5",
        "}",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        vcV = vGrid[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 2.0e-9, 5.0e-9)
        tu, vu = resampleUniform(tAll, sig["vout"], 2.0e-9, 5.0e-9, 1.0e-12)
        _, _, _, _, rate, nFull, sw = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
        rows.append({
            "v_cap_V": vcV,
            "rate_GHz": round(rate, 4),
            "n_full_spikes": nFull,
            "swing_V": round(sw, 4),
            "p_uW": round(pUw, 6),
            "p_nW": round(pUw * 1000.0, 2),
        })
    shutil.rmtree(sd, ignore_errors=True)
    return rows


# G5c: low-voltage VDD = 0.60 V survivability and speed-vs-energy Pareto

vddConfigs = {
    0.90: {
        "vbias": 0.50, "v_dc": 0.60, "v_wl": 1.25, "a_sc_het": 0.020, "a_sc_diff": 0.025,
        "f_stim_4": [0.8, 2.0, 3.8, 5.0], "f_if": 0.30, "t_win_het": 10.0,
        "diff_k2": [0.7, 1.7], "diff_k5": [0.7, 1.3, 2.3, 3.7, 5.3],
        "mgd_vb_l1": 0.45, "mgd_vb_l2": 0.50, "mgd_st_dc": 0.62, "mgd_sref": 0.52,
        "mgd_w_star": [0.64, 0.52, 0.54, 0.66], "mgd_w_init": [0.50, 0.66, 0.66, 0.50],
        "mgd_f_live": 0.40, "mgd_f_pert": [1.1, 1.7, 2.3, 3.7],
        "cfc_vb_mid": 0.485, "cfc_vb_amp": 0.035, "cfc_st_dc": 0.65, "cfc_w": 0.80,
        "cfc_t_slot": 1.10, "cfc_f_gamma": [1.0, 3.0, 5.0, 7.0], "cfc_a_fm": 0.008,
    },
    0.75: {
        # f0 ~ 26.5 GHz so f_max = 5.3 GHz < f0/5 with integer cycles in 10.0 ns
        "vbias": 0.46, "v_dc": 0.54, "v_wl": 1.15, "a_sc_het": 0.016, "a_sc_diff": 0.020,
        "f_stim_4": [0.8, 2.0, 3.8, 5.0], "f_if": 0.30, "t_win_het": 10.0,
        "diff_k2": [0.6, 1.4], "diff_k5": [0.5, 1.1, 1.7, 2.7, 3.7],
        "mgd_vb_l1": 0.42, "mgd_vb_l2": 0.46, "mgd_st_dc": 0.56, "mgd_sref": 0.47,
        "mgd_w_star": [0.58, 0.48, 0.50, 0.60], "mgd_w_init": [0.46, 0.60, 0.60, 0.46],
        "mgd_f_live": 0.30, "mgd_f_pert": [0.9, 1.3, 1.9, 2.9],
        "cfc_vb_mid": 0.445, "cfc_vb_amp": 0.030, "cfc_st_dc": 0.58, "cfc_w": 0.72,
        "cfc_t_slot": 1.10, "cfc_f_gamma": [1.0, 3.0, 5.0, 7.0], "cfc_a_fm": 0.007,
    },
    0.60: {
        # 0.5x Mod-6 carrier scaling with T_win = 20.0 ns for integer cycles on 0.05 GHz grid
        "vbias": 0.43, "v_dc": 0.50, "v_wl": 1.05, "a_sc_het": 0.014, "a_sc_diff": 0.016,
        "f_stim_4": [0.4, 1.0, 1.9, 2.5], "f_if": 0.15, "t_win_het": 20.0,
        "diff_k2": [0.4, 1.0], "diff_k5": [0.4, 0.8, 1.4, 2.2, 3.0],
        "mgd_vb_l1": 0.39, "mgd_vb_l2": 0.43, "mgd_st_dc": 0.50, "mgd_sref": 0.42,
        "mgd_w_star": [0.54, 0.44, 0.46, 0.56], "mgd_w_init": [0.43, 0.56, 0.56, 0.43],
        "mgd_f_live": 0.20, "mgd_f_pert": [0.6, 0.9, 1.4, 2.1],
        "cfc_vb_mid": 0.415, "cfc_vb_amp": 0.025, "cfc_st_dc": 0.52, "cfc_w": 0.65,
        "cfc_t_slot": 2.10, "cfc_f_gamma": [0.5, 1.5, 2.5, 3.5], "cfc_a_fm": 0.006,
    },
}

g5cHetFields = [
    "vdd_V", "pair_idx", "true_dot", "if_cos_GHz", "if_sin_GHz",
    "f0_GHz", "sw_V", "p_13T_uW", "fj_per_spike",
]

g5cDiffFields = [
    "vdd_V", "k_tones", "f0_GHz", "sw_V", "sinad_single_dB", "sinad_diff_dB",
    "sinad_gain_dB", "imd2_supp_dB", "enob_diff", "p_26T_uW",
]

g5cCfcFields = [
    "vdd_V", "t_slot_ns", "throughput_Gitems_s", "item_r2", "item_nrmse_pct",
    "theta_env_r2", "theta_env_pp_V", "p_26T_uW", "fj_per_item",
]

g5cParetoFields = [
    "vdd_V", "f0_13T_GHz", "sw_13T_V", "p_13T_uW", "fj_per_spike",
    "het_k4_r2", "het_x2_bias_pct", "het_fj_per_mac_10ns",
    "diff_k2_sinad_dB", "diff_k5_sinad_dB", "diff_k2_imd2_supp_dB",
    "mgd_loss_drop_pct", "mgd_final_nrmse_pct", "mgd_p_52T_uW",
    "cfc_item_r2", "cfc_nrmse_pct", "cfc_throughput_Gitems_s", "cfc_fj_per_item",
]


def _g5cCalHmixWorker(args):
    vdd, k, workRoot = args
    cfg = vddConfigs[vdd]
    aSt = [cfg["a_sc_het"] * 0.6 if j == k else 0.0 for j in range(4)]
    aBl = [cfg["a_sc_het"] * 0.75 if j == k else 0.0 for j in range(4)]
    res = _simHeterodyneCell(
        cfg["f_stim_4"], cfg["f_if"], aSt, [0.0] * 4, aBl, [0.0] * 4, [1.0] * 4, [0.0] * 4,
        vdd, cfg["vbias"], cfg["v_dc"], cfg["v_wl"], None, workRoot, f"g5c_cal_v{int(vdd * 100)}_k{k}",
        tWinNs=cfg["t_win_het"],
    )
    mag = math.hypot(res["if_cos_GHz"], res["if_sin_GHz"])
    phDeg = math.degrees(math.atan2(-res["if_sin_GHz"], res["if_cos_GHz"]))
    return vdd, k, mag, phDeg, res["f0_GHz"], res["sw_V"], res["p_uW"]


def _g5cHetPairWorker(args):
    vdd, pairIdx, xv, wv, hMag, hPh, workRoot = args
    cfg = vddConfigs[vdd]
    aSt = [cfg["a_sc_het"] * x for x in xv]
    aBl = [cfg["a_sc_het"] * w for w in wv]
    res = _simHeterodyneCell(
        cfg["f_stim_4"], cfg["f_if"], aSt, [0.0] * 4, aBl, [0.0] * 4, hMag, hPh,
        vdd, cfg["vbias"], cfg["v_dc"], cfg["v_wl"], None, workRoot, f"g5c_het_v{int(vdd * 100)}_p{pairIdx:02d}",
        tWinNs=cfg["t_win_het"],
    )
    f0 = res["f0_GHz"]
    fjSp = (res["p_uW"] / max(f0, 1e-6)) if f0 > 0 else 0.0  # uW / GHz = fJ/spike
    return {
        "vdd_V": vdd,
        "pair_idx": pairIdx,
        "true_dot": round(sum(xv[m] * wv[m] for m in range(4)), 5),
        "if_cos_GHz": round(res["if_cos_GHz"], 6),
        "if_sin_GHz": round(res["if_sin_GHz"], 6),
        "f0_GHz": round(f0, 4),
        "sw_V": round(res["sw_V"], 4),
        "p_13T_uW": round(res["p_uW"], 4),
        "fj_per_spike": round(fjSp, 4),
    }


def _g5cDiffWorker(args):
    vdd, kTones, workRoot = args
    cfg = vddConfigs[vdd]
    primes = cfg["diff_k2"] if kTones == 2 else cfg["diff_k5"]
    wNom = 0.80 if vdd >= 0.85 else (0.72 if vdd >= 0.70 else 0.62)
    stDc = 0.65 if vdd >= 0.85 else (0.58 if vdd >= 0.70 else 0.52)
    r = _sim26tDiffPair(
        primes, cfg["a_sc_diff"], wNom, wNom, vdd, cfg["vbias"], stDc, cfg["v_wl"],
        None, workRoot, f"g5c_diff_v{int(vdd * 100)}_k{kTones}",
    )
    return {
        "vdd_V": vdd,
        "k_tones": kTones,
        "f0_GHz": round(r["f0_p_GHz"], 4),
        "sw_V": round(r["sw_p_V"], 4),
        "sinad_single_dB": round(r["sinad_single_dB"], 2),
        "sinad_diff_dB": round(r["sinad_diff_dB"], 2),
        "sinad_gain_dB": round(r["sinad_gain_dB"], 2),
        "imd2_supp_dB": round(r["imd2_supp_dB"], 2),
        "enob_diff": round(r["enob_diff"], 2),
        "p_26T_uW": round(r["p_total_uW"], 4),
    }


def _g5cCfcWorker(args):
    """26T FO=1 theta-gamma CFC 4x4 = 16-item working memory at VDD in {0.60, 0.75, 0.90 V}."""
    vdd, workRoot = args
    cfg = vddConfigs[vdd]
    tSlot = cfg["cfc_t_slot"]
    guardNs = 0.05
    tInt = tSlot - 2.0 * guardNs
    t0Ns = 3.0
    tTheta = 4.0 * tSlot
    fTheta = 1.0 / tTheta
    tStop = t0Ns + tTheta + 0.30
    fGamma = cfg["cfc_f_gamma"]
    aFm = cfg["cfc_a_fm"]

    mat = [
        [+0.90, -0.60, +0.40, -0.85],
        [-0.75, +0.85, -0.50, +0.65],
        [+0.55, +0.45, -0.90, -0.35],
        [-0.40, -0.80, +0.75, +0.95],
    ]
    slotTerms = []
    for s in range(4):
        ts0 = t0Ns + s * tSlot
        ts1 = ts0 + tSlot
        trefS = ts0 + guardNs
        wExpr = f"0.5*(tanh((($time)-{ts0:.5f}n)/12p)-tanh((($time)-{ts1:.5f}n)/12p))"
        toneTerms = [
            f"({aFm * mat[s][k]:+.6f})*cos({2.0 * math.pi * fGamma[k] * 1e9:.6e}*(($time)-{trefS:.5f}n))"
            for k in range(4)
        ]
        slotTerms.append(f"({wExpr})*({'+'.join(toneTerms)})")
    stimExpr = f"{cfg['cfc_st_dc']:.4f}+" + "+".join(slotTerms)

    sd = os.path.join(workRoot, f"g5c_cfc_v{int(vdd * 100)}")
    lines = [
        f"// G5c 26T FO=1 Theta-Gamma CFC | VDD={vdd}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkTt,
        subcktDef,
        f"V_VDD  (vdd_r 0) vsource dc={vdd:.4f} type=dc",
        f"V_WL   (wl 0)    vsource dc={cfg['v_wl']:.4f} type=dc",
        f"V_BL0  (bl0 0)   vsource dc={cfg['cfc_w']:.4f} type=dc",
        f"V_BL1  (bl1 0)   vsource dc={cfg['cfc_w']:.4f} type=dc",
        f"V_VB1  (vb1 0)   vsource dc={cfg['vbias']:.4f} type=dc",
        f"V_VB_DC (vb_m 0) vsource dc={cfg['cfc_vb_mid']:.4f} type=dc",
        f"V_VB_AC (vbias vb_m) vsource type=sine sinedc=0 ampl={cfg['cfc_vb_amp']:.4f} freq={fTheta:.6f}G sinephase=90 delay={t0Ns:.4f}n",
        f"B_ST   (stim 0)  bsource v={stimExpr}",
        "X0 (vdd_r 0 stim bl0 wl vbias vout0 cap0 vg0 n1_0) larsh_cell",
        "X1 (vdd_r 0 vout0 bl1 wl vb1 vout1 cap1 vg1 n1_1) larsh_cell",
        f"ic vout0=0 vout1=0 cap0={cfg['cfc_w']:.4f} cap1={cfg['cfc_w']:.4f} vg0=0 vg1=0 n1_0=0 n1_1=0",
        "save vout0 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStop:.3f}n skipdc=yes maxstep=0.5p outputstart=2.5n strobeperiod=0.5p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], t0Ns * 1e-9, (t0Ns + tTheta) * 1e-9)
        tu, v0 = resampleUniform(tAll, sig["vout0"], (t0Ns - 0.05) * 1e-9, (t0Ns + tTheta + 0.05) * 1e-9, 0.5e-12)
        _, tPk, envPp, (tf, fi), _, _, _ = extractCyclesStrict(tu, v0, minSwing=0.08, hystFrac=0.25)

        pkIn = [(t, e) for t, e in zip(tPk, envPp) if t0Ns * 1e-9 <= t <= (t0Ns + tTheta) * 1e-9]
        if len(pkIn) >= 10:
            _, ampsTh, _, _, thR2, _ = fitMultiFreq([x[0] for x in pkIn], [x[1] for x in pkIn], [fTheta * 1e9], tRef=t0Ns * 1e-9)
            thPp = 2.0 * ampsTh[0]
        else:
            thR2, thPp = 0.0, 0.0

        trues, meas = [], []
        for s in range(4):
            ti0 = (t0Ns + s * tSlot + guardNs) * 1e-9
            ti1 = ti0 + tInt * 1e-9
            tgS, fgS = resampleUniform(tf, fi, ti0, ti1 - 5.0e-12, 5.0e-12)
            _, _, cosC, _, _, _ = fitMultiFreq(tgS, fgS, [fk * 1e9 for fk in fGamma], tRef=ti0)
            for k in range(4):
                trues.append(mat[s][k])
                meas.append(cosC[k])
        slope = sum(trues[i] * meas[i] for i in range(16)) / max(sum(trues[i] ** 2 for i in range(16)), 1e-18)
        preds = [m / slope for m in meas] if abs(slope) > 1e-9 else [0.0] * 16
        r2 = pearsonR2(trues, preds)
        rmse = math.sqrt(sum((preds[i] - trues[i]) ** 2 for i in range(16)) / 16.0)
        nrmsePct = 100.0 * rmse / 2.0  # full range [-1, +1] = 2.0
        thru = 16.0 / tTheta  # Gitems/s
        fjItem = (pUw * tTheta) / 16.0  # uW * ns = fJ
        out = {
            "vdd_V": vdd,
            "t_slot_ns": tSlot,
            "throughput_Gitems_s": round(thru, 3),
            "item_r2": round(r2, 5),
            "item_nrmse_pct": round(nrmsePct, 3),
            "theta_env_r2": round(thR2, 5),
            "theta_env_pp_V": round(thPp, 4),
            "p_26T_uW": round(pUw, 4),
            "fj_per_item": round(fjItem, 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return out


# Sanity probe and campaign orchestrators

def runSanity(workers: int, outDir: str, workRoot: str):
    _ = outDir
    t0 = time.time()
    print("Stage G5 sanity probe (MC trim, C4 SHIL under MC, low-VDD 0.60 V bias)", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, 6)) as ex:
        rDiff = list(ex.map(_g5a1ChipWorker, [(c, 2, workRoot) for c in (1, 2, 3)]))
    for r in rDiff:
        if r:
            print(
                f"  [G5a1 MC chip {r['chip_id']} K=2] f0=({r['f0_p_GHz']:.2f},{r['f0_n_raw_GHz']:.2f})G "
                f"w_n: 0.80->{r['w_n_trim_V']:.4f}V | SINAD: 13T={r['sinad_single_dB']:.2f} "
                f"26T_raw={r['sinad_diff_raw_dB']:.2f} 26T_trim={r['sinad_diff_trim_dB']:.2f} dB "
                f"(IMD2 supp raw={r['imd2_supp_raw_dB']:.1f} trim={r['imd2_supp_trim_dB']:.1f} dB)",
                flush=True,
            )

    c4Jobs = []
    for reg, rk, ash in [("raw_R110k_A45", 110.0, 0.045), ("med_R40k_A60", 40.0, 0.060), ("strong_R22k_A80", 22.0, 0.080)]:
        for c in (1, 2, 3, 4):
            c4Jobs.append((c, reg, rk, ash, 65.87, workRoot))
    with ProcessPoolExecutor(max_workers=min(workers, 12)) as ex:
        rC4 = list(ex.map(_g5a3C4McWorker, c4Jobs))
    for reg in ("raw_R110k_A45", "med_R40k_A60", "strong_R22k_A80"):
        sub = [r for r in rC4 if r["regime"] == reg]
        gs = sum(r["is_ground_state"] for r in sub)
        plvs = [r["min_spin_plv"] for r in sub]
        errs = [r["max_bin_err_deg"] for r in sub]
        sprs = [r["f_spread_GHz"] for r in sub]
        print(
            f"  [G5a3 C4 MC {reg}] GS={gs}/4 | min_PLV={[round(x, 3) for x in plvs]} | "
            f"maxBinErr={[round(x, 1) for x in errs]} | f_spread={[round(x, 2) for x in sprs]} GHz",
            flush=True,
        )

    calJobs = [(vdd, k, workRoot) for vdd in (0.60, 0.75) for k in range(4)]
    with ProcessPoolExecutor(max_workers=min(workers, 8)) as ex:
        cals = list(ex.map(_g5cCalHmixWorker, calJobs))
    for vdd in (0.60, 0.75):
        sub = sorted([c for c in cals if c[0] == vdd], key=lambda x: x[1])
        m0 = sub[0][2]
        hm = [round(c[2] / max(m0, 1e-9), 4) for c in sub]
        hp = [round(c[3], 1) for c in sub]
        print(
            f"  [G5c VDD={vdd:.2f}V 13T] f0={sub[0][4]:.2f} GHz sw={sub[0][5]:.3f} V P={sub[0][6]:.2f} uW "
            f"({sub[0][6] / max(sub[0][4], 1e-6):.3f} fJ/sp) | H_mix={hm} ph={hp}",
            flush=True,
        )
    with ProcessPoolExecutor(max_workers=4) as ex:
        rDiff60 = list(ex.map(_g5cDiffWorker, [(0.60, 2, workRoot), (0.60, 5, workRoot)]))
        rCfc60 = list(ex.map(_g5cCfcWorker, [(0.60, workRoot), (0.75, workRoot)]))
    for rd in rDiff60:
        print(
            f"  [G5c VDD=0.60V 26T K={rd['k_tones']}] f0={rd['f0_GHz']:.2f}G sw={rd['sw_V']:.3f}V "
            f"SINAD 13T={rd['sinad_single_dB']:.2f} -> 26T={rd['sinad_diff_dB']:.2f} dB "
            f"(IMD2 supp={rd['imd2_supp_dB']:.1f} dB) P={rd['p_26T_uW']:.2f} uW",
            flush=True,
        )
    for rc in rCfc60:
        print(
            f"  [G5c VDD={rc['vdd_V']:.2f}V CFC] R2={rc['item_r2']:.5f} NRMSE={rc['item_nrmse_pct']:.2f}% "
            f"theta_R2={rc['theta_env_r2']:.4f} pp={rc['theta_env_pp_V']:.3f}V "
            f"thru={rc['throughput_Gitems_s']:.2f} Gitems/s P={rc['p_26T_uW']:.2f} uW ({rc['fj_per_item']:.2f} fJ/item)",
            flush=True,
        )
    print(f"G5 sanity done in {time.time() - t0:.1f}s", flush=True)


def runG5aSuite(
    workers: int,
    outDir: str,
    workRoot: str,
    nMc: int = 30,
    rStrongKohm: float = 22.0,
    aStrongV: float = 0.080,
):
    t0 = time.time()
    print(f"Running G5a: 16 nm LocalMCOnly Pelgrom mismatch suite (N={nMc} chips)", flush=True)

    jobsA1 = [(c, k, workRoot) for k in (2, 5) for c in range(1, nMc + 1)]
    rowsA1 = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_g5a1ChipWorker, jobsA1):
            if res is not None:
                rowsA1.append(res)
    rowsA1.sort(key=lambda r: (r["k_tones"], r["chip_id"]))
    writeCsv(os.path.join(outDir, "g5a1_mc_26t_diff_trim.csv"), g5a1Fields, rowsA1)
    for k in (2, 5):
        sub = [r for r in rowsA1 if r["k_tones"] == k]
        s13 = [r["sinad_single_dB"] for r in sub]
        sRw = [r["sinad_diff_raw_dB"] for r in sub]
        sTr = [r["sinad_diff_trim_dB"] for r in sub]
        f0s = [r["f0_p_GHz"] for r in sub]
        print(
            f"  [G5a1 K={k} N={len(sub)}] f0={statistics.mean(f0s):.2f}+/-{statistics.stdev(f0s):.2f} GHz | "
            f"13T={statistics.mean(s13):.2f}+/-{statistics.stdev(s13):.2f} | "
            f"26T_raw={statistics.mean(sRw):.2f}+/-{statistics.stdev(sRw):.2f} | "
            f"26T_trim={statistics.mean(sTr):.2f}+/-{statistics.stdev(sTr):.2f} dB",
            flush=True,
        )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        fDot = [ex.submit(_g5a2DotChipWorker, (c, workRoot)) for c in range(1, nMc + 1)]
        fVsa = [ex.submit(_g5a2VsaChipWorker, (c, workRoot)) for c in range(1, nMc + 1)]
        rowsDot = sorted([f.result() for f in fDot], key=lambda r: r["chip_id"])
        rowsVsa = sorted([f.result() for f in fVsa], key=lambda r: r["chip_id"])
    writeCsv(os.path.join(outDir, "g5a2_mc_13t_dot_k4.csv"), g5a2DotFields, rowsDot)
    writeCsv(os.path.join(outDir, "g5a2_mc_13t_vsa16.csv"), g5a2VsaFields, rowsVsa)
    r2s = [r["dot_r2"] for r in rowsDot]
    bxs = [r["bias_x2_pct_fs"] for r in rowsDot]
    gs = [r["dot_gain_GHz_per_unit"] for r in rowsDot]
    vsaOk = sum(r["recall_ok"] for r in rowsVsa)
    vsaM = [r["worst_margin_dB"] for r in rowsVsa]
    print(
        f"  [G5a2 K=4 Dot N={nMc}] R2={statistics.mean(r2s):.5f} (min={min(r2s):.5f}) | "
        f"x2_bias={statistics.mean(bxs):.3f}% | gain_CV={100.0 * statistics.stdev(gs) / statistics.mean(gs):.2f}%",
        flush=True,
    )
    print(
        f"  [G5a2 D=16 VSA Zero-Cal N={nMc}] recall={vsaOk}/{nMc} | "
        f"margin={statistics.mean(vsaM):.2f}+/-{statistics.stdev(vsaM):.2f} dB (min={min(vsaM):.2f} dB)",
        flush=True,
    )

    jobsA3 = []
    for c in range(1, nMc + 1):
        jobsA3.append((c, "raw_R110k_A45", 110.0, 0.045, 65.87, workRoot))
        jobsA3.append((c, f"strong_R{int(rStrongKohm)}k_A{int(aStrongV * 1000)}", rStrongKohm, aStrongV, 65.87, workRoot))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rowsA3 = list(ex.map(_g5a3C4McWorker, jobsA3))
    rowsA3.sort(key=lambda r: (r["regime"], r["chip_id"]))
    writeCsv(os.path.join(outDir, "g5a3_mc_c4_shil_maxcut.csv"), g5a3Fields, rowsA3)
    for reg in sorted(set(r["regime"] for r in rowsA3)):
        sub = [r for r in rowsA3 if r["regime"] == reg]
        gsCnt = sum(r["is_ground_state"] for r in sub)
        plvM = statistics.mean(r["min_spin_plv"] for r in sub)
        errM = statistics.mean(r["max_bin_err_deg"] for r in sub)
        print(
            f"  [G5a3 C4 SHIL MC {reg}] GS={gsCnt}/{len(sub)} ({100.0 * gsCnt / len(sub):.1f}%) | "
            f"mean_min_PLV={plvM:.4f} | mean_maxBinErr={errM:.2f} deg",
            flush=True,
        )

    # Select 5 worst-case frequency-skew chips from G5a1 for closed-loop self-healing
    byDf0 = sorted([r for r in rowsA1 if r["k_tones"] == 2], key=lambda r: abs(r["df0_raw_GHz"]), reverse=True)
    healChips = [r["chip_id"] for r in byDf0[:5]]
    print(f"  [G5a4 Self-Healing] Selected 5 worst-skew MC chips: {healChips}", flush=True)

    cfg90 = vddConfigs[0.90]
    hInvTt = [(math.hypot(1.0, fk / 5.81), math.atan(fk / 5.81)) for fk in cfg90["mgd_f_pert"]]
    tgtTt = _simFdmMgd52t(
        cfg90["mgd_w_star"], [0.0] * 4, hInvTt, 0.90,
        cfg90["mgd_vb_l1"], cfg90["mgd_vb_l2"], cfg90["mgd_st_dc"], cfg90["mgd_sref"],
        cfg90["v_wl"], cfg90["mgd_f_live"], cfg90["mgd_f_pert"], None, workRoot, "g5a4_mgd_teacher_tt",
    )
    mgdJobs = [
        (
            cid, 0.90, cfg90["mgd_vb_l1"], cfg90["mgd_vb_l2"], cfg90["mgd_st_dc"],
            cfg90["mgd_sref"], cfg90["v_wl"], cfg90["mgd_f_live"], cfg90["mgd_f_pert"],
            cfg90["mgd_w_init"], tgtTt["y0"], tgtTt["y1"], 15, workRoot,
        )
        for cid in healChips
    ]
    jeffJobs = [(cid, workRoot) for cid in healChips]

    rowsMgd, rowsJeff = [], []
    with ProcessPoolExecutor(max_workers=min(workers, 10)) as ex:
        fM = [ex.submit(_trainFdmMgdChip, jb) for jb in mgdJobs]
        fJ = [ex.submit(_trainJeffressMcChip, jb) for jb in jeffJobs]
        for f in fM:
            rowsMgd.extend(f.result())
        for f in fJ:
            rowsJeff.extend(f.result())

    rowsMgd.sort(key=lambda r: (r["chip_id"], r["epoch"]))
    rowsJeff.sort(key=lambda r: (r["chip_id"], r["epoch"]))
    writeCsv(os.path.join(outDir, "g5a4_mc_selfheal_fdm_mgd.csv"), g5a4MgdFields, rowsMgd)
    writeCsv(os.path.join(outDir, "g5a4_mc_selfheal_jeffress.csv"), g5a4JeffFields, rowsJeff)

    for cid in healChips:
        sm = [r for r in rowsMgd if r["chip_id"] == cid]
        sj = [r for r in rowsJeff if r["chip_id"] == cid]
        dropPct = 100.0 * (1.0 - sm[-1]["loss_norm"])
        print(
            f"  [G5a4 Chip {cid:02d}] FDM-MGD: drop={dropPct:.2f}% NRMSE={sm[0]['traj_nrmse_pct']:.2f}%->{sm[-1]['traj_nrmse_pct']:.2f}% | "
            f"Jeffress-STDP: dt={sj[0]['dt_arr_ps']:+.2f}->{sj[-1]['dt_arr_ps']:+.3f} ps contrast={sj[0]['contrast_dB']:+.1f}->{sj[-1]['contrast_dB']:+.1f} dB",
            flush=True,
        )
    print(f"G5a done in {time.time() - t0:.1f}s", flush=True)


def runG5bSuite(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    print("Running G5b: 10 fF eDRAM retention and L2 leakage decay (27, 55, 85 C)", flush=True)

    jobs = []
    for tc in (27, 55, 85):
        for vi in (0.50, 0.70, 0.90):
            for wl in (0.00, -0.10, -0.18):
                jobs.append((tc, vi, wl, 0.00, "standby", workRoot, wfDir))
        for wl in (0.00, -0.10):
            jobs.append((tc, 0.90, wl, 0.45, "standby", workRoot, wfDir))
        for wl in (0.00, -0.10):
            jobs.append((tc, 0.90, wl, 0.00, "active", workRoot, wfDir))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_g5bRetentionWorker, jobs))
    rows.sort(key=lambda r: (r["stim_mode"], r["bl_hold_V"], r["temp_C"], -r["wl_hold_V"], -r["v_init_V"]))
    writeCsv(os.path.join(outDir, "g5b_edram_retention.csv"), g5bFields, rows)

    cutRows = _g5bAutocutoffSweep(workRoot)
    writeCsv(os.path.join(outDir, "g5b_autocutoff_standby.csv"), list(cutRows[0].keys()), cutRows)

    for r in rows:
        if r["v_init_V"] == 0.90 and r["bl_hold_V"] == 0.0 and r["stim_mode"] == "standby":
            print(
                f"  [G5b T={r['temp_C']}C WL={r['wl_hold_V']:+.2f}V] I_leak={r['i_leak_init_pA']:.3f} pA | "
                f"tau={r['tau_leak_us']:.1f} us | t_1%={r['t_1pct_us']} us ({r['infer_passes_per_1pct_refresh']} passes) | "
                f"t_cut={r['t_cutoff_030V_us']} us | refresh_OH={r['refresh_energy_overhead_pct']:.4f}%",
                flush=True,
            )
    cHi = cutRows[0]
    cLo = [r for r in cutRows if abs(r["v_cap_V"] - 0.30) < 0.01][0]
    cMin = cutRows[-1]
    print(
        f"  [G5b Auto-Cutoff] V_cap=0.90V: {cHi['rate_GHz']:.2f} GHz ({cHi['p_uW']:.2f} uW) -> "
        f"0.30V: {cLo['rate_GHz']:.2f} GHz ({cLo['p_nW']:.2f} nW) -> "
        f"0.15V: {cMin['rate_GHz']:.2f} GHz ({cMin['p_nW']:.2f} nW)",
        flush=True,
    )
    print(f"G5b done in {time.time() - t0:.1f}s", flush=True)


def runG5cSuite(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    print("Running G5c: low-voltage VDD=0.60 V survivability and speed-vs-energy Pareto", flush=True)
    vdds = [0.60, 0.75, 0.90]

    calJobs = [(vdd, k, workRoot) for vdd in vdds for k in range(4)]
    with ProcessPoolExecutor(max_workers=min(workers, 12)) as ex:
        cals = list(ex.map(_g5cCalHmixWorker, calJobs))
    hByVdd = {}
    for vdd in vdds:
        sub = sorted([c for c in cals if c[0] == vdd], key=lambda x: x[1])
        m0 = sub[0][2]
        hByVdd[vdd] = ([c[2] / max(m0, 1e-9) for c in sub], [c[3] for c in sub])

    rng = random.Random(555)
    pairs = [
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
    ]
    while len(pairs) < 16:
        pairs.append((
            [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)],
            [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)],
        ))

    hetJobs = [(vdd, idx, xv, wv, hByVdd[vdd][0], hByVdd[vdd][1], workRoot) for vdd in vdds for idx, (xv, wv) in enumerate(pairs)]
    diffJobs = [(vdd, k, workRoot) for vdd in vdds for k in (2, 5)]
    cfcJobs = [(vdd, workRoot) for vdd in vdds]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        fHet = [ex.submit(_g5cHetPairWorker, j) for j in hetJobs]
        fDif = [ex.submit(_g5cDiffWorker, j) for j in diffJobs]
        fCfc = [ex.submit(_g5cCfcWorker, j) for j in cfcJobs]
        rowsHet = sorted([f.result() for f in fHet], key=lambda r: (r["vdd_V"], r["pair_idx"]))
        rowsDif = sorted([f.result() for f in fDif], key=lambda r: (r["vdd_V"], r["k_tones"]))
        rowsCfc = sorted([f.result() for f in fCfc], key=lambda r: r["vdd_V"])

    writeCsv(os.path.join(outDir, "g5c_vdd_heterodyne_dot.csv"), g5cHetFields, rowsHet)
    writeCsv(os.path.join(outDir, "g5c_vdd_26t_diff.csv"), g5cDiffFields, rowsDif)
    writeCsv(os.path.join(outDir, "g5c_vdd_cfc16.csv"), g5cCfcFields, rowsCfc)

    mgdJobs = []
    for vdd in vdds:
        cfg = vddConfigs[vdd]
        fCCap = 5.81 if vdd >= 0.85 else (4.2 if vdd >= 0.70 else 2.8)
        hInv = [(math.hypot(1.0, fk / fCCap), math.atan(fk / fCCap)) for fk in cfg["mgd_f_pert"]]
        tgt = _simFdmMgd52t(
            cfg["mgd_w_star"], [0.0] * 4, hInv, vdd,
            cfg["mgd_vb_l1"], cfg["mgd_vb_l2"], cfg["mgd_st_dc"], cfg["mgd_sref"],
            cfg["v_wl"], cfg["mgd_f_live"], cfg["mgd_f_pert"], None, workRoot, f"g5c_mgd_tgt_v{int(vdd * 100)}",
        )
        mgdJobs.append((
            None, vdd, cfg["mgd_vb_l1"], cfg["mgd_vb_l2"], cfg["mgd_st_dc"],
            cfg["mgd_sref"], cfg["v_wl"], cfg["mgd_f_live"], cfg["mgd_f_pert"],
            cfg["mgd_w_init"], tgt["y0"], tgt["y1"], 12, workRoot,
        ))
    rowsMgd = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_trainFdmMgdChip, mgdJobs):
            rowsMgd.extend(res)
    rowsMgd.sort(key=lambda r: (r["vdd_V"], r["epoch"]))
    writeCsv(os.path.join(outDir, "g5c_vdd_fdm_mgd_train.csv"), g5a4MgdFields, rowsMgd)

    paretoRows = []
    for vdd in vdds:
        sh = [r for r in rowsHet if abs(r["vdd_V"] - vdd) < 1e-4]
        r2H = pearsonR2([r["true_dot"] for r in sh], [r["if_cos_GHz"] for r in sh])
        fsH = 0.5 * (abs(sh[2]["if_cos_GHz"]) + abs(sh[3]["if_cos_GHz"]))
        bxH = 100.0 * abs(sh[0]["if_cos_GHz"]) / max(fsH, 1e-9)
        f0H = statistics.mean(r["f0_GHz"] for r in sh)
        swH = statistics.mean(r["sw_V"] for r in sh)
        pH = statistics.mean(r["p_13T_uW"] for r in sh)
        fjSp = statistics.mean(r["fj_per_spike"] for r in sh)
        fjMac = (pH * vddConfigs[vdd]["t_win_het"]) / 4.0  # coherent window energy / 4 MACs (uW * ns = fJ)

        sd2 = [r for r in rowsDif if abs(r["vdd_V"] - vdd) < 1e-4 and r["k_tones"] == 2][0]
        sd5 = [r for r in rowsDif if abs(r["vdd_V"] - vdd) < 1e-4 and r["k_tones"] == 5][0]
        sm = [r for r in rowsMgd if abs(r["vdd_V"] - vdd) < 1e-4]
        sc = [r for r in rowsCfc if abs(r["vdd_V"] - vdd) < 1e-4][0]
        dropM = 100.0 * (1.0 - sm[-1]["loss_norm"])
        paretoRows.append({
            "vdd_V": vdd,
            "f0_13T_GHz": round(f0H, 3),
            "sw_13T_V": round(swH, 4),
            "p_13T_uW": round(pH, 3),
            "fj_per_spike": round(fjSp, 4),
            "het_k4_r2": round(r2H, 6),
            "het_x2_bias_pct": round(bxH, 4),
            "het_fj_per_mac_10ns": round(fjMac, 3),
            "diff_k2_sinad_dB": sd2["sinad_diff_dB"],
            "diff_k5_sinad_dB": sd5["sinad_diff_dB"],
            "diff_k2_imd2_supp_dB": sd2["imd2_supp_dB"],
            "mgd_loss_drop_pct": round(dropM, 2),
            "mgd_final_nrmse_pct": sm[-1]["traj_nrmse_pct"],
            "mgd_p_52T_uW": round(statistics.mean(r["p_52T_uW"] for r in sm), 3),
            "cfc_item_r2": sc["item_r2"],
            "cfc_nrmse_pct": sc["item_nrmse_pct"],
            "cfc_throughput_Gitems_s": sc["throughput_Gitems_s"],
            "cfc_fj_per_item": sc["fj_per_item"],
        })
        print(
            f"  [G5c Pareto VDD={vdd:.2f}V] f0={f0H:.2f}G P_13T={pH:.2f}uW ({fjSp:.3f} fJ/sp) | "
            f"Het K4 R2={r2H:.5f} (bias={bxH:.3f}%) | Diff K2={sd2['sinad_diff_dB']:.1f} K5={sd5['sinad_diff_dB']:.1f} dB | "
            f"MGD drop={dropM:.2f}% (NRMSE={sm[-1]['traj_nrmse_pct']:.2f}%, {paretoRows[-1]['mgd_p_52T_uW']:.1f}uW) | "
            f"CFC R2={sc['item_r2']:.5f} ({sc['fj_per_item']:.2f} fJ/item)",
            flush=True,
        )
    writeCsv(os.path.join(outDir, "g5c_vdd_pareto_summary.csv"), g5cParetoFields, paretoRows)
    print(f"G5c done in {time.time() - t0:.1f}s", flush=True)


def runG5cHetOnly(workers: int, outDir: str, workRoot: str):
    """Refresh G5c Mod-6 K=4 heterodyne dot CSV and rebuild the Pareto summary from existing CSVs."""
    t0 = time.time()
    print("Refreshing G5c Mod-6 K=4 heterodyne dot", flush=True)
    vdds = [0.60, 0.75, 0.90]
    calJobs = [(vdd, k, workRoot) for vdd in vdds for k in range(4)]
    with ProcessPoolExecutor(max_workers=min(workers, 12)) as ex:
        cals = list(ex.map(_g5cCalHmixWorker, calJobs))
    hByVdd = {}
    for vdd in vdds:
        sub = sorted([c for c in cals if c[0] == vdd], key=lambda x: x[1])
        m0 = sub[0][2]
        hByVdd[vdd] = ([c[2] / max(m0, 1e-9) for c in sub], [c[3] for c in sub])
        print(f"  [G5c Cal VDD={vdd:.2f}V] H_mix={[round(x, 4) for x in hByVdd[vdd][0]]} ph={[round(x, 2) for x in hByVdd[vdd][1]]}", flush=True)

    rng = random.Random(555)
    pairs = [
        ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
    ]
    while len(pairs) < 16:
        pairs.append((
            [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)],
            [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)],
        ))

    hetJobs = [(vdd, idx, xv, wv, hByVdd[vdd][0], hByVdd[vdd][1], workRoot) for vdd in vdds for idx, (xv, wv) in enumerate(pairs)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rowsHet = sorted(list(ex.map(_g5cHetPairWorker, hetJobs)), key=lambda r: (r["vdd_V"], r["pair_idx"]))
    writeCsv(os.path.join(outDir, "g5c_vdd_heterodyne_dot.csv"), g5cHetFields, rowsHet)

    def _readCsv(name):
        with open(os.path.join(outDir, name), "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    rowsDif = _readCsv("g5c_vdd_26t_diff.csv")
    rowsMgd = _readCsv("g5c_vdd_fdm_mgd_train.csv")
    rowsCfc = _readCsv("g5c_vdd_cfc16.csv")

    paretoRows = []
    for vdd in vdds:
        sh = [r for r in rowsHet if abs(r["vdd_V"] - vdd) < 1e-4]
        r2H = pearsonR2([r["true_dot"] for r in sh], [r["if_cos_GHz"] for r in sh])
        fsH = 0.5 * (abs(sh[2]["if_cos_GHz"]) + abs(sh[3]["if_cos_GHz"]))
        bxH = 100.0 * abs(sh[0]["if_cos_GHz"]) / max(fsH, 1e-9)
        f0H = statistics.mean(r["f0_GHz"] for r in sh)
        swH = statistics.mean(r["sw_V"] for r in sh)
        pH = statistics.mean(r["p_13T_uW"] for r in sh)
        fjSp = statistics.mean(r["fj_per_spike"] for r in sh)
        fjMac = (pH * vddConfigs[vdd]["t_win_het"]) / 4.0

        sd2 = [r for r in rowsDif if abs(float(r["vdd_V"]) - vdd) < 1e-4 and int(r["k_tones"]) == 2][0]
        sd5 = [r for r in rowsDif if abs(float(r["vdd_V"]) - vdd) < 1e-4 and int(r["k_tones"]) == 5][0]
        sm = [r for r in rowsMgd if abs(float(r["vdd_V"]) - vdd) < 1e-4]
        sc = [r for r in rowsCfc if abs(float(r["vdd_V"]) - vdd) < 1e-4][0]
        dropM = 100.0 * (1.0 - float(sm[-1]["loss_norm"]))
        paretoRows.append({
            "vdd_V": vdd,
            "f0_13T_GHz": round(f0H, 3),
            "sw_13T_V": round(swH, 4),
            "p_13T_uW": round(pH, 3),
            "fj_per_spike": round(fjSp, 4),
            "het_k4_r2": round(r2H, 6),
            "het_x2_bias_pct": round(bxH, 4),
            "het_fj_per_mac_10ns": round(fjMac, 3),
            "diff_k2_sinad_dB": float(sd2["sinad_diff_dB"]),
            "diff_k5_sinad_dB": float(sd5["sinad_diff_dB"]),
            "diff_k2_imd2_supp_dB": float(sd2["imd2_supp_dB"]),
            "mgd_loss_drop_pct": round(dropM, 2),
            "mgd_final_nrmse_pct": float(sm[-1]["traj_nrmse_pct"]),
            "mgd_p_52T_uW": round(statistics.mean(float(r["p_52T_uW"]) for r in sm), 3),
            "cfc_item_r2": float(sc["item_r2"]),
            "cfc_nrmse_pct": float(sc["item_nrmse_pct"]),
            "cfc_throughput_Gitems_s": float(sc["throughput_Gitems_s"]),
            "cfc_fj_per_item": float(sc["fj_per_item"]),
        })
        print(
            f"  [G5c Pareto VDD={vdd:.2f}V] f0={f0H:.2f}G P_13T={pH:.2f}uW ({fjSp:.3f} fJ/sp) | "
            f"Het K4 R2={r2H:.5f} (bias={bxH:.3f}%, orth={100.0 * abs(sh[1]['if_cos_GHz']) / max(fsH, 1e-9):.3f}%) | "
            f"Diff K2={sd2['sinad_diff_dB']} K5={sd5['sinad_diff_dB']} dB | MGD drop={dropM:.2f}% | CFC R2={sc['item_r2']}",
            flush=True,
        )
    writeCsv(os.path.join(outDir, "g5c_vdd_pareto_summary.csv"), g5cParetoFields, paretoRows)
    print(f"G5c heterodyne refresh done in {time.time() - t0:.1f}s", flush=True)


def runG5a4JeffOnly(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    healChips = [5, 8, 9, 10, 12]
    print(f"Running G5a4 Jeffress-STDP + homeostatic plasticity on MC chips {healChips}", flush=True)
    rowsJeff = []
    with ProcessPoolExecutor(max_workers=min(workers, 5)) as ex:
        for res in ex.map(_trainJeffressMcChip, [(cid, workRoot) for cid in healChips]):
            rowsJeff.extend(res)
    rowsJeff.sort(key=lambda r: (r["chip_id"], r["epoch"]))
    writeCsv(os.path.join(outDir, "g5a4_mc_selfheal_jeffress.csv"), g5a4JeffFields, rowsJeff)
    for cid in healChips:
        sj = [r for r in rowsJeff if r["chip_id"] == cid]
        print(
            f"  [G5a4 Jeffress+Homeo Chip {cid:02d}] dt={sj[0]['dt_arr_ps']:+.2f}->{sj[-1]['dt_arr_ps']:+.4f} ps | "
            f"w_coinc: {sj[0]['w_coinc_V']:.3f}->{sj[-1]['w_coinc_V']:.3f}V | sw_tgt={sj[-1]['sw_tgt_V']:.3f}V (nf={sj[-1]['nf_tgt']}) "
            f"vs sw_dis={sj[-1]['sw_dis_V']:.4f}V (nf={sj[-1]['nf_dis']}) -> contrast={sj[-1]['contrast_dB']:+.2f} dB",
            flush=True,
        )
    print(f"G5a4 Jeffress refresh done in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "g5a", "g5a4_jeff", "g5b", "g5c", "g5c_het", "all"], default="sanity")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-mc", dest="nMc", type=int, default=30)
    ap.add_argument("--r-strong-kohm", dest="rStrongKohm", type=float, default=22.0)
    ap.add_argument("--a-strong-v", dest="aStrongV", type=float, default=0.080)
    ap.add_argument("--out-dir", dest="outDir", default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--work-root", dest="workRoot", default=os.path.join(os.getcwd(), "tmp_work"))
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)
    tStart = time.time()

    if args.mode == "sanity":
        runSanity(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g5a":
        runG5aSuite(args.workers, args.outDir, args.workRoot, args.nMc, args.rStrongKohm, args.aStrongV)
    elif args.mode == "g5a4_jeff":
        runG5a4JeffOnly(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g5b":
        runG5bSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g5c":
        runG5cSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g5c_het":
        runG5cHetOnly(args.workers, args.outDir, args.workRoot)
    elif args.mode == "all":
        runG5aSuite(args.workers, args.outDir, args.workRoot, args.nMc, args.rStrongKohm, args.aStrongV)
        runG5bSuite(args.workers, args.outDir, args.workRoot)
        runG5cSuite(args.workers, args.outDir, args.workRoot)

    print(f"Stage G5 ({args.mode}) total elapsed: {time.time() - tStart:.1f}s", flush=True)


if __name__ == "__main__":
    main()
