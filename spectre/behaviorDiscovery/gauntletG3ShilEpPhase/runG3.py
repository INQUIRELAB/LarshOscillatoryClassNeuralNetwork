#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Multi-process sharded Spectre runner for Gauntlet Stage G3:
Annealed 2:1 SHIL Ising optimization, Larsh-OIM-EP / hEP, PhaseProp, and predictive cancellation.

  - G3a (Topology 8 -- Annealed 2:1 SHIL):
      (G3a1) Disjoint A/B -> Relay -> C phase routing with linear A_SHIL(t): 0 -> 0.045 V
             annealing ramp on the relay/target rail, tested from both init0 and init180
             against static-SHIL negative controls.
      (G3a2) 4-spin square (C4), 4-spin frustrated diamond (K4-e), 6-spin ring (C6), and
             8-spin frustrated Mobius ladder (M8, 104T) Max-Cut Ising benchmarks across
             10 randomized symmetry-broken startup phase seeds (annealed vs static SHIL).

  - G3b (Algorithm 5 -- Symmetric Larsh-OIM-EP and single-pass lock-in hEP):
      4-spin (52T) reciprocally coupled Larsh network (2 inputs, 1 hidden, 1 output, 5 edges)
      with strictly symmetric passive inter-node couplers (n1_i <-> n1_j).
      (1) Exact gradient audit across 2 distinct weight states (10 edge gradients total):
          compares (+beta, -beta) EP contrast and single-pass sinusoidal lock-in hEP
          (f_nudge = 0.25 GHz DSB-SC carrier nudge) against Spectre central finite
          differences (L(g+h)-L(g-h))/(2h), plus beta=0 negative controls.
      (2) 8-step closed-loop local EP training driving output phase phi_3 onto phi_target.

  - G3c (Algorithm 4 PhaseProp and Algorithm 12 anti-phase predictive cancellation):
      (G3c1) 1:1 injection-locked pure PM verification: free-running omega_0(w) and
             locked phi(w) sweep comparing analytical Adler Jacobian dphi/dw against
             Spectre central FD; closed-loop PhaseProp phase regression with tongue-margin
             clamping; and polar complex (r=E_pp(vbias), phi(w)) co-encoding test.
      (G3c2) 2-neuron 0-T shared_bus (-180 deg) predictive cancellation: carrier fundamental
             f_0 null sweep, downstream error-detector XERR rejection of 2*f_0 ripple,
             and K=3 multi-tone sensory vs prediction residual cancellation.

Target PDK: TSMC 16 nm FinFET (TT corner parameterized via TSMC_N16_PDK_MODEL).
Uses Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import cmath
import csv
import math
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

pdkModelPath = os.environ.get(
    "TSMC_N16_PDK_MODEL",
    "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
)
pdkCornerTt = os.environ.get("TSMC_N16_SECTION_TT", "TTMacro_MOS_MOSCAP")
pdkInclude = f'include "{pdkModelPath}" section={pdkCornerTt}'
spectreBin = os.environ.get("SPECTRE_BIN", "spectre")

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

vWl = 1.25


def runSpectreJob(shardDir: str, scsText: str):
    os.makedirs(shardDir, exist_ok=True)
    scsPath = os.path.join(shardDir, "sim.scs")
    rawPath = os.path.join(shardDir, "sim.raw")
    logPath = os.path.join(shardDir, "sim.log")
    with open(scsPath, "w", encoding="utf-8", newline="\n") as f:
        f.write(scsText)
    lastRc = -1
    for attempt in range(3):
        proc = subprocess.run(
            [spectreBin, "-format", "nutascii", "sim.scs", "=log", "sim.log"],
            cwd=shardDir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        lastRc = proc.returncode
        if lastRc == 0 and os.path.isfile(rawPath):
            return rawPath, logPath
        time.sleep(1.0 + attempt)
    tail = ""
    if os.path.isfile(logPath):
        with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
            tail = "".join(lf.readlines()[-30:])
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


def resampleUniform(tList, vList, t0: float, t1: float, dt: float):
    nPts = int(round((t1 - t0) / dt)) + 1
    outT = [t0 + k * dt for k in range(nPts)]
    outV = [0.0] * nPts
    n = len(tList)
    if n == 0:
        return outT, outV
    j = 0
    for k, tk in enumerate(outT):
        while j < n - 2 and tList[j + 1] < tk:
            j += 1
        tA = tList[j]
        tB = tList[j + 1] if j + 1 < n else tA
        if tB > tA and tA <= tk <= tB:
            outV[k] = vList[j] + ((tk - tA) / (tB - tA)) * (vList[j + 1] - vList[j])
        elif tk <= tA:
            outV[k] = vList[j]
        else:
            outV[k] = vList[min(j + 1, n - 1)]
    return outT, outV


def writeCsv(path: str, fieldnames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def saveTraceCsv(path: str, colsDict: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(colsDict.keys())
    n = len(colsDict[keys[0]])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([f"{colsDict[k][i]:.9e}" for k in keys])


def wrapPi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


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
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = aug[i][n]
        for j in range(i + 1, n):
            acc -= aug[i][j] * sol[j]
        sol[i] = acc / aug[i][i] if abs(aug[i][i]) > 1e-30 else 0.0
    return sol


def fitMultiFreq(tPts, yPts, freqsHz: list[float], tRef: float = 0.0):
    m = len(tPts)
    kCnt = len(freqsHz)
    p = 1 + 2 * kCnt
    if m < p + 2 or kCnt == 0:
        dc = (sum(yPts) / m) if m > 0 else 0.0
        zeros = [0.0] * kCnt
        return dc, zeros, zeros, zeros, 0.0, 0.0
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
    coef = _solveLinear(xtx, xty)
    dc = coef[0]
    cosC = [coef[1 + 2 * j] for j in range(kCnt)]
    sinC = [coef[2 + 2 * j] for j in range(kCnt)]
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


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.05, hystFrac: float = 0.25):
    """
    Per-cycle extraction with 25% hysteresis threshold to suppress double-hump
    and SHIL supply-ripple double counting.
    Returns (tRise, tPk, envPp, (tFr, fInst), trueRateGhz, swAll).
    """
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], []), 0.0, 0.0
    tDur = tWin[-1] - tWin[0]
    vMaxAll, vMinAll = max(vWin), min(vWin)
    swAll = vMaxAll - vMinAll
    if swAll < minSwing:
        return [], [], [], ([], []), 0.0, swAll

    hyst = max(0.025, hystFrac * swAll)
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
    return tRise, tPk, envPp, (tFr, fInst), trueRate, swAll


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


def computePlvAndPhase(edgesA, edgesB, tStart: float, tEnd: float, nGrid: int = 1200):
    """Returns (plv11, dphi11Deg in [-180, 180], faGhz, fbGhz)."""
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


def computePhaseVsClock(edges, fRefGhz: float, tRef: float, tStart: float, tEnd: float):
    """
    Returns (plv, phaseRad in [-pi, pi], phaseDeg, fOutGhz).
    Uses standard oscillator phase convention theta(t) = 2*pi*fRef*t + phi, so rising
    edges satisfy 2*pi*fRef*(tRise - tRef) + phi = 0 mod 2*pi (earlier edge -> higher phi).
    """
    es = [t for t in edges if tStart <= t <= tEnd]
    fOut = (len(es) - 1) / ((es[-1] - es[0]) * 1e9) if len(es) >= 4 and es[-1] > es[0] else 0.0
    if len(es) < 6:
        return 0.0, 0.0, 0.0, fOut
    wRef = 2.0 * math.pi * fRefGhz * 1e9
    z = sum(cmath.exp(-1j * wRef * (tr - tRef)) for tr in es) / len(es)
    ph = cmath.phase(z)
    return abs(z), ph, math.degrees(ph), fOut


def computeCycleDphiSeries(edgesA, edgesB, tStart: float, tEnd: float):
    """Cycle-by-cycle relative phase dphi(t) = phi_a(t) - phi_b(t) in [-pi, pi] at each rising edge of a."""
    ea = [t for t in edgesA if tStart <= t <= tEnd]
    eb = [t for t in edgesB if tStart <= t <= tEnd]
    if len(ea) < 8 or len(eb) < 8:
        return [], [], []
    tLo = max(ea[0], eb[0])
    tHi = min(ea[-1], eb[-1])
    eaIn = [t for t in ea if tLo <= t <= tHi]
    if len(eaIn) < 6:
        return [], [], []
    pb = phaseSeriesFromEdges(eaIn, eb)
    tOut, dphiRad, cosDphi = [], [], []
    for k, tk in enumerate(eaIn):
        dp = wrapPi(-pb[k])
        tOut.append(tk)
        dphiRad.append(dp)
        cosDphi.append(math.cos(dp))
    return tOut, dphiRad, cosDphi


def computePowerUw(tList, vddVal: float, iList, t0: float, t1: float):
    eJ, dur = 0.0, 0.0
    for k in range(len(tList) - 1):
        ta, tb = tList[k], tList[k + 1]
        if tb <= t0 or ta >= t1:
            continue
        dt = tb - ta
        eJ += 0.5 * (-vddVal * iList[k] - vddVal * iList[k + 1]) * dt
        dur += dt
    return (eJ / dur * 1e6) if dur > 0 else 0.0


def pearsonR2(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    den = math.sqrt(dx * dy)
    return (num / den) ** 2 if den > 1e-24 else 0.0


def cosSimilarity(xs, ys):
    nx = math.sqrt(sum(x * x for x in xs))
    ny = math.sqrt(sum(y * y for y in ys))
    if nx < 1e-24 or ny < 1e-24:
        return 0.0
    return sum(xs[i] * ys[i] for i in range(len(xs))) / (nx * ny)


def measureF0Ref(
    vdd: float,
    wDram: float,
    vStim: float,
    workRoot: str,
    tag: str,
    extraLoadLines: list[str] | None = None,
):
    shardDir = os.path.join(workRoot, f"ref_{tag}")
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    lines = [
        f"// Ref f0 | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        f"V_VDD  (vdd_r 0) vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias 0) vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        f"V_BL   (bl 0)    vsource dc={wDram:.4f} type=dc",
        f"V_STIM (stim 0)  vsource type=pulse val0=0 val1={vStim:.4f} delay=1.0n rise=5p fall=5p width=20n period=100n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
    ]
    if extraLoadLines:
        lines.extend(extraLoadLines)
    lines.extend([
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save n1_0 vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=10n skipdc=yes maxstep=1p outputstart=3n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    f0 = 0.0
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["n1_0"], 3.5e-9, 9.5e-9, 1.0e-12)
        edges, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
        if len(edges) >= 10:
            f0 = (len(edges) - 1) / ((edges[-1] - edges[0]) * 1e9)
    shutil.rmtree(shardDir, ignore_errors=True)
    return f0


def _probe2spinCoupler(args):
    """Measure polarity (0 deg ferromagnetic vs 180 deg antiferromagnetic) and lock strength of passive couplers."""
    kind, valStr, wVal, workRoot = args
    tag = f"probe_{kind}_{valStr}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    lines = [
        f"// 2-Spin Passive Symmetric Coupler Probe | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        f"V_BLA  (bl_a 0)  vsource dc={wVal:.4f} type=dc",
        f"V_BLB  (bl_b 0)  vsource dc={wVal:.4f} type=dc",
        # Symmetry-broken T0/3 (~5.4 ps) startup stagger
        "V_STA  (st_a 0)  vsource type=pulse val0=0 val1=0.90 delay=2.0000n rise=2p fall=2p width=30n period=100n",
        "V_STB  (st_b 0)  vsource type=pulse val0=0 val1=0.90 delay=2.0054n rise=2p fall=2p width=30n period=100n",
    ]
    if kind == "shared_bus":
        lines.extend([
            "XA (vdd_r 0 st_a bl_a wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 st_b bl_b wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "ic bus_ab=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
        ])
    else:
        lines.extend([
            "XA (vdd_r 0 st_a bl_a wl vbias out_a cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 st_b bl_b wl vbias out_b cap_b vg_b n1_b) larsh_cell",
        ])
        if kind == "out_R":
            lines.append(f"R_C (out_a out_b) resistor r={valStr}")
        elif kind == "out_C":
            lines.append(f"C_C (out_a out_b) capacitor c={valStr}")
        elif kind == "n1_R":
            lines.append(f"R_C (n1_a n1_b) resistor r={valStr}")
        elif kind == "n1_C":
            lines.append(f"C_C (n1_a n1_b) capacitor c={valStr}")
        elif kind == "out_to_n1_R":
            lines.append(f"R_C1 (out_a n1_b) resistor r={valStr}")
            lines.append(f"R_C2 (out_b n1_a) resistor r={valStr}")
        elif kind == "out_to_n1_C":
            lines.append(f"C_C1 (out_a n1_b) capacitor c={valStr}")
            lines.append(f"C_C2 (out_b n1_a) capacitor c={valStr}")
        lines.append("ic out_a=0 out_b=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0")
    lines.extend([
        "save n1_a n1_b",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1.5p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    res = {"kind": kind, "val": valStr, "plv": 0.0, "dphi_deg": 0.0, "fa": 0.0, "fb": 0.0}
    for sig in iterNutasciiBlocks(rawPath):
        tu, va = resampleUniform(sig["time"], sig["n1_a"], 5.0e-9, 13.5e-9, 1.5e-12)
        _, vb = resampleUniform(sig["time"], sig["n1_b"], 5.0e-9, 13.5e-9, 1.5e-12)
        ea, _, _, _, _, _ = extractCyclesStrict(tu, va, minSwing=0.10, hystFrac=0.25)
        eb, _, _, _, _, _ = extractCyclesStrict(tu, vb, minSwing=0.10, hystFrac=0.25)
        plv, dphi, fa, fb = computePlvAndPhase(ea, eb, 10.0e-9, 13.5e-9, nGrid=800)
        res.update({"plv": round(plv, 4), "dphi_deg": round(dphi, 2), "fa": round(fa, 4), "fb": round(fb, 4)})
    shutil.rmtree(shardDir, ignore_errors=True)
    return res


g3a1Fields = [
    "sample_id", "shil_mode", "t_ramp_ns", "init_C_tag", "w_RA_V", "w_RB_V",
    "f_A_GHz", "f_B_GHz", "f_C_GHz",
    "plv_AB", "dphi_AB_deg", "plv_AC", "dphi_AC_deg", "plv_BC", "dphi_BC_deg",
    "bound_target", "expected_target", "routing_correct", "p_total_uW",
]

g3a2Fields = [
    "sample_id", "graph", "n_spins", "n_edges", "cut_opt", "shil_mode", "seed",
    "coupler_type", "coupler_val", "f_shil_GHz", "f_mean_GHz",
    "min_spin_plv", "max_bin_phase_err_deg", "cut_value", "cut_ratio",
    "is_ground_state", "spin_bits", "p_total_uW",
]


def _makeShilRailLines(
    railName: str,
    dcName: str,
    envName: str,
    carName: str,
    vdd: float,
    fShilGhz: float,
    aMax: float,
    tStartNs: float,
    tEndNs: float,
    shilMode: str,
    tStaticOnNs: float = 2.0,
):
    """Generate Spectre bsource lines for static or linearly annealed 2:1 SHIL modulation on VDD."""
    out = [
        f"V_{dcName}  ({dcName} 0) vsource dc={vdd:.4f} type=dc",
        f"V_{carName} ({carName} 0) vsource type=sine sinedc=0 ampl=1.0 freq={fShilGhz:.6f}G delay=2.0n",
    ]
    if shilMode == "static":
        if tStaticOnNs <= 2.0:
            out.append(f"V_{envName} ({envName} 0) vsource dc={aMax:.5f} type=dc")
        else:
            out.append(
                f"V_{envName} ({envName} 0) vsource type=pwl "
                f"wave=[0 0 {tStaticOnNs:.4f}n 0 {tStaticOnNs + 0.05:.4f}n {aMax:.5f} 30n {aMax:.5f}]"
            )
    else:
        out.append(
            f"V_{envName} ({envName} 0) vsource type=pwl "
            f"wave=[0 0 {tStartNs:.4f}n 0 {tEndNs:.4f}n {aMax:.5f} 30n {aMax:.5f}]"
        )
    out.append(f"B_{railName} ({railName} {dcName}) bsource v=v({envName})*v({carName})")
    return out


def runG3a1DisjointRoutingShard(args):
    """
    Annealed vs static 2:1 SHIL disjoint A/B -> Relay -> C phase routing.
    XA (0 deg) and XB (180 deg) start with T0/2 stagger and lock on reference 2:1 SHIL rail vdd_ref.
    XRA (w_RA), XRB (w_RB), and XC (init0 / init180) run on vdd_ann (ramped 0 -> 0.045 V over tRampNs
    vs static 0.045 V). Buffered unidirectional AC coupling (out -> 10f + R -> n1) prevents back-pull
    and OFF-state feedthrough when a relay weight is subthreshold.
    """
    (
        shilMode,
        tRampNs,
        initTag,
        dlyCPs,
        wRa,
        wRb,
        f0Ghz,
        rInOhm,
        rOutOhm,
        workRoot,
        wfDir,
    ) = args
    fShil = 2.0 * f0Ghz
    t0Ps = 1000.0 / f0Ghz
    tag = f"g3a1_{shilMode}_tr{tRampNs:.0f}_{initTag}_ra{wRa:.2f}_rb{wRb:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)

    tR0 = 3.5
    tR1 = tR0 + max(0.5, tRampNs)
    tStop = max(15.0, tR1 + 6.5)
    tMeas0 = tStop - 4.5
    tMeas1 = tStop - 0.5

    lines = [
        f"// G3a1 Annealed 2:1 SHIL Disjoint Routing | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
    ]
    # Clamped source rail: static 2:1 SHIL at A_SHIL = 0.045 V (bistable, low tongue bend)
    lines.extend(_makeShilRailLines("vdd_ref", "vdd_rm", "env_ref", "car_ref", 0.90, fShil, 0.045, 2.30, 2.35, "static", tStaticOnNs=2.30))
    # Computational rail (XRA, XRB, XC): ramped 0 -> 0.045 V over tRampNs vs static @ 2.00 ns
    lines.extend(_makeShilRailLines("vdd_ann", "vdd_am", "env_ann", "car_ann", 0.90, fShil, 0.045, tR0, tR1, shilMode, tStaticOnNs=2.00))

    lines.extend([
        "V_BIAS   (vbias 0)  vsource dc=0.50 type=dc",
        f"V_WL     (wl 0)     vsource dc={vWl:.4f} type=dc",
        "V_STA    (st_a 0)   vsource type=pulse val0=0 val1=0.90 delay=2.0000n rise=2p fall=2p width=30n period=100n",
        f"V_STB    (st_b 0)   vsource type=pulse val0=0 val1=0.90 delay={2.0 + 0.5 * t0Ps * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
        f"V_STRA   (st_ra 0)  vsource type=pulse val0=0 val1=0.90 delay={2.0 + 0.25 * t0Ps * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
        f"V_STRB   (st_rb 0)  vsource type=pulse val0=0 val1=0.90 delay={2.0 + 0.25 * t0Ps * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
        f"V_STC    (st_c 0)   vsource type=pulse val0=0 val1=0.90 delay={2.0 + dlyCPs * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
        "V_BL_SRC (bl_src 0) vsource dc=0.70 type=dc",
        f"V_BL_RA  (bl_ra 0)  vsource dc={wRa:.4f} type=dc",
        f"V_BL_RB  (bl_rb 0)  vsource dc={wRb:.4f} type=dc",
        "XA  (vdd_ref 0 st_a  bl_src wl vbias out_a  cap_a  vg_a  n1_a)  larsh_cell",
        "XB  (vdd_ref 0 st_b  bl_src wl vbias out_b  cap_b  vg_b  n1_b)  larsh_cell",
        "R_AB (out_a out_b) resistor r=4k",
        # Matched AC virtual-ground output loading (20 fF + 2 kOhm) across XRA, XRB, XC
        "C_LD_RA (out_ra mld_ra) capacitor c=20f",
        "R_LD_RA (mld_ra 0)      resistor  r=2k",
        "C_LD_RB (out_rb mld_rb) capacitor c=20f",
        "R_LD_RB (mld_rb 0)      resistor  r=2k",
        "C_LD_C  (out_c  mld_c)  capacitor c=20f",
        "R_LD_C  (mld_c  0)      resistor  r=2k",
        # Matched n1 AC damping on XA, XB, XRA, XRB to match XC's two parallel R_out branches
        "C_DM_A  (n1_a  mdm_a)   capacitor c=10f",
        f"R_DM_A  (mdm_a 0)       resistor  r={0.5 * rOutOhm:.1f}",
        "C_DM_B  (n1_b  mdm_b)   capacitor c=10f",
        f"R_DM_B  (mdm_b 0)       resistor  r={0.5 * rOutOhm:.1f}",
        "C_DM_RA (n1_ra mdm_ra)  capacitor c=10f",
        f"R_DM_RA (mdm_ra 0)      resistor  r={rInOhm:.1f}",
        "C_DM_RB (n1_rb mdm_rb)  capacitor c=10f",
        f"R_DM_RB (mdm_rb 0)      resistor  r={rInOhm:.1f}",
        "XRA (vdd_ann 0 st_ra bl_ra  wl vbias out_ra cap_ra vg_ra n1_ra) larsh_cell",
        "XRB (vdd_ann 0 st_rb bl_rb  wl vbias out_rb cap_rb vg_rb n1_rb) larsh_cell",
        "XC  (vdd_ann 0 st_c  bl_src wl vbias out_c  cap_c  vg_c  n1_c)  larsh_cell",
        "C_INA (out_a  m_ina)  capacitor c=10f",
        f"R_INA (m_ina  n1_ra)  resistor  r={rInOhm:.1f}",
        "C_INB (out_b  m_inb)  capacitor c=10f",
        f"R_INB (m_inb  n1_rb)  resistor  r={rInOhm:.1f}",
        "C_OA  (out_ra m_oa)   capacitor c=10f",
        f"R_OA  (m_oa   n1_c)   resistor  r={rOutOhm:.1f}",
        "C_OB  (out_rb m_ob)   capacitor c=10f",
        f"R_OB  (m_ob   n1_c)   resistor  r={rOutOhm:.1f}",
        "ic out_a=0 out_b=0 out_ra=0 out_rb=0 out_c=0 n1_a=0 n1_b=0 n1_ra=0 n1_rb=0 n1_c=0",
        "save n1_a n1_b n1_c env_ann V_vdd_rm:p V_vdd_am:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=1p outputstart=2.5n strobeperiod=1.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pRef = computePowerUw(tAll, 0.90, sig["V_vdd_rm:p"], tMeas0 * 1e-9, tMeas1 * 1e-9)
        pAnn = computePowerUw(tAll, 0.90, sig["V_vdd_am:p"], tMeas0 * 1e-9, tMeas1 * 1e-9)
        ed = {}
        for nm in ("n1_a", "n1_b", "n1_c"):
            tu, vu = resampleUniform(tAll, sig[nm], 3.0e-9, tStop * 1e-9 - 0.1e-9, 1.5e-12)
            el, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
            ed[nm] = el
        pAb, dAb, fa, fb = computePlvAndPhase(ed["n1_a"], ed["n1_b"], tMeas0 * 1e-9, tMeas1 * 1e-9, nGrid=1200)
        pAc, dAc, _, fc = computePlvAndPhase(ed["n1_a"], ed["n1_c"], tMeas0 * 1e-9, tMeas1 * 1e-9, nGrid=1200)
        pBc, dBc, _, _ = computePlvAndPhase(ed["n1_b"], ed["n1_c"], tMeas0 * 1e-9, tMeas1 * 1e-9, nGrid=1200)

        # Two-hop buffered relay (out -> n1 x 2) produces -180 deg inverting phase routing
        errAcInv = abs(180.0 - abs(dAc))
        errBcInv = abs(180.0 - abs(dBc))
        if pAc >= 0.90 and errAcInv < 30.0:
            bound = "A_bound"
        elif pBc >= 0.90 and errBcInv < 30.0:
            bound = "B_bound"
        else:
            bound = "other"

        if wRa > wRb + 0.05:
            expected = "A_bound"
        elif wRb > wRa + 0.05:
            expected = "B_bound"
        else:
            expected = "neutral"

        ok = 1 if (expected == "neutral" or bound == expected) else 0
        row = {
            "sample_id": tag,
            "shil_mode": shilMode,
            "t_ramp_ns": tRampNs,
            "init_C_tag": initTag,
            "w_RA_V": wRa,
            "w_RB_V": wRb,
            "f_A_GHz": round(fa, 4),
            "f_B_GHz": round(fb, 4),
            "f_C_GHz": round(fc, 4),
            "plv_AB": round(pAb, 4),
            "dphi_AB_deg": round(dAb, 2),
            "plv_AC": round(pAc, 4),
            "dphi_AC_deg": round(dAc, 2),
            "plv_BC": round(pBc, 4),
            "dphi_BC_deg": round(dBc, 2),
            "bound_target": bound,
            "expected_target": expected,
            "routing_correct": ok,
            "p_total_uW": round(pRef + pAnn, 3),
        }

        if wfDir and abs(tRampNs - 4.0) < 0.1 and initTag == "init180" and (
            (abs(wRa - 0.70) < 1e-3 and abs(wRb - 0.00) < 1e-3)
            or (abs(wRa - 0.00) < 1e-3 and abs(wRb - 0.70) < 1e-3)
        ):
            tsDp, dpRad, _ = computeCycleDphiSeries(ed["n1_a"], ed["n1_c"], 3.0e-9, tStop * 1e-9 - 0.2e-9)
            if tsDp:
                step = max(1, len(tsDp) // 400)
                tSub = tsDp[::step]
                dpSub = [math.degrees(x) for x in dpRad[::step]]
                _, envSub = resampleUniform(
                    tAll,
                    sig["env_ann"],
                    tSub[0],
                    tSub[-1],
                    max(1e-12, (tSub[-1] - tSub[0]) / max(1, len(tSub) - 1)),
                )
                nM = min(len(tSub), len(envSub))
                lbl = "routeA" if wRa > wRb else "routeB"
                saveTraceCsv(
                    os.path.join(wfDir, f"wf_g3a1_{shilMode}_{lbl}_init180.csv"),
                    {"time_s": tSub[:nM], "dphi_AC_deg": dpSub[:nM], "a_shil_V": envSub[:nM]},
                )
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


maxcutGraphs = {
    "C4_square": {
        "n_spins": 4,
        "edges": [(0, 1), (1, 2), (2, 3), (3, 0)],
        "cut_opt": 4,
    },
    "K4_frust": {
        "n_spins": 4,
        "edges": [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)],
        "cut_opt": 4,
    },
    "C6_ring": {
        "n_spins": 6,
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        "cut_opt": 6,
    },
    "M8_mobius": {
        "n_spins": 8,
        "edges": [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ],
        "cut_opt": 10,
    },
}


def runG3a2MaxcutShard(args):
    """
    Annealed vs static 2:1 SHIL Max-Cut Ising solver on N=4, 6, 8 coupled Larsh spins.
    Supports out_R, out_C, n1_C, out_to_n1_R, and cross-stage ring_af_R symmetric couplers.
    """
    (
        graphName,
        shilMode,
        seed,
        couplerType,
        couplerVal,
        f0Ghz,
        aShilMax,
        tRampNs,
        workRoot,
        wfDir,
    ) = args
    g = maxcutGraphs[graphName]
    nSpins = g["n_spins"]
    edges = g["edges"]
    cutOpt = g["cut_opt"]
    fShil = 2.0 * f0Ghz
    t0Ps = 1000.0 / f0Ghz

    rng = random.Random(1000 * seed + 37 * nSpins + len(edges))
    delaysPs = [rng.uniform(0.0, t0Ps) for _ in range(nSpins)]

    aMvTag = int(round(aShilMax * 1000.0))
    tag = f"g3a2_{graphName}_{shilMode}_{couplerVal}_a{aMvTag:02d}_s{seed:02d}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)

    # Two-stage anneal: continuous XY relaxation (2.0->7.5 ns), linear SHIL ramp, then hold 5.0 ns
    tR0 = 7.5
    tR1 = tR0 + tRampNs
    tStop = tR1 + 5.0
    tMeas0 = tStop - 3.2
    tMeas1 = tStop - 0.3

    lines = [
        f"// G3a2 Max-Cut Ising Solver | {tag} coupler={couplerType}:{couplerVal}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
    ]
    lines.extend(_makeShilRailLines("vdd_r", "vdd_m", "env_shil", "car_shil", 0.90, fShil, aShilMax, tR0, tR1, shilMode))
    lines.extend([
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_BL   (bl 0)    vsource dc=0.70 type=dc",
    ])

    icParts = []
    saveNodes = ["env_shil", "V_vdd_m:p"]
    for i in range(nSpins):
        dlyNs = 2.0 + delaysPs[i] * 1e-3
        lines.append(
            f"V_ST_{i} (st_{i} 0) vsource type=pulse val0=0 val1=0.90 delay={dlyNs:.6f}n rise=2p fall=2p width=30n period=100n"
        )
        if couplerType == "ring_af_R":
            lines.append(
                f"X{i} (vdd_r 0 st_{i} bl wl vbias out_{i} cap_{i} vg_{i} n1_{i} n2_{i}) larsh_cell_ring"
            )
        else:
            lines.append(
                f"X{i} (vdd_r 0 st_{i} bl wl vbias out_{i} cap_{i} vg_{i} n1_{i}) larsh_cell"
            )
        icParts.append(f"out_{i}=0 cap_{i}=0 vg_{i}=0 n1_{i}=0")
        saveNodes.append(f"n1_{i}")

    for eidx, (u, v) in enumerate(edges):
        if couplerType == "out_R":
            lines.append(f"R_E{eidx} (out_{u} out_{v}) resistor r={couplerVal}")
        elif couplerType == "out_C":
            lines.append(f"C_E{eidx} (out_{u} out_{v}) capacitor c={couplerVal}")
        elif couplerType == "n1_C":
            lines.append(f"C_E{eidx} (n1_{u} n1_{v}) capacitor c={couplerVal}")
        elif couplerType == "out_to_n1_R":
            lines.append(f"R_E{eidx}a (out_{u} n1_{v}) resistor r={couplerVal}")
            lines.append(f"R_E{eidx}b (out_{v} n1_{u}) resistor r={couplerVal}")
        elif couplerType == "ring_af_R":
            # Symmetric cross-stage ring antiferromagnetic coupler:
            # sin(120 - dphi) + sin(-120 - dphi) = +sin(dphi) (0 deg repelling, 180 deg attracting)
            lines.append(f"C_E{eidx}a (n1_{u} m_{eidx}a) capacitor c=20f")
            lines.append(f"R_E{eidx}a (m_{eidx}a n2_{v}) resistor  r={couplerVal}")
            lines.append(f"C_E{eidx}b (n2_{u} m_{eidx}b) capacitor c=20f")
            lines.append(f"R_E{eidx}b (m_{eidx}b n1_{v}) resistor  r={couplerVal}")

    lines.extend([
        "ic " + " ".join(icParts),
        "save " + " ".join(saveNodes),
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=1p outputstart=2.5n strobeperiod=2p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_vdd_m:p"], tMeas0 * 1e-9, tMeas1 * 1e-9)
        ed = {}
        freqs = []
        for i in range(nSpins):
            tu, vu = resampleUniform(tAll, sig[f"n1_{i}"], 3.0e-9, tStop * 1e-9 - 0.1e-9, 2.0e-12)
            el, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
            ed[i] = el
            esM = [t for t in el if tMeas0 * 1e-9 <= t <= tMeas1 * 1e-9]
            fi = (len(esM) - 1) / ((esM[-1] - esM[0]) * 1e9) if len(esM) >= 5 else 0.0
            freqs.append(fi)

        spins = [1]
        plvs = []
        binErrs = []
        for i in range(1, nSpins):
            plv, dphiDeg, _, _ = computePlvAndPhase(ed[0], ed[i], tMeas0 * 1e-9, tMeas1 * 1e-9, nGrid=1000)
            plvs.append(plv)
            if abs(dphiDeg) <= 90.0:
                spins.append(1)
                binErrs.append(abs(dphiDeg))
            else:
                spins.append(-1)
                binErrs.append(abs(180.0 - abs(dphiDeg)))

        cutVal = sum(1 for (u, v) in edges if spins[u] != spins[v])
        row = {
            "sample_id": tag,
            "graph": graphName,
            "n_spins": nSpins,
            "n_edges": len(edges),
            "cut_opt": cutOpt,
            "shil_mode": shilMode,
            "seed": seed,
            "coupler_type": couplerType,
            "coupler_val": couplerVal,
            "f_shil_GHz": round(fShil, 4),
            "f_mean_GHz": round(sum(freqs) / nSpins, 4),
            "min_spin_plv": round(min(plvs) if plvs else 0.0, 4),
            "max_bin_phase_err_deg": round(max(binErrs) if binErrs else 0.0, 2),
            "cut_value": cutVal,
            "cut_ratio": round(cutVal / float(cutOpt), 4),
            "is_ground_state": 1 if cutVal == cutOpt else 0,
            "spin_bits": "".join("+" if s > 0 else "-" for s in spins),
            "p_total_uW": round(pUw, 3),
        }

        if wfDir and shilMode == "annealed" and seed == 0 and graphName in ("C4_square", "M8_mobius"):
            tGrid = [3.2e-9 + k * 0.04e-9 for k in range(int((tStop - 3.5) / 0.04))]
            p0 = phaseSeriesFromEdges(tGrid, ed[0])
            if p0 is not None:
                wfDict = {"time_s": tGrid}
                for i in range(1, nSpins):
                    piS = phaseSeriesFromEdges(tGrid, ed[i])
                    if piS is not None:
                        wfDict[f"dphi_0_{i}_deg"] = [math.degrees(wrapPi(p0[k] - piS[k])) for k in range(len(tGrid))]
                    else:
                        wfDict[f"dphi_0_{i}_deg"] = [0.0] * len(tGrid)
                _, envG = resampleUniform(tAll, sig["env_shil"], tGrid[0], tGrid[-1], 0.04e-9)
                nM = min(len(tGrid), len(envG))
                wfDict = {k: v[:nM] for k, v in wfDict.items()}
                wfDict["a_shil_V"] = envG[:nM]
                saveTraceCsv(os.path.join(wfDir, f"wf_g3a2_{graphName}_anneal_s0.csv"), wfDict)

    shutil.rmtree(shardDir, ignore_errors=True)
    return row


epEdges = [(0, 2), (1, 2), (2, 3), (0, 3), (1, 3)]  # 2 inputs (0,1), 1 hidden (2), 1 output (3)

g3bGradFields = [
    "state_id", "edge_idx", "edge_name", "g_uS",
    "fd_grad", "ep_grad", "hep_grad", "hep_ctrl_beta0",
    "sign_match_ep", "sign_match_hep",
    "phi_out_free_deg", "p_52T_uW",
]

g3bTrainFields = [
    "epoch", "phi_out_deg", "phi_target_deg", "phase_err_deg", "loss_cos",
    "g0_uS", "g1_uS", "g2_uS", "g3_uS", "g4_uS", "p_52T_uW",
]


def _runEpNetworkSim(
    gEdgesUs: list[float],
    psiInDeg: tuple[float, float],
    phiTargetDeg: float,
    nudgeMode: str,
    gNudgeUs: float,
    fRefGhz: float,
    fNudgeGhz: float,
    workRoot: str,
    tag: str,
):
    """
    4-spin (52T) symmetric reciprocally coupled Larsh network (n1_i <-> n1_j via G_ij).
    Input spins X0, X1 are phase-clamped on n1; hidden X2 and output X3 couple via
    AC-coupled passive conductances G_ij = 1/R_ij with constant total node conductance
    (180 uS) to avoid parasitic d(omega_0)/dG_ij loading shifts.
    Nudge modes: 'free', 'pos', 'neg', 'hep' (DSB-SC modulated), 'hep_0' (zero-nudge control).
    """
    shardDir = os.path.join(workRoot, tag)
    tRef = 2.0e-9
    isHep = nudgeMode in ("hep", "hep_0")
    # fNudge = 0.25 GHz -> T = 4.0 ns -> [4.0, 16.0 ns] spans 3 integer periods
    tStop = 16.5 if isHep else 11.0
    tM0 = 4.0 if isHep else 5.0
    tM1 = 16.0 if isHep else 10.5
    dtS = 1.0e-12

    ph0 = psiInDeg[0] + 90.0
    ph1 = psiInDeg[1] + 90.0
    phtPos = phiTargetDeg + 90.0
    phtNeg = phiTargetDeg + 270.0
    gBudgetUs = 180.0

    lines = [
        f"// G3b Symmetric Larsh-OIM-EP / hEP (Const-G KCL) | {tag} mode={nudgeMode}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD_DC  (vdd_dc 0)   vsource dc=0.90 type=dc",
        "V_BIAS    (vbias 0)    vsource dc=0.50 type=dc",
        f"V_WL      (wl 0)       vsource dc={vWl:.4f} type=dc",
        "V_BL      (bl 0)       vsource dc=0.700 type=dc",
        "V_ST      (stim 0)     vsource type=pulse val0=0 val1=0.90 delay=1.5n rise=2p fall=2p width=30n period=100n",
        f"V_IN0     (vin0 0)     vsource type=sine sinedc=0 ampl=0.45 freq={fRefGhz:.6f}G sinephase={ph0:.3f} delay=2.0n",
        "C_IN0     (vin0 min0)  capacitor c=20f",
        "R_IN0     (min0 n1_0)  resistor  r=4k",
        f"V_IN1     (vin1 0)     vsource type=sine sinedc=0 ampl=0.45 freq={fRefGhz:.6f}G sinephase={ph1:.3f} delay=2.0n",
        "C_IN1     (vin1 min1)  capacitor c=20f",
        "R_IN1     (min1 n1_1)  resistor  r=4k",
        "X0 (vdd_dc 0 stim bl wl vbias out_0 cap_0 vg_0 n1_0) larsh_cell",
        "X1 (vdd_dc 0 stim bl wl vbias out_1 cap_1 vg_1 n1_1) larsh_cell",
        "X2 (vdd_dc 0 stim bl wl vbias out_2 cap_2 vg_2 n1_2) larsh_cell",
        "X3 (vdd_dc 0 stim bl wl vbias out_3 cap_3 vg_3 n1_3) larsh_cell",
    ]

    nodeGSum = [0.0, 0.0, 0.0, 0.0]
    for eidx, (u, v) in enumerate(epEdges):
        gUs = max(1.0, gEdgesUs[eidx])
        nodeGSum[u] += gUs
        nodeGSum[v] += gUs
        rOhm = 1.0e6 / gUs
        lines.append(f"C_B{eidx} (n1_{u} mid_e{eidx}) capacitor c=20f")
        lines.append(f"R_E{eidx} (mid_e{eidx} n1_{v}) resistor r={rOhm:.2f}")

    for nid in range(4):
        gSh = max(5.0, gBudgetUs - nodeGSum[nid])
        rSh = 1.0e6 / gSh
        lines.append(f"C_SH{nid} (n1_{nid} msh_{nid}) capacitor c=20f")
        lines.append(f"R_SH{nid} (msh_{nid} 0)       resistor  r={rSh:.2f}")

    rNudge = 1.0e6 / max(0.5, gNudgeUs)
    aNudgeV = 0.45  # Matched to internal n1 amplitude (~0.40 V peak)
    if nudgeMode == "free" or nudgeMode == "hep_0":
        lines.append("V_NUDGE (vnudge 0) vsource dc=0.0 type=dc")
    elif nudgeMode == "pos":
        lines.append(
            f"V_NUDGE (vnudge 0) vsource type=sine sinedc=0 ampl={aNudgeV:.4f} "
            f"freq={fRefGhz:.6f}G sinephase={phtPos:.3f} delay=2.0n"
        )
    elif nudgeMode == "neg":
        lines.append(
            f"V_NUDGE (vnudge 0) vsource type=sine sinedc=0 ampl={aNudgeV:.4f} "
            f"freq={fRefGhz:.6f}G sinephase={phtNeg:.3f} delay=2.0n"
        )
    elif nudgeMode == "hep":
        lines.append(
            f"V_NCAR (ncar 0) vsource type=sine sinedc=0 ampl={aNudgeV:.4f} "
            f"freq={fRefGhz:.6f}G sinephase={phtPos:.3f} delay=2.0n"
        )
        lines.append(
            f"V_NENV (nenv 0) vsource type=sine sinedc=0 ampl=1.0 freq={fNudgeGhz:.5f}G sinephase=90.0 delay=2.0n"
        )
        lines.append("B_NUDGE (vnudge 0) bsource v=v(nenv)*v(ncar)")

    lines.extend([
        "C_NBLK  (vnudge n_nblk) capacitor c=20f",
        f"R_NUDGE (n_nblk n1_3)   resistor  r={rNudge:.2f}",
        "ic out_0=0 out_1=0 out_2=0 out_3=0 n1_0=0 n1_1=0 n1_2=0 n1_3=0",
        "save n1_0 n1_1 n1_2 n1_3 V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=1p outputstart=3.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    out = {}
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD_DC:p"], tM0 * 1e-9, tM1 * 1e-9)
        ed = {}
        phis, plvs, freqs = [], [], []
        for i in range(4):
            tu, vu = resampleUniform(tAll, sig[f"n1_{i}"], 3.6e-9, tStop * 1e-9 - 0.1e-9, dtS)
            el, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
            ed[i] = el
            plvI, phI, _, fI = computePhaseVsClock(el, fRefGhz, tRef, tM0 * 1e-9, tM1 * 1e-9)
            plvs.append(plvI)
            phis.append(phI)
            freqs.append(fI)

        edgeCos = []
        hepCosTone = []
        hepSinTone = []
        for (u, v) in epEdges:
            _, dpDeg, _, _ = computePlvAndPhase(ed[u], ed[v], tM0 * 1e-9, tM1 * 1e-9, nGrid=1200)
            edgeCos.append(math.cos(math.radians(dpDeg)))
            if isHep:
                tDp, _, cDp = computeCycleDphiSeries(ed[u], ed[v], tM0 * 1e-9, tM1 * 1e-9)
                _, _, cosC, sinC, _, _ = fitMultiFreq(tDp, cDp, [fNudgeGhz * 1e9], tRef=tRef)
                hepCosTone.append(cosC[0])
                hepSinTone.append(sinC[0])
            else:
                hepCosTone.append(0.0)
                hepSinTone.append(0.0)

        out = {
            "phis_rad": phis,
            "plvs": plvs,
            "freqs_ghz": freqs,
            "edge_cos": edgeCos,
            "hep_cos_tone": hepCosTone,
            "hep_sin_tone": hepSinTone,
            "p_uw": pUw,
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return out


def _epLossFromPhi3(phi3Rad: float, phiTargetDeg: float, phiRefOffsetRad: float = 0.0) -> float:
    return -math.cos(phi3Rad - (math.radians(phiTargetDeg) + phiRefOffsetRad))


def _calibrateNudgePhaseOffset(fRefGhz: float, workRoot: str):
    """Measure steady-state phase offset between the cosine nudge on n1 and the rising-edge phase of X3."""
    shardDir = os.path.join(workRoot, "ep_nudge_phase_cal")
    tRef = 2.0e-9
    lines = [
        "// Calibrate physical phase minimum of n1 nudge source",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_dc 0)  vsource dc=0.90 type=dc",
        "V_BIAS  (vbias 0)   vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)      vsource dc={vWl:.4f} type=dc",
        "V_BL    (bl 0)      vsource dc=0.700 type=dc",
        "V_ST    (stim 0)    vsource type=pulse val0=0 val1=0.90 delay=1.5n rise=2p fall=2p width=30n period=100n",
        "X3      (vdd_dc 0 stim bl wl vbias out_3 cap_3 vg_3 n1_3) larsh_cell",
        f"V_NUDGE (vnudge 0)  vsource type=sine sinedc=0 ampl=0.45 freq={fRefGhz:.6f}G sinephase=90.0 delay=2.0n",
        "C_NBLK  (vnudge n_nblk) capacitor c=20f",
        "R_NUDGE (n_nblk n1_3)   resistor  r=10k",
        "ic out_3=0 n1_3=0",
        "save n1_3",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=10n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    phiOff = 0.0
    plvCal = 0.0
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["n1_3"], 4.5e-9, 9.5e-9, 1.0e-12)
        el, _, _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10, hystFrac=0.25)
        plvCal, phiOff, _, _ = computePhaseVsClock(el, fRefGhz, tRef, 5.0e-9, 9.2e-9)
    shutil.rmtree(shardDir, ignore_errors=True)
    return phiOff, plvCal


def _runG3bFdTask(args):
    sid, eidx, signH, gVec, psiIn, phiTarg, gNudge, fRef, workRoot = args
    tag = f"g3b_fd_s{sid}_e{eidx}_{'p' if signH > 0 else 'm'}"
    res = _runEpNetworkSim(gVec, psiIn, phiTarg, "free", gNudge, fRef, 0.25, workRoot, tag)
    return (sid, eidx, signH, res)


def _runG3bEpTask(args):
    sid, mode, gVec, psiIn, phiTarg, gNudge, fRef, workRoot = args
    tag = f"g3b_{mode}_s{sid}"
    res = _runEpNetworkSim(gVec, psiIn, phiTarg, mode, gNudge, fRef, 0.25, workRoot, tag)
    return (sid, mode, res)


g3c1SweepFields = [
    "w_dram_V", "f0_free_GHz", "f_locked_GHz", "lock_err_pct", "plv",
    "phi_deg", "domega_dw_GHz_per_V", "dphi_dw_fd_deg_per_V", "dphi_dw_adler_deg_per_V",
    "adler_rel_err_pct", "v_swing_V", "p_avg_uW",
]

g3c1RegFields = [
    "target_id", "phi_target_deg", "step", "w_dram_V", "phi_deg",
    "phase_err_deg", "plv", "lock_err_pct", "p_avg_uW",
]

g3c1PolarFields = [
    "vbias_V", "w_dram_V", "env_pp_V", "phi_deg", "phi_drift_deg", "plv", "f_locked_GHz", "p_2cell_uW",
]

g3c2NullFields = [
    "sample_id", "topo", "w_A_V", "w_B_V", "dw_mV",
    "f_A_GHz", "f_B_GHz", "plv_AB", "dphi_AB_deg",
    "bus_A_f0_V", "bus_A_2f0_V", "f0_supp_dB", "bus_sw_V",
    "xerr_rate_GHz", "xerr_sw_V", "p_total_uW",
]

g3c2MtFields = [
    "sample_id", "case_name", "alpha_pred",
    "m0_err", "m1_err", "m2_err",
    "dphi_amp_t0_deg", "dphi_amp_t1_deg", "dphi_amp_t2_deg",
    "bus_sb_t0_mV", "bus_sb_t1_mV", "bus_sb_t2_mV",
    "bus_f0_V", "bus_f0_supp_dB", "p_total_uW",
]


def runG3c1SweepShard(args):
    """Run free-running (A_inj=0) or 1:1 VDD-locked (A_inj=0.10 V) fine w_dram sweep."""
    mode, fRefGhz, wVals, workRoot = args
    aInj = 0.0 if mode == "free" else 0.10
    tag = f"g3c1_sw_{mode}"
    shardDir = os.path.join(workRoot, tag)
    wStr = " ".join(f"{w:.5f}" for w in wVals)
    tRef = 2.5e-9

    lines = [
        f"// G3c1 PhaseProp Sweep | mode={mode}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters w_val={wVals[0]:.5f}",
        subcktDef,
        "V_VDD_DC (vdd_m 0)      vsource dc=0.90 type=dc",
        f"V_VDD_AC (vdd_r vdd_m)  vsource type=sine sinedc=0 ampl={aInj:.4f} freq={fRefGhz:.6f}G delay=2.5n",
        "V_BIAS   (vbias 0)      vsource dc=0.50 type=dc",
        f"V_WL     (wl 0)         vsource dc={vWl:.4f} type=dc",
        "V_BL     (bl 0)         vsource dc=w_val type=dc",
        "V_STIM   (stim 0)       vsource type=pulse val0=0 val1=0.90 delay=1.5n rise=5p fall=5p width=20n period=100n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save n1_0 vout V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_w sweep param=w_val values=[{wStr}] {{",
        "    tran tran stop=11n skipdc=yes maxstep=1p outputstart=4.5n strobeperiod=1p annotate=no maxiters=5",
        "}",
    ]
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    out = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        wCur = wVals[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD_DC:p"], 5.0e-9, 10.5e-9)
        tu, vn = resampleUniform(tAll, sig["n1_0"], 5.0e-9, 10.5e-9, 1.0e-12)
        _, vo = resampleUniform(tAll, sig["vout"], 5.0e-9, 10.5e-9, 1.0e-12)
        en, _, _, _, _, _ = extractCyclesStrict(tu, vn, minSwing=0.10, hystFrac=0.25)
        plv, phRad, phDeg, fOut = computePhaseVsClock(en, fRefGhz, tRef, 5.2e-9, 10.3e-9)
        out.append({
            "w_dram_V": wCur,
            "f_out_GHz": fOut,
            "plv": plv,
            "phi_rad": phRad,
            "phi_deg": phDeg,
            "v_swing_V": max(vo) - min(vo),
            "p_avg_uW": pUw,
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return mode, out


def runG3c1SinglePoint(wVal: float, fRefGhz: float, vbias: float, fo1: bool, workRoot: str, tag: str):
    shardDir = os.path.join(workRoot, tag)
    tRef = 2.5e-9
    lines = [
        f"// G3c1 Single Point | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD_DC (vdd_m 0)     vsource dc=0.90 type=dc",
        f"V_VDD_AC (vdd_r vdd_m) vsource type=sine sinedc=0 ampl=0.10 freq={fRefGhz:.6f}G delay=2.5n",
        f"V_BIAS   (vbias 0)     vsource dc={vbias:.4f} type=dc",
        f"V_WL     (wl 0)        vsource dc={vWl:.4f} type=dc",
        f"V_BL     (bl 0)        vsource dc={wVal:.6f} type=dc",
        "V_STIM   (stim 0)      vsource type=pulse val0=0 val1=0.90 delay=1.5n rise=5p fall=5p width=20n period=100n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
    ]
    if fo1:
        lines.extend([
            "V_BIAS_LD (vb_ld 0) vsource dc=0.50 type=dc",
            "V_BL_LD   (bl_ld 0) vsource dc=0.70 type=dc",
            "X_LD (vdd_m 0 vout bl_ld wl vb_ld out_ld cap_ld vg_ld n1_ld) larsh_cell",
            "ic vout=0 out_ld=0 cap0=0 vgnd0=0 n1_0=0 cap_ld=0 vg_ld=0 n1_ld=0",
        ])
    else:
        lines.append("ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0")
    lines.extend([
        "save n1_0 vout V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=10.5n skipdc=yes maxstep=1p outputstart=4.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    res = {}
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD_DC:p"], 5.0e-9, 10.2e-9)
        tu, vn = resampleUniform(tAll, sig["n1_0"], 5.0e-9, 10.2e-9, 1.0e-12)
        _, vo = resampleUniform(tAll, sig["vout"], 5.0e-9, 10.2e-9, 1.0e-12)
        en, _, _, _, _, _ = extractCyclesStrict(tu, vn, minSwing=0.10, hystFrac=0.25)
        _, _, envVo, _, _, swVo = extractCyclesStrict(tu, vo, minSwing=0.05, hystFrac=0.25)
        plv, phRad, phDeg, fOut = computePhaseVsClock(en, fRefGhz, tRef, 5.2e-9, 10.0e-9)
        envMean = (sum(envVo) / len(envVo)) if envVo else swVo
        res = {
            "w_dram_V": wVal,
            "vbias_V": vbias,
            "plv": plv,
            "phi_rad": phRad,
            "phi_deg": phDeg,
            "f_out_GHz": fOut,
            "lock_err_pct": abs(fOut - fRefGhz) / max(fRefGhz, 1e-6) * 100.0,
            "env_pp_V": envMean,
            "p_uw": pUw,
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return res


def runG3c2NullShard(args):
    """
    2-neuron 0-T shared_bus (-180 deg) predictive cancellation carrier-null sweep
    with downstream error-detector neuron XERR verifying rejection of residual 2*f0 ripple.
    """
    topo, wA, wB, workRoot, wfDir = args
    tag = f"g3c2_null_{topo}_wb{wB:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    stagPs = 6.0  # T0/3 symmetry-broken startup stagger

    lines = [
        f"// G3c2 Anti-Phase Predictive Cancellation Null Sweep | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0)  vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0)  vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)     vsource dc={vWl:.4f} type=dc",
        "V_STA  (st_a 0)   vsource type=pulse val0=0 val1=0.90 delay=2.000n rise=2p fall=2p width=30n period=100n",
        f"V_STB  (st_b 0)   vsource type=pulse val0=0 val1=0.90 delay={2.0 + stagPs * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
        f"V_BLA  (bl_a 0)   vsource dc={wA:.4f} type=dc",
        f"V_BLB  (bl_b 0)   vsource dc={wB:.4f} type=dc",
        "V_BLE  (bl_e 0)   vsource dc=0.75 type=dc",
    ]
    if topo == "shared_bus":
        lines.extend([
            "XA   (vdd_r 0 st_a bl_a wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB   (vdd_r 0 st_b bl_b wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "V_EDC  (edc 0)       vsource dc=0.39 type=dc",
            "R_EDC  (edc st_err)  resistor r=4k",
            "C_E    (bus_ab st_err) capacitor c=2.0f",
            "XERR (vdd_r 0 st_err bl_e wl vbias out_err cap_e vg_e n1_e) larsh_cell",
            "ic bus_ab=0 out_err=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0 cap_e=0 vg_e=0 n1_e=0",
            "save n1_a n1_b bus_ab out_err V_VDD:p",
        ])
    else:
        # Uncancelled baseline: identical bus loading with XB weight held at wB = 0.0 V
        lines.extend([
            "XA   (vdd_r 0 st_a bl_a wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB   (vdd_r 0 st_b bl_b wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "V_EDC  (edc 0)       vsource dc=0.39 type=dc",
            "R_EDC  (edc st_err)  resistor r=4k",
            "C_E    (bus_ab st_err) capacitor c=2.0f",
            "XERR (vdd_r 0 st_err bl_e wl vbias out_err cap_e vg_e n1_e) larsh_cell",
            "ic bus_ab=0 out_err=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0 cap_e=0 vg_e=0 n1_e=0",
            "save n1_a n1_b bus_ab out_err V_VDD:p",
        ])
    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=22n skipdc=yes maxstep=0.5p outputstart=12n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 14.0e-9, 21.5e-9)
        tu, va = resampleUniform(tAll, sig["n1_a"], 14.0e-9, 21.5e-9, 0.5e-12)
        _, vb = resampleUniform(tAll, sig["n1_b"], 14.0e-9, 21.5e-9, 0.5e-12)
        _, vbus = resampleUniform(tAll, sig["bus_ab"], 14.0e-9, 21.5e-9, 0.5e-12)
        _, verr = resampleUniform(tAll, sig["out_err"], 14.0e-9, 21.5e-9, 0.5e-12)

        ea, _, _, _, _, _ = extractCyclesStrict(tu, va, minSwing=0.10, hystFrac=0.25)
        eb, _, _, _, _, _ = extractCyclesStrict(tu, vb, minSwing=0.10, hystFrac=0.25)
        plvAb, dphiAb, fa, fb = computePlvAndPhase(ea, eb, 15.0e-9, 21.0e-9, nGrid=1500)
        _, _, _, _, errRate, errSw = extractCyclesStrict(tu, verr, minSwing=0.20, hystFrac=0.25)

        # Fit fundamental f0 and 2*f0 on bus_ab over an exact integer number of XA cycles
        eaMid = [t for t in ea if 16.0e-9 <= t <= 20.5e-9]
        aF0, a2f0 = 0.0, 0.0
        if len(eaMid) >= 50:
            tC0, tC1 = eaMid[0], eaMid[-1]
            nCyc = len(eaMid) - 1
            fExactHz = nCyc / (tC1 - tC0)
            idx0 = int(round((tC0 - 14.0e-9) / 0.5e-12))
            idx1 = int(round((tC1 - 14.0e-9) / 0.5e-12))
            idx0 = max(0, min(len(tu) - 10, idx0))
            idx1 = max(idx0 + 10, min(len(tu), idx1))
            _, amps, _, _, _, _ = fitMultiFreq(
                tu[idx0:idx1], vbus[idx0:idx1], [fExactHz, 2.0 * fExactHz, 3.0 * fExactHz], tRef=tC0
            )
            aF0, a2f0 = amps[0], amps[1]

        row = {
            "sample_id": tag,
            "topo": topo,
            "w_A_V": wA,
            "w_B_V": wB,
            "dw_mV": round((wB - wA) * 1000.0, 2),
            "f_A_GHz": round(fa, 5),
            "f_B_GHz": round(fb, 5),
            "plv_AB": round(plvAb, 4),
            "dphi_AB_deg": round(dphiAb, 2),
            "bus_A_f0_V": round(aF0, 6),
            "bus_A_2f0_V": round(a2f0, 6),
            "f0_supp_dB": 0.0,
            "bus_sw_V": round(max(vbus) - min(vbus), 4),
            "xerr_rate_GHz": round(errRate, 4),
            "xerr_sw_V": round(errSw, 4),
            "p_total_uW": round(pUw, 3),
        }
        if wfDir and topo == "shared_bus" and (abs(wB - 0.70) < 1e-4 or abs(wB - 0.66) < 1e-4):
            lbl = "matched" if abs(wB - 0.70) < 1e-4 else "mismatched"
            tw, wa = resampleUniform(tAll, sig["n1_a"], 19.0e-9, 19.3e-9, 0.5e-12)
            _, wbW = resampleUniform(tAll, sig["n1_b"], 19.0e-9, 19.3e-9, 0.5e-12)
            _, vbW = resampleUniform(tAll, sig["bus_ab"], 19.0e-9, 19.3e-9, 0.5e-12)
            _, veW = resampleUniform(tAll, sig["out_err"], 19.0e-9, 19.3e-9, 0.5e-12)
            saveTraceCsv(
                os.path.join(wfDir, f"wf_g3c2_{lbl}.csv"),
                {"time_s": tw, "n1_a_V": wa, "n1_b_V": wbW, "bus_ab_V": vbW, "out_err_V": veW},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


def runG3c2MultitonePredShard(args):
    """
    K = 3 simultaneous multi-tone predictive coding on 2-neuron 0-T shared_bus (-180 deg).
    Matched tones cancel in both dphi_AB(t) and bus_ab f0 sidebands; unpredicted residuals
    (x_k - xh_k) appear linearly at the corresponding tone frequencies.
    """
    caseName, alphaPred, xVec, xhVec, workRoot = args
    tonesGhz = [0.7, 1.3, 2.3]
    aUnit = 0.006  # 6 mV per tone keeps phase error inside small-angle linear regime (<= 28 deg)
    tag = f"g3c2_mt_{caseName}"
    shardDir = os.path.join(workRoot, tag)
    tRef = 3.5e-9

    lines = [
        f"// G3c2 Multi-Tone Predictive Coding Cancellation | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_BL   (bl 0)    vsource dc=0.70 type=dc",
        "V_STA0 (sa_0 0)  vsource type=pulse val0=0 val1=0.68 delay=2.000n rise=2p fall=2p width=30n period=100n",
        "V_STB0 (sb_0 0)  vsource type=pulse val0=0 val1=0.68 delay=2.006n rise=2p fall=2p width=30n period=100n",
    ]
    prevA, prevB = "sa_0", "sb_0"
    for k, fk in enumerate(tonesGhz):
        nxA = "st_a" if k == len(tonesGhz) - 1 else f"sa_{k + 1}"
        nxB = "st_b" if k == len(tonesGhz) - 1 else f"sb_{k + 1}"
        ampA = aUnit * xVec[k]
        ampB = aUnit * xhVec[k]
        phA = 90.0 if ampA >= 0 else 270.0
        phB = 90.0 if ampB >= 0 else 270.0
        lines.append(
            f"V_TA{k} ({nxA} {prevA}) vsource type=sine sinedc=0 ampl={abs(ampA):.5f} freq={fk:.3f}G sinephase={phA:.1f} delay=3.5n"
        )
        lines.append(
            f"V_TB{k} ({nxB} {prevB}) vsource type=sine sinedc=0 ampl={abs(ampB):.5f} freq={fk:.3f}G sinephase={phB:.1f} delay=3.5n"
        )
        prevA, prevB = nxA, nxB

    lines.extend([
        "XA (vdd_r 0 st_a bl wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
        "XB (vdd_r 0 st_b bl wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
        "ic bus_ab=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
        "save n1_a n1_b bus_ab V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=18n skipdc=yes maxstep=0.5p outputstart=7.5n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 8.0e-9, 18.0e-9)
        tu, va = resampleUniform(tAll, sig["n1_a"], 8.0e-9, 18.0e-9, 0.5e-12)
        _, vb = resampleUniform(tAll, sig["n1_b"], 8.0e-9, 18.0e-9, 0.5e-12)
        _, vbus = resampleUniform(tAll, sig["bus_ab"], 8.0e-9, 18.0e-9, 0.5e-12)

        ea, _, _, _, _, _ = extractCyclesStrict(tu, va, minSwing=0.10, hystFrac=0.25)
        eb, _, _, _, _, _ = extractCyclesStrict(tu, vb, minSwing=0.10, hystFrac=0.25)

        tDp, dpRad, _ = computeCycleDphiSeries(ea, eb, 8.0e-9, 18.0e-9)
        dpErrDeg = [math.degrees(wrapPi(dp - math.pi)) for dp in dpRad]
        _, dpAmps, _, _, _, _ = fitMultiFreq(tDp, dpErrDeg, [f * 1e9 for f in tonesGhz], tRef=tRef)

        f0Hz = (len(ea) - 1) / (ea[-1] - ea[0]) if len(ea) >= 20 else 53.0e9
        busFreqs = [f0Hz]
        for fk in tonesGhz:
            busFreqs.append(f0Hz - fk * 1e9)
            busFreqs.append(f0Hz + fk * 1e9)
        # 5 ns window (8.5..13.5 ns) matches integer periods on the 0.1 GHz frequency grid
        i0 = int(round((8.5e-9 - 8.0e-9) / 0.5e-12))
        i1 = int(round((13.5e-9 - 8.0e-9) / 0.5e-12))
        _, bAmps, _, _, _, _ = fitMultiFreq(tu[i0:i1], vbus[i0:i1], busFreqs, tRef=tRef)
        sbMv = [
            0.5 * (bAmps[1 + 2 * k] + bAmps[2 + 2 * k]) * 1000.0
            for k in range(3)
        ]

        row = {
            "sample_id": tag,
            "case_name": caseName,
            "alpha_pred": alphaPred,
            "m0_err": round(xVec[0] - xhVec[0], 4),
            "m1_err": round(xVec[1] - xhVec[1], 4),
            "m2_err": round(xVec[2] - xhVec[2], 4),
            "dphi_amp_t0_deg": round(dpAmps[0], 4),
            "dphi_amp_t1_deg": round(dpAmps[1], 4),
            "dphi_amp_t2_deg": round(dpAmps[2], 4),
            "bus_sb_t0_mV": round(sbMv[0], 4),
            "bus_sb_t1_mV": round(sbMv[1], 4),
            "bus_sb_t2_mV": round(sbMv[2], 4),
            "bus_f0_V": round(bAmps[0], 6),
            "bus_f0_supp_dB": 0.0,
            "p_total_uW": round(pUw, 3),
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


def runSanity(workers: int, workRoot: str):
    t0 = time.time()
    print("Gauntlet Stage G3 sanity diagnostic", flush=True)

    f0W90 = measureF0Ref(0.90, 0.90, 0.90, workRoot, "w90")
    f0W70 = measureF0Ref(0.90, 0.70, 0.90, workRoot, "w70")
    print(f"  [REF] f0(w=0.90, stim=0.90) = {f0W90:.4f} GHz | f0(w=0.70, stim=0.90) = {f0W70:.4f} GHz", flush=True)

    f0A1 = measureF0Ref(
        0.90,
        0.70,
        0.90,
        workRoot,
        "a1_ld",
        extraLoadLines=[
            "C_LD0 (vout mld0) capacitor c=20f",
            "R_LD0 (mld0 0)    resistor  r=2k",
            "C_DM0 (n1_0 mdm0) capacitor c=10f",
            "R_DM0 (mdm0 0)    resistor  r=12.5k",
        ],
    )
    print(f"  [REF] G3a1 matched loaded f0 = {f0A1:.4f} GHz", flush=True)
    t0A1Ps = 1000.0 / f0A1
    g3a1Chk = [
        ("annealed", 4.0, "init180", 0.5 * t0A1Ps, 0.70, 0.00, f0A1, 25000.0, 25000.0, workRoot, None),
        ("annealed", 4.0, "init180", 0.5 * t0A1Ps, 0.00, 0.70, f0A1, 25000.0, 25000.0, workRoot, None),
        ("static",   4.0, "init180", 0.5 * t0A1Ps, 0.70, 0.00, f0A1, 25000.0, 25000.0, workRoot, None),
        ("annealed", 4.0, "init0",   0.0,          0.00, 0.70, f0A1, 25000.0, 25000.0, workRoot, None),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rA1 = list(ex.map(runG3a1DisjointRoutingShard, g3a1Chk))
    print("  [G3a1] Annealed vs static disjoint routing check:", flush=True)
    for r in rA1:
        print(
            f"    {r['shil_mode']:8s} {r['init_C_tag']:7s} w=({r['w_RA_V']},{r['w_RB_V']}) -> "
            f"f=({r['f_A_GHz']:.2f},{r['f_B_GHz']:.2f},{r['f_C_GHz']:.2f}) "
            f"dAB={r['dphi_AB_deg']:+6.1f} dAC={r['dphi_AC_deg']:+6.1f} dBC={r['dphi_BC_deg']:+6.1f} "
            f"PLV_AC={r['plv_AC']:.3f} bound={r['bound_target']} ok={r['routing_correct']}",
            flush=True,
        )

    f0Mc = f0W70 - 0.435
    g3a2Chk = [
        ("C4_square", "annealed", 0, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
        ("C4_square", "annealed", 1, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
        ("C4_square", "annealed", 2, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 0, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 1, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 0, "out_R", "2k",   f0Mc, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "static",   0, "out_R", "1.5k", f0Mc, 0.045, 4.5, workRoot, None),
    ]
    with ProcessPoolExecutor(max_workers=7) as ex:
        rA2 = list(ex.map(runG3a2MaxcutShard, g3a2Chk))
    print("  [G3a2] Two-stage annealed vs static Max-Cut check:", flush=True)
    for r in rA2:
        print(
            f"    {r['graph']:10s} {r['shil_mode']:8s} s={r['seed']} {r['coupler_val']:4s} -> "
            f"cut={r['cut_value']}/{r['cut_opt']} spins={r['spin_bits']} minPLV={r['min_spin_plv']:.3f} "
            f"maxBinErr={r['max_bin_phase_err_deg']:.2f} deg f={r['f_mean_GHz']:.3f}",
            flush=True,
        )

    # Return early for fast G3a routing and Max-Cut check (~40 s); omit to also execute G3b/G3c2 checks below
    print(f"G3a fast sanity complete in {time.time() - t0:.1f}s", flush=True)
    return

    phiOff, plvCal = _calibrateNudgePhaseOffset(f0W70, workRoot)
    print(f"  [G3b] Nudge phase cal: phi_off={math.degrees(phiOff):+.2f} deg (PLV={plvCal:.4f})", flush=True)
    gTest = [48.0, 12.0, 22.0, 12.0, 42.0]  # uS
    psiIn = (-55.0, +55.0)
    phiTarg = +20.0
    gNudge = 12.0  # uS
    hUs = 3.0
    epTasks = [
        (0, "free", gTest, psiIn, phiTarg, gNudge, f0W70, workRoot),
        (0, "pos",  gTest, psiIn, phiTarg, gNudge, f0W70, workRoot),
        (0, "neg",  gTest, psiIn, phiTarg, gNudge, f0W70, workRoot),
        (0, "hep",  gTest, psiIn, phiTarg, gNudge, f0W70, workRoot),
    ]
    fdTasks = []
    for eidx in range(5):
        gp = gTest[:]
        gp[eidx] += hUs
        gm = gTest[:]
        gm[eidx] -= hUs
        fdTasks.append((0, eidx, +1, gp, psiIn, phiTarg, gNudge, f0W70, workRoot))
        fdTasks.append((0, eidx, -1, gm, psiIn, phiTarg, gNudge, f0W70, workRoot))

    with ProcessPoolExecutor(max_workers=min(workers, 14)) as ex:
        fEp = [ex.submit(_runG3bEpTask, tk) for tk in epTasks]
        fFd = [ex.submit(_runG3bFdTask, tk) for tk in fdTasks]
        epRes = {m: r for (_, m, r) in (f.result() for f in fEp)}
        fdMap = {}
        for (_, eidx, sgn, r) in (f.result() for f in fFd):
            fdMap[(eidx, sgn)] = r

    gFd, gEp, gHep = [], [], []
    for eidx in range(5):
        lp = _epLossFromPhi3(fdMap[(eidx, +1)]["phis_rad"][3], phiTarg, phiOff)
        lm = _epLossFromPhi3(fdMap[(eidx, -1)]["phis_rad"][3], phiTarg, phiOff)
        gFd.append((lp - lm) / (2.0 * hUs))
        gEp.append(-(epRes["pos"]["edge_cos"][eidx] - epRes["neg"]["edge_cos"][eidx]) / (2.0 * gNudge))
        gHep.append(-epRes["hep"]["hep_cos_tone"][eidx] / gNudge)
    print(f"    free phis(deg)={[round(math.degrees(x), 1) for x in epRes['free']['phis_rad']]} PLVs={[round(x, 4) for x in epRes['free']['plvs']]}", flush=True)
    print(f"    g_FD  = {[round(x, 5) for x in gFd]}", flush=True)
    print(f"    g_EP  = {[round(x, 5) for x in gEp]}  | cos_sim={cosSimilarity(gFd, gEp):.4f}", flush=True)
    print(f"    g_hEP = {[round(x, 5) for x in gHep]} | cos_sim={cosSimilarity(gFd, gHep):.4f}", flush=True)
    print(f"    hEP sin quad = {[round(-x / gNudge, 5) for x in epRes['hep']['hep_sin_tone']]}", flush=True)

    c2Tasks = [
        ("shared_bus", 0.70, 0.70, workRoot, None),
        ("shared_bus", 0.70, 0.66, workRoot, None),
        ("single_ref", 0.70, 0.00, workRoot, None),
    ]
    mtChk = [
        ("exact_match", 1.0, [1.0, -0.8, 0.6], [1.0, -0.8, 0.6], workRoot),
        ("err_tone0",   0.67, [1.0, -0.8, 0.6], [0.0, -0.8, 0.6], workRoot),
        ("zero_pred",   0.0, [1.0, -0.8, 0.6], [0.0,  0.0, 0.0], workRoot),
    ]
    with ProcessPoolExecutor(max_workers=6) as ex:
        fC2 = [ex.submit(runG3c2NullShard, tk) for tk in c2Tasks]
        fMt = [ex.submit(runG3c2MultitonePredShard, tk) for tk in mtChk]
        rC2 = [f.result() for f in fC2]
        rMt = [f.result() for f in fMt]
    refF0 = max(rC2[2]["bus_A_f0_V"], 1e-9)
    print("  [G3c2] Shared-bus predictive cancellation check:", flush=True)
    for r in rC2:
        supp = 20.0 * math.log10(refF0 / max(r["bus_A_f0_V"], 1e-9))
        print(
            f"    {r['topo']:10s} wB={r['w_B_V']:.2f} -> dphi={r['dphi_AB_deg']:+7.2f} "
            f"A_f0={r['bus_A_f0_V']*1e3:7.3f}mV A_2f0={r['bus_A_2f0_V']*1e3:6.3f}mV "
            f"supp={supp:+6.2f}dB XERR={r['xerr_rate_GHz']:.2f}GHz (sw={r['xerr_sw_V']:.3f}V)",
            flush=True,
        )
    print("  [G3c2-MT] Multi-tone predictive coding check:", flush=True)
    for r in rMt:
        print(
            f"    {r['case_name']:12s} -> dphi_deg=({r['dphi_amp_t0_deg']:.2f},{r['dphi_amp_t1_deg']:.2f},{r['dphi_amp_t2_deg']:.2f}) "
            f"bus_sb_mV=({r['bus_sb_t0_mV']:.2f},{r['bus_sb_t1_mV']:.2f},{r['bus_sb_t2_mV']:.2f}) "
            f"bus_f0={r['bus_f0_V']*1e3:.3f}mV",
            flush=True,
        )

    print(f"Sanity complete in {time.time() - t0:.1f}s", flush=True)


def runG3aSuite(workers: int, outDir: str, workRoot: str, wfDir: str):
    t0 = time.time()
    print("Running G3a: Annealed 2:1 SHIL disjoint routing and 4-/6-/8-spin Max-Cut", flush=True)
    f0W90 = measureF0Ref(0.90, 0.90, 0.90, workRoot, "g3a_w90")
    f0W70 = measureF0Ref(0.90, 0.70, 0.90, workRoot, "g3a_w70")
    print(f"  Refs: f0(w=0.90)={f0W90:.4f} GHz, f0(w=0.70)={f0W70:.4f} GHz", flush=True)

    rIn, rOut = 25000.0, 25000.0
    f0A1 = measureF0Ref(
        0.90,
        0.70,
        0.90,
        workRoot,
        "g3a1_ld",
        extraLoadLines=[
            "C_LD0 (vout mld0) capacitor c=20f",
            "R_LD0 (mld0 0)    resistor  r=2k",
            "C_DM0 (n1_0 mdm0) capacitor c=10f",
            "R_DM0 (mdm0 0)    resistor  r=12.5k",
        ],
    )
    print(f"  G3a1 matched loaded f0 = {f0A1:.4f} GHz", flush=True)
    t0A1Ps = 1000.0 / f0A1
    a1Tasks = []
    # Subthreshold relay-gating regime: w_off <= 0.35 V vs w_on = 0.70 V
    # (above threshold, e.g. w_off = 0.55 V, two-oscillator phase competition activates)
    weightCfgs = [
        (0.70, 0.00), (0.00, 0.70),
        (0.70, 0.25), (0.25, 0.70),
        (0.70, 0.35), (0.35, 0.70),
        (0.00, 0.00),
    ]
    for initTag, dlyPs in (("init0", 0.0), ("init180", 0.5 * t0A1Ps)):
        for (wRa, wRb) in weightCfgs:
            a1Tasks.append(("annealed", 4.0, initTag, dlyPs, wRa, wRb, f0A1, rIn, rOut, workRoot, wfDir))
        for (wRa, wRb) in ((0.70, 0.00), (0.00, 0.70), (0.00, 0.00)):
            a1Tasks.append(("static", 4.0, initTag, dlyPs, wRa, wRb, f0A1, rIn, rOut, workRoot, wfDir))
        for tr in (2.0, 8.0):
            a1Tasks.append(("annealed", tr, initTag, dlyPs, 0.70, 0.00, f0A1, rIn, rOut, workRoot, None))
            a1Tasks.append(("annealed", tr, initTag, dlyPs, 0.00, 0.70, f0A1, rIn, rOut, workRoot, None))

    # 60 runs across 4 graphs (10 annealed + 5 static seeds each); -0.15% SHIL frequency-pull compensation
    gCfgs = [
        ("C4_square", "90k"),
        ("K4_frust",  "90k"),
        ("C6_ring",   "90k"),
        ("M8_mobius", "110k"),
    ]
    calTasks = [(gn, "annealed", 99, "ring_af_R", rv, f0W70, 0.0, 2.0, workRoot, None) for (gn, rv) in gCfgs]
    fGraphMap = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(runG3a2MaxcutShard, calTasks):
            fShilCenter = res["f_mean_GHz"] * 0.9985
            fGraphMap[res["graph"]] = fShilCenter
            print(f"  [G3a2 Cal] {res['graph']:10s} free={res['f_mean_GHz']:.4f} -> SHIL f/2={fShilCenter:.4f} GHz", flush=True)

    a2Tasks = []
    for (gname, rval) in gCfgs:
        fg = fGraphMap[gname]
        trG = 4.5
        for s in range(10):
            a2Tasks.append((gname, "annealed", s, "ring_af_R", rval, fg, 0.050, trG, workRoot, wfDir))
        for s in range(5):
            a2Tasks.append((gname, "static", s, "ring_af_R", rval, fg, 0.050, trG, workRoot, None))

    a1Rows, a2Rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in a1Tasks:
            futs[ex.submit(runG3a1DisjointRoutingShard, tk)] = "a1"
        for tk in a2Tasks:
            futs[ex.submit(runG3a2MaxcutShard, tk)] = "a2"
        done = 0
        tot = len(futs)
        for fut in as_completed(futs):
            res = fut.result()
            if futs[fut] == "a1":
                a1Rows.append(res)
            else:
                a2Rows.append(res)
            done += 1
            if done % 16 == 0 or done == tot:
                print(f"  [G3a] {done}/{tot} done | {time.time() - t0:.1f}s", flush=True)

    a1Rows.sort(key=lambda r: (r["shil_mode"], r["t_ramp_ns"], r["init_C_tag"], r["w_RA_V"], r["w_RB_V"]))
    a2Rows.sort(key=lambda r: (r["graph"], r["shil_mode"], r["seed"]))
    writeCsv(os.path.join(outDir, "g3a1_shil_disjoint_routing.csv"), g3a1Fields, a1Rows)
    writeCsv(os.path.join(outDir, "g3a2_shil_maxcut.csv"), g3a2Fields, a2Rows)
    print(f"G3a complete ({len(a1Rows)} + {len(a2Rows)} runs) in {time.time() - t0:.1f}s", flush=True)


def runG3bSuite(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    print("Running G3b: Symmetric Larsh-OIM-EP and single-pass lock-in hEP", flush=True)
    f0W70 = measureF0Ref(0.90, 0.70, 0.90, workRoot, "g3b_w70")
    phiOff, plvCal = _calibrateNudgePhaseOffset(f0W70, workRoot)
    print(f"  f0={f0W70:.4f} GHz | nudge phi_off={math.degrees(phiOff):+.2f} deg (PLV={plvCal:.4f})", flush=True)

    # Gradient audit across 2 distinct weight/input states (10 edge gradients); targets kept well away from free equilibrium
    states = [
        {"sid": 0, "g": [48.0, 12.0, 22.0, 12.0, 42.0], "psi": (-55.0, +55.0), "targ": +20.0},
        {"sid": 1, "g": [14.0, 48.0, 24.0, 40.0, 12.0], "psi": (-50.0, +60.0), "targ": +15.0},
    ]
    gNudge = 12.0
    hUs = 3.0

    epTasks, fdTasks = [], []
    for st in states:
        sid, gVec, psi, targ = st["sid"], st["g"], st["psi"], st["targ"]
        for mode in ("free", "pos", "neg", "hep", "hep_0"):
            epTasks.append((sid, mode, gVec, psi, targ, gNudge, f0W70, workRoot))
        for eidx in range(5):
            gp = gVec[:]
            gp[eidx] += hUs
            gm = gVec[:]
            gm[eidx] -= hUs
            fdTasks.append((sid, eidx, +1, gp, psi, targ, gNudge, f0W70, workRoot))
            fdTasks.append((sid, eidx, -1, gm, psi, targ, gNudge, f0W70, workRoot))

    epMap, fdMap = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fEp = [ex.submit(_runG3bEpTask, tk) for tk in epTasks]
        fFd = [ex.submit(_runG3bFdTask, tk) for tk in fdTasks]
        for fut in as_completed(fEp):
            sid, mode, res = fut.result()
            epMap[(sid, mode)] = res
        for fut in as_completed(fFd):
            sid, eidx, sgn, res = fut.result()
            fdMap[(sid, eidx, sgn)] = res

    gradRows = []
    for st in states:
        sid, gVec, targ = st["sid"], st["g"], st["targ"]
        rFree = epMap[(sid, "free")]
        rPos = epMap[(sid, "pos")]
        rNeg = epMap[(sid, "neg")]
        rHep = epMap[(sid, "hep")]
        rH0 = epMap[(sid, "hep_0")]
        for eidx, (u, v) in enumerate(epEdges):
            lp = _epLossFromPhi3(fdMap[(sid, eidx, +1)]["phis_rad"][3], targ, phiOff)
            lm = _epLossFromPhi3(fdMap[(sid, eidx, -1)]["phis_rad"][3], targ, phiOff)
            gFd = (lp - lm) / (2.0 * hUs)
            gEp = -(rPos["edge_cos"][eidx] - rNeg["edge_cos"][eidx]) / (2.0 * gNudge)
            gHep = -rHep["hep_cos_tone"][eidx] / gNudge
            gH0 = -rH0["hep_cos_tone"][eidx] / gNudge
            smEp = 1 if (gFd * gEp > 0) else 0
            smHep = 1 if (gFd * gHep > 0) else 0
            gradRows.append({
                "state_id": sid,
                "edge_idx": eidx,
                "edge_name": f"{u}-{v}",
                "g_uS": gVec[eidx],
                "fd_grad": round(gFd, 6),
                "ep_grad": round(gEp, 6),
                "hep_grad": round(gHep, 6),
                "hep_ctrl_beta0": round(gH0, 6),
                "sign_match_ep": smEp,
                "sign_match_hep": smHep,
                "phi_out_free_deg": round(math.degrees(wrapPi(rFree["phis_rad"][3] - phiOff)), 2),
                "p_52T_uW": round(rFree["p_uw"], 3),
            })

    writeCsv(os.path.join(outDir, "g3b_ep_hep_grad_audit.csv"), g3bGradFields, gradRows)
    csEp = cosSimilarity([r["fd_grad"] for r in gradRows], [r["ep_grad"] for r in gradRows])
    csHep = cosSimilarity([r["fd_grad"] for r in gradRows], [r["hep_grad"] for r in gradRows])
    print(f"  [G3b Grad Audit] cos_sim(EP,FD)={csEp:.4f} | cos_sim(hEP,FD)={csHep:.4f}", flush=True)

    # 8-step closed-loop local EP training driving phi_3 -> +25 deg (initialized toward X0 at -55 deg)
    gCur = [38.0, 14.0, 28.0, 32.0, 12.0]
    psiTr = (-55.0, +55.0)
    targTr = +25.0
    trainRows = []
    lrEp = 600.0
    for ep in range(9):
        with ProcessPoolExecutor(max_workers=3) as ex:
            fFr = ex.submit(_runEpNetworkSim, gCur, psiTr, targTr, "free", gNudge, f0W70, 0.25, workRoot, f"g3b_tr_e{ep}_fr")
            fPo = ex.submit(_runEpNetworkSim, gCur, psiTr, targTr, "pos",  gNudge, f0W70, 0.25, workRoot, f"g3b_tr_e{ep}_po")
            fNe = ex.submit(_runEpNetworkSim, gCur, psiTr, targTr, "neg",  gNudge, f0W70, 0.25, workRoot, f"g3b_tr_e{ep}_ne")
            rFr, rPo, rNe = fFr.result(), fPo.result(), fNe.result()

        phiEff = math.degrees(wrapPi(rFr["phis_rad"][3] - phiOff))
        errDeg = math.degrees(wrapPi(math.radians(phiEff - targTr)))
        lossC = 1.0 - math.cos(math.radians(errDeg))
        trainRows.append({
            "epoch": ep,
            "phi_out_deg": round(phiEff, 3),
            "phi_target_deg": targTr,
            "phase_err_deg": round(errDeg, 3),
            "loss_cos": round(lossC, 6),
            "g0_uS": round(gCur[0], 3),
            "g1_uS": round(gCur[1], 3),
            "g2_uS": round(gCur[2], 3),
            "g3_uS": round(gCur[3], 3),
            "g4_uS": round(gCur[4], 3),
            "p_52T_uW": round(rFr["p_uw"], 3),
        })
        print(f"    [G3b Train ep {ep}] phi_out={phiEff:+.2f} deg (err={errDeg:+.2f} deg) loss={lossC:.5f}", flush=True)
        if ep < 8:
            # Clamp passive conductances G_ij in [6, 55 uS] to stay within gBudgetUs = 180 uS
            grads = [-(rPo["edge_cos"][e] - rNe["edge_cos"][e]) / (2.0 * gNudge) for e in range(5)]
            gnorm = math.sqrt(sum(x * x for x in grads)) + 1e-12
            stepScale = min(lrEp, 6.0 / gnorm)
            gCur = [max(6.0, min(55.0, gCur[e] - stepScale * grads[e])) for e in range(5)]

    writeCsv(os.path.join(outDir, "g3b_ep_closed_loop_train.csv"), g3bTrainFields, trainRows)
    print(f"G3b complete in {time.time() - t0:.1f}s", flush=True)


def runG3cSuite(workers: int, outDir: str, workRoot: str, wfDir: str):
    t0 = time.time()
    print("Running G3c: PhaseProp Adler Jacobian and anti-phase predictive cancellation", flush=True)
    f0W70 = measureF0Ref(0.90, 0.70, 0.90, workRoot, "g3c_w70")
    print(f"  f0(w=0.70, stim=0.90) = {f0W70:.4f} GHz", flush=True)

    wGrid = [round(0.7010 + 0.00125 * k, 5) for k in range(17)]  # 0.7010 .. 0.7210 V
    with ProcessPoolExecutor(max_workers=2) as ex:
        fFree = ex.submit(runG3c1SweepShard, ("free", f0W70, wGrid, workRoot))
        fLock = ex.submit(runG3c1SweepShard, ("locked", f0W70, wGrid, workRoot))
        _, swFree = fFree.result()
        _, swLock = fLock.result()

    lockedIdx = [
        i for i in range(len(wGrid))
        if swLock[i]["plv"] >= 0.99 and abs(swLock[i]["f_out_GHz"] - f0W70) / f0W70 * 100.0 < 0.05
    ]
    phiUnwDeg = [swLock[i]["phi_deg"] for i in range(len(wGrid))]
    if len(lockedIdx) >= 3:
        for k in range(1, len(lockedIdx)):
            iPrev, iCur = lockedIdx[k - 1], lockedIdx[k]
            diff = phiUnwDeg[iCur] - phiUnwDeg[iPrev]
            while diff > 180.0:
                phiUnwDeg[iCur] -= 360.0
                diff -= 360.0
            while diff < -180.0:
                phiUnwDeg[iCur] += 360.0
                diff += 360.0

    # Fit Adler equation f_free(w) - f_ref = c0 + K_inj * sin(phi(w) - phi_0)
    # (c0 absorbs the small 2nd-order DC VDD rectification shift)
    kInjGhz, phi0Rad = 1.0, 0.0
    if len(lockedIdx) >= 5:
        xtx = [[0.0] * 3 for _ in range(3)]
        xty = [0.0] * 3
        for i in lockedIdx:
            ph = math.radians(phiUnwDeg[i])
            y = swFree[i]["f_out_GHz"] - f0W70
            row = [1.0, math.sin(ph), math.cos(ph)]
            for r in range(3):
                xty[r] += row[r] * y
                for c in range(3):
                    xtx[r][c] += row[r] * row[c]
        _, aSin, bCos = _solveLinear(xtx, xty)
        kInjGhz = math.hypot(aSin, bCos)
        phi0Rad = math.atan2(-bCos, aSin)
        midI = lockedIdx[len(lockedIdx) // 2]
        if math.cos(math.radians(phiUnwDeg[midI]) - phi0Rad) < 0:
            phi0Rad = wrapPi(phi0Rad + math.pi)
            kInjGhz = -kInjGhz
        print(f"  [G3c1 Adler Fit] K_inj={kInjGhz:.4f} GHz, phi0={math.degrees(phi0Rad):+.2f} deg, locked={len(lockedIdx)} pts", flush=True)

    sweepRows = []
    dwStep = wGrid[1] - wGrid[0]
    for i, wCur in enumerate(wGrid):
        fFr = swFree[i]["f_out_GHz"]
        fLk = swLock[i]["f_out_GHz"]
        lerr = abs(fLk - f0W70) / f0W70 * 100.0
        if 0 < i < len(wGrid) - 1:
            dfDw = (swFree[i + 1]["f_out_GHz"] - swFree[i - 1]["f_out_GHz"]) / (2.0 * dwStep)
        elif i == 0:
            dfDw = (swFree[1]["f_out_GHz"] - swFree[0]["f_out_GHz"]) / dwStep
        else:
            dfDw = (swFree[-1]["f_out_GHz"] - swFree[-2]["f_out_GHz"]) / dwStep

        dphiFd, dphiAdl, relErr = 0.0, 0.0, 0.0
        if (i in lockedIdx) and ((i - 1) in lockedIdx) and ((i + 1) in lockedIdx):
            dphiFd = (phiUnwDeg[i + 1] - phiUnwDeg[i - 1]) / (2.0 * dwStep)
            cosTerm = math.cos(math.radians(phiUnwDeg[i]) - phi0Rad)
            if abs(kInjGhz * cosTerm) > 1e-6:
                dphiAdl = math.degrees(dfDw / (kInjGhz * cosTerm))
                relErr = abs(dphiAdl - dphiFd) / max(abs(dphiFd), 1e-6) * 100.0

        sweepRows.append({
            "w_dram_V": wCur,
            "f0_free_GHz": round(fFr, 5),
            "f_locked_GHz": round(fLk, 5),
            "lock_err_pct": round(lerr, 5),
            "plv": round(swLock[i]["plv"], 5),
            "phi_deg": round(phiUnwDeg[i], 3),
            "domega_dw_GHz_per_V": round(dfDw, 3),
            "dphi_dw_fd_deg_per_V": round(dphiFd, 2),
            "dphi_dw_adler_deg_per_V": round(dphiAdl, 2),
            "adler_rel_err_pct": round(relErr, 3),
            "v_swing_V": round(swLock[i]["v_swing_V"], 4),
            "p_avg_uW": round(swLock[i]["p_avg_uW"], 3),
        })
    writeCsv(os.path.join(outDir, "g3c1_phaseprop_adler_sweep.csv"), g3c1SweepFields, sweepRows)

    phiMinLk = min(phiUnwDeg[i] for i in lockedIdx) if lockedIdx else -150.0
    phiMaxLk = max(phiUnwDeg[i] for i in lockedIdx) if lockedIdx else -50.0
    wMinLk = wGrid[lockedIdx[0]] if lockedIdx else 0.703
    wMaxLk = wGrid[lockedIdx[-1]] if lockedIdx else 0.719
    spanLk = phiMaxLk - phiMinLk
    targets = [
        ("T0_low",  round(phiMinLk + 0.22 * spanLk, 2)),
        ("T1_mid",  round(phiMinLk + 0.52 * spanLk, 2)),
        ("T2_high", round(phiMinLk + 0.80 * spanLk, 2)),
    ]
    wStartMap = {"T0_low": wMaxLk - 0.002, "T1_mid": wMinLk + 0.002, "T2_high": wMinLk + 0.002}
    dfDwNom = sum(
        r["domega_dw_GHz_per_V"] for r in sweepRows if wMinLk <= r["w_dram_V"] <= wMaxLk
    ) / max(1, len(lockedIdx))

    regRows = []
    for tid, phiT in targets:
        wCur = wStartMap[tid]
        for step in range(8):
            pt = runG3c1SinglePoint(wCur, f0W70, 0.50, False, workRoot, f"g3c1_reg_{tid}_s{step}")
            phiC = pt["phi_deg"]
            midPhi = 0.5 * (phiMinLk + phiMaxLk)
            while phiC - midPhi > 180.0:
                phiC -= 360.0
            while phiC - midPhi < -180.0:
                phiC += 360.0
            err = phiC - phiT
            regRows.append({
                "target_id": tid,
                "phi_target_deg": phiT,
                "step": step,
                "w_dram_V": round(wCur, 6),
                "phi_deg": round(phiC, 3),
                "phase_err_deg": round(err, 3),
                "plv": round(pt["plv"], 5),
                "lock_err_pct": round(pt["lock_err_pct"], 5),
                "p_avg_uW": round(pt["p_uw"], 3),
            })
            if step < 7:
                # Damped Gauss-Newton / Adler-Jacobian update with tongue-margin clamp
                cosT = max(0.25, math.cos(math.radians(phiC) - phi0Rad))
                jacDegPerV = math.degrees(dfDwNom / (kInjGhz * cosT))
                if abs(jacDegPerV) > 100.0:
                    dw = -0.75 * err / jacDegPerV
                    dw = max(-0.004, min(0.004, dw))
                    wCur = max(wMinLk + 0.0005, min(wMaxLk - 0.0005, wCur + dw))
    writeCsv(os.path.join(outDir, "g3c1_phaseprop_regression.csv"), g3c1RegFields, regRows)

    wMidLk = round(0.5 * (wMinLk + wMaxLk), 5)
    vbList = [0.40, 0.44, 0.48, 0.52, 0.56]
    with ProcessPoolExecutor(max_workers=len(vbList)) as ex:
        fPol = [
            ex.submit(runG3c1SinglePoint, wMidLk, f0W70, vb, True, workRoot, f"g3c1_pol_{k}")
            for k, vb in enumerate(vbList)
        ]
        polRes = [f.result() for f in fPol]
    phiPolRef = polRes[2]["phi_deg"]
    polarRows = []
    for pr in polRes:
        drift = math.degrees(wrapPi(math.radians(pr["phi_deg"] - phiPolRef)))
        polarRows.append({
            "vbias_V": pr["vbias_V"],
            "w_dram_V": wMidLk,
            "env_pp_V": round(pr["env_pp_V"], 5),
            "phi_deg": round(pr["phi_deg"], 3),
            "phi_drift_deg": round(drift, 3),
            "plv": round(pr["plv"], 5),
            "f_locked_GHz": round(pr["f_out_GHz"], 5),
            "p_2cell_uW": round(pr["p_uw"], 3),
        })
    writeCsv(os.path.join(outDir, "g3c1_polar_complex_vbias.csv"), g3c1PolarFields, polarRows)

    wbNullList = [round(0.64 + 0.01 * k, 3) for k in range(13)]  # 0.64 .. 0.76 V
    nullTasks = [("shared_bus", 0.70, wb, workRoot, wfDir) for wb in wbNullList]
    nullTasks.append(("single_ref", 0.70, 0.00, workRoot, None))

    mtCases = [
        ("exact_match",    1.00, [1.0, -0.8, 0.6], [1.0, -0.8, 0.6]),
        ("zero_pred",      0.00, [1.0, -0.8, 0.6], [0.0,  0.0, 0.0]),
        ("inv_pred",      -1.00, [1.0, -0.8, 0.6], [-1.0, 0.8, -0.6]),
        ("scale_0p25",     0.25, [1.0, -0.8, 0.6], [0.25, -0.20, 0.15]),
        ("scale_0p50",     0.50, [1.0, -0.8, 0.6], [0.50, -0.40, 0.30]),
        ("scale_0p75",     0.75, [1.0, -0.8, 0.6], [0.75, -0.60, 0.45]),
        ("err_tone0_only", 0.67, [1.0, -0.8, 0.6], [0.0, -0.8, 0.6]),
        ("err_tone1_only", 0.67, [1.0, -0.8, 0.6], [1.0,  0.0, 0.6]),
        ("err_tone2_only", 0.67, [1.0, -0.8, 0.6], [1.0, -0.8, 0.0]),
        ("err_t0_neg",     0.67, [1.0, -0.8, 0.6], [-1.0, -0.8, 0.6]),
        ("both_zero_ctrl", 1.00, [0.0,  0.0, 0.0], [0.0,  0.0, 0.0]),
    ]
    mtTasks = [(nm, al, xv, xhv, workRoot) for (nm, al, xv, xhv) in mtCases]

    nullRows, mtRows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in nullTasks:
            futs[ex.submit(runG3c2NullShard, tk)] = "null"
        for tk in mtTasks:
            futs[ex.submit(runG3c2MultitonePredShard, tk)] = "mt"
        for fut in as_completed(futs):
            res = fut.result()
            if futs[fut] == "null":
                nullRows.append(res)
            else:
                mtRows.append(res)

    refF0 = next((r["bus_A_f0_V"] for r in nullRows if r["topo"] == "single_ref"), 0.25)
    for r in nullRows:
        r["f0_supp_dB"] = round(20.0 * math.log10(max(refF0, 1e-9) / max(r["bus_A_f0_V"], 1e-9)), 2)
    nullRows.sort(key=lambda r: (r["topo"], r["w_B_V"]))
    writeCsv(os.path.join(outDir, "g3c2_antiphase_null_sweep.csv"), g3c2NullFields, nullRows)

    for r in mtRows:
        r["bus_f0_supp_dB"] = round(20.0 * math.log10(max(refF0, 1e-9) / max(r["bus_f0_V"], 1e-9)), 2)
    mtOrder = {c[0]: idx for idx, c in enumerate(mtCases)}
    mtRows.sort(key=lambda r: mtOrder.get(r["case_name"], 99))
    writeCsv(os.path.join(outDir, "g3c2_multitone_predictive_cancel.csv"), g3c2MtFields, mtRows)

    print(f"G3c complete in {time.time() - t0:.1f}s", flush=True)


def _probe2spinSmallAngle(args):
    """Test whether a coupler repels from a small initial offset (~20 deg, 0.9 ps) to 180 deg or locks at 0 deg."""
    kind, valStr, stagPs, workRoot = args
    tag = f"af20_{kind}_{valStr}_{stagPs:.1f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    lines = [
        f"// 2-Spin Small-Angle (20 deg) Repulsion Probe | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_BL   (bl 0)    vsource dc=0.70 type=dc",
        "V_STA  (st_a 0)  vsource type=pulse val0=0 val1=0.90 delay=2.0000n rise=2p fall=2p width=30n period=100n",
        f"V_STB  (st_b 0)  vsource type=pulse val0=0 val1=0.90 delay={2.0 + stagPs * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
    ]
    if kind == "shared_bus":
        lines.extend([
            "XA (vdd_r 0 st_a bl wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 st_b bl wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "ic bus_ab=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
        ])
    elif kind == "ring_af_R":
        lines.extend([
            "XA (vdd_r 0 st_a bl wl vbias out_a cap_a vg_a n1_a n2_a) larsh_cell_ring",
            "XB (vdd_r 0 st_b bl wl vbias out_b cap_b vg_b n1_b n2_b) larsh_cell_ring",
            "C_EA (n1_a m_a) capacitor c=20f",
            f"R_EA (m_a n2_b) resistor  r={valStr}",
            "C_EB (n2_a m_b) capacitor c=20f",
            f"R_EB (m_b n1_b) resistor  r={valStr}",
            "ic out_a=0 out_b=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
        ])
    else:
        lines.extend([
            "XA (vdd_r 0 st_a bl wl vbias out_a cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 st_b bl wl vbias out_b cap_b vg_b n1_b) larsh_cell",
            f"R_E (out_a out_b) resistor r={valStr}" if kind == "out_R" else f"C_E (out_a out_b) capacitor c={valStr}",
            "ic out_a=0 out_b=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
        ])
    lines.extend([
        "save n1_a n1_b",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=12n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    res = {"kind": kind, "val": valStr, "stag_ps": stagPs, "plv": 0.0, "dphi_deg": 0.0, "f_ghz": 0.0}
    for sig in iterNutasciiBlocks(rawPath):
        tu, va = resampleUniform(sig["time"], sig["n1_a"], 5.0e-9, 11.8e-9, 1.5e-12)
        _, vb = resampleUniform(sig["time"], sig["n1_b"], 5.0e-9, 11.8e-9, 1.5e-12)
        ea, _, _, _, _, _ = extractCyclesStrict(tu, va, minSwing=0.10, hystFrac=0.25)
        eb, _, _, _, _, _ = extractCyclesStrict(tu, vb, minSwing=0.10, hystFrac=0.25)
        plv, dphi, fa, _ = computePlvAndPhase(ea, eb, 9.0e-9, 11.6e-9, nGrid=800)
        res.update({"plv": round(plv, 4), "dphi_deg": round(dphi, 2), "f_ghz": round(fa, 4)})
    shutil.rmtree(shardDir, ignore_errors=True)
    return res


def runProbeAf(workers: int, workRoot: str):
    t0 = time.time()
    print("G3a2 antiferromagnetic 0-deg repulsion and ring_af_R probe", flush=True)
    probes = [
        ("shared_bus", "0",    0.9, workRoot),
        ("out_R",      "1.5k", 0.9, workRoot),
        ("out_C",      "1.0f", 0.9, workRoot),
        ("ring_af_R",  "20k",  0.9, workRoot),
        ("ring_af_R",  "35k",  0.9, workRoot),
        ("ring_af_R",  "50k",  0.9, workRoot),
    ]
    with ProcessPoolExecutor(max_workers=len(probes)) as ex:
        pRes = list(ex.map(_probe2spinSmallAngle, probes))
    print("  [1] Small-angle (0.9 ps ~ 20 deg) repulsion test:", flush=True)
    fRaf35 = 61.0
    for r in pRes:
        print(f"    {r['kind']:11s} {r['val']:5s} -> PLV={r['plv']:.4f} dphi={r['dphi_deg']:+7.2f} deg | f={r['f_ghz']:.4f} GHz", flush=True)
        if r["kind"] == "ring_af_R" and r["val"] == "35k":
            fRaf35 = r["f_ghz"]

    chk = [
        ("C4_square", "annealed", 0, "ring_af_R", "35k", fRaf35, 0.045, 4.5, workRoot, None),
        ("C4_square", "annealed", 1, "ring_af_R", "35k", fRaf35, 0.045, 4.5, workRoot, None),
        ("C4_square", "annealed", 2, "ring_af_R", "35k", fRaf35, 0.045, 4.5, workRoot, None),
        ("K4_frust",  "annealed", 0, "ring_af_R", "35k", fRaf35, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 0, "ring_af_R", "45k", fRaf35, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 1, "ring_af_R", "45k", fRaf35, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "annealed", 2, "ring_af_R", "45k", fRaf35, 0.045, 4.5, workRoot, None),
        ("M8_mobius", "static",   0, "ring_af_R", "45k", fRaf35, 0.045, 4.5, workRoot, None),
    ]
    with ProcessPoolExecutor(max_workers=len(chk)) as ex:
        rChk = list(ex.map(runG3a2MaxcutShard, chk))
    print("  [2] 0-T symmetric ring_af_R Max-Cut verification:", flush=True)
    for r in rChk:
        print(
            f"    {r['graph']:10s} {r['shil_mode']:8s} s={r['seed']} {r['coupler_val']:4s} -> "
            f"cut={r['cut_value']}/{r['cut_opt']} spins={r['spin_bits']} minPLV={r['min_spin_plv']:.3f} "
            f"maxBinErr={r['max_bin_phase_err_deg']:.2f} deg f={r['f_mean_GHz']:.3f}",
            flush=True,
        )
    print(f"probe_af complete in {time.time() - t0:.1f}s", flush=True)


def runM8Binarize(workers: int, outDir: str, workRoot: str, wfDir: str):
    """
    104T M8_mobius XY-to-binary-Ising phase-transition verification.
    Stage 1 maps (R_edge in {180k, 250k, 330k, 450k}) x (A_SHIL in {50, 58, 65 mV}) across
    the critical K_s / K_c = 0.414 binarization threshold.
    Stage 2 evaluates 10 randomized annealed seeds and 5 static SHIL seeds at the selected
    binary-Ising operating point and exports the seed-0 waveform.
    """
    t0 = time.time()
    print("Running G3a2 M8_mobius binary-Ising phase-transition verification", flush=True)
    f0W70 = measureF0Ref(0.90, 0.70, 0.90, workRoot, "m8_w70")
    rGrid = ["180k", "250k", "330k", "450k"]
    calTasks = [("M8_mobius", "annealed", 99, "ring_af_R", rv, f0W70, 0.0, 2.0, workRoot, None) for rv in rGrid]
    fFreeMap = {}
    with ProcessPoolExecutor(max_workers=len(calTasks)) as ex:
        for res in ex.map(runG3a2MaxcutShard, calTasks):
            fFreeMap[res["coupler_val"]] = res["f_mean_GHz"]
            print(f"  [M8 Free Cal] R={res['coupler_val']:4s} -> f_free={res['f_mean_GHz']:.4f} GHz", flush=True)

    aSpecs = [
        (0.050, 0.9980),
        (0.058, 0.9974),
        (0.065, 0.9966),
    ]
    probeTasks = []
    probeMeta = []
    for rv in rGrid:
        for aVal, fScale in aSpecs:
            fSh = fFreeMap[rv] * fScale
            probeTasks.append(("M8_mobius", "annealed", 0, "ring_af_R", rv, fSh, aVal, 5.5, workRoot, None))
            probeMeta.append((rv, aVal, fScale, fSh))

    probeRows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(probeTasks))) as ex:
        for meta, res in zip(probeMeta, ex.map(runG3a2MaxcutShard, probeTasks)):
            rv, aVal, fScale, fSh = meta
            resP = dict(res)
            resP["a_shil_V"] = aVal
            resP["f_scale"] = fScale
            probeRows.append(resP)
            print(
                f"  [M8 Probe] R={rv:4s} A={aVal*1e3:4.0f}mV -> cut={res['cut_value']:2d}/10 "
                f"maxBinErr={res['max_bin_phase_err_deg']:6.2f} deg minPLV={res['min_spin_plv']:.4f} "
                f"f={res['f_mean_GHz']:.4f} vs shil/2={fSh:.4f} spins={res['spin_bits']}",
                flush=True,
            )

    probeFields = g3a2Fields + ["a_shil_V", "f_scale"]
    writeCsv(os.path.join(outDir, "g3a2_m8_phase_transition_probe.csv"), probeFields, probeRows)

    def _rNum(rvStr: str) -> float:
        return float(rvStr.rstrip("k"))

    goodBin = [
        r for r in probeRows
        if r["cut_value"] == 10 and r["min_spin_plv"] >= 0.99 and r["max_bin_phase_err_deg"] < 12.0
    ]
    if goodBin:
        crisp = [r for r in goodBin if r["max_bin_phase_err_deg"] < 5.0]
        if crisp:
            chosen = min(crisp, key=lambda r: (_rNum(r["coupler_val"]), r["a_shil_V"]))
        else:
            chosen = min(goodBin, key=lambda r: r["max_bin_phase_err_deg"])
    else:
        gsAny = [r for r in probeRows if r["cut_value"] == 10]
        chosen = min(gsAny if gsAny else probeRows, key=lambda r: r["max_bin_phase_err_deg"])

    rOpt = chosen["coupler_val"]
    aOpt = chosen["a_shil_V"]
    fOpt = chosen["f_shil_GHz"] / 2.0
    print(
        f"  [M8 Selected] R={rOpt} A_SHIL={aOpt*1e3:.0f}mV f_shil/2={fOpt:.4f} GHz "
        f"(probe maxBinErr={chosen['max_bin_phase_err_deg']:.2f} deg)",
        flush=True,
    )

    seedTasks = []
    for s in range(10):
        seedTasks.append(("M8_mobius", "annealed", s, "ring_af_R", rOpt, fOpt, aOpt, 5.5, workRoot, wfDir))
    for s in range(5):
        seedTasks.append(("M8_mobius", "static", s, "ring_af_R", rOpt, fOpt, aOpt, 5.5, workRoot, None))

    m8Rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(seedTasks))) as ex:
        for res in ex.map(runG3a2MaxcutShard, seedTasks):
            m8Rows.append(res)
            print(
                f"    [M8 {res['shil_mode']:8s} s{res['seed']:02d}] cut={res['cut_value']:2d}/10 "
                f"maxBinErr={res['max_bin_phase_err_deg']:6.2f} deg minPLV={res['min_spin_plv']:.4f} "
                f"f={res['f_mean_GHz']:.4f} spins={res['spin_bits']}",
                flush=True,
            )

    m8Rows.sort(key=lambda r: (r["shil_mode"], r["seed"]))
    writeCsv(os.path.join(outDir, "g3a2_m8_binarized.csv"), g3a2Fields, m8Rows)
    annHits = sum(r["is_ground_state"] for r in m8Rows if r["shil_mode"] == "annealed")
    staHits = sum(r["is_ground_state"] for r in m8Rows if r["shil_mode"] == "static")
    print(f"m8_binarize complete: Annealed={annHits}/10, Static={staHits}/5 in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Gauntlet Stage G3 Spectre runner")
    ap.add_argument("--mode", choices=["sanity", "probe_af", "m8_binarize", "g3a", "g3b", "g3c", "rev1", "all"], default="sanity")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    wfDir = os.path.join(args.outDir, "waveforms")
    os.makedirs(wfDir, exist_ok=True)
    shutil.rmtree(args.workRoot, ignore_errors=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanity(args.workers, args.workRoot)
    elif args.mode == "probe_af":
        runProbeAf(args.workers, args.workRoot)
    elif args.mode == "m8_binarize":
        runM8Binarize(args.workers, args.outDir, args.workRoot, wfDir)
    elif args.mode == "g3a":
        runG3aSuite(args.workers, args.outDir, args.workRoot, wfDir)
    elif args.mode == "g3b":
        runG3bSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g3c":
        runG3cSuite(args.workers, args.outDir, args.workRoot, wfDir)
    elif args.mode == "rev1":
        runG3aSuite(args.workers, args.outDir, args.workRoot, wfDir)
        runG3bSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "all":
        runG3aSuite(args.workers, args.outDir, args.workRoot, wfDir)
        runG3bSuite(args.workers, args.outDir, args.workRoot)
        runG3cSuite(args.workers, args.outDir, args.workRoot, wfDir)

    shutil.rmtree(args.workRoot, ignore_errors=True)


if __name__ == "__main__":
    main()
