#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""Sharded 16 nm FinFET Spectre worker for the Domain 4 compute suite.

Stages:
  0) Cal:    12-tone active series-stacked tail mixing transfer H_mix(f_k) across
             the collision-free Mod-12 lattice (0.8..14.0 GHz, 1.2 GHz spacing).
  1) Suite1: 9x9 (81-point) four-quadrant signed multiplication grid (x, w in {-4..+4})
             with signed integer quantization and zero-operand rejection (13T cell).
  2) Suite2: Coupled 4-cell (52T+4C) matrix-vector multiplication tile (y = W x):
             - 2A: 4x8 real MVM (32 parallel real MACs, 1.625 T/MAC) on shared 100-ohm bus.
             - 2B: 4x4 complex Hermitian MVM (64 parallel real MACs, 0.8125 T/MAC).
  3) Suite3: Vector-length scaling frontier in a single 13T cell:
             - Real lattice K in {1, 2, 4, 8, 10, 12}.
             - Complex Hermitian K_c in {1, 2, 4, 6, 8} (4, 8, 16, 24, 32 real MACs).

Target PDK: TSMC 16 nm FinFET (TTMacro_MOS_MOSCAP). Uses Python 3.9 stdlib only.
"""

from __future__ import annotations

import argparse
import cmath
import csv
import json
import math
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

pdkModelPath = os.environ.get(
    "TSMC_N16_PDK_MODEL",
    os.environ.get(
        "TSMC_N16_PDK_INCLUDE",
        "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
    ),
)
pdkInclude = f'include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP'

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
"""

vDd = 0.90
vWl = 1.25
vBias = 0.50
vDcBias = 0.60
tRefS = 3.5e-9
tWinS = 10.0e-9  # 4.0 ns to 14.0 ns analysis window (df = 0.10 GHz)
fIfGhz = 0.30

# 12-channel Mod-12 collision-free lattice (nStim = 8, 20, ..., 140 => 2 mod 6, spacing = 1.2 GHz != 2*fIf)
# Avoids 2nd-order, 3rd-order, and reverse-difference (fStim,m - fBl,k = fIf) collisions.
mod6LatticeGhz = [round(0.1 * (8 + 12 * i), 1) for i in range(12)]
# Golomb K=4 subset for 4x4 complex MVM (all pairwise differences distinct: 1.2..7.2 GHz)
golombK4Ghz = [0.8, 2.0, 4.4, 8.0]
golombK4Idx = [mod6LatticeGhz.index(f) for f in golombK4Ghz]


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
            ["spectre", "-format", "nutascii", "sim.scs", "=log", "sim.log"],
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
            tail = "".join(lf.readlines()[-25:])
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


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.04):
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], [])
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], ([], [])
    hyst = max(0.08, 0.25 * (vMaxAll - vMinAll))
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
    return tRise, tPk, envPp, (tFr, fInst)


def solveLinear(matA, vecB):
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


def fitMultiFreq(tPts, yPts, freqsHz: list[float], tRef: float = tRefS):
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
    c = solveLinear(xtx, xty)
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


def buildToneChain(prefix: str, startNode: str, endNode: str, terms: list[tuple[float, float, float]]):
    active = [(f, a, b) for (f, a, b) in terms if math.hypot(a, b) > 1e-7]
    if not active:
        return [f"V_{prefix}_ZERO ({endNode} {startNode}) vsource dc=0 type=dc"]
    lines = []
    prev = startNode
    for idx, (fGhz, aCos, bSin) in enumerate(active):
        nxt = endNode if idx == len(active) - 1 else f"{prefix}_n{idx}"
        rAmp = math.hypot(aCos, bSin)
        phDeg = math.degrees(math.atan2(aCos, bSin))
        lines.append(
            f"V_{prefix}_{idx} ({nxt} {prev}) vsource type=sine sinedc=0 ampl={rAmp:.6f} freq={fGhz:.4f}G sinephase={phDeg:.4f} delay=3.5n"
        )
        prev = nxt
    return lines


def writeCsv(path: str, fieldnames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def r2LinearOrigin(trues, meas):
    """Fit yHat = slope * x through origin and compute R^2, RMSE, max error, and full scale."""
    sXx = sum(x * x for x in trues)
    sXy = sum(x * y for x, y in zip(trues, meas))
    slope = (sXy / sXx) if sXx > 1e-24 else 1.0
    preds = [y / slope if abs(slope) > 1e-18 else 0.0 for y in meas]
    mT = sum(trues) / len(trues)
    ssTot = sum((x - mT) ** 2 for x in trues)
    ssRes = sum((x - p) ** 2 for x, p in zip(trues, preds))
    r2 = (1.0 - ssRes / ssTot) if ssTot > 1e-24 else 0.0
    rmse = math.sqrt(ssRes / len(trues))
    fs = max(abs(x) for x in trues) if trues else 1.0
    maxErr = max(abs(x - p) for x, p in zip(trues, preds))
    return slope, r2, rmse, maxErr, fs, preds


# Step 0: active series-stacked tail mixing calibration H_mix(f_k)

def runHmixProbe(args):
    idx, fSt, workRoot = args
    fBl = round(fSt + fIfGhz, 2)
    aCal = 0.020
    sd = os.path.join(workRoot, f"cal_t{idx:02d}")
    lines = (
        [
            f"// Active H_mix Calibration | tone={idx} f_st={fSt}G f_bl={fBl}G",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BL0  (bl_0 0)  vsource dc={vDcBias:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", [(fSt, aCal, 0.0)])
        + buildToneChain("BL", "bl_0", "bl", [(fBl, aCal, 0.0)])
        + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9, fSt * 1e9, fBl * 1e9]
    res = None
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        _, amps, cosC, sinC, _, _ = fitMultiFreq(tFr, fInst, fitFreqs)
        res = {
            "tone_idx": idx,
            "f_stim_GHz": fSt,
            "f_bl_GHz": fBl,
            "mix_cos_GHz": round(cosC[0], 6),
            "mix_sin_GHz": round(sinC[0], 6),
            "h_mix_mag_GHz": round(amps[0], 6),
            "h_mix_norm": 1.0,
            "h_mix_phase_deg": round(-math.degrees(math.atan2(sinC[0], cosC[0])), 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return res


def runHmixCal(workRoot: str, workers: int):
    tasks = [(i, fSt, workRoot) for i, fSt in enumerate(mod6LatticeGhz)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for r in ex.map(runHmixProbe, tasks):
            rows.append(r)
    rows.sort(key=lambda r: r["tone_idx"])
    m0 = rows[0]["h_mix_mag_GHz"]
    for r in rows:
        r["h_mix_norm"] = round(r["h_mix_mag_GHz"] / m0, 5)
    return rows


# Suite 1: 9x9 four-quadrant signed multiplication and quantization grid

def runSuite1Point(args):
    xInt, wInt, stepV, h0Inv, workRoot = args
    fSt = mod6LatticeGhz[0]
    fBl = round(fSt + fIfGhz, 2)
    invMag, leadRad = h0Inv
    ax = xInt * stepV
    aw = wInt * stepV * invMag
    termsSt = [(fSt, ax, 0.0)]
    termsBl = [(fBl, aw * math.cos(leadRad), -aw * math.sin(leadRad))]
    sd = os.path.join(workRoot, f"s1_x{xInt:+d}_w{wInt:+d}")
    lines = (
        [
            f"// Suite1 4-Quadrant Multiplier | x={xInt} w={wInt}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BL0  (bl_0 0)  vsource dc={vDcBias:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", termsSt)
        + buildToneChain("BL", "bl_0", "bl", termsBl)
        + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9, fSt * 1e9, fBl * 1e9]
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], vDd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        fDc, amps, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
        row = {
            "x_int": xInt,
            "w_int": wInt,
            "true_prod_int": xInt * wInt,
            "x_V": round(xInt * stepV, 4),
            "w_V": round(wInt * stepV, 4),
            "f_dc_GHz": round(fDc, 5),
            "if_cos_GHz": round(cosC[0], 6),
            "if_sin_GHz": round(sinC[0], 6),
            "if_mag_GHz": round(amps[0], 6),
            "fm_r2": round(fmR2, 5),
            "p_avg_uW": round(pUw, 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return row


# Suite 2: coupled 4-cell (52T+4C) matrix-vector multiplication tile

def runSuite2RealMvm(args):
    trialId, label, xVec, wMat, aSc, hInv8, workRoot = args
    kDim = 8
    fStim = mod6LatticeGhz[:kDim]
    termsSt = [(fStim[m], xVec[m] * aSc, 0.0) for m in range(kDim)]

    sd = os.path.join(workRoot, f"s2_real_t{trialId:02d}")
    lines = (
        [
            f"// Suite2A Coupled 4x8 Real MVM Tile (52T+4C, 32 MACs) | trial={trialId} ({label})",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        ]
        + buildToneChain("ST", "st_0", "stim_src", termsSt)
        + ["R_STBUS (stim_src stim_bus) resistor r=100"]
    )

    for rIdx in range(4):
        lines.append(f"V_BLDC_{rIdx} (bl0_{rIdx} 0) vsource dc={vDcBias:.4f} type=dc")
        termsBl = []
        for m in range(kDim):
            fb = round(fStim[m] + fIfGhz, 2)
            invMag, leadRad = hInv8[m]
            ampEq = wMat[rIdx][m] * aSc * invMag
            termsBl.append((fb, ampEq * math.cos(leadRad), -ampEq * math.sin(leadRad)))
        lines.extend(buildToneChain(f"BL{rIdx}", f"bl0_{rIdx}", f"bl_{rIdx}", termsBl))
        lines.append(
            f"X{rIdx} (vdd_r 0 stim_bus bl_{rIdx} wl vbias vout{rIdx} cap{rIdx} vgnd{rIdx} n1_{rIdx}) larsh_cell"
        )

    icParts = [
        f"vout{r}=0 cap{r}=0 vgnd{r}=0 n1_{r}=0 X{r}.net2=0 X{r}.net9=0 X{r}.net10=0 X{r}.net15=0"
        for r in range(4)
    ]
    lines.extend([
        "ic " + " ".join(icParts),
        "save vout0 vout1 vout2 vout3 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim] + [(f + fIfGhz) * 1e9 for f in fStim]

    rows = []
    for sig in iterNutasciiBlocks(rawPath):
        pTileUw = computePowerUw(sig["time"], vDd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        for rIdx in range(4):
            tu, vu = resampleUniform(sig["time"], sig[f"vout{rIdx}"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            fDc, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
            dotNorm = sum(wMat[rIdx][m] * xVec[m] for m in range(kDim))
            trueY = dotNorm * (aSc ** 2)
            rows.append({
                "trial_id": trialId,
                "label": label,
                "row_idx": rIdx,
                "true_y_V2": round(trueY, 8),
                "true_y_norm": round(dotNorm, 5),
                "f_dc_GHz": round(fDc, 5),
                "if_cos_GHz": round(cosC[0], 6),
                "if_sin_GHz": round(sinC[0], 6),
                "fm_r2": round(fmR2, 5),
                "p_tile_uW": round(pTileUw, 3),
                "e_per_mac_fJ": round(pTileUw * (tWinS * 1e9) / 32.0, 3),
            })
    shutil.rmtree(sd, ignore_errors=True)
    return rows


def runSuite2ComplexMvm(args):
    trialId, label, zxVec, zwMat, aSc, hInvK4, workRoot = args
    kC = 4
    fStim = golombK4Ghz
    termsSt = [(fStim[m], zxVec[m].real * aSc, -zxVec[m].imag * aSc) for m in range(kC)]

    sd = os.path.join(workRoot, f"s2_cplx_t{trialId:02d}")
    lines = (
        [
            f"// Suite2B Coupled 4x4 Complex Hermitian MVM Tile (52T+4C, 64 real MACs) | trial={trialId} ({label})",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        ]
        + buildToneChain("ST", "st_0", "stim_src", termsSt)
        + ["R_STBUS (stim_src stim_bus) resistor r=100"]
    )

    for rIdx in range(4):
        lines.append(f"V_BLDC_{rIdx} (bl0_{rIdx} 0) vsource dc={vDcBias:.4f} type=dc")
        termsBl = []
        for m in range(kC):
            fb = round(fStim[m] + fIfGhz, 2)
            invMag, leadRad = hInvK4[m]
            zw = zwMat[rIdx][m] * aSc * invMag * cmath.exp(1j * leadRad)
            termsBl.append((fb, zw.real, -zw.imag))
        lines.extend(buildToneChain(f"BL{rIdx}", f"bl0_{rIdx}", f"bl_{rIdx}", termsBl))
        lines.append(
            f"X{rIdx} (vdd_r 0 stim_bus bl_{rIdx} wl vbias vout{rIdx} cap{rIdx} vgnd{rIdx} n1_{rIdx}) larsh_cell"
        )

    icParts = [
        f"vout{r}=0 cap{r}=0 vgnd{r}=0 n1_{r}=0 X{r}.net2=0 X{r}.net9=0 X{r}.net10=0 X{r}.net15=0"
        for r in range(4)
    ]
    lines.extend([
        "ic " + " ".join(icParts),
        "save vout0 vout1 vout2 vout3 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim] + [(f + fIfGhz) * 1e9 for f in fStim]

    rows = []
    for sig in iterNutasciiBlocks(rawPath):
        pTileUw = computePowerUw(sig["time"], vDd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        for rIdx in range(4):
            tu, vu = resampleUniform(sig["time"], sig[f"vout{rIdx}"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            _, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
            zDot = sum(zxVec[m].conjugate() * zwMat[rIdx][m] for m in range(kC)) * (aSc ** 2)
            rows.append({
                "trial_id": trialId,
                "label": label,
                "row_idx": rIdx,
                "true_re_V2": round(zDot.real, 8),
                "true_im_V2": round(zDot.imag, 8),
                "meas_re_GHz": round(cosC[0], 6),
                "meas_im_GHz": round(-sinC[0], 6),
                "fm_r2": round(fmR2, 5),
                "p_tile_uW": round(pTileUw, 3),
                "e_per_mac_fJ": round(pTileUw * (tWinS * 1e9) / 64.0, 3),
            })
    shutil.rmtree(sd, ignore_errors=True)
    return rows


# Suite 3: vector-length scaling frontier (real K=1..12, complex K_c=1..8)

def runSuite3RealPt(args):
    kDim, ptIdx, xVec, wVec, aSc, hInvK, workRoot = args
    fStim = mod6LatticeGhz[:kDim]
    termsSt = [(fStim[m], xVec[m] * aSc, 0.0) for m in range(kDim)]
    termsBl = []
    for m in range(kDim):
        fb = round(fStim[m] + fIfGhz, 2)
        invMag, leadRad = hInvK[m]
        ampEq = wVec[m] * aSc * invMag
        termsBl.append((fb, ampEq * math.cos(leadRad), -ampEq * math.sin(leadRad)))

    sd = os.path.join(workRoot, f"s3_real_k{kDim:02d}_p{ptIdx:02d}")
    lines = (
        [
            f"// Suite3 Real K-Scaling | K={kDim} pt={ptIdx}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BL0  (bl_0 0)  vsource dc={vDcBias:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", termsSt)
        + buildToneChain("BL", "bl_0", "bl", termsBl)
        + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim] + [(f + fIfGhz) * 1e9 for f in fStim]
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], vDd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        _, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
        trueDot = sum(xVec[m] * wVec[m] for m in range(kDim)) * (aSc ** 2)
        row = {
            "kind": "real",
            "k_tones": kDim,
            "n_real_macs": kDim,
            "pt_idx": ptIdx,
            "a_sc_V": round(aSc, 5),
            "true_re_V2": round(trueDot, 8),
            "true_im_V2": 0.0,
            "meas_re_GHz": round(cosC[0], 6),
            "meas_im_GHz": round(-sinC[0], 6),
            "fm_r2": round(fmR2, 5),
            "p_avg_uW": round(pUw, 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return row


def runSuite3CplxPt(args):
    kC, ptIdx, zxVec, zwVec, aSc, hInvK, workRoot = args
    fStim = mod6LatticeGhz[:kC]
    termsSt = [(fStim[m], zxVec[m].real * aSc, -zxVec[m].imag * aSc) for m in range(kC)]
    termsBl = []
    for m in range(kC):
        fb = round(fStim[m] + fIfGhz, 2)
        invMag, leadRad = hInvK[m]
        zw = zwVec[m] * aSc * invMag * cmath.exp(1j * leadRad)
        termsBl.append((fb, zw.real, -zw.imag))

    sd = os.path.join(workRoot, f"s3_cplx_k{kC:02d}_p{ptIdx:02d}")
    lines = (
        [
            f"// Suite3 Complex K-Scaling | K_c={kC} ({4 * kC} real MACs) pt={ptIdx}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BL0  (bl_0 0)  vsource dc={vDcBias:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", termsSt)
        + buildToneChain("BL", "bl_0", "bl", termsBl)
        + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
    )
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim] + [(f + fIfGhz) * 1e9 for f in fStim]
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], vDd, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        _, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
        zDot = sum(zxVec[m].conjugate() * zwVec[m] for m in range(kC)) * (aSc ** 2)
        row = {
            "kind": "complex",
            "k_tones": kC,
            "n_real_macs": 4 * kC,
            "pt_idx": ptIdx,
            "a_sc_V": round(aSc, 5),
            "true_re_V2": round(zDot.real, 8),
            "true_im_V2": round(zDot.imag, 8),
            "meas_re_GHz": round(cosC[0], 6),
            "meas_im_GHz": round(-sinC[0], 6),
            "fm_r2": round(fmR2, 5),
            "p_avg_uW": round(pUw, 3),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return row


def main():
    ap = argparse.ArgumentParser(description="Domain 4 compute suite Spectre worker")
    ap.add_argument("--outDir", "--out-dir", dest="outDir", default="results")
    ap.add_argument("--workRoot", "--work-root", dest="workRoot", default=os.path.join(os.getcwd(), "tmp_work"))
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.outDir, exist_ok=True)
    shutil.rmtree(args.workRoot, ignore_errors=True)
    os.makedirs(args.workRoot, exist_ok=True)

    print("Step 0: Active H_mix calibration", flush=True)
    hmixRows = runHmixCal(args.workRoot, args.workers)
    writeCsv(
        os.path.join(args.outDir, "cal_hmix_16.csv"),
        ["tone_idx", "f_stim_GHz", "f_bl_GHz", "mix_cos_GHz", "mix_sin_GHz", "h_mix_mag_GHz", "h_mix_norm", "h_mix_phase_deg"],
        hmixRows,
    )
    hInvAll = [(1.0 / max(r["h_mix_norm"], 0.1), -math.radians(r["h_mix_phase_deg"])) for r in hmixRows]
    hInvK4 = [hInvAll[i] for i in golombK4Idx]
    print(
        f"  Calibrated {len(hmixRows)} tones in {time.time() - t0:.1f}s | "
        f"f0={hmixRows[0]['h_mix_mag_GHz']:.4f}G -> f_last={hmixRows[-1]['h_mix_norm']:.4f} "
        f"({hmixRows[-1]['h_mix_phase_deg']:+.1f} deg)",
        flush=True,
    )

    stepV = 0.010
    s1Tasks = [
        (xi, wi, stepV, hInvAll[0], args.workRoot)
        for xi in range(-4, 5)
        for wi in range(-4, 5)
    ]

    # Suite 2A: 10 coupled 4x8 real MVM trials
    rng = random.Random(2026)
    s2aTasks = []
    x0 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    w0 = [
        [0.0] * 8,                                         # Row 0: zero weight (crosstalk test)
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],          # Row 1: orthogonal to x0 (dot=0)
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],      # Row 2: +8 full-scale
        [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],      # Row 3: -8 full-scale
    ]
    s2aTasks.append((0, "crosstalk_orth_ctrl", x0, w0, 0.012, hInvAll[:8], args.workRoot))
    x1 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    w1 = [
        [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0],
        [-0.5, -0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    ]
    s2aTasks.append((1, "structured_ladder", x1, w1, 0.012, hInvAll[:8], args.workRoot))
    for tid in range(2, 10):
        xv = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(8)]
        wm = [[round(rng.uniform(-1.0, 1.0), 3) for _ in range(8)] for _ in range(4)]
        s2aTasks.append((tid, f"rand_{tid}", xv, wm, 0.012, hInvAll[:8], args.workRoot))

    # Suite 2B: 8 coupled 4x4 complex Hermitian MVM trials (64 real MACs/run)
    rngC = random.Random(3033)
    s2bTasks = []
    zx0 = [1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j]
    zw0 = [
        [0j, 0j, 0j, 0j],                                # Row 0: zero-weight crosstalk test
        [1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j],               # Row 1: pure real +4
        [0 + 1j, -1 + 0j, 0 - 1j, 1 + 0j],               # Row 2: pure imag +4j
        [-1 + 0j, 0 - 1j, 1 + 0j, 0 + 1j],               # Row 3: pure real -4
    ]
    s2bTasks.append((0, "cplx_crosstalk_ctrl", zx0, zw0, 0.015, hInvK4, args.workRoot))
    for tid in range(1, 8):
        zx = [complex(round(rngC.uniform(-0.85, 0.85), 3), round(rngC.uniform(-0.85, 0.85), 3)) for _ in range(4)]
        zw = [
            [complex(round(rngC.uniform(-0.85, 0.85), 3), round(rngC.uniform(-0.85, 0.85), 3)) for _ in range(4)]
            for _ in range(4)
        ]
        s2bTasks.append((tid, f"cplx_rand_{tid}", zx, zw, 0.015, hInvK4, args.workRoot))

    # Suite 3: K-scaling frontier
    rngS = random.Random(4044)
    s3RealTasks = []
    for kDim in (1, 2, 4, 8, 10, 12):
        aSc = min(0.032, round(0.040 / math.sqrt(kDim), 5))
        pairs = [([1.0] * kDim, [1.0] * kDim), ([1.0] * kDim, [-1.0] * kDim)]
        if kDim >= 2:
            xO = [1.0 if i % 2 == 0 else -1.0 for i in range(kDim)]
            wO = [1.0] * kDim
            pairs.append((xO, wO))
        else:
            pairs.append(([1.0], [0.0]))
        for _ in range(9):
            xv = [round(rngS.uniform(-1.0, 1.0), 3) for _ in range(kDim)]
            wv = [round(rngS.uniform(-1.0, 1.0), 3) for _ in range(kDim)]
            pairs.append((xv, wv))
        for pIdx, (xv, wv) in enumerate(pairs):
            s3RealTasks.append((kDim, pIdx, xv, wv, aSc, hInvAll[:kDim], args.workRoot))

    s3CplxTasks = []
    for kC in (1, 2, 4, 6, 8):
        aSc = min(0.025, round(0.030 / math.sqrt(kC), 5))
        pairs = [([1 + 0j] * kC, [1 + 0j] * kC), ([1 + 0j] * kC, [0 + 1j] * kC)]
        for _ in range(8):
            zx = [complex(round(rngS.uniform(-0.85, 0.85), 3), round(rngS.uniform(-0.85, 0.85), 3)) for _ in range(kC)]
            zw = [complex(round(rngS.uniform(-0.85, 0.85), 3), round(rngS.uniform(-0.85, 0.85), 3)) for _ in range(kC)]
            pairs.append((zx, zw))
        for pIdx, (zx, zw) in enumerate(pairs):
            s3CplxTasks.append((kC, pIdx, zx, zw, aSc, hInvAll[:kC], args.workRoot))

    totJobs = len(s1Tasks) + len(s2aTasks) + len(s2bTasks) + len(s3RealTasks) + len(s3CplxTasks)
    print(f"Launching {totJobs} 16 nm Spectre jobs on {args.workers} workers", flush=True)

    s1Rows, s2aRows, s2bRows, s3Rows = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for tk in s1Tasks:
            futs[ex.submit(runSuite1Point, tk)] = "s1"
        for tk in s2aTasks:
            futs[ex.submit(runSuite2RealMvm, tk)] = "s2a"
        for tk in s2bTasks:
            futs[ex.submit(runSuite2ComplexMvm, tk)] = "s2b"
        for tk in s3RealTasks:
            futs[ex.submit(runSuite3RealPt, tk)] = "s3"
        for tk in s3CplxTasks:
            futs[ex.submit(runSuite3CplxPt, tk)] = "s3"

        done = 0
        for fut in as_completed(futs):
            kind = futs[fut]
            res = fut.result()
            if kind == "s1":
                s1Rows.append(res)
            elif kind == "s2a":
                s2aRows.extend(res)
            elif kind == "s2b":
                s2bRows.extend(res)
            else:
                s3Rows.append(res)
            done += 1
            if done % 25 == 0 or done == totJobs:
                print(f"  [{done}/{totJobs}] done | {time.time() - t0:.1f}s", flush=True)

    s1Rows.sort(key=lambda r: (r["x_int"], r["w_int"]))
    s2aRows.sort(key=lambda r: (r["trial_id"], r["row_idx"]))
    s2bRows.sort(key=lambda r: (r["trial_id"], r["row_idx"]))
    s3Rows.sort(key=lambda r: (r["kind"], r["k_tones"], r["pt_idx"]))

    # Analyze Suite 1
    trues1 = [float(r["true_prod_int"]) for r in s1Rows]
    meas1 = [r["if_cos_GHz"] for r in s1Rows]
    slope1, r21, rmse1, maxe1, _, preds1 = r2LinearOrigin(trues1, meas1)
    exactCnt = 0
    signOk, signTot = 0, 0
    zeroErrs = []
    for r, p in zip(s1Rows, preds1):
        r["meas_prod_int"] = round(p, 4)
        r["err_LSB"] = round(p - r["true_prod_int"], 4)
        if int(round(p)) == r["true_prod_int"]:
            exactCnt += 1
        if r["true_prod_int"] != 0:
            signTot += 1
            if (p > 0 and r["true_prod_int"] > 0) or (p < 0 and r["true_prod_int"] < 0):
                signOk += 1
        else:
            zeroErrs.append(abs(p))
    zeroRejDb = 20.0 * math.log10(16.0 / max(max(zeroErrs), 1e-9))
    enob1 = math.log2(32.0 / max(rmse1 * math.sqrt(12.0), 1e-9))
    pS1 = sum(r["p_avg_uW"] for r in s1Rows) / len(s1Rows)

    writeCsv(
        os.path.join(args.outDir, "suite1_4quad_mult.csv"),
        ["x_int", "w_int", "true_prod_int", "x_V", "w_V", "f_dc_GHz", "if_cos_GHz", "if_sin_GHz", "if_mag_GHz", "fm_r2", "p_avg_uW", "meas_prod_int", "err_LSB"],
        s1Rows,
    )

    # Analyze Suite 2A
    t2a = [r["true_y_V2"] for r in s2aRows]
    m2a = [r["if_cos_GHz"] for r in s2aRows]
    slope2a, r22a, rmse2a, maxe2a, fs2a, preds2a = r2LinearOrigin(t2a, m2a)
    for r, p in zip(s2aRows, preds2a):
        r["meas_y_V2"] = round(p, 8)
        r["err_pct_FS"] = round((p - r["true_y_V2"]) / fs2a * 100.0, 3)
    p2aTile = sum(r["p_tile_uW"] for r in s2aRows) / len(s2aRows)
    row0Xtalk = abs(s2aRows[0]["meas_y_V2"])
    row1Orth = abs(s2aRows[1]["meas_y_V2"])
    xtalkDb2a = 20.0 * math.log10(fs2a / max(row0Xtalk, 1e-12))

    writeCsv(
        os.path.join(args.outDir, "suite2a_mvm_4x8_real.csv"),
        ["trial_id", "label", "row_idx", "true_y_V2", "true_y_norm", "f_dc_GHz", "if_cos_GHz", "if_sin_GHz", "fm_r2", "p_tile_uW", "e_per_mac_fJ", "meas_y_V2", "err_pct_FS"],
        s2aRows,
    )

    # Analyze Suite 2B
    t2bRe = [r["true_re_V2"] for r in s2bRows]
    m2bRe = [r["meas_re_GHz"] for r in s2bRows]
    t2bIm = [r["true_im_V2"] for r in s2bRows]
    m2bIm = [r["meas_im_GHz"] for r in s2bRows]
    zTr = [complex(a, b) for a, b in zip(t2bRe, t2bIm)]
    zMs = [complex(a, b) for a, b in zip(m2bRe, m2bIm)]
    numC = sum(zt.conjugate() * zm for zt, zm in zip(zTr, zMs))
    denC = sum(abs(zt) ** 2 for zt in zTr)
    gCplx = numC / denC if denC > 1e-24 else 1.0 + 0j
    preds2bRe, preds2bIm = [], []
    for r, zm in zip(s2bRows, zMs):
        zp = zm / gCplx
        preds2bRe.append(zp.real)
        preds2bIm.append(zp.imag)
        r["meas_re_V2"] = round(zp.real, 8)
        r["meas_im_V2"] = round(zp.imag, 8)

    def r2Direct(ts, ps):
        mt = sum(ts) / len(ts)
        st = sum((x - mt) ** 2 for x in ts)
        sr = sum((x - y) ** 2 for x, y in zip(ts, ps))
        return (1.0 - sr / st) if st > 1e-24 else 0.0, math.sqrt(sr / len(ts))

    r22bRe, rmse2bRe = r2Direct(t2bRe, preds2bRe)
    r22bIm, rmse2bIm = r2Direct(t2bIm, preds2bIm)
    fs2b = max(abs(z) for z in zTr)
    xtalk2b = abs(complex(s2bRows[0]["meas_re_V2"], s2bRows[0]["meas_im_V2"]))
    xtalkDb2b = 20.0 * math.log10(fs2b / max(xtalk2b, 1e-12))
    p2bTile = sum(r["p_tile_uW"] for r in s2bRows) / len(s2bRows)

    writeCsv(
        os.path.join(args.outDir, "suite2b_mvm_4x4_complex.csv"),
        ["trial_id", "label", "row_idx", "true_re_V2", "true_im_V2", "meas_re_GHz", "meas_im_GHz", "fm_r2", "p_tile_uW", "e_per_mac_fJ", "meas_re_V2", "meas_im_V2"],
        s2bRows,
    )

    # Analyze Suite 3
    writeCsv(
        os.path.join(args.outDir, "suite3_k_scaling_raw.csv"),
        ["kind", "k_tones", "n_real_macs", "pt_idx", "a_sc_V", "true_re_V2", "true_im_V2", "meas_re_GHz", "meas_im_GHz", "fm_r2", "p_avg_uW"],
        s3Rows,
    )
    scalingSummary = []
    for kind, ks in (("real", (1, 2, 4, 8, 10, 12)), ("complex", (1, 2, 4, 6, 8))):
        for kVal in ks:
            sub = [r for r in s3Rows if r["kind"] == kind and r["k_tones"] == kVal]
            nMac = sub[0]["n_real_macs"]
            pMean = sum(r["p_avg_uW"] for r in sub) / len(sub)
            eMacFj = pMean * (tWinS * 1e9) / nMac
            tPerMac = 13.0 / nMac
            if kind == "real":
                ts = [r["true_re_V2"] for r in sub]
                ms = [r["meas_re_GHz"] for r in sub]
                _, r2v, rmseV, _, fsV, _ = r2LinearOrigin(ts, ms)
                nrmsePct = (rmseV / fsV * 100.0) if fsV > 0 else 0.0
                r2Im = None
            else:
                zT = [complex(r["true_re_V2"], r["true_im_V2"]) for r in sub]
                zM = [complex(r["meas_re_GHz"], r["meas_im_GHz"]) for r in sub]
                gc = sum(a.conjugate() * b for a, b in zip(zT, zM)) / max(sum(abs(a) ** 2 for a in zT), 1e-24)
                zP = [b / gc for b in zM]
                r2Re, rmseRe = r2Direct([a.real for a in zT], [a.real for a in zP])
                r2Im, rmseIm = r2Direct([a.imag for a in zT], [a.imag for a in zP])
                r2v = r2Re
                fsV = max(abs(a) for a in zT)
                nrmsePct = math.sqrt(0.5 * (rmseRe ** 2 + rmseIm ** 2)) / fsV * 100.0
            scalingSummary.append({
                "kind": kind,
                "k_tones": kVal,
                "n_real_macs": nMac,
                "max_f_bl_GHz": round(mod6LatticeGhz[kVal - 1] + fIfGhz, 2),
                "t_per_mac": round(tPerMac, 3),
                "p_avg_uW": round(pMean, 3),
                "e_per_mac_fJ": round(eMacFj, 3),
                "r2_re": round(r2v, 6),
                "r2_im": round(r2Im, 6) if r2Im is not None else None,
                "nrmse_pct_FS": round(nrmsePct, 3),
            })

    summary = {
        "pdk": "TSMC 16nm FinFET TTMacro_MOS_MOSCAP (27C, Vdd=0.90V, Vstim0=Vbl0=0.60V, Vwl=1.25V, Vbias=0.50V, Twin=10ns)",
        "elapsed_s": round(time.time() - t0, 1),
        "suite1_4quad_mult": {
            "n_pts": len(s1Rows),
            "grid": "x_int, w_int in [-4..+4], prod in [-16..+16], step=10mV",
            "slope_GHz_per_int_prod": round(slope1, 6),
            "r2": round(r21, 6),
            "rmse_LSB": round(rmse1, 4),
            "max_err_LSB": round(maxe1, 4),
            "rmse_pct_FS": round(rmse1 / 16.0 * 100.0, 3),
            "exact_int_round": f"{exactCnt}/{len(s1Rows)}",
            "sign_accuracy": f"{signOk}/{signTot}",
            "zero_operand_rej_dB": round(zeroRejDb, 2),
            "enob_bits": round(enob1, 2),
            "mean_p_uW": round(pS1, 3),
        },
        "suite2a_mvm_4x8_real": {
            "tile": "4 cells (52T+4C), shared 100-ohm stim_bus, 32 parallel real MACs",
            "n_outputs": len(s2aRows),
            "t_per_mac": round(52.0 / 32.0, 3),
            "slope_GHz_per_V2": round(slope2a, 2),
            "r2": round(r22a, 6),
            "rmse_pct_FS": round(rmse2a / fs2a * 100.0, 3),
            "max_err_pct_FS": round(maxe2a / fs2a * 100.0, 3),
            "row0_zero_crosstalk_rej_dB": round(xtalkDb2a, 2),
            "row1_orth_err_pct_FS": round(row1Orth / fs2a * 100.0, 3),
            "mean_tile_p_uW": round(p2aTile, 3),
            "core_e_per_mac_fJ": round(p2aTile * 10.0 / 32.0, 3),
        },
        "suite2b_mvm_4x4_complex": {
            "tile": "4 cells (52T+4C), shared 100-ohm stim_bus, 64 parallel real MACs",
            "n_complex_outputs": len(s2bRows),
            "t_per_mac": round(52.0 / 64.0, 4),
            "gain_GHz_per_V2": round(abs(gCplx), 2),
            "phase_cal_deg": round(math.degrees(cmath.phase(gCplx)), 2),
            "r2_re": round(r22bRe, 6),
            "r2_im": round(r22bIm, 6),
            "nrmse_re_pct_FS": round(rmse2bRe / fs2b * 100.0, 3),
            "nrmse_im_pct_FS": round(rmse2bIm / fs2b * 100.0, 3),
            "row0_zero_crosstalk_rej_dB": round(xtalkDb2b, 2),
            "mean_tile_p_uW": round(p2bTile, 3),
            "core_e_per_mac_fJ": round(p2bTile * 10.0 / 64.0, 3),
        },
        "suite3_k_scaling": scalingSummary,
    }
    with open(os.path.join(args.outDir, "domain4_compute_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    shutil.rmtree(args.workRoot, ignore_errors=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
