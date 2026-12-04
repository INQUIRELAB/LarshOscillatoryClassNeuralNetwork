#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Multi-process sharded Spectre runner for Gauntlet Stage G2:
Simultaneous live inference and online training (0.5 ps to 1.0 ps strobe, reltol=1e-4).

  - G2a (Algorithm 2 -- FDM-MGD):
      Two-layer 52T FinFET Larsh network (XH0, XH1 -> passive RC synapses -> XO0, XO1)
      running continuous live baseband inference (f_live = 0.40 GHz) while perturbing all 4
      eDRAM weights simultaneously at 4 collision-free primes [0.7, 1.3, 1.9, 2.9 GHz]
      with H_cap pre-equalization.
      (1) Exact gradient benchmark: compares single-pass FDM-MGD gradients g_hat[0..3]
          against Spectre central finite differences (L(w+h)-L(w-h))/(2h) across 4
          weight states (16 gradient components total) plus perturbation-OFF distortion check.
      (2) Closed-loop online training: 15 sequential closed-loop Spectre training epochs
          updating w[0..3] strictly from single-pass FDM-MGD gradients during live inference.

  - G2b (Algorithm 1 -- DuplexProp):
      Two-layer 3 -> 2 (65T) FinFET Larsh network solving nonlinear 2D XOR across all 4
      input patterns (0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0.
      In each 10 ns pass:
        - Forward pass propagates in FM (stim -> f_inst, with live 1.1 GHz FM probe).
        - Backward DFA error propagates simultaneously in AM on hidden vbias (1.9 GHz,
          inside the Stage G1c linear ratio window a_am/a_fm >= 2.8).
      Both hidden forward activations (FM) and backward DFA errors (AM env_pp) are parsed
      from the same hidden output wire in one pass across 15 closed-loop Spectre epochs,
      with AM=0 negative controls verifying < 3% forward FM distortion.

  - G2c (Algorithm 3 -- Batched Stacked-Tail-3F Outer Product):
      One 13T cell (driving an FO=1 downstream load) executing B = 4 simultaneous
      signed pre*post sample pairs (e^(b), L^(b)) on the Mod-6 IMD2+IMD3-free
      Golomb grid [0.8, 2.0, 3.8, 6.2 GHz] (f_IF = 0.30 GHz, active H_mix pre-equalized)
      across 4 scalar reward levels R on vbias (0.40, 0.44, 0.48, 0.52 V) = 64 runs.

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
"""

vWl = 1.25
tRefS = 3.5e-9

# Collision-free perturbation tones (GHz) avoiding 1st/2nd-order and +/-0.4, +/-0.8 GHz sidebands,
# placed below the M11+C0 5.81 GHz pole so H_cap remains flat across weight updates.
g2aLiveGhz = 0.40
g2aPertGhz = [0.7, 1.3, 1.9, 2.9]  # w0, w1 (Layer 1) | w2, w3 (Layer 2)
g2aEpsV = 0.010

# Mod-6 Golomb IMD2+IMD3-free carrier grid (GHz) for G2c
mod6K4Ghz = [0.8, 2.0, 3.8, 6.2]
fIfGhz = 0.30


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


def fitMultiFreq(tPts, yPts, freqsHz: list[float], tRef: float = tRefS):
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


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.04, hystFrac: float = 0.25):
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], [])
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], ([], [])
    hyst = max(0.025, hystFrac * (vMaxAll - vMinAll))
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


def calibrateHcapFreqs(freqsGhz: list[float], workRoot: str):
    """Measure M11+C0 complex RC transfer H_cap(f) at arbitrary bitline frequencies."""
    sd = os.path.join(workRoot, "cal_hcap")
    termsBl = [(fb, 0.012, 0.0) for fb in freqsGhz]
    lines = [
        "// G2 H_cap(f) Calibration",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_ST0  (stim 0)  vsource type=pulse val0=0 val1=0.60 delay=2.5n rise=10p fall=10p width=20n period=100n",
        "V_BL0  (bl_0 0)  vsource dc=0.60 type=dc",
    ] + buildToneChain("BL", "bl_0", "bl", termsBl) + [
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save bl cap0",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    invList = []
    fHz = [f * 1e9 for f in freqsGhz]
    for sig in iterNutasciiBlocks(rawPath):
        tu, vBl = resampleUniform(sig["time"], sig["bl"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, vCp = resampleUniform(sig["time"], sig["cap0"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, cBl, sBl, _, _ = fitMultiFreq(tu, vBl, fHz)
        _, _, cCp, sCp, _, _ = fitMultiFreq(tu, vCp, fHz)
        for i in range(len(freqsGhz)):
            hC = complex(cCp[i], -sCp[i]) / complex(cBl[i], -sBl[i])
            invList.append((1.0 / max(abs(hC), 0.1), -cmath.phase(hC)))
    shutil.rmtree(sd, ignore_errors=True)
    return invList


def _probeHmixSingle(args):
    idx, fSt, workRoot = args
    fBl = fSt + fIfGhz
    sd = os.path.join(workRoot, f"cal_hmix_{idx}")
    lines = [
        f"// G2c Active H_mix Probe | f_st={fSt}G",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_ST0  (st_0 0)  vsource type=pulse val0=0 val1=0.60 delay=2.5n rise=10p fall=10p width=20n period=100n",
        "V_BL0  (bl_0 0)  vsource dc=0.60 type=dc",
    ] + buildToneChain("ST", "st_0", "stim", [(fSt, 0.018, 0.0)]) + buildToneChain("BL", "bl_0", "bl", [(fBl, 0.018, 0.0)]) + [
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "X1 (vdd_r 0 vout bl_l wl vbias vout1 cap1 vgnd1 n1_1) larsh_cell",
        "V_BLL (bl_l 0) vsource dc=0.90 type=dc",
        "ic vout=0 vout1=0 cap0=0 vgnd0=0 n1_0=0 cap1=0 vgnd1=0 n1_1=0",
        "save vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = None
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        _, amps, cosC, sinC, _, _ = fitMultiFreq(tFr, fInst, [fIfGhz * 1e9, fSt * 1e9, fBl * 1e9])
        out = (idx, amps[0], math.atan2(sinC[0], cosC[0]))
    shutil.rmtree(sd, ignore_errors=True)
    return out


def calibrateHmixK4(workRoot: str, workers: int = 4):
    tasks = [(i, fSt, workRoot) for i, fSt in enumerate(mod6K4Ghz)]
    res = []
    with ProcessPoolExecutor(max_workers=min(workers, 4)) as ex:
        for r in ex.map(_probeHmixSingle, tasks):
            res.append(r)
    res.sort(key=lambda x: x[0])
    mRef = res[0][1] / 0.977 if res[0][1] > 1e-6 else 1.0
    return [(mRef / max(r[1], 1e-6), r[2]) for r in res]


# G2a teacher and initial weight vectors (V) for the 2-layer 52T network
# Layer 1: XH0 (w0), XH1 (w1), vbias_L1 = 0.45 V -> passive RC summing synapses (24k/48k/60k, 2.5 fF)
# Layer 2: XO0 (w2), XO1 (w3), vbias_L2 = 0.50 V
wStarG2a = [0.64, 0.52, 0.54, 0.66]
wInitG2a = [0.50, 0.66, 0.66, 0.50]

g2aGradFields = [
    "ckpt_id", "w0", "w1", "w2", "w3", "weight_idx", "layer", "pert_freq_GHz",
    "fd_grad_GHz2_per_V", "mgd_grad_cos", "mgd_grad_mag_signed", "mgd_phase_deg",
    "loss_clean", "loss_mgd", "live_inf_nrmse_pct", "p_52T_uW",
]

g2aTrainFields = [
    "epoch", "w0", "w1", "w2", "w3", "loss_mgd", "loss_norm",
    "g0_hat", "g1_hat", "g2_hat", "g3_hat", "w_rmse_V",
    "y0_dc_GHz", "y1_dc_GHz", "live_inf_nrmse_pct", "p_52T_uW",
]


def _simG2aNetwork(args):
    """Run one 10 ns Spectre pass of the 2-layer 52T network and return outputs on a 25 ps grid."""
    tag, weights, epsVec, hInv4, workRoot = args
    sd = os.path.join(workRoot, tag)

    blLines = []
    for k in range(4):
        blLines.append(f"V_BL{k}_DC (bl{k}_0 0) vsource dc={weights[k]:.6f} type=dc")
        if abs(epsVec[k]) > 1e-7:
            invM, leadR = hInv4[k]
            ampEq = epsVec[k] * invM
            terms = [(g2aPertGhz[k], ampEq * math.cos(leadR), -ampEq * math.sin(leadR))]
            blLines.extend(buildToneChain(f"BL{k}", f"bl{k}_0", f"bl{k}", terms))
        else:
            blLines.append(f"V_BL{k}_Z (bl{k} bl{k}_0) vsource dc=0 type=dc")

    lines = [
        f"// G2a 2-Layer 52T FDM-MGD | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_r 0) vsource dc=0.90 type=dc",
        f"V_WL    (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_VB_L1 (vb_l1 0) vsource dc=0.45 type=dc",
        "V_VB_L2 (vb_l2 0) vsource dc=0.50 type=dc",
        "V_ST0_DC (sh0_0 0) vsource type=pulse val0=0 val1=0.62 delay=2.5n rise=10p fall=10p width=20n period=100n",
        "V_ST1_DC (sh1_0 0) vsource type=pulse val0=0 val1=0.62 delay=2.5n rise=10p fall=10p width=20n period=100n",
    ] + buildToneChain("SH0", "sh0_0", "stim_h0", [(g2aLiveGhz, 0.045, 0.0)]) + buildToneChain("SH1", "sh1_0", "stim_h1", [(g2aLiveGhz, 0.0, 0.045)]) + blLines + [
        "XH0 (vdd_r 0 stim_h0 bl0 wl vb_l1 out_h0 cap_h0 vg_h0 n1_h0) larsh_cell",
        "XH1 (vdd_r 0 stim_h1 bl1 wl vb_l1 out_h1 cap_h1 vg_h1 n1_h1) larsh_cell",
        "V_SREF (v_sref 0) vsource dc=0.52 type=dc",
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
        "ic out_h0=0 out_h1=0 out_o0=0 out_o1=0 syn0=0.55 syn1=0.55 cap_h0=0 cap_h1=0 cap_o0=0 cap_o1=0",
        "save out_o0 out_o1 syn0 syn1 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, v0 = resampleUniform(sig["time"], sig["out_o0"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, v1 = resampleUniform(sig["time"], sig["out_o1"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, _, _, (tf0, fi0) = extractCyclesStrict(tu, v0, minSwing=0.04)
        _, _, _, (tf1, fi1) = extractCyclesStrict(tu, v1, minSwing=0.04)
        # Uniform 25 ps grid (40 GHz Fs, 400 pts over 10.0 ns -> orthogonal for 0.1 GHz multiples)
        tg, y0 = resampleUniform(tf0, fi0, 4.0e-9, 13.975e-9, 25.0e-12)
        _, y1 = resampleUniform(tf1, fi1, 4.0e-9, 13.975e-9, 25.0e-12)
        syn0Dc = sum(sig["syn0"]) / max(len(sig["syn0"]), 1)
        syn1Dc = sum(sig["syn1"]) / max(len(sig["syn1"]), 1)
        out = {
            "t_grid": tg,
            "y0": y0,
            "y1": y1,
            "p_uw": pUw,
            "syn0_dc": syn0Dc,
            "syn1_dc": syn1Dc,
        }
    shutil.rmtree(sd, ignore_errors=True)
    return out


def _evalG2aLossAndMgd(simOut: dict, tgtY0: list[float], tgtY1: list[float], epsV: float, synPhaseRad: list[float]):
    """Compute live loss L(t), time-averaged loss, 0.40 GHz baseband trajectory, and 4-element FDM-MGD gradient."""
    tg = simOut["t_grid"]
    y0, y1 = simOut["y0"], simOut["y1"]
    n = len(tg)
    lT = [0.5 * ((y0[i] - tgtY0[i]) ** 2 + (y1[i] - tgtY1[i]) ** 2) for i in range(n)]
    lMean = sum(lT) / n

    dc0, _, c0, s0, _, _ = fitMultiFreq(tg, y0, [g2aLiveGhz * 1e9])
    dc1, _, c1, s1, _, _ = fitMultiFreq(tg, y1, [g2aLiveGhz * 1e9])

    # Include 0.40 and 0.80 GHz alongside g2aPertGhz in joint LS fit to avoid spectral leakage
    fitF = [f * 1e9 for f in g2aPertGhz] + [g2aLiveGhz * 1e9, 2.0 * g2aLiveGhz * 1e9]
    _, _, lc, ls, _, _ = fitMultiFreq(tg, lT, fitF)

    # Project onto calibrated synapse phase lag: cos(w_k*t - phi_k) = cos(phi)*cos + sin(phi)*sin
    gCos = []
    gAligned = []
    gPhases = []
    for k in range(4):
        gc = lc[k] / epsV
        phi = synPhaseRad[k]
        ga = (lc[k] * math.cos(phi) + ls[k] * math.sin(phi)) / epsV
        gCos.append(gc)
        gAligned.append(ga)
        gPhases.append(math.degrees(math.atan2(ls[k], lc[k])))

    return {
        "l_t": lT,
        "l_mean": lMean,
        "y0_live": (dc0, c0[0], s0[0]),
        "y1_live": (dc1, c1[0], s1[0]),
        "g_cos": gCos,
        "g_aligned": gAligned,
        "g_phases": gPhases,
    }


def _liveInfNrmsePct(cleanRes: dict, mgdRes: dict):
    """Compare live baseband (DC + 0.40 GHz) output waveform analytically over one cycle (pert ON vs OFF)."""
    err2, ref2 = 0.0, 0.0
    for key in ("y0_live", "y1_live"):
        d0, c0, s0 = cleanRes[key]
        d1, c1, s1 = mgdRes[key]
        err2 += (d1 - d0) ** 2 + 0.5 * ((c1 - c0) ** 2 + (s1 - s0) ** 2)
        ref2 += d0 ** 2 + 0.5 * (c0 ** 2 + s0 ** 2)
    return 100.0 * math.sqrt(err2 / max(ref2, 1e-12))


def runG2a(outDir: str, workRoot: str, workers: int, wfDir: str | None = None):
    t0 = time.time()
    tmp = os.path.join(workRoot, "g2a")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    print("G2a: Calibrating H_cap(f) and teacher target on 2-layer 52T network", flush=True)
    hInv4 = calibrateHcapFreqs(g2aPertGhz, tmp)
    tgtOut = _simG2aNetwork(("teacher_target", wStarG2a, [0.0] * 4, hInv4, tmp))
    tgtY0, tgtY1 = tgtOut["y0"], tgtOut["y1"]
    print(
        f"  Teacher syn0={tgtOut['syn0_dc']:.3f}V syn1={tgtOut['syn1_dc']:.3f}V | "
        f"y0_mean={sum(tgtY0)/len(tgtY0):.2f}G y1_mean={sum(tgtY1)/len(tgtY1):.2f}G",
        flush=True,
    )

    # Calibrate passive RC synapse phase lag for Layer 1 weights (target-independent probe)
    pCal = _simG2aNetwork(("syn_phase_cal", [0.60, 0.60, 0.60, 0.60], [g2aEpsV] * 4, hInv4, tmp))
    fitF = [f * 1e9 for f in g2aPertGhz] + [g2aLiveGhz * 1e9]
    _, _, cY0, sY0, _, _ = fitMultiFreq(pCal["t_grid"], pCal["y0"], fitF)
    _, _, cY1, sY1, _, _ = fitMultiFreq(pCal["t_grid"], pCal["y1"], fitF)
    synPhaseRad = [
        math.atan2(sY0[0], cY0[0]),
        math.atan2(sY1[1], cY1[1]),
        0.0,
        0.0,
    ]
    for k in range(2):
        if math.cos(synPhaseRad[k]) < 0:
            synPhaseRad[k] += math.pi
    print(
        f"  Calibrated L1->L2 synapse phase lag: w0({g2aPertGhz[0]:.1f}G)={math.degrees(synPhaseRad[0]):+.1f}d, "
        f"w1({g2aPertGhz[1]:.1f}G)={math.degrees(synPhaseRad[1]):+.1f}d",
        flush=True,
    )

    ckpts = [
        ("ck0_init", [0.50, 0.66, 0.66, 0.50]),
        ("ck1_midA", [0.56, 0.62, 0.62, 0.56]),
        ("ck2_midB", [0.62, 0.56, 0.52, 0.62]),
        ("ck3_flip", [0.68, 0.48, 0.64, 0.52]),
    ]
    hFd = 0.010
    jobs = []
    for cid, wv in ckpts:
        jobs.append((f"{cid}_clean", wv[:], [0.0] * 4, hInv4, tmp))
        jobs.append((f"{cid}_mgd", wv[:], [g2aEpsV] * 4, hInv4, tmp))
        for k in range(4):
            wp = wv[:]
            wp[k] += hFd
            wm = wv[:]
            wm[k] -= hFd
            jobs.append((f"{cid}_fdp{k}", wp, [0.0] * 4, hInv4, tmp))
            jobs.append((f"{cid}_fdm{k}", wm, [0.0] * 4, hInv4, tmp))

    print(f"G2a Part 1: Running {len(jobs)} parallel FD vs FDM-MGD jobs on {workers} workers", flush=True)
    simMap = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_simG2aNetwork, jb): jb[0] for jb in jobs}
        for fut in as_completed(futs):
            simMap[futs[fut]] = fut.result()

    gradRows = []
    for cid, wv in ckpts:
        rCl = _evalG2aLossAndMgd(simMap[f"{cid}_clean"], tgtY0, tgtY1, g2aEpsV, synPhaseRad)
        rMg = _evalG2aLossAndMgd(simMap[f"{cid}_mgd"], tgtY0, tgtY1, g2aEpsV, synPhaseRad)
        nrmse = _liveInfNrmsePct(rCl, rMg)
        pUw = simMap[f"{cid}_mgd"]["p_uw"]
        for k in range(4):
            lp = _evalG2aLossAndMgd(simMap[f"{cid}_fdp{k}"], tgtY0, tgtY1, g2aEpsV, synPhaseRad)["l_mean"]
            lm = _evalG2aLossAndMgd(simMap[f"{cid}_fdm{k}"], tgtY0, tgtY1, g2aEpsV, synPhaseRad)["l_mean"]
            fdG = (lp - lm) / (2.0 * hFd)
            gradRows.append({
                "ckpt_id": cid,
                "w0": wv[0], "w1": wv[1], "w2": wv[2], "w3": wv[3],
                "weight_idx": k,
                "layer": 1 if k < 2 else 2,
                "pert_freq_GHz": g2aPertGhz[k],
                "fd_grad_GHz2_per_V": round(fdG, 4),
                "mgd_grad_cos": round(rMg["g_cos"][k], 4),
                "mgd_grad_mag_signed": round(rMg["g_aligned"][k], 4),
                "mgd_phase_deg": round(rMg["g_phases"][k], 2),
                "loss_clean": round(rCl["l_mean"], 4),
                "loss_mgd": round(rMg["l_mean"], 4),
                "live_inf_nrmse_pct": round(nrmse, 4),
                "p_52T_uW": round(pUw, 2),
            })

    print("G2a Part 2: 15 closed-loop live-inference + FDM-MGD training epochs", flush=True)
    wCur = wInitG2a[:]
    # Adam-normalized step handles sensitivity imbalance between L1 (~0.15x) and L2 gradients
    mVec = [0.0] * 4
    vVec = [0.0] * 4
    beta1, beta2, epsAdam = 0.65, 0.90, 1e-6
    lrBase = 0.032
    trainRows = []
    l0Init = None

    for ep in range(16):
        outEp = _simG2aNetwork((f"train_ep{ep:02d}", wCur, [g2aEpsV] * 4, hInv4, tmp))
        evEp = _evalG2aLossAndMgd(outEp, tgtY0, tgtY1, g2aEpsV, synPhaseRad)
        if ep in (0, 15):
            outCl = _simG2aNetwork((f"train_cl{ep:02d}", wCur, [0.0] * 4, hInv4, tmp))
            evCl = _evalG2aLossAndMgd(outCl, tgtY0, tgtY1, g2aEpsV, synPhaseRad)
            nrmseEp = _liveInfNrmsePct(evCl, evEp)
            if wfDir:
                saveTraceCsv(
                    os.path.join(wfDir, f"wf_g2a_ep{ep:02d}.csv"),
                    {
                        "t_s": outEp["t_grid"],
                        "y0_mgd": outEp["y0"],
                        "y0_clean": outCl["y0"],
                        "y0_tgt": tgtY0,
                        "y1_mgd": outEp["y1"],
                        "y1_clean": outCl["y1"],
                        "y1_tgt": tgtY1,
                    },
                )
        else:
            nrmseEp = 0.0

        if l0Init is None:
            l0Init = max(evEp["l_mean"], 1e-9)
        wRmse = math.sqrt(sum((wCur[k] - wStarG2a[k]) ** 2 for k in range(4)) / 4.0)
        gHat = evEp["g_aligned"]
        trainRows.append({
            "epoch": ep,
            "w0": round(wCur[0], 5), "w1": round(wCur[1], 5),
            "w2": round(wCur[2], 5), "w3": round(wCur[3], 5),
            "loss_mgd": round(evEp["l_mean"], 5),
            "loss_norm": round(evEp["l_mean"] / l0Init, 5),
            "g0_hat": round(gHat[0], 3), "g1_hat": round(gHat[1], 3),
            "g2_hat": round(gHat[2], 3), "g3_hat": round(gHat[3], 3),
            "w_rmse_V": round(wRmse, 5),
            "y0_dc_GHz": round(evEp["y0_live"][0], 3),
            "y1_dc_GHz": round(evEp["y1_live"][0], 3),
            "live_inf_nrmse_pct": round(nrmseEp, 4),
            "p_52T_uW": round(outEp["p_uw"], 2),
        })
        if ep < 15:
            tStep = ep + 1
            lr = lrBase * (0.94 ** ep)
            for k in range(4):
                mVec[k] = beta1 * mVec[k] + (1.0 - beta1) * gHat[k]
                vVec[k] = beta2 * vVec[k] + (1.0 - beta2) * (gHat[k] ** 2)
                mHat = mVec[k] / (1.0 - beta1 ** tStep)
                vHat = vVec[k] / (1.0 - beta2 ** tStep)
                step = lr * mHat / (math.sqrt(vHat) + epsAdam)
                wCur[k] = max(0.43, min(0.82, wCur[k] - step))
            if ep % 5 == 0 or ep == 14:
                print(
                    f"  [G2a ep={ep:02d}] loss={evEp['l_mean']:.3f} ({100*(1-evEp['l_mean']/l0Init):+.1f}%) | "
                    f"w={[round(x, 3) for x in wCur]}",
                    flush=True,
                )

    writeCsv(os.path.join(outDir, "g2a_fdm_mgd_grad_check.csv"), g2aGradFields, gradRows)
    writeCsv(os.path.join(outDir, "g2a_fdm_mgd_training.csv"), g2aTrainFields, trainRows)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"G2a complete in {time.time() - t0:.1f}s", flush=True)
    return gradRows, trainRows


# G2b DuplexProp 3 -> 2 (65T) XOR patterns: (u0, u1, target, [stim_h0, stim_h1, stim_h2] V)
xorPatterns = [
    (0, 0, -1.0, [0.52, 0.52, 0.52]),
    (0, 1, +1.0, [0.52, 0.82, 0.67]),
    (1, 0, +1.0, [0.82, 0.52, 0.67]),
    (1, 1, -1.0, [0.82, 0.82, 0.82]),
]
# Fixed random DFA feedback projection vector B (signs aligned to concave XOR basis)
dfaBVec = [-0.85, -0.85, +1.25]

g2bTrainFields = [
    "epoch", "mse_loss", "loss_norm", "acc_pct", "n_correct",
    "y_00_GHz", "y_01_GHz", "y_10_GHz", "y_11_GHz",
    "wh0", "wh1", "wh2",
    "wp0", "wp1", "wp2", "wn0", "wn1", "wn2",
    "am_err_r2", "max_fm_bleed_pct", "p_65T_uW",
]

g2bCtrlFields = [
    "pattern", "u0", "u1", "target",
    "y_am_off_GHz", "y_am_on_GHz", "y_fm_bleed_pct",
    "h0_off_GHz", "h0_on_GHz", "h1_off_GHz", "h1_on_GHz", "h2_off_GHz", "h2_on_GHz",
    "max_h_bleed_pct", "am_inj_0_V", "am_rec_0_V", "am_inj_2_V", "am_rec_2_V",
]


def _simG2bPattern(args):
    tag, patIdx, wH, wPos, wNeg, wOutBias, amAmps, workRoot = args
    wOp, wOn = wOutBias
    u0, u1, _, stimDcs = xorPatterns[patIdx]
    sd = os.path.join(workRoot, tag)
    fFmProbe = 1.1
    fAmErr = 1.9

    # Clamp conductances so synaptic resistors stay in [18k, 300k] for inter-cell isolation
    rPos = [24.0 / max(wPos[i], 0.08) for i in range(3)]
    rNeg = [24.0 / max(wNeg[i], 0.08) for i in range(3)]

    lines = [
        f"// G2b DuplexProp 3->2 (65T) XOR | {tag} pat=({u0},{u1})",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_r 0) vsource dc=0.90 type=dc",
        f"V_WL    (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_VB_O  (vb_o 0)  vsource dc=0.50 type=dc",
        f"V_BLOP  (bl_op 0) vsource dc={wOp:.5f} type=dc",
        f"V_BLON  (bl_on 0) vsource dc={wOn:.5f} type=dc",
    ]
    for i in range(3):
        lines.append(f"V_BLH{i} (bl_h{i} 0) vsource dc={wH[i]:.5f} type=dc")
        lines.append(f"V_SH{i}_DC (sh{i}_0 0) vsource type=pulse val0=0 val1={stimDcs[i]:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n")
        lines.extend(buildToneChain(f"SH{i}", f"sh{i}_0", f"stim_h{i}", [(fFmProbe, 0.012, 0.0)]))
        # Bias centered at 0.44 V on the monotonic linear AM ramp [0.39, 0.49 V]
        lines.append(f"V_VBH{i}_DC (vbh{i}_0 0) vsource dc=0.44 type=dc")
        lines.extend(buildToneChain(f"VBH{i}", f"vbh{i}_0", f"vb_h{i}", [(fAmErr, amAmps[i], 0.0)]))
        lines.append(f"XH{i} (vdd_r 0 stim_h{i} bl_h{i} wl vb_h{i} out_h{i} cap_h{i} vg_h{i} n1_h{i}) larsh_cell")
        lines.append(f"RP_{i} (out_h{i} syn_p) resistor r={rPos[i]:.3f}k")
        lines.append(f"RN_{i} (out_h{i} syn_n) resistor r={rNeg[i]:.3f}k")

    lines.extend([
        "V_SREF (v_sref 0)   vsource dc=0.52 type=dc",
        "R_BP  (v_sref syn_p) resistor r=100k",
        "C_SP  (syn_p 0)      capacitor c=14.0f",
        "R_BN  (v_sref syn_n) resistor r=100k",
        "C_SN  (syn_n 0)      capacitor c=14.0f",
        "XOP (vdd_r 0 syn_p bl_op wl vb_o out_p cap_p vg_p n1_p) larsh_cell",
        "XON (vdd_r 0 syn_n bl_on wl vb_o out_n cap_n vg_n n1_n) larsh_cell",
        "ic out_h0=0 out_h1=0 out_h2=0 out_p=0 out_n=0 syn_p=0.55 syn_n=0.55",
        "save out_h0 out_h1 out_h2 out_p out_n V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    out = None
    for sig in iterNutasciiBlocks(rawPath):
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vp = resampleUniform(sig["time"], sig["out_p"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, vn = resampleUniform(sig["time"], sig["out_n"], 4.0e-9, 14.0e-9, 1.0e-12)
        _, _, _, (_, fp) = extractCyclesStrict(tu, vp, minSwing=0.04)
        _, _, _, (_, fn) = extractCyclesStrict(tu, vn, minSwing=0.04)
        fP = sum(fp) / max(len(fp), 1)
        fN = sum(fn) / max(len(fn), 1)
        hFm, hAmCos = [], []
        for i in range(3):
            _, vh = resampleUniform(sig["time"], sig[f"out_h{i}"], 4.0e-9, 14.0e-9, 1.0e-12)
            _, tPk, envPp, (_, fi) = extractCyclesStrict(tu, vh, minSwing=0.04)
            fDcH = sum(fi) / max(len(fi), 1)
            _, _, ec, _, _, _ = fitMultiFreq(tPk, envPp, [fAmErr * 1e9, fFmProbe * 1e9])
            hFm.append(fDcH)
            hAmCos.append(ec[0])
        out = {
            "pat_idx": patIdx,
            "f_p": fP,
            "f_n": fN,
            "y_diff": fP - fN,
            "h_fm": hFm,
            "h_am_cos": hAmCos,
            "am_inj": list(amAmps),
            "p_uw": pUw,
        }
    shutil.rmtree(sd, ignore_errors=True)
    return out


def _pearsonR2(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return (num / den) ** 2 if den > 1e-18 else 0.0


def runG2b(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    tmp = os.path.join(workRoot, "g2b")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    print("G2b: DuplexProp full-duplex AM/FM 3->2 (65T) XOR learning", flush=True)

    # Misclassified initial balanced weights (sum(wPos) = sum(wNeg) = 1.50, starts at 0/4 XOR)
    wH = [0.64, 0.64, 0.62]
    wPos = [0.65, 0.65, 0.20]
    wNeg = [0.35, 0.35, 0.80]
    wOutBias = [0.65, 0.65]  # XOP.bl, XON.bl eDRAM output bias weights (V)
    yTargetScale = 0.35  # +/- 0.35 GHz differential target

    # Carry previous-epoch error for simultaneous co-propagation without a separate backward pass
    prevErrs = [0.0, 0.0, 0.0, 0.0]
    trainRows = []
    ctrlRows = []
    l0Init = None

    for ep in range(16):
        amPerPat = []
        for p in range(4):
            eP = prevErrs[p]
            if ep == 0:
                eP = 1.0 if xorPatterns[p][2] < 0 else -1.0
            ampsP = [max(-0.045, min(0.045, 0.020 * dfaBVec[i] * eP)) for i in range(3)]
            amPerPat.append(ampsP)

        tasks = [(f"ep{ep:02d}_p{p}", p, wH[:], wPos[:], wNeg[:], wOutBias[:], amPerPat[p], tmp) for p in range(4)]
        runCtrl = ep in (0, 15)
        if runCtrl:
            for p in range(4):
                tasks.append((f"ep{ep:02d}_ctrl_p{p}", p, wH[:], wPos[:], wNeg[:], wOutBias[:], [0.0, 0.0, 0.0], tmp))

        resMap = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            futs = {ex.submit(_simG2bPattern, tk): tk[0] for tk in tasks}
            for fut in as_completed(futs):
                resMap[futs[fut]] = fut.result()

        patRes = [resMap[f"ep{ep:02d}_p{p}"] for p in range(4)]
        ys = [r["y_diff"] for r in patRes]
        errs = [ys[p] - yTargetScale * xorPatterns[p][2] for p in range(4)]
        mse = sum(e * e for e in errs) / 4.0
        nCorr = sum(1 for p in range(4) if (ys[p] * xorPatterns[p][2]) > 0.0)
        if l0Init is None:
            l0Init = max(mse, 1e-9)

        amInjAll, amRecAll = [], []
        for p in range(4):
            amInjAll.extend(patRes[p]["am_inj"])
            amRecAll.extend(patRes[p]["h_am_cos"])
        amR2 = _pearsonR2(amInjAll, amRecAll)

        maxBleedPct = 0.0
        if runCtrl:
            for p in range(4):
                rc = resMap[f"ep{ep:02d}_ctrl_p{p}"]
                ro = patRes[p]
                yBleed = 100.0 * abs(ro["y_diff"] - rc["y_diff"]) / max(0.5 * (rc["f_p"] + rc["f_n"]), 1.0)
                hBleeds = [100.0 * abs(ro["h_fm"][i] - rc["h_fm"][i]) / max(rc["h_fm"][i], 1.0) for i in range(3)]
                hbMax = max(hBleeds)
                maxBleedPct = max(maxBleedPct, yBleed, hbMax)
                if ep == 0:
                    ctrlRows.append({
                        "pattern": f"({xorPatterns[p][0]},{xorPatterns[p][1]})",
                        "u0": xorPatterns[p][0],
                        "u1": xorPatterns[p][1],
                        "target": xorPatterns[p][2],
                        "y_am_off_GHz": round(rc["y_diff"], 4),
                        "y_am_on_GHz": round(ro["y_diff"], 4),
                        "y_fm_bleed_pct": round(yBleed, 4),
                        "h0_off_GHz": round(rc["h_fm"][0], 3), "h0_on_GHz": round(ro["h_fm"][0], 3),
                        "h1_off_GHz": round(rc["h_fm"][1], 3), "h1_on_GHz": round(ro["h_fm"][1], 3),
                        "h2_off_GHz": round(rc["h_fm"][2], 3), "h2_on_GHz": round(ro["h_fm"][2], 3),
                        "max_h_bleed_pct": round(hbMax, 4),
                        "am_inj_0_V": round(ro["am_inj"][0], 5), "am_rec_0_V": round(ro["h_am_cos"][0], 5),
                        "am_inj_2_V": round(ro["am_inj"][2], 5), "am_rec_2_V": round(ro["h_am_cos"][2], 5),
                    })

        meanP = sum(r["p_uw"] for r in patRes) / 4.0
        trainRows.append({
            "epoch": ep,
            "mse_loss": round(mse, 5),
            "loss_norm": round(mse / l0Init, 5),
            "acc_pct": round(100.0 * nCorr / 4.0, 1),
            "n_correct": nCorr,
            "y_00_GHz": round(ys[0], 4), "y_01_GHz": round(ys[1], 4),
            "y_10_GHz": round(ys[2], 4), "y_11_GHz": round(ys[3], 4),
            "wh0": round(wH[0], 4), "wh1": round(wH[1], 4), "wh2": round(wH[2], 4),
            "wp0": round(wPos[0], 4), "wp1": round(wPos[1], 4), "wp2": round(wPos[2], 4),
            "wn0": round(wNeg[0], 4), "wn1": round(wNeg[1], 4), "wn2": round(wNeg[2], 4),
            "am_err_r2": round(amR2, 5),
            "max_fm_bleed_pct": round(maxBleedPct, 4),
            "p_65T_uW": round(meanP, 2),
        })

        if ep % 5 == 0 or ep == 15:
            print(
                f"  [G2b ep={ep:02d}] mse={mse:.4f} ({100*(1-mse/l0Init):+.1f}%) | acc={nCorr}/4 | "
                f"y={[round(v, 2) for v in ys]} | am_R2={amR2:.4f}",
                flush=True,
            )

        if ep < 15:
            hMat = [patRes[p]["h_fm"] for p in range(4)]
            hMeans = [sum(hMat[p][i] for p in range(4)) / 4.0 for i in range(3)]
            meanErr = sum(errs) / 4.0
            errsC = [e - meanErr for e in errs]
            lrOut = 1.40
            lrBias = 0.0022
            lrHid = 0.06

            # Output eDRAM bias centering around 0.00 GHz decision boundary
            bStep = max(-0.012, min(0.012, lrBias * meanErr))
            wOutBias[0] = max(0.55, min(0.75, wOutBias[0] - bStep))
            wOutBias[1] = max(0.55, min(0.75, wOutBias[1] + bStep))

            for i in range(3):
                gOutI = sum(errsC[p] * (hMat[p][i] - hMeans[i]) / 12.0 for p in range(4)) / 4.0
                dStep = max(-0.22, min(0.22, lrOut * gOutI))
                wPos[i] = max(0.08, min(1.35, wPos[i] - dStep))
                wNeg[i] = max(0.08, min(1.35, wNeg[i] + dStep))

                # Hidden eDRAM update driven by AM-demodulated DFA error
                if ep >= 1:
                    gHidI = sum(patRes[p]["h_am_cos"][i] * (xorPatterns[p][3][i] - 0.67) for p in range(4)) / 4.0
                    wH[i] = max(0.54, min(0.78, wH[i] - lrHid * gHidI))

            # Maintain constant total synaptic conductance sum(wPos) = sum(wNeg) = 1.50
            sp, sn = sum(wPos), sum(wNeg)
            wPos = [max(0.08, 1.50 * w / sp) for w in wPos]
            wNeg = [max(0.08, 1.50 * w / sn) for w in wNeg]

            prevErrs = errs[:]

    writeCsv(os.path.join(outDir, "g2b_duplexprop_training.csv"), g2bTrainFields, trainRows)
    writeCsv(os.path.join(outDir, "g2b_duplexprop_am_ctrl.csv"), g2bCtrlFields, ctrlRows)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"G2b complete in {time.time() - t0:.1f}s", flush=True)
    return trainRows, ctrlRows


g2cFields = [
    "sample_id", "batch_idx", "vbias_reward_V", "true_outer_V2",
    "if_cos_GHz", "if_sin_GHz", "env_pp_mean_V", "three_factor_prod_VGHz",
    "f_dc_GHz", "fm_r2", "p_2cell_uW",
]


def _genG2cBatches(nBatches: int, seed: int = 707):
    rng = random.Random(seed)
    batches = [
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
        ([1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]),
        ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
    ]
    while len(batches) < nBatches:
        ev = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)]
        lv = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)]
        batches.append((ev, lv))
    return batches


def _runG2cShard(args):
    vbR, batchChunk, hMixInv4, workRoot = args
    aSc = 0.018
    tag = f"g2c_vb{int(round(vbR * 1e3))}m_b{batchChunk[0][0]:02d}"
    sdBase = os.path.join(workRoot, tag)
    rows = []

    for bIdx, (eVec, lVec) in batchChunk:
        sd = os.path.join(sdBase, f"b{bIdx:02d}")
        termsSt = [(mod6K4Ghz[m], eVec[m] * aSc, 0.0) for m in range(4)]
        termsBl = []
        for m in range(4):
            fb = mod6K4Ghz[m] + fIfGhz
            invM, leadR = hMixInv4[m]
            ampEq = lVec[m] * aSc * invM
            termsBl.append((fb, ampEq * math.cos(leadR), -ampEq * math.sin(leadR)))

        lines = [
            f"// G2c Batched Stacked-Tail-3F | vb={vbR}V b={bIdx}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD   (vdd_r 0) vsource dc=0.90 type=dc",
            f"V_BIAS  (vbias 0) vsource dc={vbR:.4f} type=dc",
            "V_VB_L  (vb_l 0)  vsource dc=0.50 type=dc",
            f"V_WL    (wl 0)    vsource dc={vWl:.4f} type=dc",
            "V_ST0   (st_0 0)  vsource type=pulse val0=0 val1=0.60 delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_BL0   (bl_0 0)  vsource dc=0.60 type=dc",
            "V_BLL   (bl_l 0)  vsource dc=0.90 type=dc",
        ] + buildToneChain("ST", "st_0", "stim", termsSt) + buildToneChain("BL", "bl_0", "bl", termsBl) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "X1 (vdd_r 0 vout bl_l wl vb_l vout1 cap1 vgnd1 n1_1) larsh_cell",
            "ic vout=0 vout1=0 cap0=0 vgnd0=0 n1_0=0 cap1=0 vgnd1=0 n1_1=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sd, "\n".join(lines))
        fitF = [fIfGhz * 1e9] + [f * 1e9 for f in mod6K4Ghz] + [(f + fIfGhz) * 1e9 for f in mod6K4Ghz]
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, envPp, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            fDc, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitF)
            envMean = sum(envPp) / max(len(envPp), 1)
            trueOut = sum((eVec[m] * aSc) * (lVec[m] * aSc) for m in range(4))
            rows.append({
                "sample_id": f"{tag}_b{bIdx:02d}",
                "batch_idx": bIdx,
                "vbias_reward_V": vbR,
                "true_outer_V2": round(trueOut, 8),
                "if_cos_GHz": round(cosC[0], 5),
                "if_sin_GHz": round(sinC[0], 5),
                "env_pp_mean_V": round(envMean, 5),
                "three_factor_prod_VGHz": round(envMean * cosC[0], 6),
                "f_dc_GHz": round(fDc, 4),
                "fm_r2": round(fmR2, 5),
                "p_2cell_uW": round(pUw, 2),
            })
        shutil.rmtree(sd, ignore_errors=True)
    shutil.rmtree(sdBase, ignore_errors=True)
    return rows


def runG2c(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    tmp = os.path.join(workRoot, "g2c")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    print("G2c: Active H_mix calibration + 64-run batched Stacked-Tail-3F outer product", flush=True)

    hMixInv4 = calibrateHmixK4(tmp, workers=workers)
    batches = list(enumerate(_genG2cBatches(16, seed=707)))
    # Monotonic linear vbias reward ramp at V_dc=0.60 V, FO=1 (below 0.54 V overlap shoot-through turnover)
    vbLevels = [0.40, 0.44, 0.48, 0.52]

    tasks = []
    for vb in vbLevels:
        for c in range(4):
            tasks.append((vb, batches[c * 4 : (c + 1) * 4], hMixInv4, tmp))

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_runG2cShard, tk) for tk in tasks]
        for fut in as_completed(futs):
            rows.extend(fut.result())

    rows.sort(key=lambda r: (r["vbias_reward_V"], r["batch_idx"]))
    writeCsv(os.path.join(outDir, "g2c_stacked_tail3f_batched.csv"), g2cFields, rows)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"G2c complete ({len(rows)} rows in {time.time() - t0:.1f}s)", flush=True)
    return rows


def runSanity(outDir: str, workRoot: str):
    t0 = time.time()
    tmp = os.path.join(workRoot, "sanity_g2")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    print("Gauntlet Stage G2 sanity check", flush=True)

    hInv4 = calibrateHcapFreqs(g2aPertGhz, tmp)
    hmix = calibrateHmixK4(tmp, workers=4)

    wp0, wm0, wp2, wm2 = wInitG2a[:], wInitG2a[:], wInitG2a[:], wInitG2a[:]
    wp0[0] += 0.010
    wm0[0] -= 0.010
    wp2[2] += 0.010
    wm2[2] -= 0.010

    g2aJobs = [
        ("s_tgt", wStarG2a, [0.0] * 4, hInv4, tmp),
        ("s_cal", [0.60] * 4, [g2aEpsV] * 4, hInv4, tmp),
        ("s_cl", wInitG2a, [0.0] * 4, hInv4, tmp),
        ("s_mg", wInitG2a, [g2aEpsV] * 4, hInv4, tmp),
        ("s_fp0", wp0, [0.0] * 4, hInv4, tmp),
        ("s_fm0", wm0, [0.0] * 4, hInv4, tmp),
        ("s_fp2", wp2, [0.0] * 4, hInv4, tmp),
        ("s_fm2", wm2, [0.0] * 4, hInv4, tmp),
    ]
    g2bJobs = [
        ("s_b_off", 1, [0.64, 0.64, 0.62], [0.75, 0.75, 0.28], [0.35, 0.35, 0.80], [0.65, 0.65], [0.0, 0.0, 0.0], tmp),
        ("s_b_on", 1, [0.64, 0.64, 0.62], [0.75, 0.75, 0.28], [0.35, 0.35, 0.80], [0.65, 0.65], [-0.035, -0.035, +0.045], tmp),
    ]
    g2cJobs = [
        (0.40, [(0, ([1, 1, 1, 1], [1, 1, 1, 1]))], hmix, tmp),
        (0.52, [(0, ([1, 1, 1, 1], [1, 1, 1, 1]))], hmix, tmp),
    ]

    rmap = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = {}
        for jb in g2aJobs:
            futs[ex.submit(_simG2aNetwork, jb)] = jb[0]
        for jb in g2bJobs:
            futs[ex.submit(_simG2bPattern, jb)] = jb[0]
        futs[ex.submit(_runG2cShard, g2cJobs[0])] = "s_c_lo"
        futs[ex.submit(_runG2cShard, g2cJobs[1])] = "s_c_hi"
        for fut in as_completed(futs):
            rmap[futs[fut]] = fut.result()

    tgt, pCal, cl, mg = rmap["s_tgt"], rmap["s_cal"], rmap["s_cl"], rmap["s_mg"]
    fitF = [f * 1e9 for f in g2aPertGhz] + [g2aLiveGhz * 1e9]
    _, _, cy0, sy0, _, _ = fitMultiFreq(pCal["t_grid"], pCal["y0"], fitF)
    _, _, cy1, sy1, _, _ = fitMultiFreq(pCal["t_grid"], pCal["y1"], fitF)
    sph = [math.atan2(sy0[0], cy0[0]), math.atan2(sy1[1], cy1[1]), 0.0, 0.0]
    for k in range(2):
        if math.cos(sph[k]) < 0:
            sph[k] += math.pi
    evCl = _evalG2aLossAndMgd(cl, tgt["y0"], tgt["y1"], g2aEpsV, sph)
    evMg = _evalG2aLossAndMgd(mg, tgt["y0"], tgt["y1"], g2aEpsV, sph)
    fd0 = (
        _evalG2aLossAndMgd(rmap["s_fp0"], tgt["y0"], tgt["y1"], g2aEpsV, sph)["l_mean"]
        - _evalG2aLossAndMgd(rmap["s_fm0"], tgt["y0"], tgt["y1"], g2aEpsV, sph)["l_mean"]
    ) / 0.020
    fd2 = (
        _evalG2aLossAndMgd(rmap["s_fp2"], tgt["y0"], tgt["y1"], g2aEpsV, sph)["l_mean"]
        - _evalG2aLossAndMgd(rmap["s_fm2"], tgt["y0"], tgt["y1"], g2aEpsV, sph)["l_mean"]
    ) / 0.020
    print(
        f"  [G2a 52T  ] syn=({cl['syn0_dc']:.3f},{cl['syn1_dc']:.3f})V | live_NRMSE={_liveInfNrmsePct(evCl, evMg):.2f}% | "
        f"L1 g0: FD={fd0:+.1f} vs MGD={evMg['g_aligned'][0]:+.1f} | L2 g2: FD={fd2:+.1f} vs MGD={evMg['g_aligned'][2]:+.1f}",
        flush=True,
    )

    rOff, rOn = rmap["s_b_off"], rmap["s_b_on"]
    hb = max(100.0 * abs(rOn["h_fm"][i] - rOff["h_fm"][i]) / max(rOff["h_fm"][i], 1.0) for i in range(3))
    print(
        f"  [G2b 65T  ] pat(0,1) h_FM={[round(x, 1) for x in rOn['h_fm']]}G | "
        f"y_diff: off={rOff['y_diff']:+.2f} vs on={rOn['y_diff']:+.2f}G (max_h_bleed={hb:.2f}%) | "
        f"AM_rec={[round(x, 3) for x in rOn['h_am_cos']]}V",
        flush=True,
    )

    cLo, cHi = rmap["s_c_lo"][0], rmap["s_c_hi"][0]
    print(
        f"  [G2c 13T  ] vb=0.40V: beat={cLo['if_cos_GHz']:+.3f}G env={cLo['env_pp_mean_V']:.3f}V | "
        f"vb=0.52V: beat={cHi['if_cos_GHz']:+.3f}G env={cHi['env_pp_mean_V']:.3f}V",
        flush=True,
    )

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Stage G2 sanity passed in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Gauntlet Stage G2 Spectre runner")
    ap.add_argument("--mode", choices=["sanity", "g2a", "g2b", "g2c", "rev1", "all"], required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)
    wfDir = os.path.join(args.outDir, "waveforms")
    os.makedirs(wfDir, exist_ok=True)

    if args.mode == "sanity":
        runSanity(args.outDir, args.workRoot)
    elif args.mode == "g2a":
        runG2a(args.outDir, args.workRoot, args.workers, wfDir=wfDir)
    elif args.mode == "g2b":
        runG2b(args.outDir, args.workRoot, args.workers)
    elif args.mode == "g2c":
        runG2c(args.outDir, args.workRoot, args.workers)
    elif args.mode == "rev1":
        tR = time.time()
        runG2c(args.outDir, args.workRoot, args.workers)
        runG2b(args.outDir, args.workRoot, args.workers)
        print(f"Gauntlet Stage G2 (rev1 subset) complete in {time.time() - tR:.1f}s", flush=True)
    else:
        tAll = time.time()
        runG2a(args.outDir, args.workRoot, args.workers, wfDir=wfDir)
        runG2b(args.outDir, args.workRoot, args.workers)
        runG2c(args.outDir, args.workRoot, args.workers)
        print(f"Gauntlet Stage G2 complete in {time.time() - tAll:.1f}s", flush=True)


if __name__ == "__main__":
    main()
