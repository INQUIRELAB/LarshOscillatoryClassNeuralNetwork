#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""Sharded Spectre worker for Wave 2 supplemental experiments.

Covers:
  - C4_supp:
      * C4s_a: 0.5 ps strobe FDM (K=2..8 prime tones) for SINAD and capacity ceiling.
      * C4s_b: 4-quadrant signed series-stacked tail M10-M12 analog multiplication.
      * C4s_c: Non-periodic 4-level PAM dual-channel AM+FM payload reconstruction.
  - C5_supp (staggered startup symmetry breaking and 25 ns windows):
      * C5s_a: Symmetry-broken 25 ns shared_bus mutual pulling and uncoupled control.
      * C5s_b: Long-window (25 ns) 4x4 lock audit and frequency-matched L1->L2->L3 chain.
      * C5s_c: Global 2:1 SHIL VDD clocked disjoint routing and Ising phase binding.
  - C6_supp (true firing rate N_spikes/T_win and full-swing >0.40 V spike counter):
      * C6s_a: Subthreshold control (aIn=0 baseline) and 0.5 GHz zoom on 3*f0(w).
      * C6s_b: Overlap-free 5 ps pulse-rate sweep: constant-width vs constant-duty (25%).
      * C6s_c: RMS-calibrated 5-shape selectivity at 0.5 ps strobe.
      * C6s_d: Full-rail programmable Jeffress picosecond delay line (1 ps lag steps).
      * C6s_e: Alias-free envelope-rate transfer function (fSub=10 GHz, fEnv=0.2..4.0 GHz).

Target PDK: 16 nm FinFET (TTMacro_MOS_MOSCAP). Uses Python 3.9 standard library only.
"""

from __future__ import annotations

import argparse
import cmath
import csv
import math
import os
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


def writeCsv(path: str, fieldnames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def saveTraceCsv(path: str, colsDict: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(colsDict.keys())
    n = len(colsDict[keys[0]])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([f"{colsDict[k][i]:.9e}" for k in keys])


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


def fitMultiFreq(tPts, yPts, freqsHz: list[float], tRef: float | None = None):
    """Simultaneous multi-tone least-squares fit referenced to tRef (default tPts[0]).

    Returns (dc, ampsList, cosList, sinList, r2Total, rmsResid).
    """
    m = len(tPts)
    kCnt = len(freqsHz)
    p = 1 + 2 * kCnt
    if m < p + 2 or kCnt == 0:
        dc = (sum(yPts) / m) if m > 0 else 0.0
        z = [0.0] * kCnt
        return dc, z, z, z, 0.0, 0.0

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    t0 = tPts[0] if tRef is None else tRef
    wList = [2.0 * math.pi * f for f in freqsHz]

    for idx in range(m):
        dt = tPts[idx] - t0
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
        dt = tPts[idx] - t0
        yHat = dc
        for j, w in enumerate(wList):
            ang = w * dt
            yHat += cosC[j] * math.cos(ang) + sinC[j] * math.sin(ang)
        err = yPts[idx] - yHat
        ssRes += err * err

    r2 = (1.0 - ssRes / ssTot) if ssTot > 1e-24 else 0.0
    rmsRes = math.sqrt(ssRes / m)
    return dc, amps, cosC, sinC, r2, rmsRes


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.04, fullSwingThresh: float = 0.40):
    """Extract per-cycle edge times, peaks, swing, instantaneous rate, and full-swing count."""
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], []), 0.0, 0, 0.0, 0.0
    tDur = tWin[-1] - tWin[0]
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], ([], []), 0.0, 0, 0.0, 0.0

    hyst = max(0.015, 0.08 * (vMaxAll - vMinAll))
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
    fullRate = (nFull / (tDur * 1e9)) if (tDur > 0 and nFull >= 1) else 0.0
    if fInst:
        sf = sorted(fInst)
        p90Burst = sf[min(len(sf) - 1, int(0.90 * len(sf)))]
    else:
        p90Burst = 0.0
    return tRise, tPk, envPp, (tFr, fInst), trueRate, nFull, fullRate, p90Burst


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
    """Compute PLV_{1:1}, wrapped mean phase difference, best generalized PLV_{p:q}, and rates."""
    ea = [t for t in edgesA if tStart <= t <= tEnd]
    eb = [t for t in edgesB if tStart <= t <= tEnd]
    fa = (len(ea) - 1) / ((ea[-1] - ea[0]) * 1e9) if len(ea) >= 4 and ea[-1] > ea[0] else 0.0
    fb = (len(eb) - 1) / ((eb[-1] - eb[0]) * 1e9) if len(eb) >= 4 and eb[-1] > eb[0] else 0.0
    if len(ea) < 5 or len(eb) < 5:
        return 0.0, 0.0, 0.0, "none", fa, fb

    tLo = max(ea[0], eb[0])
    tHi = min(ea[-1], eb[-1])
    if tHi <= tLo:
        return 0.0, 0.0, 0.0, "none", fa, fb
    dt = (tHi - tLo) / (nGrid - 1)
    tEval = [tLo + k * dt for k in range(nGrid)]
    pa = phaseSeriesFromEdges(tEval, ea)
    pb = phaseSeriesFromEdges(tEval, eb)
    if pa is None or pb is None:
        return 0.0, 0.0, 0.0, "none", fa, fb

    ratios = [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 1), (1, 3)]
    plv11 = 0.0
    dphi11Deg = 0.0
    bestPlv = 0.0
    bestLbl = "1:1"
    for p, q in ratios:
        z = sum(cmath.exp(1j * (p * pa[k] - q * pb[k])) for k in range(nGrid)) / nGrid
        val = abs(z)
        if p == 1 and q == 1:
            plv11 = val
            dphi11Deg = math.degrees(cmath.phase(z))
        if val > bestPlv:
            bestPlv = val
            bestLbl = f"{p}:{q}"
    return plv11, dphi11Deg, bestPlv, bestLbl, fa, fb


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


# C4 supplement: 0.5 ps FDM (K=2..8), 4-quadrant mixing, non-periodic AM+FM

c4saFields = [
    "sample_id", "k_tones", "profile_id", "amp_scale_V", "f_carrier_GHz",
    "tone_r2", "imd_max_GHz", "sinad_dB", "fm_total_r2", "rms_resid_GHz",
    "max_tone_err_pct", "p_avg_uW",
]

c4sbFields = [
    "sample_id", "s1", "s2", "a1_signed_V", "a2_signed_V", "prod_signed_V2",
    "f_carrier_GHz", "df_f1_signed_GHz", "df_f2_signed_GHz",
    "df_diff_signed_GHz", "df_sum_signed_GHz", "df_diff_mag_GHz",
    "df_diff_phase_deg", "fm_r2", "p_avg_uW",
]

c4scFields = [
    "sample_id", "mode", "t_sym_ns", "fm_nrmse_pct", "am_nrmse_pct",
    "fm_sym_acc", "am_sym_acc", "fm_bleed_ratio", "am_bleed_ratio", "p_avg_uW",
]


def runC4saHighresFdmShard(args):
    """High-resolution 0.5 ps strobe K=2..8 prime-tone FDM for SINAD and capacity."""
    kTones, profId, weightsK, ampScales, workRoot, wfDir = args
    primesGhz = [0.7, 1.3, 2.3, 3.7, 5.3, 7.1, 8.9, 10.7]
    tag = f"c4sa_k{kTones}_p{profId}"
    shardDir = os.path.join(workRoot, tag)
    ampsStr = " ".join(f"{a:.4f}" for a in ampScales)

    lines = [
        f"// C4s_a 0.5ps High-Res FDM K={kTones} p={profId}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters a_sc={ampScales[0]:.4f}",
    ]
    for m in range(kTones):
        lines.append(f"parameters a_t{m}=a_sc*{weightsK[m]:.4f}")
    lines.extend([
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)    vsource dc=0.90 type=dc",
        "V_ST0  (st_0 0)  vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
    ])
    prev = "st_0"
    for m in range(kTones):
        nxt = "stim" if m == kTones - 1 else f"st_{m + 1}"
        lines.append(
            f"V_TONE{m} ({nxt} {prev}) vsource type=sine sinedc=0 ampl=a_t{m} freq={primesGhz[m]:.3f}G delay=3.5n"
        )
        prev = nxt
    lines.extend([
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout stim V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_sc sweep param=a_sc values=[{ampsStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))

    fundHz = [primesGhz[m] * 1e9 for m in range(kTones)]
    candImd = []
    for i in range(kTones):
        candImd.append(2.0 * primesGhz[i] * 1e9)
        for j in range(i + 1, kTones):
            candImd.append(abs(primesGhz[j] - primesGhz[i]) * 1e9)
            candImd.append((primesGhz[j] + primesGhz[i]) * 1e9)
    imdHz = []
    usedHz = list(fundHz)
    for fC in candImd:
        if fC > 0.05e9 and all(abs(fC - fu) > 0.05e9 for fu in usedHz):
            imdHz.append(fC)
            usedHz.append(fC)
    allHz = fundHz + imdHz

    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        aSc = ampScales[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tU, vU = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst), _, _, _, _ = extractCyclesStrict(tU, vU, minSwing=0.04)

        fDc, ampsAll, _, _, r2Tot, rmsRes = fitMultiFreq(tFr, fInst, allHz)
        fAmps = ampsAll[:kTones]
        imdAmps = ampsAll[kTones:]

        inA = [aSc * weightsK[m] for m in range(kTones)]
        mx = sum(inA) / kTones
        my = sum(fAmps) / kTones
        num = sum((inA[m] - mx) * (fAmps[m] - my) for m in range(kTones))
        den = math.sqrt(sum((x - mx) ** 2 for x in inA) * sum((y - my) ** 2 for y in fAmps))
        toneR2 = (num / den) ** 2 if den > 1e-18 else 1.0

        # Scale-normalized tone recovery error using mean kVco across tones
        kEst = sum(fAmps[m] / max(inA[m], 1e-9) for m in range(kTones)) / kTones
        maxErrPct = max(
            abs(fAmps[m] - kEst * inA[m]) / max(kEst * inA[m], 1e-9) * 100.0
            for m in range(kTones)
        )

        sigPwr = sum(0.5 * a * a for a in fAmps)
        imdPwr = sum(0.5 * a * a for a in imdAmps) + rmsRes * rmsRes
        sinad = 10.0 * math.log10(max(sigPwr, 1e-18) / max(imdPwr, 1e-18))

        rows.append({
            "sample_id": f"{tag}_s{idx:02d}",
            "k_tones": kTones,
            "profile_id": profId,
            "amp_scale_V": aSc,
            "f_carrier_GHz": round(fDc, 4),
            "tone_r2": round(toneR2, 6),
            "imd_max_GHz": round(max(imdAmps) if imdAmps else 0.0, 4),
            "sinad_dB": round(sinad, 2),
            "fm_total_r2": round(r2Tot, 5),
            "rms_resid_GHz": round(rmsRes, 4),
            "max_tone_err_pct": round(maxErrPct, 2),
            "p_avg_uW": round(pUw, 3),
        })
        if wfDir and kTones == 8 and profId == 1 and abs(aSc - 0.025) < 1e-4:
            tw, vw = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 7.0e-9, 1.0e-12)
            _, sw = resampleUniform(sig["time"], sig["stim"], 4.0e-9, 7.0e-9, 1.0e-12)
            saveTraceCsv(
                os.path.join(wfDir, "wf_c4s_8tone_fdm.csv"),
                {"time_s": tw, "vout_V": vw, "stim_V": sw},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC4sbSigned4quadShard(args):
    """4-quadrant signed series-stacked tail M10-M12 mixing via phase-referenced cosine fit."""
    a1Signed, a2SignedList, workRoot = args
    f1, f2 = 1.3, 2.1
    s1 = 1 if a1Signed >= 0 else -1
    ph1 = 90.0 if s1 > 0 else 270.0
    tag = f"c4sb_a1_{'p' if s1 > 0 else 'm'}{abs(a1Signed):.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    rows = []
    for idx, a2Signed in enumerate(a2SignedList):
        s2 = 1 if a2Signed >= 0 else -1
        ph2 = 90.0 if s2 > 0 else 270.0
        sdI = os.path.join(shardDir, f"q{idx:02d}")
        scs = "\n".join([
            f"// C4s_b 4-Quadrant Signed Mixing | a1={a1Signed} a2={a2Signed}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD   (vdd_r 0)   vsource dc=0.90 type=dc",
            "V_BIAS  (vbias 0)   vsource dc=0.50 type=dc",
            f"V_WL    (wl 0)      vsource dc={vWl:.4f} type=dc",
            "V_BL_DC (bl_m 0)    vsource dc=0.60 type=dc",
            f"V_BL_AC (bl bl_m)   vsource type=sine sinedc=0 ampl={abs(a2Signed):.4f} freq={f2:.3f}G sinephase={ph2:.1f} delay=3.5n",
            "V_ST_DC (st_m 0)    vsource type=pulse val0=0 val1=0.60 delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_ST_AC (stim st_m) vsource type=sine sinedc=0 ampl={abs(a1Signed):.4f} freq={f1:.3f}G sinephase={ph1:.1f} delay=3.5n",
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(sdI, scs)
        freqsHz = [f1 * 1e9, f2 * 1e9, abs(f2 - f1) * 1e9, (f1 + f2) * 1e9, 2 * f1 * 1e9, 2 * f2 * 1e9]
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 1.0e-12)
            _, _, _, (tFr, fInst), _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.04)
            # Reference phase to tRef = 3.5 ns where the cosine sources begin
            fDc, amps, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, freqsHz, tRef=3.5e-9)
            phDiffDeg = math.degrees(math.atan2(sinC[2], cosC[2]))
            rows.append({
                "sample_id": f"{tag}_q{idx:02d}",
                "s1": s1,
                "s2": s2,
                "a1_signed_V": a1Signed,
                "a2_signed_V": a2Signed,
                "prod_signed_V2": round(a1Signed * a2Signed, 6),
                "f_carrier_GHz": round(fDc, 4),
                "df_f1_signed_GHz": round(cosC[0], 5),
                "df_f2_signed_GHz": round(cosC[1], 5),
                "df_diff_signed_GHz": round(cosC[2], 5),
                "df_sum_signed_GHz": round(cosC[3], 5),
                "df_diff_mag_GHz": round(amps[2], 5),
                "df_diff_phase_deg": round(phDiffDeg, 2),
                "fm_r2": round(fmR2, 5),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def makePwlWave(tStartNs: float, tSymNs: float, trNs: float, vDc: float, levels: list[float], syms: list[int]):
    pts = [f"0 {vDc:.5f}", f"{tStartNs:.5f}n {vDc:.5f}"]
    tCur = tStartNs
    for s in syms:
        vLvl = vDc + levels[s]
        pts.append(f"{tCur + trNs:.5f}n {vLvl:.5f}")
        pts.append(f"{tCur + tSymNs - trNs:.5f}n {vLvl:.5f}")
        tCur += tSymNs
    pts.append(f"{tCur + trNs:.5f}n {vDc:.5f}")
    return " ".join(pts)


def runC4scDualPayloadShard(args):
    """Non-periodic 4-level PAM simultaneous dual-channel AM (vbias) + FM (stim) reconstruction."""
    workRoot, wfDir = args
    shardDir = os.path.join(workRoot, "c4sc_payload")
    fmLvls = [-0.075, -0.025, 0.025, 0.075]
    amLvls = [-0.120, -0.040, 0.040, 0.120]
    fmSyms = [0, 3, 1, 2, 3, 0, 2, 1]
    amSyms = [2, 0, 3, 1, 0, 2, 1, 3]

    cases = [
        ("fm_only", 0.8, True, False),
        ("am_only", 0.8, False, True),
        ("dual_0p8ns", 0.8, True, True),
        ("dual_0p4ns", 0.4, True, True),
    ]
    rows = []
    for mode, tSym, enFm, enAm in cases:
        sdI = os.path.join(shardDir, mode)
        t0Fm = 4.0
        t0Am = 4.0 + 0.5 * tSym  # Staggered transitions
        tStop = 4.0 + 9.0 * tSym
        trNs = 0.025

        if enAm:
            pwlAm = makePwlWave(t0Am, tSym, trNs, 0.50, amLvls, amSyms)
            vbLine = f"V_VB_AC (vbias 0) vsource type=pwl wave=[{pwlAm}]"
        else:
            vbLine = "V_VB_AC (vbias 0) vsource dc=0.50 type=dc"

        # Hold stim=0 during DRAM write (0..2.5 ns), then ramp to 0.65 V
        if enFm:
            pwlTail = makePwlWave(t0Fm, tSym, trNs, 0.65, fmLvls, fmSyms).split(" ", 2)[2]
            pwlFm = f"0 0 2.5n 0 2.52n 0.65 {pwlTail}"
            stLine = f"V_ST_AC (stim 0) vsource type=pwl wave=[{pwlFm}]"
        else:
            stLine = "V_ST_AC (stim 0) vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=30n period=100n"

        scs = "\n".join([
            f"// C4s_c Dual-Channel Non-Periodic PAM | {mode}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL   (bl 0)    vsource dc=0.90 type=dc",
            stLine,
            vbLine,
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout stim vbias V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            f"tran tran stop={tStop:.3f}n skipdc=yes maxstep=1p outputstart=3.8n strobeperiod=1p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(sdI, scs)
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, tStop * 1e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, tStop * 1e-9, 1.0e-12)
            _, stU = resampleUniform(sig["time"], sig["stim"], 4.0e-9, tStop * 1e-9, 1.0e-12)
            _, vbU = resampleUniform(sig["time"], sig["vbias"], 4.0e-9, tStop * 1e-9, 1.0e-12)
            _, tPk, envPp, (tFr, fInst), _, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.04)

            def sampleSymMeans(tS, yS, t0S):
                vals = []
                for k in range(8):
                    a = (t0S + (k + 0.2) * tSym) * 1e-9
                    b = (t0S + (k + 0.8) * tSym) * 1e-9
                    sub = [yS[i] for i in range(len(tS)) if a <= tS[i] <= b]
                    vals.append(sum(sub) / len(sub) if sub else 0.0)
                return vals

            fmMeans = sampleSymMeans(tFr, fInst, t0Fm)
            amMeans = sampleSymMeans(tPk, envPp, t0Am)

            def evalChannel(meas, trueSyms, lvls):
                tv = [lvls[s] for s in trueSyms]
                mx = sum(meas) / len(meas)
                my = sum(tv) / len(tv)
                varX = sum((x - mx) ** 2 for x in meas)
                if varX < 1e-18:
                    return 100.0, 0.0
                slope = sum((meas[i] - mx) * (tv[i] - my) for i in range(len(meas))) / varX
                pred = [my + slope * (x - mx) for x in meas]
                rmse = math.sqrt(sum((pred[i] - tv[i]) ** 2 for i in range(len(tv))) / len(tv))
                span = max(lvls) - min(lvls)
                nrmse = (rmse / span) * 100.0
                correct = sum(
                    1 for i in range(len(pred))
                    if min(range(len(lvls)), key=lambda j: abs(pred[i] - lvls[j])) == trueSyms[i]
                )
                return nrmse, correct / len(tv)

            fmNrmse, fmAcc = evalChannel(fmMeans, fmSyms, fmLvls) if enFm else (0.0, 1.0)
            amNrmse, amAcc = evalChannel(amMeans, amSyms, amLvls) if enAm else (0.0, 1.0)
            fmSpan = max(fmMeans) - min(fmMeans)
            amSpan = max(amMeans) - min(amMeans)
            fmBleed = fmSpan if not enFm else 0.0
            amBleed = amSpan if not enAm else 0.0

            rows.append({
                "sample_id": f"c4sc_{mode}",
                "mode": mode,
                "t_sym_ns": tSym,
                "fm_nrmse_pct": round(fmNrmse, 2),
                "am_nrmse_pct": round(amNrmse, 2),
                "fm_sym_acc": round(fmAcc, 4),
                "am_sym_acc": round(amAcc, 4),
                "fm_bleed_ratio": round(fmBleed, 4),
                "am_bleed_ratio": round(amBleed, 5),
                "p_avg_uW": round(pUw, 3),
            })
            if wfDir and mode == "dual_0p8ns":
                saveTraceCsv(
                    os.path.join(wfDir, "wf_c4s_dual_payload.csv"),
                    {"time_s": tu[::2], "vout_V": vu[::2], "stim_V": stU[::2], "vbias_V": vbU[::2]},
                )
                saveTraceCsv(
                    os.path.join(wfDir, "wf_c4s_dual_demod.csv"),
                    {"t_fr_s": tFr, "f_inst_GHz": fInst},
                )
                saveTraceCsv(
                    os.path.join(wfDir, "wf_c4s_dual_env.csv"),
                    {"t_pk_s": tPk, "env_pp_V": envPp},
                )
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# C5 supplement: staggered-IC 25 ns sync, long-window audit, SHIL routing

c5saFields = [
    "sample_id", "topo", "vdd_V", "w_A_V", "w_B_V", "stagger_ps",
    "f_A_GHz", "f_B_GHz", "df_AB_GHz", "plv11_AB", "dphi_11_deg",
    "sw_A_V", "sw_B_V", "p_total_uW",
]

c5sbFields = [
    "sample_id", "exp_group", "arch", "vdd_V", "v_stim_in_V", "w_L2_V", "w_L3_V",
    "f_L1_GHz", "f_L2_GHz", "f_L3_GHz", "f_L4_GHz",
    "plv_L1L2", "rat_L1L2", "plv_L2L3", "rat_L2L3", "plv_L3L4", "rat_L3L4",
    "plv_L1L3", "rat_L1L3", "plv_L2L4", "rat_L2L4", "plv_L1L4", "rat_L1L4",
    "p_total_uW",
]

c5scFields = [
    "sample_id", "init_C_tag", "w_RA_V", "w_RB_V",
    "f_A_GHz", "f_B_GHz", "f_C_GHz",
    "plv_AB", "dphi_AB_deg", "plv_AC", "dphi_AC_deg", "plv_BC", "dphi_BC_deg",
    "bound_target", "p_total_uW",
]


def runC5saStaggeredSharedBusShard(args):
    """Symmetry-broken (staggered startup) 25 ns shared_bus vs uncoupled control."""
    topo, vdd, chunkId, wBList, workRoot, wfDir = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    wA = 0.70
    stagPs = 6.0 if vdd >= 0.80 else 13.0
    tag = f"c5sa_{topo}_v{vdd:.2f}_ch{chunkId}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    wbStr = " ".join(f"{w:.4f}" for w in wBList)

    lines = [
        f"// C5s_a Staggered-IC 25ns Mutual Sync | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters w_b={wBList[0]:.4f}",
        subcktDef,
        f"V_VDD   (vdd_r 0)  vsource dc={vdd:.4f} type=dc",
        f"V_BIAS  (vbias 0)  vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL    (wl 0)     vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_ST_A  (stim_a 0) vsource type=pulse val0=0 val1={vdd:.4f} delay=2.500n rise=10p fall=10p width=40n period=100n",
        f"V_ST_B  (stim_b 0) vsource type=pulse val0=0 val1={vdd:.4f} delay={2.5 + stagPs * 1e-3:.6f}n rise=10p fall=10p width=40n period=100n",
        f"V_BLA   (bl_a 0)   vsource dc={wA:.4f} type=dc",
        "V_BLB   (bl_b 0)   vsource dc=w_b type=dc",
    ]
    if topo == "shared_bus":
        lines.extend([
            "XA (vdd_r 0 stim_a bl_a wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 stim_b bl_b wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "ic bus_ab=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
            "save n1_a n1_b bus_ab V_VDD:p",
        ])
    else:
        lines.extend([
            "XA (vdd_r 0 stim_a bl_a wl vbias out_a cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 stim_b bl_b wl vbias out_b cap_b vg_b n1_b) larsh_cell",
            "ic out_a=0 out_b=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
            "save n1_a n1_b out_a out_b V_VDD:p",
        ])
    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_wb sweep param=w_b values=[{wbStr}] {{",
        "    tran tran stop=30n skipdc=yes maxstep=2.5p outputstart=5n strobeperiod=2.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        wB = wBList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 5.0e-9, 30.0e-9)
        ta, va = resampleUniform(tAll, sig["n1_a"], 5.0e-9, 30.0e-9, 2.5e-12)
        _, vb = resampleUniform(tAll, sig["n1_b"], 5.0e-9, 30.0e-9, 2.5e-12)
        ea, _, _, _, _, _, _, _ = extractCyclesStrict(ta, va, minSwing=0.05)
        eb, _, _, _, _, _, _, _ = extractCyclesStrict(ta, vb, minSwing=0.05)
        p11, dphiDeg, _, _, fa, fb = computePlvAndPhase(ea, eb, 5.5e-9, 29.5e-9, nGrid=2000)
        rows.append({
            "sample_id": f"{tag}_wb{idx:02d}",
            "topo": topo,
            "vdd_V": vdd,
            "w_A_V": wA,
            "w_B_V": wB,
            "stagger_ps": stagPs,
            "f_A_GHz": round(fa, 5),
            "f_B_GHz": round(fb, 5),
            "df_AB_GHz": round(fb - fa, 5),
            "plv11_AB": round(p11, 4),
            "dphi_11_deg": round(dphiDeg, 2),
            "sw_A_V": round(max(va) - min(va), 4),
            "sw_B_V": round(max(vb) - min(vb), 4),
            "p_total_uW": round(pUw, 3),
        })
        if wfDir and topo == "shared_bus" and abs(vdd - 0.90) < 1e-3 and abs(wB - 0.70) < 1e-4:
            tw, wa = resampleUniform(tAll, sig["n1_a"], 25.0e-9, 25.3e-9, 1.0e-12)
            _, wbTr = resampleUniform(tAll, sig["n1_b"], 25.0e-9, 25.3e-9, 1.0e-12)
            _, bTr = resampleUniform(tAll, sig["bus_ab"], 25.0e-9, 25.3e-9, 1.0e-12)
            saveTraceCsv(
                os.path.join(wfDir, "wf_c5s_shared_bus_antiphase.csv"),
                {"time_s": tw, "n1_a_V": wa, "n1_b_V": wbTr, "bus_ab_V": bTr},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC5sbLongwin4x4Shard(args):
    """Long-window (25 ns) 4x4 sync audit and frequency-matched L1->L2->L3->L4 chain."""
    expGroup, arch, vdd, vStimIn, wL2, wL3List, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    wL1, wL4 = 0.85, 0.85
    tag = f"c5sb_{expGroup}_{arch}_v{vdd:.2f}_w2_{wL2:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    w3Str = " ".join(f"{w:.3f}" for w in wL3List)

    lines = [
        f"// C5s_b 25ns 4x4 Sync Audit | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters w_l3={wL3List[0]:.4f}",
        subcktDef,
        f"V_VDD  (vdd_r 0)   vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias 0)   vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl 0)      vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_STIM (stim_in 0) vsource type=pulse val0=0 val1={vStimIn:.4f} delay=2.5n rise=10p fall=10p width=40n period=100n",
        f"V_BL1  (bl1 0)     vsource dc={wL1:.4f} type=dc",
        f"V_BL2  (bl2 0)     vsource dc={wL2:.4f} type=dc",
        "V_BL3  (bl3 0)     vsource dc=w_l3 type=dc",
        f"V_BL4  (bl4 0)     vsource dc={wL4:.4f} type=dc",
    ]
    icParts = ["bus_1=0", "bus_2=0", "bus_3=0", "bus_4=0"]
    for layer in range(1, 5):
        for i in range(4):
            if layer == 1:
                inp = "bus_4" if (arch == "REC" and i >= 2) else "stim_in"
            else:
                inp = f"bus_{layer - 1}"
            lines.append(
                f"X_L{layer}_{i} (vdd_r 0 {inp} bl{layer} wl vbias bus_{layer} cap_L{layer}_{i} vg_L{layer}_{i} n1_L{layer}_{i}) larsh_cell"
            )
            icParts.append(
                f"cap_L{layer}_{i}=0 vg_L{layer}_{i}=0 n1_L{layer}_{i}=0 X_L{layer}_{i}.net2=0 X_L{layer}_{i}.net9=0 X_L{layer}_{i}.net10=0 X_L{layer}_{i}.net15=0"
            )
    lines.extend([
        "ic " + " \\\n   ".join(icParts),
        "save bus_1 bus_2 bus_3 bus_4 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_w3 sweep param=w_l3 values=[{w3Str}] {{",
        "    tran tran stop=30n skipdc=yes maxstep=3p outputstart=5n strobeperiod=3p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        wL3 = wL3List[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 5.0e-9, 30.0e-9)
        edges, freqs = {}, {}
        for layer in range(1, 5):
            tu, vu = resampleUniform(tAll, sig[f"bus_{layer}"], 5.0e-9, 30.0e-9, 3.0e-12)
            el, _, _, _, trGhz, _, _, _ = extractCyclesStrict(tu, vu, minSwing=max(0.04, 0.08 * vdd))
            edges[layer] = el
            freqs[layer] = trGhz
        row = {
            "sample_id": f"{tag}_w3_{idx:02d}",
            "exp_group": expGroup,
            "arch": arch,
            "vdd_V": vdd,
            "v_stim_in_V": vStimIn,
            "w_L2_V": wL2,
            "w_L3_V": wL3,
            "f_L1_GHz": round(freqs[1], 4),
            "f_L2_GHz": round(freqs[2], 4),
            "f_L3_GHz": round(freqs[3], 4),
            "f_L4_GHz": round(freqs[4], 4),
            "p_total_uW": round(pUw, 3),
        }
        for a, b in ((1, 2), (2, 3), (3, 4), (1, 3), (2, 4), (1, 4)):
            _, _, pb, rl, _, _ = computePlvAndPhase(edges[a], edges[b], 5.5e-9, 29.5e-9, nGrid=1600)
            row[f"plv_L{a}L{b}"] = round(pb, 4)
            row[f"rat_L{a}L{b}"] = rl
        rows.append(row)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC5scShilDisjointRoutingShard(args):
    """Global 2:1 SHIL VDD clocked disjoint routing and Ising phase binding.

    L1: XA (0 deg) and XB (180 deg via +7.6 ps stagger) on 2:1 SHIL VDD (131.2 GHz).
    L2: AC-coupled relays XRA (wRa) and XRB (wRb) bridge A/B to XC via 0.8 fF capacitors.
    L3: Disjoint target XC tested from both 0 deg and 180 deg initial phase.
    """
    initTag, dlyCPs, cfgBatch, chunkOffset, workRoot, wfDir = args
    fShil = 131.2  # 2 * 65.6 GHz
    rows = []
    for cid, (wRa, wRb) in enumerate(cfgBatch):
        gcid = chunkOffset + cid
        tag = f"c5sc_{initTag}_c{gcid:02d}"
        shardDir = os.path.join(workRoot, tag)
        scs = "\n".join([
            f"// C5s_c Global 2:1 SHIL Disjoint Routing | {tag} w_RA={wRa} w_RB={wRb}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD_DC (vdd_m 0)    vsource dc=0.90 type=dc",
            f"V_VDD_AC (vdd_r vdd_m) vsource type=sine sinedc=0 ampl=0.06 freq={fShil:.3f}G delay=2.4n",
            "V_BIAS   (vbias 0)    vsource dc=0.50 type=dc",
            f"V_WL     (wl 0)       vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            # Sources A (0 deg) and B (180 deg via +7.6 ps stagger)
            "V_STA    (st_a 0)     vsource type=pulse val0=0 val1=0.90 delay=2.5000n rise=2p fall=2p width=30n period=100n",
            "V_STB    (st_b 0)     vsource type=pulse val0=0 val1=0.90 delay=2.5076n rise=2p fall=2p width=30n period=100n",
            # Target C bias through 3k resistor to allow AC capacitive injection
            f"V_STC0   (st_c0 0)    vsource type=pulse val0=0 val1=0.90 delay={2.5000 + dlyCPs * 1e-3:.6f}n rise=2p fall=2p width=30n period=100n",
            "R_BIAS_C (st_c0 st_c) resistor r=3k",
            # L2 relay DC bias through 3k resistor (wR=0 gates the relay off)
            "V_STR0   (st_r0 0)    vsource type=pulse val0=0 val1=0.90 delay=2.5038n rise=2p fall=2p width=30n period=100n",
            "R_BIAS_RA (st_r0 st_ra) resistor r=3k",
            "R_BIAS_RB (st_r0 st_rb) resistor r=3k",
            "C_IN_A   (out_a st_ra) capacitor c=0.8f",
            "C_IN_B   (out_b st_rb) capacitor c=0.8f",
            "V_BL_SRC (bl_src 0)   vsource dc=0.90 type=dc",
            f"V_BL_RA  (bl_ra 0)    vsource dc={wRa:.4f} type=dc",
            f"V_BL_RB  (bl_rb 0)    vsource dc={wRb:.4f} type=dc",
            "XA   (vdd_r 0 st_a  bl_src wl vbias out_a  cap_a  vg_a  n1_a)  larsh_cell",
            "XB   (vdd_r 0 st_b  bl_src wl vbias out_b  cap_b  vg_b  n1_b)  larsh_cell",
            "XRA  (vdd_r 0 st_ra bl_ra  wl vbias out_ra cap_ra vg_ra n1_ra) larsh_cell",
            "XRB  (vdd_r 0 st_rb bl_rb  wl vbias out_rb cap_rb vg_rb n1_rb) larsh_cell",
            "C_RA (out_ra st_c) capacitor c=0.8f",
            "C_RB (out_rb st_c) capacitor c=0.8f",
            "XC   (vdd_r 0 st_c  bl_src wl vbias out_c  cap_c  vg_c  n1_c)  larsh_cell",
            "ic out_a=0 out_b=0 out_ra=0 out_rb=0 out_c=0",
            "save out_a out_b out_c V_VDD_DC:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=18n skipdc=yes maxstep=2p outputstart=6n strobeperiod=2p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(shardDir, scs)
        for sig in iterNutasciiBlocks(rawPath):
            tAll = sig["time"]
            pUw = computePowerUw(tAll, 0.90, sig["V_VDD_DC:p"], 6.0e-9, 18.0e-9)
            ed, fr = {}, {}
            for nm in ("out_a", "out_b", "out_c"):
                tu, vu = resampleUniform(tAll, sig[nm], 6.0e-9, 18.0e-9, 2.0e-12)
                el, _, _, _, trGhz, _, _, _ = extractCyclesStrict(tu, vu, minSwing=0.10)
                ed[nm] = el
                fr[nm] = trGhz
            pAb, dAb, _, _, _, _ = computePlvAndPhase(ed["out_a"], ed["out_b"], 6.5e-9, 17.5e-9, nGrid=1200)
            pAc, dAc, _, _, _, _ = computePlvAndPhase(ed["out_a"], ed["out_c"], 6.5e-9, 17.5e-9, nGrid=1200)
            pBc, dBc, _, _, _, _ = computePlvAndPhase(ed["out_b"], ed["out_c"], 6.5e-9, 17.5e-9, nGrid=1200)

            if pAc > 0.85 and abs(dAc) < 45.0:
                bound = "A_inphase"
            elif pBc > 0.85 and abs(dBc) < 45.0:
                bound = "B_inphase"
            else:
                bound = "other"

            rows.append({
                "sample_id": tag,
                "init_C_tag": initTag,
                "w_RA_V": wRa,
                "w_RB_V": wRb,
                "f_A_GHz": round(fr["out_a"], 4),
                "f_B_GHz": round(fr["out_b"], 4),
                "f_C_GHz": round(fr["out_c"], 4),
                "plv_AB": round(pAb, 4),
                "dphi_AB_deg": round(dAb, 2),
                "plv_AC": round(pAc, 4),
                "dphi_AC_deg": round(dAc, 2),
                "plv_BC": round(pBc, 4),
                "dphi_BC_deg": round(dBc, 2),
                "bound_target": bound,
                "p_total_uW": round(pUw, 3),
            })
            if wfDir and initTag == "init180" and ((wRa == 0.90 and wRb == 0.00) or (wRa == 0.00 and wRb == 0.90)):
                tw, wa = resampleUniform(tAll, sig["out_a"], 14.0e-9, 14.2e-9, 1.0e-12)
                _, wbTr = resampleUniform(tAll, sig["out_b"], 14.0e-9, 14.2e-9, 1.0e-12)
                _, wcTr = resampleUniform(tAll, sig["out_c"], 14.0e-9, 14.2e-9, 1.0e-12)
                lbl = "routeA" if wRa > wRb else "routeB"
                saveTraceCsv(
                    os.path.join(wfDir, f"wf_c5s_shil_{lbl}.csv"),
                    {"time_s": tw, "out_a_V": wa, "out_b_V": wbTr, "out_c_V": wcTr},
                )
        shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# C6 supplement: subthreshold control, 3*f0 zoom, pulse rate, RMS shapes, Jeffress, envelope

c6saFields = [
    "sample_id", "sweep_type", "v_dc_V", "w_dram_V", "a_in_V", "f_in_GHz",
    "spike_count", "n_full_spikes", "true_rate_GHz", "full_rate_GHz",
    "v_swing_V", "v_rms_ac_V", "plv_to_in", "p_avg_uW",
]

c6sbFields = [
    "sample_id", "duty_mode", "w_dram_V", "f_pulse_GHz", "pw_ps", "duty_frac",
    "true_rate_L1_GHz", "sw_L1_V", "true_rate_L2_GHz", "sw_L2_V", "n_full_L2", "p_avg_uW",
]

c6scFields = [
    "sample_id", "shape", "v_dc_V", "f_in_GHz",
    "v_in_mean_V", "v_in_rms_ac_V", "spike_count", "n_full_spikes",
    "true_rate_GHz", "p90_burst_GHz", "v_swing_V", "p_avg_uW",
]

c6sdFields = [
    "sample_id", "w0_V", "w1_V", "f_in_GHz", "lag_ps",
    "true_rate_bus1_GHz", "sw_bus1_V", "true_rate_bus2_GHz", "sw_bus2_V", "n_full_bus2", "p_total_uW",
]

c6seFields = [
    "sample_id", "topo", "v_dc_V", "f_sub_GHz", "f_env_GHz",
    "f_out_GHz", "sw_out_V", "env_resp_V", "fm_resp_GHz", "fm_r2_env", "p_avg_uW",
]


def runC6saAcZoomShard(args):
    """Subthreshold control (aIn=0) and 0.5 GHz zoom on 3*f0(w) 1:3 parametric resonance."""
    sweepType, vDc, wDram, aIn, fList, workRoot = args
    tag = f"c6sa_{sweepType}_dc{vDc:.2f}_w{wDram:.2f}_a{aIn:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    fStr = " ".join(f"{f:.2f}G" for f in fList)

    scs = "\n".join([
        f"// C6s_a Subthreshold & 3*f0 Zoom | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters f_in={fList[0]:.2f}G",
        subcktDef,
        "V_VDD   (vdd_r 0)    vsource dc=0.90 type=dc",
        "V_BIAS  (vbias 0)    vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)       vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL    (bl 0)       vsource dc={wDram:.4f} type=dc",
        f"V_ST_DC (st_m 0)     vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_ST_AC (stim st_m)  vsource type=sine sinedc=0 ampl={aIn:.4f} freq=f_in delay=3.0n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_f sweep param=f_in values=[{fStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=1.5p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        fIn = fList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
        tu, vu = resampleUniform(tAll, sig["vout"], 4.0e-9, 10.0e-9, 1.5e-12)
        sw = max(vu) - min(vu)
        mv = sum(vu) / len(vu)
        vRmsAc = math.sqrt(sum((x - mv) ** 2 for x in vu) / len(vu))
        edges, _, _, _, trueRate, nFull, fullRate, _ = extractCyclesStrict(
            tu, vu, minSwing=0.04, fullSwingThresh=0.40
        )
        plv = (
            abs(sum(cmath.exp(1j * 2.0 * math.pi * (fIn * 1e9) * (tr - 3.0e-9)) for tr in edges) / len(edges))
            if len(edges) >= 5
            else 0.0
        )
        rows.append({
            "sample_id": f"{tag}_f{idx:02d}",
            "sweep_type": sweepType,
            "v_dc_V": vDc,
            "w_dram_V": wDram,
            "a_in_V": aIn,
            "f_in_GHz": fIn,
            "spike_count": len(edges),
            "n_full_spikes": nFull,
            "true_rate_GHz": round(trueRate, 4),
            "full_rate_GHz": round(fullRate, 4),
            "v_swing_V": round(sw, 4),
            "v_rms_ac_V": round(vRmsAc, 4),
            "plv_to_in": round(plv, 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6sbCleanPulseShard(args):
    """Overlap-free 5 ps pulse-rate sweep: constant width (5 ps) vs constant duty (25%)."""
    dutyMode, wDram, fList, workRoot = args
    tag = f"c6sb_{dutyMode}_w{wDram:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    rows = []
    for idx, fP in enumerate(fList):
        periodPs = 1000.0 / fP
        edgePs = 1.0
        if dutyMode == "const_pw5p":
            pwPs = 5.0
            dutyFrac = (pwPs + edgePs) / periodPs
        else:
            pwPs = max(1.0, 0.25 * periodPs - edgePs)
            dutyFrac = (pwPs + edgePs) / periodPs
        sdI = os.path.join(shardDir, f"f{idx:02d}")
        scs = "\n".join([
            f"// C6s_b Clean Pulse Rate | {tag} f={fP}GHz",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            f"V_BL   (bl 0)    vsource dc={wDram:.4f} type=dc",
            f"V_STIM (stim 0)  vsource type=pulse val0=0 val1=0.90 delay=3.0n rise={edgePs:.2f}p fall={edgePs:.2f}p width={pwPs:.3f}p period={periodPs:.3f}p",
            "X1 (vdd_r 0 stim bl wl vbias out1 cap1 vg1 n1_1) larsh_cell",
            "X2 (vdd_r 0 out1 bl wl vbias out2 cap2 vg2 n1_2) larsh_cell",
            "ic out1=0 out2=0 cap1=0 cap2=0 vg1=0 vg2=0 n1_1=0 n1_2=0",
            "save out1 out2 V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=10n skipdc=yes maxstep=1.5p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(sdI, scs)
        for sig in iterNutasciiBlocks(rawPath):
            tAll = sig["time"]
            pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
            tu, v1 = resampleUniform(tAll, sig["out1"], 4.0e-9, 10.0e-9, 1.5e-12)
            _, v2 = resampleUniform(tAll, sig["out2"], 4.0e-9, 10.0e-9, 1.5e-12)
            _, _, _, _, r1, _, _, _ = extractCyclesStrict(tu, v1, minSwing=0.05)
            _, _, _, _, r2, nf2, _, _ = extractCyclesStrict(tu, v2, minSwing=0.05, fullSwingThresh=0.40)
            rows.append({
                "sample_id": f"{tag}_f{idx:02d}",
                "duty_mode": dutyMode,
                "w_dram_V": wDram,
                "f_pulse_GHz": fP,
                "pw_ps": round(pwPs, 3),
                "duty_frac": round(dutyFrac, 4),
                "true_rate_L1_GHz": round(r1, 4),
                "sw_L1_V": round(max(v1) - min(v1), 4),
                "true_rate_L2_GHz": round(r2, 4),
                "sw_L2_V": round(max(v2) - min(v2), 4),
                "n_full_L2": nf2,
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6scExactRmsShapeShard(args):
    """RMS-calibrated (sigma = 0.141421 V, mean = vDc) 5-shape selectivity at 0.5 ps strobe.

    Uses analytical trapezoid variance: Var(u) = duty * (1 - duty) - (tr + tf) / (6 * T).
    """
    shape, vDc, fList, workRoot = args
    sigma = 0.2000 / math.sqrt(2.0)
    tag = f"c6sc_{shape}_dc{vDc:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    rows = []

    for idx, fIn in enumerate(fList):
        periodNs = 1.0 / fIn
        sdI = os.path.join(shardDir, f"f{idx:02d}")
        if shape == "sine":
            srcLine = f"V_AC (stim st_m) vsource type=sine sinedc=0 ampl=0.200000 freq={fIn:.3f}G delay=3.0n"
        elif shape == "square50":
            duty = 0.50
            tr = tf = 0.03 * periodNs
            wHi = duty * periodNs - tr
            varU = duty * (1.0 - duty) - (tr + tf) / (6.0 * periodNs)
            dv = sigma / math.sqrt(varU)
            v0, v1 = -duty * dv, (1.0 - duty) * dv
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0={v0:.6f} val1={v1:.6f} delay=3.0n rise={tr:.6f}n fall={tf:.6f}n width={wHi:.6f}n period={periodNs:.6f}n"
        elif shape == "spike15":
            duty = 0.15
            tr = tf = 0.02 * periodNs
            wHi = duty * periodNs - tr
            varU = duty * (1.0 - duty) - (tr + tf) / (6.0 * periodNs)
            dv = sigma / math.sqrt(varU)
            v0, v1 = -duty * dv, (1.0 - duty) * dv
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0={v0:.6f} val1={v1:.6f} delay=3.0n rise={tr:.6f}n fall={tf:.6f}n width={wHi:.6f}n period={periodNs:.6f}n"
        elif shape == "saw_rise":
            tr = 0.95 * periodNs
            tf = 0.04 * periodNs
            wHi = 0.005 * periodNs
            duty = (wHi + 0.5 * (tr + tf)) / periodNs
            varU = duty * (1.0 - duty) - (tr + tf) / (6.0 * periodNs)
            dv = sigma / math.sqrt(varU)
            v0, v1 = -duty * dv, (1.0 - duty) * dv
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0={v0:.6f} val1={v1:.6f} delay=3.0n rise={tr:.6f}n fall={tf:.6f}n width={wHi:.6f}n period={periodNs:.6f}n"
        elif shape == "saw_fall":
            tr = 0.04 * periodNs
            tf = 0.95 * periodNs
            wHi = 0.005 * periodNs
            duty = (wHi + 0.5 * (tr + tf)) / periodNs
            varU = duty * (1.0 - duty) - (tr + tf) / (6.0 * periodNs)
            dv = sigma / math.sqrt(varU)
            v0, v1 = -duty * dv, (1.0 - duty) * dv
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0={v0:.6f} val1={v1:.6f} delay=3.0n rise={tr:.6f}n fall={tf:.6f}n width={wHi:.6f}n period={periodNs:.6f}n"
        else:
            raise ValueError(shape)

        scs = "\n".join([
            f"// C6s_c Exact-RMS Shape | {shape} f={fIn}GHz",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD   (vdd_r 0)  vsource dc=0.90 type=dc",
            "V_BIAS  (vbias 0)  vsource dc=0.50 type=dc",
            f"V_WL    (wl 0)     vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL    (bl 0)     vsource dc=0.70 type=dc",
            f"V_ST_DC (st_m 0)   vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            srcLine,
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout stim V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=10n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(sdI, scs)
        for sig in iterNutasciiBlocks(rawPath):
            tAll = sig["time"]
            pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
            tu, vu = resampleUniform(tAll, sig["vout"], 4.0e-9, 10.0e-9, 0.5e-12)
            _, su = resampleUniform(tAll, sig["stim"], 4.0e-9, 10.0e-9, 0.5e-12)
            sMean = sum(su) / len(su)
            sRmsAc = math.sqrt(sum((x - sMean) ** 2 for x in su) / len(su))
            edges, _, _, _, trueRate, nFull, _, p90B = extractCyclesStrict(
                tu, vu, minSwing=0.04, fullSwingThresh=0.40
            )
            rows.append({
                "sample_id": f"{tag}_f{idx:02d}",
                "shape": shape,
                "v_dc_V": vDc,
                "f_in_GHz": fIn,
                "v_in_mean_V": round(sMean, 5),
                "v_in_rms_ac_V": round(sRmsAc, 5),
                "spike_count": len(edges),
                "n_full_spikes": nFull,
                "true_rate_GHz": round(trueRate, 4),
                "p90_burst_GHz": round(p90B, 4),
                "v_swing_V": round(max(vu) - min(vu), 4),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6sdJeffressDelayShard(args):
    """Full-rail programmable Jeffress picosecond delay line.

    Two active L1 neurons (w0=0.90 V, w1 swept) and two silent contenders drive bus_1
    into four L2 neurons driving bus_2 across symmetric lag steps in [-12, +12] ps.
    """
    w1, lagPsList, workRoot = args
    w0 = 0.90
    fIn = 20.0
    periodPs = 50.0
    pwPs = 15.0
    tag = f"c6sd_w1_{w1:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    lagStr = " ".join(f"{lp:.2f}p" for lp in lagPsList)

    lines = [
        f"// C6s_d Full-Rail Jeffress Delay Line | w0={w0} w1={w1}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters lag_t={lagPsList[0]:.2f}p",
        "parameters dly_0=3.02n",
        "parameters dly_1=3.02n+lag_t",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL0  (bl0 0)   vsource dc={w0:.4f} type=dc",
        f"V_BL1  (bl1 0)   vsource dc={w1:.4f} type=dc",
        "V_BLD  (bld 0)   vsource dc=0.85 type=dc",
        f"V_S0   (st0 0)   vsource type=pulse val0=0 val1=0.90 delay=dly_0 rise=1.5p fall=1.5p width={pwPs:.2f}p period={periodPs:.2f}p",
        f"V_S1   (st1 0)   vsource type=pulse val0=0 val1=0.90 delay=dly_1 rise=1.5p fall=1.5p width={pwPs:.2f}p period={periodPs:.2f}p",
        "XL1_0 (vdd_r 0 st0   bl0 wl vbias bus_1 c10 vg10 n10) larsh_cell",
        "XL1_1 (vdd_r 0 st1   bl1 wl vbias bus_1 c11 vg11 n11) larsh_cell",
        "XL1_2 (vdd_r 0 0     bld wl vbias bus_1 c12 vg12 n12) larsh_cell",
        "XL1_3 (vdd_r 0 0     bld wl vbias bus_1 c13 vg13 n13) larsh_cell",
        "XL2_0 (vdd_r 0 bus_1 bld wl vbias bus_2 c20 vg20 n20) larsh_cell",
        "XL2_1 (vdd_r 0 bus_1 bld wl vbias bus_2 c21 vg21 n21) larsh_cell",
        "XL2_2 (vdd_r 0 bus_1 bld wl vbias bus_2 c22 vg22 n22) larsh_cell",
        "XL2_3 (vdd_r 0 bus_1 bld wl vbias bus_2 c23 vg23 n23) larsh_cell",
        "ic bus_1=0 bus_2=0",
        "save bus_1 bus_2 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_lag sweep param=lag_t values=[{lagStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ]
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        lp = lagPsList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
        tu, b1 = resampleUniform(tAll, sig["bus_1"], 4.0e-9, 10.0e-9, 2.0e-12)
        _, b2 = resampleUniform(tAll, sig["bus_2"], 4.0e-9, 10.0e-9, 2.0e-12)
        _, _, _, _, r1, _, _, _ = extractCyclesStrict(tu, b1, minSwing=0.06)
        _, _, _, _, r2, nf2, _, _ = extractCyclesStrict(tu, b2, minSwing=0.06, fullSwingThresh=0.40)
        rows.append({
            "sample_id": f"{tag}_l{idx:02d}",
            "w0_V": w0,
            "w1_V": w1,
            "f_in_GHz": fIn,
            "lag_ps": lp,
            "true_rate_bus1_GHz": round(r1, 4),
            "sw_bus1_V": round(max(b1) - min(b1), 4),
            "true_rate_bus2_GHz": round(r2, 4),
            "sw_bus2_V": round(max(b2) - min(b2), 4),
            "n_full_bus2": nf2,
            "p_total_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6seAliasfreeEnvShard(args):
    """Alias-free envelope-rate sweep: fSub = 10 GHz (< fCarrier/4), fEnv = 0.2..4.0 GHz."""
    topo, vDc, fEnvList, workRoot = args
    fSub = 10.0
    tag = f"c6se_{topo}_dc{vDc:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    fStr = " ".join(f"{f:.3f}G" for f in fEnvList)

    lines = [
        f"// C6s_e Alias-Free Envelope Rate | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters f_env={fEnvList[0]:.3f}G",
        f"parameters f_lsb={fSub:.3f}G-f_env",
        f"parameters f_usb={fSub:.3f}G+f_env",
        subcktDef,
        "V_VDD  (vdd_r 0)   vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0)   vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)      vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)      vsource dc=0.90 type=dc",
        f"V_ST0  (st_0 0)    vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_CAR  (st_1 st_0) vsource type=sine sinedc=0 ampl=0.08 freq={fSub:.3f}G sinephase=90 delay=3.5n",
        "V_LSB  (st_2 st_1) vsource type=sine sinedc=0 ampl=0.04 freq=f_lsb sinephase=90 delay=3.5n",
        "V_USB  (stim st_2) vsource type=sine sinedc=0 ampl=0.04 freq=f_usb sinephase=90 delay=3.5n",
        "X1 (vdd_r 0 stim bl wl vbias out1 cap1 vg1 n1_1) larsh_cell",
    ]
    if topo == "relay_2layer":
        lines.extend([
            "X2 (vdd_r 0 out1 bl wl vbias out2 cap2 vg2 n1_2) larsh_cell",
            "ic out1=0 out2=0",
            "save out1 out2 V_VDD:p",
        ])
    else:
        lines.extend([
            "ic out1=0",
            "save out1 V_VDD:p",
        ])
    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_fe sweep param=f_env values=[{fStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=1.5p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    outKey = "out2" if topo == "relay_2layer" else "out1"
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        fe = fEnvList[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vo = resampleUniform(sig["time"], sig[outKey], 4.0e-9, 14.0e-9, 1.5e-12)
        _, tPk, envPp, (tFr, fInst), _, _, _, _ = extractCyclesStrict(tu, vo, minSwing=0.04)
        freqsHz = [fe * 1e9, fSub * 1e9, (fSub - fe) * 1e9, (fSub + fe) * 1e9]
        fDc, fAmps, _, _, r2All, _ = fitMultiFreq(tFr, fInst, freqsHz)
        _, eAmps, _, _, _, _ = fitMultiFreq(tPk, envPp, freqsHz)
        rows.append({
            "sample_id": f"{tag}_fe{idx:02d}",
            "topo": topo,
            "v_dc_V": vDc,
            "f_sub_GHz": fSub,
            "f_env_GHz": fe,
            "f_out_GHz": round(fDc, 4),
            "sw_out_V": round(max(vo) - min(vo), 4),
            "env_resp_V": round(eAmps[0], 5),
            "fm_resp_GHz": round(fAmps[0], 4),
            "fm_r2_env": round(r2All, 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# Campaign orchestrators

def runC4Supp(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    tmp = os.path.join(workRoot, "c4s")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    profs = [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 0.6, 0.85, 0.45, 0.9, 0.55, 0.75, 0.65],
    ]
    t4a = [
        (k, pid, profs[pid][:k], [0.008, 0.015, 0.025, 0.040, 0.060], tmp, wfDir)
        for k in (2, 3, 4, 5, 6, 7, 8)
        for pid in (0, 1)
    ]
    aSigned = [-0.10, -0.06, 0.06, 0.10]
    t4b = [(a1, aSigned, tmp) for a1 in aSigned]
    t4c = [(tmp, wfDir)]

    nSh = len(t4a) + len(t4b) + len(t4c)
    print(f"C4 supplement: {nSh} shards (90 runs) on {workers} workers", flush=True)
    r4a, r4b, r4c = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in t4a:
            futs[ex.submit(runC4saHighresFdmShard, tk)] = "a"
        for tk in t4b:
            futs[ex.submit(runC4sbSigned4quadShard, tk)] = "b"
        for tk in t4c:
            futs[ex.submit(runC4scDualPayloadShard, tk)] = "c"
        for fut in as_completed(futs):
            k = futs[fut]
            res = fut.result()
            if k == "a":
                r4a.extend(res)
            elif k == "b":
                r4b.extend(res)
            else:
                r4c.extend(res)

    r4a.sort(key=lambda r: (r["k_tones"], r["profile_id"], r["amp_scale_V"]))
    r4b.sort(key=lambda r: (r["a1_signed_V"], r["a2_signed_V"]))
    writeCsv(os.path.join(outDir, "c4s_a_highres_fdm.csv"), c4saFields, r4a)
    writeCsv(os.path.join(outDir, "c4s_b_signed_4quad_mixing.csv"), c4sbFields, r4b)
    writeCsv(os.path.join(outDir, "c4s_c_dual_payload.csv"), c4scFields, r4c)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"C4 supplement complete ({len(r4a) + len(r4b) + len(r4c)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC5Supp(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wEff = min(workers, 28)
    wfDir = os.path.join(outDir, "waveforms")
    tmp = os.path.join(workRoot, "c5s")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    wbChunks = [
        [0.64, 0.65, 0.66, 0.67],
        [0.68, 0.69, 0.70, 0.71, 0.72],
        [0.73, 0.74, 0.75, 0.76],
    ]
    t5a = [
        (topo, vdd, cid, ch, tmp, wfDir)
        for (topo, vdd) in (("shared_bus", 0.90), ("shared_bus", 0.60), ("uncoupled_ctrl", 0.90))
        for cid, ch in enumerate(wbChunks)
    ]

    t5b = [
        ("audit_coinc", "FF", 0.60, 0.60, 0.75, [0.45, 0.75], tmp),
        ("audit_locks", "FF", 0.60, 0.60, 0.65, [0.45, 0.65], tmp),
        ("audit_1to2", "FF", 0.90, 0.90, 0.50, [0.55, 0.65, 0.75, 0.90], tmp),
        ("audit_rec", "REC", 0.60, 0.60, 0.90, [0.45, 0.75], tmp),
        # Frequency-matched chain: L1 stim=0.50 V (~26 GHz), aligned with L2/L3 band
        ("fmatch_chain", "FF", 0.90, 0.50, 0.00, [0.70], tmp),
        ("fmatch_chain", "FF", 0.90, 0.50, 0.50, [0.55, 0.70, 0.85], tmp),
        ("fmatch_chain", "FF", 0.90, 0.50, 0.65, [0.55, 0.70, 0.85], tmp),
        ("fmatch_chain", "FF", 0.90, 0.50, 0.85, [0.55, 0.70, 0.85], tmp),
    ]

    shilCfgs = [
        (0.00, 0.00),
        (0.90, 0.00),
        (0.00, 0.90),
        (0.75, 0.00),
        (0.00, 0.75),
        (0.90, 0.45),
        (0.90, 0.60),
        (0.90, 0.75),
        (0.75, 0.90),
        (0.60, 0.90),
        (0.45, 0.90),
        (0.90, 0.90),
    ]
    t5c = []
    for initTag, dlyPs in (("init0", 0.0), ("init180", 7.62)):
        for off in range(0, len(shilCfgs), 4):
            t5c.append((initTag, dlyPs, shilCfgs[off : off + 4], off, tmp, wfDir))

    nSh = len(t5a) + len(t5b) + len(t5c)
    print(f"C5 supplement: {nSh} shards (83 runs, 25 ns windows) on {wEff} workers", flush=True)
    r5a, r5b, r5c = [], [], []
    with ProcessPoolExecutor(max_workers=wEff) as ex:
        futs = {}
        for tk in t5a:
            futs[ex.submit(runC5saStaggeredSharedBusShard, tk)] = "a"
        for tk in t5b:
            futs[ex.submit(runC5sbLongwin4x4Shard, tk)] = "b"
        for tk in t5c:
            futs[ex.submit(runC5scShilDisjointRoutingShard, tk)] = "c"
        done = 0
        for fut in as_completed(futs):
            k = futs[fut]
            res = fut.result()
            if k == "a":
                r5a.extend(res)
            elif k == "b":
                r5b.extend(res)
            else:
                r5c.extend(res)
            done += 1
            if done % 6 == 0 or done == nSh:
                print(f"  [C5_SUPP] {done}/{nSh} shards done | {time.time() - t0:.1f}s", flush=True)

    r5a.sort(key=lambda r: (r["topo"], r["vdd_V"], r["w_B_V"]))
    r5b.sort(key=lambda r: (r["exp_group"], r["arch"], r["vdd_V"], r["w_L2_V"], r["w_L3_V"]))
    r5c.sort(key=lambda r: (r["init_C_tag"], r["w_RA_V"], r["w_RB_V"]))
    writeCsv(os.path.join(outDir, "c5s_a_staggered_shared_bus.csv"), c5saFields, r5a)
    writeCsv(os.path.join(outDir, "c5s_b_longwin_4x4_audit.csv"), c5sbFields, r5b)
    writeCsv(os.path.join(outDir, "c5s_c_shil_disjoint_routing.csv"), c5scFields, r5c)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"C5 supplement complete ({len(r5a) + len(r5b) + len(r5c)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC6Supp(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    tmp = os.path.join(workRoot, "c6s")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    fSubth = [float(4 + 2 * k) for k in range(29)]
    fZoom3 = [round(18.0 + 0.5 * k, 2) for k in range(25)]
    t6a = [
        ("subth_ctrl", 0.28, 0.80, 0.00, [10.0, 26.0], tmp),
        ("subth_ctrl", 0.31, 0.80, 0.00, [10.0, 26.0], tmp),
        ("subth_ac", 0.28, 0.80, 0.08, fSubth, tmp),
        ("subth_ac", 0.31, 0.80, 0.08, fSubth, tmp),
    ] + [
        ("zoom_3f0", 0.34, w, 0.14, fZoom3, tmp)
        for w in (0.55, 0.65, 0.75, 0.90)
    ]

    fPls = [float(4 + 4 * k) for k in range(20)]
    t6b = [
        (dm, w, fPls, tmp)
        for dm in ("const_pw5p", "const_duty25")
        for w in (0.48, 0.70)
    ]

    fSh = [5.0, 10.0, 20.0, 35.0, 40.0, 48.0, 56.0, 64.0]
    t6c = [
        (sh, vDc, fSh, tmp)
        for sh in ("sine", "square50", "spike15", "saw_rise", "saw_fall")
        for vDc in (0.36, 0.44)
    ]

    lagsPs = [float(-12 + k) for k in range(25)]
    t6d = [(w1, lagsPs, tmp) for w1 in (0.90, 0.80, 0.72, 0.65)]

    fEnv = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    t6e = [
        ("single", 0.65, fEnv, tmp),
        ("relay_2layer", 0.65, fEnv, tmp),
    ]

    nSh = len(t6a) + len(t6b) + len(t6c) + len(t6d) + len(t6e)
    print(f"C6 supplement: {nSh} shards (444 runs) on {workers} workers", flush=True)
    r6a, r6b, r6c, r6d, r6e = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in t6a:
            futs[ex.submit(runC6saAcZoomShard, tk)] = "a"
        for tk in t6b:
            futs[ex.submit(runC6sbCleanPulseShard, tk)] = "b"
        for tk in t6c:
            futs[ex.submit(runC6scExactRmsShapeShard, tk)] = "c"
        for tk in t6d:
            futs[ex.submit(runC6sdJeffressDelayShard, tk)] = "d"
        for tk in t6e:
            futs[ex.submit(runC6seAliasfreeEnvShard, tk)] = "e"
        done = 0
        for fut in as_completed(futs):
            k = futs[fut]
            res = fut.result()
            if k == "a":
                r6a.extend(res)
            elif k == "b":
                r6b.extend(res)
            elif k == "c":
                r6c.extend(res)
            elif k == "d":
                r6d.extend(res)
            else:
                r6e.extend(res)
            done += 1
            if done % 6 == 0 or done == nSh:
                print(f"  [C6_SUPP] {done}/{nSh} shards done | {time.time() - t0:.1f}s", flush=True)

    r6a.sort(key=lambda r: (r["sweep_type"], r["v_dc_V"], r["w_dram_V"], r["a_in_V"], r["f_in_GHz"]))
    r6b.sort(key=lambda r: (r["duty_mode"], r["w_dram_V"], r["f_pulse_GHz"]))
    r6c.sort(key=lambda r: (r["v_dc_V"], r["shape"], r["f_in_GHz"]))
    r6d.sort(key=lambda r: (r["w1_V"], r["lag_ps"]))
    r6e.sort(key=lambda r: (r["topo"], r["f_env_GHz"]))

    writeCsv(os.path.join(outDir, "c6s_a_subth_and_3f0_zoom.csv"), c6saFields, r6a)
    writeCsv(os.path.join(outDir, "c6s_b_clean_pulse_rate.csv"), c6sbFields, r6b)
    writeCsv(os.path.join(outDir, "c6s_c_exact_rms_shape.csv"), c6scFields, r6c)
    writeCsv(os.path.join(outDir, "c6s_d_jeffress_delay.csv"), c6sdFields, r6d)
    writeCsv(os.path.join(outDir, "c6s_e_aliasfree_env.csv"), c6seFields, r6e)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"C6 supplement complete ({len(r6a) + len(r6b) + len(r6c) + len(r6d) + len(r6e)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runSanity(workRoot: str):
    t0 = time.time()
    sTmp = os.path.join(workRoot, "sanity_w2s")
    shutil.rmtree(sTmp, ignore_errors=True)
    os.makedirs(sTmp, exist_ok=True)
    print("Wave 2 supplement sanity check", flush=True)

    r4a = runC4saHighresFdmShard((6, 1, [1.0, 0.6, 0.85, 0.45, 0.9, 0.55], [0.025], sTmp, None))[0]
    print(f"  [C4s_a 0.5ps 6-FDM] tone_R2={r4a['tone_r2']:.5f} | SINAD={r4a['sinad_dB']:.2f}dB | max_err={r4a['max_tone_err_pct']:.2f}%", flush=True)

    r4b = runC4sbSigned4quadShard((0.10, [0.10, -0.10], sTmp))
    print(f"  [C4s_b 4-Quad Mix ] (+,+)->{r4b[0]['df_diff_signed_GHz']:+.3f} GHz | (+,-)->{r4b[1]['df_diff_signed_GHz']:+.3f} GHz", flush=True)

    r5a = runC5saStaggeredSharedBusShard(("shared_bus", 0.90, 0, [0.70], sTmp, None))[0]
    print(f"  [C5s_a StaggerBus ] df={r5a['df_AB_GHz']:+.5f} GHz | PLV={r5a['plv11_AB']:.4f} | dphi={r5a['dphi_11_deg']:+.1f} deg", flush=True)

    r5c = runC5scShilDisjointRoutingShard(("init180", 7.62, [(0.90, 0.00)], 0, sTmp, None))[0]
    print(f"  [C5s_c SHIL Route ] init180 w_RA=0.9 -> bound={r5c['bound_target']} (dphi_AC={r5c['dphi_AC_deg']:+.1f} deg, PLV_AC={r5c['plv_AC']:.3f})", flush=True)

    r6cSp = runC6scExactRmsShapeShard(("spike15", 0.44, [40.0], sTmp))[0]
    r6cSr = runC6scExactRmsShapeShard(("saw_rise", 0.44, [40.0], sTmp))[0]
    print(f"  [C6s_c Exact RMS  ] spike15 RMS={r6cSp['v_in_rms_ac_V']:.5f}V (mean={r6cSp['v_in_mean_V']:.5f}) | saw_rise RMS={r6cSr['v_in_rms_ac_V']:.5f}V", flush=True)

    r6d = runC6sdJeffressDelayShard((0.72, [-4.0, 0.0, 4.0], sTmp))
    print(f"  [C6s_d Jeffress   ] w1=0.72: lag(-4,0,+4ps) -> bus2 sw=({r6d[0]['sw_bus2_V']:.2f},{r6d[1]['sw_bus2_V']:.2f},{r6d[2]['sw_bus2_V']:.2f})V", flush=True)

    shutil.rmtree(sTmp, ignore_errors=True)
    print(f"Wave 2 supplement sanity passed in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Wave 2 supplement Spectre worker")
    ap.add_argument("--mode", choices=["sanity", "c4s", "c5s", "c6s", "all"], required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--outDir", "--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--workRoot", "--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanity(args.workRoot)
    elif args.mode == "c4s":
        runC4Supp(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c5s":
        runC5Supp(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c6s":
        runC6Supp(args.outDir, args.workRoot, args.workers)
    elif args.mode == "all":
        runC4Supp(args.outDir, args.workRoot, args.workers)
        runC5Supp(args.outDir, args.workRoot, args.workers)
        runC6Supp(args.outDir, args.workRoot, args.workers)


if __name__ == "__main__":
    main()
