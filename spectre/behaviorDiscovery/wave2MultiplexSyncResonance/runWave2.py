#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Sharded Spectre worker for Wave 2 multiplexing, disjoint sync, and resonance (C4, C5, C6).

Uses Python 3.9+ stdlib only. Target PDK corner: 16 nm FinFET (TTMacro_MOS_MOSCAP).
  - C4: Simultaneous AM+FM, K=2..5 FDM multi-tone capacity, series-stacked tail and
        single-port nonlinear mixing, and AM-envelope wave self-demodulation.
  - C5: Neighboring and disjoint cross-layer weight-controlled sync (FF vs. REC),
        spatial routing switch, and mutual frequency pulling.
  - C6: Selective resonance (AC bandpass, pulse-rate ISI, equal-RMS 5-shape
        selectivity, 2-layer phase-coincidence delay, and envelope rate).
"""

from __future__ import annotations

import argparse
import cmath
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import os
import shutil
import subprocess
import time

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
    varNames, numVars, inVars, inVals, cols, buf = [], 0, False, False, None, []
    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Plotname:"):
                if cols is not None and varNames:
                    yield {name: cols[idx] for idx, name in enumerate(varNames)}
                varNames, numVars, inVars, inVals, cols, buf = [], 0, False, False, None, []
                continue
            if not inVals:
                if s.startswith("No. Variables:"):
                    numVars = int(s.split(":", 1)[1].strip())
                elif s.startswith("Variables:"):
                    inVars = True
                    rest = s.split("Variables:", 1)[1].strip()
                    if rest:
                        parts = rest.split()
                        if len(parts) >= 2:
                            varNames.append(parts[1])
                elif s.startswith("Values:"):
                    inVars, inVals = False, True
                    cols = [[] for _ in range(numVars)]
                elif inVars and len(varNames) < numVars:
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
                if len(buf) >= numVars:
                    for c in range(numVars):
                        cols[c].append(float(buf[c]))
                    buf = []
    if cols is not None and varNames:
        yield {name: cols[idx] for idx, name in enumerate(varNames)}


def resampleUniform(tList, vList, t0: float, t1: float, dt: float):
    numPts = int(round((t1 - t0) / dt)) + 1
    outT = [t0 + k * dt for k in range(numPts)]
    outV = [0.0] * numPts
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


def writeCsv(path: str, fieldNames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldNames)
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
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n]
        for j in range(i + 1, n):
            s -= aug[i][j] * x[j]
        x[i] = s / aug[i][i] if abs(aug[i][i]) > 1e-30 else 0.0
    return x


def fitMultiFreq(tPts, yPts, freqsHz: list[float]):
    """Simultaneous multi-tone OLS fit returning (dc, amps, phases, r2, rmsResid)."""
    m = len(tPts)
    kCnt = len(freqsHz)
    p = 1 + 2 * kCnt
    if m < p + 2 or kCnt == 0:
        dc = (sum(yPts) / m) if m > 0 else 0.0
        return dc, [0.0] * kCnt, [0.0] * kCnt, 0.0, 0.0

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    t0 = tPts[0]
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

    coeffs = _solveLinear(xtx, xty)
    dc = coeffs[0]
    amps = [math.hypot(coeffs[1 + 2 * j], coeffs[2 + 2 * j]) for j in range(kCnt)]
    phases = [math.atan2(coeffs[1 + 2 * j], coeffs[2 + 2 * j]) for j in range(kCnt)]

    meanY = sum(yPts) / m
    ssTot = sum((y - meanY) ** 2 for y in yPts)
    ssRes = 0.0
    for idx in range(m):
        dt = tPts[idx] - t0
        yHat = dc
        for j, w in enumerate(wList):
            ang = w * dt
            yHat += coeffs[1 + 2 * j] * math.cos(ang) + coeffs[2 + 2 * j] * math.sin(ang)
        err = yPts[idx] - yHat
        ssRes += err * err

    r2 = (1.0 - ssRes / ssTot) if ssTot > 1e-24 else 0.0
    rmsRes = math.sqrt(ssRes / m)
    return dc, amps, phases, r2, rmsRes


def extractCycles(tWin, vWin, minSwing: float = 0.03):
    """Per-cycle rising edges, peaks, valleys, envelope, and instantaneous frequency."""
    n = len(tWin)
    if n < 20:
        return [], [], [], [], [], ([], [])
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], [], [], ([], [])

    hyst = max(0.015, 0.08 * (vMaxAll - vMinAll))
    peaksIdx, valleysIdx = [], []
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
                peaksIdx.append(cmaxI)
                state = -1
                cminV, cminI = vi, i
            elif vi - cminV >= hyst:
                valleysIdx.append(cminI)
                state = 1
                cmaxV, cmaxI = vi, i
        elif state == 1:
            if vi >= cmaxV:
                cmaxV, cmaxI = vi, i
            elif cmaxV - vi >= hyst:
                peaksIdx.append(cmaxI)
                state = -1
                cminV, cminI = vi, i
        else:
            if vi <= cminV:
                cminV, cminI = vi, i
            elif vi - cminV >= hyst:
                valleysIdx.append(cminI)
                state = 1
                cmaxV, cmaxI = vi, i

    tRise, tPk, vPk, vVal, envPp = [], [], [], [], []
    pPtr = 0
    for viIdx in valleysIdx:
        while pPtr < len(peaksIdx) and peaksIdx[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= len(peaksIdx):
            break
        piIdx = peaksIdx[pPtr]
        vp, vv = vWin[piIdx], vWin[viIdx]
        if (vp - vv) < minSwing * 0.5:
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
        vPk.append(vp)
        vVal.append(vv)
        envPp.append(vp - vv)

    tFr, fInst = [], []
    for k in range(len(tRise) - 1):
        dtC = tRise[k + 1] - tRise[k]
        if dtC > 1e-13:
            tFr.append(0.5 * (tRise[k] + tRise[k + 1]))
            fInst.append(1.0 / (dtC * 1e9))
    return tRise, tPk, vPk, vVal, envPp, (tFr, fInst)


def phaseSeriesFromEdges(tEval, edges):
    """Piecewise-linear instantaneous phase phi(t) in radians interpolated from rising edges."""
    numEdges = len(edges)
    if numEdges < 4:
        return None
    out = []
    j = 0
    for tk in tEval:
        while j < numEdges - 2 and edges[j + 1] < tk:
            j += 1
        tA, tB = edges[j], edges[j + 1]
        frac = (tk - tA) / (tB - tA) if tB > tA else 0.0
        out.append(2.0 * math.pi * (j + frac))
    return out


def computeBestPlv(edgesA, edgesB, tStart: float, tEnd: float, numGrid: int = 1000):
    """Generalized pairwise PLV_{p:q} over small integer ratios in [tStart, tEnd]."""
    ea = [t for t in edgesA if tStart <= t <= tEnd]
    eb = [t for t in edgesB if tStart <= t <= tEnd]
    fa = (len(ea) - 1) / ((ea[-1] - ea[0]) * 1e9) if len(ea) >= 4 and ea[-1] > ea[0] else 0.0
    fb = (len(eb) - 1) / ((eb[-1] - eb[0]) * 1e9) if len(eb) >= 4 and eb[-1] > eb[0] else 0.0
    if len(ea) < 5 or len(eb) < 5:
        return 0.0, 0.0, "none", fa, fb

    tLo = max(ea[0], eb[0])
    tHi = min(ea[-1], eb[-1])
    if tHi <= tLo:
        return 0.0, 0.0, "none", fa, fb
    dt = (tHi - tLo) / (numGrid - 1)
    tEval = [tLo + k * dt for k in range(numGrid)]
    pa = phaseSeriesFromEdges(tEval, ea)
    pb = phaseSeriesFromEdges(tEval, eb)
    if pa is None or pb is None:
        return 0.0, 0.0, "none", fa, fb

    ratios = [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 1), (1, 3)]
    plv11 = 0.0
    bestPlv = 0.0
    bestLbl = "1:1"
    for p, q in ratios:
        z = sum(cmath.exp(1j * (p * pa[k] - q * pb[k])) for k in range(numGrid)) / numGrid
        val = abs(z)
        if p == 1 and q == 1:
            plv11 = val
        if val > bestPlv:
            bestPlv = val
            bestLbl = f"{p}:{q}"
    return plv11, bestPlv, bestLbl, fa, fb


def computePowerUw(tList, vddVal: float, iList, t0: float, t1: float):
    eJ, dur = 0.0, 0.0
    for k in range(len(tList) - 1):
        tA, tB = tList[k], tList[k + 1]
        if tB <= t0 or tA >= t1:
            continue
        dt = tB - tA
        eJ += 0.5 * (-vddVal * iList[k] - vddVal * iList[k + 1]) * dt
        dur += dt
    return (eJ / dur * 1e6) if dur > 0 else 0.0


# Campaign 4: single-neuron multi-component and envelope computation

c4aFields = [
    "sample_id", "f_fm_GHz", "f_am_GHz", "a_fm_V", "a_am_V",
    "f_carrier_GHz", "env_dc_V",
    "fm_sig_GHz", "fm_bleed_from_am_GHz", "fm_isolation_dB", "fm_r2",
    "am_sig_V", "am_bleed_from_fm_V", "am_isolation_dB", "am_r2",
    "p_avg_uW",
]

c4bFields = [
    "sample_id", "k_tones", "profile_id", "amp_scale_V", "f_carrier_GHz",
    "a_in_0", "a_in_1", "a_in_2", "a_in_3", "a_in_4",
    "df_rec_0", "df_rec_1", "df_rec_2", "df_rec_3", "df_rec_4",
    "tone_r2", "imd_max_GHz", "sinad_dB", "fm_total_r2", "p_avg_uW",
]

c4cMixFields = [
    "sample_id", "mix_mode", "a1_V", "a2_V", "a1_plus_a2_V", "a1_times_a2_V2",
    "f_carrier_GHz", "df_f1_GHz", "df_f2_GHz", "df_diff_GHz", "df_sum_GHz",
    "df_2f1_GHz", "df_2f2_GHz", "env_diff_V", "fm_r2", "p_avg_uW",
]

c4cEnvFields = [
    "sample_id", "v_dc_V", "f_sub_GHz", "f_env_GHz", "m_env",
    "f_carrier_GHz", "df_fenv_baseband_GHz", "df_fsub_GHz", "df_lsb_GHz", "df_usb_GHz",
    "env_fenv_baseband_V", "env_fsub_V", "fm_r2", "p_avg_uW",
]


def runC4aDualAmFmShard(args):
    """Orthogonal simultaneous AM (vbias) and FM (stim) on a single neuron."""
    fFm, fAm, aFm, aAmList, workRoot, wfDir = args
    tag = f"c4a_ffm{fFm:.1f}_fam{fAm:.1f}_afm{aFm:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    ampsStr = " ".join(f"{a:.4f}" for a in aAmList)

    scs = "\n".join([
        f"// C4a Orthogonal Dual-Channel AM+FM | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters a_am={aAmList[0]:.4f}",
        subcktDef,
        "V_VDD   (vdd_r 0)     vsource dc=0.90 type=dc",
        f"V_WL    (wl 0)        vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL    (bl 0)        vsource dc=0.90 type=dc",
        "V_ST_DC (st_m 0)      vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_ST_AC (stim st_m)   vsource type=sine sinedc=0 ampl={aFm:.4f} freq={fFm:.4f}G delay=3.5n",
        "V_VB_DC (vb_m 0)      vsource dc=0.50 type=dc",
        f"V_VB_AC (vbias vb_m)  vsource type=sine sinedc=0 ampl=a_am freq={fAm:.4f}G delay=3.5n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout stim vbias V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_am sweep param=a_am values=[{ampsStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    rows = []
    fListHz = [fFm * 1e9, fAm * 1e9, abs(fFm - fAm) * 1e9, (fFm + fAm) * 1e9]
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        aAm = aAmList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tU, vU = resampleUniform(tAll, sig["vout"], 4.0e-9, 14.0e-9, 2.0e-12)
        _, tPk, _, _, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.03)

        fDc, fAmps, _, fmR2, _ = fitMultiFreq(tFr, fInst, fListHz)
        eDc, eAmps, _, amR2, _ = fitMultiFreq(tPk, envPp, fListHz)

        fmSig, fmBleed = fAmps[0], fAmps[1]
        amBleed, amSig = eAmps[0], eAmps[1]
        fmIso = 20.0 * math.log10(max(fmSig, 1e-9) / max(fmBleed, 1e-9))
        amIso = 20.0 * math.log10(max(amSig, 1e-9) / max(amBleed, 1e-9))

        rows.append({
            "sample_id": f"{tag}_aam{idx:02d}",
            "f_fm_GHz": fFm,
            "f_am_GHz": fAm,
            "a_fm_V": aFm,
            "a_am_V": aAm,
            "f_carrier_GHz": round(fDc, 4),
            "env_dc_V": round(eDc, 4),
            "fm_sig_GHz": round(fmSig, 4),
            "fm_bleed_from_am_GHz": round(fmBleed, 5),
            "fm_isolation_dB": round(fmIso, 2),
            "fm_r2": round(fmR2, 4),
            "am_sig_V": round(amSig, 5),
            "am_bleed_from_fm_V": round(amBleed, 5),
            "am_isolation_dB": round(amIso, 2),
            "am_r2": round(amR2, 4),
            "p_avg_uW": round(pUw, 3),
        })
        if wfDir and abs(fFm - 1.0) < 1e-3 and abs(fAm - 1.7) < 1e-3 and abs(aFm - 0.08) < 1e-3 and abs(aAm - 0.15) < 1e-3:
            tw, vw = resampleUniform(tAll, sig["vout"], 4.0e-9, 8.0e-9, 2.0e-12)
            _, sw = resampleUniform(tAll, sig["stim"], 4.0e-9, 8.0e-9, 2.0e-12)
            _, bw = resampleUniform(tAll, sig["vbias"], 4.0e-9, 8.0e-9, 2.0e-12)
            saveTraceCsv(os.path.join(wfDir, "wf_c4a_dual_am_fm.csv"), {"time_s": tw, "vout_V": vw, "stim_V": sw, "vbias_V": bw})
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC4bFdmShard(args):
    """Multi-tone K=2..5 FDM capacity test using prime-cycle tones in a 10 ns window."""
    kTones, profId, weightsK, ampScales, workRoot, wfDir = args
    primesGhz = [0.7, 1.3, 2.3, 3.7, 5.3]
    tag = f"c4b_k{kTones}_p{profId}"
    shardDir = os.path.join(workRoot, tag)
    ampsStr = " ".join(f"{a:.4f}" for a in ampScales)

    lines = [
        f"// C4b Multi-Tone FDM K={kTones} profile={profId}",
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
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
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

    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        aSc = ampScales[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tU, vU = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 2.0e-12)
        _, _, _, _, _, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.03)

        fDc, ampsAll, _, r2Tot, rmsRes = fitMultiFreq(tFr, fInst, allHz)
        fAmps = ampsAll[:kTones]
        imdAmps = ampsAll[kTones:]

        inA = [aSc * weightsK[m] for m in range(kTones)]
        if kTones >= 2:
            mx = sum(inA) / kTones
            my = sum(fAmps) / kTones
            num = sum((inA[m] - mx) * (fAmps[m] - my) for m in range(kTones))
            den = math.sqrt(sum((x - mx) ** 2 for x in inA) * sum((y - my) ** 2 for y in fAmps))
            toneR2 = (num / den) ** 2 if den > 1e-18 else 1.0
        else:
            toneR2 = 1.0

        sigPwr = sum(0.5 * a * a for a in fAmps)
        imdPwr = sum(0.5 * a * a for a in imdAmps) + rmsRes * rmsRes
        sinad = 10.0 * math.log10(max(sigPwr, 1e-18) / max(imdPwr, 1e-18))

        row = {
            "sample_id": f"{tag}_s{idx:02d}",
            "k_tones": kTones,
            "profile_id": profId,
            "amp_scale_V": aSc,
            "f_carrier_GHz": round(fDc, 4),
            "tone_r2": round(toneR2, 5),
            "imd_max_GHz": round(max(imdAmps) if imdAmps else 0.0, 4),
            "sinad_dB": round(sinad, 2),
            "fm_total_r2": round(r2Tot, 4),
            "p_avg_uW": round(pUw, 3),
        }
        for m in range(5):
            row[f"a_in_{m}"] = round(inA[m], 5) if m < kTones else 0.0
            row[f"df_rec_{m}"] = round(fAmps[m], 5) if m < kTones else 0.0
        rows.append(row)

        if wfDir and kTones == 5 and profId == 1 and abs(aSc - 0.04) < 1e-3:
            tw, vw = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 9.0e-9, 2.0e-12)
            _, sw = resampleUniform(sig["time"], sig["stim"], 4.0e-9, 9.0e-9, 2.0e-12)
            saveTraceCsv(os.path.join(wfDir, "wf_c4b_5tone_fdm.csv"), {"time_s": tw, "vout_V": vw, "stim_V": sw})
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC4cMixingShard(args):
    """Nonlinear analog product mixing via series-stacked tail M10-M12 or single-port stim."""
    mixMode, a1, a2List, workRoot, wfDir = args
    del wfDir
    f1, f2 = 1.3, 2.1  # diff=0.8, sum=3.4, 2f1=2.6, 2f2=4.2 GHz
    tag = f"c4c_{mixMode}_a1_{a1:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    a2Str = " ".join(f"{a:.4f}" for a in a2List)

    lines = [
        f"// C4c Analog Mixing | mode={mixMode} a1={a1}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters a2={a2List[0]:.4f}",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
    ]
    if mixMode == "stacked_tail_M10_M12":
        lines.extend([
            f"V_WL    (wl 0)      vsource dc={vWl:.4f} type=dc",
            "V_BL_DC (bl_m 0)    vsource dc=0.60 type=dc",
            f"V_BL_AC (bl bl_m)   vsource type=sine sinedc=0 ampl=a2 freq={f2:.3f}G delay=3.5n",
            "V_ST_DC (st_m 0)    vsource type=pulse val0=0 val1=0.60 delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_ST_AC (stim st_m) vsource type=sine sinedc=0 ampl={a1:.4f} freq={f1:.3f}G delay=3.5n",
        ])
    else:
        lines.extend([
            f"V_WL    (wl 0)      vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL    (bl 0)      vsource dc=0.90 type=dc",
            "V_ST_DC (st_0 0)    vsource type=pulse val0=0 val1=0.52 delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_ST_1  (st_1 st_0) vsource type=sine sinedc=0 ampl={a1:.4f} freq={f1:.3f}G delay=3.5n",
            f"V_ST_2  (stim st_1) vsource type=sine sinedc=0 ampl=a2 freq={f2:.3f}G delay=3.5n",
        ])
    lines.extend([
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_a2 sweep param=a2 values=[{a2Str}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    freqsHz = [f1 * 1e9, f2 * 1e9, abs(f2 - f1) * 1e9, (f1 + f2) * 1e9, 2 * f1 * 1e9, 2 * f2 * 1e9]
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        a2 = a2List[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tU, vU = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 2.0e-12)
        _, tPk, _, _, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.03)
        fDc, fAmps, _, fmR2, _ = fitMultiFreq(tFr, fInst, freqsHz)
        _, eAmps, _, _, _ = fitMultiFreq(tPk, envPp, freqsHz)
        rows.append({
            "sample_id": f"{tag}_a2_{idx:02d}",
            "mix_mode": mixMode,
            "a1_V": a1,
            "a2_V": a2,
            "a1_plus_a2_V": round(a1 + a2, 5),
            "a1_times_a2_V2": round(a1 * a2, 6),
            "f_carrier_GHz": round(fDc, 4),
            "df_f1_GHz": round(fAmps[0], 5),
            "df_f2_GHz": round(fAmps[1], 5),
            "df_diff_GHz": round(fAmps[2], 5),
            "df_sum_GHz": round(fAmps[3], 5),
            "df_2f1_GHz": round(fAmps[4], 5),
            "df_2f2_GHz": round(fAmps[5], 5),
            "env_diff_V": round(eAmps[2], 5),
            "fm_r2": round(fmR2, 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC4cEnvelopeWaveShard(args):
    """Drive stim with AM-modulated wave to test sub-carrier passthrough and baseband self-demod."""
    vDc, fSub, fEnv, mList, workRoot, wfDir = args
    aSub = 0.08
    tag = f"c4env_dc{vDc:.2f}_fs{fSub:.1f}_fe{fEnv:.1f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    mStr = " ".join(f"{m:.3f}" for m in mList)

    scs = "\n".join([
        f"// C4c Envelope Wave Extraction | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters m_env={mList[0]:.3f}",
        f"parameters a_sb={0.5 * aSub:.5f}*m_env",
        subcktDef,
        "V_VDD  (vdd_r 0)    vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0)    vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)       vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)       vsource dc=0.90 type=dc",
        f"V_ST0  (st_0 0)     vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_CAR  (st_1 st_0)  vsource type=sine sinedc=0 ampl={aSub:.4f} freq={fSub:.3f}G sinephase=90 delay=3.5n",
        f"V_LSB  (st_2 st_1)  vsource type=sine sinedc=0 ampl=a_sb freq={fSub - fEnv:.3f}G sinephase=90 delay=3.5n",
        f"V_USB  (stim st_2)  vsource type=sine sinedc=0 ampl=a_sb freq={fSub + fEnv:.3f}G sinephase=90 delay=3.5n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout stim V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_m sweep param=m_env values=[{mStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    freqsHz = [fEnv * 1e9, fSub * 1e9, (fSub - fEnv) * 1e9, (fSub + fEnv) * 1e9]
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        mEnv = mList[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tU, vU = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 2.0e-12)
        _, tPk, _, _, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.03)
        fDc, fAmps, _, fmR2, _ = fitMultiFreq(tFr, fInst, freqsHz)
        _, eAmps, _, _, _ = fitMultiFreq(tPk, envPp, freqsHz)
        rows.append({
            "sample_id": f"{tag}_m{idx:02d}",
            "v_dc_V": vDc,
            "f_sub_GHz": fSub,
            "f_env_GHz": fEnv,
            "m_env": mEnv,
            "f_carrier_GHz": round(fDc, 4),
            "df_fenv_baseband_GHz": round(fAmps[0], 5),
            "df_fsub_GHz": round(fAmps[1], 5),
            "df_lsb_GHz": round(fAmps[2], 5),
            "df_usb_GHz": round(fAmps[3], 5),
            "env_fenv_baseband_V": round(eAmps[0], 5),
            "env_fsub_V": round(eAmps[1], 5),
            "fm_r2": round(fmR2, 4),
            "p_avg_uW": round(pUw, 3),
        })
        if wfDir and abs(vDc - 0.48) < 1e-3 and abs(fSub - 4.0) < 1e-3 and abs(fEnv - 0.8) < 1e-3 and abs(mEnv - 1.0) < 1e-3:
            tw, vw = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 9.0e-9, 2.0e-12)
            _, sw = resampleUniform(sig["time"], sig["stim"], 4.0e-9, 9.0e-9, 2.0e-12)
            saveTraceCsv(os.path.join(wfDir, "wf_c4c_envelope_wave.csv"), {"time_s": tw, "vout_V": vw, "stim_V": sw})
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# Campaign 5: disjoint cross-layer and neighboring-layer sync (FF vs. REC)

c5aFields = [
    "sample_id", "arch", "vdd_V", "w_L1_V", "w_L2_V", "w_L3_V", "w_L4_V",
    "f_L1_GHz", "f_L2_GHz", "f_L3_GHz", "f_L4_GHz",
    "sw_L1_V", "sw_L2_V", "sw_L3_V", "sw_L4_V",
    "plv11_L1L2", "plv_best_L1L2", "rat_L1L2",
    "plv11_L2L3", "plv_best_L2L3", "rat_L2L3",
    "plv11_L3L4", "plv_best_L3L4", "rat_L3L4",
    "plv11_L1L3", "plv_best_L1L3", "rat_L1L3",
    "plv11_L2L4", "plv_best_L2L4", "rat_L2L4",
    "plv11_L1L4", "plv_best_L1L4", "rat_L1L4",
    "p_total_uW",
]

c5bFields = [
    "sample_id", "arch", "vdd_V", "w_A_V", "w_B_V", "w_AC_V", "w_BC_V", "w_AD_V", "w_BD_V",
    "f_A_GHz", "f_B_GHz", "f_C_GHz", "f_D_GHz",
    "sw_C_V", "sw_D_V",
    "plv_AC_best", "rat_AC", "plv_BC_best", "rat_BC",
    "plv_AD_best", "rat_AD", "plv_BD_best", "rat_BD",
    "p_total_uW",
]

c5cFields = [
    "sample_id", "topo", "vdd_V", "w_A_V", "w_B_V", "w_relay_V",
    "f_A_GHz", "f_B_GHz", "df_AB_GHz", "plv11_AB", "plv_best_AB", "rat_AB",
    "sw_A_V", "sw_B_V", "p_total_uW",
]


def runC5a4x4SyncShard(args):
    """4x4 array sync comparing feedforward (FF) vs. recurrent (REC: bus_4 -> 2 of L1)."""
    arch, vdd, wL2, wL3List, workRoot, wfDir = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    wL1, wL4 = 0.85, 0.85
    tag = f"c5a_{arch}_v{vdd:.2f}_w2_{wL2:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    w3Str = " ".join(f"{w:.3f}" for w in wL3List)

    lines = [
        f"// C5a 4x4 Cross-Layer Sync | arch={arch} VDD={vdd} w_L2={wL2}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters w_l3={wL3List[0]:.4f}",
        subcktDef,
        f"V_VDD  (vdd_r 0)  vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias 0)  vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl 0)     vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_STIM (stim_in 0) vsource type=pulse val0=0 val1={vdd:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_BL1  (bl1 0)    vsource dc={wL1:.4f} type=dc",
        f"V_BL2  (bl2 0)    vsource dc={wL2:.4f} type=dc",
        "V_BL3  (bl3 0)    vsource dc=w_l3 type=dc",
        f"V_BL4  (bl4 0)    vsource dc={wL4:.4f} type=dc",
    ]
    icParts = ["bus_1=0", "bus_2=0", "bus_3=0", "bus_4=0"]
    for layerIdx in range(1, 5):
        for i in range(4):
            if layerIdx == 1:
                inp = "bus_4" if (arch == "REC" and i >= 2) else "stim_in"
            else:
                inp = f"bus_{layerIdx - 1}"
            lines.append(
                f"X_L{layerIdx}_{i} (vdd_r 0 {inp} bl{layerIdx} wl vbias bus_{layerIdx} "
                f"cap_L{layerIdx}_{i} vg_L{layerIdx}_{i} n1_L{layerIdx}_{i}) larsh_cell"
            )
            icParts.append(
                f"cap_L{layerIdx}_{i}=0 vg_L{layerIdx}_{i}=0 n1_L{layerIdx}_{i}=0 "
                f"X_L{layerIdx}_{i}.net2=0 X_L{layerIdx}_{i}.net9=0 X_L{layerIdx}_{i}.net10=0 X_L{layerIdx}_{i}.net15=0"
            )
    lines.extend([
        "ic " + " \\\n   ".join(icParts),
        "save bus_1 bus_2 bus_3 bus_4 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_w3 sweep param=w_l3 values=[{w3Str}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=3p outputstart=4.5n strobeperiod=3p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        wL3 = wL3List[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 5.0e-9, 14.0e-9)
        edges, swings, freqs = {}, {}, {}
        for layerIdx in range(1, 5):
            tu, vu = resampleUniform(tAll, sig[f"bus_{layerIdx}"], 5.0e-9, 14.0e-9, 3.0e-12)
            swings[layerIdx] = max(vu) - min(vu)
            eLayer, _, _, _, _, (_, fi) = extractCycles(tu, vu, minSwing=max(0.04, 0.08 * vdd))
            edges[layerIdx] = eLayer
            freqs[layerIdx] = (sum(fi) / len(fi)) if fi else 0.0

        row = {
            "sample_id": f"{tag}_w3_{idx:02d}",
            "arch": arch,
            "vdd_V": vdd,
            "w_L1_V": wL1,
            "w_L2_V": wL2,
            "w_L3_V": wL3,
            "w_L4_V": wL4,
            "f_L1_GHz": round(freqs[1], 4),
            "f_L2_GHz": round(freqs[2], 4),
            "f_L3_GHz": round(freqs[3], 4),
            "f_L4_GHz": round(freqs[4], 4),
            "sw_L1_V": round(swings[1], 4),
            "sw_L2_V": round(swings[2], 4),
            "sw_L3_V": round(swings[3], 4),
            "sw_L4_V": round(swings[4], 4),
            "p_total_uW": round(pUw, 3),
        }
        for a, b in ((1, 2), (2, 3), (3, 4), (1, 3), (2, 4), (1, 4)):
            p11, pb, rl, _, _ = computeBestPlv(edges[a], edges[b], 5.5e-9, 13.8e-9, numGrid=800)
            row[f"plv11_L{a}L{b}"] = round(p11, 4)
            row[f"plv_best_L{a}L{b}"] = round(pb, 4)
            row[f"rat_L{a}L{b}"] = rl
        rows.append(row)

        if wfDir and abs(vdd - 0.60) < 1e-3 and abs(wL2 - 0.75) < 1e-3 and abs(wL3 - 0.75) < 1e-3:
            tw, b1 = resampleUniform(tAll, sig["bus_1"], 10.0e-9, 10.8e-9, 2.0e-12)
            _, b2 = resampleUniform(tAll, sig["bus_2"], 10.0e-9, 10.8e-9, 2.0e-12)
            _, b3 = resampleUniform(tAll, sig["bus_3"], 10.0e-9, 10.8e-9, 2.0e-12)
            _, b4 = resampleUniform(tAll, sig["bus_4"], 10.0e-9, 10.8e-9, 2.0e-12)
            saveTraceCsv(
                os.path.join(wfDir, f"wf_c5a_{arch}_v0p60_w75.csv"),
                {"time_s": tw, "bus_1": b1, "bus_2": b2, "bus_3": b3, "bus_4": b4},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC5bRoutingSwitchShard(args):
    """Disjoint spatial weight-programmable L1{A,B} -> L2{relays} -> L3{C,D} switch."""
    arch, vdd, chunkOffset, cfgBatch, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    wA, wB = (0.48, 0.78) if vdd < 0.70 else (0.52, 0.88)
    rows = []
    for cid, (wAc, wBc, wAd, wBd) in enumerate(cfgBatch):
        globalCid = chunkOffset + cid
        tag = f"c5b_{arch}_v{vdd:.2f}_c{globalCid:02d}".replace(".", "p")
        shardDir = os.path.join(workRoot, tag)
        inpA1 = "out_C" if arch == "REC" else "stim_in"
        inpB1 = "out_D" if arch == "REC" else "stim_in"
        scs = "\n".join([
            f"// C5b Disjoint Routing Switch | {tag}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0)   vsource dc={vdd:.4f} type=dc",
            f"V_BIAS (vbias 0)   vsource dc={vbiasNom:.4f} type=dc",
            f"V_WL   (wl 0)      vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            f"V_STIM (stim_in 0) vsource type=pulse val0=0 val1={vdd:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BLA  (bl_a 0)    vsource dc={wA:.4f} type=dc",
            f"V_BLB  (bl_b 0)    vsource dc={wB:.4f} type=dc",
            f"V_BAC  (bl_ac 0)   vsource dc={wAc:.4f} type=dc",
            f"V_BBC  (bl_bc 0)   vsource dc={wBc:.4f} type=dc",
            f"V_BAD  (bl_ad 0)   vsource dc={wAd:.4f} type=dc",
            f"V_BBD  (bl_bd 0)   vsource dc={wBd:.4f} type=dc",
            "V_BLT  (bl_t 0)    vsource dc=0.80 type=dc",
            "XA0 (vdd_r 0 stim_in bl_a wl vbias bus_A cap_a0 vg_a0 n1_a0) larsh_cell",
            f"XA1 (vdd_r 0 {inpA1} bl_a wl vbias bus_A cap_a1 vg_a1 n1_a1) larsh_cell",
            "XB0 (vdd_r 0 stim_in bl_b wl vbias bus_B cap_b0 vg_b0 n1_b0) larsh_cell",
            f"XB1 (vdd_r 0 {inpB1} bl_b wl vbias bus_B cap_b1 vg_b1 n1_b1) larsh_cell",
            "XR_AC (vdd_r 0 bus_A bl_ac wl vbias bus_C cap_ac vg_ac n1_ac) larsh_cell",
            "XR_BC (vdd_r 0 bus_B bl_bc wl vbias bus_C cap_bc vg_bc n1_bc) larsh_cell",
            "XR_AD (vdd_r 0 bus_A bl_ad wl vbias bus_D cap_ad vg_ad n1_ad) larsh_cell",
            "XR_BD (vdd_r 0 bus_B bl_bd wl vbias bus_D cap_bd vg_bd n1_bd) larsh_cell",
            "XC0 (vdd_r 0 bus_C bl_t wl vbias out_C cap_c0 vg_c0 n1_c0) larsh_cell",
            "XD0 (vdd_r 0 bus_D bl_t wl vbias out_D cap_d0 vg_d0 n1_d0) larsh_cell",
            "ic bus_A=0 bus_B=0 bus_C=0 bus_D=0 out_C=0 out_D=0",
            "save bus_A bus_B out_C out_D V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=3p outputstart=4.5n strobeperiod=3p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(shardDir, scs)
        for sig in iterNutasciiBlocks(rawPath):
            tAll = sig["time"]
            pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 5.0e-9, 14.0e-9)
            ed, sw, fr = {}, {}, {}
            for nm in ("bus_A", "bus_B", "out_C", "out_D"):
                tu, vu = resampleUniform(tAll, sig[nm], 5.0e-9, 14.0e-9, 3.0e-12)
                sw[nm] = max(vu) - min(vu)
                el, _, _, _, _, (_, fi) = extractCycles(tu, vu, minSwing=max(0.04, 0.08 * vdd))
                ed[nm] = el
                fr[nm] = (sum(fi) / len(fi)) if fi else 0.0
            _, pac, rac, _, _ = computeBestPlv(ed["bus_A"], ed["out_C"], 5.5e-9, 13.8e-9, numGrid=800)
            _, pbc, rbc, _, _ = computeBestPlv(ed["bus_B"], ed["out_C"], 5.5e-9, 13.8e-9, numGrid=800)
            _, pad, rad, _, _ = computeBestPlv(ed["bus_A"], ed["out_D"], 5.5e-9, 13.8e-9, numGrid=800)
            _, pbd, rbd, _, _ = computeBestPlv(ed["bus_B"], ed["out_D"], 5.5e-9, 13.8e-9, numGrid=800)
            rows.append({
                "sample_id": tag,
                "arch": arch,
                "vdd_V": vdd,
                "w_A_V": wA,
                "w_B_V": wB,
                "w_AC_V": wAc,
                "w_BC_V": wBc,
                "w_AD_V": wAd,
                "w_BD_V": wBd,
                "f_A_GHz": round(fr["bus_A"], 4),
                "f_B_GHz": round(fr["bus_B"], 4),
                "f_C_GHz": round(fr["out_C"], 4),
                "f_D_GHz": round(fr["out_D"], 4),
                "sw_C_V": round(sw["out_C"], 4),
                "sw_D_V": round(sw["out_D"], 4),
                "plv_AC_best": round(pac, 4),
                "rat_AC": rac,
                "plv_BC_best": round(pbc, 4),
                "rat_BC": rbc,
                "plv_AD_best": round(pad, 4),
                "rat_AD": rad,
                "plv_BD_best": round(pbd, 4),
                "rat_BD": rbd,
                "p_total_uW": round(pUw, 3),
            })
        shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC5cMutualPullShard(args):
    """Detuned neuron pair (w_A = 0.70 V, swept w_B) across three coupling topologies."""
    topo, vdd, wRelay, wBList, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    wA = 0.70
    tag = f"c5c_{topo}_v{vdd:.2f}_wr{wRelay:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    wbStr = " ".join(f"{w:.4f}" for w in wBList)

    lines = [
        f"// C5c Detuned Mutual Synchronization | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters w_b={wBList[0]:.4f}",
        subcktDef,
        f"V_VDD  (vdd_r 0)  vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias 0)  vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl 0)     vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_STIM (stim_in 0) vsource type=pulse val0=0 val1={vdd:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_BLA  (bl_a 0)   vsource dc={wA:.4f} type=dc",
        "V_BLB  (bl_b 0)   vsource dc=w_b type=dc",
        f"V_BLR  (bl_r 0)   vsource dc={wRelay:.4f} type=dc",
    ]
    if topo == "shared_bus":
        lines.extend([
            "XA (vdd_r 0 stim_in bl_a wl vbias bus_ab cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 stim_in bl_b wl vbias bus_ab cap_b vg_b n1_b) larsh_cell",
            "ic bus_ab=0 cap_a=0 vg_a=0 n1_a=0 cap_b=0 vg_b=0 n1_b=0",
            "save n1_a n1_b bus_ab V_VDD:p",
        ])
    elif topo == "recurrent_relay":
        lines.extend([
            "R_SA1 (stim_in st_a) resistor r=10k",
            "R_SA2 (out_r2  st_a) resistor r=20k",
            "R_SB1 (stim_in st_b) resistor r=10k",
            "R_SB2 (out_r1  st_b) resistor r=20k",
            "XA  (vdd_r 0 st_a  bl_a wl vbias out_a  cap_a  vg_a  n1_a)  larsh_cell",
            "XB  (vdd_r 0 st_b  bl_b wl vbias out_b  cap_b  vg_b  n1_b)  larsh_cell",
            "XR1 (vdd_r 0 out_a bl_r wl vbias out_r1 cap_r1 vg_r1 n1_r1) larsh_cell",
            "XR2 (vdd_r 0 out_b bl_r wl vbias out_r2 cap_r2 vg_r2 n1_r2) larsh_cell",
            "ic out_a=0 out_b=0 out_r1=0 out_r2=0 n1_a=0 n1_b=0",
            "save n1_a n1_b out_a out_b V_VDD:p",
        ])
    else:
        lines.extend([
            "XA (vdd_r 0 stim_in bl_a wl vbias out_a cap_a vg_a n1_a) larsh_cell",
            "XB (vdd_r 0 stim_in bl_b wl vbias out_b cap_b vg_b n1_b) larsh_cell",
            "R_CA (out_a st_c) resistor r=20k",
            "R_CB (out_b st_c) resistor r=20k",
            "XC (vdd_r 0 st_c bl_r wl vbias out_c cap_c vg_c n1_c) larsh_cell",
            "ic out_a=0 out_b=0 out_c=0 n1_a=0 n1_b=0",
            "save n1_a n1_b out_a out_b V_VDD:p",
        ])

    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_wb sweep param=w_b values=[{wbStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2.5p outputstart=4.5n strobeperiod=2.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        wB = wBList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 5.0e-9, 14.0e-9)
        ta, va = resampleUniform(tAll, sig["n1_a"], 5.0e-9, 14.0e-9, 2.5e-12)
        _, vb = resampleUniform(tAll, sig["n1_b"], 5.0e-9, 14.0e-9, 2.5e-12)
        ea, _, _, _, _, _ = extractCycles(ta, va, minSwing=0.05)
        eb, _, _, _, _, _ = extractCycles(ta, vb, minSwing=0.05)
        p11, pb, rl, fa, fb = computeBestPlv(ea, eb, 5.5e-9, 13.8e-9, numGrid=800)
        rows.append({
            "sample_id": f"{tag}_wb{idx:02d}",
            "topo": topo,
            "vdd_V": vdd,
            "w_A_V": wA,
            "w_B_V": wB,
            "w_relay_V": wRelay,
            "f_A_GHz": round(fa, 4),
            "f_B_GHz": round(fb, 4),
            "df_AB_GHz": round(fb - fa, 4),
            "plv11_AB": round(p11, 4),
            "plv_best_AB": round(pb, 4),
            "rat_AB": rl,
            "sw_A_V": round(max(va) - min(va), 4),
            "sw_B_V": round(max(vb) - min(vb), 4),
            "p_total_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# Campaign 6: input-type selective resonance

c6aFields = [
    "sample_id", "vdd_V", "v_dc_V", "w_dram_V", "a_in_V", "f_in_GHz",
    "spike_count", "f_out_GHz", "v_swing_V", "v_rms_ac_V", "plv_to_in", "p_avg_uW",
]

c6bFields = [
    "sample_id", "topo", "w_dram_V", "pw_ps", "f_pulse_GHz",
    "f_L1_GHz", "sw_L1_V", "f_L2_GHz", "sw_L2_V", "gain_L2_over_in", "p_avg_uW",
]

c6cFields = [
    "sample_id", "shape", "v_dc_V", "w_dram_V", "f_in_GHz",
    "v_in_mean_V", "v_in_rms_ac_V", "spike_count", "f_out_GHz", "v_swing_V", "p_avg_uW",
]

c6dFields = [
    "sample_id", "w_cfg", "f_in_GHz", "phase_lag_frac", "delay_lag_ps",
    "f_bus1_GHz", "sw_bus1_V", "f_bus2_GHz", "sw_bus2_V", "p_total_uW",
]

c6eFields = [
    "sample_id", "topo", "v_dc_V", "f_env_GHz",
    "f_out_GHz", "sw_out_V", "env_resp_V", "fm_resp_GHz", "p_avg_uW",
]


def runC6aAcResonanceShard(args):
    """Near-threshold AC frequency sweep (2..89 GHz) across eDRAM weights."""
    vdd, vDc, wDram, aIn, fList, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"c6a_v{vdd:.2f}_dc{vDc:.2f}_w{wDram:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    fStr = " ".join(f"{f:.2f}G" for f in fList)

    scs = "\n".join([
        f"// C6a Near-Threshold AC Resonance | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters f_in={fList[0]:.2f}G",
        subcktDef,
        f"V_VDD   (vdd_r 0)    vsource dc={vdd:.4f} type=dc",
        f"V_BIAS  (vbias 0)    vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL    (wl 0)       vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL    (bl 0)       vsource dc={wDram:.4f} type=dc",
        f"V_ST_DC (st_m 0)     vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_ST_AC (stim st_m)  vsource type=sine sinedc=0 ampl={aIn:.4f} freq=f_in delay=3.0n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_f sweep param=f_in values=[{fStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        fIn = fList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, vdd, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
        tu, vu = resampleUniform(tAll, sig["vout"], 4.0e-9, 10.0e-9, 2.0e-12)
        sw = max(vu) - min(vu)
        mv = sum(vu) / len(vu)
        vRmsAc = math.sqrt(sum((x - mv) ** 2 for x in vu) / len(vu))
        edges, _, _, _, _, (_, fi) = extractCycles(tu, vu, minSwing=0.04)
        fOut = (sum(fi) / len(fi)) if fi else 0.0
        plv = (
            abs(sum(cmath.exp(1j * 2.0 * math.pi * (fIn * 1e9) * (tr - 3.0e-9)) for tr in edges) / len(edges))
            if len(edges) >= 5
            else 0.0
        )
        rows.append({
            "sample_id": f"{tag}_f{idx:02d}",
            "vdd_V": vdd,
            "v_dc_V": vDc,
            "w_dram_V": wDram,
            "a_in_V": aIn,
            "f_in_GHz": fIn,
            "spike_count": len(edges),
            "f_out_GHz": round(fOut, 4),
            "v_swing_V": round(sw, 4),
            "v_rms_ac_V": round(vRmsAc, 4),
            "plv_to_in": round(plv, 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6bPulseRateShard(args):
    """Fixed-width pulse-train repetition-rate sweep (2..60 GHz) on 1-neuron and 2-layer relay."""
    topo, wDram, pwPs, fList, workRoot = args
    tag = f"c6b_{topo}_w{wDram:.2f}_pw{pwPs:.0f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    perStr = " ".join(f"{1000.0 / f:.3f}p" for f in fList)

    lines = [
        f"// C6b Pulse-Rate ISI Resonance | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters per_in={1000.0 / fList[0]:.3f}p",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL   (bl 0)    vsource dc={wDram:.4f} type=dc",
        f"V_STIM (stim 0)  vsource type=pulse val0=0 val1=0.90 delay=3.0n rise=2p fall=2p width={pwPs:.1f}p period=per_in",
        "X1 (vdd_r 0 stim bl wl vbias out1 cap1 vg1 n1_1) larsh_cell",
    ]
    if topo == "relay_2layer":
        lines.extend([
            "X2 (vdd_r 0 out1 bl wl vbias out2 cap2 vg2 n1_2) larsh_cell",
            "ic out1=0 out2=0 cap1=0 cap2=0 vg1=0 vg2=0 n1_1=0 n1_2=0",
            "save out1 out2 V_VDD:p",
        ])
    else:
        lines.extend([
            "ic out1=0 cap1=0 vg1=0 n1_1=0",
            "save out1 V_VDD:p",
        ])
    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_p sweep param=per_in values=[{perStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        fP = fList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
        tu, v1 = resampleUniform(tAll, sig["out1"], 4.0e-9, 10.0e-9, 2.0e-12)
        sw1 = max(v1) - min(v1)
        _, _, _, _, _, (_, fi1) = extractCycles(tu, v1, minSwing=0.05)
        f1 = (sum(fi1) / len(fi1)) if fi1 else 0.0
        if topo == "relay_2layer":
            _, v2 = resampleUniform(tAll, sig["out2"], 4.0e-9, 10.0e-9, 2.0e-12)
            sw2 = max(v2) - min(v2)
            _, _, _, _, _, (_, fi2) = extractCycles(tu, v2, minSwing=0.05)
            f2 = (sum(fi2) / len(fi2)) if fi2 else 0.0
        else:
            sw2, f2 = 0.0, 0.0
        rows.append({
            "sample_id": f"{tag}_f{idx:02d}",
            "topo": topo,
            "w_dram_V": wDram,
            "pw_ps": pwPs,
            "f_pulse_GHz": fP,
            "f_L1_GHz": round(f1, 4),
            "sw_L1_V": round(sw1, 4),
            "f_L2_GHz": round(f2, 4),
            "sw_L2_V": round(sw2, 4),
            "gain_L2_over_in": round((f2 / fP) if (topo == "relay_2layer" and fP > 0) else (f1 / fP), 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6cEqualRmsShapeShard(args):
    """Equal-DC-mean and equal-AC-RMS (0.14142 V) 5-waveform shape selectivity sweep."""
    shape, vDc, wDram, fList, workRoot = args
    tag = f"c6c_{shape}_dc{vDc:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    rows = []

    for idx, fIn in enumerate(fList):
        tNs = 1.0 / fIn
        sdI = os.path.join(shardDir, f"f{idx:02d}")
        if shape == "sine":
            srcLine = f"V_AC (stim st_m) vsource type=sine sinedc=0 ampl=0.2000 freq={fIn:.3f}G delay=3.0n"
        elif shape == "square50":
            e = min(0.002, 0.04 * tNs)
            wHi = max(0.001, 0.5 * tNs - e)
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0=-0.14142 val1=0.14142 delay=3.0n rise={e:.5f}n fall={e:.5f}n width={wHi:.5f}n period={tNs:.5f}n"
        elif shape == "spike15":
            e = min(0.0015, 0.025 * tNs)
            wHi = max(0.001, 0.15 * tNs - e)
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0=-0.05941 val1=0.33665 delay=3.0n rise={e:.5f}n fall={e:.5f}n width={wHi:.5f}n period={tNs:.5f}n"
        elif shape == "saw_rise":
            tr = 0.93 * tNs
            tf = 0.05 * tNs
            wHi = 0.005 * tNs
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0=-0.24495 val1=0.24495 delay=3.0n rise={tr:.5f}n fall={tf:.5f}n width={wHi:.5f}n period={tNs:.5f}n"
        elif shape == "saw_fall":
            tr = 0.05 * tNs
            tf = 0.93 * tNs
            wHi = 0.005 * tNs
            srcLine = f"V_AC (stim st_m) vsource type=pulse val0=-0.24495 val1=0.24495 delay=3.0n rise={tr:.5f}n fall={tf:.5f}n width={wHi:.5f}n period={tNs:.5f}n"
        else:
            raise ValueError(f"Unknown shape {shape}")

        scs = "\n".join([
            f"// C6c Equal-RMS Shape | {shape} f={fIn}GHz",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD   (vdd_r 0)  vsource dc=0.90 type=dc",
            "V_BIAS  (vbias 0)  vsource dc=0.50 type=dc",
            f"V_WL    (wl 0)     vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            f"V_BL    (bl 0)     vsource dc={wDram:.4f} type=dc",
            f"V_ST_DC (st_m 0)   vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            srcLine,
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout stim V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=10n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(sdI, scs)
        for sig in iterNutasciiBlocks(rawPath):
            tAll = sig["time"]
            pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
            tu, vu = resampleUniform(tAll, sig["vout"], 4.0e-9, 10.0e-9, 2.0e-12)
            _, su = resampleUniform(tAll, sig["stim"], 4.0e-9, 10.0e-9, 2.0e-12)
            sMean = sum(su) / len(su)
            sRmsAc = math.sqrt(sum((x - sMean) ** 2 for x in su) / len(su))
            edges, _, _, _, _, (_, fi) = extractCycles(tu, vu, minSwing=0.04)
            rows.append({
                "sample_id": f"{tag}_f{idx:02d}",
                "shape": shape,
                "v_dc_V": vDc,
                "w_dram_V": wDram,
                "f_in_GHz": fIn,
                "v_in_mean_V": round(sMean, 4),
                "v_in_rms_ac_V": round(sRmsAc, 4),
                "spike_count": len(edges),
                "f_out_GHz": round((sum(fi) / len(fi)) if fi else 0.0, 4),
                "v_swing_V": round(max(vu) - min(vu), 4),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6dCoincidenceDelayShard(args):
    """2-layer 4x2 shared-bus motif sweeping relative phase lag between two L1 pulse trains."""
    wCfg, w0, w1, fIn, lagFracs, workRoot = args
    tPs = 1000.0 / fIn
    pwPs = min(15.0, 0.35 * tPs)
    tag = f"c6d_{wCfg}_f{fIn:.0f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    lagStr = " ".join(f"{lf:.5f}" for lf in lagFracs)

    lines = [
        f"// C6d Phase-Coincidence Delay Resonance | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters T_in={tPs:.3f}p",
        "parameters lag_f=0.0",
        "parameters dly_1=3n+lag_f*T_in",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL0  (bl0 0)   vsource dc={w0:.4f} type=dc",
        f"V_BL1  (bl1 0)   vsource dc={w1:.4f} type=dc",
        "V_BLD  (bld 0)   vsource dc=0.85 type=dc",
        f"V_S0   (st0 0)   vsource type=pulse val0=0 val1=0.90 delay=3n    rise=2p fall=2p width={pwPs:.2f}p period=T_in",
        f"V_S1   (st1 0)   vsource type=pulse val0=0 val1=0.90 delay=dly_1 rise=2p fall=2p width={pwPs:.2f}p period=T_in",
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
        f"sw_lag sweep param=lag_f values=[{lagStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=2.5p outputstart=4n strobeperiod=2.5p annotate=no maxiters=5",
        "}",
    ]
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        lf = lagFracs[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 10.0e-9)
        tu, b1 = resampleUniform(tAll, sig["bus_1"], 4.0e-9, 10.0e-9, 2.5e-12)
        _, b2 = resampleUniform(tAll, sig["bus_2"], 4.0e-9, 10.0e-9, 2.5e-12)
        _, _, _, _, _, (_, fi1) = extractCycles(tu, b1, minSwing=0.06)
        _, _, _, _, _, (_, fi2) = extractCycles(tu, b2, minSwing=0.06)
        rows.append({
            "sample_id": f"{tag}_l{idx:02d}",
            "w_cfg": wCfg,
            "f_in_GHz": fIn,
            "phase_lag_frac": round(lf, 5),
            "delay_lag_ps": round(lf * tPs, 3),
            "f_bus1_GHz": round((sum(fi1) / len(fi1)) if fi1 else 0.0, 4),
            "sw_bus1_V": round(max(b1) - min(b1), 4),
            "f_bus2_GHz": round((sum(fi2) / len(fi2)) if fi2 else 0.0, 4),
            "sw_bus2_V": round(max(b2) - min(b2), 4),
            "p_total_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC6eEnvelopeRateShard(args):
    """Envelope / burst-rate resonance sweep (f_env = 0.3..16 GHz) on 1-neuron and 2-layer relay."""
    topo, vDc, fEnvList, workRoot = args
    fSub = 30.0
    tag = f"c6e_{topo}_dc{vDc:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    fStr = " ".join(f"{f:.3f}G" for f in fEnvList)

    lines = [
        f"// C6e Envelope / Burst-Rate Resonance | {tag}",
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
        "V_BL   (bl 0)      vsource dc=0.80 type=dc",
        f"V_ST0  (st_0 0)    vsource type=pulse val0=0 val1={vDc:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_CAR  (st_1 st_0) vsource type=sine sinedc=0 ampl=0.10 freq={fSub:.3f}G sinephase=90 delay=3.5n",
        "V_LSB  (st_2 st_1) vsource type=sine sinedc=0 ampl=0.05 freq=f_lsb sinephase=90 delay=3.5n",
        "V_USB  (stim st_2) vsource type=sine sinedc=0 ampl=0.05 freq=f_usb sinephase=90 delay=3.5n",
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
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    outKey = "out2" if topo == "relay_2layer" else "out1"
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        fe = fEnvList[idx]
        pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
        tu, vo = resampleUniform(sig["time"], sig[outKey], 4.0e-9, 14.0e-9, 2.0e-12)
        _, tPk, _, _, envPp, (tFr, fInst) = extractCycles(tu, vo, minSwing=0.04)
        fDc, fAmps, _, _, _ = fitMultiFreq(tFr, fInst, [fe * 1e9])
        _, eAmps, _, _, _ = fitMultiFreq(tPk, envPp, [fe * 1e9])
        rows.append({
            "sample_id": f"{tag}_fe{idx:02d}",
            "topo": topo,
            "v_dc_V": vDc,
            "f_env_GHz": fe,
            "f_out_GHz": round(fDc, 4),
            "sw_out_V": round(max(vo) - min(vo), 4),
            "env_resp_V": round(eAmps[0], 5),
            "fm_resp_GHz": round(fAmps[0], 4),
            "p_avg_uW": round(pUw, 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC4Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    c4Tmp = os.path.join(workRoot, "c4")
    shutil.rmtree(c4Tmp, ignore_errors=True)
    os.makedirs(c4Tmp, exist_ok=True)

    t4a = []
    for fFm, fAm in ((1.0, 1.7), (1.0, 3.3), (2.0, 0.7), (5.0, 2.3)):
        for aFm in (0.02, 0.05, 0.08, 0.10, 0.12):
            t4a.append((fFm, fAm, aFm, [0.03, 0.07, 0.11, 0.15, 0.20], c4Tmp, wfDir))

    profiles = [
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 0.6, 0.8, 0.4, 0.9],
        [0.4, 1.0, 0.5, 0.9, 0.7],
        [0.9, 0.3, 1.0, 0.6, 0.5],
    ]
    t4b = [
        (k, pid, profiles[pid][:k], [0.015, 0.025, 0.04, 0.06, 0.08], c4Tmp, wfDir)
        for k in (2, 3, 4, 5)
        for pid in range(4)
    ]

    aGrid8 = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
    aGrid6 = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    t4cMix = [("stacked_tail_M10_M12", a1, aGrid8, c4Tmp, wfDir) for a1 in aGrid8] + [
        ("single_port_stim", a1, aGrid6, c4Tmp, wfDir) for a1 in aGrid6
    ]

    t4cEnv = [
        (vDc, fSub, fEnv, [0.0, 0.25, 0.50, 0.75, 1.0], c4Tmp, wfDir)
        for vDc in (0.48, 0.65)
        for fSub in (4.0, 8.0)
        for fEnv in (0.4, 0.8, 1.5)
    ]

    numShards = len(t4a) + len(t4b) + len(t4cMix) + len(t4cEnv)
    print(f"C4 multi-component & envelope: {numShards} shards (340 runs) on {workers} workers", flush=True)
    r4a, r4b, r4m, r4e = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in t4a:
            futs[ex.submit(runC4aDualAmFmShard, tk)] = "a"
        for tk in t4b:
            futs[ex.submit(runC4bFdmShard, tk)] = "b"
        for tk in t4cMix:
            futs[ex.submit(runC4cMixingShard, tk)] = "m"
        for tk in t4cEnv:
            futs[ex.submit(runC4cEnvelopeWaveShard, tk)] = "e"
        done = 0
        for fut in as_completed(futs):
            k = futs[fut]
            res = fut.result()
            if k == "a":
                r4a.extend(res)
            elif k == "b":
                r4b.extend(res)
            elif k == "m":
                r4m.extend(res)
            else:
                r4e.extend(res)
            done += 1
            if done % 16 == 0 or done == numShards:
                print(f"  [C4] {done}/{numShards} shards done | {time.time() - t0:.1f}s", flush=True)

    r4a.sort(key=lambda r: (r["f_fm_GHz"], r["f_am_GHz"], r["a_fm_V"], r["a_am_V"]))
    r4b.sort(key=lambda r: (r["k_tones"], r["profile_id"], r["amp_scale_V"]))
    r4m.sort(key=lambda r: (r["mix_mode"], r["a1_V"], r["a2_V"]))
    r4e.sort(key=lambda r: (r["v_dc_V"], r["f_sub_GHz"], r["f_env_GHz"], r["m_env"]))

    writeCsv(os.path.join(outDir, "c4a_dual_am_fm.csv"), c4aFields, r4a)
    writeCsv(os.path.join(outDir, "c4b_multitone_fdm.csv"), c4bFields, r4b)
    writeCsv(os.path.join(outDir, "c4c_analog_mixing.csv"), c4cMixFields, r4m)
    writeCsv(os.path.join(outDir, "c4c_envelope_wave.csv"), c4cEnvFields, r4e)
    shutil.rmtree(c4Tmp, ignore_errors=True)
    print(f"C4 done ({len(r4a) + len(r4b) + len(r4m) + len(r4e)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC5Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wEff = min(workers, 28)  # Keep 16-neuron peak RAM bounded
    wfDir = os.path.join(outDir, "waveforms")
    c5Tmp = os.path.join(workRoot, "c5")
    shutil.rmtree(c5Tmp, ignore_errors=True)
    os.makedirs(c5Tmp, exist_ok=True)

    w2Vals = [0.00, 0.50, 0.65, 0.75, 0.90]
    w3Vals = [0.00, 0.45, 0.55, 0.65, 0.75, 0.90]
    t5a = [
        (arch, vdd, w2, w3Vals, c5Tmp, wfDir)
        for arch in ("FF", "REC")
        for vdd in (0.60, 0.90)
        for w2 in w2Vals
    ]

    cfgs = [
        (0.00, 0.00, 0.00, 0.00),
        (0.85, 0.00, 0.00, 0.85),
        (0.00, 0.85, 0.85, 0.00),
        (0.85, 0.00, 0.85, 0.00),
        (0.00, 0.85, 0.00, 0.85),
        (0.85, 0.40, 0.00, 0.85),
        (0.85, 0.55, 0.00, 0.85),
        (0.85, 0.70, 0.00, 0.85),
        (0.85, 0.85, 0.85, 0.85),
        (0.70, 0.85, 0.85, 0.00),
        (0.55, 0.85, 0.85, 0.00),
        (0.40, 0.85, 0.85, 0.00),
        (0.65, 0.00, 0.00, 0.65),
        (0.00, 0.65, 0.65, 0.00),
        (0.75, 0.50, 0.50, 0.75),
        (0.50, 0.75, 0.75, 0.50),
    ]
    t5b = []
    for arch in ("FF", "REC"):
        for vdd in (0.60, 0.90):
            for chunk in range(0, len(cfgs), 4):
                t5b.append((arch, vdd, chunk, cfgs[chunk : chunk + 4], c5Tmp))

    wbList = [round(0.64 + 0.01 * k, 4) for k in range(13)]
    t5c = [
        ("shared_bus", 0.90, 0.00, wbList, c5Tmp),
        ("shared_bus", 0.60, 0.00, wbList, c5Tmp),
        ("recurrent_relay", 0.90, 0.00, wbList, c5Tmp),
        ("recurrent_relay", 0.90, 0.55, wbList, c5Tmp),
        ("recurrent_relay", 0.90, 0.75, wbList, c5Tmp),
        ("recurrent_relay", 0.90, 0.90, wbList, c5Tmp),
        ("recurrent_relay", 0.60, 0.75, wbList, c5Tmp),
        ("ff_common_relay", 0.90, 0.85, wbList, c5Tmp),
    ]

    numShards = len(t5a) + len(t5b) + len(t5c)
    print(f"C5 disjoint sync (FF vs REC): {numShards} shards (288 runs) on {wEff} workers", flush=True)
    r5a, r5b, r5c = [], [], []
    with ProcessPoolExecutor(max_workers=wEff) as ex:
        futs = {}
        for tk in t5a:
            futs[ex.submit(runC5a4x4SyncShard, tk)] = "a"
        for tk in t5b:
            futs[ex.submit(runC5bRoutingSwitchShard, tk)] = "b"
        for tk in t5c:
            futs[ex.submit(runC5cMutualPullShard, tk)] = "c"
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
            if done % 4 == 0 or done == numShards:
                print(f"  [C5] {done}/{numShards} shards done | {time.time() - t0:.1f}s", flush=True)

    r5a.sort(key=lambda r: (r["arch"], r["vdd_V"], r["w_L2_V"], r["w_L3_V"]))
    r5b.sort(key=lambda r: (r["arch"], r["vdd_V"], r["w_AC_V"], r["w_BC_V"]))
    r5c.sort(key=lambda r: (r["topo"], r["vdd_V"], r["w_relay_V"], r["w_B_V"]))

    writeCsv(os.path.join(outDir, "c5a_4x4_sync_ff_vs_rec.csv"), c5aFields, r5a)
    writeCsv(os.path.join(outDir, "c5b_disjoint_routing_switch.csv"), c5bFields, r5b)
    writeCsv(os.path.join(outDir, "c5c_mutual_pulling.csv"), c5cFields, r5c)
    shutil.rmtree(c5Tmp, ignore_errors=True)
    print(f"C5 done ({len(r5a) + len(r5b) + len(r5c)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC6Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    c6Tmp = os.path.join(workRoot, "c6")
    shutil.rmtree(c6Tmp, ignore_errors=True)
    os.makedirs(c6Tmp, exist_ok=True)

    fAc = [float(2 + 3 * k) for k in range(30)]
    t6a = [
        (0.90, vDc, w, 0.14, fAc, c6Tmp)
        for vDc in (0.34, 0.42)
        for w in (0.45, 0.52, 0.60, 0.70, 0.80, 0.90)
    ] + [
        (0.60, 0.36, w, 0.12, fAc, c6Tmp)
        for w in (0.48, 0.60, 0.75)
    ]

    fPls = [float(2 + 2 * k) for k in range(30)]
    t6b = [
        (topo, w, 15.0, fPls, c6Tmp)
        for topo in ("single", "relay_2layer")
        for w in (0.48, 0.68, 0.90)
    ]

    fSh = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 48.0, 56.0, 64.0]
    t6c = [
        (sh, vDc, 0.70, fSh, c6Tmp)
        for sh in ("sine", "square50", "spike15", "saw_rise", "saw_fall")
        for vDc in (0.36, 0.44, 0.58)
    ]

    lags = [k / 24.0 for k in range(24)]
    t6d = [
        (cfg, w0, w1, fi, lags, c6Tmp)
        for (cfg, w0, w1) in (("sym_0p85_0p85", 0.85, 0.85), ("asym_0p90_0p58", 0.90, 0.58))
        for fi in (10.0, 20.0, 35.0)
    ]

    fEnv = [0.3, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.6, 4.2, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.5, 13.0, 14.5, 16.0]
    t6e = [
        ("single", 0.46, fEnv, c6Tmp),
        ("single", 0.60, fEnv, c6Tmp),
        ("relay_2layer", 0.48, fEnv, c6Tmp),
    ]

    numShards = len(t6a) + len(t6b) + len(t6c) + len(t6d) + len(t6e)
    print(f"C6 selective resonance: {numShards} shards (1,014 runs) on {workers} workers", flush=True)
    r6a, r6b, r6c, r6d, r6e = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in t6a:
            futs[ex.submit(runC6aAcResonanceShard, tk)] = "a"
        for tk in t6b:
            futs[ex.submit(runC6bPulseRateShard, tk)] = "b"
        for tk in t6c:
            futs[ex.submit(runC6cEqualRmsShapeShard, tk)] = "c"
        for tk in t6d:
            futs[ex.submit(runC6dCoincidenceDelayShard, tk)] = "d"
        for tk in t6e:
            futs[ex.submit(runC6eEnvelopeRateShard, tk)] = "e"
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
            if done % 10 == 0 or done == numShards:
                print(f"  [C6] {done}/{numShards} shards done | {time.time() - t0:.1f}s", flush=True)

    r6a.sort(key=lambda r: (r["vdd_V"], r["v_dc_V"], r["w_dram_V"], r["f_in_GHz"]))
    r6b.sort(key=lambda r: (r["topo"], r["w_dram_V"], r["f_pulse_GHz"]))
    r6c.sort(key=lambda r: (r["v_dc_V"], r["shape"], r["f_in_GHz"]))
    r6d.sort(key=lambda r: (r["w_cfg"], r["f_in_GHz"], r["phase_lag_frac"]))
    r6e.sort(key=lambda r: (r["topo"], r["v_dc_V"], r["f_env_GHz"]))

    writeCsv(os.path.join(outDir, "c6a_ac_resonance.csv"), c6aFields, r6a)
    writeCsv(os.path.join(outDir, "c6b_pulse_rate_resonance.csv"), c6bFields, r6b)
    writeCsv(os.path.join(outDir, "c6c_equal_rms_shape.csv"), c6cFields, r6c)
    writeCsv(os.path.join(outDir, "c6d_coincidence_delay.csv"), c6dFields, r6d)
    writeCsv(os.path.join(outDir, "c6e_envelope_rate.csv"), c6eFields, r6e)
    shutil.rmtree(c6Tmp, ignore_errors=True)
    print(f"C6 done ({len(r6a) + len(r6b) + len(r6c) + len(r6d) + len(r6e)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runSanityMode(outDir: str, workRoot: str):
    del outDir
    t0 = time.time()
    sTmp = os.path.join(workRoot, "sanity_w2")
    shutil.rmtree(sTmp, ignore_errors=True)
    os.makedirs(sTmp, exist_ok=True)
    print("Wave 2 sanity check (C4a, C4b, C4c, C5a FF/REC, C6c, C6d)", flush=True)

    r4a = runC4aDualAmFmShard((1.0, 1.7, 0.08, [0.15], sTmp, None))[0]
    print(f"  [C4a AM+FM] FM_iso={r4a['fm_isolation_dB']:.1f}dB (dF={r4a['fm_sig_GHz']:.2f}GHz) | AM_iso={r4a['am_isolation_dB']:.1f}dB (dE={r4a['am_sig_V']:.3f}V)", flush=True)

    r4b = runC4bFdmShard((4, 1, [1.0, 0.6, 0.8, 0.4], [0.04], sTmp, None))[0]
    print(f"  [C4b 4-FDM] tone_R2={r4b['tone_r2']:.4f} | SINAD={r4b['sinad_dB']:.1f}dB | max_IMD={r4b['imd_max_GHz']:.3f}GHz", flush=True)

    r4m = runC4cMixingShard(("stacked_tail_M10_M12", 0.10, [0.10], sTmp, None))[0]
    print(f"  [C4c Mix  ] dF(f1)={r4m['df_f1_GHz']:.2f} dF(f2)={r4m['df_f2_GHz']:.2f} | beat(f2-f1)={r4m['df_diff_GHz']:.3f} sum={r4m['df_sum_GHz']:.3f} GHz", flush=True)

    r5f = runC5a4x4SyncShard(("FF", 0.60, 0.75, [0.75], sTmp, None))[0]
    r5r = runC5a4x4SyncShard(("REC", 0.60, 0.75, [0.75], sTmp, None))[0]
    print(f"  [C5a FF   ] F=[{r5f['f_L1_GHz']:.1f},{r5f['f_L2_GHz']:.1f},{r5f['f_L3_GHz']:.1f},{r5f['f_L4_GHz']:.1f}] | PLV(L1-L4)={r5f['plv_best_L1L4']:.3f} ({r5f['rat_L1L4']})", flush=True)
    print(f"  [C5a REC  ] F=[{r5r['f_L1_GHz']:.1f},{r5r['f_L2_GHz']:.1f},{r5r['f_L3_GHz']:.1f},{r5r['f_L4_GHz']:.1f}] | PLV(L1-L4)={r5r['plv_best_L1L4']:.3f} ({r5r['rat_L1L4']})", flush=True)

    r6s = runC6cEqualRmsShapeShard(("spike15", 0.36, 0.70, [20.0], sTmp))[0]
    r6n = runC6cEqualRmsShapeShard(("sine", 0.36, 0.70, [20.0], sTmp))[0]
    print(f"  [C6c Shape] RMS=({r6s['v_in_rms_ac_V']:.4f},{r6n['v_in_rms_ac_V']:.4f}V) | spike15 F={r6s['f_out_GHz']:.2f}GHz vs sine F={r6n['f_out_GHz']:.2f}GHz", flush=True)

    r6d = runC6dCoincidenceDelayShard(("sym_0p85_0p85", 0.85, 0.85, 20.0, [0.0, 0.5], sTmp))
    print(f"  [C6d Delay] in-phase L2={r6d[0]['f_bus2_GHz']:.2f}GHz (sw={r6d[0]['sw_bus2_V']:.2f}V) vs anti-phase L2={r6d[1]['f_bus2_GHz']:.2f}GHz (sw={r6d[1]['sw_bus2_V']:.2f}V)", flush=True)

    shutil.rmtree(sTmp, ignore_errors=True)
    print(f"Wave 2 sanity passed in {time.time() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Wave 2 Spectre Worker (C4, C5, C6)")
    parser.add_argument("--mode", choices=["sanity", "c4", "c5", "c6", "all"], required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--outDir", "--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    parser.add_argument("--workRoot", "--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = parser.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanityMode(args.outDir, args.workRoot)
    elif args.mode == "c4":
        runC4Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c5":
        runC5Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c6":
        runC6Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "all":
        runC4Campaign(args.outDir, args.workRoot, args.workers)
        runC5Campaign(args.outDir, args.workRoot, args.workers)
        runC6Campaign(args.outDir, args.workRoot, args.workers)


if __name__ == "__main__":
    main()
