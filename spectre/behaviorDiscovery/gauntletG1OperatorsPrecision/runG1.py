#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Multi-process sharded Spectre runner for Gauntlet Stage G1:
Multi-feature mathematical operators and precision-boosting topologies (0.5 ps strobe).

  - G1a: 13T heterodyne FDM vector inner product (K=4, K=8, f_IF = 0.30 GHz parity-protected
         against stim*stim and bl*bl even-order beats), homodyne (f_IF = 0) DC control,
         and direct V_cap transfer calibration H_cap(f_k).
  - G1b: 13T complex I/Q quadrature multiplexing (2K = 8 and 16 orthogonal real channels
         in one 13T cell, measuring ring group-delay de-rotation and I-to-Q isolation)
         plus 13T complex Hermitian inner product z_x^H z_w at f_IF = 0.30 GHz.
  - G1c: Simultaneous multi-tone AM (4 primes on vbias) and multi-tone FM (4 disjoint primes
         on stim) carrying 8 concurrent signals on one 13T cell driving an FO=1 downstream load.
  - G1d: Precision boosters:
         (1) 13T K=2 radix-16 spectral bit-slicing (signed 8-bit grid [-127..+127]),
         (2) 26T differential pair (f_P - f_N) cancelling even-order IMD2 across K=2,5,8.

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
tRefS = 3.5e-9  # Phase reference start time (s) for AC cosine/sine sources

# Mod-6 2nd- and 3rd-order-free carrier grid in units of 0.1 GHz:
# f_stim = 2 mod 6, f_IF = 3 mod 6 -> f_bl = 5 mod 6, preventing stim^2, bl^2,
# cross stim*bl (m!=k), and cubic intermodulation beats from landing at f_IF = 0.30 GHz.
# K=4 subset [0.8, 2.0, 3.8, 6.2] GHz also forms a Golomb ruler (zero 4th-order cross-terms).
hetMod6Ghz = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
hetK4Idx = [0, 1, 2, 4]
fIfGhz = 0.30

# Prime carrier grid (GHz) for single-port FDM, I/Q, and 26T differential pair
fdmPrimesGhz = [0.7, 1.3, 2.3, 3.7, 5.3, 7.1, 8.9, 10.7]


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
    """
    Phase-referenced multi-tone least-squares fit:
      y(t) = c0 + sum_k [a_k cos(2*pi*f_k*(t - tRef)) + b_k sin(2*pi*f_k*(t - tRef))]
    Returns (dc, amps, cosC, sinC, r2, rmsRes).
    """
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


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.04):
    """Extract per-cycle rising edges, peaks, peak-to-peak envelope, and instantaneous frequency (GHz)."""
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], [])
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], ([], [])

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
    """
    Build a series chain of Spectre vsource sine elements for terms (freqGhz, cosAmpV, sinAmpV).
    Uses a*cos(wt) + b*sin(wt) = R*sin(wt + atan2(a, b)), matching Spectre's
    ampl * sin(2*pi*freq*(t - delay) + deg2rad(sinephase)) convention.
    """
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


g1aFields = [
    "sample_id", "mode", "k_dim", "a_sc_V", "true_dot_V2", "norm_x2_V2", "norm_w2_V2",
    "f_dc_GHz", "if_cos_GHz", "if_sin_GHz", "if_mag_GHz", "if_phase_deg",
    "fm_r2_if", "p_avg_uW",
]

g1aHcapFields = ["tone_idx", "f_bl_GHz", "v_bl_amp_V", "v_cap_amp_V", "h_cap_mag", "h_cap_phase_deg"]
g1aHmixFields = ["tone_idx", "f_stim_GHz", "f_bl_GHz", "mix_cos_GHz", "mix_sin_GHz", "h_mix_mag_GHz", "h_mix_norm", "h_mix_phase_deg"]


def _runG1aHmixSingle(args):
    """Single-tone-pair active series-stacked tail mixing probe measuring H_mix(f_k) with M10/M12 C_gd feedforward."""
    toneIdx, fSt, workRoot = args
    fBl = fSt + fIfGhz
    aCal = 0.020
    sd = os.path.join(workRoot, f"hmix_t{toneIdx:02d}")
    termsSt = [(fSt, aCal, 0.0)]
    termsBl = [(fBl, aCal, 0.0)]
    lines = [
        f"// G1a Active H_mix Probe | tone={toneIdx} f_st={fSt}G f_bl={fBl}G",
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
    ] + buildToneChain("ST", "st_0", "stim", termsSt) + buildToneChain("BL", "bl_0", "bl", termsBl) + [
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
    ]
    rawPath, _ = runSpectreJob(sd, "\n".join(lines))
    fitFreqs = [fIfGhz * 1e9, fSt * 1e9, fBl * 1e9]
    res = None
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
        _, amps, cosC, sinC, _, _ = fitMultiFreq(tFr, fInst, fitFreqs)
        # RC phase lag -phi yields cos(w_IF*t - phi) = cos(phi)*cos + sin(phi)*sin -> lag = -atan2(sinC, cosC)
        res = {
            "tone_idx": toneIdx,
            "f_stim_GHz": round(fSt, 3),
            "f_bl_GHz": round(fBl, 3),
            "mix_cos_GHz": round(cosC[0], 6),
            "mix_sin_GHz": round(sinC[0], 6),
            "h_mix_mag_GHz": round(amps[0], 6),
            "h_mix_norm": 1.0,
            "h_mix_phase_deg": round(-math.degrees(math.atan2(sinC[0], cosC[0])), 2),
        }
    shutil.rmtree(sd, ignore_errors=True)
    return res


def runG1aHmixCal(workRoot: str, workers: int = 8):
    """Run all 8 active mixing probes in parallel to measure H_mix(f_k) across hetMod6Ghz."""
    tasks = [(i, fSt, workRoot) for i, fSt in enumerate(hetMod6Ghz)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for r in ex.map(_runG1aHmixSingle, tasks):
            rows.append(r)
    rows.sort(key=lambda r: r["tone_idx"])
    # Normalize relative to low-frequency asymptote (tone 0 / 0.977 so DC gain = 1.000)
    mDc = rows[0]["h_mix_mag_GHz"] / 0.977 if rows and rows[0]["h_mix_mag_GHz"] > 1e-6 else 1.0
    for r in rows:
        r["h_mix_norm"] = round(r["h_mix_mag_GHz"] / mDc, 5)
    return rows


def runG1aHcapCal(workRoot: str):
    """Measure M11 + C0 (10 fF) complex RC transfer H_cap(f) across all 8 bitline frequencies."""
    shardDir = os.path.join(workRoot, "g1a_hcap_cal")
    blFreqs = [f + fIfGhz for f in hetMod6Ghz]
    termsBl = [(fb, 0.012, 0.0) for fb in blFreqs]
    lines = [
        "// G1a H_cap(f) Complex RC Transfer Calibration",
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
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    freqsHz = [fb * 1e9 for fb in blFreqs]
    for sig in iterNutasciiBlocks(rawPath):
        tu, vBl = resampleUniform(sig["time"], sig["bl"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, vCap = resampleUniform(sig["time"], sig["cap0"], 4.0e-9, 14.0e-9, 0.5e-12)
        _, aBl, cBl, sBl, _, _ = fitMultiFreq(tu, vBl, freqsHz)
        _, aCp, cCp, sCp, _, _ = fitMultiFreq(tu, vCap, freqsHz)
        for i, fb in enumerate(blFreqs):
            zBl = complex(cBl[i], -sBl[i])  # Re(z * exp(j*w*t)) = c*cos + s*sin -> z = c - j*s
            zCp = complex(cCp[i], -sCp[i])
            hC = zCp / zBl if abs(zBl) > 1e-9 else 0j
            rows.append({
                "tone_idx": i,
                "f_bl_GHz": round(fb, 3),
                "v_bl_amp_V": round(aBl[i], 6),
                "v_cap_amp_V": round(aCp[i], 6),
                "h_cap_mag": round(abs(hC), 5),
                "h_cap_phase_deg": round(math.degrees(cmath.phase(hC)), 2),
            })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runG1aHeterodyneBatchShard(args):
    """Run a batch of signed vector pairs (x, w) on one 13T cell in heterodyne or homodyne mode."""
    mode, kDim, aSc, chunkId, vecPairs, hCapInv, workRoot = args
    # hCapInv: optional list of (invMag, leadPhaseRad) for pre-equalized mode
    tag = f"g1a_{mode}_k{kDim}_ch{chunkId:02d}"
    shardDir = os.path.join(workRoot, tag)
    fStim = [hetMod6Ghz[i] for i in hetK4Idx] if kDim == 4 else hetMod6Ghz[:kDim]
    fIf = 0.0 if mode == "homodyne_ctrl" else fIfGhz
    rows = []

    for idx, (xVec, wVec) in enumerate(vecPairs):
        sdI = os.path.join(shardDir, f"v{idx:02d}")
        termsSt = [(fStim[m], xVec[m] * aSc, 0.0) for m in range(kDim)]
        termsBl = []
        for m in range(kDim):
            fb = fStim[m] + fIf
            amp = wVec[m] * aSc
            if hCapInv is not None:
                invMag, leadRad = hCapInv[m]
                # Pre-equalize amplitude and phase: ampEq * cos(wt + lead) = ampEq * (cos(lead)*cos - sin(lead)*sin)
                ampEq = amp * invMag
                termsBl.append((fb, ampEq * math.cos(leadRad), -ampEq * math.sin(leadRad)))
            else:
                termsBl.append((fb, amp, 0.0))

        lines = [
            f"// G1a Heterodyne Dot Product | {tag} idx={idx}",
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
        ] + buildToneChain("ST", "st_0", "stim", termsSt) + buildToneChain("BL", "bl_0", "bl", termsBl) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim]
        if fIf > 0:
            fitFreqs += [(f + fIf) * 1e9 for f in fStim]
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            fDc, amps, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
            trueDot = sum((xVec[m] * aSc) * (wVec[m] * aSc) for m in range(kDim))
            nx2 = sum((xVec[m] * aSc) ** 2 for m in range(kDim))
            nw2 = sum((wVec[m] * aSc) ** 2 for m in range(kDim))
            rows.append({
                "sample_id": f"{tag}_v{idx:02d}",
                "mode": mode,
                "k_dim": kDim,
                "a_sc_V": aSc,
                "true_dot_V2": round(trueDot, 8),
                "norm_x2_V2": round(nx2, 8),
                "norm_w2_V2": round(nw2, 8),
                "f_dc_GHz": round(fDc, 5),
                "if_cos_GHz": round(cosC[0], 5),
                "if_sin_GHz": round(sinC[0], 5),
                "if_mag_GHz": round(amps[0], 5),
                "if_phase_deg": round(math.degrees(math.atan2(sinC[0], cosC[0])), 2),
                "fm_r2_if": round(fmR2, 5),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


g1bIqFields = [
    "sample_id", "k_complex", "n_real_ch", "test_type", "a_sc_V",
    "tau_ring_est_ps", "raw_iq_iso_dB", "derot_iq_iso_dB",
    "vec_r2_raw", "vec_r2_derot", "sinad_dB", "p_avg_uW",
]

g1bCdotFields = [
    "sample_id", "k_complex", "true_re_V2", "true_im_V2",
    "meas_if_cos_GHz", "meas_if_sin_GHz", "fm_r2", "p_avg_uW",
]


def runG1bIqCapacityShard(args):
    """Evaluate 2K = 8 and 16 orthogonal real I/Q channels in one 13T cell with group-delay calibration."""
    kC, aSc, cases, workRoot = args
    primes = fdmPrimesGhz[:kC]
    tag = f"g1b_iq_k{kC}_a{int(round(aSc * 1e3))}m"
    shardDir = os.path.join(workRoot, tag)
    rows = []

    tauRingS = 0.0
    for cIdx, (testType, aVec, bVec) in enumerate(cases):
        sdI = os.path.join(shardDir, f"c{cIdx:02d}")
        terms = [(primes[m], aVec[m] * aSc, bVec[m] * aSc) for m in range(kC)]
        lines = [
            f"// G1b I/Q Quadrature | {tag} {testType}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL   (bl 0)    vsource dc=0.90 type=dc",
            "V_ST0  (st_0 0)  vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
        ] + buildToneChain("ST", "st_0", "stim", terms) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        fundHz = [f * 1e9 for f in primes]
        candImd = []
        for i in range(kC):
            candImd.append(2.0 * primes[i] * 1e9)
            for j in range(i + 1, kC):
                candImd.append(abs(primes[j] - primes[i]) * 1e9)
                candImd.append((primes[j] + primes[i]) * 1e9)
        imdHz, used = [], list(fundHz)
        for fc in candImd:
            if fc > 0.05e9 and all(abs(fc - u) > 0.05e9 for u in used):
                imdHz.append(fc)
                used.append(fc)

        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            _, ampsAll, cosAll, sinAll, _, rmsRes = fitMultiFreq(tFr, fInst, fundHz + imdHz)
            cosF = cosAll[:kC]
            sinF = sinAll[:kC]
            ampsF = ampsAll[:kC]
            imdA = ampsAll[kC:]

            # Linear phase lag from pure-I calibration: cos(w*(t - tau)) -> atan2(sinF, cosF) = +w*tau
            if testType == "cal_pure_I":
                wRad = [2.0 * math.pi * f * 1e9 for f in primes]
                rawAngs = [math.atan2(sinF[m], cosF[m]) for m in range(kC)]
                angs = [rawAngs[0]]
                for m in range(1, kC):
                    aM = rawAngs[m]
                    while aM - angs[-1] < -math.pi:
                        aM += 2.0 * math.pi
                    while aM - angs[-1] > math.pi:
                        aM -= 2.0 * math.pi
                    angs.append(aM)
                tauRingS = sum(wRad[m] * angs[m] for m in range(kC)) / sum(w * w for w in wRad)

            # De-rotate recovered phasors by -w * tauRingS
            aDerot, bDerot = [], []
            for m in range(kC):
                d = 2.0 * math.pi * primes[m] * 1e9 * tauRingS
                cd, sdVal = math.cos(d), math.sin(d)
                aDerot.append(cosF[m] * cd + sinF[m] * sdVal)
                bDerot.append(-cosF[m] * sdVal + sinF[m] * cd)

            if testType == "cal_pure_I":
                pSigRaw = sum(x * x for x in cosF)
                pBleedRaw = sum(x * x for x in sinF)
                pSigD = sum(x * x for x in aDerot)
                pBleedD = sum(x * x for x in bDerot)
                rawIso = 10.0 * math.log10(max(pSigRaw, 1e-18) / max(pBleedRaw, 1e-18))
                derotIso = 10.0 * math.log10(max(pSigD, 1e-18) / max(pBleedD, 1e-18))
            elif testType == "cal_pure_Q":
                pSigRaw = sum(x * x for x in sinF)
                pBleedRaw = sum(x * x for x in cosF)
                pSigD = sum(x * x for x in bDerot)
                pBleedD = sum(x * x for x in aDerot)
                rawIso = 10.0 * math.log10(max(pSigRaw, 1e-18) / max(pBleedRaw, 1e-18))
                derotIso = 10.0 * math.log10(max(pSigD, 1e-18) / max(pBleedD, 1e-18))
            else:
                rawIso, derotIso = 0.0, 0.0

            true2k = [aVec[m] * aSc for m in range(kC)] + [bVec[m] * aSc for m in range(kC)]
            raw2k = cosF + sinF
            der2k = aDerot + bDerot

            def corrR2(xs, ys):
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                num = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs)))
                den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
                return (num / den) ** 2 if den > 1e-18 else 0.0

            sigP = sum(0.5 * a * a for a in ampsF)
            imdP = sum(0.5 * a * a for a in imdA) + rmsRes * rmsRes
            sinad = 10.0 * math.log10(max(sigP, 1e-18) / max(imdP, 1e-18))

            rows.append({
                "sample_id": f"{tag}_{testType}",
                "k_complex": kC,
                "n_real_ch": 2 * kC,
                "test_type": testType,
                "a_sc_V": aSc,
                "tau_ring_est_ps": round(tauRingS * 1e12, 3),
                "raw_iq_iso_dB": round(rawIso, 2),
                "derot_iq_iso_dB": round(derotIso, 2),
                "vec_r2_raw": round(corrR2(true2k, raw2k), 5),
                "vec_r2_derot": round(corrR2(true2k, der2k), 5),
                "sinad_dB": round(sinad, 2),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runG1bComplexDotShard(args):
    """Evaluate 13T complex Hermitian inner product z_x^H z_w (Re and Im at f_IF = 0.30 GHz)."""
    chunkId, pairs, hCapInv, workRoot = args
    kC = 4
    aSc = 0.015
    fStim = [hetMod6Ghz[i] for i in hetK4Idx]
    tag = f"g1b_cdot_ch{chunkId:02d}"
    shardDir = os.path.join(workRoot, tag)
    rows = []

    for idx, (zxList, zwList) in enumerate(pairs):
        sdI = os.path.join(shardDir, f"p{idx:02d}")
        # Re(z * exp(j*w*t)) = a*cos(wt) - b*sin(wt)
        termsSt = [(fStim[m], zxList[m].real * aSc, -zxList[m].imag * aSc) for m in range(kC)]
        termsBl = []
        for m in range(kC):
            fb = fStim[m] + fIfGhz
            zw = zwList[m] * aSc
            if hCapInv is not None:
                invMag, leadRad = hCapInv[m]
                zw = zw * invMag * cmath.exp(1j * leadRad)
            termsBl.append((fb, zw.real, -zw.imag))

        lines = [
            f"// G1b Complex Hermitian Dot Product | {tag} idx={idx}",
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
        ] + buildToneChain("ST", "st_0", "stim", termsSt) + buildToneChain("BL", "bl_0", "bl", termsBl) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        fitFreqs = [fIfGhz * 1e9] + [f * 1e9 for f in fStim] + [(f + fIfGhz) * 1e9 for f in fStim]
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            _, _, cosC, sinC, fmR2, _ = fitMultiFreq(tFr, fInst, fitFreqs)
            # Re((zx^* zw) * exp(j*w_IF*t)) = Re(dot)*cos(w_IF*t) - Im(dot)*sin(w_IF*t)
            zDot = sum(zxList[m].conjugate() * zwList[m] for m in range(kC)) * (aSc ** 2)
            rows.append({
                "sample_id": f"{tag}_p{idx:02d}",
                "k_complex": kC,
                "true_re_V2": round(zDot.real, 8),
                "true_im_V2": round(zDot.imag, 8),
                "meas_if_cos_GHz": round(cosC[0], 5),
                "meas_if_sin_GHz": round(-sinC[0], 5),
                "fm_r2": round(fmR2, 5),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


g1cFields = [
    "sample_id", "prof_id", "a_fm_V", "a_am_V",
    "fm_sig_rms_GHz", "fm_bleed_rms_GHz", "fm_iso_dB", "fm_tone_r2",
    "am_sig_rms_V", "am_bleed_rms_V", "am_iso_dB", "am_tone_r2",
    "p_total_uW",
]


def runG1cMultitoneAmFmShard(args):
    """Drive 4 disjoint FM primes on stim and 4 disjoint AM primes on vbias into an FO=1 downstream cell."""
    profId, wFm, wAm, aFm, aAmList, workRoot, wfDir = args
    fFm = [0.7, 1.3, 2.3, 3.7]
    fAm = [0.5, 1.1, 1.9, 2.9]
    tag = f"g1c_p{profId}_afm{int(round(aFm * 1e3))}m"
    shardDir = os.path.join(workRoot, tag)
    rows = []

    for idx, aAm in enumerate(aAmList):
        sdI = os.path.join(shardDir, f"am{idx:02d}")
        termsSt = [(fFm[m], wFm[m] * aFm, 0.0) for m in range(4)]
        termsVb = [(fAm[m], wAm[m] * aAm, 0.0) for m in range(4)]
        lines = [
            f"// G1c 4-Tone FM + 4-Tone AM Tensor Stream @ FO=1 | {tag} a_am={aAm}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD   (vdd_r 0) vsource dc=0.90 type=dc",
            f"V_WL    (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL    (bl 0)    vsource dc=0.90 type=dc",
            "V_ST0   (st_0 0)  vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_VB0   (vb_0 0)  vsource dc=0.50 type=dc",
            "V_VB_L  (vb_l 0)  vsource dc=0.50 type=dc",
        ] + buildToneChain("ST", "st_0", "stim", termsSt) + buildToneChain("VB", "vb_0", "vbias", termsVb) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "X1 (vdd_r 0 vout bl wl vb_l  vout1 cap1 vgnd1 n1_1) larsh_cell",
            "ic vout=0 vout1=0 cap0=0 vgnd0=0 n1_0=0 cap1=0 vgnd1=0 n1_1=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        allHz = [f * 1e9 for f in fFm] + [f * 1e9 for f in fAm]
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, tPk, envPp, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            _, fAmps, _, _, _, _ = fitMultiFreq(tFr, fInst, allHz)
            _, eAmps, _, _, _, _ = fitMultiFreq(tPk, envPp, allHz)

            fmSig = fAmps[:4]
            fmBleed = fAmps[4:]
            amBleed = eAmps[:4]
            amSig = eAmps[4:]

            fmSigRms = math.sqrt(sum(x * x for x in fmSig) / 4.0)
            fmBldRms = math.sqrt(sum(x * x for x in fmBleed) / 4.0)
            amSigRms = math.sqrt(sum(x * x for x in amSig) / 4.0)
            amBldRms = math.sqrt(sum(x * x for x in amBleed) / 4.0)
            fmIso = 20.0 * math.log10(max(fmSigRms, 1e-9) / max(fmBldRms, 1e-9)) if aFm > 0 else 0.0
            amIso = 20.0 * math.log10(max(amSigRms, 1e-9) / max(amBldRms, 1e-9)) if aAm > 0 else 0.0

            def cr2(xs, ys):
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                num = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs)))
                den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
                return (num / den) ** 2 if den > 1e-18 else 1.0

            rows.append({
                "sample_id": f"{tag}_am{idx:02d}",
                "prof_id": profId,
                "a_fm_V": aFm,
                "a_am_V": aAm,
                "fm_sig_rms_GHz": round(fmSigRms, 4),
                "fm_bleed_rms_GHz": round(fmBldRms, 5),
                "fm_iso_dB": round(fmIso, 2),
                "fm_tone_r2": round(cr2(wFm, fmSig), 5) if aFm > 0 else 1.0,
                "am_sig_rms_V": round(amSigRms, 5),
                "am_bleed_rms_V": round(amBldRms, 5),
                "am_iso_dB": round(amIso, 2),
                "am_tone_r2": round(cr2(wAm, amSig), 5) if aAm > 0 else 1.0,
                "p_total_uW": round(pUw, 3),
            })
            if wfDir and profId == 1 and abs(aFm - 0.015) < 1e-4 and abs(aAm - 0.045) < 1e-4:
                saveTraceCsv(os.path.join(wfDir, "wf_g1c_8tone_finst.csv"), {"t_fr_s": tFr, "f_inst_GHz": fInst})
                saveTraceCsv(os.path.join(wfDir, "wf_g1c_8tone_env.csv"), {"t_pk_s": tPk, "env_pp_V": envPp})
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


g1dSliceFields = [
    "sample_id", "x_int8", "x_msb", "x_lsb",
    "c1_msb_GHz", "s1_msb_GHz", "c2_lsb_GHz", "s2_lsb_GHz", "p_avg_uW",
]

g1dDiffFields = [
    "sample_id", "k_tones", "amp_scale_V",
    "sinad_single_dB", "sinad_diff_dB", "sinad_gain_dB",
    "imd2_max_single_GHz", "imd2_max_diff_GHz", "imd2_suppression_dB",
    "imd3_max_diff_GHz", "enob_single", "enob_diff", "p_total_uW",
]


def runG1dBitsliceShard(args):
    """13T K=2 radix-16 spectral bit-slicing across signed 8-bit integer range [-127..+127]."""
    chunkId, int8Vals, workRoot = args
    aStep = 0.015 / 8.0  # 15 mV max per nibble (~29.5 dB single-cell SINAD regime)
    tag = f"g1d_slice_ch{chunkId:02d}"
    shardDir = os.path.join(workRoot, tag)
    rows = []

    for idx, xVal in enumerate(int8Vals):
        # Balanced radix-16 signed decomposition: x = 16*msb + lsb with lsb in [-8..+7]
        xMsb = int(round(xVal / 16.0))
        xLsb = xVal - 16 * xMsb
        sdI = os.path.join(shardDir, f"x{idx:02d}")
        terms = [(0.7, xMsb * aStep, 0.0), (1.3, xLsb * aStep, 0.0)]
        lines = [
            f"// G1d 13T Radix-16 Spectral Bit-Slice | x={xVal} (msb={xMsb}, lsb={xLsb})",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL   (bl 0)    vsource dc=0.90 type=dc",
            "V_ST0  (st_0 0)  vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
        ] + buildToneChain("ST", "st_0", "stim", terms) + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tFr, fInst) = extractCyclesStrict(tu, vu, minSwing=0.04)
            _, _, cosC, sinC, _, _ = fitMultiFreq(tFr, fInst, [0.7e9, 1.3e9])
            rows.append({
                "sample_id": f"{tag}_x{idx:02d}",
                "x_int8": xVal,
                "x_msb": xMsb,
                "x_lsb": xLsb,
                "c1_msb_GHz": round(cosC[0], 6),
                "s1_msb_GHz": round(sinC[0], 6),
                "c2_lsb_GHz": round(cosC[1], 6),
                "s2_lsb_GHz": round(sinC[1], 6),
                "p_avg_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def _evalModel(tPts, dc, cosC, sinC, freqsHz, tRef=tRefS):
    wList = [2.0 * math.pi * f for f in freqsHz]
    out = []
    for t in tPts:
        dt = t - tRef
        val = dc
        for j, w in enumerate(wList):
            ang = w * dt
            val += cosC[j] * math.cos(ang) + sinC[j] * math.sin(ang)
        out.append(val)
    return out


def _interpCubicLagrange(tSrc, ySrc, tDst):
    """4-point cubic Lagrange interpolation for pre-residualized small-amplitude series."""
    n = len(tSrc)
    if n < 4:
        return [0.0] * len(tDst)
    out = []
    j = 1
    for t in tDst:
        while j < n - 3 and tSrc[j + 1] < t:
            j += 1
        idx0 = max(0, min(j - 1, n - 4))
        xs = tSrc[idx0 : idx0 + 4]
        ys = ySrc[idx0 : idx0 + 4]
        val = 0.0
        for a in range(4):
            num, den = 1.0, 1.0
            xa = xs[a]
            for b in range(4):
                if b != a:
                    num *= (t - xs[b])
                    den *= (xa - xs[b])
            if abs(den) > 1e-36:
                val += ys[a] * (num / den)
        out.append(val)
    return out


def runG1dDiffPairShard(args):
    """26T differential pair (X_P driven +v_ac, X_N driven -v_ac) cancelling even-order IMD2."""
    kTones, ampScales, workRoot = args
    primes = fdmPrimesGhz[:kTones]
    weights = [1.0, 0.65, 0.85, 0.50, 0.90, 0.60, 0.75, 0.70][:kTones]
    tag = f"g1d_diff_k{kTones}"
    shardDir = os.path.join(workRoot, tag)
    rows = []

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
        if 0.05e9 < fc < 24.0e9 and all(abs(fc - u) > 0.05e9 for u in used):
            imd2Hz.append(fc)
            used.append(fc)
    for fc in candImd3:
        if 0.05e9 < fc < 24.0e9 and all(abs(fc - u) > 0.05e9 for u in used):
            imd3Hz.append(fc)
            used.append(fc)
    allHz = fundHz + imd2Hz + imd3Hz

    for idx, aSc in enumerate(ampScales):
        sdI = os.path.join(shardDir, f"s{idx:02d}")
        termsP = [(primes[m], +weights[m] * aSc, 0.0) for m in range(kTones)]
        termsN = [(primes[m], -weights[m] * aSc, 0.0) for m in range(kTones)]
        lines = [
            f"// G1d 26T Differential Pair IMD2 Cancellation | K={kTones} a_sc={aSc}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
            "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
            f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL   (bl 0)    vsource dc=0.90 type=dc",
            "V_ST0  (st_0 0)  vsource type=pulse val0=0 val1=0.65 delay=2.5n rise=10p fall=10p width=20n period=100n",
        ] + buildToneChain("STP", "st_0", "stim_p", termsP) + buildToneChain("STN", "st_0", "stim_n", termsN) + [
            "XP (vdd_r 0 stim_p bl wl vbias vout_p cap_p vg_p n1_p) larsh_cell",
            "XN (vdd_r 0 stim_n bl wl vbias vout_n cap_n vg_n n1_n) larsh_cell",
            "ic vout_p=0 cap_p=0 vg_p=0 n1_p=0 vout_n=0 cap_n=0 vg_n=0 n1_n=0",
            "save vout_p vout_n V_VDD:p",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
        rawPath, _ = runSpectreJob(sdI, "\n".join(lines))
        for sig in iterNutasciiBlocks(rawPath):
            pUw = computePowerUw(sig["time"], 0.90, sig["V_VDD:p"], 4.0e-9, 14.0e-9)
            tu, vp = resampleUniform(sig["time"], sig["vout_p"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, vn = resampleUniform(sig["time"], sig["vout_n"], 4.0e-9, 14.0e-9, 0.5e-12)
            _, _, _, (tfP, fiP) = extractCyclesStrict(tu, vp, minSwing=0.04)
            _, _, _, (tfN, fiN) = extractCyclesStrict(tu, vn, minSwing=0.04)

            # Interpolation-free harmonic subtraction on fundamentals + IMD2 + IMD3,
            # paired with 4-point cubic subtraction 0.5*(r_p(t) - r_n(t)) on pre-residualized noise/IMD4+.
            dcP, aS, cosP, sinP, _, resS = fitMultiFreq(tfP, fiP, allHz)
            dcN, _, cosN, sinN, _, _ = fitMultiFreq(tfN, fiN, allHz)

            aD = [
                0.5 * math.hypot(cosP[j] - cosN[j], sinP[j] - sinN[j])
                for j in range(len(allHz))
            ]

            ypHat = _evalModel(tfP, dcP, cosP, sinP, allHz)
            ynHat = _evalModel(tfN, dcN, cosN, sinN, allHz)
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
            mI3D = max(i3D) if i3D else 0.0
            suppDb = 20.0 * math.log10(max(mI2S, 1e-9) / max(mI2D, 1e-9))

            rows.append({
                "sample_id": f"{tag}_s{idx:02d}",
                "k_tones": kTones,
                "amp_scale_V": aSc,
                "sinad_single_dB": round(sinadS, 2),
                "sinad_diff_dB": round(sinadD, 2),
                "sinad_gain_dB": round(sinadD - sinadS, 2),
                "imd2_max_single_GHz": round(mI2S, 5),
                "imd2_max_diff_GHz": round(mI2D, 5),
                "imd2_suppression_dB": round(suppDb, 2),
                "imd3_max_diff_GHz": round(mI3D, 5),
                "enob_single": round((sinadS - 1.76) / 6.02, 2),
                "enob_diff": round((sinadD - 1.76) / 6.02, 2),
                "p_total_uW": round(pUw, 3),
            })
        shutil.rmtree(sdI, ignore_errors=True)
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def _genG1aVectors(kDim: int, nTotal: int, seed: int):
    rng = random.Random(seed)
    pairs = []
    # First 6 anchor pairs: zero baseline, pure ||x||^2 bias, two orthogonal pairs, +max, -max
    if kDim == 4:
        pairs.extend([
            ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
            ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]),
            ([1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]),
            ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
            ([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]),
        ])
    else:
        pairs.extend([
            ([0.0] * 8, [0.0] * 8),
            ([1.0] * 8, [0.0] * 8),
            ([1.0] * 8, [1.0, -1.0] * 4),
            ([1.0, -1.0] * 4, [1.0, 1.0, -1.0, -1.0] * 2),
            ([1.0] * 8, [1.0] * 8),
            ([1.0] * 8, [-1.0] * 8),
        ])
    while len(pairs) < nTotal:
        xv = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(kDim)]
        wv = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(kDim)]
        pairs.append((xv, wv))
    return pairs


def _genG1bComplexPairs(nTotal: int, seed: int):
    rng = random.Random(seed)
    pairs = [
        ([1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j], [1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j]),
        ([1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j], [0 + 1j, 0 + 1j, 0 + 1j, 0 + 1j]),
        ([1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j], [1 + 0j, 0 + 1j, -1 + 0j, 0 - 1j]),
        ([1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j], [1 + 0j, -1 + 0j, 0 + 1j, 0 - 1j]),
    ]
    while len(pairs) < nTotal:
        zx = [complex(round(rng.uniform(-0.85, 0.85), 3), round(rng.uniform(-0.85, 0.85), 3)) for _ in range(4)]
        zw = [complex(round(rng.uniform(-0.85, 0.85), 3), round(rng.uniform(-0.85, 0.85), 3)) for _ in range(4)]
        pairs.append((zx, zw))
    return pairs


def runAllG1(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    tmp = os.path.join(workRoot, "g1")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    print("G1 Step 0: Measuring M11+C0 H_cap(f) transfer", flush=True)
    hcapRows = runG1aHcapCal(tmp)
    writeCsv(os.path.join(outDir, "g1a_hcap_transfer.csv"), g1aHcapFields, hcapRows)
    hInvAll = [
        (1.0 / max(r["h_cap_mag"], 0.1), -math.radians(r["h_cap_phase_deg"]))
        for r in hcapRows
    ]
    hInvK4 = [hInvAll[i] for i in hetK4Idx]
    print(
        f"  H_cap({hcapRows[0]['f_bl_GHz']:.1f}G)={hcapRows[0]['h_cap_mag']:.3f} ({hcapRows[0]['h_cap_phase_deg']:+.1f} deg) | "
        f"H_cap({hcapRows[4]['f_bl_GHz']:.1f}G)={hcapRows[4]['h_cap_mag']:.3f} ({hcapRows[4]['h_cap_phase_deg']:+.1f} deg) | "
        f"H_cap({hcapRows[7]['f_bl_GHz']:.1f}G)={hcapRows[7]['h_cap_mag']:.3f} ({hcapRows[7]['h_cap_phase_deg']:+.1f} deg)",
        flush=True,
    )

    v4 = _genG1aVectors(4, 20, seed=101)
    v8 = _genG1aVectors(8, 20, seed=202)
    tG1a = []
    for c in range(4):
        tG1a.append(("het_raw", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
    for c in range(4):
        tG1a.append(("het_eq", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], hInvK4, tmp))
    for c in range(2):
        tG1a.append(("homodyne_ctrl", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
    for c in range(4):
        tG1a.append(("het_raw", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], None, tmp))
        tG1a.append(("het_eq", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], hInvAll[:8], tmp))

    rngIq = random.Random(303)
    tG1bIq = []
    for kC, aSc in ((4, 0.015), (4, 0.025), (8, 0.010), (8, 0.015)):
        cases = [
            ("cal_pure_I", [1.0] * kC, [0.0] * kC),
            ("cal_pure_Q", [0.0] * kC, [1.0] * kC),
            ("rand_IQ_1", [round(rngIq.uniform(-1, 1), 3) for _ in range(kC)], [round(rngIq.uniform(-1, 1), 3) for _ in range(kC)]),
            ("rand_IQ_2", [round(rngIq.uniform(-1, 1), 3) for _ in range(kC)], [round(rngIq.uniform(-1, 1), 3) for _ in range(kC)]),
        ]
        tG1bIq.append((kC, aSc, cases, tmp))

    cpairs = _genG1bComplexPairs(16, seed=404)
    tG1bCd = [(c, cpairs[c * 4 : (c + 1) * 4], hInvK4, tmp) for c in range(4)]

    # 4-tone FM + 4-tone AM @ FO=1 in linear amplitude-ratio window (a_am/a_fm in [2.3, 4.5])
    profsFm = [[1.0, 0.80, 0.60, 0.40], [1.0, 0.55, 0.85, 0.40], [0.45, 0.95, 0.60, 1.0]]
    profsAm = [[0.40, 0.65, 0.85, 1.0], [0.50, 1.0, 0.40, 0.85], [0.95, 0.45, 1.0, 0.55]]
    tG1c = [
        (pid, profsFm[pid], profsAm[pid], aFm, [0.0, 0.035, 0.045], tmp, wfDir)
        for pid in range(3)
        for aFm in (0.0, 0.010, 0.015)
    ]

    int8Grid = [-127, -112, -99, -85, -72, -63, -48, -37, -24, -15, -7, -1, 0, 1, 7, 15, 24, 37, 48, 63, 72, 85, 99, 112, 127]
    tG1dSl = [(c, int8Grid[c * 5 : (c + 1) * 5], tmp) for c in range(5)]
    tG1dDf = [(k, [0.008, 0.015, 0.025, 0.040, 0.060], tmp) for k in (2, 5, 8)]

    nSh = len(tG1a) + len(tG1bIq) + len(tG1bCd) + len(tG1c) + len(tG1dSl) + len(tG1dDf)
    print(f"Gauntlet Stage G1: {nSh} shards (~181 runs, 0.5 ps strobe) on {workers} workers", flush=True)

    rG1a, rG1bIq, rG1bCd, rG1c, rG1dSl, rG1dDf = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in tG1a:
            futs[ex.submit(runG1aHeterodyneBatchShard, tk)] = "1a"
        for tk in tG1bIq:
            futs[ex.submit(runG1bIqCapacityShard, tk)] = "1b_iq"
        for tk in tG1bCd:
            futs[ex.submit(runG1bComplexDotShard, tk)] = "1b_cd"
        for tk in tG1c:
            futs[ex.submit(runG1cMultitoneAmFmShard, tk)] = "1c"
        for tk in tG1dSl:
            futs[ex.submit(runG1dBitsliceShard, tk)] = "1d_sl"
        for tk in tG1dDf:
            futs[ex.submit(runG1dDiffPairShard, tk)] = "1d_df"

        done = 0
        for fut in as_completed(futs):
            kind = futs[fut]
            res = fut.result()
            if kind == "1a":
                rG1a.extend(res)
            elif kind == "1b_iq":
                rG1bIq.extend(res)
            elif kind == "1b_cd":
                rG1bCd.extend(res)
            elif kind == "1c":
                rG1c.extend(res)
            elif kind == "1d_sl":
                rG1dSl.extend(res)
            else:
                rG1dDf.extend(res)
            done += 1
            if done % 8 == 0 or done == nSh:
                print(f"  [G1] {done}/{nSh} shards done | {time.time() - t0:.1f}s", flush=True)

    rG1a.sort(key=lambda r: (r["mode"], r["k_dim"], r["sample_id"]))
    rG1bIq.sort(key=lambda r: (r["k_complex"], r["a_sc_V"], r["test_type"]))
    rG1bCd.sort(key=lambda r: r["sample_id"])
    rG1c.sort(key=lambda r: (r["prof_id"], r["a_fm_V"], r["a_am_V"]))
    rG1dSl.sort(key=lambda r: r["x_int8"])
    rG1dDf.sort(key=lambda r: (r["k_tones"], r["amp_scale_V"]))

    writeCsv(os.path.join(outDir, "g1a_heterodyne_dot.csv"), g1aFields, rG1a)
    writeCsv(os.path.join(outDir, "g1b_iq_capacity.csv"), g1bIqFields, rG1bIq)
    writeCsv(os.path.join(outDir, "g1b_complex_dot.csv"), g1bCdotFields, rG1bCd)
    writeCsv(os.path.join(outDir, "g1c_multitone_am_fm.csv"), g1cFields, rG1c)
    writeCsv(os.path.join(outDir, "g1d_bitslice_8bit.csv"), g1dSliceFields, rG1dSl)
    writeCsv(os.path.join(outDir, "g1d_diff_pair_imd2.csv"), g1dDiffFields, rG1dDf)

    shutil.rmtree(tmp, ignore_errors=True)
    tot = len(rG1a) + len(rG1bIq) + len(rG1bCd) + len(rG1c) + len(rG1dSl) + len(rG1dDf)
    print(f"Gauntlet Stage G1 complete ({tot} rows in {time.time() - t0:.1f}s)", flush=True)


def runRev1G1(outDir: str, workRoot: str, workers: int):
    """Subset run: Mod-6 G1a inner products, G1b complex Hermitian dot, and G1c AM/FM sweep."""
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    tmp = os.path.join(workRoot, "g1_rev1")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    print("G1 subset Step 0: Measuring Mod-6 M11+C0 H_cap(f) transfer", flush=True)
    hcapRows = runG1aHcapCal(tmp)
    writeCsv(os.path.join(outDir, "g1a_hcap_transfer.csv"), g1aHcapFields, hcapRows)
    hInvAll = [
        (1.0 / max(r["h_cap_mag"], 0.1), -math.radians(r["h_cap_phase_deg"]))
        for r in hcapRows
    ]
    hInvK4 = [hInvAll[i] for i in hetK4Idx]
    print(
        f"  H_cap({hcapRows[0]['f_bl_GHz']:.1f}G)={hcapRows[0]['h_cap_mag']:.3f} ({hcapRows[0]['h_cap_phase_deg']:+.1f} deg) | "
        f"H_cap({hcapRows[4]['f_bl_GHz']:.1f}G)={hcapRows[4]['h_cap_mag']:.3f} ({hcapRows[4]['h_cap_phase_deg']:+.1f} deg) | "
        f"H_cap({hcapRows[7]['f_bl_GHz']:.1f}G)={hcapRows[7]['h_cap_mag']:.3f} ({hcapRows[7]['h_cap_phase_deg']:+.1f} deg)",
        flush=True,
    )

    v4 = _genG1aVectors(4, 20, seed=101)
    v8 = _genG1aVectors(8, 20, seed=202)
    tG1a = []
    for c in range(4):
        tG1a.append(("het_raw", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
        tG1a.append(("het_eq", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], hInvK4, tmp))
    for c in range(2):
        tG1a.append(("homodyne_ctrl", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
    for c in range(4):
        tG1a.append(("het_raw", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], None, tmp))
        tG1a.append(("het_eq", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], hInvAll[:8], tmp))

    cpairs = _genG1bComplexPairs(16, seed=404)
    tG1bCd = [(c, cpairs[c * 4 : (c + 1) * 4], hInvK4, tmp) for c in range(4)]

    profsFm = [[1.0, 0.80, 0.60, 0.40], [1.0, 0.55, 0.85, 0.40], [0.45, 0.95, 0.60, 1.0]]
    profsAm = [[0.40, 0.65, 0.85, 1.0], [0.50, 1.0, 0.40, 0.85], [0.95, 0.45, 1.0, 0.55]]
    tG1c = [
        (pid, profsFm[pid], profsAm[pid], aFm, [0.0, 0.035, 0.045], tmp, wfDir)
        for pid in range(3)
        for aFm in (0.0, 0.010, 0.015)
    ]

    nSh = len(tG1a) + len(tG1bCd) + len(tG1c)
    print(f"Gauntlet Stage G1 (rev1 subset): {nSh} shards (125 runs, 0.5 ps strobe) on {workers} workers", flush=True)

    rG1a, rG1bCd, rG1c = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in tG1a:
            futs[ex.submit(runG1aHeterodyneBatchShard, tk)] = "1a"
        for tk in tG1bCd:
            futs[ex.submit(runG1bComplexDotShard, tk)] = "1b_cd"
        for tk in tG1c:
            futs[ex.submit(runG1cMultitoneAmFmShard, tk)] = "1c"

        done = 0
        for fut in as_completed(futs):
            kind = futs[fut]
            res = fut.result()
            if kind == "1a":
                rG1a.extend(res)
            elif kind == "1b_cd":
                rG1bCd.extend(res)
            else:
                rG1c.extend(res)
            done += 1
            if done % 8 == 0 or done == nSh:
                print(f"  [G1-rev1] {done}/{nSh} shards done | {time.time() - t0:.1f}s", flush=True)

    rG1a.sort(key=lambda r: (r["mode"], r["k_dim"], r["sample_id"]))
    rG1bCd.sort(key=lambda r: r["sample_id"])
    rG1c.sort(key=lambda r: (r["prof_id"], r["a_fm_V"], r["a_am_V"]))

    writeCsv(os.path.join(outDir, "g1a_heterodyne_dot.csv"), g1aFields, rG1a)
    writeCsv(os.path.join(outDir, "g1b_complex_dot.csv"), g1bCdotFields, rG1bCd)
    writeCsv(os.path.join(outDir, "g1c_multitone_am_fm.csv"), g1cFields, rG1c)

    shutil.rmtree(tmp, ignore_errors=True)
    tot = len(rG1a) + len(rG1bCd) + len(rG1c)
    print(f"Gauntlet Stage G1 (rev1 subset) complete ({tot} rows in {time.time() - t0:.1f}s)", flush=True)


def runRev2G1a(outDir: str, workRoot: str, workers: int):
    """Calibrate active H_mix(f_k) across 8 probes and run pre-equalized Mod-6 G1a and G1b complex dot."""
    t0 = time.time()
    tmp = os.path.join(workRoot, "g1_rev2")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    print("G1a Step 0: Active H_mix(f_k) and passive H_cap(f_k) calibration", flush=True)
    hcapRows = runG1aHcapCal(tmp)
    hmixRows = runG1aHmixCal(tmp, workers=workers)
    writeCsv(os.path.join(outDir, "g1a_hcap_transfer.csv"), g1aHcapFields, hcapRows)
    writeCsv(os.path.join(outDir, "g1a_hmix_transfer.csv"), g1aHmixFields, hmixRows)

    hMixInvAll = [
        (1.0 / max(r["h_mix_norm"], 0.1), -math.radians(r["h_mix_phase_deg"]))
        for r in hmixRows
    ]
    hMixInvK4 = [hMixInvAll[i] for i in hetK4Idx]
    for i in (0, 2, 4, 7):
        print(
            f"  f_st={hmixRows[i]['f_stim_GHz']:4.1f}G | "
            f"H_cap={hcapRows[i]['h_cap_mag']:.4f}({hcapRows[i]['h_cap_phase_deg']:+5.1f}d) vs "
            f"H_mix={hmixRows[i]['h_mix_norm']:.4f}({hmixRows[i]['h_mix_phase_deg']:+5.1f}d) "
            f"[ratio={hmixRows[i]['h_mix_norm']/max(hcapRows[i]['h_cap_mag'],1e-6):.3f}x]",
            flush=True,
        )

    v4 = _genG1aVectors(4, 20, seed=101)
    v8 = _genG1aVectors(8, 20, seed=202)
    tG1a = []
    for c in range(4):
        tG1a.append(("het_raw", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
        tG1a.append(("het_eq", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], hMixInvK4, tmp))
    for c in range(2):
        tG1a.append(("homodyne_ctrl", 4, 0.020, c, v4[c * 5 : (c + 1) * 5], None, tmp))
    for c in range(4):
        tG1a.append(("het_raw", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], None, tmp))
        tG1a.append(("het_eq", 8, 0.012, c, v8[c * 4 : (c + 1) * 4], hMixInvAll[:8], tmp))

    cpairs = _genG1bComplexPairs(16, seed=404)
    tG1bCd = [(c, cpairs[c * 4 : (c + 1) * 4], hMixInvK4, tmp) for c in range(4)]

    nSh = len(tG1a) + len(tG1bCd)
    print(f"Gauntlet Stage G1a (active H_mix eq): {nSh} shards (98 runs, 0.5 ps strobe) on {workers} workers", flush=True)

    rG1a, rG1bCd = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in tG1a:
            futs[ex.submit(runG1aHeterodyneBatchShard, tk)] = "1a"
        for tk in tG1bCd:
            futs[ex.submit(runG1bComplexDotShard, tk)] = "1b_cd"
        done = 0
        for fut in as_completed(futs):
            if futs[fut] == "1a":
                rG1a.extend(fut.result())
            else:
                rG1bCd.extend(fut.result())
            done += 1
            if done % 6 == 0 or done == nSh:
                print(f"  [G1a-hmix] {done}/{nSh} shards done | {time.time() - t0:.1f}s", flush=True)

    rG1a.sort(key=lambda r: (r["mode"], r["k_dim"], r["sample_id"]))
    rG1bCd.sort(key=lambda r: r["sample_id"])
    writeCsv(os.path.join(outDir, "g1a_heterodyne_dot.csv"), g1aFields, rG1a)
    writeCsv(os.path.join(outDir, "g1b_complex_dot.csv"), g1bCdotFields, rG1bCd)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Gauntlet Stage G1a (active H_mix eq) complete ({len(rG1a) + len(rG1bCd)} rows in {time.time() - t0:.1f}s)", flush=True)


def runSanity(outDir: str, workRoot: str):
    t0 = time.time()
    sTmp = os.path.join(workRoot, "sanity_g1")
    shutil.rmtree(sTmp, ignore_errors=True)
    os.makedirs(sTmp, exist_ok=True)
    print("Gauntlet Stage G1 sanity check", flush=True)

    hc = runG1aHcapCal(sTmp)
    hInvAll = [(1.0 / max(r["h_cap_mag"], 0.1), -math.radians(r["h_cap_phase_deg"])) for r in hc]
    hInv4 = [hInvAll[i] for i in hetK4Idx]
    print(f"  [G1a H_cap ] f={hc[0]['f_bl_GHz']:.1f}G:{hc[0]['h_cap_mag']:.3f}({hc[0]['h_cap_phase_deg']:+.1f}d) | f={hc[4]['f_bl_GHz']:.1f}G:{hc[4]['h_cap_mag']:.3f}({hc[4]['h_cap_phase_deg']:+.1f}d)", flush=True)

    rDot = runG1aHeterodyneBatchShard(
        ("het_eq", 4, 0.020, 0, [([1, 1, 1, 1], [1, 1, 1, 1]), ([1, -1, 1, -1], [1, 1, -1, -1]), ([1, 1, 1, 1], [0, 0, 0, 0]), ([1, 1, 1, 1], [-1, -1, -1, -1])], hInv4, sTmp)
    )
    print(f"  [G1a Mod6  ] (+4)->{rDot[0]['if_cos_GHz']:+.4f} | (orth2)->{rDot[1]['if_cos_GHz']:+.5f} | (xonly)->{rDot[2]['if_cos_GHz']:+.5f} | (-4)->{rDot[3]['if_cos_GHz']:+.4f} GHz", flush=True)

    rIq = runG1bIqCapacityShard((8, 0.010, [("cal_pure_I", [1.0] * 8, [0.0] * 8), ("cal_pure_Q", [0.0] * 8, [1.0] * 8)], sTmp))
    print(f"  [G1b 16-IQ ] tau={rIq[0]['tau_ring_est_ps']:.2f}ps | raw_iso={rIq[0]['raw_iq_iso_dB']:.1f}dB -> derot_iso={rIq[0]['derot_iq_iso_dB']:.1f}dB (Q={rIq[1]['derot_iq_iso_dB']:.1f}dB)", flush=True)

    rAmfm = runG1cMultitoneAmFmShard((1, [1.0, 0.55, 0.85, 0.40], [0.50, 1.0, 0.40, 0.85], 0.015, [0.045], sTmp, None))[0]
    print(f"  [G1c 4+4   ] FM_iso={rAmfm['fm_iso_dB']:.1f}dB (R2={rAmfm['fm_tone_r2']:.4f}) | AM_iso={rAmfm['am_iso_dB']:.1f}dB (R2={rAmfm['am_tone_r2']:.4f})", flush=True)

    rDf = runG1dDiffPairShard((5, [0.025], sTmp))[0]
    print(f"  [G1d 26T-DF] K=5 SINAD: single={rDf['sinad_single_dB']:.2f}dB -> diff={rDf['sinad_diff_dB']:.2f}dB (+{rDf['sinad_gain_dB']:.2f}dB, IMD2 supp={rDf['imd2_suppression_dB']:.1f}dB)", flush=True)

    shutil.rmtree(sTmp, ignore_errors=True)
    print(f"Stage G1 sanity passed in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Gauntlet Stage G1 Spectre runner")
    ap.add_argument("--mode", choices=["sanity", "all", "rev1", "rev2"], required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanity(args.outDir, args.workRoot)
    elif args.mode == "rev1":
        runRev1G1(args.outDir, args.workRoot, args.workers)
    elif args.mode == "rev2":
        runRev2G1a(args.outDir, args.workRoot, args.workers)
    else:
        runAllG1(args.outDir, args.workRoot, args.workers)


if __name__ == "__main__":
    main()
