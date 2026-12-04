#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Multi-process sharded 16 nm FinFET Spectre runner for Gauntlet Stage G4:
  - G4a: Closed-loop n1-Adler-Jeffress STDP picosecond delay-line learning (52T = 4 cells)
  - G4b: 13T and 26T differential holographic / VSA role-filler binding and recall (D=16 I/Q and D=8 KV)
  - G4c: Carandini-Heeger divisive normalization (0-T bus shunt + M10-M12 stacked tail)
         and 52T Spectral-FF (3*f0 resonance + 4-morphology equal-RMS classification)
  - G4d: Theta-gamma cross-frequency coupling (CFC) 4x4 = 16-item working memory on one wire (FO=1)

Target PDK: TSMC 16 nm FinFET (TT corner parameterized via TSMC_N16_PDK_MODEL).
Uses Python 3.9+ standard library only.
Simulation guardrails:
  - reltol=1e-4, strobeperiod=0.5p for FDM/VSA/CFC/shape runs (1p-1.5p for Jeffress/3*f0)
  - 25% cycle hysteresis threshold to prevent ripple double-counting
  - True rate N_spikes/T_win, full-swing spike count (>0.40 V), exact RMS calibration (<0.2% spread)
  - Explicit negative controls in every sub-experiment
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
    "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
)
pdkCornerTt = os.environ.get("TSMC_N16_SECTION_TT", "TTMacro_MOS_MOSCAP")
pdkInclude = f'include "{pdkModelPath}" section={pdkCornerTt}'
spectreBin = os.environ.get("SPECTRE_BIN", "spectre")
vWl = 1.25  # Transparent write/hold wordline level (V)

# Stage G1 Mod-6 IMD2+IMD3-free carrier grid (f_IF = 0.30 GHz)
# and calibrated active series-stacked tail H_mix(f_k) magnitude and phase
mod6FStim = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
mod6FIf = 0.30
mod6HMixNorm = [0.97700, 0.88132, 0.79485, 0.73519, 0.67951, 0.63253, 0.59368, 0.54454]
mod6HMixPhaseDeg = [-13.78, -21.62, -35.29, -42.64, -48.51, -53.44, -57.48, -62.45]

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


def runSpectreJob(shardDir: str, netlistText: str, timeoutS: int = 240) -> tuple[str, str]:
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
    """Stream-parse multi-block nutascii raw files."""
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
    acc = 0.0
    dtTot = 0.0
    for k in range(len(tRaw) - 1):
        ta, tb = tRaw[k], tRaw[k + 1]
        if tb <= t0 or ta >= t1:
            continue
        a = max(ta, t0)
        b = min(tb, t1)
        dt = b - a
        if dt <= 0:
            continue
        ia = -iVddRaw[k]
        ib = -iVddRaw[k + 1]
        acc += 0.5 * (ia + ib) * dt
        dtTot += dt
    if dtTot <= 0:
        return 0.0
    return (acc / dtTot) * vdd * 1e6


def writeCsv(path: str, fieldnames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def saveTraceCsv(path: str, colsDict: dict[str, list[float]]):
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


def extractCyclesStrict(
    tWin,
    vWin,
    minSwing: float = 0.05,
    hystFrac: float = 0.25,
    fullSwingThresh: float = 0.40,
):
    """
    Per-cycle extraction with 25% hysteresis guardrail.
    Returns (tRise, tPk, envPp, (tFr, fInst), trueRateGhz, nFull, swAll).
    """
    n = len(tWin)
    if n < 20:
        return [], [], [], ([], []), 0.0, 0, 0.0
    tDur = tWin[-1] - tWin[0]
    vMaxAll, vMinAll = max(vWin), min(vWin)
    swAll = vMaxAll - vMinAll
    if swAll < minSwing:
        return [], [], [], ([], []), 0.0, 0, swAll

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


def pearsonR2Py(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx < 1e-24 or dy < 1e-24:
        return 0.0
    r = num / math.sqrt(dx * dy)
    return r * r


g4aCalFields = [
    "sample_id", "w0_V", "w1_V", "vbias_V", "pw_ps", "lag_ps",
    "tau0_ps", "tau1_ps", "plv0", "plv1", "r_d0_GHz", "r_d1_GHz", "dt_arr_ps",
    "rate_bus1_GHz", "sw_bus1_V", "rate_bus2_GHz", "sw_bus2_V", "n_full_bus2", "p_total_uW",
]

g4aTrainFields = [
    "target_id", "lag_target_ps", "lag_distract_ps", "epoch",
    "w0_V", "w1_V", "dt_arr_target_ps",
    "sw_bus2_target_V", "rate_bus2_target_GHz", "n_full_target",
    "sw_bus2_distract_V", "rate_bus2_distract_GHz", "n_full_distract",
    "contrast_dB", "p_total_uW",
]

g4aTuneFields = [
    "target_id", "stage", "w0_V", "w1_V", "lag_ps",
    "dt_arr_ps", "sw_bus1_V", "sw_bus2_V", "rate_bus2_GHz", "n_full_bus2", "p_total_uW",
]


def _extractFirstSpikeLatencyPs(tEdges: list[float], tRefS: float, periodS: float) -> float:
    """Measure median first-spike arrival latency per input pulse period [t_k, t_k + periodS)."""
    if len(tEdges) < 5:
        return float("nan")
    byCyc = {}
    for t in tEdges:
        rel = t - tRefS
        if rel < 0:
            continue
        k = int(math.floor(rel / periodS))
        offPs = (rel - k * periodS) * 1e12
        if k not in byCyc or offPs < byCyc[k]:
            byCyc[k] = offPs
    if len(byCyc) < 5:
        return float("nan")
    vals = sorted(byCyc.values())
    return vals[len(vals) // 2]


def _wrapDtPs(dtPs: float, periodPs: float) -> float:
    half = 0.5 * periodPs
    return ((dtPs + half) % periodPs) - half


def _runJeffressSim(
    w0: float,
    w1: float,
    lagPsList: list[float],
    vbias: float,
    pwPs: float,
    workRoot: str,
    tag: str,
    saveWfPath: str | None = None,
    fIn: float = 25.0,
    vTh1: float = 0.343,
    vTh2: float = 0.195,
    vInDc: float = 0.50,
    rInjK: float = 30.0,
):
    """
    52T (4-cell) Z3-symmetry-broken n1-Adler-Jeffress picosecond delay-line and STDP circuit:
      - Layer 0 (26T): two isolated 13T eDRAM phase-delay taps XD0(w0), XD1(w1) driven by weak
        AC-coupled 25 GHz (T = 40 ps) inputs via C_inj = 20 fF + R_inj = 30 kOhm onto internal
        ring node n1 (breaking Z3 ring symmetry for a unique 1:1 Adler basin).
      - Passive resistive T-summer (C_S = 10 fF, R_S = 65 kOhm, R_TH1 = 60 kOhm, Z_iso = 200.4 kOhm)
        to isolate XD0 and XD1 without shared-bus anti-phase locking.
      - Layer 1 (13T): subcritical-Hopf coincidence neuron XCOINC (w = 0.72 V -> mid_c).
      - Layer 2 (13T): subthreshold regenerative readout neuron XOUT (-> bus_2).
    """
    tPs = 1000.0 / fIn
    shardDir = os.path.join(workRoot, tag)
    lagStr = " ".join(f"{lp:.3f}p" for lp in lagPsList)
    tStopNs = 4.8
    tM0Ns = 2.6
    tM1Ns = 4.6
    dtS = 1.0e-12

    lines = [
        f"// G4a 52T (4-cell) n1-Adler-Jeffress-STDP + 200k T-Summer | {tag} f={fIn:.1f}G w0={w0:.4f} w1={w1:.4f}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters lag_t={lagPsList[0]:.3f}p",
        "parameters dly_0=1.50n",
        "parameters dly_1=1.50n+lag_t",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        f"V_BIAS (vbias 0) vsource dc={vbias:.4f} type=dc",
        f"V_TH1  (vth1  0) vsource dc={vTh1:.4f} type=dc",
        f"V_TH2  (vth2  0) vsource dc={vTh2:.4f} type=dc",
        f"V_STDC (st_dc 0) vsource dc={vInDc:.4f} type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.2n rise=10p fall=10p width=1.0n period=100n",
        f"V_BL0  (bl0 0)   vsource dc={w0:.5f} type=dc",
        f"V_BL1  (bl1 0)   vsource dc={w1:.5f} type=dc",
        "V_BLC  (blc 0)   vsource dc=0.72 type=dc",
        "V_BLO  (blo 0)   vsource dc=0.72 type=dc",
        f"V_S0   (st0 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay=dly_0",
        f"V_S1   (st1 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay=dly_1",
        "C_INJ0 (st0 m_i0) capacitor c=20f",
        f"R_INJ0 (m_i0 nd0) resistor r={rInjK:.2f}K",
        "C_INJ1 (st1 m_i1) capacitor c=20f",
        f"R_INJ1 (m_i1 nd1) resistor r={rInjK:.2f}K",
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
        "ic dly0=0 dly1=0 bus_1=0.33 mid_c=0 st_o=0.18 bus_2=0 nd0=0 nd1=0 nc=0 no=0",
        "save dly0 dly1 bus_1 mid_c bus_2 st0 st1 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
    ]
    if len(lagPsList) == 1:
        lines.append(
            f"tran tran stop={tStopNs:.2f}n skipdc=yes maxstep=1p outputstart=2.4n strobeperiod=1p annotate=no maxiters=5"
        )
    else:
        lines.extend([
            f"sw_lag sweep param=lag_t values=[{lagStr}] {{",
            f"    tran tran stop={tStopNs:.2f}n skipdc=yes maxstep=1p outputstart=2.4n strobeperiod=1p annotate=no maxiters=5",
            "}",
        ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    results = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        lp = lagPsList[idx]
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], tM0Ns * 1e-9, tM1Ns * 1e-9)
        tu, b1 = resampleUniform(tAll, sig["bus_1"], tM0Ns * 1e-9, tM1Ns * 1e-9, dtS)
        _, b2 = resampleUniform(tAll, sig["bus_2"], tM0Ns * 1e-9, tM1Ns * 1e-9, dtS)
        _, vd0 = resampleUniform(tAll, sig["dly0"], tM0Ns * 1e-9, tM1Ns * 1e-9, dtS)
        _, vd1 = resampleUniform(tAll, sig["dly1"], tM0Ns * 1e-9, tM1Ns * 1e-9, dtS)

        _, _, _, _, r1, _, sw1 = extractCyclesStrict(tu, b1, minSwing=0.06, hystFrac=0.25)
        _, _, _, _, r2, nf2, sw2 = extractCyclesStrict(tu, b2, minSwing=0.06, hystFrac=0.25, fullSwingThresh=0.40)

        e0, _, _, _, rD0, _, _ = extractCyclesStrict(tu, vd0, minSwing=0.25, hystFrac=0.25)
        e1, _, _, _, rD1, _, _ = extractCyclesStrict(tu, vd1, minSwing=0.25, hystFrac=0.25)

        tRef0 = 1.50e-9
        tRef1 = 1.50e-9 + lp * 1e-12
        perS = tPs * 1e-12

        def _circTauPlv(edges, tref):
            if len(edges) < 5:
                return float("nan"), 0.0
            z = sum(cmath.exp(1j * 2.0 * math.pi * ((t - tref) / perS)) for t in edges) / len(edges)
            ang = cmath.phase(z)
            if ang < 0:
                ang += 2.0 * math.pi
            return (ang / (2.0 * math.pi)) * tPs, abs(z)

        tau0, plv0 = _circTauPlv(e0, tRef0)
        tau1, plv1 = _circTauPlv(e1, tRef1)
        arr0, _ = _circTauPlv(e0, tRef0)
        arr1, _ = _circTauPlv(e1, tRef0)
        dtArr = _wrapDtPs(arr1 - arr0, tPs) if (not math.isnan(arr0) and not math.isnan(arr1)) else 0.0

        results.append({
            "lag_ps": lp,
            "tau0_ps": round(tau0, 3) if not math.isnan(tau0) else 0.0,
            "tau1_ps": round(tau1, 3) if not math.isnan(tau1) else 0.0,
            "plv0": round(plv0, 4),
            "plv1": round(plv1, 4),
            "r_d0_GHz": round(rD0, 2),
            "r_d1_GHz": round(rD1, 2),
            "dt_arr_ps": round(dtArr, 3),
            "rate_bus1_GHz": round(r1, 4),
            "sw_bus1_V": round(sw1, 4),
            "rate_bus2_GHz": round(r2, 4),
            "sw_bus2_V": round(sw2, 4),
            "n_full_bus2": nf2,
            "p_total_uW": round(pUw, 3),
        })

        if saveWfPath and idx == 0:
            tw, wb1 = resampleUniform(tAll, sig["bus_1"], 2.60e-9, 4.60e-9, 2.0e-12)
            _, wb2 = resampleUniform(tAll, sig["bus_2"], 2.60e-9, 4.60e-9, 2.0e-12)
            _, wst0 = resampleUniform(tAll, sig["st0"], 2.60e-9, 4.60e-9, 2.0e-12)
            _, wst1 = resampleUniform(tAll, sig["st1"], 2.60e-9, 4.60e-9, 2.0e-12)
            saveTraceCsv(
                saveWfPath,
                {"time_s": tw, "st0_V": wst0, "st1_V": wst1, "bus1_V": wb1, "bus2_V": wb2},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return results


def _g4aCalWorker(args):
    w0, w1, vbias, pwPs, workRoot, fIn, vbL1, vbL2, vdc, vac = args
    tag = f"g4a_cal_w1_{w1:.4f}".replace(".", "p")
    res = _runJeffressSim(w0, w1, [0.0], vbias, pwPs, workRoot, tag, None, fIn, vbL1, vbL2, vdc, vac)[0]
    return {
        "sample_id": tag,
        "w0_V": w0,
        "w1_V": w1,
        "vbias_V": vbias,
        "pw_ps": pwPs,
        **res,
    }


def _g4aEvalPairWorker(args):
    w0, w1, lagPs, vbias, pwPs, workRoot, tag, wfPath, fIn, vbL1, vbL2, vdc, vac = args
    return _runJeffressSim(w0, w1, [lagPs], vbias, pwPs, workRoot, tag, wfPath, fIn, vbL1, vbL2, vdc, vac)[0]


def _g4aTunePtWorker(args):
    tid, stg, w0v, w1v, lagPs, vbias, pwPs, workRoot, fIn, vbL1, vbL2, vdc, vac = args
    tag = f"g4a_tn_{tid}_{stg}_l{lagPs:+.0f}".replace("+", "p").replace("-", "m")
    r = _runJeffressSim(w0v, w1v, [lagPs], vbias, pwPs, workRoot, tag, None, fIn, vbL1, vbL2, vdc, vac)[0]
    return {
        "target_id": tid,
        "stage": stg,
        "w0_V": round(w0v, 5),
        "w1_V": round(w1v, 5),
        "lag_ps": r["lag_ps"],
        "dt_arr_ps": r["dt_arr_ps"],
        "sw_bus1_V": r["sw_bus1_V"],
        "sw_bus2_V": r["sw_bus2_V"],
        "rate_bus2_GHz": r["rate_bus2_GHz"],
        "n_full_bus2": r["n_full_bus2"],
        "p_total_uW": r["p_total_uW"],
    }


def runG4aSuite(
    workers: int,
    outDir: str,
    workRoot: str,
    wfDir: str,
    vbiasOpt: float = 0.50,
    pwOpt: float = 10.0,
    fInOpt: float = 25.0,
    vTh1Opt: float = 0.340,
    vTh2Opt: float = 0.185,
    vInDc: float = 0.50,
    rInjK: float = 30.0,
):
    t0 = time.time()
    print(f"Running G4a: 52T (4-cell) 25 GHz n1-Adler-Jeffress STDP (200k T-Summer, Vth={vTh1Opt}/{vTh2Opt}V)", flush=True)

    wMid = 0.630
    wCal = [0.490, 0.510, 0.530, 0.555, 0.580, 0.610, 0.650, 0.700, 0.780, 0.880]
    calTasks = [(wMid, w1, vbiasOpt, pwOpt, workRoot, fInOpt, vTh1Opt, vTh2Opt, vInDc, rInjK) for w1 in wCal]
    with ProcessPoolExecutor(max_workers=min(workers, len(calTasks))) as ex:
        calRows = list(ex.map(_g4aCalWorker, calTasks))
    writeCsv(os.path.join(outDir, "g4a_jeffress_delay_cal.csv"), g4aCalFields, calRows)
    tauSpan = calRows[0]["dt_arr_ps"] - calRows[-1]["dt_arr_ps"]
    print(f"  [G4a Cal] dt(0.88V)={calRows[-1]['dt_arr_ps']:+.2f} ps -> dt(0.49V)={calRows[0]['dt_arr_ps']:+.2f} ps (span={tauSpan:.2f} ps)", flush=True)

    # Opposite target lags (-6.0 ps vs +6.0 ps, separated by 12 ps = 108 deg at 25 GHz)
    trainSpecs = [
        ("T_neg6", -6.0, +6.0),
        ("T_pos6", +6.0, -6.0),
    ]
    wState = {tid: [wMid, wMid] for tid, _, _ in trainSpecs}
    trainRows = []
    lrStdp = 0.016  # V per ps

    for ep in range(10):
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = {}
            for tid, lagT, lagD in trainSpecs:
                w0C, w1C = wState[tid]
                wfT = os.path.join(wfDir, f"wf_g4a_{tid}_ep{ep}.csv") if (tid == "T_neg6" and ep in (0, 9)) else None
                wfD = os.path.join(wfDir, f"wf_g4a_{tid}_ep{ep}_dist.csv") if (tid == "T_neg6" and ep == 9) else None
                futs[(tid, "t")] = ex.submit(_g4aEvalPairWorker, (w0C, w1C, lagT, vbiasOpt, pwOpt, workRoot, f"g4a_{tid}_e{ep}_t", wfT, fInOpt, vTh1Opt, vTh2Opt, vInDc, rInjK))
                futs[(tid, "d")] = ex.submit(_g4aEvalPairWorker, (w0C, w1C, lagD, vbiasOpt, pwOpt, workRoot, f"g4a_{tid}_e{ep}_d", wfD, fInOpt, vTh1Opt, vTh2Opt, vInDc, rInjK))
            epRes = {k: f.result() for k, f in futs.items()}

        for tid, lagT, lagD in trainSpecs:
            w0Cur, w1Cur = wState[tid]
            rt, rd = epRes[(tid, "t")], epRes[(tid, "d")]
            swT = rt["sw_bus2_V"]
            swD = rd["sw_bus2_V"]
            cDb = 20.0 * math.log10(max(swT, 1e-4) / max(swD, 1e-4))
            dtArr = rt["dt_arr_ps"]
            trainRows.append({
                "target_id": tid,
                "lag_target_ps": lagT,
                "lag_distract_ps": lagD,
                "epoch": ep,
                "w0_V": round(w0Cur, 5),
                "w1_V": round(w1Cur, 5),
                "dt_arr_target_ps": round(dtArr, 3),
                "sw_bus2_target_V": round(swT, 4),
                "rate_bus2_target_GHz": round(rt["rate_bus2_GHz"], 4),
                "n_full_target": rt["n_full_bus2"],
                "sw_bus2_distract_V": round(swD, 4),
                "rate_bus2_distract_GHz": round(rd["rate_bus2_GHz"], 4),
                "n_full_distract": rd["n_full_bus2"],
                "contrast_dB": round(cDb, 2),
                "p_total_uW": round(rt["p_total_uW"], 3),
            })
            print(
                f"    [G4a {tid} ep {ep}] w=({w0Cur:.4f},{w1Cur:.4f}) dt_arr={dtArr:+6.2f}ps | "
                f"targ={swT:.3f}V (nf={rt['n_full_bus2']:2d}) vs dist={swD:.3f}V (nf={rd['n_full_bus2']:2d}) | {cDb:+5.1f} dB",
                flush=True,
            )
            if ep < 9:
                # Asymmetric slope-aware local STDP keeps the slower tap >= 0.53 V for full-rail drive
                dw = max(-0.045, min(0.045, lrStdp * dtArr))
                dw1 = dw * (0.45 if (w1Cur < 0.63 and dw < 0) else 1.40)
                dw0 = (-dw) * (0.45 if (w0Cur < 0.63 and (-dw) < 0) else 1.40)
                wState[tid][1] = max(0.510, min(0.880, w1Cur + dw1))
                wState[tid][0] = max(0.510, min(0.880, w0Cur + dw0))

    trainRows.sort(key=lambda r: (r["target_id"], r["epoch"]))
    writeCsv(os.path.join(outDir, "g4a_jeffress_stdp_train.csv"), g4aTrainFields, trainRows)
    finalWeights = {tid: tuple(wState[tid]) for tid, _, _ in trainSpecs}

    lags25 = [float(k) for k in range(-12, 13)]
    tuneSpecs = [
        ("baseline", "before", wMid, wMid),
        ("T_neg6",   "after",  finalWeights["T_neg6"][0], finalWeights["T_neg6"][1]),
        ("T_pos6",   "after",  finalWeights["T_pos6"][0], finalWeights["T_pos6"][1]),
    ]
    tuneTasks = [
        (tid, stg, w0v, w1v, lp, vbiasOpt, pwOpt, workRoot, fInOpt, vTh1Opt, vTh2Opt, vInDc, rInjK)
        for (tid, stg, w0v, w1v) in tuneSpecs
        for lp in lags25
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tuneRows = list(ex.map(_g4aTunePtWorker, tuneTasks))
    tuneRows.sort(key=lambda r: (r["target_id"], r["stage"], r["lag_ps"]))
    writeCsv(os.path.join(outDir, "g4a_jeffress_tuning_before_after.csv"), g4aTuneFields, tuneRows)
    print(f"G4a complete in {time.time() - t0:.1f}s", flush=True)


g4bVsa16Fields = [
    "sample_id", "topo", "role_idx", "cand_filler_idx", "is_match",
    "true_score", "if_cos_GHz", "if_sin_GHz", "if_mag_GHz", "p_total_uW",
]

g4bKv8Fields = [
    "sample_id", "topo", "query_idx", "is_present",
    "true_val", "if_cos_GHz", "if_sin_GHz", "p_total_uW",
]


def _walshRow(idx: int, nBits: int) -> list[int]:
    """Return Walsh-Hadamard row idx in {-1, +1}^{2^nBits}."""
    dim = 1 << nBits
    row = []
    for col in range(dim):
        bits = idx & col
        parity = bin(bits).count("1") & 1
        row.append(-1 if parity else 1)
    return row


def _vsaMultitoneSources(
    nodeOut: str,
    vDc: float,
    aCos: list[float],
    bSin: list[float],
    freqsGhz: list[float],
    tDelayNs: float,
    prefix: str,
    phaseOffsetsDeg: list[float] | None = None,
    magsScale: list[float] | None = None,
) -> list[str]:
    """
    Build chained series sine sources implementing:
      v(t) = vDc + sum_k [aCos[k]*cos(2*pi*f_k*(t-td) + ph_k) + bSin[k]*sin(2*pi*f_k*(t-td) + ph_k)] / scale_k
    Combines each (a_k, b_k) pair into a single phasor source.
    """
    lines = []
    nCur = f"{prefix}_dc"
    lines.append(f"V_{prefix}_DC ({nCur} 0) vsource dc={vDc:.5f} type=dc")
    prev = nCur

    activeTerms = []
    for k, fk in enumerate(freqsGhz):
        ak = aCos[k]
        bk = bSin[k]
        mag = math.hypot(ak, bk)
        if mag < 1e-9:
            continue
        # a*cos(u) + b*sin(u) = mag * sin(u + 90 - atan2(b, a))
        phDeg = 90.0 - math.degrees(math.atan2(bk, ak))
        if phaseOffsetsDeg is not None:
            phDeg += phaseOffsetsDeg[k]
        if magsScale is not None:
            mag = mag / magsScale[k]
        activeTerms.append((fk, mag, phDeg))

    if not activeTerms:
        lines.append(f"V_{prefix}_Z ({nodeOut} {prev}) vsource dc=0 type=dc")
        return lines

    for ti, (fk, mag, phDeg) in enumerate(activeTerms):
        nxt = nodeOut if (ti == len(activeTerms) - 1) else f"{prefix}_n{ti}"
        lines.append(
            f"V_{prefix}_{ti} ({nxt} {prev}) vsource type=sine sinedc=0 "
            f"ampl={mag:.7f} freq={fk:.4f}G sinephase={phDeg:.4f} delay={tDelayNs:.3f}n"
        )
        prev = nxt
    return lines


def _runVsaCellSim(
    topo: str,
    aStim: list[float],
    bStim: list[float],
    aBl: list[float],
    bBl: list[float],
    workRoot: str,
    tag: str,
    hmixNorm: list[float] | None = None,
    hmixPhase: list[float] | None = None,
):
    """
    Execute 13T single-cell or 26T differential heterodyne VSA query on the Mod-6 carrier grid
    with inline active 1/H_mix(f_k) amplitude and phase pre-equalization.
    For 26T: XP receives (+v_stim, +v_bl) and XN receives (-v_stim, +v_bl), so 0.5*(f_P - f_N)
    preserves the bilinear M10*M12 inner product while cancelling even-in-stim distortion.
    """
    shardDir = os.path.join(workRoot, tag)
    tDelay = 2.0
    tStop = 13.15
    tM0 = 3.0
    tM1 = 13.0
    dtS = 0.5e-12
    fBlList = [round(f + mod6FIf, 4) for f in mod6FStim]
    hMag = hmixNorm if hmixNorm is not None else mod6HMixNorm
    hPh = hmixPhase if hmixPhase is not None else mod6HMixPhaseDeg
    blPhComp = [-p for p in hPh]

    lines = [
        f"// G4b VSA {topo} | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
    ]
    lines.extend(_vsaMultitoneSources("st_p", 0.60, aStim, bStim, mod6FStim, tDelay, "stp"))
    lines.extend(_vsaMultitoneSources("bl_s", 0.60, aBl, bBl, fBlList, tDelay, "bls", blPhComp, hMag))

    if topo == "13T":
        lines.extend([
            "XP (vdd_r 0 st_p bl_s wl vbias out_p cap_p vg_p n1_p) larsh_cell",
            "ic out_p=0 cap_p=0.60 vg_p=0 n1_p=0",
            "save out_p V_VDD:p",
        ])
    else:
        aNeg = [-x for x in aStim]
        bNeg = [-x for x in bStim]
        lines.extend(_vsaMultitoneSources("st_n", 0.60, aNeg, bNeg, mod6FStim, tDelay, "stn"))
        lines.extend([
            "XP (vdd_r 0 st_p bl_s wl vbias out_p cap_p vg_p n1_p) larsh_cell",
            "XN (vdd_r 0 st_n bl_s wl vbias out_n cap_n vg_n n1_n) larsh_cell",
            "ic out_p=0 cap_p=0.60 vg_p=0 n1_p=0 out_n=0 cap_n=0.60 vg_n=0 n1_n=0",
            "save out_p out_n V_VDD:p",
        ])

    lines.extend([
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStop:.2f}n skipdc=yes maxstep=0.5p outputstart=2.5n strobeperiod=0.5p annotate=no maxiters=5",
    ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    out = {"if_cos_GHz": 0.0, "if_sin_GHz": 0.0, "if_mag_GHz": 0.0, "p_total_uW": 0.0}
    fIfHz = mod6FIf * 1e9
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], tM0 * 1e-9, tM1 * 1e-9)
        # Uniform 5 ps grid over [3.000n, 12.995n] (2000 pts = 10.000 ns) keeps 0.10 GHz carriers orthogonal to f_IF
        tuP2, vp2 = resampleUniform(tAll, sig["out_p"], 2.95e-9, 13.05e-9, dtS)
        _, _, _, (tfp2, fip2), _, _, _ = extractCyclesStrict(tuP2, vp2, minSwing=0.15, hystFrac=0.25)
        tuF, fipU = resampleUniform(tfp2, fip2, 3.000e-9, 12.995e-9, 5.0e-12)
        _, _, cp, sp, _, _ = fitMultiFreq(tuF, fipU, [fIfHz], tRef=tDelay * 1e-9)
        if topo == "13T":
            cVal, sVal = cp[0], sp[0]
        else:
            _, vn2 = resampleUniform(tAll, sig["out_n"], 2.95e-9, 13.05e-9, dtS)
            _, _, _, (tfn2, fin2), _, _, _ = extractCyclesStrict(tuP2, vn2, minSwing=0.15, hystFrac=0.25)
            _, finU = resampleUniform(tfn2, fin2, 3.000e-9, 12.995e-9, 5.0e-12)
            _, _, cn, sn, _, _ = fitMultiFreq(tuF, finU, [fIfHz], tRef=tDelay * 1e-9)
            cVal = 0.5 * (cp[0] - cn[0])
            sVal = 0.5 * (sp[0] - sn[0])
        out = {
            "if_cos_GHz": round(cVal, 6),
            "if_sin_GHz": round(sVal, 6),
            "if_mag_GHz": round(math.hypot(cVal, sVal), 6),
            "p_total_uW": round(pUw, 3),
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return out


def _g4bCalToneWorker(args):
    k, workRoot = args
    aSt = [0.010 if j == k else 0.0 for j in range(8)]
    bSt = [0.0] * 8
    aBl = [0.015 if j == k else 0.0 for j in range(8)]
    bBl = [0.0] * 8
    res = _runVsaCellSim("13T", aSt, bSt, aBl, bBl, workRoot, f"g4b_hcal_k{k}", [1.0] * 8, [0.0] * 8)
    mag = math.hypot(res["if_cos_GHz"], res["if_sin_GHz"])
    phDeg = math.degrees(math.atan2(-res["if_sin_GHz"], res["if_cos_GHz"]))
    return k, mag, phDeg


def _g4bVsa16Worker(args):
    topo, rIdx, cIdx, isMatch, trueSc, qVec, mVec, aQ, aM, hMag, hPh, workRoot = args
    aSt = [aQ * qVec[k] for k in range(8)]
    bSt = [aQ * qVec[k + 8] for k in range(8)]
    aBl = [aM * mVec[k] for k in range(8)]
    bBl = [aM * mVec[k + 8] for k in range(8)]
    tag = f"g4b_vsa16_{topo}_r{rIdx}_c{cIdx}"
    res = _runVsaCellSim(topo, aSt, bSt, aBl, bBl, workRoot, tag, hMag, hPh)
    return {
        "sample_id": tag,
        "topo": topo,
        "role_idx": rIdx,
        "cand_filler_idx": cIdx,
        "is_match": isMatch,
        "true_score": trueSc,
        **res,
    }


def _g4bKv8Worker(args):
    topo, qIdx, isPres, trueVal, qVec, mVec, aQ, aM, hMag, hPh, workRoot = args
    aSt = [aQ * qVec[k] for k in range(8)]
    bSt = [0.0] * 8
    aBl = [aM * mVec[k] for k in range(8)]
    bBl = [0.0] * 8
    tag = f"g4b_kv8_{topo}_q{qIdx}"
    res = _runVsaCellSim(topo, aSt, bSt, aBl, bBl, workRoot, tag, hMag, hPh)
    return {
        "sample_id": tag,
        "topo": topo,
        "query_idx": qIdx,
        "is_present": isPres,
        "true_val": trueVal,
        "if_cos_GHz": res["if_cos_GHz"],
        "if_sin_GHz": res["if_sin_GHz"],
        "p_total_uW": res["p_total_uW"],
    }


def runG4bSuite(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    print("Running G4b: 13T and 26T differential holographic / VSA role-filler binding", flush=True)

    with ProcessPoolExecutor(max_workers=8) as ex:
        calRes = list(ex.map(_g4bCalToneWorker, [(k, workRoot) for k in range(8)]))
    calRes.sort(key=lambda x: x[0])
    m0Ref = calRes[0][1]
    hMag = [m / max(m0Ref, 1e-9) for (_, m, _) in calRes]
    hPh = [ph for (_, _, ph) in calRes]
    print("  [G4b H_mix Inline Cal] norm=" + str([round(x, 4) for x in hMag]) + " ph_deg=" + str([round(x, 2) for x in hPh]), flush=True)

    roleIds = [8, 9, 10, 11]
    fillIds = [1, 5, 9, 13]
    rVecs = [_walshRow(idx, 4) for idx in roleIds]
    vVecs = [_walshRow(idx, 4) for idx in fillIds]
    mVec = [0.0] * 16
    for m in range(4):
        for d in range(16):
            mVec[d] += 0.5 * (rVecs[m][d] * vVecs[m][d])

    aQ16 = 0.0085
    aM16 = 0.0095

    vsaTasks = []
    for topo in ("13T", "26T"):
        for rI in range(4):
            for cI in range(4):
                qVec = [rVecs[rI][d] * vVecs[cI][d] for d in range(16)]
                trueSc = sum(qVec[d] * mVec[d] for d in range(16))
                vsaTasks.append((topo, rI, cI, 1 if rI == cI else 0, trueSc, qVec, mVec, aQ16, aM16, hMag, hPh, workRoot))
        vsaTasks.append((topo, -1, -1, 0, 0.0, [0.0] * 16, mVec, aQ16, aM16, hMag, hPh, workRoot))
        vsaTasks.append((topo, -2, -2, 0, 0.0, rVecs[0], [0.0] * 16, aQ16, aM16, hMag, hPh, workRoot))

    kvKeys = [_walshRow(idx, 3) for idx in (1, 2, 4, 7, 3)]
    kvVals = [+1.00, -0.75, +0.50, -0.25, 0.00]
    mKv = [0.0] * 8
    for m in range(4):
        for d in range(8):
            mKv[d] += kvVals[m] * kvKeys[m][d]

    kvTasks = []
    for topo in ("13T", "26T"):
        for qI in range(5):
            kvTasks.append((topo, qI, 1 if qI < 4 else 0, kvVals[qI], kvKeys[qI], mKv, 0.012, 0.009, hMag, hPh, workRoot))

    vsaRows, kvRows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in vsaTasks:
            futs[ex.submit(_g4bVsa16Worker, tk)] = "vsa"
        for tk in kvTasks:
            futs[ex.submit(_g4bKv8Worker, tk)] = "kv"
        for fut in as_completed(futs):
            if futs[fut] == "vsa":
                vsaRows.append(fut.result())
            else:
                kvRows.append(fut.result())

    vsaRows.sort(key=lambda r: (r["topo"], r["role_idx"], r["cand_filler_idx"]))
    kvRows.sort(key=lambda r: (r["topo"], r["query_idx"]))
    writeCsv(os.path.join(outDir, "g4b_vsa16_role_filler.csv"), g4bVsa16Fields, vsaRows)
    writeCsv(os.path.join(outDir, "g4b_kv8_bundled_memory.csv"), g4bKv8Fields, kvRows)

    for topo in ("13T", "26T"):
        sub = [r for r in vsaRows if r["topo"] == topo and r["role_idx"] >= 0]
        hits = [abs(r["if_cos_GHz"]) for r in sub if r["is_match"] == 1]
        dis = [abs(r["if_cos_GHz"]) for r in sub if r["is_match"] == 0]
        snrDb = 20.0 * math.log10(min(hits) / max(max(dis), 1e-9)) if hits else 0.0
        print(f"  [G4b {topo} D=16 VSA] min_match={min(hits):.5f} GHz vs max_distract={max(dis):.5f} GHz -> worst-case margin={snrDb:.2f} dB", flush=True)
    print(f"G4b complete in {time.time() - t0:.1f}s", flush=True)


g4cDivFields = [
    "sample_id", "mech", "contrast_V", "pool_ctrl_V",
    "target_resp", "env_pp_V", "f_mean_GHz", "norm_ratio", "p_total_uW",
]

g4cDivMtFields = [
    "sample_id", "pool_ctrl_V", "env_pp_V",
    "fm_t0_GHz", "fm_t1_GHz", "fm_t2_GHz", "ratio_t1_t0", "ratio_t2_t0", "p_total_uW",
]

g4cFfResFields = [
    "phase", "epoch", "neuron_idx", "w_dram_V", "class_idx", "f_in_GHz",
    "v_rms_ac_V", "coh_3f0_mV", "goodness_mV2", "plv_3f0", "true_rate_GHz", "p_avg_uW",
]

g4cFfMorphFields = [
    "sample_id", "shape", "f_in_GHz", "neuron_idx", "v_dc_V", "w_dram_V",
    "v_in_mean_V", "v_in_rms_ac_V", "true_rate_GHz", "n_full_spikes",
    "v_rms_ac_V", "goodness_mV2", "p_avg_uW",
]


def _g4cDivShuntWorker(args):
    """
    Mechanism A (Topology 10, 0-T shared-bus divisive shunting):
    Active neuron X0 driven by target contrast at 1.3 GHz into FO=1 receiver XLOAD;
    silent shunting cell XSHUNT (stim=0) shares bus_out with vbias controlled by pooled
    activity s_pool in [0.00..0.85 V], adding M7+M8+M9 shunt conductance to ground.
    """
    contrastV, poolVb, workRoot = args
    tag = f"g4c_shunt_c{contrastV:.3f}_p{poolVb:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scs = "\n".join([
        f"// G4c1 0-T Shared-Bus Divisive Normalization | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_r 0)     vsource dc=0.90 type=dc",
        "V_BIAS0 (vb0 0)       vsource dc=0.50 type=dc",
        f"V_BIASS (vbs 0)       vsource dc={poolVb:.4f} type=dc",
        f"V_WL    (wl 0)        vsource dc={vWl:.4f} type=dc",
        "V_BL0   (bl0 0)       vsource dc=0.75 type=dc",
        f"V_ST0   (st0 0)       vsource type=sine sinedc=0.62 ampl={contrastV:.5f} freq=1.3G delay=2.0n",
        "X0      (vdd_r 0 st0     bl0 wl vb0 bus_out c0 vg0 n1_0) larsh_cell",
        "XSHUNT  (vdd_r 0 0       bl0 wl vbs bus_out cs vgs n1_s) larsh_cell",
        "XLOAD   (vdd_r 0 bus_out bl0 wl vb0 out_l   cl vgl n1_l) larsh_cell",
        "ic bus_out=0 out_l=0 c0=0.75 cs=0.75 cl=0.75 n1_0=0 n1_s=0 n1_l=0",
        "save bus_out out_l V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=8.0n skipdc=yes maxstep=0.5p outputstart=3.0n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 3.0e-9, 8.0e-9)
        tu, vb = resampleUniform(tAll, sig["bus_out"], 3.0e-9, 8.0e-9, 0.5e-12)
        _, _, envPp, (tfr, fInst), fRate, _, swB = extractCyclesStrict(tu, vb, minSwing=0.05, hystFrac=0.25)
        eMean = (sum(envPp) / len(envPp)) if envPp else swB
        _, amps, _, _, _, _ = fitMultiFreq(tfr, fInst, [1.3e9], tRef=2.0e-9)
        row = {
            "sample_id": tag,
            "mech": "bus_shunt_0T",
            "contrast_V": contrastV,
            "pool_ctrl_V": poolVb,
            "target_resp": round(amps[0], 5),
            "env_pp_V": round(eMean, 5),
            "f_mean_GHz": round(fRate, 4),
            "norm_ratio": 0.0,
            "p_total_uW": round(pUw, 3),
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


def _g4cDivStackedTailWorker(args):
    """
    Mechanism B (In-cell series-stacked tail M10-M12 divisive conductance law, Algorithm 13):
    Target contrast at 1.3 GHz on stim (V_dc = 0.60 V); pooled suppression scales M12 eDRAM
    conductance via wPool in [0.90..0.42 V], yielding G_eff = G_s * G_w / (G_s + G_w).
    """
    contrastV, wPool, workRoot = args
    tag = f"g4c_stail_c{contrastV:.3f}_w{wPool:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scs = "\n".join([
        f"// G4c1 Series-Stacked Tail Divisive Gain Control | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vb 0)    vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        f"V_BL   (bl 0)    vsource dc={wPool:.4f} type=dc",
        f"V_ST   (st 0)    vsource type=sine sinedc=0.60 ampl={contrastV:.5f} freq=1.3G delay=2.0n",
        "X0     (vdd_r 0 st bl wl vb vout cap0 vg0 n1_0) larsh_cell",
        f"ic vout=0 cap0={wPool:.4f} vg0=0 n1_0=0",
        "save vout V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=8.0n skipdc=yes maxstep=0.5p outputstart=3.0n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 3.0e-9, 8.0e-9)
        tu, vo = resampleUniform(tAll, sig["vout"], 3.0e-9, 8.0e-9, 0.5e-12)
        _, _, envPp, (tfr, fInst), fRate, _, swO = extractCyclesStrict(tu, vo, minSwing=0.05, hystFrac=0.25)
        eMean = (sum(envPp) / len(envPp)) if envPp else swO
        _, amps, _, _, _, _ = fitMultiFreq(tfr, fInst, [1.3e9], tRef=2.0e-9)
        row = {
            "sample_id": tag,
            "mech": "stacked_tail_M10_M12",
            "contrast_V": contrastV,
            "pool_ctrl_V": round(0.90 - wPool, 4),  # Suppression index s = 0.90 - wPool >= 0
            "target_resp": round(amps[0], 5),
            "env_pp_V": round(eMean, 5),
            "f_mean_GHz": round(fRate, 4),
            "norm_ratio": 0.0,
            "p_total_uW": round(pUw, 3),
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


def _g4cDivMtWorker(args):
    """Test whether 0-T bus shunting preserves K=3 simultaneous FM tone ratios across pool levels."""
    poolVb, workRoot = args
    tag = f"g4c_mt_p{poolVb:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scs = "\n".join([
        f"// G4c1 Multi-Tone Ratio Invariance under 0-T Shunt Norm | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_r 0)     vsource dc=0.90 type=dc",
        "V_BIAS0 (vb0 0)       vsource dc=0.50 type=dc",
        f"V_BIASS (vbs 0)       vsource dc={poolVb:.4f} type=dc",
        f"V_WL    (wl 0)        vsource dc={vWl:.4f} type=dc",
        "V_BL0   (bl0 0)       vsource dc=0.75 type=dc",
        "V_ST0   (s0 0)        vsource dc=0.62 type=dc",
        "V_ST1   (s1 s0)       vsource type=sine sinedc=0 ampl=0.024 freq=1.0G sinephase=90 delay=2.0n",
        "V_ST2   (s2 s1)       vsource type=sine sinedc=0 ampl=0.016 freq=3.0G sinephase=90 delay=2.0n",
        "V_ST3   (st s2)       vsource type=sine sinedc=0 ampl=0.008 freq=5.0G sinephase=90 delay=2.0n",
        "X0      (vdd_r 0 st      bl0 wl vb0 bus_out c0 vg0 n1_0) larsh_cell",
        "XSHUNT  (vdd_r 0 0       bl0 wl vbs bus_out cs vgs n1_s) larsh_cell",
        "XLOAD   (vdd_r 0 bus_out bl0 wl vb0 out_l   cl vgl n1_l) larsh_cell",
        "ic bus_out=0 out_l=0 c0=0.75 cs=0.75 cl=0.75 n1_0=0 n1_s=0 n1_l=0",
        "save bus_out V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=8.0n skipdc=yes maxstep=0.5p outputstart=3.0n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    row = None
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 3.0e-9, 8.0e-9)
        tu, vb = resampleUniform(tAll, sig["bus_out"], 3.0e-9, 8.0e-9, 0.5e-12)
        _, _, envPp, (tfr, fInst), _, _, swB = extractCyclesStrict(tu, vb, minSwing=0.05, hystFrac=0.25)
        eMean = (sum(envPp) / len(envPp)) if envPp else swB
        _, amps, _, _, _, _ = fitMultiFreq(tfr, fInst, [1.0e9, 3.0e9, 5.0e9], tRef=2.0e-9)
        row = {
            "sample_id": tag,
            "pool_ctrl_V": poolVb,
            "env_pp_V": round(eMean, 5),
            "fm_t0_GHz": round(amps[0], 5),
            "fm_t1_GHz": round(amps[1], 5),
            "fm_t2_GHz": round(amps[2], 5),
            "ratio_t1_t0": round(amps[1] / max(amps[0], 1e-6), 4),
            "ratio_t2_t0": round(amps[2] / max(amps[0], 1e-6), 4),
            "p_total_uW": round(pUw, 3),
        }
    shutil.rmtree(shardDir, ignore_errors=True)
    return row


def _evalSpectralFfResLayer(wList: list[float], fInGhz: float, workRoot: str, tag: str):
    """
    Evaluate 52T (4-neuron) parallel Spectral-FF layer under subthreshold 3*f_0(w) excitation
    (V_dc = 0.34 V, A_in = 0.14 V) on a shared input wire.
    """
    shardDir = os.path.join(workRoot, tag)
    lines = [
        f"// G4c2 52T Spectral-FF 3*f0 Layer | {tag} f={fInGhz}G",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD   (vdd_r 0)   vsource dc=0.90 type=dc",
        "V_BIAS  (vbias 0)   vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)      vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_ST_DC (st_m 0)    vsource type=pulse val0=0 val1=0.34 delay=2.5n rise=10p fall=10p width=20n period=100n",
        f"V_ST_AC (stim st_m) vsource type=sine sinedc=0 ampl=0.14 freq={fInGhz:.3f}G delay=3.0n",
    ]
    icParts, saveNodes = [], ["V_VDD:p"]
    for i, wi in enumerate(wList):
        lines.append(f"V_BL_{i} (bl_{i} 0) vsource dc={wi:.5f} type=dc")
        lines.append(f"X{i} (vdd_r 0 stim bl_{i} wl vbias out_{i} cap_{i} vg_{i} n1_{i}) larsh_cell")
        icParts.append(f"out_{i}=0 cap_{i}=0 vg_{i}=0 n1_{i}=0")
        saveNodes.append(f"out_{i}")
    lines.extend([
        "ic " + " ".join(icParts),
        "save " + " ".join(saveNodes),
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=9.0n skipdc=yes maxstep=1.5p outputstart=4.0n strobeperiod=1.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    outList = []
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 9.0e-9)
        for i in range(len(wList)):
            tu, vo = resampleUniform(tAll, sig[f"out_{i}"], 4.0e-9, 9.0e-9, 1.5e-12)
            mv = sum(vo) / len(vo)
            vRms = math.sqrt(sum((x - mv) ** 2 for x in vo) / len(vo))
            edges, _, _, _, trGhz, _, _ = extractCyclesStrict(tu, vo, minSwing=0.04, hystFrac=0.25)
            # Coherent 1:3 parametric lock spectral power at f_in / 3
            _, amps3, _, _, _, _ = fitMultiFreq(tu, vo, [(fInGhz / 3.0) * 1e9], tRef=3.0e-9)
            cohMv = amps3[0] * 1e3
            plv3 = (
                abs(sum(cmath.exp(1j * 2.0 * math.pi * (fInGhz * 1e9) * (tr - 3.0e-9)) for tr in edges) / len(edges))
                if len(edges) >= 5
                else 0.0
            )
            outList.append({
                "neuron_idx": i,
                "w_dram_V": round(wList[i], 5),
                "v_rms_ac_V": round(vRms, 5),
                "coh_3f0_mV": round(cohMv, 3),
                "goodness_mV2": round(cohMv * cohMv, 2),
                "plv_3f0": round(plv3, 4),
                "true_rate_GHz": round(trGhz, 4),
                "p_avg_uW": round(pUw / len(wList), 3),
            })
    shutil.rmtree(shardDir, ignore_errors=True)
    return outList


def _makeExactRmsShapeSrc(shape: str, fIn: float, nodeOut: str, nodeRef: str) -> str:
    """Zero-mean RMS-calibrated (sigma = 0.141421 V, <0.15% spread) Spectre waveform source."""
    sigma = 0.2000 / math.sqrt(2.0)
    tNs = 1.0 / fIn
    if shape == "sine":
        return f"V_AC ({nodeOut} {nodeRef}) vsource type=sine sinedc=0 ampl=0.200000 freq={fIn:.3f}G delay=3.0n"
    elif shape == "square50":
        duty = 0.50
        tr = tf = 0.03 * tNs
        wHi = duty * tNs - tr
    elif shape == "spike15":
        duty = 0.15
        tr = tf = 0.02 * tNs
        wHi = duty * tNs - tr
    elif shape == "saw_rise":
        tr = 0.95 * tNs
        tf = 0.04 * tNs
        wHi = 0.005 * tNs
        duty = (wHi + 0.5 * (tr + tf)) / tNs
    elif shape == "saw_fall":
        tr = 0.04 * tNs
        tf = 0.95 * tNs
        wHi = 0.005 * tNs
        duty = (wHi + 0.5 * (tr + tf)) / tNs
    else:
        raise ValueError(shape)
    varU = duty * (1.0 - duty) - (tr + tf) / (6.0 * tNs)
    dv = sigma / math.sqrt(varU)
    v0, v1 = -duty * dv, (1.0 - duty) * dv
    return (
        f"V_AC ({nodeOut} {nodeRef}) vsource type=pulse val0={v0:.6f} val1={v1:.6f} "
        f"delay=3.0n rise={tr:.6f}n fall={tf:.6f}n width={wHi:.6f}n period={tNs:.6f}n"
    )


def _g4cMorphWorker(args):
    """Evaluate 52T (4 heterogeneous 13T neurons) receiving an identical equal-RMS AC waveform (sigma = 0.14142 V)."""
    shape, fIn, cellCfgs, workRoot = args
    tag = f"g4c_morph_{shape}_f{int(round(fIn))}"
    shardDir = os.path.join(workRoot, tag)
    lines = [
        f"// G4c2 52T Equal-RMS 4-Morphology Spectral-FF | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        _makeExactRmsShapeSrc(shape, fIn, "ac_in", "0"),
    ]
    icParts, saveNodes = [], ["ac_in", "V_VDD:p"]
    for i, (vdcI, wI) in enumerate(cellCfgs):
        lines.append(f"V_DC_{i} (st_{i} ac_in) vsource type=pulse val0=0 val1={vdcI:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n")
        lines.append(f"V_BL_{i} (bl_{i} 0)     vsource dc={wI:.4f} type=dc")
        lines.append(f"X{i} (vdd_r 0 st_{i} bl_{i} wl vbias out_{i} cap_{i} vg_{i} n1_{i}) larsh_cell")
        icParts.append(f"out_{i}=0 cap_{i}=0 vg_{i}=0 n1_{i}=0")
        saveNodes.append(f"out_{i}")
    lines.extend([
        "ic " + " ".join(icParts),
        "save " + " ".join(saveNodes),
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=9.0n skipdc=yes maxstep=0.5p outputstart=4.0n strobeperiod=0.5p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 4.0e-9, 9.0e-9)
        tu, ac = resampleUniform(tAll, sig["ac_in"], 4.0e-9, 9.0e-9, 0.5e-12)
        acMean = sum(ac) / len(ac)
        acRms = math.sqrt(sum((x - acMean) ** 2 for x in ac) / len(ac))
        for i, (vdcI, wI) in enumerate(cellCfgs):
            _, vo = resampleUniform(tAll, sig[f"out_{i}"], 4.0e-9, 9.0e-9, 0.5e-12)
            mv = sum(vo) / len(vo)
            vRms = math.sqrt(sum((x - mv) ** 2 for x in vo) / len(vo))
            _, _, _, _, trGhz, nf, _ = extractCyclesStrict(tu, vo, minSwing=0.04, hystFrac=0.25, fullSwingThresh=0.40)
            rows.append({
                "sample_id": f"{tag}_n{i}",
                "shape": shape,
                "f_in_GHz": fIn,
                "neuron_idx": i,
                "v_dc_V": vdcI,
                "w_dram_V": wI,
                "v_in_mean_V": round(vdcI + acMean, 5),
                "v_in_rms_ac_V": round(acRms, 5),
                "true_rate_GHz": round(trGhz, 4),
                "n_full_spikes": nf,
                "v_rms_ac_V": round(vRms, 5),
                "goodness_mV2": round((vRms * 1e3) ** 2, 2),
                "p_avg_uW": round(pUw / len(cellCfgs), 3),
            })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runG4cSuite(workers: int, outDir: str, workRoot: str):
    t0 = time.time()
    print("Running G4c: Divisive normalization (0-T bus shunt + series-stacked tail) and 52T Spectral-FF", flush=True)

    contrasts = [0.020, 0.040, 0.060]
    poolVbs = [0.00, 0.25, 0.35, 0.42, 0.48, 0.54, 0.62, 0.72, 0.85]
    shuntTasks = [(c, p, workRoot) for c in contrasts for p in poolVbs]

    wPools = [0.90, 0.80, 0.72, 0.64, 0.56, 0.48, 0.42]
    stailTasks = [(c, w, workRoot) for c in contrasts for w in wPools]

    mtPools = [0.00, 0.35, 0.48, 0.58, 0.70, 0.85]
    mtTasks = [(p, workRoot) for p in mtPools]

    # Four heterogeneous (v_dc, w_dram) bias points across one parallel 52T layer
    morphCfgs = [
        (0.36, 0.70),  # N0: threshold convexity/kurtosis detector (spike15)
        (0.44, 0.70),  # N1: 1:1 / 1:3 harmonic-lock detector (square50 @ 48G, saw_fall vs saw_rise @ 64G)
        (0.44, 0.55),  # N2: lower-f0 resonance detector
        (0.48, 0.85),  # N3: high-drive phase-asymmetry detector
    ]
    morphShapes = ["saw_fall", "saw_rise", "square50", "spike15"]
    morphTasks = [(sh, fi, morphCfgs, workRoot) for sh in morphShapes for fi in (48.0, 64.0)]

    divRows, mtRows, morphRows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tk in shuntTasks:
            futs[ex.submit(_g4cDivShuntWorker, tk)] = "div"
        for tk in stailTasks:
            futs[ex.submit(_g4cDivStackedTailWorker, tk)] = "div"
        for tk in mtTasks:
            futs[ex.submit(_g4cDivMtWorker, tk)] = "mt"
        for tk in morphTasks:
            futs[ex.submit(_g4cMorphWorker, tk)] = "morph"
        for fut in as_completed(futs):
            kind = futs[fut]
            if kind == "div":
                divRows.append(fut.result())
            elif kind == "mt":
                mtRows.append(fut.result())
            else:
                morphRows.extend(fut.result())

    baseMap = {}
    for r in divRows:
        if r["pool_ctrl_V"] == 0.0:
            key = (r["mech"], r["contrast_V"])
            baseMap[key] = r["env_pp_V"] if r["mech"] == "bus_shunt_0T" else r["target_resp"]
    for r in divRows:
        key = (r["mech"], r["contrast_V"])
        val = r["env_pp_V"] if r["mech"] == "bus_shunt_0T" else r["target_resp"]
        r["norm_ratio"] = round(val / max(baseMap.get(key, 1.0), 1e-9), 4)

    divRows.sort(key=lambda r: (r["mech"], r["contrast_V"], r["pool_ctrl_V"]))
    mtRows.sort(key=lambda r: r["pool_ctrl_V"])
    morphRows.sort(key=lambda r: (r["f_in_GHz"], r["shape"], r["neuron_idx"]))
    writeCsv(os.path.join(outDir, "g4c1_divisive_norm.csv"), g4cDivFields, divRows)
    writeCsv(os.path.join(outDir, "g4c1_divisive_multitone.csv"), g4cDivMtFields, mtRows)
    writeCsv(os.path.join(outDir, "g4c2_spectral_ff_morphology.csv"), g4cFfMorphFields, morphRows)

    _runG4c2ResTrain(outDir, workRoot)
    print(f"G4c complete in {time.time() - t0:.1f}s", flush=True)


def _runG4c2ResTrain(outDir: str, workRoot: str):
    """Closed-loop local Spectral-FF weight learning on 52T (4 neurons) for 3*f_0(w) resonance."""
    t0 = time.time()
    ffFreqs = [21.5, 24.0, 25.0, 26.0]
    wFf = [0.62, 0.72, 0.81, 0.82]  # Initial detuned weights (V)
    ffRows = []
    hW = 0.010  # 10 mV central-difference probe inside ~30 mV 1:3 lock tongue
    thetaG = 6000.0

    for ep in range(7):
        wp = [min(0.92, w + hW) for w in wFf]
        wm = [max(0.50, w - hW) for w in wFf]
        with ProcessPoolExecutor(max_workers=12) as ex:
            fCur = [ex.submit(_evalSpectralFfResLayer, wFf, f, workRoot, f"g4c_ff_e{ep}_c{ci}_0") for ci, f in enumerate(ffFreqs)]
            fPos = [ex.submit(_evalSpectralFfResLayer, wp,  f, workRoot, f"g4c_ff_e{ep}_c{ci}_p") for ci, f in enumerate(ffFreqs)] if ep < 6 else []
            fNeg = [ex.submit(_evalSpectralFfResLayer, wm,  f, workRoot, f"g4c_ff_e{ep}_c{ci}_m") for ci, f in enumerate(ffFreqs)] if ep < 6 else []
            resCur = [f.result() for f in fCur]
            resPos = [f.result() for f in fPos]
            resNeg = [f.result() for f in fNeg]

        for ci, fIn in enumerate(ffFreqs):
            for nr in resCur[ci]:
                ffRows.append({
                    "phase": "train" if ep < 6 else "final",
                    "epoch": ep,
                    "neuron_idx": nr["neuron_idx"],
                    "w_dram_V": nr["w_dram_V"],
                    "class_idx": ci,
                    "f_in_GHz": fIn,
                    "v_rms_ac_V": nr["v_rms_ac_V"],
                    "coh_3f0_mV": nr["coh_3f0_mV"],
                    "goodness_mV2": nr["goodness_mV2"],
                    "plv_3f0": nr["plv_3f0"],
                    "true_rate_GHz": nr["true_rate_GHz"],
                    "p_avg_uW": nr["p_avg_uW"],
                })

        diagG = [resCur[i][i]["goodness_mV2"] for i in range(4)]
        offMax = [max(resCur[c][i]["goodness_mV2"] for c in range(4) if c != i) for i in range(4)]
        acc = sum(1 for i in range(4) if diagG[i] > offMax[i])
        print(
            f"  [G4c2 Spectral-FF ep {ep}] w={[round(x, 3) for x in wFf]} | "
            f"diag_G={[int(g) for g in diagG]} | one-hot={acc}/4",
            flush=True,
        )

        if ep < 6:
            alpha = 1.0 / 5000.0
            for i in range(4):
                def _ffLoss(resSet):
                    gp = resSet[i][i]["goodness_mV2"]
                    lp = math.log1p(math.exp(max(-30.0, min(30.0, -alpha * (gp - thetaG)))))
                    ln = 0.0
                    for c in range(4):
                        if c != i:
                            gn = resSet[c][i]["goodness_mV2"]
                            ln += math.log1p(math.exp(max(-30.0, min(30.0, +alpha * (gn - thetaG))))) / 3.0
                    return lp + ln

                lP = _ffLoss(resPos)
                lM = _ffLoss(resNeg)
                grad = (lP - lM) / max(wp[i] - wm[i], 1e-6)
                gpCur = resCur[i][i]["goodness_mV2"]
                if gpCur < 2000.0:
                    # Undecayed local capture step while outside the 1:3 parametric lock tongue
                    vrmsI = resCur[i][i]["v_rms_ac_V"]
                    step = +0.035 if vrmsI < 0.105 else -0.035
                else:
                    # Damped fine-tuning once locked inside the 1:3 tongue
                    maxS = 0.012 * (0.82 ** ep)
                    step = max(-maxS, min(maxS, -0.010 * grad))
                wFf[i] = max(0.51, min(0.91, wFf[i] + step))

    writeCsv(os.path.join(outDir, "g4c2_spectral_ff_resonance.csv"), g4cFfResFields, ffRows)
    print(f"G4c2 Spectral-FF resonance complete in {time.time() - t0:.1f}s", flush=True)


g4dItemFields = [
    "case_id", "theta_mode", "t_slot_ns", "slot_idx", "tone_idx", "f_gamma_GHz",
    "true_val", "meas_raw_GHz", "pred_val", "err_val",
    "slot_theta_env_V", "theta_r2", "p_2cell_uW",
]

g4dSummaryFields = [
    "case_id", "theta_mode", "t_slot_ns", "n_items",
    "item_r2", "item_nrmse_pct", "max_abs_err",
    "theta_env_r2", "theta_env_pp_V", "p_2cell_uW",
]


def _runCfcCaseWorker(args):
    """
    26T (X0 -> X1, FO=1) theta-gamma cross-frequency coupling 4x4 = 16-item working memory.
    - Slow theta clock on vbias inside the linear FO=1 AM region:
        'sin_theta':  vbias(t) = 0.485 + 0.035 * cos(2*pi*f_theta*(t - t0))
        'step_theta': 4 envelope levels [0.440, 0.467, 0.493, 0.520 V] for slots 0..3
        'flat_ctrl':  vbias(t) = 0.485 V DC negative control
    - Fast gamma FM features on stim (V_dc = 0.65 V, w = 0.80 V):
        4 odd-integer IMD2-free tones inside each guard-banded slot interior T_int:
          Standard: T_slot = 1.10 ns, guard = 50 ps each side -> T_int = 1.00 ns, [1, 3, 5, 7] GHz
          Fast:     T_slot = 0.60 ns, guard = 50 ps each side -> T_int = 0.50 ns, [2, 6, 10, 14] GHz
    """
    caseId, thetaMode, tSlotNs, fGammaList, mat4x4, aFm, workRoot, wfDir = args
    guardNs = 0.05
    t0Ns = 3.0
    tThetaNs = 4.0 * tSlotNs
    fThetaGhz = 1.0 / tThetaNs
    tStopNs = t0Ns + tThetaNs + 0.30
    tag = f"g4d_{caseId}"
    shardDir = os.path.join(workRoot, tag)

    # Raised-tanh slot windows (tau_e = 12 ps -> 4*tau_e = 48 ps within 50 ps guard band)
    slotTerms = []
    for s in range(4):
        ts0 = t0Ns + s * tSlotNs
        ts1 = ts0 + tSlotNs
        trefS = ts0 + guardNs
        wExpr = f"0.5*(tanh((($time)-{ts0:.5f}n)/12p)-tanh((($time)-{ts1:.5f}n)/12p))"
        toneTerms = []
        for k, fk in enumerate(fGammaList):
            val = mat4x4[s][k]
            if abs(val) > 1e-9:
                amp = aFm * val
                toneTerms.append(f"({amp:+.6f})*cos({2.0 * math.pi * fk * 1e9:.6e}*(($time)-{trefS:.5f}n))")
        if toneTerms:
            slotTerms.append(f"({wExpr})*({'+'.join(toneTerms)})")

    if slotTerms:
        stimExpr = "0.65+" + "+".join(slotTerms)
    else:
        stimExpr = "0.65"

    if thetaMode == "sin_theta":
        vbLines = [
            "V_VB_DC (vb_m 0)    vsource dc=0.485 type=dc",
            f"V_VB_AC (vbias vb_m) vsource type=sine sinedc=0 ampl=0.035 freq={fThetaGhz:.6f}G sinephase=90 delay={t0Ns:.4f}n",
        ]
    elif thetaMode == "step_theta":
        lvls = [0.440, 0.467, 0.493, 0.520]
        vbTerms = []
        for s in range(4):
            ts0 = t0Ns + s * tSlotNs
            ts1 = ts0 + tSlotNs
            wExpr = f"0.5*(tanh((($time)-{ts0:.5f}n)/12p)-tanh((($time)-{ts1:.5f}n)/12p))"
            vbTerms.append(f"({lvls[s] - 0.485:+.4f})*({wExpr})")
        vbLines = [f"B_VB (vbias 0) bsource v=0.485+{'+'.join(vbTerms)}"]
    else:
        vbLines = ["V_VB_DC (vbias 0) vsource dc=0.485 type=dc"]

    lines = [
        f"// G4d Theta-Gamma CFC 4x4=16-Item Working Memory | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
        "V_BL   (bl 0)    vsource dc=0.80 type=dc",
        "V_VB1  (vb1 0)   vsource dc=0.50 type=dc",
        f"B_STIM (stim 0)  bsource v={stimExpr}",
    ]
    lines.extend(vbLines)
    lines.extend([
        "X0 (vdd_r 0 stim bl wl vbias out_0 cap_0 vg_0 n1_0) larsh_cell",
        "X1 (vdd_r 0 out_0 bl wl vb1  out_1 cap_1 vg_1 n1_1) larsh_cell",
        "ic out_0=0 out_1=0 cap_0=0.80 cap_1=0.80 n1_0=0 n1_1=0",
        "save out_0 vbias stim V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"tran tran stop={tStopNs:.3f}n skipdc=yes maxstep=0.5p outputstart=2.5n strobeperiod=0.5p annotate=no maxiters=5",
    ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    itemRows = []
    summary = None
    fHz = [f * 1e9 for f in fGammaList]

    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], t0Ns * 1e-9, (t0Ns + tThetaNs) * 1e-9)
        tu, vo = resampleUniform(tAll, sig["out_0"], (t0Ns - 0.1) * 1e-9, (t0Ns + tThetaNs + 0.1) * 1e-9, 0.5e-12)
        _, tPk, envPp, (tfr, fInst), _, _, _ = extractCyclesStrict(tu, vo, minSwing=0.10, hystFrac=0.25)

        tECyc = [t for t in tPk if t0Ns * 1e-9 <= t <= (t0Ns + tThetaNs) * 1e-9]
        vECyc = [e for t, e in zip(tPk, envPp) if t0Ns * 1e-9 <= t <= (t0Ns + tThetaNs) * 1e-9]
        if thetaMode == "sin_theta" and len(tECyc) > 10:
            _, eAmps, _, _, thR2, _ = fitMultiFreq(tECyc, vECyc, [fThetaGhz * 1e9], tRef=t0Ns * 1e-9)
            thPp = 2.0 * eAmps[0]
        elif thetaMode == "step_theta" and len(tECyc) > 10:
            _, vbU = resampleUniform(tAll, sig["vbias"], (t0Ns - 0.1) * 1e-9, (t0Ns + tThetaNs + 0.1) * 1e-9, 0.5e-12)
            vbAtPk = []
            for t in tECyc:
                idx = int(round((t - (t0Ns - 0.1) * 1e-9) / 0.5e-12))
                idx = max(0, min(len(vbU) - 1, idx))
                vbAtPk.append(vbU[idx])
            thR2 = pearsonR2Py(vbAtPk, vECyc)
            thPp = max(vECyc) - min(vECyc)
        else:
            thR2 = 0.0
            thPp = (max(vECyc) - min(vECyc)) if vECyc else 0.0

        rawMeas = []
        trueVals = []
        slotEnvs = []
        for s in range(4):
            tIn0 = (t0Ns + s * tSlotNs + guardNs) * 1e-9
            tIn1 = (t0Ns + (s + 1) * tSlotNs - guardNs) * 1e-9
            tS = [t for t in tfr if tIn0 <= t <= tIn1]
            fS = [fv for t, fv in zip(tfr, fInst) if tIn0 <= t <= tIn1]
            eS = [ev for t, ev in zip(tPk, envPp) if tIn0 <= t <= tIn1]
            eMean = (sum(eS) / len(eS)) if eS else 0.0
            slotEnvs.append(eMean)
            _, _, cosC, _, _, _ = fitMultiFreq(tS, fS, fHz, tRef=tIn0)
            for k in range(4):
                rawMeas.append(cosC[k])
                trueVals.append(mat4x4[s][k])

        denom = sum(x * x for x in trueVals)
        scale = (sum(y * x for x, y in zip(trueVals, rawMeas)) / denom) if denom > 1e-9 else 1.0
        preds = [(y / scale if abs(scale) > 1e-9 else 0.0) for y in rawMeas]

        for idxI in range(16):
            s = idxI // 4
            k = idxI % 4
            itemRows.append({
                "case_id": caseId,
                "theta_mode": thetaMode,
                "t_slot_ns": tSlotNs,
                "slot_idx": s,
                "tone_idx": k,
                "f_gamma_GHz": fGammaList[k],
                "true_val": round(trueVals[idxI], 4),
                "meas_raw_GHz": round(rawMeas[idxI], 5),
                "pred_val": round(preds[idxI], 5),
                "err_val": round(preds[idxI] - trueVals[idxI], 5),
                "slot_theta_env_V": round(slotEnvs[s], 5),
                "theta_r2": round(thR2, 5),
                "p_2cell_uW": round(pUw, 3),
            })

        r2It = pearsonR2Py(trueVals, preds) if denom > 1e-9 else 0.0
        rmse = math.sqrt(sum((p - t) ** 2 for p, t in zip(preds, trueVals)) / 16.0)
        rngT = (max(trueVals) - min(trueVals)) if denom > 1e-9 else 2.0
        nrmsePct = (rmse / max(rngT, 1e-6)) * 100.0
        summary = {
            "case_id": caseId,
            "theta_mode": thetaMode,
            "t_slot_ns": tSlotNs,
            "n_items": 16,
            "item_r2": round(r2It, 5),
            "item_nrmse_pct": round(nrmsePct, 3),
            "max_abs_err": round(max(abs(p - t) for p, t in zip(preds, trueVals)), 4),
            "theta_env_r2": round(thR2, 5),
            "theta_env_pp_V": round(thPp, 4),
            "p_2cell_uW": round(pUw, 3),
        }

        if wfDir and caseId in ("sin_m0", "step_m0"):
            nM = min(len(tfr), len(envPp))
            saveTraceCsv(
                os.path.join(wfDir, f"wf_g4d_{caseId}.csv"),
                {"time_s": tfr[:nM], "f_inst_GHz": fInst[:nM], "env_pp_V": envPp[:nM]},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return itemRows, summary


def runG4dSuite(workers: int, outDir: str, workRoot: str, wfDir: str):
    t0 = time.time()
    print("Running G4d: Theta-gamma CFC 4x4 = 16-item working memory on one wire (FO=1)", flush=True)

    mats = [
        # m0: 4-PAM sequence across {-1, -0.33, +0.33, +1}
        [
            [+1.00, -0.33, +0.33, -1.00],
            [-0.33, +1.00, -1.00, +0.33],
            [+0.33, -1.00, +1.00, -0.33],
            [-1.00, +0.33, -0.33, +1.00],
        ],
        # m1: Continuous analog sequence
        [
            [+0.85, -0.40, +0.20, -0.90],
            [-0.70, +0.55, -0.15, +0.95],
            [+0.30, +0.80, -0.85, -0.25],
            [-0.50, -0.65, +0.90, +0.45],
        ],
        # m2: Sparse / orthogonal pattern
        [
            [+1.00,  0.00, -1.00,  0.00],
            [ 0.00, +1.00,  0.00, -1.00],
            [-0.75, +0.75, +0.75, -0.75],
            [+0.50, -0.50, -0.50, +0.50],
        ],
        # m3: High-contrast ramp sequence
        [
            [-0.95, -0.60, -0.20, +0.40],
            [-0.45, +0.10, +0.65, +0.95],
            [+0.90, +0.35, -0.30, -0.85],
            [+0.25, -0.80, +0.70, -0.10],
        ],
    ]
    fStd = [1.0, 3.0, 5.0, 7.0]
    fFast = [2.0, 6.0, 10.0, 14.0]
    aFm = 0.008  # Keeps a_am/a_fm above 2.8 for low AM/FM cross-leakage

    tasks = [
        ("sin_m0",   "sin_theta",  1.10, fStd,  mats[0], aFm, workRoot, wfDir),
        ("sin_m1",   "sin_theta",  1.10, fStd,  mats[1], aFm, workRoot, None),
        ("sin_m2",   "sin_theta",  1.10, fStd,  mats[2], aFm, workRoot, None),
        ("sin_m3",   "sin_theta",  1.10, fStd,  mats[3], aFm, workRoot, None),
        ("step_m0",  "step_theta", 1.10, fStd,  mats[0], aFm, workRoot, wfDir),
        ("step_m1",  "step_theta", 1.10, fStd,  mats[1], aFm, workRoot, None),
        ("fast_m0",  "sin_theta",  0.60, fFast, mats[0], aFm, workRoot, None),
        ("fast_m1",  "sin_theta",  0.60, fFast, mats[1], aFm, workRoot, None),
        ("ctrl_flat_m0", "flat_ctrl", 1.10, fStd, mats[0], aFm, workRoot, None),
        ("ctrl_zero_g",  "sin_theta", 1.10, fStd, [[0.0] * 4 for _ in range(4)], aFm, workRoot, None),
    ]

    allItems, allSum = [], []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for itRows, sm in ex.map(_runCfcCaseWorker, tasks):
            allItems.extend(itRows)
            allSum.append(sm)
            print(
                f"  [G4d {sm['case_id']:12s}] R2={sm['item_r2']:.5f} NRMSE={sm['item_nrmse_pct']:5.2f}% "
                f"theta_R2={sm['theta_env_r2']:.4f} env_pp={sm['theta_env_pp_V']:.3f}V P={sm['p_2cell_uW']:.1f}uW",
                flush=True,
            )

    writeCsv(os.path.join(outDir, "g4d_cfc_items_16.csv"), g4dItemFields, allItems)
    writeCsv(os.path.join(outDir, "g4d_cfc_summary.csv"), g4dSummaryFields, allSum)
    print(f"G4d complete in {time.time() - t0:.1f}s", flush=True)


def _probeJeffress52To54t(args):
    w0, w1, lagPs, kind, p1, p2, vTh1, vTh2, workRoot, tag = args
    shardDir = os.path.join(workRoot, tag)
    fIn = 25.0
    tPs = 1000.0 / fIn
    lines = [
        f"// G4a {kind} n1-Adler-Jeffress | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters lag_t={lagPs:.3f}p",
        "parameters dly_0=1.50n",
        "parameters dly_1=1.50n+lag_t",
        subcktDef,
        "V_VDD  (vdd_r 0) vsource dc=0.90 type=dc",
        "V_BIAS (vbias 0) vsource dc=0.50 type=dc",
        "V_STDC (st_dc 0) vsource dc=0.50 type=dc",
        f"V_TH1  (vth1  0) vsource dc={vTh1:.4f} type=dc",
        f"V_TH2  (vth2  0) vsource dc={vTh2:.4f} type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.2n rise=10p fall=10p width=1.0n period=100n",
        f"V_BL0  (bl0 0)   vsource dc={w0:.5f} type=dc",
        f"V_BL1  (bl1 0)   vsource dc={w1:.5f} type=dc",
        "V_BLC  (blc 0)   vsource dc=0.72 type=dc",
        "V_BLO  (blo 0)   vsource dc=0.72 type=dc",
        f"V_S0   (st0 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay=dly_0",
        f"V_S1   (st1 0)   vsource type=sine sinedc=0.45 ampl=0.30 freq={fIn:.3f}G sinephase=90 delay=dly_1",
        "C_INJ0 (st0 m_i0) capacitor c=20f",
        "R_INJ0 (m_i0 nd0) resistor r=30K",
        "C_INJ1 (st1 m_i1) capacitor c=20f",
        "R_INJ1 (m_i1 nd1) resistor r=30K",
        "XD0    (vdd_r 0 st_dc bl0 wl vbias dly0  cd0 vgd0 nd0) larsh_cell",
        "XD1    (vdd_r 0 st_dc bl1 wl vbias dly1  cd1 vgd1 nd1) larsh_cell",
    ]
    if kind == "52T_R":
        lines.extend([
            "C_S0   (dly0 ms0)  capacitor c=10f",
            f"R_S0   (ms0 bus_1) resistor  r={p1:.1f}K",
            "C_S1   (dly1 ms1)  capacitor c=10f",
            f"R_S1   (ms1 bus_1) resistor  r={p1:.1f}K",
            f"R_TH1  (vth1 bus_1) resistor r={p2:.1f}K",
        ])
    else:
        # 54T variant with two minimum-size common-source unidirectional isolator FETs
        lines.extend([
            "M_IS0  (sum_d dly0 0 0) nch_svt_mac l=16n nfin=2 m=1 nf=1 sa=90n sb=90n",
            "M_IS1  (sum_d dly1 0 0) nch_svt_mac l=16n nfin=2 m=1 nf=1 sa=90n sb=90n",
            f"R_LD   (vdd_r sum_d) resistor  r={p1:.1f}K",
            "C_SM   (sum_d bus_1) capacitor c=6.0f",
            "R_TH1  (vth1  bus_1) resistor  r=100K",
        ])
    lines.extend([
        "XCOINC (vdd_r 0 bus_1 blc wl vbias mid_c cc vgc nc) larsh_cell",
        "C_O    (mid_c st_o) capacitor c=6.0f",
        "R_TH2  (vth2  st_o) resistor  r=100K",
        "XOUT   (vdd_r 0 st_o  blo wl vbias bus_2 co vgo no) larsh_cell",
        "ic dly0=0 dly1=0 bus_1=0.30 mid_c=0 st_o=0.18 bus_2=0 nd0=0 nd1=0 nc=0 no=0",
        "save dly0 dly1 bus_1 bus_2 V_VDD:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=4.8n skipdc=yes maxstep=1p outputstart=2.4n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    out = {}
    for sig in iterNutasciiBlocks(rawPath):
        tAll = sig["time"]
        pUw = computePowerUw(tAll, 0.90, sig["V_VDD:p"], 2.6e-9, 4.6e-9)
        tu, b1 = resampleUniform(tAll, sig["bus_1"], 2.6e-9, 4.6e-9, 1e-12)
        _, b2 = resampleUniform(tAll, sig["bus_2"], 2.6e-9, 4.6e-9, 1e-12)
        _, vd0 = resampleUniform(tAll, sig["dly0"], 2.6e-9, 4.6e-9, 1e-12)
        _, vd1 = resampleUniform(tAll, sig["dly1"], 2.6e-9, 4.6e-9, 1e-12)
        sw1 = max(b1) - min(b1)
        _, _, _, _, _, nf2, sw2 = extractCyclesStrict(tu, b2, minSwing=0.05, hystFrac=0.25, fullSwingThresh=0.40)
        e0, _, _, _, _, _, _ = extractCyclesStrict(tu, vd0, minSwing=0.25, hystFrac=0.25)
        e1, _, _, _, _, _, _ = extractCyclesStrict(tu, vd1, minSwing=0.25, hystFrac=0.25)
        perS = tPs * 1e-12

        def _ct(edges, tref):
            if len(edges) < 5:
                return float("nan"), 0.0
            z = sum(cmath.exp(1j * 2.0 * math.pi * ((t - tref) / perS)) for t in edges) / len(edges)
            ang = cmath.phase(z)
            if ang < 0:
                ang += 2.0 * math.pi
            return (ang / (2.0 * math.pi)) * tPs, abs(z)

        arr0, _ = _ct(e0, 1.50e-9)
        arr1, _ = _ct(e1, 1.50e-9)
        dt = _wrapDtPs(arr1 - arr0, tPs) if (not math.isnan(arr0) and not math.isnan(arr1)) else float("nan")
        out = {"lag": lagPs, "dt": dt, "sw1": sw1, "sw2": sw2, "nf2": nf2, "p_uw": pUw}
    shutil.rmtree(shardDir, ignore_errors=True)
    return out


def runSanity(workers: int, workRoot: str):
    t0 = time.time()
    print("Gauntlet Stage G4 sanity: 52T high-Z T-summer vs 54T 2-FET isolator", flush=True)
    lagsChk = [-12.0, -6.0, -3.0, 0.0, +3.0, +6.0, +12.0]
    cfgs = [
        ("52T_R",  65.0, 60.0, 0.34, 0.18),
        ("52T_R",  80.0, 80.0, 0.36, 0.18),
        ("54T_M",   8.0,  0.0, 0.22, 0.18),
        ("54T_M",   8.0,  0.0, 0.26, 0.18),
        ("54T_M",  12.0,  0.0, 0.22, 0.18),
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fCal = {
            cfg: [
                ex.submit(_probeJeffress52To54t, (0.61, 0.49, 0.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"sc0_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
                ex.submit(_probeJeffress52To54t, (0.61, 0.88, 0.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"sc1_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
            ]
            for cfg in cfgs
        }
        fBase = {
            cfg: [
                ex.submit(_probeJeffress52To54t, (0.61, 0.61, lp, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"sb_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}_{lp:+.0f}".replace("+", "p").replace("-", "m")))
                for lp in lagsChk
            ]
            for cfg in cfgs
        }
        fLrn = {
            cfg: [
                ex.submit(_probeJeffress52To54t, (0.720, 0.526, -6.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"slt_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
                ex.submit(_probeJeffress52To54t, (0.720, 0.526, +6.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"sld_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
                ex.submit(_probeJeffress52To54t, (0.526, 0.720, +6.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"spt_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
                ex.submit(_probeJeffress52To54t, (0.526, 0.720, -6.0, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], workRoot, f"spd_{cfg[0]}_{int(cfg[1])}_{int(cfg[3]*100)}")),
            ]
            for cfg in cfgs
        }
        for cfg in cfgs:
            kd, p1, _, v1, v2 = cfg
            c0, c1 = [f.result() for f in fCal[cfg]]
            rb = [f.result() for f in fBase[cfg]]
            rt, rd, pt, pdRes = [f.result() for f in fLrn[cfg]]
            bStr = " | ".join(f"{r['lag']:+.0f}p:{r['sw2']:.3f}V({r['nf2']:2d})" for r in rb)
            cdbN = 20.0 * math.log10(max(rt["sw2"], 1e-4) / max(rd["sw2"], 1e-4))
            cdbP = 20.0 * math.log10(max(pt["sw2"], 1e-4) / max(pdRes["sw2"], 1e-4))
            print(f"  [{kd} p1={p1:.0f}k Vth={v1:.2f}/{v2:.2f}] SPAN={c0['dt']-c1['dt']:.2f}p ({c1['dt']:+.2f}..{c0['dt']:+.2f}) | BASE: {bStr}", flush=True)
            print(
                f"    NEG6(dt={rt['dt']:+.2f}p,b1={rt['sw1']:.2f}):{rt['sw2']:.3f}V({rt['nf2']:2d})/{rd['sw2']:.3f}V({rd['nf2']:2d})->{cdbN:+5.1f}dB | "
                f"POS6(dt={pt['dt']:+.2f}p):{pt['sw2']:.3f}V({pt['nf2']:2d})/{pdRes['sw2']:.3f}V({pdRes['nf2']:2d})->{cdbP:+5.1f}dB | P={rt['p_uw']:.1f}uW",
                flush=True,
            )
    print(f"Stage G4 sanity complete in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Gauntlet Stage G4 Spectre runner")
    ap.add_argument("--mode", choices=["sanity", "g4a", "g4b", "g4c", "g4c2", "g4d", "all"], default="sanity")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    ap.add_argument("--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    ap.add_argument("--g4a-vbias", dest="g4aVbias", type=float, default=0.50)
    ap.add_argument("--g4a-pw", dest="g4aPw", type=float, default=15.0)
    args = ap.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    wfDir = os.path.join(args.outDir, "waveforms")
    os.makedirs(wfDir, exist_ok=True)
    shutil.rmtree(args.workRoot, ignore_errors=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanity(args.workers, args.workRoot)
    elif args.mode == "g4a":
        runG4aSuite(args.workers, args.outDir, args.workRoot, wfDir, args.g4aVbias, args.g4aPw)
    elif args.mode == "g4b":
        runG4bSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g4c":
        runG4cSuite(args.workers, args.outDir, args.workRoot)
    elif args.mode == "g4c2":
        _runG4c2ResTrain(args.outDir, args.workRoot)
    elif args.mode == "g4d":
        runG4dSuite(args.workers, args.outDir, args.workRoot, wfDir)
    elif args.mode == "all":
        runG4aSuite(args.workers, args.outDir, args.workRoot, wfDir, args.g4aVbias, args.g4aPw)
        runG4bSuite(args.workers, args.outDir, args.workRoot)
        runG4cSuite(args.workers, args.outDir, args.workRoot)
        runG4dSuite(args.workers, args.outDir, args.workRoot, wfDir)

    shutil.rmtree(args.workRoot, ignore_errors=True)


if __name__ == "__main__":
    main()
