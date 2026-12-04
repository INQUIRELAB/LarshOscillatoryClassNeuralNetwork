#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Sharded Spectre worker for Wave 1 modulation and phase campaigns (C1 AM, C2 FM, C3 PM/PRC).

Uses Python 3.9+ stdlib only. Target PDK corner: 16 nm FinFET (TTMacro_MOS_MOSCAP).

Modes:
  --mode sanity [--workers 8]
      Quick end-to-end check (C1a, C1d, C2a, C2b, C3a ref, C3b 1:1, C3b 2:1).
  --mode c1 [--workers 32]
      Campaign 1: amplitude modulation (4 mechanisms x 3 VDD x 7 f_m x 6 depths).
  --mode c2 [--workers 32]
      Campaign 2: frequency modulation (stim, cap direct, transparent BL, plus step).
  --mode c3 [--workers 32]
      Campaign 3: 32-phase PRC, 1:1 and 2:1 SHIL Arnold tongues, pure PM phi(w),
      0/pi bistability, and dynamic BPSK phase-switching waveforms.
  --mode all [--workers 32]
      Runs c1, c2, and c3 sequentially.
"""

from __future__ import annotations

import argparse
import cmath
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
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
    // 6T 3-stage astable ring oscillator (virtual ground = vgnd)
    M0  (net2  n1    vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M3  (net9  net2  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M4  (n1    net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M1  (net2  n1    vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M2  (net9  net2  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M5  (n1    net9  vgnd     gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n

    // 4T quad-state output buffer
    M6  (out   net9  vdd_rail vdd_rail) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M7  (out   n1    net15    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M8  (net15 net15 gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M9  (net15 vbias gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n

    // 3T + 1C series-stacked tail ground shunt and eDRAM weight cell
    M10 (vgnd  stim  net10    gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M12 (net10 cap   gnd      gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    M11 (cap   wl    bl       gnd)      nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
    C0  (cap   gnd)  capacitor c=10f
ends larsh_cell
"""

vWl = 1.25


def runSpectreJob(shardDir: str, scsText: str):
    os.makedirs(shardDir, exist_ok=True)
    scsName = "sim.scs"
    logName = "sim.log"
    rawName = "sim.raw"
    scsPath = os.path.join(shardDir, scsName)
    rawPath = os.path.join(shardDir, rawName)
    logPath = os.path.join(shardDir, logName)

    with open(scsPath, "w", encoding="utf-8", newline="\n") as f:
        f.write(scsText)

    lastRc = -1
    for attempt in range(3):
        proc = subprocess.run(
            ["spectre", "-format", "nutascii", scsName, "=log", logName],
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
    """Stream-parse a multi-block nutascii .raw file yielding one dict per block."""
    varNames = []
    numVars = 0
    inVars = False
    inVals = False
    cols = None
    buf = []

    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Plotname:"):
                if cols is not None and varNames:
                    yield {name: cols[idx] for idx, name in enumerate(varNames)}
                varNames = []
                numVars = 0
                inVars = False
                inVals = False
                cols = None
                buf = []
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
                    inVars = False
                    inVals = True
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
    """Sample (tList, vList) onto uniform grid t0 + k * dt <= t1 via linear interpolation."""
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
        tA, tB = tList[j], tList[j + 1] if j + 1 < n else tList[j]
        if tB > tA and tA <= tk <= tB:
            frac = (tk - tA) / (tB - tA)
            outV[k] = vList[j] + frac * (vList[j + 1] - vList[j])
        elif tk <= tA:
            outV[k] = vList[j]
        else:
            outV[k] = vList[min(j + 1, n - 1)]
    return outT, outV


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
    """Dense Gaussian elimination with partial pivoting (stdlib only)."""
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


def fitHarmonicSeries(tPts, yPts, fHz: float, nHarm: int = 3):
    """Least-squares fit of y(t) = c0 + sum_{h=1..nHarm} [a_h cos + b_h sin]."""
    m = len(tPts)
    p = 1 + 2 * nHarm
    if m < p + 2 or fHz <= 0.0:
        meanY = (sum(yPts) / m) if m > 0 else 0.0
        return {
            "dc": meanY, "a1": 0.0, "a2": 0.0, "a3": 0.0,
            "phase1_rad": 0.0, "r2_fund": 0.0, "thd_db": 0.0, "nrmse_pct": 100.0,
        }

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    twoPiF = 2.0 * math.pi * fHz
    t0 = tPts[0]

    for k in range(m):
        dt = tPts[k] - t0
        yk = yPts[k]
        row = [1.0]
        for h in range(1, nHarm + 1):
            ang = twoPiF * h * dt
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
    amps = []
    for h in range(1, nHarm + 1):
        ah = coeffs[2 * h - 1]
        bh = coeffs[2 * h]
        amps.append(math.hypot(ah, bh))
    a1 = amps[0] if len(amps) >= 1 else 0.0
    a2 = amps[1] if len(amps) >= 2 else 0.0
    a3 = amps[2] if len(amps) >= 3 else 0.0
    phase1 = math.atan2(coeffs[1], coeffs[2])

    meanY = sum(yPts) / m
    ssTot = sum((y - meanY) ** 2 for y in yPts)
    ssRes = 0.0
    for k in range(m):
        ang = twoPiF * (tPts[k] - t0)
        yHat = dc + coeffs[1] * math.cos(ang) + coeffs[2] * math.sin(ang)
        err = yPts[k] - yHat
        ssRes += err * err

    r2Fund = (1.0 - ssRes / ssTot) if ssTot > 1e-24 else 0.0
    harmPwr = sum(a * a for a in amps[1:])
    thdDb = 10.0 * math.log10(max(harmPwr, 1e-30) / max(a1 * a1, 1e-30)) if a1 > 1e-12 else 0.0
    span = max(yPts) - min(yPts)
    nrmse = (math.sqrt(ssRes / m) / max(span, 1e-12) * 100.0) if m > 0 else 100.0

    return {
        "dc": dc, "a1": a1, "a2": a2, "a3": a3,
        "phase1_rad": phase1, "r2_fund": r2Fund, "thd_db": thdDb, "nrmse_pct": nrmse,
    }


def extractCycles(tWin, vWin, minSwing: float = 0.03):
    """Extract per-cycle peaks, valleys, rising midpoint crossings, envelope, and f_inst.

    Uses local hysteresis (6% of peak swing) so deeply amplitude-modulated carriers
    remain tracked through low-amplitude cycles.
    """
    n = len(tWin)
    if n < 20:
        return [], [], [], [], [], ([], [])
    vMaxAll = max(vWin)
    vMinAll = min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], [], [], [], [], ([], [])

    hyst = max(0.012, 0.06 * (vMaxAll - vMinAll))
    peaksIdx = []
    valleysIdx = []

    # state: 0 = init, 1 = tracking peak (rising), -1 = tracking valley (falling)
    state = 0
    curMaxV = vWin[0]
    curMaxI = 0
    curMinV = vWin[0]
    curMinI = 0

    for i in range(1, n):
        vi = vWin[i]
        if state == 0:
            if vi > curMaxV:
                curMaxV, curMaxI = vi, i
            if vi < curMinV:
                curMinV, curMinI = vi, i
            if curMaxV - vi >= hyst:
                peaksIdx.append(curMaxI)
                state = -1
                curMinV, curMinI = vi, i
            elif vi - curMinV >= hyst:
                valleysIdx.append(curMinI)
                state = 1
                curMaxV, curMaxI = vi, i
        elif state == 1:
            if vi >= curMaxV:
                curMaxV, curMaxI = vi, i
            elif curMaxV - vi >= hyst:
                peaksIdx.append(curMaxI)
                state = -1
                curMinV, curMinI = vi, i
        else:
            if vi <= curMinV:
                curMinV, curMinI = vi, i
            elif vi - curMinV >= hyst:
                valleysIdx.append(curMinI)
                state = 1
                curMaxV, curMaxI = vi, i

    tRise = []
    tPk = []
    vPk = []
    vVal = []
    envPp = []

    pPtr = 0
    for viIdx in valleysIdx:
        while pPtr < len(peaksIdx) and peaksIdx[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= len(peaksIdx):
            break
        piIdx = peaksIdx[pPtr]
        vp = vWin[piIdx]
        vv = vWin[viIdx]
        sw = vp - vv
        if sw < minSwing * 0.5:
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
        envPp.append(sw)

    tFreq = []
    fInstGhz = []
    for k in range(len(tRise) - 1):
        dtC = tRise[k + 1] - tRise[k]
        if dtC > 1e-13:
            tFreq.append(0.5 * (tRise[k] + tRise[k + 1]))
            fInstGhz.append(1.0 / (dtC * 1e9))

    return tRise, tPk, vPk, vVal, envPp, (tFreq, fInstGhz)


def dftMagAtFreq(vUnif, dt: float, fHz: float) -> float:
    """Hann-windowed single-bin DFT magnitude at arbitrary frequency fHz."""
    n = len(vUnif)
    if n < 16 or fHz <= 0.0:
        return 0.0
    meanV = sum(vUnif) / n
    reSum = 0.0
    imSum = 0.0
    wSum = 0.0
    twoPiFDt = 2.0 * math.pi * fHz * dt
    invNm1 = 2.0 * math.pi / (n - 1)
    for k in range(n):
        wk = 0.5 * (1.0 - math.cos(invNm1 * k))
        xv = (vUnif[k] - meanV) * wk
        ang = twoPiFDt * k
        reSum += xv * math.cos(ang)
        imSum -= xv * math.sin(ang)
        wSum += wk
    return 2.0 * math.hypot(reSum, imSum) / max(wSum, 1e-30)


def computePowerMetrics(tList, vddList, iVddList, t0: float, t1: float):
    """Integrate active energy (fJ) and average power (uW) over [t0, t1]."""
    eJ = 0.0
    dur = 0.0
    for k in range(len(tList) - 1):
        tA, tB = tList[k], tList[k + 1]
        if tB <= t0 or tA >= t1:
            continue
        dt = tB - tA
        pA = -vddList[k] * iVddList[k]
        pB = -vddList[k + 1] * iVddList[k + 1]
        eJ += 0.5 * (pA + pB) * dt
        dur += dt
    pUw = (eJ / dur * 1e6) if dur > 0 else 0.0
    return eJ * 1e15, pUw


def wrapPi(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


# Campaign 1: amplitude modulation (C1_AM)

c1Fields = [
    "sample_id", "mech", "vdd_V", "v_dc_V", "w_dram_V", "f_m_GHz", "amp_m_V",
    "spike_count", "f_carrier_GHz", "env_dc_V", "env_min_V", "env_max_V",
    "v_pk_dc_V", "v_val_dc_V", "am_amp_V", "m_am_index", "am_r2", "am_thd_db", "am_nrmse_pct",
    "parasitic_fm_GHz", "parasitic_fm_pct", "fm_r2",
    "spec_carrier_V", "spec_lsb_V", "spec_usb_V", "sideband_ratio_dBc",
    "e_win_fJ", "p_avg_uW", "cap_hold_V",
]


def buildC1Netlist(mech: str, vdd: float, fMGhz: float, ampList: list[float]):
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    if mech == "C1a_stim_knee":
        vDc = round(0.39 + 0.133 * (vdd - 0.60), 4)
        wDram = round(vdd, 4)
    elif mech == "C1b_vbias":
        vDc = vbiasNom
        wDram = round(vdd, 4)
    elif mech == "C1c_vdd":
        vDc = round(vdd, 4)
        wDram = round(vdd, 4)
    elif mech == "C1d_bus_shunt":
        vDc = vbiasNom
        wDram = round(vdd, 4)
    else:
        raise ValueError(f"Unknown C1 mechanism: {mech}")

    ampsStr = " ".join(f"{a:.4f}" for a in ampList)
    lines = [
        f"// Wave 1 C1 AM | mech={mech} VDD={vdd:.3f}V f_m={fMGhz:.3f}GHz",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        "",
        pdkInclude,
        "",
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters v_dc={vDc:.4f}",
        f"parameters w_val={wDram:.4f}",
        f"parameters f_m={fMGhz:.6f}G",
        f"parameters amp_m={ampList[0]:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        "",
        subcktDef,
        "V_WL  (wl_net 0) vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL  (bl_net 0) vsource dc=w_val type=dc",
    ]

    if mech == "C1c_vdd":
        lines.extend([
            "V_VDD_DC (vdd_mid 0)       vsource dc=vdd_val type=dc",
            "V_VDD_AC (vdd_rail vdd_mid) vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "V_STIM   (stim_net 0)      vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_BIAS   (vbias_net 0)     vsource dc=vbias_nom type=dc",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail cap0 V_VDD_DC:p",
        ])
    elif mech == "C1a_stim_knee":
        lines.extend([
            "V_VDD_DC (vdd_rail 0)       vsource dc=vdd_val type=dc",
            "V_STIM_D (stim_mid 0)       vsource type=pulse val0=0 val1=v_dc delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_STIM_A (stim_net stim_mid) vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "V_BIAS   (vbias_net 0)      vsource dc=vbias_nom type=dc",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail stim_net cap0 V_VDD_DC:p",
        ])
    elif mech == "C1b_vbias":
        lines.extend([
            "V_VDD_DC (vdd_rail 0)        vsource dc=vdd_val type=dc",
            "V_STIM   (stim_net 0)        vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_BIAS_D (vb_mid 0)          vsource dc=v_dc type=dc",
            "V_BIAS_A (vbias_net vb_mid)  vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail vbias_net cap0 V_VDD_DC:p",
        ])
    elif mech == "C1d_bus_shunt":
        # 1 active carrier + 3 silent shunt neurons on shared wire vout
        lines.extend([
            "V_VDD_DC (vdd_rail 0)           vsource dc=vdd_val type=dc",
            "V_STIM   (stim_net 0)           vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_BIAS_C (vbias_car 0)          vsource dc=vbias_nom type=dc",
            "V_BIAS_D (vb_mid 0)             vsource dc=v_dc type=dc",
            "V_BIAS_A (vbias_shunt vb_mid)   vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_car   vout cap0 vgnd0 n1_0) larsh_cell",
            "X1 (vdd_rail 0 0        bl_net wl_net vbias_shunt vout cap1 vgnd1 n1_1) larsh_cell",
            "X2 (vdd_rail 0 0        bl_net wl_net vbias_shunt vout cap2 vgnd2 n1_2) larsh_cell",
            "X3 (vdd_rail 0 0        bl_net wl_net vbias_shunt vout cap3 vgnd3 n1_3) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0 \\",
            "   cap1=0 vgnd1=0 n1_1=0 X1.net2=0 X1.net9=0 X1.net10=0 X1.net15=0 \\",
            "   cap2=0 vgnd2=0 n1_2=0 X2.net2=0 X2.net9=0 X2.net10=0 X2.net15=0 \\",
            "   cap3=0 vgnd3=0 n1_3=0 X3.net2=0 X3.net9=0 X3.net10=0 X3.net15=0",
            "save vout vdd_rail vbias_shunt cap0 V_VDD_DC:p",
        ])

    lines.extend([
        "",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 \\',
        "    iabstol=1e-12 temp=27 tnom=27 scalem=1.0 scale=1.0 gmin=1e-12 rforce=1 \\",
        "    maxnotes=5 maxwarns=5 digits=6 cols=80 pivrel=1e-3",
        "",
        f"sw_amp sweep param=amp_m values=[{ampsStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
        "",
    ])
    return "\n".join(lines), vDc, wDram


def runC1Shard(args):
    mech, vdd, fMGhz, ampList, workRoot, saveWfDir = args
    tag = f"{mech}_v{vdd:.2f}_fm{fMGhz:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scsText, vDc, wDram = buildC1Netlist(mech, vdd, fMGhz, ampList)
    rawPath, _ = runSpectreJob(shardDir, scsText)

    rows = []
    fMHz = fMGhz * 1e9
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        ampM = ampList[idx] if idx < len(ampList) else ampList[-1]
        tAll = sig["time"]
        vAll = sig["vout"]
        vddAll = sig["vdd_rail"]
        iAll = sig["V_VDD_DC:p"]
        capAll = sig["cap0"]

        tU, vU = resampleUniform(tAll, vAll, 4.0e-9, 14.0e-9, 2.0e-12)
        _, capU = resampleUniform(tAll, capAll, 4.0e-9, 14.0e-9, 2.0e-12)
        capHold = sum(capU) / len(capU)
        eFj, pUw = computePowerMetrics(tAll, vddAll, iAll, 4.0e-9, 14.0e-9)

        tRise, tPk, vPk, vVal, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.025)
        numSpk = len(tRise)

        amFit = fitHarmonicSeries(tPk, envPp, fMHz, nHarm=3) if len(tPk) >= 10 else {
            "dc": 0.0, "a1": 0.0, "r2_fund": 0.0, "thd_db": 0.0, "nrmse_pct": 100.0,
        }
        fmFit = fitHarmonicSeries(tFr, fInst, fMHz, nHarm=3) if len(tFr) >= 10 else {
            "dc": 0.0, "a1": 0.0, "r2_fund": 0.0,
        }

        fCar = fmFit["dc"]
        envDc = amFit["dc"]
        mAm = (amFit["a1"] / envDc) if envDc > 1e-6 else 0.0
        parFmPct = (fmFit["a1"] / fCar * 100.0) if fCar > 1e-6 else 0.0

        fcHz = fCar * 1e9
        sCar = dftMagAtFreq(vU, 2.0e-12, fcHz) if fcHz > 1e8 else 0.0
        sLsb = dftMagAtFreq(vU, 2.0e-12, fcHz - fMHz) if (fcHz - fMHz) > 1e8 else 0.0
        sUsb = dftMagAtFreq(vU, 2.0e-12, fcHz + fMHz) if fcHz > 1e8 else 0.0
        sbAvg = 0.5 * (sLsb + sUsb)
        sbDbc = 20.0 * math.log10(max(sbAvg, 1e-12) / max(sCar, 1e-12)) if sCar > 1e-6 else -120.0

        rows.append({
            "sample_id": f"{tag}_a{idx:02d}",
            "mech": mech,
            "vdd_V": vdd,
            "v_dc_V": vDc,
            "w_dram_V": wDram,
            "f_m_GHz": fMGhz,
            "amp_m_V": ampM,
            "spike_count": numSpk,
            "f_carrier_GHz": round(fCar, 5),
            "env_dc_V": round(envDc, 5),
            "env_min_V": round(min(envPp), 5) if envPp else 0.0,
            "env_max_V": round(max(envPp), 5) if envPp else 0.0,
            "v_pk_dc_V": round(sum(vPk) / len(vPk), 5) if vPk else 0.0,
            "v_val_dc_V": round(sum(vVal) / len(vVal), 5) if vVal else 0.0,
            "am_amp_V": round(amFit["a1"], 5),
            "m_am_index": round(mAm, 5),
            "am_r2": round(amFit["r2_fund"], 5),
            "am_thd_db": round(amFit["thd_db"], 3),
            "am_nrmse_pct": round(amFit["nrmse_pct"], 3),
            "parasitic_fm_GHz": round(fmFit["a1"], 5),
            "parasitic_fm_pct": round(parFmPct, 4),
            "fm_r2": round(fmFit["r2_fund"], 5),
            "spec_carrier_V": round(sCar, 5),
            "spec_lsb_V": round(sLsb, 5),
            "spec_usb_V": round(sUsb, 5),
            "sideband_ratio_dBc": round(sbDbc, 3),
            "e_win_fJ": round(eFj, 4),
            "p_avg_uW": round(pUw, 4),
            "cap_hold_V": round(capHold, 5),
        })

        if saveWfDir and abs(vdd - 0.90) < 1e-3 and abs(fMGhz - 1.0) < 1e-3 and idx == len(ampList) - 2:
            modKey = "vdd_rail" if mech == "C1c_vdd" else (
                "stim_net" if mech == "C1a_stim_knee" else (
                    "vbias_net" if mech == "C1b_vbias" else "vbias_shunt"
                )
            )
            _, modU = resampleUniform(tAll, sig[modKey], 4.0e-9, 8.0e-9, 2.0e-12)
            tW, vW = resampleUniform(tAll, vAll, 4.0e-9, 8.0e-9, 2.0e-12)
            aTag = f"{ampM:.2f}".replace(".", "p")
            saveTraceCsv(
                os.path.join(saveWfDir, f"wf_{mech}_v0p90_fm1G_a{aTag}.csv"),
                {"time_s": tW, "vout_V": vW, "vmod_V": modU},
            )

    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


# Campaign 2: frequency modulation (C2_FM)

c2Fields = [
    "sample_id", "port", "vdd_V", "v_dc_V", "v_other_V", "f_m_GHz", "amp_m_V",
    "spike_count", "f_carrier_GHz", "f_min_GHz", "f_max_GHz", "delta_f_GHz",
    "k_vco_GHz_per_V", "beta_fm", "fm_r2", "fm_thd_db", "fm_nrmse_pct",
    "env_dc_V", "parasitic_am_V", "parasitic_am_pct",
    "e_win_fJ", "p_avg_uW", "cap_hold_V",
]


def buildC2Netlist(port: str, vdd: float, vDc: float, fMGhz: float, ampList: list[float]):
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    vOther = round(vdd, 4)
    ampsStr = " ".join(f"{a:.4f}" for a in ampList)

    lines = [
        f"// Wave 1 C2 FM | port={port} VDD={vdd:.3f}V v_dc={vDc:.3f}V f_m={fMGhz:.3f}GHz",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        "",
        pdkInclude,
        "",
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters v_dc={vDc:.4f}",
        f"parameters v_other={vOther:.4f}",
        f"parameters f_m={fMGhz:.6f}G",
        f"parameters amp_m={ampList[0]:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        "",
        subcktDef,
        "V_VDD_DC (vdd_rail 0) vsource dc=vdd_val type=dc",
        "V_BIAS   (vbias_net 0) vsource dc=vbias_nom type=dc",
    ]

    if port == "C2a_stim":
        lines.extend([
            "V_WL     (wl_net 0)         vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
            "V_BL     (bl_net 0)         vsource dc=v_other type=dc",
            "V_STIM_D (stim_mid 0)       vsource type=pulse val0=0 val1=v_dc delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_STIM_A (stim_net stim_mid) vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail stim_net cap0 V_VDD_DC:p",
        ])
    elif port == "C2b_bl_transparent":
        # Transparent bitline modulation through M11 pass gate (wl = 1.25 V)
        lines.extend([
            "V_WL     (wl_net 0)      vsource dc=vwl_val type=dc",
            "V_BL_D   (bl_mid 0)      vsource dc=v_dc type=dc",
            "V_BL_A   (bl_net bl_mid) vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "V_STIM   (stim_net 0)    vsource type=pulse val0=0 val1=v_other delay=2.5n rise=10p fall=10p width=20n period=100n",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail bl_net cap0 V_VDD_DC:p",
        ])
    elif port == "C2c_cap_direct":
        # Direct M12 gate reference isolating ring FM bandwidth from M11 + C0 RC filter
        lines.extend([
            "V_WL     (wl_net 0)         vsource dc=0 type=dc",
            "V_BL     (bl_net 0)         vsource dc=0 type=dc",
            "V_CAP_D  (cap_mid 0)        vsource dc=v_dc type=dc",
            "V_CAP_A  (cap0 cap_mid)     vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
            "V_STIM   (stim_net 0)       vsource type=pulse val0=0 val1=v_other delay=2.5n rise=10p fall=10p width=20n period=100n",
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout vdd_rail cap0 V_VDD_DC:p",
        ])
    else:
        raise ValueError(f"Unknown C2 port: {port}")

    lines.extend([
        "",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 \\',
        "    iabstol=1e-12 temp=27 tnom=27 scalem=1.0 scale=1.0 gmin=1e-12 rforce=1 \\",
        "    maxnotes=5 maxwarns=5 digits=6 cols=80 pivrel=1e-3",
        "",
        f"sw_amp sweep param=amp_m values=[{ampsStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
        "",
    ])
    return "\n".join(lines), vOther


def runC2Shard(args):
    port, vdd, vDc, fMGhz, ampList, workRoot, saveWfDir = args
    tag = f"{port}_v{vdd:.2f}_dc{vDc:.2f}_fm{fMGhz:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scsText, vOther = buildC2Netlist(port, vdd, vDc, fMGhz, ampList)
    rawPath, _ = runSpectreJob(shardDir, scsText)

    rows = []
    fMHz = fMGhz * 1e9
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        ampM = ampList[idx] if idx < len(ampList) else ampList[-1]
        tAll = sig["time"]
        vAll = sig["vout"]
        vddAll = sig["vdd_rail"]
        iAll = sig["V_VDD_DC:p"]
        capAll = sig["cap0"]

        tU, vU = resampleUniform(tAll, vAll, 4.0e-9, 14.0e-9, 2.0e-12)
        _, capU = resampleUniform(tAll, capAll, 4.0e-9, 14.0e-9, 2.0e-12)
        capHold = sum(capU) / len(capU)
        eFj, pUw = computePowerMetrics(tAll, vddAll, iAll, 4.0e-9, 14.0e-9)

        tRise, tPk, _, _, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.03)
        numSpk = len(tRise)

        fmFit = fitHarmonicSeries(tFr, fInst, fMHz, nHarm=3) if len(tFr) >= 10 else {
            "dc": 0.0, "a1": 0.0, "r2_fund": 0.0, "thd_db": 0.0, "nrmse_pct": 100.0,
        }
        amFit = fitHarmonicSeries(tPk, envPp, fMHz, nHarm=3) if len(tPk) >= 10 else {
            "dc": 0.0, "a1": 0.0,
        }

        fCar = fmFit["dc"]
        df = fmFit["a1"]
        kVco = (df / ampM) if ampM > 1e-6 else 0.0
        betaFm = (df / fMGhz) if fMGhz > 1e-6 else 0.0
        parAmPct = (amFit["a1"] / amFit["dc"] * 100.0) if amFit["dc"] > 1e-6 else 0.0

        rows.append({
            "sample_id": f"{tag}_a{idx:02d}",
            "port": port,
            "vdd_V": vdd,
            "v_dc_V": vDc,
            "v_other_V": vOther,
            "f_m_GHz": fMGhz,
            "amp_m_V": ampM,
            "spike_count": numSpk,
            "f_carrier_GHz": round(fCar, 5),
            "f_min_GHz": round(min(fInst), 5) if fInst else 0.0,
            "f_max_GHz": round(max(fInst), 5) if fInst else 0.0,
            "delta_f_GHz": round(df, 5),
            "k_vco_GHz_per_V": round(kVco, 4),
            "beta_fm": round(betaFm, 4),
            "fm_r2": round(fmFit["r2_fund"], 5),
            "fm_thd_db": round(fmFit["thd_db"], 3),
            "fm_nrmse_pct": round(fmFit["nrmse_pct"], 3),
            "env_dc_V": round(amFit["dc"], 5),
            "parasitic_am_V": round(amFit["a1"], 5),
            "parasitic_am_pct": round(parAmPct, 4),
            "e_win_fJ": round(eFj, 4),
            "p_avg_uW": round(pUw, 4),
            "cap_hold_V": round(capHold, 5),
        })

        if (
            saveWfDir
            and abs(vdd - 0.90) < 1e-3
            and abs(vDc - 0.65) < 0.03
            and abs(fMGhz - 1.0) < 1e-3
            and abs(ampM - 0.10) < 1e-3
        ):
            modKey = "stim_net" if port == "C2a_stim" else ("bl_net" if port == "C2b_bl_transparent" else "cap0")
            tW, vW = resampleUniform(tAll, vAll, 4.0e-9, 8.0e-9, 2.0e-12)
            _, modW = resampleUniform(tAll, sig[modKey], 4.0e-9, 8.0e-9, 2.0e-12)
            _, capW = resampleUniform(tAll, capAll, 4.0e-9, 8.0e-9, 2.0e-12)
            saveTraceCsv(
                os.path.join(saveWfDir, f"wf_{port}_v0p90_dc0p65_fm1G.csv"),
                {"time_s": tW, "vout_V": vW, "vmod_V": modW, "cap_V": capW},
            )

    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC2StepResponse(workRoot: str, saveWfDir: str):
    """Run 10 ps FM step response on stim and transparent BL at VDD = 0.90 V (0.55 -> 0.85 V)."""
    out = {}
    for port in ("C2a_stim", "C2b_bl_transparent"):
        shardDir = os.path.join(workRoot, f"step_{port}")
        lines = [
            f"// C2d FM Step Response | {port}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            "V_VDD_DC (vdd_rail 0) vsource dc=0.90 type=dc",
            "V_BIAS   (vbias_net 0) vsource dc=0.50 type=dc",
        ]
        if port == "C2a_stim":
            lines.extend([
                "V_WL   (wl_net 0)   vsource type=pulse val0=0 val1=1.25 delay=0.5n rise=10p fall=10p width=1.5n period=100n",
                "V_BL   (bl_net 0)   vsource dc=0.90 type=dc",
                "V_STIM (stim_net 0) vsource type=pwl wave=[0 0 2.5n 0 2.51n 0.55 5.0n 0.55 5.01n 0.85 7.5n 0.85 7.51n 0.55 10n 0.55]",
            ])
        else:
            lines.extend([
                "V_WL   (wl_net 0)   vsource dc=1.25 type=dc",
                "V_BL   (bl_net 0)   vsource type=pwl wave=[0 0.55 5.0n 0.55 5.01n 0.85 7.5n 0.85 7.51n 0.55 10n 0.55]",
                "V_STIM (stim_net 0) vsource type=pulse val0=0 val1=0.90 delay=2.5n rise=10p fall=10p width=20n period=100n",
            ])
        lines.extend([
            "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save vout stim_net bl_net cap0",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=10n skipdc=yes maxstep=1p outputstart=4n strobeperiod=1p annotate=no maxiters=5",
        ])
        rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
        for sig in iterNutasciiBlocks(rawPath):
            tU, vU = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 9.5e-9, 1.0e-12)
            modKey = "stim_net" if port == "C2a_stim" else "bl_net"
            _, mU = resampleUniform(sig["time"], sig[modKey], 4.0e-9, 9.5e-9, 1.0e-12)
            _, cU = resampleUniform(sig["time"], sig["cap0"], 4.0e-9, 9.5e-9, 1.0e-12)
            saveTraceCsv(
                os.path.join(saveWfDir, f"wf_step_{port}.csv"),
                {"time_s": tU, "vout_V": vU, "vmod_V": mU, "cap_V": cU},
            )
            _, _, _, _, _, (tf, fi) = extractCycles(tU, vU, minSwing=0.04)
            fLo = [f for t, f in zip(tf, fi) if 4.2e-9 <= t <= 4.95e-9]
            fHi = [f for t, f in zip(tf, fi) if 5.5e-9 <= t <= 7.45e-9]
            out[port] = {
                "f_lo_GHz": round(sum(fLo) / len(fLo), 4) if fLo else 0.0,
                "f_hi_GHz": round(sum(fHi) / len(fHi), 4) if fHi else 0.0,
            }
        shutil.rmtree(shardDir, ignore_errors=True)
    return out


# Campaign 3: phase modulation, PRC, Arnold tongues, and 2:1 SHIL (C3_PM_PRC)

c3PrcFields = [
    "sample_id", "vdd_V", "w_dram_V", "port", "width_ps", "dv_V", "phi_frac",
    "t0_period_ps", "f0_GHz", "delta_t_ps", "delta_phi_rad", "delta_phi_deg",
]

c3LockFields = [
    "sample_id", "lock_mode", "inj_port", "vdd_V", "w_dram_V", "amp_inj_V",
    "f0_free_GHz", "f_inj_GHz", "f_inj_ratio", "f_out_GHz",
    "lock_err_pct", "is_locked", "plv", "phase_mean_rad", "phase_mean_deg",
    "v_swing_V", "p_avg_uW",
]

c3BistabFields = [
    "sample_id", "inj_port", "vdd_V", "w_dram_V", "amp_inj_V", "f_inj_GHz",
    "f_a_GHz", "f_b_GHz", "plv_a", "plv_b", "phi_a_deg", "phi_b_deg",
    "delta_phi_ab_deg", "is_bistable_pi",
]


def measureFreeRunningRef(vdd: float, wDram: float, workRoot: str):
    """Measure free-running period t0 (s), frequency f0 (GHz), and rising edge near 4.0 ns."""
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"ref_v{vdd:.2f}_w{wDram:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scs = "\n".join([
        f"// Free-running phase ref | VDD={vdd:.3f}V w={wDram:.3f}V",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        f"V_VDD  (vdd_rail 0)  vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias_net 0) vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl_net 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL   (bl_net 0)    vsource dc={wDram:.4f} type=dc",
        f"V_STIM (stim_net 0)  vsource type=pulse val0=0 val1={vdd:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=7n skipdc=yes maxstep=1p outputstart=3.8n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    tEdge0 = 4.0e-9
    period0 = 20.0e-12
    for sig in iterNutasciiBlocks(rawPath):
        tU, vU = resampleUniform(sig["time"], sig["vout"], 3.9e-9, 6.8e-9, 1.0e-12)
        tRise, _, _, _, _, _ = extractCycles(tU, vU, minSwing=0.04)
        if len(tRise) >= 10:
            edgesAfter = [tr for tr in tRise if tr >= 4.0e-9]
            if len(edgesAfter) >= 6:
                tEdge0 = edgesAfter[0]
                diffs = [edgesAfter[k + 1] - edgesAfter[k] for k in range(len(edgesAfter) - 1)]
                period0 = sum(diffs) / len(diffs)
    shutil.rmtree(shardDir, ignore_errors=True)
    return period0, 1.0 / (period0 * 1e9), tEdge0


def runC3aPrcShard(args):
    """Run matched (X_REF, X_TEST) pair sweeping 32 perturbation phases in [0, 1)."""
    vdd, wDram, port, widthPs, dv, period0, tEdge0, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    f0Ghz = 1.0 / (period0 * 1e9)
    tag = (
        f"prc_{port}_v{vdd:.2f}_w{wDram:.2f}_wp{widthPs:.0f}_dv{dv:+.2f}"
        .replace(".", "p")
        .replace("+", "pos")
        .replace("-", "neg")
    )
    shardDir = os.path.join(workRoot, tag)

    numPhi = 32
    phiVals = [k / float(numPhi) for k in range(numPhi)]
    phiStr = " ".join(f"{p:.6f}" for p in phiVals)

    lines = [
        f"// Wave 1 C3a Exact PRC | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        "",
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters w_val={wDram:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        f"parameters t_edge0={tEdge0:.9e}",
        f"parameters T0_val={period0:.9e}",
        "parameters phi_frac=0.0",
        "parameters t_kick=t_edge0+phi_frac*T0_val",
        f"parameters w_pulse={widthPs:.3f}p",
        f"parameters dv_val={dv:.4f}",
        "",
        subcktDef,
        "V_VDD_R  (vdd_r 0)  vsource dc=vdd_val type=dc",
        "V_BIAS   (vbias 0)  vsource dc=vbias_nom type=dc",
        "V_WL     (wl 0)     vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL     (bl 0)     vsource dc=w_val type=dc",
        "V_STIM_R (stim_r 0) vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
        "X_REF  (vdd_r 0 stim_r bl wl vbias vout_ref cap_r vgnd_r n1_r) larsh_cell",
    ]

    if port == "stim":
        lines.extend([
            "V_KICK   (stim_t stim_r) vsource type=pulse val0=0 val1=dv_val delay=t_kick rise=2p fall=2p width=w_pulse period=100n",
            "X_TEST   (vdd_r 0 stim_t bl wl vbias vout_test cap_t vgnd_t n1_t) larsh_cell",
        ])
    elif port == "vdd":
        lines.extend([
            "V_KICK   (vdd_t vdd_r) vsource type=pulse val0=0 val1=dv_val delay=t_kick rise=2p fall=2p width=w_pulse period=100n",
            "X_TEST   (vdd_t 0 stim_r bl wl vbias vout_test cap_t vgnd_t n1_t) larsh_cell",
        ])
    elif port == "out_cap":
        lines.extend([
            "V_KICK   (vkick 0) vsource type=pulse val0=0 val1=dv_val delay=t_kick rise=2p fall=2p width=w_pulse period=100n",
            "C_INJ    (vkick vout_test) capacitor c=0.5f",
            "X_TEST   (vdd_r 0 stim_r bl wl vbias vout_test cap_t vgnd_t n1_t) larsh_cell",
        ])
    else:
        raise ValueError(f"Unknown PRC port: {port}")

    lines.extend([
        "ic vout_ref=0 cap_r=0 vgnd_r=0 n1_r=0 X_REF.net2=0 X_REF.net9=0 X_REF.net10=0 X_REF.net15=0 \\",
        "   vout_test=0 cap_t=0 vgnd_t=0 n1_t=0 X_TEST.net2=0 X_TEST.net9=0 X_TEST.net10=0 X_TEST.net15=0",
        "save vout_ref vout_test",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_phi sweep param=phi_frac values=[{phiStr}] {{",
        "    tran tran stop=8.0n skipdc=yes maxstep=1p outputstart=5.5n strobeperiod=1p annotate=no maxiters=5",
        "}",
    ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        phiFrac = phiVals[idx] if idx < len(phiVals) else 0.0
        tU, vr = resampleUniform(sig["time"], sig["vout_ref"], 5.8e-9, 7.8e-9, 1.0e-12)
        _, vt = resampleUniform(sig["time"], sig["vout_test"], 5.8e-9, 7.8e-9, 1.0e-12)
        er, _, _, _, _, _ = extractCycles(tU, vr, minSwing=0.04)
        et, _, _, _, _, _ = extractCycles(tU, vt, minSwing=0.04)

        # Negative dtErr means test fires earlier (positive phase advance)
        zSum = 0.0j
        cnt = 0
        if len(er) >= 5 and len(et) >= 5:
            tLoc = (er[-1] - er[0]) / (len(er) - 1)
            j = 0
            for tr in er:
                while j < len(et) - 1 and abs(et[j + 1] - tr) < abs(et[j] - tr):
                    j += 1
                dtErr = et[j] - tr
                dphi = wrapPi(-2.0 * math.pi * (dtErr / tLoc))
                zSum += cmath.exp(1j * dphi)
                cnt += 1
            dphiMean = cmath.phase(zSum / cnt) if cnt > 0 else 0.0
            dtPs = -dphiMean / (2.0 * math.pi) * tLoc * 1e12
        else:
            dphiMean = 0.0
            dtPs = 0.0

        rows.append({
            "sample_id": f"{tag}_p{idx:02d}",
            "vdd_V": vdd,
            "w_dram_V": wDram,
            "port": port,
            "width_ps": widthPs,
            "dv_V": dv,
            "phi_frac": round(phiFrac, 6),
            "t0_period_ps": round(period0 * 1e12, 4),
            "f0_GHz": round(f0Ghz, 4),
            "delta_t_ps": round(dtPs, 4),
            "delta_phi_rad": round(dphiMean, 5),
            "delta_phi_deg": round(math.degrees(dphiMean), 3),
        })

    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC3bArnoldShard(args):
    """Sweep injection ratio (1:1 or 2:1 SHIL) or eDRAM weight w inside 1:1 lock."""
    lockMode, injPort, vdd, wNom, ampInj, f0Free, sweepVals, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"{lockMode}_{injPort}_v{vdd:.2f}_w{wNom:.2f}_a{ampInj:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)

    isPmWeightSweep = lockMode == "pm_w_sweep"
    harmK = 2 if lockMode == "shil_2to1" else 1
    valsStr = " ".join(f"{v:.5f}" for v in sweepVals)

    lines = [
        f"// Wave 1 C3b {lockMode} | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        "",
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        f"parameters amp_inj={ampInj:.4f}",
        f"parameters f0_free={f0Free:.6f}G",
    ]
    if isPmWeightSweep:
        lines.extend([
            f"parameters w_val={sweepVals[0]:.4f}",
            f"parameters f_inj={f0Free:.6f}G",
        ])
    else:
        lines.extend([
            f"parameters w_val={wNom:.4f}",
            f"parameters f_ratio={sweepVals[0]:.5f}",
            "parameters f_inj=f0_free*f_ratio",
        ])

    lines.extend([
        "",
        subcktDef,
        "V_BIAS (vbias 0) vsource dc=vbias_nom type=dc",
        "V_WL   (wl 0)    vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)    vsource dc=w_val type=dc",
    ])

    if injPort == "stim":
        lines.extend([
            "V_VDD_DC (vdd_rail 0)        vsource dc=vdd_val type=dc",
            "V_STIM_D (stim_mid 0)        vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_STIM_A (stim_net stim_mid) vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.0n",
            "X0 (vdd_rail 0 stim_net bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        ])
    elif injPort == "vdd":
        lines.extend([
            "V_VDD_DC (vdd_mid 0)         vsource dc=vdd_val type=dc",
            "V_VDD_A  (vdd_rail vdd_mid)  vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.0n",
            "V_STIM   (stim_net 0)        vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            "X0 (vdd_rail 0 stim_net bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        ])
    else:
        raise ValueError(f"Unknown injPort: {injPort}")

    lines.extend([
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout vdd_rail V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
    ])
    swParam = "w_val" if isPmWeightSweep else "f_ratio"
    lines.extend([
        f"sw_main sweep param={swParam} values=[{valsStr}] {{",
        "    tran tran stop=12n skipdc=yes maxstep=1.5p outputstart=4n strobeperiod=1.5p annotate=no maxiters=5",
        "}",
    ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        val = sweepVals[idx] if idx < len(sweepVals) else sweepVals[-1]
        wCur = val if isPmWeightSweep else wNom
        fRatio = 1.0 if isPmWeightSweep else val
        fInjGhz = f0Free * fRatio
        fTargetGhz = fInjGhz / harmK

        tAll = sig["time"]
        vAll = sig["vout"]
        vddAll = sig["vdd_rail"]
        iAll = sig["V_VDD_DC:p"]
        _, pUw = computePowerMetrics(tAll, vddAll, iAll, 4.5e-9, 12.0e-9)

        tU, vU = resampleUniform(tAll, vAll, 4.5e-9, 12.0e-9, 1.5e-12)
        tRise, _, _, _, envPp, (_, fInst) = extractCycles(tU, vU, minSwing=0.04)

        fOut = (sum(fInst) / len(fInst)) if fInst else 0.0
        lockErrPct = abs(fOut - fTargetGhz) / max(fTargetGhz, 1e-6) * 100.0

        if len(tRise) >= 10:
            zSum = 0.0j
            for tr in tRise:
                phiK = 2.0 * math.pi * (fTargetGhz * 1e9) * (tr - 3.0e-9)
                zSum += cmath.exp(1j * phiK)
            zMean = zSum / len(tRise)
            plv = abs(zMean)
            phiMean = cmath.phase(zMean)
        else:
            plv = 0.0
            phiMean = 0.0

        isLocked = 1 if (lockErrPct < 0.25 and plv >= 0.90) else 0
        rows.append({
            "sample_id": f"{tag}_i{idx:02d}",
            "lock_mode": lockMode,
            "inj_port": injPort,
            "vdd_V": vdd,
            "w_dram_V": round(wCur, 4),
            "amp_inj_V": ampInj,
            "f0_free_GHz": round(f0Free, 4),
            "f_inj_GHz": round(fInjGhz, 4),
            "f_inj_ratio": round(fRatio, 5),
            "f_out_GHz": round(fOut, 4),
            "lock_err_pct": round(lockErrPct, 4),
            "is_locked": isLocked,
            "plv": round(plv, 5),
            "phase_mean_rad": round(phiMean, 5),
            "phase_mean_deg": round(math.degrees(phiMean), 3),
            "v_swing_V": round(sum(envPp) / len(envPp), 4) if envPp else 0.0,
            "p_avg_uW": round(pUw, 4),
        })

    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC3bShilBistability(args):
    """Test 0 / pi bistability under 2:1 SHIL using half-cycle staggered twin cells."""
    injPort, vdd, wDram, f0Free, ampList, workRoot, saveWfDir = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    period0 = 1.0 / (f0Free * 1e9)
    halfPeriod = 0.5 * period0
    fInjGhz = 2.0 * f0Free
    ampsStr = " ".join(f"{a:.4f}" for a in ampList)
    tag = f"bistab_{injPort}_v{vdd:.2f}_w{wDram:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)

    lines = [
        f"// Wave 1 C3b 2:1 SHIL Bistability (0 vs pi) | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        "",
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters w_val={wDram:.4f}",
        f"parameters f_inj={fInjGhz:.6f}G",
        f"parameters amp_inj={ampList[0]:.4f}",
        "",
        subcktDef,
        "V_BIAS (vbias 0) vsource dc=vbias_nom type=dc",
        f"V_WL   (wl 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)    vsource dc=w_val type=dc",
    ]
    if injPort == "vdd":
        lines.extend([
            "V_VDD_DC (vdd_mid 0)        vsource dc=vdd_val type=dc",
            "V_VDD_A  (vdd_rail vdd_mid) vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.5n",
            "V_STIM_A (stim_a 0)         vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_STIM_B (stim_b 0)         vsource type=pulse val0=0 val1=vdd_val delay={2.5e-9 + halfPeriod:.9e} rise=10p fall=10p width=20n period=100n",
            "X_A (vdd_rail 0 stim_a bl wl vbias vout_a cap_a vgnd_a n1_a) larsh_cell",
            "X_B (vdd_rail 0 stim_b bl wl vbias vout_b cap_b vgnd_b n1_b) larsh_cell",
        ])
    else:
        lines.extend([
            "V_VDD_DC (vdd_rail 0)       vsource dc=vdd_val type=dc",
            "V_ST_AD  (st_am 0)          vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_ST_BD  (st_bm 0)          vsource type=pulse val0=0 val1=vdd_val delay={2.5e-9 + halfPeriod:.9e} rise=10p fall=10p width=20n period=100n",
            "V_INJ_A  (stim_a st_am)     vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.5n",
            "V_INJ_B  (stim_b st_bm)     vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.5n",
            "X_A (vdd_rail 0 stim_a bl wl vbias vout_a cap_a vgnd_a n1_a) larsh_cell",
            "X_B (vdd_rail 0 stim_b bl wl vbias vout_b cap_b vgnd_b n1_b) larsh_cell",
        ])

    lines.extend([
        "ic vout_a=0 cap_a=0 vgnd_a=0 n1_a=0 X_A.net2=0 X_A.net9=0 X_A.net10=0 X_A.net15=0 \\",
        "   vout_b=0 cap_b=0 vgnd_b=0 n1_b=0 X_B.net2=0 X_B.net9=0 X_B.net10=0 X_B.net15=0",
        "save vout_a vout_b",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_a sweep param=amp_inj values=[{ampsStr}] {{",
        "    tran tran stop=12n skipdc=yes maxstep=1.5p outputstart=5n strobeperiod=1.5p annotate=no maxiters=5",
        "}",
    ])

    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        ampInj = ampList[idx] if idx < len(ampList) else ampList[-1]
        tU, va = resampleUniform(sig["time"], sig["vout_a"], 5.5e-9, 12.0e-9, 1.5e-12)
        _, vb = resampleUniform(sig["time"], sig["vout_b"], 5.5e-9, 12.0e-9, 1.5e-12)
        ea, _, _, _, _, (_, faList) = extractCycles(tU, va, minSwing=0.04)
        eb, _, _, _, _, (_, fbList) = extractCycles(tU, vb, minSwing=0.04)

        def shilPhase(edges):
            if len(edges) < 10:
                return 0.0, 0.0
            z = sum(cmath.exp(1j * 2.0 * math.pi * (f0Free * 1e9) * (tr - 3.5e-9)) for tr in edges) / len(edges)
            return abs(z), cmath.phase(z)

        plvA, phiA = shilPhase(ea)
        plvB, phiB = shilPhase(eb)
        dphiDeg = abs(math.degrees(wrapPi(phiB - phiA)))
        isBi = 1 if (plvA >= 0.90 and plvB >= 0.90 and abs(dphiDeg - 180.0) <= 10.0) else 0

        rows.append({
            "sample_id": f"{tag}_a{idx:02d}",
            "inj_port": injPort,
            "vdd_V": vdd,
            "w_dram_V": wDram,
            "amp_inj_V": ampInj,
            "f_inj_GHz": round(fInjGhz, 4),
            "f_a_GHz": round(sum(faList) / len(faList), 4) if faList else 0.0,
            "f_b_GHz": round(sum(fbList) / len(fbList), 4) if fbList else 0.0,
            "plv_a": round(plvA, 5),
            "plv_b": round(plvB, 5),
            "phi_a_deg": round(math.degrees(phiA), 3),
            "phi_b_deg": round(math.degrees(phiB), 3),
            "delta_phi_ab_deg": round(dphiDeg, 3),
            "is_bistable_pi": isBi,
        })

        if saveWfDir and abs(vdd - 0.90) < 1e-3 and idx == len(ampList) // 2:
            tw, vwa = resampleUniform(sig["time"], sig["vout_a"], 10.0e-9, 10.4e-9, 1.0e-12)
            _, vwb = resampleUniform(sig["time"], sig["vout_b"], 10.0e-9, 10.4e-9, 1.0e-12)
            aTag = f"{ampInj:.3f}".replace(".", "p")
            saveTraceCsv(
                os.path.join(saveWfDir, f"wf_shil_bistab_{injPort}_a{aTag}.csv"),
                {"time_s": tw, "vout_a_V": vwa, "vout_b_V": vwb},
            )

    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runC3cBpskSwitching(vdd: float, wNom: float, f0Free: float, workRoot: str, saveWfDir: str):
    """Capture weight-keyed 1:1 PM waveform and 2:1 SHIL 0 <-> pi spin-flip waveform."""
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    results = {}

    sd1 = os.path.join(workRoot, "c3c_pm_1to1")
    scs1 = "\n".join([
        "// C3c Weight-Keyed Pure PM inside 1:1 Lock",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        f"V_VDD  (vdd_rail 0) vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias 0)    vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl 0)       vsource dc={vWl:.4f} type=dc",
        "V_BL   (bl 0)       vsource type=pwl wave=[0 0.70 5.0n 0.70 5.02n 0.64 8.0n 0.64 8.02n 0.78 11.0n 0.78 11.02n 0.64 14n 0.64]",
        f"V_ST_D (st_m 0)     vsource type=pulse val0=0 val1={vdd:.4f} delay=2.0n rise=10p fall=10p width=20n period=100n",
        f"V_ST_A (stim st_m)  vsource type=sine sinedc=0 ampl=0.12 freq={f0Free:.6f}G delay=2.5n",
        "X0 (vdd_rail 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout cap0 stim",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1p outputstart=3.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    raw1, _ = runSpectreJob(sd1, scs1)
    for sig in iterNutasciiBlocks(raw1):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 3.5e-9, 14.0e-9, 1.0e-12)
        _, cu = resampleUniform(sig["time"], sig["cap0"], 3.5e-9, 14.0e-9, 1.0e-12)
        saveTraceCsv(
            os.path.join(saveWfDir, "wf_c3c_pm_1to1_weight_keyed.csv"),
            {"time_s": tu, "vout_V": vu, "cap_V": cu},
        )
        results["pm_1to1_f_inj_GHz"] = round(f0Free, 4)
    shutil.rmtree(sd1, ignore_errors=True)

    sd2 = os.path.join(workRoot, "c3c_shil_bpsk")
    scs2 = "\n".join([
        "// C3c 2:1 SHIL BPSK 0 <-> pi Spin Flip",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        f"V_VDD_D (vdd_m 0)      vsource dc={vdd:.4f} type=dc",
        f"V_VDD_A (vdd_r vdd_m)  vsource type=sine sinedc=0 ampl=0.06 freq={2.0 * f0Free:.6f}G delay=2.5n",
        f"V_BIAS  (vbias 0)      vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL    (wl 0)         vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL    (bl 0)         vsource dc={wNom:.4f} type=dc",
        f"V_ST_D  (st_m 0)       vsource type=pulse val0=0 val1={vdd:.4f} delay=2.0n rise=10p fall=10p width=20n period=100n",
        "V_FLIP  (stim st_m)    vsource type=pwl wave=[0 0 6.998n 0 7.0n -0.45 7.015n -0.45 7.017n 0 10.998n 0 11.0n -0.45 11.015n -0.45 11.017n 0 14n 0]",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout stim vdd_r",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1p outputstart=3.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    raw2, _ = runSpectreJob(sd2, scs2)
    for sig in iterNutasciiBlocks(raw2):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 3.5e-9, 14.0e-9, 1.0e-12)
        _, su = resampleUniform(sig["time"], sig["stim"], 3.5e-9, 14.0e-9, 1.0e-12)
        saveTraceCsv(
            os.path.join(saveWfDir, "wf_c3c_shil_bpsk_flip.csv"),
            {"time_s": tu, "vout_V": vu, "stim_V": su},
        )
        results["shil_bpsk_f_inj_GHz"] = round(2.0 * f0Free, 4)
    shutil.rmtree(sd2, ignore_errors=True)
    return results


def writeCsv(path: str, fieldNames: list[str], rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldNames)
        writer.writeheader()
        writer.writerows(rows)


def runC1Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    mechs = ["C1a_stim_knee", "C1b_vbias", "C1c_vdd", "C1d_bus_shunt"]
    vdds = [0.60, 0.75, 0.90]
    fms = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]

    tasks = []
    for mech in mechs:
        for vdd in vdds:
            if mech == "C1a_stim_knee":
                amps = [0.015, 0.03, 0.05, 0.075, 0.10, 0.125]
            elif mech == "C1c_vdd":
                maxA = min(0.15, 0.95 - vdd)
                amps = [round(maxA * f, 4) for f in (0.15, 0.30, 0.50, 0.70, 0.85, 1.00)]
            else:
                amps = [0.025, 0.05, 0.10, 0.15, 0.20, 0.25]
            for fm in fms:
                tasks.append((mech, vdd, fm, amps, os.path.join(workRoot, "c1"), wfDir))

    print(f"C1 AM campaign: {len(tasks)} shards ({len(tasks) * 6} runs) on {workers} workers", flush=True)
    allRows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(runC1Shard, tk) for tk in tasks]
        for fut in as_completed(futs):
            allRows.extend(fut.result())
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"  [C1] {done}/{len(tasks)} shards ({len(allRows)} pts) | {time.time() - t0:.1f}s", flush=True)

    allRows.sort(key=lambda r: (r["mech"], r["vdd_V"], r["f_m_GHz"], r["amp_m_V"]))
    outCsv = os.path.join(outDir, "c1_am_dense.csv")
    writeCsv(outCsv, c1Fields, allRows)
    shutil.rmtree(os.path.join(workRoot, "c1"), ignore_errors=True)
    print(f"C1 done -> {outCsv} ({len(allRows)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC2Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    ports = ["C2a_stim", "C2b_bl_transparent", "C2c_cap_direct"]
    vdds = [0.60, 0.75, 0.90]
    fms = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]
    amps = [0.025, 0.05, 0.075, 0.10, 0.15]

    tasks = []
    for port in ports:
        for vdd in vdds:
            if vdd == 0.60:
                dcs = [0.48, 0.54, 0.60]
            elif vdd == 0.75:
                dcs = [0.52, 0.60, 0.68]
            else:
                dcs = [0.55, 0.65, 0.75]
            for vDc in dcs:
                for fm in fms:
                    tasks.append((port, vdd, vDc, fm, amps, os.path.join(workRoot, "c2"), wfDir))

    print(f"C2 FM campaign: {len(tasks)} shards ({len(tasks) * len(amps)} runs) on {workers} workers", flush=True)
    allRows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(runC2Shard, tk) for tk in tasks]
        for fut in as_completed(futs):
            allRows.extend(fut.result())
            done += 1
            if done % 24 == 0 or done == len(tasks):
                print(f"  [C2] {done}/{len(tasks)} shards ({len(allRows)} pts) | {time.time() - t0:.1f}s", flush=True)

    stepMeta = runC2StepResponse(os.path.join(workRoot, "c2"), wfDir)
    allRows.sort(key=lambda r: (r["port"], r["vdd_V"], r["v_dc_V"], r["f_m_GHz"], r["amp_m_V"]))
    outCsv = os.path.join(outDir, "c2_fm_dense.csv")
    writeCsv(outCsv, c2Fields, allRows)
    with open(os.path.join(outDir, "c2_step_meta.json"), "w", encoding="utf-8") as jf:
        json.dump(stepMeta, jf, indent=2)
    shutil.rmtree(os.path.join(workRoot, "c2"), ignore_errors=True)
    print(f"C2 done -> {outCsv} ({len(allRows)} rows in {time.time() - t0:.1f}s)\n", flush=True)


def runC3Campaign(outDir: str, workRoot: str, workers: int):
    t0 = time.time()
    wfDir = os.path.join(outDir, "waveforms")
    c3Tmp = os.path.join(workRoot, "c3")
    os.makedirs(c3Tmp, exist_ok=True)

    opPts = [
        (0.60, 0.55), (0.60, 0.60),
        (0.75, 0.60), (0.75, 0.75),
        (0.90, 0.55), (0.90, 0.70), (0.90, 0.90),
    ]
    print("C3 step 1: measuring free-running reference periods", flush=True)
    refs = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(opPts))) as ex:
        fmap = {ex.submit(measureFreeRunningRef, vd, wd, c3Tmp): (vd, wd) for vd, wd in opPts}
        for fut in as_completed(fmap):
            key = fmap[fut]
            period0, f0, te0 = fut.result()
            refs[key] = (period0, f0, te0)
            print(f"  Ref VDD={key[0]:.2f}V w={key[1]:.2f}V -> f0={f0:.4f} GHz (T0={period0 * 1e12:.3f} ps)", flush=True)

    prcTasks = []
    t09070, _, te9070 = refs[(0.90, 0.70)]
    for port in ("stim", "vdd", "out_cap"):
        for wp in (5.0, 15.0):
            for dv in (-0.25, -0.10, +0.10, +0.25):
                prcTasks.append((0.90, 0.70, port, wp, dv, t09070, te9070, c3Tmp))
    for key in ((0.60, 0.60), (0.75, 0.75), (0.90, 0.55), (0.90, 0.90)):
        t0K, _, teK = refs[key]
        for port in ("stim", "vdd"):
            for dv in (-0.15, +0.15):
                prcTasks.append((key[0], key[1], port, 10.0, dv, t0K, teK, c3Tmp))

    print(f"C3a PRC: {len(prcTasks)} shards ({len(prcTasks) * 32} runs) on {workers} workers", flush=True)
    prcRows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(runC3aPrcShard, tk) for tk in prcTasks]):
            prcRows.extend(fut.result())
    prcRows.sort(key=lambda r: (r["vdd_V"], r["w_dram_V"], r["port"], r["width_ps"], r["dv_V"], r["phi_frac"]))
    writeCsv(os.path.join(outDir, "c3a_prc_dense.csv"), c3PrcFields, prcRows)
    print(f"  [C3a] Saved {len(prcRows)} PRC points ({time.time() - t0:.1f}s)", flush=True)

    ratios1to1 = [round(0.86 + 0.014 * k, 5) for k in range(21)]
    ratios2to1 = [round(1.86 + 0.014 * k, 5) for k in range(21)]
    wPmVals = [round(0.56 + 0.0125 * k, 4) for k in range(25)]

    lockTasks = []
    _, f09070, _ = refs[(0.90, 0.70)]
    _, f06060, _ = refs[(0.60, 0.60)]
    for injPort in ("stim", "vdd"):
        amps1 = [0.02, 0.04, 0.07, 0.10, 0.15, 0.20] if injPort == "stim" else [0.01, 0.02, 0.04, 0.06, 0.09, 0.12]
        amps2 = [0.03, 0.06, 0.10, 0.15, 0.20, 0.25] if injPort == "stim" else [0.015, 0.03, 0.05, 0.08, 0.11, 0.14]
        for a in amps1:
            lockTasks.append(("lock_1to1", injPort, 0.90, 0.70, a, f09070, ratios1to1, c3Tmp))
            lockTasks.append(("lock_1to1", injPort, 0.60, 0.60, round(a * 0.7, 4), f06060, ratios1to1, c3Tmp))
        for a in amps2:
            lockTasks.append(("shil_2to1", injPort, 0.90, 0.70, a, f09070, ratios2to1, c3Tmp))
        for a in amps1[1:5]:
            lockTasks.append(("pm_w_sweep", injPort, 0.90, 0.70, a, f09070, wPmVals, c3Tmp))

    print(f"C3b Arnold tongues & PM: {len(lockTasks)} shards (~{sum(len(t[6]) for t in lockTasks)} runs)", flush=True)
    lockRows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(runC3bArnoldShard, tk) for tk in lockTasks]):
            lockRows.extend(fut.result())
    lockRows.sort(key=lambda r: (r["lock_mode"], r["inj_port"], r["vdd_V"], r["amp_inj_V"], r["f_inj_ratio"], r["w_dram_V"]))
    writeCsv(os.path.join(outDir, "c3b_arnold_and_pm_dense.csv"), c3LockFields, lockRows)
    print(f"  [C3b] Saved {len(lockRows)} Arnold/PM points ({time.time() - t0:.1f}s)", flush=True)

    bistabTasks = [
        ("vdd", 0.90, 0.70, f09070, [0.02, 0.04, 0.06, 0.08, 0.10, 0.12], c3Tmp, wfDir),
        ("stim", 0.90, 0.70, f09070, [0.04, 0.08, 0.12, 0.16, 0.20, 0.25], c3Tmp, wfDir),
        ("vdd", 0.60, 0.60, f06060, [0.015, 0.03, 0.045, 0.06, 0.08], c3Tmp, wfDir),
    ]
    bistabRows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(bistabTasks))) as ex:
        for fut in as_completed([ex.submit(runC3bShilBistability, tk) for tk in bistabTasks]):
            bistabRows.extend(fut.result())
    writeCsv(os.path.join(outDir, "c3b_shil_bistability.csv"), c3BistabFields, bistabRows)

    c3cMeta = runC3cBpskSwitching(0.90, 0.70, f09070, c3Tmp, wfDir)
    with open(os.path.join(outDir, "c3_meta.json"), "w", encoding="utf-8") as jf:
        json.dump(
            {
                "refs": {f"{k[0]:.2f}_{k[1]:.2f}": {"T0_ps": v[0] * 1e12, "f0_GHz": v[1]} for k, v in refs.items()},
                "c3c": c3cMeta,
            },
            jf,
            indent=2,
        )

    shutil.rmtree(c3Tmp, ignore_errors=True)
    print(f"C3 done ({len(prcRows)} PRC + {len(lockRows)} Arnold/PM + {len(bistabRows)} bistab in {time.time() - t0:.1f}s)\n", flush=True)


def runSanityMode(outDir: str, workRoot: str):
    """Run 6-case end-to-end validation of Wave 1 netlists and signal extractors."""
    del outDir
    t0 = time.time()
    sTmp = os.path.join(workRoot, "sanity")
    shutil.rmtree(sTmp, ignore_errors=True)
    os.makedirs(sTmp, exist_ok=True)
    print("Wave 1 sanity check (C1a, C1d, C2a, C2b, C3a ref, C3b 1:1 & 2:1)", flush=True)

    r1a = runC1Shard(("C1a_stim_knee", 0.90, 1.0, [0.05], sTmp, None))[0]
    print(f"  [C1a stim_knee] F={r1a['f_carrier_GHz']:.2f} GHz | m_AM={r1a['m_am_index']:.3f} (R2={r1a['am_r2']:.3f}) | parFM={r1a['parasitic_fm_pct']:.2f}%", flush=True)

    r1d = runC1Shard(("C1d_bus_shunt", 0.90, 1.0, [0.20], sTmp, None))[0]
    print(f"  [C1d bus_shunt] F={r1d['f_carrier_GHz']:.2f} GHz | m_AM={r1d['m_am_index']:.3f} (R2={r1d['am_r2']:.3f}) | parFM={r1d['parasitic_fm_pct']:.2f}% | env={r1d['env_min_V']:.3f}..{r1d['env_max_V']:.3f}V", flush=True)

    r2a = runC2Shard(("C2a_stim", 0.90, 0.65, 1.0, [0.10], sTmp, None))[0]
    print(f"  [C2a stim FM  ] F={r2a['f_carrier_GHz']:.2f} GHz | dF={r2a['delta_f_GHz']:.2f} GHz (R2={r2a['fm_r2']:.4f}) | parAM={r2a['parasitic_am_pct']:.2f}%", flush=True)

    r2b = runC2Shard(("C2b_bl_transparent", 0.90, 0.65, 1.0, [0.10], sTmp, None))[0]
    print(f"  [C2b BL trans ] F={r2b['f_carrier_GHz']:.2f} GHz | dF={r2b['delta_f_GHz']:.2f} GHz (R2={r2b['fm_r2']:.4f}) | parAM={r2b['parasitic_am_pct']:.2f}%", flush=True)

    period0, f0, _ = measureFreeRunningRef(0.90, 0.70, sTmp)
    print(f"  [C3  free ref ] VDD=0.90V w=0.70V -> f0={f0:.4f} GHz (T0={period0 * 1e12:.3f} ps)", flush=True)

    r31 = runC3bArnoldShard(("lock_1to1", "stim", 0.90, 0.70, 0.10, f0, [1.00], sTmp))[0]
    print(f"  [C3b 1:1 lock ] f_inj={r31['f_inj_GHz']:.2f} -> f_out={r31['f_out_GHz']:.2f} GHz | PLV={r31['plv']:.4f} | locked={r31['is_locked']}", flush=True)

    r3Bi = runC3bShilBistability(("vdd", 0.90, 0.70, f0, [0.06], sTmp, None))[0]
    print(f"  [C3b 2:1 SHIL ] f_a={r3Bi['f_a_GHz']:.2f} f_b={r3Bi['f_b_GHz']:.2f} GHz | PLV=({r3Bi['plv_a']:.3f},{r3Bi['plv_b']:.3f}) | dphi={r3Bi['delta_phi_ab_deg']:.1f} deg | bistable={r3Bi['is_bistable_pi']}", flush=True)

    shutil.rmtree(sTmp, ignore_errors=True)
    print(f"Sanity passed in {time.time() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Wave 1 Spectre Worker (C1 AM, C2 FM, C3 PM/PRC)")
    parser.add_argument("--mode", choices=["sanity", "c1", "c2", "c3", "all"], required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--outDir", "--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    parser.add_argument("--workRoot", "--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_work"))
    args = parser.parse_args()

    os.makedirs(args.outDir, exist_ok=True)
    os.makedirs(args.workRoot, exist_ok=True)

    if args.mode == "sanity":
        runSanityMode(args.outDir, args.workRoot)
    elif args.mode == "c1":
        runC1Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c2":
        runC2Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "c3":
        runC3Campaign(args.outDir, args.workRoot, args.workers)
    elif args.mode == "all":
        runC1Campaign(args.outDir, args.workRoot, args.workers)
        runC2Campaign(args.outDir, args.workRoot, args.workers)
        runC3Campaign(args.outDir, args.workRoot, args.workers)


if __name__ == "__main__":
    main()
