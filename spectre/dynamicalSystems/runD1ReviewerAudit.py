#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Spectre robustness audit: E_M6 gap-fill, shooting PSS/PPV, PVT + MC, load/PEX, and transient noise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

pdkModelPath = os.environ.get(
    "TSMC_N16_PDK_MODEL",
    os.environ.get(
        "TSMC_N16_PDK_INCLUDE",
        "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
    ),
)

coreNetlist = """
M0  (net2  net1  vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M3  (net9  net2  vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M4  (net1  net9  vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M1  (net2  net1  net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M2  (net9  net2  net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M5  (net1  net9  net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M6  (net26 net9  vdd!  vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M7  (net26 net1  net15 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M8  (net15 net15 0     0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M9  (net15 net39 0     0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M10 (net8  net43 net10 0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M12 (net10 net4  0     0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M11 (net4  net7  net5  0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
C0  (net4  0) capacitor c=10f
"""


def runSpectreDir(scsText, runDir, stem, fmt="nutascii"):
    os.makedirs(runDir, exist_ok=True)
    scsPath = os.path.join(runDir, f"{stem}.scs")
    logPath = os.path.join(runDir, f"{stem}.log")
    rawPath = os.path.join(runDir, f"{stem}.raw")
    if os.path.exists(rawPath):
        if os.path.isdir(rawPath):
            shutil.rmtree(rawPath)
        else:
            os.remove(rawPath)
    with open(scsPath, "w", encoding="utf-8") as f:
        f.write(scsText)
    proc = subprocess.run(
        ["spectre", "-format", fmt, scsPath, "=log", logPath],
        cwd=runDir,
        capture_output=True,
        text=True,
    )
    return proc.returncode, rawPath, logPath


def parsePzPsf(path):
    if not os.path.exists(path):
        return math.nan, math.nan, math.nan
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    poles = []
    for name, r, im, q in re.findall(
        r'"(Pole_\d+)" "PoleAndQ" \(\s*\(([0-9eE.+-]+) ([0-9eE.+-]+)\)\s*([0-9eE.+-]+)',
        txt,
    ):
        poles.append((name, float(r), float(im), float(q)))
    if not poles:
        return math.nan, math.nan, math.nan
    cPos = [p for p in poles if p[2] > 1.0]
    dom = max(cPos, key=lambda p: p[1]) if cPos else max(poles, key=lambda p: p[1])
    return dom[1], (dom[2] if cPos else 0.0), (dom[3] if cPos else 0.5)


def parsePsfasciiWave(path):
    """Parse PSFASCII time-domain wave (td.pss, td_ppv.pss, or tran)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    data = {}
    inVal = False
    for ln in lines:
        s = ln.strip()
        if s == "VALUE":
            inVal = True
            continue
        if s == "END":
            break
        if not inVal or not s:
            continue
        m = re.match(r'^"([^"]+)"\s+([0-9eE.+-]+)', s)
        if m:
            k, v = m.group(1), float(m.group(2))
            if k not in data:
                data[k] = []
            data[k].append(v)
    return data


def parseNutasciiLast(rawPath):
    if not os.path.exists(rawPath):
        return {}
    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    blks = txt.split("Plotname:")[1:]
    if not blks:
        return {}
    blk = blks[-1]
    varNames, inVars, inData, cols, buf = [], False, False, [], []
    for ln in blk.splitlines():
        s = ln.strip()
        if not s:
            continue
        if not inData:
            if s.startswith("Variables:"):
                inVars = True
                parts = s.split("Variables:", 1)[1].strip().split()
                if len(parts) >= 2:
                    varNames.append(parts[1])
            elif s.startswith("Values:"):
                inVars, inData = False, True
                cols = [[] for _ in varNames]
            elif inVars:
                parts = s.split()
                if len(parts) >= 2:
                    varNames.append(parts[1])
        else:
            if s.startswith("Title:") or s.startswith("Date:"):
                continue
            toks = s.split()
            if not buf:
                toks = toks[1:]
            buf.extend(float(x) for x in toks)
            if len(buf) >= len(varNames):
                for j in range(len(varNames)):
                    cols[j].append(buf[j])
                buf = buf[len(varNames):]
    return {n: cols[j] for j, n in enumerate(varNames)}


def analyzeCycle(t, v1, v9, vOut, fracTail=0.45):
    n = len(t)
    if n < 10:
        return (math.nan,) * 9
    i0 = int(n * (1.0 - fracTail))
    tTail, a1, a9, aOut = t[i0:], v1[i0:], v9[i0:], vOut[i0:]
    v1Min, v1Max = min(a1), max(a1)
    v9Min, v9Max = min(a9), max(a9)
    voMin, voMax = min(aOut), max(aOut)
    v1Pp = v1Max - v1Min
    if v1Pp < 1e-4:
        return v1Min, v1Max, v9Min, v9Max, voMin, voMax, 0.0, math.nan, math.nan
    mid = 0.5 * (v1Min + v1Max)
    crossings = []
    for k in range(1, len(a1)):
        if a1[k - 1] < mid <= a1[k]:
            fr = (mid - a1[k - 1]) / (a1[k] - a1[k - 1])
            crossings.append((k - 1, tTail[k - 1] + fr * (tTail[k] - tTail[k - 1])))
    if len(crossings) < 2:
        return v1Min, v1Max, v9Min, v9Max, voMin, voMax, 0.0, math.nan, math.nan
    tStart, tEnd = crossings[-2][1], crossings[-1][1]
    period = tEnd - tStart
    freq = 1.0 / period if period > 0 else 0.0
    numPhase = 128
    idxLo = max(0, crossings[-2][0] - 1)
    idxHi = min(len(tTail) - 1, crossings[-1][0] + 2)
    tSeg, vSeg = tTail[idxLo : idxHi + 1], a1[idxLo : idxHi + 1]
    if len(tSeg) < 4:
        return v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, math.nan, math.nan
    samples, j = [], 0
    for m in range(numPhase):
        tq = tStart + (m / float(numPhase)) * period
        while j < len(tSeg) - 2 and tSeg[j + 1] < tq:
            j += 1
        dtJ = tSeg[j + 1] - tSeg[j]
        w = (tq - tSeg[j]) / dtJ if dtJ > 0 else 0.0
        samples.append(vSeg[j] + w * (vSeg[j + 1] - vSeg[j]))
    amps = []
    for kHarm in range(1, 10):
        sRe = sum(samples[m] * math.cos(-2.0 * math.pi * kHarm * m / numPhase) for m in range(numPhase))
        sIm = sum(samples[m] * math.sin(-2.0 * math.pi * kHarm * m / numPhase) for m in range(numPhase))
        amps.append(math.hypot(sRe, sIm))
    thd = 100.0 * math.sqrt(sum(a * a for a in amps[1:])) / amps[0] if amps[0] > 1e-12 else math.nan
    dtUnif = period / float(numPhase)
    maxDv = max(abs(samples[(m + 1) % numPhase] - samples[(m - 1) % numPhase]) / (2.0 * dtUnif) for m in range(numPhase))
    scr = maxDv / (math.pi * freq * v1Pp) if (freq > 0 and v1Pp > 1e-9) else math.nan
    return v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, thd, scr


def analyzePssSinglePeriod(t, v1, v9, vOut, fundHz):
    if len(t) < 8:
        return (math.nan,) * 9
    v1Min, v1Max = min(v1), max(v1)
    v9Min, v9Max = min(v9), max(v9)
    voMin, voMax = min(vOut), max(vOut)
    v1Pp = v1Max - v1Min
    period = 1.0 / fundHz
    t0 = t[0]
    numPhase = 128
    samples, j = [], 0
    for m in range(numPhase):
        tq = t0 + (m / float(numPhase)) * period
        while j < len(t) - 2 and t[j + 1] < tq:
            j += 1
        dtJ = t[j + 1] - t[j]
        w = (tq - t[j]) / dtJ if dtJ > 0 else 0.0
        samples.append(v1[j] + w * (v1[j + 1] - v1[j]))
    amps = []
    for kHarm in range(1, 10):
        sRe = sum(samples[m] * math.cos(-2.0 * math.pi * kHarm * m / numPhase) for m in range(numPhase))
        sIm = sum(samples[m] * math.sin(-2.0 * math.pi * kHarm * m / numPhase) for m in range(numPhase))
        amps.append(math.hypot(sRe, sIm))
    thd = 100.0 * math.sqrt(sum(a * a for a in amps[1:])) / amps[0] if amps[0] > 1e-12 else math.nan
    dtUnif = period / float(numPhase)
    maxDv = max(abs(samples[(m + 1) % numPhase] - samples[(m - 1) % numPhase]) / (2.0 * dtUnif) for m in range(numPhase))
    scr = maxDv / (math.pi * fundHz * v1Pp) if (fundHz > 0 and v1Pp > 1e-9) else math.nan
    return v1Min, v1Max, v9Min, v9Max, voMin, voMax, fundHz, thd, scr


def writeDictCsv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


# A1: Unified static-weight E_M6 and f = 1 GHz gap-fill

def workerA1(task):
    idx, region, vdd, vs, workDir = task
    vb = vdd * 5.0 / 9.0
    if vdd <= 0.088:
        tStop, maxStep = "45u", "40n"
    elif vdd <= 0.125:
        tStop, maxStep = "15u", "15n"
    elif vdd <= 0.56:
        tStop, maxStep = "18n", "25p"
    else:
        tStop, maxStep = "8n", "10p"
    runDir = os.path.join(workDir, f"a1_{idx:04d}")
    scs = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP
{coreNetlist}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vb:.5f} type=dc
V2 (net43 0) vsource dc={vs:.5f} type=dc
V1 (net5  0) vsource dc={vdd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1={0.75 * vdd:.5f} net2={0.25 * vdd:.5f} net9={0.50 * vdd:.5f}
tr_op tran stop={tStop} maxstep={maxStep} errpreset=moderate
save net1 net9 net26
"""
    rc, rawPath, _ = runSpectreDir(scs, runDir, "tr", fmt="nutascii")
    data = parseNutasciiLast(rawPath) if rc == 0 else {}
    res = analyzeCycle(data.get("time", []), data.get("net1", []), data.get("net9", []), data.get("net26", []))
    shutil.rmtree(runDir, ignore_errors=True)
    v1Min, v1Max, _, _, voMin, voMax, freq, _, _ = res
    return {
        "region": region,
        "vdd_V": vdd,
        "v_stim_V": vs,
        "v_dram_V": vdd,
        "vbias_V": vb,
        "ring_pp_V": v1Max - v1Min,
        "out_pp_V": voMax - voMin,
        "out_pp_norm": (voMax - voMin) / vdd if not math.isnan(voMax) else math.nan,
        "f_ring_Hz": freq,
    }


def runA1Gapfill(workDir, resDir, numWorkers):
    jobs = []
    idx = 0
    midSpecs = [
        (0.44, [0.15, 0.17, 0.19, 0.21, 0.23, 0.26, 0.29, 0.32]),
        (0.48, [0.17, 0.19, 0.21, 0.23, 0.25, 0.28, 0.31]),
        (0.52, [0.19, 0.21, 0.23, 0.25, 0.27, 0.29, 0.32]),
        (0.56, [0.21, 0.23, 0.25, 0.27, 0.29, 0.31]),
        (0.60, [0.23, 0.25, 0.26, 0.27, 0.285, 0.30, 0.32]),
        (0.64, [0.25, 0.27, 0.285, 0.30, 0.32]),
        (0.68, [0.27, 0.29, 0.305, 0.32, 0.34]),
        (0.74, [0.30, 0.315, 0.33, 0.345]),
        (0.80, [0.32, 0.34, 0.355, 0.37]),
        (0.86, [0.34, 0.36, 0.375, 0.39]),
        (0.90, [0.36, 0.375, 0.385, 0.40]),
    ]
    for vdd, vss in midSpecs:
        for vs in vss:
            jobs.append((idx, "mid_high_em6", vdd, vs, workDir))
            idx += 1
    lowSpecs = [
        (0.077, [0.12, 0.16, 0.20, 0.30, 0.50]),
        (0.079, [0.10, 0.12, 0.15, 0.20, 0.30, 0.50]),
        (0.081, [0.09, 0.10, 0.12, 0.15, 0.20, 0.30]),
        (0.083, [0.08, 0.09, 0.10, 0.12, 0.16]),
        (0.086, [0.07, 0.08, 0.086, 0.095, 0.11]),
        (0.090, [0.065, 0.072, 0.078, 0.085, 0.095]),
        (0.100, [0.056, 0.062, 0.068, 0.074, 0.082]),
        (0.120, [0.052, 0.058, 0.064, 0.070, 0.078]),
    ]
    for vdd, vss in lowSpecs:
        for vs in vss:
            jobs.append((idx, "ultra_low_em6", vdd, vs, workDir))
            idx += 1
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        rows = list(ex.map(workerA1, jobs))
    rows.sort(key=lambda r: (r["region"], r["vdd_V"], r["v_stim_V"]))
    writeDictCsv(os.path.join(resDir, "a1_unified_em6_gapfill.csv"), rows)
    return len(rows)


# A2: Native Spectre shooting PSS, PPV (adjoint iPRC), and fixed-vbias check

def workerA2Pss(task):
    idx, tag, vdd, vs, vd, vb, fundEst, tstab, savePpv, workDir, resDir = task
    runDir = os.path.join(workDir, f"a2_pss_{idx:03d}")
    ppvFlag = "yes" if savePpv else "no"
    saveNodes = "net1 net2 net9 net8 net26 net43 V2:p" if savePpv else "net1 net9 net26"
    scs = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP
{coreNetlist}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vb:.5f} type=dc
V2 (net43 0) vsource dc={vs:.5f} type=dc
V1 (net5  0) vsource dc={vd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-5 vabstol=1e-8 iabstol=1e-14 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1={0.75 * vdd:.5f} net2={0.25 * vdd:.5f} net9={0.50 * vdd:.5f}
pss_op (net1 0) pss fund={fundEst} harms=15 errpreset=conservative tstab={tstab} ppv={ppvFlag} saveinit=no
save {saveNodes}
"""
    rc, rawPath, logPath = runSpectreDir(scs, runDir, "pss", fmt="psfascii")
    fundHz = math.nan
    if os.path.exists(logPath):
        with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
            for ln in lf:
                m = re.search(r"Fundamental frequency is\s+([0-9eE.+-]+)\s*([kMGT]?Hz)", ln)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2)
                    mult = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}.get(unit, 1.0)
                    fundHz = val * mult
    data = parsePsfasciiWave(os.path.join(rawPath, "pss_op.td.pss")) if rc == 0 else {}
    if data and not math.isnan(fundHz):
        v1Min, v1Max, _, _, voMin, voMax, fq, thd, scr = analyzePssSinglePeriod(
            data["time"], data["net1"], data["net9"], data["net26"], fundHz
        )
    else:
        v1Min = v1Max = voMin = voMax = fq = thd = scr = math.nan

    if savePpv and rc == 0:
        ppvData = parsePsfasciiWave(os.path.join(rawPath, "pss_op.td_ppv.pss"))
        if ppvData and "time" in ppvData:
            numPts = len(ppvData["time"])
            keys = [k for k in ["time", "net1", "net2", "net9", "net8", "net26", "V2:p"] if k in ppvData]
            with open(os.path.join(resDir, "a2_pss_ppv_nominal.csv"), "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(keys)
                for k in range(numPts):
                    writer.writerow([ppvData[c][k] for c in keys])
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "tag": tag,
        "vdd_V": vdd,
        "v_stim_V": vs,
        "v_dram_V": vd,
        "vbias_V": vb,
        "pss_rc": rc,
        "f_pss_Hz": fq,
        "net1_min_V": v1Min,
        "net1_max_V": v1Max,
        "net1_pp_V": v1Max - v1Min,
        "out_min_V": voMin,
        "out_max_V": voMax,
        "out_pp_V": voMax - voMin,
        "out_pp_norm": (voMax - voMin) / vdd if not math.isnan(voMax) else math.nan,
        "thd_pct": thd,
        "slew_crest_ratio": scr,
    }


def runA2PssAndVbias(workDir, resDir, numWorkers):
    rawJobs = [
        # C.1 Hopf neighborhood and milestones via shooting PSS
        (0, "c1_hopf", 0.084, 0.084, 0.084, 0.084 * 5 / 9, "975k", "30u", False),
        (1, "c1_hopf", 0.085, 0.085, 0.085, 0.085 * 5 / 9, "1.00M", "20u", False),
        (2, "c1_hopf", 0.086, 0.086, 0.086, 0.086 * 5 / 9, "1.03M", "15u", False),
        (3, "c1_hopf", 0.088, 0.088, 0.088, 0.088 * 5 / 9, "1.09M", "10u", False),
        (4, "c1_hopf", 0.090, 0.090, 0.090, 0.090 * 5 / 9, "1.15M", "8u", False),
        (5, "c1_hopf", 0.095, 0.095, 0.095, 0.095 * 5 / 9, "1.32M", "6u", False),
        (6, "c1_mid", 0.150, 0.150, 0.150, 0.150 * 5 / 9, "5.6M", "2u", False),
        (7, "c1_mid", 0.400, 0.400, 0.400, 0.400 * 5 / 9, "3.46G", "10n", False),
        (8, "c1_mid", 0.600, 0.600, 0.600, 0.600 * 5 / 9, "24.4G", "2n", False),
        (9, "c1_nom", 0.900, 0.900, 0.900, 0.500, "66G", "0.4n", True),
        # C.3 horizontal Hopf neighborhood at VDD = 0.150 V
        (10, "c3_hopf", 0.150, 0.045, 0.150, 0.150 * 5 / 9, "955k", "35u", False),
        (11, "c3_hopf", 0.150, 0.046, 0.150, 0.150 * 5 / 9, "980k", "20u", False),
        (12, "c3_hopf", 0.150, 0.048, 0.150, 0.150 * 5 / 9, "1.04M", "12u", False),
        (13, "c3_hopf", 0.150, 0.052, 0.150, 0.150 * 5 / 9, "1.16M", "8u", False),
        (14, "c3_hopf", 0.150, 0.064, 0.150, 0.150 * 5 / 9, "1.57M", "5u", False),
        # C.2 dark oscillator states at VDD = 0.900 V
        (15, "c2_zero", 0.900, 0.000, 0.900, 0.500, "1.5M", "6u", False),
        (16, "c2_dark", 0.900, 0.340, 0.900, 0.500, "4.30G", "5n", False),
        # Fixed vbias = 0.50 V comparison across VDD = 0.30..0.80 V
        (17, "vb_fix", 0.300, 0.300, 0.300, 0.500, "380M", "30n", False),
        (18, "vb_fix", 0.400, 0.400, 0.400, 0.500, "3.46G", "10n", False),
        (19, "vb_fix", 0.500, 0.500, 0.500, 0.500, "11.9G", "4n", False),
        (20, "vb_fix", 0.600, 0.600, 0.600, 0.500, "24.4G", "2n", False),
        (21, "vb_fix", 0.700, 0.700, 0.700, 0.500, "38.5G", "1n", False),
        (22, "vb_fix", 0.800, 0.800, 0.800, 0.500, "52.6G", "0.6n", False),
    ]
    jobs = [(*j, workDir, resDir) for j in rawJobs]
    with ProcessPoolExecutor(max_workers=min(24, numWorkers)) as ex:
        rows = list(ex.map(workerA2Pss, jobs))
    writeDictCsv(os.path.join(resDir, "a2_pss_exact_extrema_and_vbias.csv"), rows)
    return len(rows)


# A3: 9 PVT corners + 100-run LocalMCOnly mismatch Monte Carlo

def workerA3Pvt(task):
    corner, tempC, workDir = task
    sec = f"{corner}Macro_MOS_MOSCAP"
    runDir = os.path.join(workDir, f"a3_pvt_{corner}_{tempC}")
    vdds = [round(0.04 + 0.004 * k, 4) for k in range(36)]
    valsStr = " ".join(f"{v:.4f}" for v in vdds)
    scsPz = f"""simulator lang=spectre
global 0 vdd!
parameters temperature={tempC} vdd_p=0.085
include "{pdkModelPath}" section={sec}
{coreNetlist}
V3 (vdd!  0) vsource dc=vdd_p type=dc
V0 (net39 0) vsource dc=vdd_p*5.0/9.0 type=dc
V2 (net43 0) vsource dc=vdd_p type=dc
V1 (net5  0) vsource dc=vdd_p type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 temp={tempC} tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
sw sweep param=vdd_p values=[{valsStr}] {{
    pz_op pz
}}
"""
    rc, rawPz, _ = runSpectreDir(scsPz, os.path.join(runDir, "pz"), "pz", fmt="psfascii")
    vddH = fH = vddQ1 = math.nan
    if rc == 0:
        alphas, omegas, qs = [], [], []
        for k in range(len(vdds)):
            a, o, q = parsePzPsf(os.path.join(rawPz, f"sw-{k:03d}_pz_op.pz"))
            alphas.append(a)
            omegas.append(o)
            qs.append(q)
        for k in range(1, len(vdds)):
            if alphas[k - 1] < 0 and alphas[k] >= 0:
                fr = -alphas[k - 1] / (alphas[k] - alphas[k - 1])
                vddH = vdds[k - 1] + fr * (vdds[k] - vdds[k - 1])
                fH = omegas[k - 1] + fr * (omegas[k] - omegas[k - 1])
                break
        for k in range(1, len(vdds)):
            if alphas[k] < 0 and qs[k - 1] < 1.0 and qs[k] >= 1.0:
                fr = (1.0 - qs[k - 1]) / (qs[k] - qs[k - 1])
                vddQ1 = vdds[k - 1] + fr * (vdds[k] - vdds[k - 1])
                break

    vss = [0.22, 0.26, 0.30, 0.34, 0.36, 0.38, 0.40, 0.42, 0.46, 0.50, 0.90]
    outNorms, freqs = [], []
    for j, vs in enumerate(vss):
        tStop = "3n" if vs <= 0.42 else "1.2n"
        scsTr = f"""simulator lang=spectre
global 0 vdd!
parameters temperature={tempC}
include "{pdkModelPath}" section={sec}
{coreNetlist}
V3 (vdd!  0) vsource dc=0.90 type=dc
V0 (net39 0) vsource dc=0.50 type=dc
V2 (net43 0) vsource dc={vs:.4f} type=dc
V1 (net5  0) vsource dc=0.90 type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options reltol=1e-4 vabstol=1e-7 temp={tempC} tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1=0.70 net2=0.20 net9=0.45
tr_op tran stop={tStop} maxstep=2p errpreset=moderate
save net1 net9 net26
"""
        rc2, rawTr, _ = runSpectreDir(scsTr, os.path.join(runDir, f"tr_{j}"), "tr", fmt="nutascii")
        data = parseNutasciiLast(rawTr) if rc2 == 0 else {}
        res = analyzeCycle(data.get("time", []), data.get("net1", []), data.get("net9", []), data.get("net26", []))
        outNorms.append((res[5] - res[4]) / 0.90)
        freqs.append(res[6])
    em690 = math.nan
    for k in range(1, len(vss) - 1):
        if outNorms[k - 1] < 0.15 and outNorms[k] >= 0.15:
            fr = (0.15 - outNorms[k - 1]) / (outNorms[k] - outNorms[k - 1])
            em690 = vss[k - 1] + fr * (vss[k] - vss[k - 1])
            break
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "corner": corner,
        "temp_C": tempC,
        "vdd_q1_mV": vddQ1 * 1e3,
        "vdd_hopf_mV": vddH * 1e3,
        "f_hopf_MHz": fH / 1e6,
        "em6_vdd0p90_V": em690,
        "f_nom_GHz": freqs[-1] / 1e9,
        "out_pp_nom_pct": outNorms[-1] * 100.0,
    }


def runA3Mc100(workDir, resDir):
    # MC-1: 100-run LocalMCOnly pz sweep for Hopf VDD_H (0.055..0.135 V in 2.5 mV steps)
    rdir1 = os.path.join(workDir, "a3_mc100_hopf")
    vdds = [round(0.055 + 0.0025 * k, 5) for k in range(33)]
    valsStr = " ".join(f"{v:.5f}" for v in vdds)
    scsMc1 = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27 vdd_p=0.085
include "{pdkModelPath}" section=LocalMCOnly_MOS_MOSCAP
{coreNetlist}
V3 (vdd!  0) vsource dc=vdd_p type=dc
V0 (net39 0) vsource dc=vdd_p*5.0/9.0 type=dc
V2 (net43 0) vsource dc=vdd_p type=dc
V1 (net5  0) vsource dc=vdd_p type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
mc1 montecarlo numruns=100 variations=mismatch seed=42 savefamilyplots=yes {{
    sw sweep param=vdd_p values=[{valsStr}] {{
        pz_op pz
    }}
}}
"""
    rc1, raw1, _ = runSpectreDir(scsMc1, rdir1, "mc_hopf", fmt="psfascii")
    mcRows = []
    if rc1 == 0:
        for runIdx in range(1, 101):
            alphas, omegas, qs = [], [], []
            for k in range(len(vdds)):
                a, o, q = parsePzPsf(os.path.join(raw1, f"mc1-{runIdx:03d}_sw-{k:03d}_pz_op.pz"))
                alphas.append(a)
                omegas.append(o)
                qs.append(q)
            vh = fh = vq1 = math.nan
            realPoleCount = sum(1 for a, o in zip(alphas, omegas) if a < 0 and o == 0.0)
            for k in range(1, len(vdds)):
                if alphas[k - 1] < 0 and alphas[k] >= 0:
                    fr = -alphas[k - 1] / (alphas[k] - alphas[k - 1])
                    vh = vdds[k - 1] + fr * (vdds[k] - vdds[k - 1])
                    fh = omegas[k - 1] + fr * (omegas[k] - omegas[k - 1])
                    break
            for k in range(1, len(vdds)):
                if alphas[k] < 0 and qs[k - 1] < 1.0 and qs[k] >= 1.0:
                    fr = (1.0 - qs[k - 1]) / (qs[k] - qs[k - 1])
                    vq1 = vdds[k - 1] + fr * (vdds[k] - vdds[k - 1])
                    break
            mcRows.append({
                "run": runIdx,
                "vdd_q1_mV": vq1 * 1e3,
                "vdd_hopf_mV": vh * 1e3,
                "f_hopf_MHz": fh / 1e6,
                "n_overdamped_pts": realPoleCount,
            })
    shutil.rmtree(rdir1, ignore_errors=True)

    # MC-2: 100-run LocalMCOnly transient sweep across V_stim at VDD = 0.90 V
    rdir2 = os.path.join(workDir, "a3_mc100_nom")
    vssMc = [0.32, 0.35, 0.38, 0.41, 0.44, 0.90]
    vssStr = " ".join(f"{v:.2f}" for v in vssMc)
    scsMc2 = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27 vs_p=0.90
include "{pdkModelPath}" section=LocalMCOnly_MOS_MOSCAP
{coreNetlist}
V3 (vdd!  0) vsource dc=0.90 type=dc
V0 (net39 0) vsource dc=0.50 type=dc
V2 (net43 0) vsource dc=vs_p type=dc
V1 (net5  0) vsource dc=0.90 type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=2e-4 vabstol=1e-6 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1=0.70 net2=0.20 net9=0.45
mc2 montecarlo numruns=100 variations=mismatch seed=42 savefamilyplots=yes {{
    sw sweep param=vs_p values=[{vssStr}] {{
        tr_op tran stop=1.4n maxstep=3p errpreset=moderate
    }}
}}
save net1 net26
"""
    rc2, raw2, _ = runSpectreDir(scsMc2, rdir2, "mc_nom", fmt="psfascii")
    if rc2 == 0 and len(mcRows) == 100:
        for runIdx in range(1, 101):
            outs = []
            fNom = math.nan
            for k in range(len(vssMc)):
                data = parsePsfasciiWave(os.path.join(raw2, f"mc2-{runIdx:03d}_sw-{k:03d}_tr_op.tran"))
                if data and "time" in data and "net1" in data and "net26" in data:
                    t = data["time"]
                    v1 = data["net1"]
                    vo = data["net26"]
                    i0 = int(len(t) * 0.55)
                    opp = (max(vo[i0:]) - min(vo[i0:])) / 0.90
                    outs.append(opp)
                    if k == len(vssMc) - 1:
                        res = analyzeCycle(t, v1, v1, vo, fracTail=0.45)
                        fNom = res[6] / 1e9
                else:
                    outs.append(math.nan)
            em6 = math.nan
            for k in range(1, len(vssMc) - 1):
                if outs[k - 1] < 0.15 and outs[k] >= 0.15:
                    fr = (0.15 - outs[k - 1]) / (outs[k] - outs[k - 1])
                    em6 = vssMc[k - 1] + fr * (vssMc[k] - vssMc[k - 1])
                    break
            mcRows[runIdx - 1]["em6_vdd0p90_V"] = em6
            mcRows[runIdx - 1]["f_nom_GHz"] = fNom
            mcRows[runIdx - 1]["out_pp_nom_pct"] = outs[-1] * 100.0 if outs else math.nan
    shutil.rmtree(rdir2, ignore_errors=True)
    writeDictCsv(os.path.join(resDir, "a3_mc100_hopf_em6.csv"), mcRows)
    return len(mcRows)


# A4: Fan-out load (C_load) and interstage parasitic capacitance proxy (C_ring_par)

def workerA4Load(task):
    idx, label, cLoadFf, cRingFf, workDir = task
    runDir = os.path.join(workDir, f"a4_load_{idx:02d}")
    extraCaps = ""
    if cLoadFf > 0:
        extraCaps += f"CLOAD (net26 0) capacitor c={cLoadFf}f\n"
    if cRingFf > 0:
        extraCaps += (
            f"CP1 (net1 0) capacitor c={cRingFf}f\n"
            f"CP2 (net2 0) capacitor c={cRingFf}f\n"
            f"CP3 (net9 0) capacitor c={cRingFf}f\n"
        )
    vdds = [round(0.060 + 0.004 * k, 4) for k in range(16)]
    valsStr = " ".join(f"{v:.4f}" for v in vdds)
    scsPz = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27 vdd_p=0.085
include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP
{coreNetlist}
{extraCaps}
V3 (vdd!  0) vsource dc=vdd_p type=dc
V0 (net39 0) vsource dc=vdd_p*5.0/9.0 type=dc
V2 (net43 0) vsource dc=vdd_p type=dc
V1 (net5  0) vsource dc=vdd_p type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
sw sweep param=vdd_p values=[{valsStr}] {{
    pz_op pz
}}
"""
    rc, rawPz, _ = runSpectreDir(scsPz, os.path.join(runDir, "pz"), "pz", fmt="psfascii")
    vddH = fH = math.nan
    if rc == 0:
        alphas, omegas = [], []
        for k in range(len(vdds)):
            a, o, _ = parsePzPsf(os.path.join(rawPz, f"sw-{k:03d}_pz_op.pz"))
            alphas.append(a)
            omegas.append(o)
        for k in range(1, len(vdds)):
            if alphas[k - 1] < 0 and alphas[k] >= 0:
                fr = -alphas[k - 1] / (alphas[k] - alphas[k - 1])
                vddH = vdds[k - 1] + fr * (vdds[k] - vdds[k - 1])
                fH = omegas[k - 1] + fr * (omegas[k] - omegas[k - 1])
                break

    vss = [0.34, 0.37, 0.40, 0.43, 0.47, 0.52, 0.90]
    outs, freqs = [], []
    tStopNom = "6n" if (cRingFf >= 1.0 or cLoadFf >= 2.0) else "2n"
    for j, vs in enumerate(vss):
        scsTr = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP
{coreNetlist}
{extraCaps}
V3 (vdd!  0) vsource dc=0.90 type=dc
V0 (net39 0) vsource dc=0.50 type=dc
V2 (net43 0) vsource dc={vs:.3f} type=dc
V1 (net5  0) vsource dc=0.90 type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options reltol=1e-4 vabstol=1e-7 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1=0.70 net2=0.20 net9=0.45
tr_op tran stop={tStopNom} maxstep=2p errpreset=moderate
save net1 net9 net26
"""
        rc2, rawTr, _ = runSpectreDir(scsTr, os.path.join(runDir, f"tr_{j}"), "tr", fmt="nutascii")
        data = parseNutasciiLast(rawTr) if rc2 == 0 else {}
        res = analyzeCycle(data.get("time", []), data.get("net1", []), data.get("net9", []), data.get("net26", []))
        outs.append((res[5] - res[4]) / 0.90)
        freqs.append(res[6])
    em6 = math.nan
    for k in range(1, len(vss) - 1):
        if outs[k - 1] < 0.15 and outs[k] >= 0.15:
            fr = (0.15 - outs[k - 1]) / (outs[k] - outs[k - 1])
            em6 = vss[k - 1] + fr * (vss[k] - vss[k - 1])
            break
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "label": label,
        "c_load_fF": cLoadFf,
        "c_ring_par_fF": cRingFf,
        "vdd_hopf_mV": vddH * 1e3,
        "f_hopf_kHz": fH / 1e3,
        "em6_vdd0p90_V": em6,
        "f_nom_GHz": freqs[-1] / 1e9,
        "out_pp_nom_pct": outs[-1] * 100.0,
    }


def runA4LoadPex(workDir, resDir, numWorkers):
    rawConfigs = [
        (0, "unloaded_schematic", 0.0, 0.0),
        (1, "fo1_cload_0p5fF", 0.5, 0.0),
        (2, "fo2_cload_1p0fF", 1.0, 0.0),
        (3, "fo4_cload_2p0fF", 2.0, 0.0),
        (4, "heavy_cload_5p0fF", 5.0, 0.0),
        (5, "pex_ring_0p2fF", 0.5, 0.2),
        (6, "pex_ring_0p5fF", 1.0, 0.5),
        (7, "pex_ring_1p0fF", 2.0, 1.0),
        (8, "pex_heavy_2p0fF", 5.0, 2.0),
    ]
    configs = [(*c, workDir) for c in rawConfigs]
    with ProcessPoolExecutor(max_workers=min(12, numWorkers)) as ex:
        rows = list(ex.map(workerA4Load, configs))
    writeDictCsv(os.path.join(resDir, "a4_load_and_pex_proxy.csv"), rows)
    return len(rows)


# A5: Transient thermal and flicker noise (78 mV, 95 mV, 0.90 V)

def workerA5Noise(task):
    label, vdd, tStop, outStart, strobe, fMax, kickMode, workDir, resDir = task
    vb = vdd * 5.0 / 9.0
    runDir = os.path.join(workDir, f"a5_noise_{label}")
    icStr = "" if kickMode == "none" else f"ic net1={0.75 * vdd:.5f} net2={0.25 * vdd:.5f} net9={0.50 * vdd:.5f}"
    scs = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP
{coreNetlist}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vb:.5f} type=dc
V2 (net43 0) vsource dc={vdd:.5f} type=dc
V1 (net5  0) vsource dc={vdd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
{icStr}
tr_n tran stop={tStop} outputstart={outStart} strobeperiod={strobe} errpreset=moderate noisefmax={fMax} noiseseed=42 noisescale=1
save net1 net2 net9 net26
"""
    rc, rawPath, _ = runSpectreDir(scs, runDir, "tr_noise", fmt="nutascii")
    data = parseNutasciiLast(rawPath) if rc == 0 else {}
    shutil.rmtree(runDir, ignore_errors=True)
    t = data.get("time", [])
    v1 = data.get("net1", [])
    v2 = data.get("net2", [])
    v9 = data.get("net9", [])
    vo = data.get("net26", [])
    if label in ("subhopf_78mV", "nearhopf_95mV") and len(t) > 10:
        with open(os.path.join(resDir, f"a5_tran_noise_{label}.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "net1_V", "net2_V", "net9_V", "net26_V"])
            for k in range(len(t)):
                writer.writerow([t[k], v1[k], v2[k], v9[k], vo[k]])

    if len(t) < 20:
        return {"label": label, "vdd_V": vdd, "n_pts": 0}
    mu1 = statistics.mean(v1)
    rms1 = math.sqrt(statistics.mean([(x - mu1) ** 2 for x in v1]))
    pp1 = max(v1) - min(v1)
    periods = []
    armed = True
    tLast = None
    hyst = 0.15 * rms1
    for k in range(1, len(v1)):
        if v1[k] < mu1 - hyst:
            armed = True
        if armed and v1[k - 1] < mu1 <= v1[k]:
            fr = (mu1 - v1[k - 1]) / (v1[k] - v1[k - 1])
            tc = t[k - 1] + fr * (t[k] - t[k - 1])
            if tLast is not None:
                periods.append(tc - tLast)
            tLast = tc
            armed = False
    tMean = statistics.mean(periods) if len(periods) >= 2 else math.nan
    tStd = statistics.stdev(periods) if len(periods) >= 3 else math.nan
    jitterPct = 100.0 * tStd / tMean if (not math.isnan(tStd) and tMean > 0) else math.nan
    return {
        "label": label,
        "vdd_V": vdd,
        "n_pts": len(t),
        "net1_mean_mV": mu1 * 1e3,
        "net1_rms_mV": rms1 * 1e3,
        "net1_pp_mV": pp1 * 1e3,
        "n_cycles": len(periods),
        "period_mean_s": tMean,
        "period_std_s": tStd,
        "jitter_pct": jitterPct,
        "freq_mean_Hz": (1.0 / tMean) if (not math.isnan(tMean) and tMean > 0) else math.nan,
    }


def runA5Noise(workDir, resDir, numWorkers):
    rawJobs = [
        ("subhopf_78mV", 0.078, "20u", "2u", "10n", "50M", "none"),
        ("nearhopf_95mV", 0.095, "30u", "10u", "10n", "50M", "kick"),
        ("nom_900mV", 0.900, "2.5n", "0.5n", "0.5p", "200G", "kick"),
    ]
    jobs = [(*j, workDir, resDir) for j in rawJobs]
    with ProcessPoolExecutor(max_workers=min(3, numWorkers)) as ex:
        rows = list(ex.map(workerA5Noise, jobs))
    writeDictCsv(os.path.join(resDir, "a5_tran_noise_summary.csv"), rows)
    return rows


def main():
    defaultOut = Path(__file__).resolve().parent / "workD1ReviewerAudit"
    parser = argparse.ArgumentParser(description="Run Spectre PVT, Monte Carlo, PSS/PPV, load, and noise audit.")
    parser.add_argument("--outDir", type=Path, default=defaultOut, help="Base directory for temporary runs and results/.")
    parser.add_argument("--workers", type=int, default=28, help="Parallel Spectre worker count.")
    args = parser.parse_args()

    workDir = str(args.outDir)
    resDir = os.path.join(workDir, "results")
    os.makedirs(resDir, exist_ok=True)

    t0 = time.time()
    print("[A1/5] Unified static-weight E_M6 and f = 1 GHz gap-fill", flush=True)
    n1 = runA1Gapfill(workDir, resDir, args.workers)
    print(f"  A1 done ({n1} pts) at {time.time() - t0:.1f}s", flush=True)

    print("[A2/5] Native Spectre shooting PSS, PPV (iPRC), and fixed-vbias check", flush=True)
    n2 = runA2PssAndVbias(workDir, resDir, args.workers)
    print(f"  A2 done ({n2} PSS runs) at {time.time() - t0:.1f}s", flush=True)

    print("[A3/5] PVT corners (9) and 100-run LocalMCOnly mismatch Monte Carlo", flush=True)
    pvtJobs = [(c, tc, workDir) for c in ["SS", "TT", "FF"] for tc in [-40, 27, 125]]
    with ProcessPoolExecutor(max_workers=min(9, args.workers)) as ex:
        pvtRows = list(ex.map(workerA3Pvt, pvtJobs))
    writeDictCsv(os.path.join(resDir, "a3_pvt_corners.csv"), pvtRows)
    numMc = runA3Mc100(workDir, resDir)
    print(f"  A3 done (9 PVT + {numMc} MC runs) at {time.time() - t0:.1f}s", flush=True)

    print("[A4/5] Fan-out load (C_load) and PEX parasitic proxy sweep", flush=True)
    n4 = runA4LoadPex(workDir, resDir, args.workers)
    print(f"  A4 done ({n4} configs) at {time.time() - t0:.1f}s", flush=True)

    print("[A5/5] Physical transient thermal/flicker noise (78 mV, 95 mV, 0.90 V)", flush=True)
    r5 = runA5Noise(workDir, resDir, args.workers)
    for r in r5:
        print("  NOISE:", r, flush=True)
    print(f"All audit simulations complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
