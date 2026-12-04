#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Stage D1 (Category 4) Spectre stability, equilibria, bifurcation, Floquet, and VTC suite."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
import re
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

coreNetlistOpenIprobe = """
IPRB0 (net1 net1_g) iprobe
M0  (net2  net1_g vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M3  (net9  net2   vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M4  (net1  net9   vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M1  (net2  net1_g net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M2  (net9  net2   net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M5  (net1  net9   net8 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M6  (net26 net9  vdd!  vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M7  (net26 net1  net15 0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M8  (net15 net15 0     0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M9  (net15 net39 0     0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M10 (net8  net43 net10 0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M12 (net10 net4  0     0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M11 (net4  net7  net5  0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
C0  (net4  0) capacitor c=10f
"""

coreNetlistClosed = """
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


def runSpectreDir(scsText, runDir, stem, fmt="psfascii"):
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
    if proc.returncode != 0:
        if os.path.exists(logPath):
            with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
                err = lf.read()[-1500:]
        else:
            err = proc.stderr
        raise RuntimeError(f"Spectre {stem} failed rc={proc.returncode}:\n{err}")
    return rawPath, logPath


def parseDcPsf(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    vals = {}
    for k, v in re.findall(r'"([^"]+)" "V" ([0-9eE.+-]+)', txt):
        vals[k] = float(v)
    for k, v in re.findall(r'"([^"]+)" "I" ([0-9eE.+-]+)', txt):
        vals[k] = float(v)
    return vals


def parsePzPsf(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    poles = []
    for name, r, im, q in re.findall(
        r'"(Pole_\d+)" "PoleAndQ" \(\s*\(([0-9eE.+-]+) ([0-9eE.+-]+)\)\s*([0-9eE.+-]+)',
        txt,
    ):
        poles.append((name, float(r), float(im), float(q)))
    return poles


def parseStbPsf(path):
    """Extract low-frequency |T_DC| and -180 deg crossover |T_180|, f_180."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    pairs = re.findall(
        r'"freq" ([0-9eE.+-]+)\s+"loopGain" \(\s*([0-9eE.+-]+)\s+([0-9eE.+-]+)\s*\)',
        txt,
    )
    if not pairs:
        return math.nan, math.nan, math.nan
    pts = [(float(f), float(r), float(i)) for f, r, i in pairs]
    magDc = math.hypot(pts[0][1], pts[0][2])
    tDcDb = 20.0 * math.log10(max(magDc, 1e-30))

    # Locate Im(loopGain) = 0 with Re(loopGain) < 0 (Barkhausen -180 deg crossing)
    crossMag = math.nan
    crossFreq = math.nan
    for k in range(len(pts) - 1):
        f1, r1, i1 = pts[k]
        f2, r2, i2 = pts[k + 1]
        if (r1 < 0 or r2 < 0) and (i1 * i2 <= 0) and (i1 != i2):
            alpha = abs(i1) / (abs(i1) + abs(i2))
            rc = r1 + alpha * (r2 - r1)
            if rc < 0:
                fc = f1 * ((f2 / f1) ** alpha) if f1 > 0 and f2 > 0 else (f1 + alpha * (f2 - f1))
                crossMag = abs(rc)
                crossFreq = fc
                break
    if math.isnan(crossMag):
        negPts = [p for p in pts if p[1] < 0]
        if negPts:
            best = min(negPts, key=lambda p: abs(p[2] / (abs(p[1]) + 1e-30)))
            crossMag = math.hypot(best[1], best[2])
            crossFreq = best[0]
    t180Db = 20.0 * math.log10(max(crossMag, 1e-30)) if not math.isnan(crossMag) else math.nan
    return tDcDb, t180Db, crossFreq


def summarizePoles(poles):
    if not poles:
        return (math.nan,) * 8
    cPos = [p for p in poles if p[2] > 1.0]
    reals = [p for p in poles if abs(p[2]) <= 1.0]
    numRhp = sum(1 for p in poles if p[1] > 0.0)
    if cPos:
        dom = max(cPos, key=lambda p: p[1])
        alphaDom, omegaDom, qDom = dom[1], dom[2], dom[3]
        other = [
            p for p in poles
            if not (
                abs(p[1] - alphaDom) < 1e-4 * max(abs(alphaDom), 1.0)
                and abs(abs(p[2]) - omegaDom) < 1e-4 * max(omegaDom, 1.0)
            )
        ]
    else:
        dom = max(poles, key=lambda p: p[1])
        alphaDom, omegaDom, qDom = dom[1], 0.0, 0.5
        other = [p for p in poles if p[0] != dom[0]]
    maxRe = max(p[1] for p in poles)
    realSorted = sorted([p[1] for p in reals], reverse=True)
    realSlow = realSorted[0] if realSorted else math.nan
    realFast = realSorted[-1] if realSorted else math.nan
    sumOther = sum(abs(p[1]) for p in other)
    return alphaDom, omegaDom, qDom, maxRe, numRhp, realSlow, realFast, sumOther


def parseNutasciiBlocks(rawPath):
    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    out = []
    for blk in txt.split("Plotname:")[1:]:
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
        out.append({n: cols[j] for j, n in enumerate(varNames)})
    return out


# D1a: 2D (V_stim, V_dram) dc+pz+stb sweep at VDD=0.90 V (61x61) and VDD=0.15 V (31x31)

def workerD1aRow(task):
    tag, rowIdx, vdd, vbias, vdram, stimVals, runStb, workDir = task
    runDir = os.path.join(workDir, f"tmp_{tag}_r{rowIdx:03d}")
    stimStr = " ".join(f"{s:.4f}" for s in stimVals)
    stbStmt = "stb_op stb start=100k stop=500G dec=15 probe=IPRB0 localgnd=0" if runStb else ""
    scs = f"""// D1a row vdd={vdd:.3f} vdram={vdram:.4f}
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vdd_val={vdd:.4f} vbias_val={vbias:.4f} vstim_val=0.0 vdram_val={vdram:.4f} vwl_val=1.25
{coreNetlistOpenIprobe}
V3 (vdd!  0) vsource dc=vdd_val type=dc
V0 (net39 0) vsource dc=vbias_val type=dc
V2 (net43 0) vsource dc=vstim_val type=dc
V1 (net5  0) vsource dc=vdram_val type=dc
V4 (net7  0) vsource dc=vwl_val type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
sw_s sweep param=vstim_val values=[{stimStr}] {{
    dc_op dc
    {stbStmt}
    pz_op pz
}}
save net1 net2 net9 net8 net10 net26 net15 net4 V3:p
"""
    raw, _ = runSpectreDir(scs, runDir, "sim", fmt="psfascii")
    rows = []
    for j, vs in enumerate(stimVals):
        dc = parseDcPsf(os.path.join(raw, f"sw_s-{j:03d}_dc_op.dc"))
        poles = parsePzPsf(os.path.join(raw, f"sw_s-{j:03d}_pz_op.pz"))
        alphaD, omegaD, qD, maxRe, numRhp, rSlow, rFast, sumOth = summarizePoles(poles)
        if runStb:
            tDcDb, t180Db, f180 = parseStbPsf(os.path.join(raw, f"sw_s-{j:03d}_stb_op.stb"))
        else:
            tDcDb, t180Db, f180 = math.nan, math.nan, math.nan
        rows.append({
            "vdd_V": vdd,
            "vbias_V": vbias,
            "v_dram_V": vdram,
            "v_stim_V": vs,
            "net1_eq_V": dc.get("net1", math.nan),
            "net2_eq_V": dc.get("net2", math.nan),
            "net9_eq_V": dc.get("net9", math.nan),
            "net8_eq_V": dc.get("net8", math.nan),
            "net10_eq_V": dc.get("net10", math.nan),
            "net26_eq_V": dc.get("net26", math.nan),
            "net15_eq_V": dc.get("net15", math.nan),
            "net4_eq_V": dc.get("net4", math.nan),
            "v_headroom_V": vdd - dc.get("net8", math.nan),
            "i_vdd_dc_A": -dc.get("V3:p", math.nan),
            "alpha_dom_Hz": alphaD,
            "omega_dom_Hz": omegaD,
            "q_dom": qD,
            "max_re_Hz": maxRe,
            "n_rhp": numRhp,
            "real_slow_Hz": rSlow,
            "real_fast_Hz": rFast,
            "sum_abs_re_other_Hz": sumOth,
            "t_dc_dB": tDcDb,
            "t_180_dB": t180Db,
            "f_180_Hz": f180,
        })
    shutil.rmtree(runDir, ignore_errors=True)
    return rows


# D1b: 2D (V_stim, VDD) sweep (V_dram = VDD, vbias = (5/9) * VDD)

def workerD1bRow(task):
    rowIdx, vdd, stimVals, workDir = task
    vbias = vdd * (5.0 / 9.0)
    return workerD1aRow(("d1b", rowIdx, vdd, vbias, vdd, stimVals, True, workDir))


# D1c: 1D excitability, Hopf scaling, and bidirectional hysteresis

def workerD1cHopfVddPoint(task):
    """Steady-state transient at low VDD (0.05..0.18 V) from quiet and perturbed ICs."""
    idx, vdd, icMode, workDir = task
    runDir = os.path.join(workDir, f"tmp_d1c_hopf_{idx:03d}_{icMode}")
    vbias = vdd * (5.0 / 9.0)
    if icMode == "quiet":
        icLine = f"ic net1={0.55 * vdd:.5f} net2={0.55 * vdd + 1e-4:.5f} net9={0.55 * vdd - 1e-4:.5f} net8={0.2 * vdd:.5f} net4={vdd:.5f} net26=0"
    else:
        icLine = f"ic net1={0.95 * vdd:.5f} net2={0.10 * vdd:.5f} net9={0.55 * vdd:.5f} net8={0.15 * vdd:.5f} net4={vdd:.5f} net26=0"
    # At VDD ~ 0.08..0.14 V, f ~ 0.8..4 MHz (T ~ 250..1250 ns); observe final tail window
    tStop = "15u" if vdd <= 0.11 else ("4u" if vdd <= 0.15 else "1u")
    tOut = "10u" if vdd <= 0.11 else ("2.5u" if vdd <= 0.15 else "0.5u")
    mStep = "5n" if vdd <= 0.11 else ("1n" if vdd <= 0.15 else "0.2n")
    scs = f"""// D1c low-VDD Hopf test VDD={vdd:.4f} ic={icMode}
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vbias:.5f} type=dc
V2 (net43 0) vsource dc={vdd:.5f} type=dc
V1 (net5  0) vsource dc={vdd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
{icLine}
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
tran_op tran stop={tStop} skipdc=yes maxstep={mStep} outputstart={tOut} annotate=no
save net1 net2 net9 net8 net26 V3:p
"""
    raw, _ = runSpectreDir(scs, runDir, "sim", fmt="nutascii")
    data = parseNutasciiBlocks(raw)[0]
    t = data["time"]
    n1 = data["net1"]
    n9 = data["net9"]
    n8 = data["net8"]
    n26 = data["net26"]
    pp1 = max(n1) - min(n1)
    pp9 = max(n9) - min(n9)
    pp26 = max(n26) - min(n26)
    mid1 = 0.5 * (max(n1) + min(n1))
    crossings = []
    if pp1 > 1e-4:
        for k in range(1, len(n1)):
            if n1[k - 1] < mid1 <= n1[k]:
                frac = (mid1 - n1[k - 1]) / (n1[k] - n1[k - 1] + 1e-30)
                crossings.append(t[k - 1] + frac * (t[k] - t[k - 1]))
    if len(crossings) >= 2:
        isis = [crossings[k] - crossings[k - 1] for k in range(1, len(crossings))]
        fRingHz = 1.0 / (sum(isis) / len(isis))
    else:
        fRingHz = 0.0
    pAvgW = -sum(data["V3:p"]) / len(data["V3:p"]) * vdd
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "vdd_V": vdd,
        "ic_mode": icMode,
        "ring_pp_V": pp1,
        "net9_pp_V": pp9,
        "net8_mean_V": sum(n8) / len(n8),
        "out_pp_V": pp26,
        "f_ring_Hz": fRingHz,
        "n_cycles": max(0, len(crossings) - 1),
        "p_avg_W": pAvgW,
    }


def workerD1cNominalStep(task):
    """Stepped transient across V_stim from quiet vs. oscillating IC at nominal VDD."""
    tag, idx, vdd, vdram, vstim, icMode, workDir = task
    runDir = os.path.join(workDir, f"tmp_d1c_nom_{tag}_{idx:03d}_{icMode}")
    vbias = 0.50 if abs(vdd - 0.90) < 1e-3 else vdd * (5.0 / 9.0)
    if icMode == "quiet":
        icLine = f"ic net1={0.70 * vdd:.4f} net2={0.70 * vdd + 1e-4:.4f} net9={0.70 * vdd - 1e-4:.4f} net8={0.50 * vdd:.4f} net4={vdram:.4f} net26=0"
    else:
        icLine = f"ic net1={0.90 * vdd:.4f} net2={0.10 * vdd:.4f} net9={0.50 * vdd:.4f} net8={0.05 * vdd:.4f} net4={vdram:.4f} net26={0.8 * vdd:.4f}"
    if icMode == "from_high":
        # Hold at VDD over 0..4 ns (fully oscillating), ramp down over 0.1 ns, hold to 24 ns
        vstimSrc = f"V2 (net43 0) vsource type=pwl wave=[0 {vdd:.4f} 4n {vdd:.4f} 4.1n {vstim:.4f} 30n {vstim:.4f}]"
        tStop, tOut = "24n", "14n"
    else:
        vstimSrc = f"V2 (net43 0) vsource dc={vstim:.5f} type=dc"
        tStop, tOut = "24n", "14n"
    scs = f"""// D1c nominal step vdd={vdd} vdram={vdram} vstim={vstim} ic={icMode}
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vbias:.5f} type=dc
{vstimSrc}
V1 (net5  0) vsource dc={vdram:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
{icLine}
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
tran_op tran stop={tStop} skipdc=yes maxstep=5p outputstart={tOut} annotate=no
save net1 net9 net8 net26 V3:p
"""
    raw, _ = runSpectreDir(scs, runDir, "sim", fmt="nutascii")
    data = parseNutasciiBlocks(raw)[0]
    t, n1, n9, n8, n26 = data["time"], data["net1"], data["net9"], data["net8"], data["net26"]
    pp1 = max(n1) - min(n1)
    pp26 = max(n26) - min(n26)
    mid1 = 0.5 * (max(n1) + min(n1))
    crossings = []
    if pp1 > 5e-3:
        for k in range(1, len(n1)):
            if n1[k - 1] < mid1 <= n1[k]:
                frac = (mid1 - n1[k - 1]) / (n1[k] - n1[k - 1] + 1e-30)
                crossings.append(t[k - 1] + frac * (t[k] - t[k - 1]))
    fRingGhz = (
        (1.0 / (sum(crossings[k] - crossings[k - 1] for k in range(1, len(crossings))) / (len(crossings) - 1))) * 1e-9
        if len(crossings) >= 2
        else 0.0
    )
    thHi, thLo = 0.20 * vdd, 0.05 * vdd
    inSpk, spkCnt = False, 0
    for v in n26:
        if not inSpk and v >= thHi:
            inSpk = True
            spkCnt += 1
        elif inSpk and v <= thLo:
            inSpk = False
    fOutGhz = spkCnt / (t[-1] - t[0]) * 1e-9
    pAvgUw = -sum(data["V3:p"]) / len(data["V3:p"]) * vdd * 1e6
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "tag": tag,
        "vdd_V": vdd,
        "v_dram_V": vdram,
        "v_stim_V": vstim,
        "ic_mode": icMode,
        "ring_pp_V": pp1,
        "net9_min_V": min(n9),
        "net9_max_V": max(n9),
        "net8_mean_V": sum(n8) / len(n8),
        "out_min_V": min(n26),
        "out_max_V": max(n26),
        "out_pp_V": pp26,
        "f_ring_GHz": fRingGhz,
        "f_out_GHz": fOutGhz,
        "p_avg_uW": pAvgUw,
    }


def runD1cBidirectionalRamp(workDir):
    """Slow bidirectional triangular V_stim ramp (0.15 -> 0.75 -> 0.15 V over 80 ns) at VDD = 0.90 V."""
    runDir = os.path.join(workDir, "tmp_d1c_bidir_ramp")
    scs = f"""// D1c continuous bidirectional quasi-static ramp (80ns)
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
V3 (vdd!  0) vsource dc=0.90 type=dc
V0 (net39 0) vsource dc=0.50 type=dc
V1 (net5  0) vsource dc=0.90 type=dc
V4 (net7  0) vsource dc=1.25 type=dc
V2 (net43 0) vsource type=pwl wave=[0 0.15 5n 0.15 45n 0.75 50n 0.75 90n 0.15 95n 0.15]
ic net1=0.70 net2=0.71 net9=0.69 net8=0.55 net4=0.90 net26=0
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
tran_op tran stop=95n skipdc=yes maxstep=2p strobeperiod=2p outputstart=5n annotate=no
save net43 net1 net9 net8 net26 V3:p
"""
    raw, _ = runSpectreDir(scs, runDir, "sim", fmt="nutascii")
    data = parseNutasciiBlocks(raw)[0]
    t, vs, n1, n9, n8, n26 = data["time"], data["net43"], data["net1"], data["net9"], data["net8"], data["net26"]

    rows = []
    win = 0.5e-9
    tCur = 5.0e-9
    idx0 = 0
    while tCur + win <= 95.0e-9 + 1e-12:
        while idx0 < len(t) and t[idx0] < tCur:
            idx0 += 1
        idx1 = idx0
        while idx1 < len(t) and t[idx1] < tCur + win:
            idx1 += 1
        if idx1 - idx0 >= 10:
            segT = t[idx0:idx1]
            segV = vs[idx0:idx1]
            segN1 = n1[idx0:idx1]
            segN9 = n9[idx0:idx1]
            segN8 = n8[idx0:idx1]
            seg26 = n26[idx0:idx1]
            tMid = 0.5 * (segT[0] + segT[-1])
            direction = (
                "up" if tMid < 45e-9
                else ("hold" if tMid <= 50e-9 else ("down" if tMid <= 90e-9 else "tail"))
            )
            mid1 = 0.5 * (min(segN1) + max(segN1))
            crossings = []
            if max(segN1) - min(segN1) > 1e-2:
                for k in range(1, len(segN1)):
                    if segN1[k - 1] < mid1 <= segN1[k]:
                        frac = (mid1 - segN1[k - 1]) / (segN1[k] - segN1[k - 1] + 1e-30)
                        crossings.append(segT[k - 1] + frac * (segT[k] - segT[k - 1]))
            fRing = (
                (1.0 / (sum(crossings[k] - crossings[k - 1] for k in range(1, len(crossings))) / (len(crossings) - 1))) * 1e-9
                if len(crossings) >= 2
                else 0.0
            )
            rows.append({
                "t_mid_ns": tMid * 1e9,
                "direction": direction,
                "v_stim_mean_V": sum(segV) / len(segV),
                "ring_pp_V": max(segN1) - min(segN1),
                "net9_min_V": min(segN9),
                "net8_mean_V": sum(segN8) / len(segN8),
                "out_max_V": max(seg26),
                "out_pp_V": max(seg26) - min(seg26),
                "f_ring_GHz": fRing,
            })
        tCur += win
    shutil.rmtree(runDir, ignore_errors=True)
    return rows


# D1d: Empirical Spectre Floquet transverse contraction rate (tau_perp)

def workerD1dFloquet(task):
    """Twin unperturbed vs. 1 ps current-perturbed transient to extract radial decay tau_perp."""
    idx, label, vdd, vstim, vdram, workDir, resDir = task
    vbias = 0.50 if abs(vdd - 0.90) < 1e-3 else vdd * (5.0 / 9.0)
    runDir = os.path.join(workDir, f"tmp_d1d_flq_{idx:02d}")
    tKick = 3.0e-9
    tStop = 3.6e-9 if vstim >= 0.40 else 6.0e-9
    strobe = "0.05p" if vstim >= 0.40 else "0.2p"
    outStart = "2.90n"

    def buildScs(iKickUa):
        kickSrc = (
            f"IKICK (0 net1) isource type=pulse val0=0 val1={iKickUa:.4f}u delay=3.000n rise=0.1p fall=0.1p width=1.0p period=100n"
            if iKickUa != 0
            else ""
        )
        return f"""// D1d Floquet {label} kick={iKickUa}uA
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
{kickSrc}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vbias:.5f} type=dc
V2 (net43 0) vsource dc={vstim:.5f} type=dc
V1 (net5  0) vsource dc={vdram:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
ic net1={0.9 * vdd:.4f} net2={0.1 * vdd:.4f} net9={0.5 * vdd:.4f} net8={0.1 * vdd:.4f} net4={vdram:.4f} net26=0
simulatorOptions options psfversion="1.4.0" reltol=1e-5 vabstol=1e-8 iabstol=1e-14 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
tran_op tran stop={tStop * 1e9:.3f}n skipdc=yes maxstep={strobe} strobeperiod={strobe} outputstart={outStart} annotate=no
save net1 net2 net9 net8 net10 net26
"""

    rawRef, _ = runSpectreDir(buildScs(0.0), os.path.join(runDir, "ref"), "ref", fmt="nutascii")
    # 4 uA x 1 ps shifts net1 by ~20 mV (C_eff ~ 0.17 fF)
    rawPrt, _ = runSpectreDir(buildScs(4.0), os.path.join(runDir, "prt"), "prt", fmt="nutascii")
    dRef = parseNutasciiBlocks(rawRef)[0]
    dPrt = parseNutasciiBlocks(rawPrt)[0]

    t = dRef["time"]
    dt = t[1] - t[0]
    mid1 = 0.5 * (max(dRef["net1"]) + min(dRef["net1"]))

    def getCrossings(arr):
        cs = []
        for k in range(1, len(arr)):
            if arr[k - 1] < mid1 <= arr[k]:
                frac = (mid1 - arr[k - 1]) / (arr[k] - arr[k - 1] + 1e-30)
                cs.append(t[k - 1] + frac * (t[k] - t[k - 1]))
        return cs

    cRef = getCrossings(dRef["net1"])
    cPrt = getCrossings(dPrt["net1"])
    tPeriod = sum(cRef[k] - cRef[k - 1] for k in range(1, len(cRef))) / max(1, len(cRef) - 1)
    cLastRef = cRef[-2]
    cMatchPrt = min(cPrt, key=lambda x: abs(x - cLastRef))
    dtPhase = cMatchPrt - cLastRef  # positive indicates delayed perturbed waveform
    shiftIdx = int(round(dtPhase / dt))

    # Transverse Euclidean distance in (net1, net2, net9, net8) after phase alignment
    kKick = next(k for k, tk in enumerate(t) if tk >= tKick + 1.2e-12)
    distRows = []
    fShift = dtPhase / dt
    for k in range(kKick, len(t)):
        kp = k + shiftIdx
        if 0 <= kp < len(t):
            k0 = int(math.floor(k + fShift))
            frac = (k + fShift) - k0
            if 0 <= k0 < len(t) - 1:
                e2 = 0.0
                for key in ("net1", "net2", "net9", "net8"):
                    vp = dPrt[key][k0] * (1.0 - frac) + dPrt[key][k0 + 1] * frac
                    vr = dRef[key][k]
                    e2 += (vp - vr) ** 2
                distRows.append((t[k] - tKick, math.sqrt(e2)))

    cycPeaks = []
    numCycAvail = int((distRows[-1][0] - distRows[0][0]) / tPeriod)
    for m in range(min(numCycAvail, 12)):
        tA = m * tPeriod + 1.5e-12
        tB = (m + 1) * tPeriod + 1.5e-12
        vals = [e for tt, e in distRows if tA <= tt < tB]
        if vals:
            rms = math.sqrt(sum(v * v for v in vals) / len(vals))
            cycPeaks.append((m + 0.5, (m + 0.5) * tPeriod, rms, max(vals)))

    fitPts = [(tc, math.log(rms)) for _, tc, rms, _ in cycPeaks if rms > 1e-4]
    if len(fitPts) >= 2:
        fitPts = fitPts[: min(len(fitPts), 6)]
        mx = sum(x for x, _ in fitPts) / len(fitPts)
        my = sum(y for _, y in fitPts) / len(fitPts)
        sxx = sum((x - mx) ** 2 for x, _ in fitPts)
        sxy = sum((x - mx) * (y - my) for x, y in fitPts)
        slope = sxy / (sxx + 1e-30)
        tauPerp = -1.0 / slope if slope < 0 else math.nan
        lamFloquet = math.exp(-tPeriod / tauPerp) if (not math.isnan(tauPerp) and tauPerp > 0) else math.nan
    else:
        tauPerp, lamFloquet = math.nan, math.nan

    traceCsv = os.path.join(resDir, f"d1d_floquet_trace_{label}.csv")
    with open(traceCsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_after_kick_ps", "radial_dist_V"])
        stride = max(1, len(distRows) // 1500)
        for tt, ee in distRows[::stride]:
            writer.writerow([f"{tt * 1e12:.4f}", f"{ee:.8e}"])

    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "label": label,
        "vdd_V": vdd,
        "v_stim_V": vstim,
        "v_dram_V": vdram,
        "period_ps": tPeriod * 1e12,
        "freq_GHz": 1e-9 / tPeriod,
        "phase_shift_deg": (dtPhase / tPeriod) * 360.0,
        "d0_mV": distRows[0][1] * 1e3 if distRows else math.nan,
        "tau_perp_ps": tauPerp * 1e12 if not math.isnan(tauPerp) else math.nan,
        "floquet_mult_mag": lamFloquet,
        "cycles_to_e_fold": (tauPerp / tPeriod) if not math.isnan(tauPerp) else math.nan,
    }


# D1e: Open-loop 3-stage symmetric VTC nullclines and 1D quasi-potential slices

def runD1eVtcNullclines(workDir):
    """Evaluate symmetric Z_3 VTC and clamped diagonal charging current I_net(v)."""
    cases = [
        ("vdd0p90_s0p20", 0.90, 0.20, 0.90),
        ("vdd0p90_s0p35", 0.90, 0.35, 0.90),
        ("vdd0p90_s0p50", 0.90, 0.50, 0.90),
        ("vdd0p90_s0p65", 0.90, 0.65, 0.90),
        ("vdd0p90_s0p90", 0.90, 0.90, 0.90),
        ("vdd0p06_subHopf", 0.06, 0.06, 0.06),
        ("vdd0p085_nearHopf", 0.085, 0.085, 0.085),
        ("vdd0p12_supHopf", 0.12, 0.12, 0.12),
        ("vdd0p60_s0p60", 0.60, 0.60, 0.60),
    ]
    allRows = []
    for label, vdd, vstim, vdram in cases:
        runDir = os.path.join(workDir, f"tmp_d1e_{label}")
        step = vdd / 200.0
        scs = f"""// D1e VTC & Quasi-potential {label}
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vin=0.0

// Circuit A: Open-loop 3-stage symmetric VTC (all 3 inputs driven by vin)
M0A (va1 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M3A (va2 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M4A (va3 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M1A (va1 vin n8a  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M2A (va2 vin n8a  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M5A (va3 vin n8a  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M10A (n8a s_in n10a 0)  nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M12A (n10a w_in 0   0)  nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n

// Circuit B: Clamped symmetric diagonal (gates and drains held at vin) for I_net(v)
M0B (vb1 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M3B (vb2 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M4B (vb3 vin vdd! vdd!) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M1B (vb1 vin n8b  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M2B (vb2 vin n8b  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M5B (vb3 vin n8b  0)    nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M10B (n8b s_in n10b 0)  nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
M12B (n10b w_in 0   0)  nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
VCL1 (vb1 0) vsource dc=vin type=dc
VCL2 (vb2 0) vsource dc=vin type=dc
VCL3 (vb3 0) vsource dc=vin type=dc

VVDD (vdd! 0) vsource dc={vdd:.5f} type=dc
VS   (s_in 0) vsource dc={vstim:.5f} type=dc
VW   (w_in 0) vsource dc={vdram:.5f} type=dc
VIN  (vin  0) vsource dc=vin type=dc

simulatorOptions options psfversion="1.4.0" reltol=1e-5 vabstol=1e-8 iabstol=1e-14 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
dc_sw dc param=vin start=0 stop={vdd:.5f} step={step:.6f}
save va1 n8a n8b M0B:d M1B:d VCL1:p
"""
        raw, _ = runSpectreDir(scs, runDir, "sim", fmt="nutascii")
        data = parseNutasciiBlocks(raw)[0]
        vArr = data["vin"]
        va1 = data["va1"]
        n8a = data["n8a"]
        n8b = data["n8b"]
        im0 = data["M0B:d"]
        im1 = data["M1B:d"]
        # I_net(v) = -(M0B:d + M1B:d) = I_PMOS - I_NMOS
        iNet = [-(a + b) for a, b in zip(im0, im1)]
        ePot = [0.0]
        for k in range(1, len(vArr)):
            dv = vArr[k] - vArr[k - 1]
            ePot.append(ePot[-1] - 0.5 * (iNet[k] + iNet[k - 1]) * dv)
        eMin = min(ePot)
        ePot = [e - eMin for e in ePot]
        for k in range(len(vArr)):
            if k == 0:
                av = (va1[1] - va1[0]) / (vArr[1] - vArr[0])
            elif k == len(vArr) - 1:
                av = (va1[-1] - va1[-2]) / (vArr[-1] - vArr[-2])
            else:
                av = (va1[k + 1] - va1[k - 1]) / (vArr[k + 1] - vArr[k - 1])
            allRows.append({
                "label": label,
                "vdd_V": vdd,
                "v_stim_V": vstim,
                "v_dram_V": vdram,
                "vin_V": vArr[k],
                "vout_vtc_V": va1[k],
                "av_slope": av,
                "n8_vtc_V": n8a[k],
                "n8_clamp_V": n8b[k],
                "i_pmos_uA": -im0[k] * 1e6,
                "i_nmos_uA": im1[k] * 1e6,
                "i_net_uA": iNet[k] * 1e6,
                "quasi_potential_uW": ePot[k] * 1e6,
            })
        shutil.rmtree(runDir, ignore_errors=True)
    return allRows


def writeCsv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    defaultOut = Path(__file__).resolve().parent / "workD1Cat4"
    parser = argparse.ArgumentParser(description="Run Stage D1 Category 4 Spectre bifurcation suite.")
    parser.add_argument("--outDir", type=Path, default=defaultOut, help="Base directory for temporary runs and results/.")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 16), help="Parallel Spectre worker count.")
    args = parser.parse_args()

    workDir = str(args.outDir)
    resDir = os.path.join(workDir, "results")
    os.makedirs(resDir, exist_ok=True)

    t0 = time.time()
    numWorkers = args.workers
    print(f"[D1] Starting Category 4 Spectre suite on {numWorkers} workers...")

    stim61 = [round(0.0 + 0.015 * i, 4) for i in range(61)]
    dram61 = [round(0.0 + 0.015 * i, 4) for i in range(61)]
    tasksD1a90 = [("d1a90", i, 0.90, 0.50, d, stim61, True, workDir) for i, d in enumerate(dram61)]
    rows90 = []
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        for res in ex.map(workerD1aRow, tasksD1a90):
            rows90.extend(res)
    writeCsv(os.path.join(resDir, "d1a_2d_vstim_vdram_vdd0p90.csv"), rows90)
    print(f"[D1a-0.90V] Saved {len(rows90)} pts ({time.time() - t0:.1f}s)")

    # Low-VDD 2D plane where series-stacked tail M10/M12 crosses the Hopf boundary
    grid15 = [round(0.0 + 0.005 * i, 4) for i in range(31)]
    tasksD1a15 = [("d1a15", i, 0.15, 0.15 * 5 / 9, d, grid15, True, workDir) for i, d in enumerate(grid15)]
    rows15 = []
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        for res in ex.map(workerD1aRow, tasksD1a15):
            rows15.extend(res)
    writeCsv(os.path.join(resDir, "d1a_2d_vstim_vdram_vdd0p15.csv"), rows15)
    print(f"[D1a-0.15V] Saved {len(rows15)} pts ({time.time() - t0:.1f}s)")

    vddList = (
        [round(0.04 + 0.005 * i, 4) for i in range(33)]
        + [round(0.22 + 0.02 * i, 4) for i in range(35)]
    )
    stim46 = [round(0.0 + 0.02 * i, 4) for i in range(46)]
    tasksD1b = [(i, vdd, stim46, workDir) for i, vdd in enumerate(vddList)]
    rowsD1b = []
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        for res in ex.map(workerD1bRow, tasksD1b):
            rowsD1b.extend(res)
    writeCsv(os.path.join(resDir, "d1b_2d_vstim_vdd.csv"), rowsD1b)
    print(f"[D1b] Saved {len(rowsD1b)} pts ({time.time() - t0:.1f}s)")

    hopfVdds = [round(0.05 + 0.004 * i, 4) for i in range(33)]
    hopfVdds = sorted(set(hopfVdds + [round(0.075 + 0.001 * i, 4) for i in range(31)]))
    tasksHopf = []
    for i, v in enumerate(hopfVdds):
        tasksHopf.append((i, v, "quiet", workDir))
        tasksHopf.append((i, v, "perturbed", workDir))
    rowsHopf = []
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        for res in ex.map(workerD1cHopfVddPoint, tasksHopf):
            rowsHopf.append(res)
    writeCsv(os.path.join(resDir, "d1c_hopf_vdd_scaling_hysteresis.csv"), rowsHopf)
    print(f"[D1c-Hopf] Saved {len(rowsHopf)} pts ({time.time() - t0:.1f}s)")

    stimsNom = sorted(set(
        [round(0.15 + 0.025 * i, 4) for i in range(23)]
        + [round(0.28 + 0.005 * i, 4) for i in range(33)]
    ))
    tasksNom = []
    idx = 0
    for tag, vdd, vdram in [
        ("vdd0p90_w0p90", 0.90, 0.90),
        ("vdd0p90_w0p50", 0.90, 0.50),
        ("vdd0p60_w0p60", 0.60, 0.60),
    ]:
        for vs in stimsNom:
            if vs > vdd + 1e-6:
                continue
            tasksNom.append((tag, idx, vdd, vdram, vs, "quiet", workDir))
            tasksNom.append((tag, idx, vdd, vdram, vs, "from_high", workDir))
            idx += 1
    rowsNom = []
    with ProcessPoolExecutor(max_workers=numWorkers) as ex:
        for res in ex.map(workerD1cNominalStep, tasksNom):
            rowsNom.append(res)
    writeCsv(os.path.join(resDir, "d1c_nominal_step_hysteresis.csv"), rowsNom)
    print(f"[D1c-Nom] Saved {len(rowsNom)} pts ({time.time() - t0:.1f}s)")

    rowsRamp = runD1cBidirectionalRamp(workDir)
    writeCsv(os.path.join(resDir, "d1c_bidirectional_ramp_vdd0p90.csv"), rowsRamp)
    print(f"[D1c-Ramp] Saved {len(rowsRamp)} windows ({time.time() - t0:.1f}s)")

    flqCases = [
        (0, "v90_s0p30_w0p90", 0.90, 0.30, 0.90, workDir, resDir),
        (1, "v90_s0p35_w0p90", 0.90, 0.35, 0.90, workDir, resDir),
        (2, "v90_s0p42_w0p90", 0.90, 0.42, 0.90, workDir, resDir),
        (3, "v90_s0p55_w0p90", 0.90, 0.55, 0.90, workDir, resDir),
        (4, "v90_s0p65_w0p65", 0.90, 0.65, 0.65, workDir, resDir),
        (5, "v90_s0p80_w0p80", 0.90, 0.80, 0.80, workDir, resDir),
        (6, "v90_s0p90_w0p90", 0.90, 0.90, 0.90, workDir, resDir),
        (7, "v60_s0p60_w0p60", 0.60, 0.60, 0.60, workDir, resDir),
    ]
    rowsFlq = []
    with ProcessPoolExecutor(max_workers=min(8, numWorkers)) as ex:
        for res in ex.map(workerD1dFloquet, flqCases):
            rowsFlq.append(res)
    writeCsv(os.path.join(resDir, "d1d_floquet_contraction_summary.csv"), rowsFlq)
    print(f"[D1d-Floquet] Saved {len(rowsFlq)} operating points ({time.time() - t0:.1f}s)")
    for r in rowsFlq:
        print(
            f"  Floquet {r['label']:16s}: f={r['freq_GHz']:6.2f} GHz, T={r['period_ps']:6.2f} ps, "
            f"tau_perp={r['tau_perp_ps']:6.2f} ps, |mu_perp|={r['floquet_mult_mag']:.4f}, "
            f"dphi={r['phase_shift_deg']:+.2f} deg"
        )

    rowsVtc = runD1eVtcNullclines(workDir)
    writeCsv(os.path.join(resDir, "d1e_vtc_nullclines_potential.csv"), rowsVtc)
    print(f"[D1e-VTC] Saved {len(rowsVtc)} pts ({time.time() - t0:.1f}s)")

    print(f"[D1] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
