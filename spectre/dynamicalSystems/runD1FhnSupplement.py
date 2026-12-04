#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Spectre dynamical-atlas supplement collecting sub-Hopf traces, continuation extrema, and E_M6 grid."""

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
    if not poles:
        return math.nan, math.nan, math.nan
    cPos = [p for p in poles if p[2] > 1.0]
    dom = max(cPos, key=lambda p: p[1]) if cPos else max(poles, key=lambda p: p[1])
    return dom[1], (dom[2] if cPos else 0.0), (dom[3] if cPos else 0.5)


def parseNutasciiFirst(rawPath):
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


def analyzeCycleMetrics(t, v1, v9, vOut, fracTail=0.45):
    """Extract steady-state [min, max], frequency, THD (%), and slew crest ratio."""
    n = len(t)
    i0 = int(n * (1.0 - fracTail))
    tTail = t[i0:]
    a1 = v1[i0:]
    a9 = v9[i0:]
    aOut = vOut[i0:]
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
            frac = (mid - a1[k - 1]) / (a1[k] - a1[k - 1])
            crossings.append((k - 1, tTail[k - 1] + frac * (tTail[k] - tTail[k - 1])))
    if len(crossings) < 2:
        return v1Min, v1Max, v9Min, v9Max, voMin, voMax, 0.0, math.nan, math.nan

    tStart = crossings[-2][1]
    tEnd = crossings[-1][1]
    period = tEnd - tStart
    freq = 1.0 / period if period > 0 else 0.0

    # Interpolate one period onto 128 uniform phase samples for DFT THD and slew ratio
    numPhase = 128
    idxLo = max(0, crossings[-2][0] - 1)
    idxHi = min(len(tTail) - 1, crossings[-1][0] + 2)
    tSeg = tTail[idxLo : idxHi + 1]
    vSeg = a1[idxLo : idxHi + 1]
    if len(tSeg) < 4:
        return v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, math.nan, math.nan

    samples = []
    j = 0
    for m in range(numPhase):
        tq = tStart + (m / float(numPhase)) * period
        while j < len(tSeg) - 2 and tSeg[j + 1] < tq:
            j += 1
        dtJ = tSeg[j + 1] - tSeg[j]
        w = (tq - tSeg[j]) / dtJ if dtJ > 0 else 0.0
        samples.append(vSeg[j] + w * (vSeg[j + 1] - vSeg[j]))

    amps = []
    for kHarm in range(1, 10):
        sRe, sIm = 0.0, 0.0
        for m in range(numPhase):
            ang = -2.0 * math.pi * kHarm * m / float(numPhase)
            sRe += samples[m] * math.cos(ang)
            sIm += samples[m] * math.sin(ang)
        amps.append(math.hypot(sRe, sIm))
    thdPct = 100.0 * math.sqrt(sum(a * a for a in amps[1:])) / amps[0] if amps[0] > 1e-12 else math.nan

    # Max |dv/dt| normalized by pure-sine peak slope (pi * f * v_pp)
    dtUnif = period / float(numPhase)
    maxDv = 0.0
    for m in range(numPhase):
        dv = abs(samples[(m + 1) % numPhase] - samples[(m - 1) % numPhase]) / (2.0 * dtUnif)
        if dv > maxDv:
            maxDv = dv
    slewCrest = maxDv / (math.pi * freq * v1Pp) if (freq > 0 and v1Pp > 1e-9) else math.nan
    return v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, thdPct, slewCrest


def runDcPzAndTran(vdd, vstim, vdram, vbias, tStop, maxStep, runDir, icKick=True):
    scsDc = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vdd_val={vdd:.5f} vbias_val={vbias:.5f} vstim_val={vstim:.5f} vdram_val={vdram:.5f} vwl_val=1.25
{coreNetlistClosed}
V3 (vdd!  0) vsource dc=vdd_val type=dc
V0 (net39 0) vsource dc=vbias_val type=dc
V2 (net43 0) vsource dc=vstim_val type=dc
V1 (net5  0) vsource dc=vdram_val type=dc
V4 (net7  0) vsource dc=vwl_val type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
dc_op dc
pz_op pz
save net1 net2 net9 net8 net26
"""
    rawDc, _ = runSpectreDir(scsDc, os.path.join(runDir, "dcpz"), "dcpz", fmt="psfascii")
    dc = parseDcPsf(os.path.join(rawDc, "dc_op.dc"))
    alphaDom, omegaDom, qDom = parsePzPsf(os.path.join(rawDc, "pz_op.pz"))
    v1Eq = dc.get("net1", math.nan)
    v8Eq = dc.get("net8", math.nan)
    voEq = dc.get("net26", math.nan)

    icStr = (
        f"ic net1={min(vdd, v1Eq + 0.25 * vdd):.5f} net2={max(0.0, v1Eq - 0.25 * vdd):.5f} net9={v1Eq:.5f}"
        if (icKick and not math.isnan(v1Eq))
        else ""
    )
    scsTr = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vdd_val={vdd:.5f} vbias_val={vbias:.5f} vstim_val={vstim:.5f} vdram_val={vdram:.5f} vwl_val=1.25
{coreNetlistClosed}
V3 (vdd!  0) vsource dc=vdd_val type=dc
V0 (net39 0) vsource dc=vbias_val type=dc
V2 (net43 0) vsource dc=vstim_val type=dc
V1 (net5  0) vsource dc=vdram_val type=dc
V4 (net7  0) vsource dc=vwl_val type=dc
simulatorOptions options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
{icStr}
tr_op tran stop={tStop} maxstep={maxStep} errpreset=conservative
save net1 net2 net9 net8 net26
"""
    rawTr, _ = runSpectreDir(scsTr, os.path.join(runDir, "tran"), "tran", fmt="nutascii")
    data = parseNutasciiFirst(rawTr)
    v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, thd, slewRatio = analyzeCycleMetrics(
        data["time"], data["net1"], data["net9"], data["net26"]
    )
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "vdd_V": vdd,
        "v_stim_V": vstim,
        "v_dram_V": vdram,
        "vbias_V": vbias,
        "net1_eq_V": v1Eq,
        "net8_eq_V": v8Eq,
        "out_eq_V": voEq,
        "alpha_dom_Hz": alphaDom,
        "omega_dom_Hz": omegaDom,
        "q_dom": qDom,
        "net1_min_V": v1Min,
        "net1_max_V": v1Max,
        "net1_pp_V": v1Max - v1Min,
        "net9_min_V": v9Min,
        "net9_max_V": v9Max,
        "net9_pp_V": v9Max - v9Min,
        "out_min_V": voMin,
        "out_max_V": voMax,
        "out_pp_V": voMax - voMin,
        "f_ring_Hz": freq,
        "thd_pct": thd,
        "slew_crest_ratio": slewRatio,
    }


def runS1Traces(workDir, resDir):
    """Capture sub-Hopf damped resonator ringdown (0.078 V) and near-Hopf sine (0.095 V)."""
    for label, vdd, tStop, outStart, strobe, kickV in [
        ("s1_subhopf_damped_resonator_trace", 0.078, "12u", "0", "10n", 0.022),
        ("s1b_nearhopf_sinusoidal_trace", 0.095, "18u", "13u", "4n", 0.020),
    ]:
        vb = vdd * 5.0 / 9.0
        runDir = os.path.join(workDir, label)
        scsDc = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vb:.5f} type=dc
V2 (net43 0) vsource dc={vdd:.5f} type=dc
V1 (net5  0) vsource dc={vdd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options psfversion="1.4.0" reltol=1e-4 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
dc_op dc
pz_op pz
save net1 net2 net9 net8 net26
"""
        rawDc, _ = runSpectreDir(scsDc, os.path.join(runDir, "dc"), "dc", fmt="psfascii")
        dc = parseDcPsf(os.path.join(rawDc, "dc_op.dc"))
        alphaDom, omegaDom, qDom = parsePzPsf(os.path.join(rawDc, "pz_op.pz"))
        v1Eq = dc["net1"]
        v2Eq = dc["net2"]
        v9Eq = dc["net9"]
        print(
            f"  [{label}] VDD={vdd:.3f}V eq=({v1Eq:.5f}, {v2Eq:.5f}, {v9Eq:.5f}) "
            f"alpha={alphaDom:.2e} Hz, f={omegaDom:.2e} Hz, Q={qDom:.3f}",
            flush=True,
        )

        scsTr = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vb:.5f} type=dc
V2 (net43 0) vsource dc={vdd:.5f} type=dc
V1 (net5  0) vsource dc={vdd:.5f} type=dc
V4 (net7  0) vsource dc=1.25 type=dc
simulatorOptions options reltol=1e-5 vabstol=1e-8 iabstol=1e-14 temp=27 tnom=27 gmin=1e-12 maxnotes=0 maxwarns=0
ic net1={v1Eq + kickV:.6f} net2={v2Eq - 0.5 * kickV:.6f} net9={v9Eq - 0.5 * kickV:.6f}
tr_op tran stop={tStop} outputstart={outStart} strobeperiod={strobe} errpreset=conservative
save net1 net2 net9 net8 net26
"""
        rawTr, _ = runSpectreDir(scsTr, os.path.join(runDir, "tr"), "tr", fmt="nutascii")
        data = parseNutasciiFirst(rawTr)
        outCsv = os.path.join(resDir, f"{label}.csv")
        with open(outCsv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s", "net1_V", "net2_V", "net9_V", "net8_V", "net26_V",
                "net1_eq_V", "alpha_dom_Hz", "omega_dom_Hz", "q_dom",
            ])
            for k in range(len(data["time"])):
                writer.writerow([
                    data["time"][k], data["net1"][k], data["net2"][k], data["net9"][k],
                    data["net8"][k], data["net26"][k], v1Eq, alphaDom, omegaDom, qDom,
                ])
        shutil.rmtree(runDir, ignore_errors=True)
        print(f"  Saved {outCsv} ({len(data['time'])} pts)", flush=True)


def workerC1(task):
    idx, vdd, workDir = task
    vb = vdd * 5.0 / 9.0
    if vdd <= 0.105:
        tStop, maxStep = "22u", "25n"
    elif vdd <= 0.16:
        tStop, maxStep = "6u", "8n"
    elif vdd <= 0.26:
        tStop, maxStep = "1.2u", "2n"
    elif vdd <= 0.42:
        tStop, maxStep = "120n", "200p"
    elif vdd <= 0.60:
        tStop, maxStep = "8n", "10p"
    else:
        tStop, maxStep = "1.8n", "2p"
    return runDcPzAndTran(vdd, vdd, vdd, vb, tStop, maxStep, os.path.join(workDir, f"c1_{idx:03d}"))


def workerC2(task):
    idx, vs, workDir = task
    vdd, vd, vb = 0.90, 0.90, 0.50
    if vs < 0.14:
        tStop, maxStep = "1.5u", "5n"
    elif vs < 0.24:
        tStop, maxStep = "150n", "300p"
    elif vs < 0.34:
        tStop, maxStep = "30n", "50p"
    elif vs < 0.44:
        tStop, maxStep = "4n", "6p"
    else:
        tStop, maxStep = "1.2n", "1.5p"
    return runDcPzAndTran(vdd, vs, vd, vb, tStop, maxStep, os.path.join(workDir, f"c2_{idx:03d}"))


def workerC3(task):
    idx, vs, workDir = task
    vdd, vd, vb = 0.150, 0.150, 0.150 * 5.0 / 9.0
    tStop, maxStep = ("10u", "15n") if vs <= 0.085 else ("4u", "6n")
    return runDcPzAndTran(vdd, vs, vd, vb, tStop, maxStep, os.path.join(workDir, f"c3_{idx:03d}"))


def workerS4(task):
    idx, vdd, vs, workDir = task
    vb = vdd * 5.0 / 9.0
    if vdd <= 0.16:
        tStop, maxStep = "6u", "12n"
    elif vdd <= 0.26:
        tStop, maxStep = "1.0u", "2n"
    elif vdd <= 0.36:
        tStop, maxStep = "140n", "250p"
    else:
        tStop, maxStep = "25n", "40p"
    runDir = os.path.join(workDir, f"s4_{idx:04d}")
    scsTr = f"""simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlistClosed}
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
    rawTr, _ = runSpectreDir(scsTr, runDir, "tr", fmt="nutascii")
    data = parseNutasciiFirst(rawTr)
    v1Min, v1Max, v9Min, v9Max, voMin, voMax, freq, _, _ = analyzeCycleMetrics(
        data["time"], data["net1"], data["net9"], data["net26"]
    )
    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "vdd_V": vdd,
        "v_stim_V": vs,
        "v_dram_V": vdd,
        "ring_pp_V": v1Max - v1Min,
        "net9_pp_V": v9Max - v9Min,
        "out_pp_V": voMax - voMin,
        "out_pp_norm": (voMax - voMin) / vdd,
        "f_ring_Hz": freq,
    }


def writeDictCsv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    defaultOut = Path(__file__).resolve().parent / "workD1FhnSupplement"
    parser = argparse.ArgumentParser(description="Run Spectre FHN-atlas dynamical supplement suite.")
    parser.add_argument("--outDir", type=Path, default=defaultOut, help="Base directory for temporary runs and results/.")
    parser.add_argument("--workers", type=int, default=28, help="Parallel Spectre worker count.")
    args = parser.parse_args()

    workDir = str(args.outDir)
    resDir = os.path.join(workDir, "results")
    os.makedirs(resDir, exist_ok=True)

    t0 = time.time()
    print("[1/5] Running S1 sub-Hopf damped resonator and near-Hopf sinusoidal traces", flush=True)
    runS1Traces(workDir, resDir)

    print("[2/5] Running S2 (C.1): coupled VDD = 0.05..0.90 V extrema and harmonics", flush=True)
    vddsC1 = (
        [round(0.050 + 0.005 * k, 4) for k in range(4)]
        + [round(0.070 + 0.002 * k, 4) for k in range(26)]  # Fine grid around Hopf threshold
        + [round(0.125 + 0.005 * k, 4) for k in range(16)]
        + [round(0.220 + 0.020 * k, 4) for k in range(10)]
        + [round(0.450 + 0.050 * k, 4) for k in range(10)]
    )
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rowsC1 = list(ex.map(workerC1, [(i, v, workDir) for i, v in enumerate(vddsC1)]))
    rowsC1.sort(key=lambda r: r["vdd_V"])
    writeDictCsv(os.path.join(resDir, "s2_c1_vdd_continuation_extrema.csv"), rowsC1)
    print(f"  Saved C.1 ({len(rowsC1)} pts) in {time.time() - t0:.1f}s", flush=True)

    print("[3/5] Running S2b (C.2): nominal VDD = 0.90 V, V_stim = 0.00..0.90 V extrema", flush=True)
    vssC2 = [round(0.02 * k, 4) for k in range(46)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rowsC2 = list(ex.map(workerC2, [(i, v, workDir) for i, v in enumerate(vssC2)]))
    rowsC2.sort(key=lambda r: r["v_stim_V"])
    writeDictCsv(os.path.join(resDir, "s2b_c2_vstim_vdd0p90_extrema.csv"), rowsC2)
    print(f"  Saved C.2 ({len(rowsC2)} pts) in {time.time() - t0:.1f}s", flush=True)

    print("[4/5] Running S3 (C.3): fixed VDD = 0.15 V, V_stim = 0.00..0.15 V extrema", flush=True)
    vssC3 = [round(0.004 * k, 4) for k in range(38)] + [0.150]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rowsC3 = list(ex.map(workerC3, [(i, v, workDir) for i, v in enumerate(vssC3)]))
    rowsC3.sort(key=lambda r: r["v_stim_V"])
    writeDictCsv(os.path.join(resDir, "s3_c3_vstim_at_vdd0p15_extrema.csv"), rowsC3)
    print(f"  Saved C.3 ({len(rowsC3)} pts) in {time.time() - t0:.1f}s", flush=True)

    print("[5/5] Running S4: low-VDD (0.10..0.42 V) x V_stim (0.05..0.90 V) E_M6 / S_rail grid", flush=True)
    vddsS4 = [round(0.10 + 0.02 * k, 4) for k in range(17)]
    vssS4 = [round(0.05 + 0.05 * k, 4) for k in range(18)]
    jobsS4 = []
    idx = 0
    for vd in vddsS4:
        for vs in vssS4:
            jobsS4.append((idx, vd, vs, workDir))
            idx += 1
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rowsS4 = list(ex.map(workerS4, jobsS4))
    rowsS4.sort(key=lambda r: (r["vdd_V"], r["v_stim_V"]))
    writeDictCsv(os.path.join(resDir, "s4_low_vdd_em6_grid.csv"), rowsS4)
    print(f"Supplement runs complete in {time.time() - t0:.1f}s ({len(rowsS4)} grid pts)", flush=True)


if __name__ == "__main__":
    main()
