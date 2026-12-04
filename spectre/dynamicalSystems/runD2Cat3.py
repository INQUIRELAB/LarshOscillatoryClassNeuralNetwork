#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Stage D2 (Category 3) Spectre driving-force, branch-current, and phase-space suite.

Saves uniform 0.05 ps to 0.20 ps strobe waveforms (all 8 internal node voltages,
13 MOSFET drain currents M0:d..M12:d, and V3:p) across 8 canonical operating points
using Python 3.9+ stdlib only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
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

saveSignals = [
    "time",
    "net1", "net2", "net9", "net8", "net10", "net26", "net15", "net4", "net43",
    "V3:p",
    "M0:d", "M1:d", "M2:d", "M3:d", "M4:d", "M5:d",
    "M6:d", "M7:d", "M8:d", "M9:d", "M10:d", "M11:d", "M12:d",
]


def parseNutascii(rawPath):
    with open(rawPath, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    blk = txt.split("Plotname:")[1]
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


def runCase(task):
    label, vdd, vstim, vdram, vbias, mode, workDir, resDir = task
    runDir = os.path.join(workDir, f"tmp_{label}")
    os.makedirs(runDir, exist_ok=True)
    if mode == "startup":
        # eDRAM write 0.2..1.0 ns, idle standby 1.0..2.0 ns, stimulus on at 2.0 ns
        v2Src = f"V2 (net43 0) vsource type=pulse val0=0 val1={vstim:.5f} delay=2.0n rise=5p fall=5p width=10n period=100n"
        v4Src = "V4 (net7  0) vsource type=pulse val0=0 val1=1.25 delay=0.2n rise=5p fall=5p width=0.8n period=100n"
        icLine = f"ic net1={vdd:.4f} net2={vdd - 0.01:.4f} net9={vdd - 0.02:.4f} net8={vdd - 0.05:.4f} net10=0 net4=0 net15=0 net26=0"
        tStop, tOut, strobe, mStep = "2.35n", "1.98n", "0.10p", "0.10p"
    else:
        # eDRAM write 0.2..1.0 ns, stimulus on at 1.2 ns; capture steady-state limit cycle
        v2Src = f"V2 (net43 0) vsource type=pulse val0=0 val1={vstim:.5f} delay=1.2n rise=5p fall=5p width=20n period=100n"
        v4Src = "V4 (net7  0) vsource type=pulse val0=0 val1=1.25 delay=0.2n rise=5p fall=5p width=0.8n period=100n"
        icLine = "ic net1=0 net2=0.1 net9=0 net8=0 net10=0 net4=0 net15=0 net26=0"
        if vstim <= 0.36:
            # ~4.3 GHz (period ~232 ps): capture 1.6 ns (~7 cycles) at 0.20 ps strobe
            tStop, tOut, strobe, mStep = "9.6n", "8.0n", "0.20p", "0.20p"
        elif vstim <= 0.45 or vdd <= 0.65:
            # ~14-20 GHz (period ~50-70 ps): capture 500 ps (~8-10 cycles) at 0.05 ps strobe
            tStop, tOut, strobe, mStep = "4.5n", "4.0n", "0.05p", "0.05p"
        else:
            # ~47-66 GHz (period ~15-21 ps): capture 200 ps (~10-13 cycles) at 0.05 ps strobe
            tStop, tOut, strobe, mStep = "3.2n", "3.0n", "0.05p", "0.05p"

    saveLine = " ".join(s for s in saveSignals if s != "time")
    scs = f"""// D2 Category 3 Driving-Force & Geometry: {label}
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
{coreNetlist}
V3 (vdd!  0) vsource dc={vdd:.5f} type=dc
V0 (net39 0) vsource dc={vbias:.5f} type=dc
V1 (net5  0) vsource dc={vdram:.5f} type=dc
{v4Src}
{v2Src}
{icLine}
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=0 maxwarns=0
tran_op tran stop={tStop} skipdc=yes maxstep={mStep} strobeperiod={strobe} outputstart={tOut} annotate=no maxiters=5
save {saveLine}
"""
    scsPath = os.path.join(runDir, "sim.scs")
    logPath = os.path.join(runDir, "sim.log")
    rawPath = os.path.join(runDir, "sim.raw")
    with open(scsPath, "w", encoding="utf-8") as f:
        f.write(scs)
    proc = subprocess.run(
        ["spectre", "-format", "nutascii", scsPath, "=log", logPath],
        cwd=runDir,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
            tail = lf.read()[-1200:]
        raise RuntimeError(f"D2 {label} failed:\n{tail}")

    data = parseNutascii(rawPath)
    outCsv = os.path.join(resDir, f"cat3_{label}.csv")
    numPts = len(data["time"])
    with open(outCsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(saveSignals)
        for k in range(numPts):
            writer.writerow([f"{data[s][k]:.9e}" for s in saveSignals])

    t = data["time"]
    n1, n2, n26 = data["net1"], data["net2"], data["net26"]
    iM0 = [-x for x in data["M0:d"]]
    iM1 = data["M1:d"]
    iM6 = [-x for x in data["M6:d"]]
    iM7 = data["M7:d"]
    iShootOut = [min(max(a, 0.0), max(b, 0.0)) for a, b in zip(iM6, iM7)]
    iShootS1 = [min(max(a, 0.0), max(b, 0.0)) for a, b in zip(iM0, iM1)]
    pVddUw = -sum(data["V3:p"]) / numPts * vdd * 1e6
    pShootOutUw = sum(iShootOut) / numPts * vdd * 1e6
    pShootS1Uw = sum(iShootS1) / numPts * vdd * 1e6

    mid1 = 0.5 * (max(n1) + min(n1))
    crossings = []
    for k in range(1, numPts):
        if n1[k - 1] < mid1 <= n1[k]:
            frac = (mid1 - n1[k - 1]) / (n1[k] - n1[k - 1] + 1e-30)
            crossings.append(t[k - 1] + frac * (t[k] - t[k - 1]))
    fGhz = (
        1e-9 / (sum(crossings[k] - crossings[k - 1] for k in range(1, len(crossings))) / (len(crossings) - 1))
        if len(crossings) >= 2
        else 0.0
    )

    cEffs = []
    for k in range(1, numPts - 1):
        dv = (n2[k + 1] - n2[k - 1]) / (t[k + 1] - t[k - 1])
        iNet = iM0[k] - iM1[k]
        if abs(dv) > 1e10 and dv * iNet > 0:
            cEffs.append(iNet / dv)
    cEffs.sort()
    cEffFf = cEffs[len(cEffs) // 2] * 1e15 if cEffs else math.nan

    shutil.rmtree(runDir, ignore_errors=True)
    return {
        "label": label,
        "vdd_V": vdd,
        "v_stim_V": vstim,
        "v_dram_V": vdram,
        "vbias_V": vbias,
        "n_pts": numPts,
        "dt_ps": (t[1] - t[0]) * 1e12,
        "freq_GHz": fGhz,
        "ring_pp_V": max(n1) - min(n1),
        "out_min_V": min(n26),
        "out_max_V": max(n26),
        "out_pp_V": max(n26) - min(n26),
        "p_total_uW": pVddUw,
        "p_shoot_out_uW": pShootOutUw,
        "p_shoot_s1_uW": pShootS1Uw,
        "i_m0_peak_uA": max(iM0) * 1e6,
        "i_m1_peak_uA": max(iM1) * 1e6,
        "i_m6_peak_uA": max(iM6) * 1e6,
        "i_m7_peak_uA": max(iM7) * 1e6,
        "i_m10_mean_uA": sum(data["M10:d"]) / numPts * 1e6,
        "c_eff_net2_fF": cEffFf,
    }


def main():
    defaultOut = Path(__file__).resolve().parent / "workD2Cat3"
    parser = argparse.ArgumentParser(description="Run Stage D2 fine-strobe Spectre branch-current suite.")
    parser.add_argument("--outDir", type=Path, default=defaultOut, help="Base directory for temporary runs and results/.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel Spectre worker count.")
    args = parser.parse_args()

    workDir = str(args.outDir)
    resDir = os.path.join(workDir, "results")
    os.makedirs(resDir, exist_ok=True)

    t0 = time.time()
    baseCases = [
        ("v90_s0p90_w0p90_vb0p50", 0.90, 0.90, 0.90, 0.50, "steady"),
        ("v90_s0p65_w0p65_vb0p50", 0.90, 0.65, 0.65, 0.50, "steady"),
        ("v90_s0p42_w0p90_vb0p50", 0.90, 0.42, 0.90, 0.50, "steady"),
        ("v90_s0p34_w0p90_vb0p50", 0.90, 0.34, 0.90, 0.50, "steady"),
        ("v60_s0p60_w0p60_vb0p333", 0.60, 0.60, 0.60, 0.60 * 5.0 / 9.0, "steady"),
        ("v90_s0p90_w0p90_vb0p40", 0.90, 0.90, 0.90, 0.40, "steady"),
        ("v90_s0p90_w0p90_vb0p60", 0.90, 0.90, 0.90, 0.60, "steady"),
        ("v90_s0p90_w0p90_startup", 0.90, 0.90, 0.90, 0.50, "startup"),
    ]
    tasks = [(*c, workDir, resDir) for c in baseCases]
    print(f"[D2] Running {len(tasks)} Category 3 Spectre cases in parallel...")
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        for res in ex.map(runCase, tasks):
            rows.append(res)
            print(
                f"  {res['label']:24s}: {res['n_pts']:5d} pts @ {res['dt_ps']:.2f}ps | "
                f"f={res['freq_GHz']:5.2f} GHz | Vout=[{res['out_min_V']:+.3f},{res['out_max_V']:+.3f}]V | "
                f"P={res['p_total_uW']:5.2f}uW (M6/7 shoot={res['p_shoot_out_uW']:.2f}uW) | Ceff={res['c_eff_net2_fF']:.3f}fF"
            )
    with open(os.path.join(resDir, "d2_cat3_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[D2] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
