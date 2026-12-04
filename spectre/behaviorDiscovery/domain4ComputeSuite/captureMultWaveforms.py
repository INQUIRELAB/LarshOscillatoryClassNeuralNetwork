#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""Four-run 16 nm FinFET Spectre waveform capture for signed multiplication.

Runs the Suite 1 operating point (vDd=0.90 V, vDcBias=0.60 V, vWl=1.25 V,
vBias=0.50 V, fStim=0.8 GHz, fBl=1.1 GHz, fIf=0.30 GHz, step=10 mV, H_mix[0]
phase equalization = -13.777 deg from cal_hmix_16.csv) for four signed weight
cases with fixed xInt = +4:
  - p16: (+4) * (+4) = +16
  - p8:  (+4) * (+2) = +8
  - z0:  (+4) * ( 0) =  0
  - m16: (+4) * (-4) = -16

Outputs:
  - wf_mult_finst.csv: cycle-by-cycle Spectre (time_ns, f_inst_GHz) traces
  - wf_mult_inputs.csv: transient stim, bl, and cap0 waveforms (20 ps grid)
  - wf_mult_summary.json: runtime and spike-count summary
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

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

vDd = 0.90
vWl = 1.25
vBias = 0.50
vDcBias = 0.60
fStimGhz = 0.8
fBlGhz = 1.1
stepV = 0.010
h0PhaseDeg = -13.777  # Calibrated from cal_hmix_16.csv tone_idx=0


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


def extractCyclesStrict(tWin, vWin, minSwing: float = 0.04):
    n = len(tWin)
    if n < 20:
        return [], []
    vMaxAll, vMinAll = max(vWin), min(vWin)
    if (vMaxAll - vMinAll) < minSwing:
        return [], []
    hyst = max(0.08, 0.25 * (vMaxAll - vMinAll))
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

    tRise = []
    pPtr = 0
    for viIdx in valleysI:
        while pPtr < len(peaksI) and peaksI[pPtr] <= viIdx:
            pPtr += 1
        if pPtr >= len(peaksI):
            break
        piIdx = peaksI[pPtr]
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

    tFr, fInst = [], []
    for k in range(len(tRise) - 1):
        dtC = tRise[k + 1] - tRise[k]
        if dtC > 1e-13:
            tFr.append(0.5 * (tRise[k] + tRise[k + 1]))
            fInst.append(1.0 / (dtC * 1e9))
    return tFr, fInst


def runCase(args):
    label, xInt, wInt, workRoot = args
    leadRad = -math.radians(h0PhaseDeg)
    ax = xInt * stepV
    aw = wInt * stepV
    termsSt = [(fStimGhz, ax, 0.0)]
    termsBl = [(fBlGhz, aw * math.cos(leadRad), -aw * math.sin(leadRad))]
    sd = os.path.join(workRoot, f"wf_{label}")
    os.makedirs(sd, exist_ok=True)
    scs = "\n".join(
        [
            f"// Behavioral Mult Waveform | {label} x={xInt} w={wInt}",
            "simulator lang=spectre",
            "global 0",
            "parameters temperature=27",
            pdkInclude,
            subcktDef,
            f"V_VDD  (vdd_r 0) vsource dc={vDd:.4f} type=dc",
            f"V_BIAS (vbias 0) vsource dc={vBias:.4f} type=dc",
            f"V_WL   (wl 0)    vsource dc={vWl:.4f} type=dc",
            f"V_ST0  (st_0 0)  vsource type=pulse val0=0 val1={vDcBias:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
            f"V_BL0  (bl_0 0)  vsource dc={vDcBias:.4f} type=dc",
        ]
        + buildToneChain("ST", "st_0", "stim", termsSt)
        + buildToneChain("BL", "bl_0", "bl", termsBl)
        + [
            "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
            "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
            "save stim bl cap0 vout",
            'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
            "tran tran stop=14n skipdc=yes maxstep=0.5p outputstart=4n strobeperiod=0.5p annotate=no maxiters=5",
        ]
    )
    scsPath = os.path.join(sd, "sim.scs")
    with open(scsPath, "w", encoding="utf-8", newline="\n") as f:
        f.write(scs)
    proc = subprocess.run(
        ["spectre", "-format", "nutascii", "sim.scs", "=log", "sim.log"],
        cwd=sd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Spectre failed for {label}: {proc.stderr[-500:]}")
    rawPath = os.path.join(sd, "sim.raw")

    out = None
    for sig in iterNutasciiBlocks(rawPath):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.0e-9, 14.0e-9, 0.5e-12)
        tFr, fInst = extractCyclesStrict(tu, vu, minSwing=0.04)
        ti, vSt = resampleUniform(sig["time"], sig["stim"], 4.0e-9, 14.0e-9, 20.0e-12)
        _, vBl = resampleUniform(sig["time"], sig["bl"], 4.0e-9, 14.0e-9, 20.0e-12)
        _, vCap = resampleUniform(sig["time"], sig["cap0"], 4.0e-9, 14.0e-9, 20.0e-12)
        out = {
            "label": label,
            "x_int": xInt,
            "w_int": wInt,
            "t_fr_ns": [round(t * 1e9, 6) for t in tFr],
            "f_inst_GHz": [round(fv, 6) for fv in fInst],
            "t_in_ns": [round(t * 1e9, 4) for t in ti],
            "v_stim_V": [round(v, 6) for v in vSt],
            "v_bl_V": [round(v, 6) for v in vBl],
            "v_cap_V": [round(v, 6) for v in vCap],
        }
    shutil.rmtree(sd, ignore_errors=True)
    return out


def main():
    scriptDir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Capture 4-quadrant multiplication waveforms with Spectre")
    ap.add_argument("--outDir", "--out-dir", dest="outDir", default=os.path.join(scriptDir, "wf_out"))
    ap.add_argument("--workRoot", "--work-root", dest="workRoot", default=os.path.join(os.getcwd(), "tmp_wf_cap"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    shutil.rmtree(args.workRoot, ignore_errors=True)
    os.makedirs(args.workRoot, exist_ok=True)
    os.makedirs(args.outDir, exist_ok=True)

    cases = [
        ("p16", 4, 4, args.workRoot),
        ("p8", 4, 2, args.workRoot),
        ("z0", 4, 0, args.workRoot),
        ("m16", 4, -4, args.workRoot),
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(runCase, cases))

    with open(os.path.join(args.outDir, "wf_mult_finst.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "x_int", "w_int", "prod_int", "time_ns", "f_inst_GHz"])
        for r in results:
            prod = r["x_int"] * r["w_int"]
            for tn, fi in zip(r["t_fr_ns"], r["f_inst_GHz"]):
                w.writerow([r["label"], r["x_int"], r["w_int"], prod, tn, fi])

    with open(os.path.join(args.outDir, "wf_mult_inputs.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "x_int", "w_int", "time_ns", "v_stim_V", "v_bl_V", "v_cap_V"])
        for r in results:
            for tn, vs, vb, vc in zip(r["t_in_ns"], r["v_stim_V"], r["v_bl_V"], r["v_cap_V"]):
                w.writerow([r["label"], r["x_int"], r["w_int"], tn, vs, vb, vc])

    summary = {
        "runtime_s": round(time.time() - t0, 2),
        "cases": [
            {"case": r["label"], "x_int": r["x_int"], "w_int": r["w_int"], "n_spikes": len(r["f_inst_GHz"])}
            for r in results
        ],
    }
    with open(os.path.join(args.outDir, "wf_mult_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    shutil.rmtree(args.workRoot, ignore_errors=True)
    print(f"Done in {summary['runtime_s']}s | {summary['cases']}", flush=True)


if __name__ == "__main__":
    main()
