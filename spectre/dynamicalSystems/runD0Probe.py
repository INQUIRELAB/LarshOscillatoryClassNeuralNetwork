#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Stage D0 Spectre verification probe for Hopf location, QZ poles, and ring vs. output threshold."""

import argparse
import glob
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

pdkModelPath = os.environ.get(
    "TSMC_N16_PDK_MODEL",
    os.environ.get(
        "TSMC_N16_PDK_INCLUDE",
        "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs",
    ),
)
pdkInclude = f'include "{pdkModelPath}" section=TTMacro_MOS_MOSCAP'


def runSpectre(workDir, scsText, name, fmt="psfascii"):
    scsPath = os.path.join(workDir, f"{name}.scs")
    logPath = os.path.join(workDir, f"{name}.log")
    rawPath = os.path.join(workDir, f"{name}.raw")
    if os.path.exists(rawPath):
        if os.path.isdir(rawPath):
            shutil.rmtree(rawPath)
        else:
            os.remove(rawPath)
    with open(scsPath, "w", encoding="utf-8") as f:
        f.write(scsText)
    cmd = ["spectre", "-format", fmt, scsPath, "=log", logPath]
    proc = subprocess.run(cmd, cwd=workDir, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[ERROR] spectre {name} rc={proc.returncode}")
        if os.path.exists(logPath):
            with open(logPath, "r", encoding="utf-8", errors="replace") as lf:
                print(lf.read()[-2000:])
        sys.exit(1)
    return rawPath, logPath


def parsePz(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    poles = []
    for name, r, im, q in re.findall(
        r'"(Pole_\d+)" "PoleAndQ" \(\s*\(([0-9eE.+-]+) ([0-9eE.+-]+)\)\s*([0-9eE.+-]+)',
        txt,
    ):
        poles.append((name, float(r), float(im), float(q)))
    return poles


def parseDc(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    vals = {}
    for k, v in re.findall(r'"([^"]+)" "V" ([0-9eE.+-]+)', txt):
        vals[k] = float(v)
    return vals


def buildHopf2dDeck():
    return f"""// D0.1: 2D corner Hopf check
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vdd_val=0.90 vbias_val=0.50 vstim_val=0.00 vdram_val=0.00 vwl_val=1.25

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

V3 (vdd!  0) vsource dc=vdd_val type=dc
V0 (net39 0) vsource dc=vbias_val type=dc
V2 (net43 0) vsource dc=vstim_val type=dc
V1 (net5  0) vsource dc=vdram_val type=dc
V4 (net7  0) vsource dc=vwl_val type=dc

simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1

sw_dram sweep param=vdram_val values=[0.00 0.05 0.10 0.15 0.20 0.30 0.90] {{
    sw_stim sweep param=vstim_val values=[-0.10 0.00 0.05 0.10 0.20 0.30 0.40] {{
        dc_op dc
        pz_op pz
    }}
}}
save net1 net2 net9 net8 net10 net26 net15 net4
"""


def buildVddDeck():
    return f"""// D0.2: Low-VDD Hopf threshold
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vdd_val=0.10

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

V3 (vdd!  0) vsource dc=vdd_val type=dc
V0 (net39 0) vsource dc=vdd_val*0.5556 type=dc
V2 (net43 0) vsource dc=vdd_val type=dc
V1 (net5  0) vsource dc=vdd_val type=dc
V4 (net7  0) vsource dc=1.25 type=dc

simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1

sw_vdd sweep param=vdd_val values=[0.04 0.06 0.08 0.10 0.12 0.15 0.20 0.30 0.60 0.90] {{
    dc_op dc
    pz_op pz
}}
save net1 net8 net26
"""


def buildLowTranDeck():
    return f"""// D0.3: Long tran at low Vstim to inspect internal ring vs output spike threshold
simulator lang=spectre
global 0 vdd!
parameters temperature=27
{pdkInclude}
parameters vstim_val=0.20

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

V3 (vdd!  0) vsource dc=0.90 type=dc
V0 (net39 0) vsource dc=0.50 type=dc
V2 (net43 0) vsource dc=vstim_val type=dc
V1 (net5  0) vsource dc=0.90 type=dc
V4 (net7  0) vsource dc=1.25 type=dc

ic net1=0.60 net2=0.50 net9=0.70 net8=0.30 net4=0.90 net26=0.0
simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-12 rforce=1

sw_low sweep param=vstim_val values=[0.15 0.20 0.25 0.30 0.34 0.38 0.42] {{
    tran_op tran stop=40n skipdc=yes maxstep=20p outputstart=20n annotate=no
}}
save net1 net9 net8 net26 V3:p
"""


def main():
    defaultWork = Path(__file__).resolve().parent / "workD0Probe"
    parser = argparse.ArgumentParser(description="Run Stage D0 Spectre Hopf and transient probes.")
    parser.add_argument("--workDir", type=Path, default=defaultWork, help="Scratch directory for Spectre runs.")
    args = parser.parse_args()

    workDir = str(args.workDir)
    os.makedirs(workDir, exist_ok=True)

    # 1. Hopf crossing probe across (V_dram, V_stim) at VDD = 0.90 V
    rawPath, _ = runSpectre(workDir, buildHopf2dDeck(), "d0_hopf_2d")
    drams = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.90]
    stims = [-0.10, 0.00, 0.05, 0.10, 0.20, 0.30, 0.40]
    pzFiles = sorted(glob.glob(os.path.join(rawPath, "*_pz_op.pz")))
    print("D0.1: 2D (V_dram x V_stim) QZ poles at VDD = 0.90 V")
    for idx, fPath in enumerate(pzFiles):
        dVal = drams[idx // len(stims)]
        sVal = stims[idx % len(stims)]
        dc = parseDc(fPath.replace("_pz_op.pz", "_dc_op.dc"))
        poles = parsePz(fPath)
        complexPoles = [p for p in poles if abs(p[2]) > 1.0]
        dom = max(complexPoles, key=lambda p: p[1]) if complexPoles else max(poles, key=lambda p: p[1])
        maxReal = max(p[1] for p in poles)
        state = "UNSTABLE" if maxReal > 0 else "STABLE  "
        if dVal in (0.00, 0.05, 0.10, 0.20, 0.90):
            print(
                f"  Vdram={dVal:.2f} Vstim={sVal:+.2f} | {state} | n1={dc['net1']:.4f} n8={dc['net8']:.4f} "
                f"dV={0.9 - dc['net8']:.4f} | dom=({dom[1]:+.2e}, j*{abs(dom[2]):.2e} Hz) Q={dom[3]:+.2f}"
            )

    # 2. VDD sweep at (V_stim = VDD, V_dram = VDD) for minimum VDD Hopf point
    rawVdd, _ = runSpectre(workDir, buildVddDeck(), "d0_vdd_hopf")
    vdds = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.60, 0.90]
    print("\nD0.2: VDD scaling (Vstim = Vdram = VDD) QZ poles")
    for idx, fPath in enumerate(sorted(glob.glob(os.path.join(rawVdd, "*_pz_op.pz")))):
        v = vdds[idx]
        dc = parseDc(fPath.replace("_pz_op.pz", "_dc_op.dc"))
        poles = parsePz(fPath)
        complexPoles = [p for p in poles if abs(p[2]) > 1.0]
        dom = max(complexPoles, key=lambda p: p[1]) if complexPoles else max(poles, key=lambda p: p[1])
        maxReal = max(p[1] for p in poles)
        state = "UNSTABLE" if maxReal > 0 else "STABLE  "
        print(
            f"  VDD={v:.2f}V | {state} | n1={dc['net1']:.4f} n8={dc['net8']:.4f} "
            f"| dom=({dom[1]:+.2e}, j*{abs(dom[2]):.2e} Hz) Q={dom[3]:+.2f}"
        )

    # 3. Long transient (20..40 ns) separating internal ring oscillation from output emission
    rawLow, _ = runSpectre(workDir, buildLowTranDeck(), "d0_lowtran", fmt="nutascii")
    print("\nD0.3: Long tran (20..40 ns) internal ring vs output swing (VDD=0.90, Vdram=0.90)")
    with open(rawLow, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    blocks = txt.split("Plotname:")[1:]
    vList = [0.15, 0.20, 0.25, 0.30, 0.34, 0.38, 0.42]
    for bi, blk in enumerate(blocks):
        lines = blk.splitlines()
        varNames = []
        inVars = False
        inVals = False
        cols = []
        buf = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if not inVals:
                if s.startswith("Variables:"):
                    inVars = True
                    parts = s.split("Variables:", 1)[1].strip().split()
                    if len(parts) >= 2:
                        varNames.append(parts[1])
                elif s.startswith("Values:"):
                    inVars = False
                    inVals = True
                    cols = [[] for _ in varNames]
                elif inVars:
                    parts = s.split()
                    if len(parts) >= 2:
                        varNames.append(parts[1])
            else:
                if s.startswith("Title:") or s.startswith("Date:"):
                    continue
                toks = s.split()
                if len(buf) == 0:
                    toks = toks[1:]
                buf.extend(float(x) for x in toks)
                if len(buf) >= len(varNames):
                    for j in range(len(varNames)):
                        cols[j].append(buf[j])
                    buf = buf[len(varNames):]
        data = {name: cols[j] for j, name in enumerate(varNames)}
        t = data["time"]
        n9 = data["net9"]
        n8 = data["net8"]
        n26 = data["net26"]
        pAvg = -sum(data["V3:p"]) / len(data["V3:p"]) * 0.90
        mid9 = 0.5 * (min(n9) + max(n9))
        cr9 = (
            sum(1 for k in range(1, len(n9)) if n9[k - 1] < mid9 <= n9[k])
            if (max(n9) - min(n9)) > 1e-3
            else 0
        )
        fRing = cr9 / (t[-1] - t[0]) * 1e-9
        print(
            f"  Vstim={vList[bi]:.2f}V | net9=[{min(n9):.4f}, {max(n9):.4f}] (pp={1e3 * (max(n9) - min(n9)):6.1f}mV) "
            f"| net8_mean={sum(n8) / len(n8):.4f}V | f_ring={fRing:6.3f} GHz "
            f"| net26=[{min(n26):.4f}, {max(n26):.4f}] (pp={1e3 * (max(n26) - min(n26)):6.1f}mV) | P={pAvg * 1e6:7.3f} uW"
        )


if __name__ == "__main__":
    main()
