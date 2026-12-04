#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Extract 16nm FinFET typical-typical (TT) reference data locally using Cadence
Spectre for calibrating the ``16nmFINFET`` compact process model:
  1. Isolated NMOS (``nch_svt_mac``, l=16n, nfin=2, w=58n) DC Ids(Vgs, Vds, Vsb)
  2. Isolated PMOS (``pch_svt_mac``, l=16n, nfin=2, w=58n) DC Isd(Vsg, Vsd)
  3. Seven full 8-node transient reference waveforms spanning VDD = 0.40..0.90 V

Requires a local, licensed Cadence Spectre installation on ``PATH`` and the
TSMC N16ADFP SPICE model include file pointed to by ``TSMC_N16_PDK_INCLUDE``.
Writes compact CSV outputs into ``calibration/referenceData/`` and cleans up
temporary Spectre netlists and raw files in the scratch directory.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List

defaultModelInclude = (
    "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs"
)
localDir = os.path.dirname(os.path.abspath(__file__))
defaultRefDir = os.path.join(localDir, "referenceData")


def getModelIncludePath(explicitPath: str | None = None) -> str:
    """Resolve the TSMC N16ADFP model include path from CLI or environment."""
    path = explicitPath or os.environ.get("TSMC_N16_PDK_INCLUDE", defaultModelInclude)
    if "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>" in path:
        raise RuntimeError(
            "TSMC_N16_PDK_INCLUDE is not configured. Set TSMC_N16_PDK_INCLUDE "
            "or pass --model-include pointing to your licensed "
            "n16adfp_spice_model_v1d0_usage.scs file."
        )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Spectre model include file not found: {path}")
    return path


def parseNutascii(path: str) -> List[Dict[str, List[float]]]:
    """Parse a Spectre nutascii output file into a list of {varName: [floats]} blocks."""
    blocks: List[Dict[str, List[float]]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    idx = 0
    numLines = len(lines)
    while idx < numLines:
        line = lines[idx]
        if line.startswith("No. Variables:"):
            numVars = int(line.split(":")[1].strip())
            idx += 1
            numPts = int(lines[idx].split(":")[1].strip())
            idx += 1
            varNames: List[str] = []
            while idx < numLines and not lines[idx].startswith("Variables:"):
                idx += 1
            first = lines[idx].split("Variables:", 1)[1].strip()
            if first:
                parts = first.split()
                varNames.append(parts[1])
            idx += 1
            while len(varNames) < numVars and idx < numLines:
                parts = lines[idx].strip().split()
                if len(parts) >= 2:
                    varNames.append(parts[1])
                idx += 1
            while idx < numLines and not lines[idx].startswith("Values:"):
                idx += 1
            idx += 1
            data: Dict[str, List[float]] = {vn: [] for vn in varNames}
            ptCount = 0
            while ptCount < numPts and idx < numLines:
                firstTokens = lines[idx].strip().split()
                if not firstTokens:
                    idx += 1
                    continue
                vals = list(firstTokens[1:])
                idx += 1
                while len(vals) < numVars and idx < numLines:
                    vals.extend(lines[idx].strip().split())
                    idx += 1
                for vn, vs in zip(varNames, vals):
                    data[vn].append(float(vs))
                ptCount += 1
            blocks.append(data)
        else:
            idx += 1
    return blocks


def runSpectre(workDir: str, scsName: str, scsText: str, spectreBin: str = "spectre") -> str:
    """Write a Spectre netlist, run Spectre locally in nutascii mode, and return raw path."""
    scsPath = os.path.join(workDir, scsName)
    rawName = scsName.replace(".scs", ".raw")
    logName = scsName.replace(".scs", ".log")
    with open(scsPath, "w", encoding="utf-8") as f:
        f.write(scsText)
    proc = subprocess.run(
        [spectreBin, "-format", "nutascii", scsName, "=log", logName],
        cwd=workDir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Spectre failed on {scsName}:\n{proc.stderr}")
    return os.path.join(workDir, rawName)


def extractNmosIv(workDir: str, outDir: str, modelInc: str, spectreBin: str = "spectre") -> None:
    """Extract isolated NMOS DC Ids(Vsb, Vgs, Vds) at 27 C (TT corner)."""
    vsbList = [0.0, 0.15, 0.30, 0.45]
    rows = []
    for vsb in vsbList:
        scs = f"""// NMOS DC I-V characterization
simulator lang=spectre
global 0
parameters temperature=27 vgs_p=0.0 vds_p=0.0 vsb_p={vsb:.4f}
include "{modelInc}" section=TTMacro_MOS_MOSCAP

M0 (d g s 0) nch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
Vs (s 0) vsource dc=vsb_p type=dc
Vg (g s) vsource dc=vgs_p type=dc
Vd (d s) vsource dc=vds_p type=dc

simulatorOptions options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-13
sw_vgs sweep param=vgs_p start=0.0 stop=0.90 step=0.05 {{
    dc_vds dc param=vds_p start=0.0 stop=0.90 step=0.05
}}
save Vd:p
"""
        raw = runSpectre(workDir, f"nmos_iv_{int(round(vsb * 1000))}mV.scs", scs, spectreBin)
        blocks = parseNutascii(raw)
        for idxG, blk in enumerate(blocks):
            vgs = round(0.05 * idxG, 4)
            vdsArr = blk["vds_p"]
            idArr = [-x for x in blk["Vd:p"]]
            for vds, ids in zip(vdsArr, idArr):
                rows.append((vsb, vgs, round(vds, 4), ids))

    outPath = os.path.join(outDir, "nmos_iv_tt.csv")
    with open(outPath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vsb_V", "vgs_V", "vds_V", "ids_A"])
        writer.writerows(rows)
    print(f"NMOS I-V extracted: {len(rows)} pts -> {outPath}")


def extractPmosIv(workDir: str, outDir: str, modelInc: str, spectreBin: str = "spectre") -> None:
    """Extract isolated PMOS DC Isd(Vbs=0, Vsg, Vsd) at 27 C (TT corner)."""
    scs = f"""// PMOS DC I-V characterization
simulator lang=spectre
global 0
parameters temperature=27 vsg_p=0.0 vsd_p=0.0
include "{modelInc}" section=TTMacro_MOS_MOSCAP

M0 (d g s s) pch_svt_mac l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n
Vs (s 0) vsource dc=0.90 type=dc
Vg (s g) vsource dc=vsg_p type=dc
Vd (s d) vsource dc=vsd_p type=dc

simulatorOptions options reltol=1e-4 vabstol=1e-7 iabstol=1e-13 temp=27 tnom=27 gmin=1e-13
sw_vsg sweep param=vsg_p start=0.0 stop=0.90 step=0.05 {{
    dc_vsd dc param=vsd_p start=0.0 stop=0.90 step=0.05
}}
save Vd:p
"""
    raw = runSpectre(workDir, "pmos_iv.scs", scs, spectreBin)
    blocks = parseNutascii(raw)
    rows = []
    for idxG, blk in enumerate(blocks):
        vsg = round(0.05 * idxG, 4)
        vsdArr = blk["vsd_p"]
        # Vd:p measures current into the positive source terminal (s), so Isd = -Vd:p.
        idArr = [-x for x in blk["Vd:p"]]
        for vsd, isd in zip(vsdArr, idArr):
            rows.append((0.0, vsg, round(vsd, 4), isd))

    outPath = os.path.join(outDir, "pmos_iv_tt.csv")
    with open(outPath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vbs_V", "vsg_V", "vsd_V", "isd_A"])
        writer.writerows(rows)
    print(f"PMOS I-V extracted: {len(rows)} pts -> {outPath}")


def extractRefWaveforms(workDir: str, outDir: str, modelInc: str, spectreBin: str = "spectre") -> None:
    """Extract seven full 8-node Larsh neuron transient reference waveforms."""
    cases = [
        ("vdd0p90_s0p90_w0p90", 0.90, 0.90, 0.90, 0.5000),
        ("vdd0p90_s0p90_w0p60", 0.90, 0.90, 0.60, 0.5000),
        ("vdd0p90_s0p55_w0p90", 0.90, 0.55, 0.90, 0.5000),
        ("vdd0p70_s0p70_w0p70", 0.70, 0.70, 0.70, 0.3889),
        ("vdd0p60_s0p80_w0p80", 0.60, 0.80, 0.80, 0.3333),
        ("vdd0p50_s0p80_w0p80", 0.50, 0.80, 0.80, 0.2778),
        ("vdd0p40_s0p80_w0p80", 0.40, 0.80, 0.80, 0.2222),
    ]
    cols = [
        "time", "net1", "net2", "net9", "net8", "net10",
        "net26", "net15", "net4", "net43", "net7", "net5", "V3:p",
    ]
    for name, vdd, vstim, vdram, vbias in cases:
        scs = f"""// Reference 8-node waveform: {name}
// net10 is the series-stacked tail mid-node between M10 and M12.
simulator lang=spectre
global 0 vdd!
parameters temperature=27
include "{modelInc}" section=TTMacro_MOS_MOSCAP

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

V3 (vdd!  0) vsource dc={vdd:.4f} type=dc
V0 (net39 0) vsource dc={vbias:.4f} type=dc
V1 (net5  0) vsource dc={vdram:.4f} type=dc
V4 (net7  0) vsource type=pulse val0=0 val1=1.25 delay=1n rise=10p fall=10p width=2n period=100n
V2 (net43 0) vsource type=pulse val0=0 val1={vstim:.4f} delay=5n rise=10p fall=10p width=5n period=100n

ic net1=0 net2=0 net9=0 net8=0 net10=0 net4=0 net15=0 net26=0

simulatorOptions options psfversion="1.4.0" reltol=1e-3 vabstol=1e-6 \\
    iabstol=1e-12 temp=27 tnom=27 gmin=1e-12 rforce=1 maxnotes=5 maxwarns=5
tran tran stop=12n skipdc=yes maxstep=10p annotate=no maxiters=5
save net1 net2 net9 net8 net10 net26 net15 net4 net43 net7 net5 V3:p
"""
        raw = runSpectre(workDir, f"wf_{name}.scs", scs, spectreBin)
        blk = parseNutascii(raw)[0]
        outPath = os.path.join(outDir, f"wf_{name}.csv")
        with open(outPath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for row in zip(*(blk[c] for c in cols)):
                writer.writerow(row)
        print(f"Waveform {name}: {len(blk['time'])} pts -> {outPath}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local Cadence Spectre extraction for 16nm FinFET calibration data."
    )
    parser.add_argument(
        "--model-include",
        default=None,
        help=(
            "Path to licensed TSMC N16ADFP SPICE model include file "
            "(defaults to TSMC_N16_PDK_INCLUDE environment variable)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=defaultRefDir,
        help="Destination directory for extracted CSV files (default: calibration/referenceData).",
    )
    parser.add_argument(
        "--spectre-bin",
        default="spectre",
        help="Spectre executable name or path (default: spectre).",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Retain the temporary Spectre run directory after extraction.",
    )
    args = parser.parse_args()

    modelInc = getModelIncludePath(args.model_include)
    if shutil.which(args.spectre_bin) is None and not os.path.isfile(args.spectre_bin):
        print(f"Spectre executable not found: {args.spectre_bin}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    workDir = tempfile.mkdtemp(prefix="larsh_spectre_cal_")
    try:
        print(f"Running local Spectre extraction into {args.out_dir} (scratch: {workDir})...")
        extractNmosIv(workDir, args.out_dir, modelInc, args.spectre_bin)
        extractPmosIv(workDir, args.out_dir, modelInc, args.spectre_bin)
        extractRefWaveforms(workDir, args.out_dir, modelInc, args.spectre_bin)
    finally:
        if not args.keep_work_dir:
            shutil.rmtree(workDir, ignore_errors=True)
    print(f"Extraction complete. Reference CSVs written to {args.out_dir}.")


if __name__ == "__main__":
    main()
