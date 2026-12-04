#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage-3 joint fine-tuning optimization for the ``16nmFINFET`` process model.

Warm-starts from the registered calibrated ``ProcessModel`` and jointly
optimizes 14 tight-bounded physical parameters against:
  1. All 7 eDRAM weight-sweep points (0.3..0.9 V) from a nutascii weight sweep
     raw file: silence at 0.3 V, plus frequency, EPS, peak, trough, and 40-pt
     phase-aligned full-cycle waveform shape for 0.4..0.9 V.
  2. 12 stratified multi-VDD anchor points (VDD = 0.40..0.80 V) from the 3D
     Spectre characterization cube.

Writes updated parameters to ``calibration/fineTuned16nmFinfet.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

libRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if libRoot not in sys.path:
    sys.path.insert(0, libRoot)

from larshNeuron.core.circuit import simulateBatch
from larshNeuron.core.metrics import analyzeNeuronWaveform
from larshNeuron.core.processes import getProcess, idxVout

calDir = os.path.dirname(os.path.abspath(__file__))
refDir = os.path.join(calDir, "referenceData")
rawPath = os.environ.get("LARSH_WEIGHT_SWEEP_RAW", os.path.join(refDir, "dramWeightSweep.raw"))
cubePath = os.environ.get("LARSH_3D_CUBE_PATH", os.path.join(refDir, "full3dCube.npz"))
outJson = os.path.join(calDir, "fineTuned16nmFinfet.json")


def parseNutasciiBlocks(path: str):
    """Parse a Spectre nutascii file into a list of {varName: np.ndarray} dicts."""
    blocks = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    idx, numLines = 0, len(lines)
    while idx < numLines:
        if lines[idx].startswith("No. Variables:"):
            numVars = int(lines[idx].split(":")[1].strip())
            idx += 1
            numPts = int(lines[idx].split(":")[1].strip())
            idx += 1
            varNames = []
            while idx < numLines and not lines[idx].startswith("Variables:"):
                idx += 1
            first = lines[idx].split("Variables:", 1)[1].strip()
            if first:
                varNames.append(first.split()[1])
            idx += 1
            while len(varNames) < numVars and idx < numLines:
                parts = lines[idx].strip().split()
                if len(parts) >= 2:
                    varNames.append(parts[1])
                idx += 1
            while idx < numLines and not lines[idx].startswith("Values:"):
                idx += 1
            idx += 1
            arr = np.empty((numPts, numVars), dtype=np.float64)
            pt = 0
            while pt < numPts and idx < numLines:
                toks = lines[idx].strip().split()
                if not toks:
                    idx += 1
                    continue
                vals = toks[1:]
                idx += 1
                while len(vals) < numVars and idx < numLines:
                    vals.extend(lines[idx].strip().split())
                    idx += 1
                arr[pt, :] = [float(x) for x in vals[:numVars]]
                pt += 1
            blocks.append({vn: arr[:, k] for k, vn in enumerate(varNames)})
        else:
            idx += 1
    return blocks


def extractCycle(t, v, tStart, nPts=40):
    """Extract one rising-midpoint-aligned steady-state cycle sampled on nPts points."""
    mask = t >= tStart
    ts, vs = t[mask], v[mask]
    if len(vs) < 20:
        return None
    vHi, vLo = float(np.max(vs)), float(np.min(vs))
    if vHi - vLo < 0.10:
        return None
    mid = 0.5 * (vHi + vLo)
    cross = np.where((vs[:-1] < mid) & (vs[1:] >= mid))[0]
    if len(cross) < 3:
        return None
    i0, i1 = int(cross[0]), int(cross[1])
    f0 = (mid - vs[i0]) / max(vs[i0 + 1] - vs[i0], 1e-12)
    f1 = (mid - vs[i1]) / max(vs[i1 + 1] - vs[i1], 1e-12)
    t0 = ts[i0] + f0 * (ts[i0 + 1] - ts[i0])
    t1 = ts[i1] + f1 * (ts[i1 + 1] - ts[i1])
    if t1 <= t0:
        return None
    return np.interp(np.linspace(t0, t1, nPts, endpoint=False), ts, vs)


def loadTargets():
    """Load the 7 weight-sweep targets and 12 multi-VDD 3D cube anchors."""
    blocks = parseNutasciiBlocks(rawPath)
    targets = []
    for k in range(3, 10):
        blk = blocks[k]
        tS = blk["time"]
        voutS = blk["net26"]
        ivddS = -blk["V3:p"]
        vstimS = blk["net43"]
        vcapS = blk["net4"]
        ms = analyzeNeuronWaveform(tS, voutS, ivddS, vstimS, vdd=0.90, vCap=vcapS)
        vcapHold = float(np.mean(vcapS[(tS >= 5.0e-9) & (tS <= 15.0e-9)]))
        cyc = extractCycle(tS, voutS, tStart=8.0e-9, nPts=40) if k >= 4 else None
        targets.append(
            {
                "kind": "weightSweep",
                "vdd": 0.90,
                "vstim": 0.90,
                "vdram": vcapHold,
                "vbias": 0.50,
                "freq": ms["freqGhz"],
                "eps": ms["epsFj"],
                "pk": ms["vOutPeakV"],
                "tr": ms["vOutTroughV"],
                "cyc": cyc,
            }
        )

    cube = np.load(cubePath)
    vdds, vstims, vdrms = cube["vdds"], cube["vstims"], cube["vdrms"]
    cubePts = [
        (0.80, 0.90, 0.90),
        (0.80, 0.80, 0.80),
        (0.80, 0.60, 0.85),
        (0.70, 0.90, 0.90),
        (0.70, 0.70, 0.70),
        (0.70, 0.55, 0.75),
        (0.60, 0.90, 0.90),
        (0.60, 0.80, 0.80),
        (0.60, 0.60, 0.60),
        (0.50, 0.90, 0.90),
        (0.50, 0.80, 0.80),
        (0.40, 0.80, 0.80),
    ]
    for vd, vs, vw in cubePts:
        i = int(np.argmin(np.abs(vdds - vd)))
        j = int(np.argmin(np.abs(vstims - vs)))
        k = int(np.argmin(np.abs(vdrms - vw)))
        targets.append(
            {
                "kind": "cube",
                "vdd": float(vdds[i]),
                "vstim": float(vstims[j]),
                "vdram": float(vdrms[k]),
                "vbias": round((0.50 / 0.90) * float(vdds[i]), 4),
                "freq": float(cube["freq_isi_GHz"][i, j, k]),
                "eps": float(cube["eps_fJ"][i, j, k]),
                "pk": float(cube["v_out_peak_V"][i, j, k]),
                "tr": float(cube["v_out_trough_V"][i, j, k]),
                "cyc": None,
            }
        )
    return targets


def main() -> None:
    base = getProcess("16nmFINFET")
    targets = loadTargets()
    vdds = [t["vdd"] for t in targets]
    vstims = [t["vstim"] for t in targets]
    vdrms = [t["vdram"] for t in targets]
    vbiass = [t["vbias"] for t in targets]

    # 14-parameter warm-start vector:
    # [dvthN, dvthP, i0PScale, cgNScale, cgPScale, cgdPScale, coutScale,
    #  cRingOd, cVddScale, cVddQuad, cTriodePAf, cTriodeNAf, nmosKappaScale, nmosI0Scale]
    x0 = np.array([
        0.000,
        0.000,
        1.000,
        1.000,
        1.000,
        1.000,
        1.000,
        base.parasitics.cRingOdCoeff,
        base.parasitics.cVddScale,
        base.parasitics.cVddQuad,
        base.parasitics.cTriodeP * 1e18,
        base.parasitics.cTriodeN * 1e18,
        1.000,
        1.000,
    ])
    lb = np.array([-0.012, -0.015, 0.90, 0.75, 0.70, 0.70, 0.25, 0.00, 0.05, -2.00,  5.0,  0.0, 0.75, 0.88])
    ub = np.array([ 0.012,  0.015, 1.15, 1.30, 1.30, 1.40, 2.00, 0.35, 1.00,  0.50, 75.0, 50.0, 1.30, 1.15])

    def buildProc(x):
        return base.withOverrides(
            nmosVthShift=x[0],
            pmosVthShift=x[1],
            pmosI0Scale=x[2],
            nmosCGate=base.nmos.cGate * x[3],
            pmosCGate=base.pmos.cGate * x[4],
            pmosCGd=base.pmos.cGd * x[5],
            pmosCGs=base.pmos.cGs * x[5],
            cOutExtra=base.parasitics.cOutExtra * x[6],
            cRingOdCoeff=x[7],
            cVddScale=x[8],
            cVddQuad=x[9],
            cTriodeP=x[10] * 1e-18,
            cTriodeN=x[11] * 1e-18,
            nmosKappa=base.nmos.kappa * x[12],
            nmosI0Scale=x[13],
        )

    simulateBatch(
        vdds[:2], vstims[:2], vdrms[:2], vbiass[:2],
        process=base, tStop=1.5e-9, stimDelay=0.2e-9, stimWidth=1.1e-9,
        dt=0.35e-12, method="trbdf2", recordStride=2,
    )

    evals = [0]

    def resid(x):
        evals[0] += 1
        proc = buildProc(x)
        resSim, mets = simulateBatch(
            vdds, vstims, vdrms, vbiass,
            process=proc,
            tStop=3.0e-9,
            stimDelay=0.25e-9,
            stimWidth=2.5e-9,
            dt=0.30e-12,
            backend="numba",
            method="trbdf2",
            parallel=True,
            recordStride=2,
        )
        errs = []
        for idx, (tRef, m) in enumerate(zip(targets, mets)):
            if tRef["freq"] <= 0.05:
                # 0.3 V weight point must remain quiescent with ripple <= 0.03 V.
                errs.append(5.0 * m["freqGhz"])
                errs.append(2.0 * max(0.0, m["vOutPeakV"] - 0.03))
                continue

            fP, eP = m["freqGhz"], m["epsFj"]
            if not np.isfinite(eP) or fP <= 0.0:
                errs.extend([3.0, 3.0, 2.0, 2.0])
                if tRef["cyc"] is not None:
                    errs.extend([1.0] * len(tRef["cyc"]))
                continue

            wWs = 2.0 if tRef["kind"] == "weightSweep" else 1.2
            errs.append(wWs * 4.5 * (fP - tRef["freq"]) / tRef["freq"])
            errs.append(wWs * 2.0 * (eP - tRef["eps"]) / tRef["eps"])
            errs.append(wWs * 1.2 * (m["vOutPeakV"] - tRef["pk"]) / tRef["vdd"])
            errs.append(wWs * 1.5 * (m["vOutTroughV"] - tRef["tr"]) / tRef["vdd"])
            if tRef["cyc"] is not None:
                cycP = extractCycle(resSim.t, resSim.y[:, idx, idxVout], tStart=1.1e-9, nPts=40)
                if cycP is None:
                    errs.extend([1.0] * len(tRef["cyc"]))
                else:
                    wSh = 0.70 / tRef["vdd"]
                    errs.extend((wSh * (cycP - tRef["cyc"])).tolist())
        return np.asarray(errs, dtype=np.float64)

    t0 = time.time()
    opt = least_squares(resid, x0, bounds=(lb, ub), diff_step=1.5e-2, max_nfev=150, ftol=1e-5, xtol=1e-5)
    dtS = time.time() - t0
    best = buildProc(opt.x)

    print(f"[Stage 3 Fine-Tune] Done in {dtS:.1f}s ({evals[0]} evals)")
    print("Optimized deltas:", np.round(opt.x, 5))

    payload = {
        "nmos": best.nmos.__dict__,
        "pmos": best.pmos.__dict__,
        "parasitics": best.parasitics.__dict__,
    }
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved fine-tuned parameters -> {outJson}")


if __name__ == "__main__":
    main()
