#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Joint single-neuron and 4x4 shared-bus pure-capacitance calibration with
Stage-1 Spectre I-V parameters held locked.

Locks all 12 NMOS (R^2 = 0.99977, 0.42% NRMSE) and all 12 PMOS (R^2 = 0.99988,
0.31% NRMSE) I-V parameters to their Stage-1 Spectre fits and optimizes 11
physical capacitance parameters jointly against:
  1. Single-neuron 0.1 V weight sweep (0.4..0.9 V at VDD = 0.90 V): Freq, EPS, Peak, Trough
  2. Stratified multi-VDD 3D cube anchors (0.45..0.90 V): Freq, EPS, Peak, Trough
  3. 4x4 shared-bus array targets (nIn = 1..4 at VDD = 0.90 V, w = 0.90 V): bus_1, bus_2, internal nodes.

Writes optimized parameters to ``calibration/joint4x4Finfet16nm.json``.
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

from larshNeuron.core.circuit import Circuit, pulse, simulateBatch
from larshNeuron.core.processes import getProcess, idxV1, idxV3, idxVvgnd

calDir = os.path.dirname(os.path.abspath(__file__))
refDir = os.path.join(calDir, "referenceData")
cubePath = os.environ.get("LARSH_3D_CUBE_PATH", os.path.join(refDir, "full3dCube.npz"))
fit1Json = os.path.join(calDir, "fitted16nmFinfet.json")
outJson = os.path.join(calDir, "joint4x4Finfet16nm.json")


def calcWireStats(tNs, v, tLo=0.25, tHi=0.68, vdd=0.90):
    """Compute steady-state frequency (GHz), peak (V), and trough (V) on a shared bus."""
    mask = (tNs >= tLo) & (tNs <= tHi)
    ts, vs = tNs[mask], v[mask]
    vPk = float(np.max(vs))
    vTr = float(np.min(vs))
    sw = vPk - vTr
    if sw < max(0.05, 0.10 * vdd) or vPk < max(0.06, 0.12 * vdd):
        return 0.0, vPk, vTr
    vHi = vTr + 0.65 * sw
    vLo = vTr + 0.35 * sw
    peaks = []
    inSpk = False
    r0 = 0
    for k in range(len(vs)):
        if not inSpk and vs[k] >= vHi:
            inSpk = True
            r0 = k
        elif inSpk and vs[k] <= vLo:
            inSpk = False
            peaks.append(ts[r0 + int(np.argmax(vs[r0 : k + 1]))])
    if len(peaks) < 2:
        return 0.0, vPk, vTr
    return float(1.0 / np.mean(np.diff(peaks))), vPk, vTr


def loadSingleNeuronTargets():
    """Load the 6 weight-sweep targets and 14 multi-VDD 3D cube anchors."""
    cube = np.load(cubePath)
    vdds, vstims, vdrams = cube["vdds"], cube["vstims"], cube["vdrms"]

    # Spectre reference weight sweep (0.4..0.9 V at VDD=0.90 V, Vstim=0.90 V, WL=1.2 V).
    wsPts = [
        (0.90, 0.90, 0.397, 11.60, 0.6259, 0.211, -0.016, True),
        (0.90, 0.90, 0.498, 32.77, 0.6231, 0.819, -0.077, True),
        (0.90, 0.90, 0.598, 52.31, 0.6706, 0.859, -0.121, True),
        (0.90, 0.90, 0.698, 60.86, 0.6974, 0.877, -0.044, True),
        (0.90, 0.90, 0.799, 64.16, 0.7092, 0.882, -0.011, True),
        (0.90, 0.90, 0.887, 65.72, 0.7151, 0.884,  0.009, True),
    ]
    targets = [
        {"vdd": vd, "vstim": vs, "vcap": vc, "freq": f, "eps": e, "peak": pk, "trough": tr, "isWs": isWs}
        for (vd, vs, vc, f, e, pk, tr, isWs) in wsPts
    ]

    cubePts = [
        (0.45, 0.55, 0.55), (0.45, 0.70, 0.70), (0.45, 0.90, 0.90),
        (0.50, 0.60, 0.70), (0.50, 0.80, 0.80), (0.50, 0.90, 0.90),
        (0.60, 0.70, 0.70), (0.60, 0.90, 0.90),
        (0.70, 0.60, 0.70), (0.70, 0.80, 0.80),
        (0.80, 0.60, 0.70), (0.80, 0.90, 0.85),
        (0.90, 0.60, 0.70), (0.90, 0.70, 0.80),
    ]
    for vd, vs, vw in cubePts:
        i = int(np.argmin(np.abs(vdds - vd)))
        j = int(np.argmin(np.abs(vstims - vs)))
        k = int(np.argmin(np.abs(vdrams - vw)))
        targets.append({
            "vdd": float(vdds[i]),
            "vstim": float(vstims[j]),
            "vcap": float(vdrams[k]),
            "freq": float(cube["freq_isi_GHz"][i, j, k]),
            "eps": float(cube["eps_fJ"][i, j, k]),
            "peak": float(cube["v_out_peak_V"][i, j, k]),
            "trough": float(cube["v_out_trough_V"][i, j, k]),
            "isWs": False,
        })
    return targets


spec4x4Bus1 = {
    1: (64.72, 0.290, 0.000),
    2: (66.26, 0.676, 0.040),
    3: (66.00, 0.854, 0.280),
    4: (65.60, 0.875, 0.515),
}
spec4x4Nin4Internal = {
    "l1V1Min": 0.097,
    "l1V3Min": 0.100,
    "l2VgndMax": 0.331,
    "bus2Min": 0.310,
    "bus2Freq": 32.79,
}


def makeLockedIvBase():
    """Return 16nmFINFET process with NMOS and PMOS I-V locked to Stage-1 fits."""
    base = getProcess("16nmFINFET")
    with open(fit1Json, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    return base.withOverrides(
        nmosI0=s1["nmos"]["i0"],
        nmosVth0=s1["nmos"]["vth0"],
        nmosKappa=s1["nmos"]["kappa"],
        pmosI0=s1["pmos"]["i0"],
        pmosVth0=s1["pmos"]["vth0"],
        pmosKappa=s1["pmos"]["kappa"],
    )


def buildProc(lockedBase, x):
    """Apply the 11-element physical capacitance vector to the locked-IV base process."""
    nCg, pCg, cIp, cIn, cTp, cTn, pCgd, nCgd, cOd, cOut, cVddSc = x
    return lockedBase.withOverrides(
        nmosCGate=float(nCg * 1e-17),
        pmosCGate=float(pCg * 1e-17),
        cInvP=float(cIp * 1e-17),
        cInvN=float(cIn * 1e-17),
        cTriodeP=float(cTp * 1e-17),
        cTriodeN=float(cTn * 1e-17),
        pmosCGd=float(pCgd * 1e-17),
        nmosCGd=float(nCgd * 1e-17),
        cRingOdCoeff=float(cOd),
        cOutExtra=float(cOut * 1e-18),
        cVddScale=float(cVddSc),
    )


def evalResiduals(x, lockedBase, snTargets, evalCounter):
    """Evaluate stacked single-neuron and 4x4 shared-bus calibration residuals."""
    proc = buildProc(lockedBase, x)
    resList = []

    _, mets = simulateBatch(
        vddList=[t["vdd"] for t in snTargets],
        vstimList=[t["vstim"] for t in snTargets],
        vdramList=[t["vcap"] for t in snTargets],
        process=proc,
        tStop=3.2e-9,
        stimDelay=0.3e-9,
        stimWidth=2.6e-9,
        dt=0.25e-12,
        backend="numba",
        method="trbdf2",
        parallel=True,
        recordStride=4,
    )
    for t, m in zip(snTargets, mets):
        if t["freq"] > 0 and np.isfinite(t["eps"]):
            fVal = 0.0 if not np.isfinite(m["freqGhz"]) else m["freqGhz"]
            eVal = 0.0 if not np.isfinite(m["epsFj"]) else m["epsFj"]
            pkVal = 0.0 if not np.isfinite(m["vOutPeakV"]) else m["vOutPeakV"]
            trVal = 0.0 if not np.isfinite(m["vOutTroughV"]) else m["vOutTroughV"]
            if t["isWs"] and t["vcap"] < 0.45:
                wF, wE, wPk = 5.0, 4.0, 2.0
            elif t["isWs"]:
                wF, wE, wPk = 3.5, 4.0, 1.0
            else:
                wF, wE, wPk = 2.0, 2.2, 1.0
            resList.append(wF * (fVal - t["freq"]) / max(t["freq"], 1.0))
            resList.append(wE * (eVal - t["eps"]) / max(t["eps"], 0.1))
            resList.append(wPk * (pkVal - t["peak"]) / t["vdd"])
            resList.append(2.0 * (trVal - t["trough"]) / t["vdd"])

    # 4x4 shared-bus array (nIn = 1..4 at VDD=0.90 V, vCap=0.8913 V).
    for nIn in [1, 2, 3, 4]:
        net = Circuit(process=proc, vdd=0.90, vbias=0.50, dynamicDram=False, quiescentIc=True)
        net.addStimulus("stim_in", pulse(0.90, delay=0.10e-9, width=0.60e-9, rise=10e-12, fall=10e-12))
        net.addStimulus("gnd_in", 0.0)
        for layerIdx in range(1, 5):
            for i in range(4):
                inp = ("stim_in" if i < nIn else "gnd_in") if layerIdx == 1 else f"bus_{layerIdx - 1}"
                net.addNeuron(f"L{layerIdx}_{i}", inp=inp, out=f"bus_{layerIdx}", vDram=0.8913)
        sim = net.simulate(tStop=0.70e-9, dt=0.25e-12, backend="numba", method="trbdf2", recordStride=4)
        tNs = sim.t * 1e9
        b1 = sim.nodeVoltage("bus_1")
        b2 = sim.nodeVoltage("bus_2")

        f1, pk1, tr1 = calcWireStats(tNs, b1, tLo=0.25, tHi=0.68)
        f1Ref, pk1Ref, tr1Ref = spec4x4Bus1[nIn]
        resList.append(3.0 * (f1 - f1Ref) / f1Ref)
        resList.append(3.0 * (pk1 - pk1Ref) / 0.90)
        resList.append(3.0 * (tr1 - tr1Ref) / 0.90)

        if nIn == 1:
            _, pk2, tr2 = calcWireStats(tNs, b2, tLo=0.25, tHi=0.68)
            resList.append(5.0 * max(0.0, (pk2 - tr2) - 0.01))
        elif nIn == 4:
            mW = (tNs >= 0.25) & (tNs <= 0.68)
            l1V1Min = float(np.min(sim.y[mW, 0, idxV1]))
            l1V3Min = float(np.min(sim.y[mW, 0, idxV3]))
            l2VgMax = float(np.max(sim.y[mW, 4, idxVvgnd]))
            f2, _, tr2 = calcWireStats(tNs, b2, tLo=0.25, tHi=0.68)
            resList.append(2.0 * (l1V1Min - spec4x4Nin4Internal["l1V1Min"]) / 0.90)
            resList.append(2.0 * (l1V3Min - spec4x4Nin4Internal["l1V3Min"]) / 0.90)
            resList.append(2.0 * (l2VgMax - spec4x4Nin4Internal["l2VgndMax"]) / 0.90)
            resList.append(2.5 * (tr2 - spec4x4Nin4Internal["bus2Min"]) / 0.90)
            resList.append(2.0 * (f2 - spec4x4Nin4Internal["bus2Freq"]) / spec4x4Nin4Internal["bus2Freq"])

    r = np.asarray(resList, dtype=np.float64)
    evalCounter[0] += 1
    if evalCounter[0] == 1 or evalCounter[0] % 5 == 0:
        cost = 0.5 * float(np.dot(r, r))
        print(
            f"  eval {evalCounter[0]:3d} | cost={cost:8.4f} | "
            f"ncg={x[0]:.2f} pcg={x[1]:.2f} cip={x[2]:.2f} cin={x[3]:.2f} "
            f"ctp={x[4]:.2f} ctn={x[5]:.2f} od={x[8]:.3f} vsc={x[10]:.2f}",
            flush=True,
        )
    return r


def main() -> None:
    lockedBase = makeLockedIvBase()
    snTargets = loadSingleNeuronTargets()

    # Units: [nCg(10aF), pCg(10aF), cInvP(10aF), cInvN(10aF),
    #         cTp(10aF), cTn(10aF), pCgd(10aF), nCgd(10aF), cOd, cOut(aF), cVddScale]
    x0 = np.array([3.30, 1.50, 1.00, 1.40, 4.38, 1.42, 1.63, 1.08, 0.18, 3.94, 0.25], dtype=np.float64)
    lb = np.array([2.50, 1.10, 0.00, 0.00, 2.50, 0.60, 1.10, 0.70, 0.00, 1.00, 0.15], dtype=np.float64)
    ub = np.array([5.50, 3.50, 2.50, 2.80, 6.00, 2.50, 1.75, 1.45, 0.40, 9.00, 0.40], dtype=np.float64)

    t0 = time.time()
    counter = [0]
    print("Running ring C-V joint 4x4 calibration...")
    sol = least_squares(
        evalResiduals, x0, bounds=(lb, ub),
        args=(lockedBase, snTargets, counter),
        diff_step=0.02, xtol=1e-3, ftol=1e-3, max_nfev=40,
    )
    elapsed = time.time() - t0
    best = buildProc(lockedBase, sol.x)
    print(f"\nDone in {elapsed:.1f}s ({counter[0]} evals) | Final cost = {sol.cost:.4f}")

    out = {
        "nmosI0": float(best.nmos.i0),
        "nmosVth0": float(best.nmos.vth0),
        "nmosKappa": float(best.nmos.kappa),
        "pmosI0": float(best.pmos.i0),
        "pmosVth0": float(best.pmos.vth0),
        "pmosKappa": float(best.pmos.kappa),
        "nmosCGate": float(best.nmos.cGate),
        "pmosCGate": float(best.pmos.cGate),
        "cInvP": float(best.parasitics.cInvP),
        "cInvN": float(best.parasitics.cInvN),
        "cTriodeP": float(best.parasitics.cTriodeP),
        "cTriodeN": float(best.parasitics.cTriodeN),
        "pmosCGd": float(best.pmos.cGd),
        "nmosCGd": float(best.nmos.cGd),
        "cRingOdCoeff": float(best.parasitics.cRingOdCoeff),
        "cOutExtra": float(best.parasitics.cOutExtra),
        "cVddScale": float(best.parasitics.cVddScale),
        "finalCost": float(sol.cost),
    }
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
