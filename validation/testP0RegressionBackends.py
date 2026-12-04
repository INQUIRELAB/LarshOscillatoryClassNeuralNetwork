#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P0 Verification Suite:
  1. Verifies cross-backend numerical lockstep (NumPy == Numba == PyTorch fp64)
     across all physics and passive network engines:
       - Uncoupled TR-BDF2 and RK4
       - Time-varying VDD(t) (131 GHz SHIL rail) and Vbias(t) (1 GHz AM rail)
       - Multi-bus shared_bus + cascade (SPD Schur complement)
       - Passive AC couplers (ring resistance + capacitive injection + shunt)
       - Passive RC summing nodes (2.5 fF pure-C synapses + resistive T-summer -> 1 fF cap)
       - Pelgrom local mismatch + dynamicDram WL write pulse + 85 C GIDL leakage
       - Multi-core parallel simulateEnsemble vs sequential Numba
  2. Saves validation/results/p0RegressionBackends.json.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)
if validationDir not in sys.path:
    sys.path.insert(0, validationDir)

import larshNeuron as ln
from parityUtils import saveParityJson


def _maxDiff(a: ln.SimulationResult, b: ln.SimulationResult) -> float:
    dY = float(np.max(np.abs(a.y - b.y)))
    dRc = float(np.max(np.abs(a.vRc - b.vRc))) if a.vRc.size > 0 else 0.0
    return max(dY, dRc)


def checkCaseBackends(
    name: str,
    builderFn,
    tStop: float = 0.25e-9,
    dt: float = 0.25e-12,
    method: str = "trbdf2",
):
    c1 = builderFn()
    c2 = builderFn()
    c3 = builderFn()
    rNb = c1.simulate(tStop=tStop, dt=dt, backend="numba", method=method, recordStride=2)
    rNp = c2.simulate(tStop=tStop, dt=dt, backend="numpy", method=method, recordStride=2)
    rTh = c3.simulate(tStop=tStop, dt=dt, backend="torch", method=method, device="cpu", recordStride=2)
    dNbNp = _maxDiff(rNb, rNp)
    dNbTh = _maxDiff(rNb, rTh)
    dNpTh = _maxDiff(rNp, rTh)
    tol = 1e-8 if method == "trbdf2" else 1e-10
    ok = (dNbNp < tol) and (dNbTh < tol) and (dNpTh < tol)
    print(
        f"  [{name:32s} | {method:6s}] NB-NP={dNbNp:.2e}  NB-TH={dNbTh:.2e}  "
        f"NP-TH={dNpTh:.2e}  {'PASS' if ok else 'FAIL'}"
    )
    return {
        "name": name,
        "method": method,
        "diff_nb_np": dNbNp,
        "diff_nb_th": dNbTh,
        "diff_np_th": dNpTh,
        "tol": tol,
        "passed": ok,
    }


def main() -> None:
    print("Stage P0: Cross-Backend Parity (NumPy == Numba == PyTorch) & Engine Audit")
    results = []

    def buildSingle():
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("in", ln.pulse(0.90, delay=0.02e-9, width=0.22e-9))
        c.addNeuron("N0", inp="in", out="out", vDram=0.80)
        return c

    results.append(checkCaseBackends("single_neuron", buildSingle, method="trbdf2"))
    results.append(checkCaseBackends("single_neuron", buildSingle, tStop=0.10e-9, dt=0.05e-12, method="rk4"))

    def buildRails():
        vddWf = ln.sine(0.90, 0.08, 131e9)
        vbWf = ln.sine(0.46, 0.04, 1.0e9)
        c = ln.Circuit(process="16nmFINFET", vdd=vddWf, vbias=vbWf)
        c.addStimulus("in", 0.90)
        c.addNeuron("N0", inp="in", out="out", vDram=0.82)
        return c

    results.append(checkCaseBackends("vdd_shil_and_vbias_am", buildRails, method="trbdf2"))

    def buildMultibus():
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("s1", ln.pulse(0.90, delay=0.02e-9, width=0.22e-9))
        c.addStimulus("s2", ln.pulse(0.85, delay=0.04e-9, width=0.20e-9))
        c.addNeuron("A", inp="s1", out="bus", vDram=0.85)
        c.addNeuron("B", inp="s2", out="bus", vDram=0.65)
        c.addNeuron("R", inp="bus", out="o_r", vDram=0.80)
        return c

    results.append(checkCaseBackends("multibus_schur_cascade", buildMultibus, method="trbdf2"))

    def buildAc():
        c = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, 0.08, 100e9))
        c.addStimulus("s", 0.90)
        c.addNeuron("X0", inp="s", out="o0", vDram=0.80)
        c.addNeuron("X1", inp="s", out="o1", vDram=0.80)
        c.addAcCoupler("X0", "v1", "X1", "v1", rOhm=30e3, cF=0.0)
        c.addAcInjection("X0", "v1", ln.sine(0.45, 0.05, 50e9), rOhm=25e3, cF=0.5e-15)
        c.addAcShunt("X1", "v1", rOhm=80e3, vRef=0.45, cF=0.0)
        return c

    results.append(checkCaseBackends("ac_couplers_ring_inj_shunt", buildAc, method="trbdf2"))

    def buildRc():
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("s", 0.90)
        c.addNeuron("D0", inp="s", out="o0", vDram=0.82)
        c.addNeuron("D1", inp="s", out="o1", vDram=0.72)
        # Pure-C capacitive summing bus (G2a FDM-MGD)
        c.addRcNode("cap_bus", rBiasOhm=100e3, vRef=0.65)
        c.connectToRc("D0", "cap_bus", cF=2.5e-15)
        c.connectToRc("D1", "cap_bus", cF=2.5e-15)
        c.addNeuron("R_cap", inp="cap_bus", out="o_rcap", vDram=0.80)
        # Resistive T-summer -> 1 fF cap -> st_o (G4a Jeffress)
        c.addRcNode("bus_1", rBiasOhm=None, cGndF=0.2e-15, v0=0.45)
        c.connectToRc("D0", "bus_1", rOhm=200.4e3)
        c.connectToRc("D1", "bus_1", rOhm=200.4e3)
        c.addRcNode("st_o", rBiasOhm=100e3, vRef=0.55)
        c.connectToRc("bus_1", "st_o", cF=1.0e-15)
        c.addNeuron("R_jeff", inp="st_o", out="o_rjeff", vDram=0.80)
        return c

    results.append(checkCaseBackends("rc_pureC_and_T_summer", buildRc, method="trbdf2"))

    def buildMcGidl():
        proc85 = ln.getProcess("16nmFINFET").withOverrides(tempC=85.0)
        c = ln.Circuit(process=proc85, vdd=0.90, dynamicDram=True)
        c.addStimulus("s", 0.90)
        c.addNeuron(
            "N0",
            inp="s",
            out="o0",
            vDram=0.80,
            vWl=ln.pulse(1.20, 0.02e-9, 0.10e-9, vLow=-0.10),
            vBl=0.85,
        )
        c.addNeuron("N1", inp="s", out="o1", vDram=0.80, vWl=0.0, vBl=0.45)
        c.applyPelgromMismatch(seed=123)
        return c

    results.append(checkCaseBackends("mc_mismatch_wl_85C_gidl", buildMcGidl, method="trbdf2"))

    # Parallel independent batch vs sequential Numba
    cPar = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, 0.05, 100e9))
    for i in range(8):
        cPar.addStimulus(f"s{i}", 0.90)
        cPar.addNeuron(f"N{i}", inp=f"s{i}", out=f"o{i}", vDram=0.60 + 0.04 * i)
    cPar.applyPelgromMismatch(seed=7)
    rSeq = cPar.simulate(tStop=0.25e-9, dt=0.25e-12, backend="numba", parallel=False, recordStride=2)
    rPar = cPar.simulate(tStop=0.25e-9, dt=0.25e-12, backend="numba", parallel=True, recordStride=2)
    dPar = _maxDiff(rSeq, rPar)
    okPar = dPar < 1e-6  # per-neuron vs all-neuron Newton early-exit at 1e-10 (~70 nV)
    print(f"  [{'numba_parallel_uncoupled':32s} | trbdf2] SEQ-PAR={dPar:.2e}  {'PASS' if okPar else 'FAIL'}")
    results.append({"name": "numba_parallel_uncoupled", "diff": dPar, "passed": okPar})

    # Coupled replica ensemble (8 independent 2-neuron AC-coupled chips in parallel)
    chips = []
    for seed in range(8):
        ch = buildAc()
        ch.applyPelgromMismatch(seed=100 + seed)
        chips.append(ch)
    t0 = time.perf_counter()
    resEns = ln.simulateEnsemble(chips, tStop=0.25e-9, dt=0.25e-12, recordStride=2)
    dtEns = time.perf_counter() - t0
    maxEnsDiff = 0.0
    for b in range(8):
        rbSeq = chips[b].simulate(tStop=0.25e-9, dt=0.25e-12, backend="numba", recordStride=2)
        maxEnsDiff = max(maxEnsDiff, _maxDiff(resEns[b], rbSeq))
    okEns = maxEnsDiff < 1e-12
    print(
        f"  [{'numba_parallel_coupled_ensemble':32s} | trbdf2] "
        f"SEQ-ENS={maxEnsDiff:.2e} ({dtEns * 1e3:.1f} ms)  {'PASS' if okEns else 'FAIL'}"
    )
    results.append({"name": "numba_parallel_coupled_ensemble", "diff": maxEnsDiff, "passed": okEns})

    allPass = all(r["passed"] for r in results)
    print(f"\nStage P0 Backend Parity Summary: {sum(r['passed'] for r in results)}/{len(results)} PASS")
    saveParityJson("p0RegressionBackends.json", {"all_pass": allPass, "tests": results})
    if not allPass:
        sys.exit(1)


if __name__ == "__main__":
    main()
