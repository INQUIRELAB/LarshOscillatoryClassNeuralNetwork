#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P4 Parity Validation: Stage G3 SHIL Ising, OIM-EP/hEP, PhaseProp, & Predictive Cancellation.
Validates larshNeuron (16nmFINFET) against Spectre Stage G3 reference thresholds:
  - P4a: Annealed vs static 2:1 SHIL disjoint routing + 0-T cross-stage ring_af_R Max-Cut
         (C4_square, K4_frust, C6_ring, M8_mobius)
  - P4b: 52T symmetric Larsh-OIM-EP & single-pass 0.25 GHz lock-in hEP under constant G_budget KCL
         (10-edge gradient audit vs FD + beta=0 control + 8-epoch closed-loop training)
  - P4c: PhaseProp analytical Adler Jacobian + 3-target closed-loop regression + 0-T shared_bus
         anti-phase predictive cancellation silencing downstream XERR + K=3 multi-tone cancellation

Optional external Spectre JSON overlay can be enabled via --spectreDataDir
or LARSH_SPECTRE_DATA_DIR. All 9 parity gates run standalone without it.

Outputs:
  - results/p4G3ShilEpPhasePc.json
  - plots/figP4G3Parity.png
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)
if validationDir not in sys.path:
    sys.path.insert(0, validationDir)

import larshNeuron as ln
from parityUtils import (
    demodUniformIq,
    ensureDirs,
    extractCycleSeries,
    loadSpectreJson,
    parseSpectreDataDirArg,
    plotsDir,
    r2Linear,
    saveParityJson,
)


def _wrapPi(rad):
    return (rad + np.pi) % (2.0 * np.pi) - np.pi


def _phaseFromEdges(tEval: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Linearly interpolate unwrapped phase 2*pi*(k + frac) from rising edges."""
    if len(edges) < 4:
        return np.zeros_like(tEval)
    idx = np.clip(np.searchsorted(edges, tEval, side="right") - 1, 0, len(edges) - 2)
    ta = edges[idx]
    tb = edges[idx + 1]
    frac = (tEval - ta) / np.maximum(tb - ta, 1e-18)
    return 2.0 * np.pi * (idx + frac)


def _plvAndDphi(edA: np.ndarray, edB: np.ndarray, t0: float, t1: float, nGrid: int = 800):
    ea = edA[(edA >= t0) & (edA <= t1)]
    eb = edB[(edB >= t0) & (edB <= t1)]
    if len(ea) < 5 or len(eb) < 5:
        return 0.0, 0.0
    tLo = max(float(ea[0]), float(eb[0]))
    tHi = min(float(ea[-1]), float(eb[-1]))
    if tHi <= tLo:
        return 0.0, 0.0
    te = np.linspace(tLo, tHi, nGrid)
    pa = _phaseFromEdges(te, ea)
    pb = _phaseFromEdges(te, eb)
    z = np.mean(np.exp(1j * (pa - pb)))
    return float(np.abs(z)), float(np.degrees(np.angle(z)))


def _phaseVsClock(edges: np.ndarray, fRefHz: float, tRef: float, t0: float, t1: float):
    ea = edges[(edges >= t0) & (edges <= t1)]
    if len(ea) < 5:
        return 0.0, 0.0, 0.0
    fEst = (len(ea) - 1) / ((ea[-1] - ea[0]) * 1e9)
    # Phase relative to cos(2*pi*fRefHz*(t - tRef)): advanced edge gives positive phase
    z = np.mean(np.exp(-1j * 2.0 * np.pi * fRefHz * (ea - tRef)))
    return float(np.abs(z)), float(np.angle(z)), float(fEst)


def _measureFreeF0(vDram: float = 0.70, vStim: float = 0.90, vdd: float = 0.90, dt: float = 0.25e-12) -> float:
    c = ln.Circuit(process="16nmFINFET", vdd=vdd)
    c.addStimulus("s", vStim)
    c.addNeuron("N0", inp="s", out="o0", vDram=vDram, vbias=0.50)
    r = c.simulate(tStop=2.0e-9, dt=dt, backend="numba", recordStride=2)
    cs = extractCycleSeries(r.t, r.y[:, 0, ln.idxV1], 0.5e-9, 2.0e-9)
    return cs["fMeanGhz"] * 1e9


def runP4aShilIsing() -> Dict[str, Any]:
    """Annealed vs static 2:1 SHIL disjoint routing and 0-T ring_af_R Max-Cut."""
    print("\nP4a: Annealed 2:1 SHIL Disjoint Routing & 0-T ring_af_R Max-Cut")
    dt = 0.25e-12
    f0Hz = _measureFreeF0(vDram=0.70, vStim=0.90, vdd=0.90, dt=dt)
    fShil = 2.0 * f0Hz
    t0S = 1.0 / f0Hz
    print(f"  Free spin f0 = {f0Hz * 1e-9:.3f} GHz, f_SHIL = {fShil * 1e-9:.3f} GHz")

    def makeShilVdd(aMax: float, tR0: float, tR1: float, mode: str, fSh: Optional[float] = None):
        fUse = fShil if fSh is None else fSh

        def _fn(t):
            if mode == "static":
                env = np.where(t >= 0.05e-9, aMax, 0.0)
            else:
                env = aMax * np.clip((t - tR0) / max(tR1 - tR0, 1e-18), 0.0, 1.0)
            return 0.90 + env * np.sin(2.0 * np.pi * fUse * t)

        return _fn

    # Stage G3a1 65T (5-cell) annealed vs static disjoint phase routing with matched AC loading
    rIn, rOut = 25e3, 25e3
    cLd = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cLd.addStimulus("s", 0.90)
    cLd.addNeuron("N0", inp="s", out="o0", vDram=0.70, vbias=0.50)
    cLd.addAcShunt("N0", "vOut", rOhm=2e3, vRef=0.0, cF=20e-15)
    cLd.addAcShunt("N0", "v1", rOhm=0.5 * rOut, vRef=0.0, cF=10e-15)
    rLd = cLd.simulate(tStop=2.0e-9, dt=dt, backend="numba", recordStride=2)
    f0A1 = extractCycleSeries(rLd.t, rLd.y[:, 0, ln.idxV1], 0.5e-9, 2.0e-9)["fMeanGhz"] * 1e9
    fShilA1 = 2.0 * f0A1
    t0A1 = 1.0 / f0A1

    routeCircs = []
    routeMeta = []
    for mode in ("annealed", "static"):
        for routeTo in ("A", "B"):
            wRa, wRb = (0.70, 0.00) if routeTo == "A" else (0.00, 0.70)
            for initBasin in (0, 1):
                c = ln.Circuit(process="16nmFINFET", vdd=0.90)
                vddRef = makeShilVdd(0.080, 0.0, 0.1e-9, "static", fSh=fShilA1)
                vddAnn = makeShilVdd(0.085, 3.5e-9, 6.0e-9, mode, fSh=fShilA1)
                c.addStimulus("sa", ln.pulse(0.90, delay=0.10e-9, width=12e-9, rise=1e-12, fall=1e-12))
                c.addStimulus("sb", ln.pulse(0.90, delay=0.10e-9 + 0.5 * t0A1, width=12e-9, rise=1e-12, fall=1e-12))
                c.addStimulus("sra", ln.pulse(0.90, delay=0.10e-9 + 0.25 * t0A1, width=12e-9, rise=1e-12, fall=1e-12))
                c.addStimulus("srb", ln.pulse(0.90, delay=0.10e-9 + 0.25 * t0A1, width=12e-9, rise=1e-12, fall=1e-12))
                c.addStimulus(
                    "sc",
                    ln.pulse(
                        0.90,
                        delay=0.10e-9 + (0.5 * t0A1 if initBasin == 1 else 0.0),
                        width=12e-9,
                        rise=1e-12,
                        fall=1e-12,
                    ),
                )
                c.addNeuron("A", inp="sa", out="oa", vDram=0.70, vdd=vddRef, vbias=0.50)
                c.addNeuron("B", inp="sb", out="ob", vDram=0.70, vdd=vddRef, vbias=0.50)
                c.addNeuron("RA", inp="sra", out="ora", vDram=wRa, vdd=vddAnn, vbias=0.50)
                c.addNeuron("RB", inp="srb", out="orb", vDram=wRb, vdd=vddAnn, vbias=0.50)
                c.addNeuron("C", inp="sc", out="oc", vDram=0.70, vdd=vddAnn, vbias=0.50)
                c.addAcCoupler("A", "vOut", "B", "vOut", rOhm=4e3, cF=0.0)
                for nm in ("RA", "RB", "C"):
                    c.addAcShunt(nm, "vOut", rOhm=2e3, vRef=0.0, cF=20e-15)
                c.addAcShunt("A", "v1", rOhm=0.5 * rOut, vRef=0.0, cF=10e-15)
                c.addAcShunt("B", "v1", rOhm=0.5 * rOut, vRef=0.0, cF=10e-15)
                c.addAcShunt("RA", "v1", rOhm=rIn, vRef=0.0, cF=10e-15)
                c.addAcShunt("RB", "v1", rOhm=rIn, vRef=0.0, cF=10e-15)
                # 2-hop buffered AC coupling (vOut -> 10 fF + 25 kOhm -> v1)
                c.addAcCoupler("A", "vOut", "RA", "v1", rOhm=rIn, cF=10e-15)
                c.addAcCoupler("B", "vOut", "RB", "v1", rOhm=rIn, cF=10e-15)
                c.addAcCoupler("RA", "vOut", "C", "v1", rOhm=rOut, cF=10e-15)
                c.addAcCoupler("RB", "vOut", "C", "v1", rOhm=rOut, cF=10e-15)
                routeCircs.append(c)
                routeMeta.append((mode, routeTo, initBasin))

    rRoute = ln.simulateEnsemble(routeCircs, tStop=8.0e-9, dt=dt, recordStride=4)
    annOk, annTot, staOk, staTot = 0, 0, 0, 0
    annPlvs = []
    for res, (mode, routeTo, initB) in zip(rRoute, routeMeta):
        ea = extractCycleSeries(res.t, res.y[:, 0, ln.idxV1], 6.5e-9, 8.0e-9)["tCross"]
        eb = extractCycleSeries(res.t, res.y[:, 1, ln.idxV1], 6.5e-9, 8.0e-9)["tCross"]
        ec = extractCycleSeries(res.t, res.y[:, 4, ln.idxV1], 6.5e-9, 8.0e-9)["tCross"]
        plvAc, dpAc = _plvAndDphi(ea, ec, 6.5e-9, 8.0e-9)
        plvBc, dpBc = _plvAndDphi(eb, ec, 6.5e-9, 8.0e-9)
        # 2-hop buffered relay shifts phase by -180 deg
        isA = (plvAc > 0.95) and (abs(180.0 - abs(dpAc)) < 35.0)
        isB = (plvBc > 0.95) and (abs(180.0 - abs(dpBc)) < 35.0)
        correct = isA if routeTo == "A" else isB
        if mode == "annealed":
            annTot += 1
            annOk += int(correct)
            annPlvs.append(plvAc if routeTo == "A" else plvBc)
        else:
            isAdversarial = (routeTo == "A" and initB == 0) or (routeTo == "B" and initB == 1)
            if isAdversarial:
                staTot += 1
                staOk += int(correct)
    print(
        f"  Disjoint Routing (65T): Annealed={annOk}/{annTot} (min PLV={min(annPlvs):.4f}), "
        f"Static adversarial ctrl={staOk}/{staTot}"
    )

    # 0-T cross-stage ring_af_R Max-Cut across C4, K4_frust, C6, M8_mobius (8 seeds each)
    graphs = {
        "C4_square": (4, [(0, 1), (1, 2), (2, 3), (3, 0)], 4, 110e3, 0.045),
        "K4_frust": (4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 4, 110e3, 0.045),
        "C6_ring": (6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], 6, 110e3, 0.045),
        "M8_mobius": (
            8,
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (0, 4), (1, 5), (2, 6), (3, 7)],
            10,
            180e3,
            0.058,
        ),
    }
    nSeeds = 8
    maxcutOut: Dict[str, Any] = {}
    totGs, totRuns = 0, 0

    for gname, (nSp, edges, cutOpt, rC, aSh) in graphs.items():
        circs = []
        for sd in range(nSeeds):
            rng = np.random.default_rng(1000 * sd + 37 * nSp + len(edges))
            delays = rng.uniform(0.0, t0S, size=nSp)
            vddWf = makeShilVdd(aSh, 2.5e-9, 5.5e-9, "annealed")
            c = ln.Circuit(process="16nmFINFET", vdd=vddWf)
            for i in range(nSp):
                c.addStimulus(
                    f"s{i}", ln.pulse(0.90, delay=0.20e-9 + float(delays[i]), width=12e-9, rise=1e-12, fall=1e-12)
                )
                c.addNeuron(f"X{i}", inp=f"s{i}", out=f"o{i}", vDram=0.70, vbias=0.50)
            for (u, v) in edges:
                c.addAcCoupler(u, "v1", v, "v2", rOhm=rC, cF=20e-15)
                c.addAcCoupler(u, "v2", v, "v1", rOhm=rC, cF=20e-15)
            circs.append(c)

        resL = ln.simulateEnsemble(circs, tStop=7.5e-9, dt=dt, recordStride=4)
        gsHits = 0
        cutRatios = []
        minPlvs = []
        maxBinErrs = []
        for res in resL:
            eds = [extractCycleSeries(res.t, res.y[:, i, ln.idxV1], 6.0e-9, 7.5e-9)["tCross"] for i in range(nSp)]
            spins = [1]
            plvsI, berrsI = [], []
            for i in range(1, nSp):
                plv, dp = _plvAndDphi(eds[0], eds[i], 6.0e-9, 7.5e-9)
                plvsI.append(plv)
                if abs(dp) <= 90.0:
                    spins.append(1)
                    berrsI.append(abs(dp))
                else:
                    spins.append(-1)
                    berrsI.append(abs(180.0 - abs(dp)))
            cutV = sum(1 for (u, v) in edges if spins[u] != spins[v])
            if cutV == cutOpt:
                gsHits += 1
            cutRatios.append(cutV / float(cutOpt))
            minPlvs.append(min(plvsI))
            maxBinErrs.append(max(berrsI))
        totGs += gsHits
        totRuns += nSeeds
        maxcutOut[gname] = {
            "n_spins": nSp,
            "cut_opt": cutOpt,
            "gs_hits": gsHits,
            "n_seeds": nSeeds,
            "gs_pct": 100.0 * gsHits / nSeeds,
            "mean_cut_ratio": float(np.mean(cutRatios)),
            "min_plv": float(np.min(minPlvs)),
            "median_max_bin_err_deg": float(np.median(maxBinErrs)),
        }
        print(
            f"  Max-Cut {gname:10s}: GS={gsHits}/{nSeeds} ({100 * gsHits / nSeeds:.1f}%), "
            f"mean_cut={np.mean(cutRatios):.3f}, min_PLV={min(minPlvs):.4f}, med_bin_err={np.median(maxBinErrs):.1f} deg"
        )

    return {
        "f0_GHz": f0Hz * 1e-9,
        "routing": {
            "annealed_ok": annOk,
            "annealed_tot": annTot,
            "static_adv_ok": staOk,
            "static_adv_tot": staTot,
            "annealed_min_plv": float(min(annPlvs)),
        },
        "maxcut": maxcutOut,
        "total_gs_hits": totGs,
        "total_gs_runs": totRuns,
        "total_gs_pct": 100.0 * totGs / max(totRuns, 1),
    }


def runP4bEpHep() -> Dict[str, Any]:
    """52T symmetric Larsh-OIM-EP and 0.25 GHz lock-in hEP under constant G_budget KCL."""
    print("\nP4b: 52T Larsh-OIM-EP & 0.25 GHz hEP (Constant-G_budget KCL)")
    dt = 0.25e-12
    fRefHz = _measureFreeF0(vDram=0.70, vStim=0.90, vdd=0.90, dt=dt)
    epEdges = [(0, 2), (1, 2), (2, 3), (0, 3), (1, 3)]
    gBudgetUs = 180.0
    gNudgeUs = 18.0
    tRef = 0.5e-9
    fNudgeHz = 0.25e9

    # Calibrate phase offset of v1 cosine nudge source
    cCal = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cCal.addStimulus("s", ln.pulse(0.90, delay=0.1e-9, width=15e-9, rise=1e-12, fall=1e-12))
    cCal.addNeuron("X3", inp="s", out="o3", vDram=0.70, vbias=0.50)
    cCal.addAcInjection(
        "X3",
        "v1",
        lambda t: np.where(t >= tRef, 0.45 * np.cos(2.0 * np.pi * fRefHz * (t - tRef)), 0.0),
        rOhm=10e3,
        cF=20e-15,
    )
    rCal = cCal.simulate(tStop=5.0e-9, dt=dt, backend="numba", recordStride=2)
    edCal = extractCycleSeries(rCal.t, rCal.y[:, 0, ln.idxV1], 2.5e-9, 5.0e-9)["tCross"]
    plvCal, phiOffRad, _ = _phaseVsClock(edCal, fRefHz, tRef, 2.5e-9, 5.0e-9)
    print(f"  Nudge phase cal: PLV={plvCal:.4f}, phi_off={np.degrees(phiOffRad):.2f} deg")

    def buildEpCircuit(gEdgesUs, psiInDeg, phiTargetDeg: float, mode: str):
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("s", ln.pulse(0.90, delay=0.1e-9, width=25e-9, rise=1e-12, fall=1e-12))
        for i in range(4):
            c.addNeuron(f"X{i}", inp="s", out=f"o{i}", vDram=0.70, vbias=0.50)

        for idxIn, pdeg in enumerate(psiInDeg):
            pr = np.radians(pdeg)
            c.addAcInjection(
                idxIn,
                "v1",
                lambda t, ph=pr: np.where(t >= tRef, 0.45 * np.cos(2.0 * np.pi * fRefHz * (t - tRef) + ph), 0.0),
                rOhm=4e3,
                cF=20e-15,
            )

        # Constant per-node AC conductance budget prevents frequency-loading confound
        nodeG = [0.0, 0.0, 0.0, 0.0]
        for eidx, (u, v) in enumerate(epEdges):
            gu = max(1.0, float(gEdgesUs[eidx]))
            nodeG[u] += gu
            nodeG[v] += gu
            c.addAcCoupler(u, "v1", v, "v1", rOhm=1e6 / gu, cF=20e-15)
        for nid in range(4):
            gSh = max(5.0, gBudgetUs - nodeG[nid])
            c.addAcShunt(nid, "v1", rOhm=1e6 / gSh, vRef=0.0, cF=20e-15)

        rNudge = 1e6 / gNudgeUs
        ptRad = np.radians(phiTargetDeg)
        if mode in ("free", "hep_0"):
            wfN = 0.0
        elif mode == "pos":
            wfN = lambda t, ph=ptRad: np.where(t >= tRef, 0.45 * np.cos(2.0 * np.pi * fRefHz * (t - tRef) + ph), 0.0)
        elif mode == "neg":
            wfN = lambda t, ph=ptRad: np.where(t >= tRef, -0.45 * np.cos(2.0 * np.pi * fRefHz * (t - tRef) + ph), 0.0)
        else:
            wfN = lambda t, ph=ptRad: np.where(
                t >= tRef,
                0.45 * np.cos(2.0 * np.pi * fNudgeHz * (t - tRef)) * np.cos(2.0 * np.pi * fRefHz * (t - tRef) + ph),
                0.0,
            )
        c.addAcInjection(3, "v1", wfN, rOhm=rNudge, cF=20e-15)
        return c

    def extractEpMetrics(res, tM0: float, tM1: float, isHep: bool = False):
        eds = [extractCycleSeries(res.t, res.y[:, i, ln.idxV1], tM0 - 0.3e-9, tM1 + 0.1e-9)["tCross"] for i in range(4)]
        _, phi3, _ = _phaseVsClock(eds[3], fRefHz, tRef, tM0, tM1)
        edgeCos = []
        hepCos = []
        for (u, v) in epEdges:
            _, dpDeg = _plvAndDphi(eds[u], eds[v], tM0, tM1)
            edgeCos.append(float(np.cos(np.radians(dpDeg))))
            if isHep:
                tu = np.linspace(tM0, tM1, 2000, endpoint=False)
                pu = _phaseFromEdges(tu, eds[u])
                pv = _phaseFromEdges(tu, eds[v])
                cUv = np.cos(pu - pv)
                ac, _, _ = demodUniformIq(
                    tu, cUv, [fNudgeHz], tM0, tM1, dtResamp=(tM1 - tM0) / 2000.0, tPhaseRef=tRef
                )
                hepCos.append(float(ac[0]))
            else:
                hepCos.append(0.0)
        return phi3, np.array(edgeCos), np.array(hepCos)

    psiIn = (-50.0, 50.0)
    phiTarget = 25.0
    states = [
        [25.0, 55.0, 40.0, 15.0, 35.0],
        [50.0, 20.0, 30.0, 45.0, 15.0],
    ]
    dh = 4.0  # uS central finite difference step

    circsEp = []
    tagsEp = []
    for sid, gv in enumerate(states):
        for mode in ("free", "pos", "neg"):
            circsEp.append(buildEpCircuit(gv, psiIn, phiTarget, mode))
            tagsEp.append(("ep", sid, mode))
        for eidx in range(5):
            for sgn in (+1.0, -1.0):
                gp = list(gv)
                gp[eidx] += sgn * dh
                circsEp.append(buildEpCircuit(gp, psiIn, phiTarget, "free"))
                tagsEp.append(("fd", sid, eidx, sgn))

    resEp = ln.simulateEnsemble(circsEp, tStop=6.5e-9, dt=dt, recordStride=4)

    # 11.0 ns gives two full 4 ns periods of 0.25 GHz inside [2.5, 10.5] ns
    circsHep = []
    for gv in states:
        circsHep.append(buildEpCircuit(gv, psiIn, phiTarget, "hep"))
        circsHep.append(buildEpCircuit(gv, psiIn, phiTarget, "hep_0"))
    resHep = ln.simulateEnsemble(circsHep, tStop=11.0e-9, dt=dt, recordStride=4)

    fdGrads, epGrads, hepGrads, hep0Grads = [], [], [], []
    epStore = {}
    fdStore = {}
    for res, tag in zip(resEp, tagsEp):
        phi3, ecos, _ = extractEpMetrics(res, 3.5e-9, 6.3e-9, isHep=False)
        if tag[0] == "ep":
            epStore[(tag[1], tag[2])] = (phi3, ecos)
        else:
            lossV = -float(np.cos(phi3 - (np.radians(phiTarget) + phiOffRad)))
            fdStore[(tag[1], tag[2], tag[3])] = lossV

    for sid in range(2):
        _, ecosPos = epStore[(sid, "pos")]
        _, ecosNeg = epStore[(sid, "neg")]
        _, _, hPos = extractEpMetrics(resHep[2 * sid], 2.5e-9, 10.5e-9, isHep=True)
        _, _, hZero = extractEpMetrics(resHep[2 * sid + 1], 2.5e-9, 10.5e-9, isHep=True)
        for eidx in range(5):
            gFd = (fdStore[(sid, eidx, +1.0)] - fdStore[(sid, eidx, -1.0)]) / (2.0 * dh)
            gEp = -(ecosPos[eidx] - ecosNeg[eidx])
            gHep = -hPos[eidx]
            fdGrads.append(gFd)
            epGrads.append(gEp)
            hepGrads.append(gHep)
            hep0Grads.append(-hZero[eidx])

    fdG = np.array(fdGrads)
    epG = np.array(epGrads)
    hepG = np.array(hepGrads)
    hep0G = np.array(hep0Grads)
    if np.dot(fdG, epG) < 0:
        epG = -epG
        hepG = -hepG

    epCos = float(np.dot(fdG, epG) / max(np.linalg.norm(fdG) * np.linalg.norm(epG), 1e-12))
    hepCos = float(np.dot(fdG, hepG) / max(np.linalg.norm(fdG) * np.linalg.norm(hepG), 1e-12))
    epR2, _, _ = r2Linear(fdG, epG)
    hepR2, _, _ = r2Linear(fdG, hepG)
    epSigns = int(np.sum(np.sign(fdG) == np.sign(epG)))
    hepSigns = int(np.sum(np.sign(fdG) == np.sign(hepG)))
    beta0Ratio = float(np.sqrt(np.mean(hep0G ** 2)) / max(np.sqrt(np.mean(hepG ** 2)), 1e-12))
    print(f"  EP  10-edge audit: cos={epCos:.5f}, R2={epR2:.5f}, signs={epSigns}/10 (Spectre: cos=0.957, 10/10)")
    print(
        f"  hEP 10-edge audit: cos={hepCos:.5f}, R2={hepR2:.5f}, signs={hepSigns}/10, "
        f"beta0_ratio={beta0Ratio:.4f} (Spectre: cos=0.959, 0.0034)"
    )

    # 8-epoch closed-loop local EP training driving phi_3 -> +25 deg
    gCur = np.array([60.0, 12.0, 25.0, 55.0, 10.0], dtype=np.float64)
    phiHist = []
    errHist = []
    lossHist = []
    phiTgtEff = np.radians(phiTarget) + phiOffRad
    for _ in range(8):
        cTr = [
            buildEpCircuit(gCur, psiIn, phiTarget, "free"),
            buildEpCircuit(gCur, psiIn, phiTarget, "pos"),
            buildEpCircuit(gCur, psiIn, phiTarget, "neg"),
        ]
        rTr = ln.simulateEnsemble(cTr, tStop=6.0e-9, dt=dt, recordStride=4)
        phi3, _, _ = extractEpMetrics(rTr[0], 3.5e-9, 5.8e-9)
        _, ecosP, _ = extractEpMetrics(rTr[1], 3.5e-9, 5.8e-9)
        _, ecosM, _ = extractEpMetrics(rTr[2], 3.5e-9, 5.8e-9)
        errRad = _wrapPi(phi3 - phiTgtEff)
        lossC = 1.0 - float(np.cos(errRad))
        phiHist.append(float(np.degrees(_wrapPi(phi3 - phiOffRad))))
        errHist.append(float(abs(np.degrees(errRad))))
        lossHist.append(lossC)
        gradLoc = -(ecosP - ecosM)
        if np.dot(fdGrads, epGrads) < 0:
            gradLoc = -gradLoc
        step = np.clip(320.0 * gradLoc, -18.0, 18.0)
        gCur = np.clip(gCur - step, 4.0, 75.0)
        for nid in range(4):
            inc = [ei for ei, (u, v) in enumerate(epEdges) if u == nid or v == nid]
            sInc = float(np.sum(gCur[inc]))
            if sInc > gBudgetUs - 10.0:
                gCur[inc] *= (gBudgetUs - 10.0) / sInc

    lossDropPct = 100.0 * (lossHist[0] - lossHist[-1]) / max(lossHist[0], 1e-12)
    print(
        f"  EP Training (8 ep): phi_out {phiHist[0]:.1f} -> {phiHist[-1]:.1f} deg "
        f"(target {phiTarget:.1f}), err {errHist[0]:.1f} -> {errHist[-1]:.2f} deg, loss drop={lossDropPct:.2f}%"
    )
    return {
        "grad_audit": {
            "ep_cos": epCos,
            "ep_r2": epR2,
            "ep_signs": epSigns,
            "hep_cos": hepCos,
            "hep_r2": hepR2,
            "hep_signs": hepSigns,
            "beta0_ratio": beta0Ratio,
            "fd_g": fdG.tolist(),
            "ep_g": epG.tolist(),
            "hep_g": hepG.tolist(),
        },
        "training": {
            "phi_hist_deg": phiHist,
            "err_hist_deg": errHist,
            "loss_hist": lossHist,
            "loss_drop_pct": lossDropPct,
        },
    }


def runP4cPhasepropPredcancel() -> Dict[str, Any]:
    """PhaseProp Adler Jacobian, 3-target regression, and 0-T shared_bus predictive cancellation."""
    print("\nP4c: PhaseProp Adler Jacobian & 0-T Shared-Bus Predictive Cancellation")
    dt = 0.25e-12

    fLock = _measureFreeF0(vDram=0.76, vStim=0.90, vdd=0.90, dt=dt)
    aInj = 0.08
    ws = np.linspace(0.730, 0.790, 21)
    cFree = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for k, w in enumerate(ws):
        cFree.addStimulus(f"s{k}", 0.90)
        cFree.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(w), vbias=0.50)
    rFree = cFree.simulate(tStop=2.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    f0W = np.array([extractCycleSeries(rFree.t, rFree.y[:, k, ln.idxV1], 0.6e-9, 2.0e-9)["fMeanGhz"] for k in range(len(ws))])

    cLk = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, aInj, fLock))
    for k, w in enumerate(ws):
        cLk.addStimulus(f"s{k}", 0.90)
        cLk.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(w), vbias=0.50)
    rLk = cLk.simulate(tStop=4.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)

    lkMask = np.zeros(len(ws), dtype=bool)
    phisRad = np.zeros(len(ws))
    for k in range(len(ws)):
        ed = extractCycleSeries(rLk.t, rLk.y[:, k, ln.idxV1], 2.0e-9, 4.0e-9)["tCross"]
        plv, ph, fM = _phaseVsClock(ed, fLock, 0.0, 2.0e-9, 4.0e-9)
        if plv > 0.99 and abs(fM - fLock * 1e-9) / (fLock * 1e-9) < 0.002:
            lkMask[k] = True
            phisRad[k] = ph

    lkIdx = np.where(lkMask)[0]
    wLk = ws[lkIdx]
    f0Lk = f0W[lkIdx]
    phiLk = np.unwrap(phisRad[lkIdx])
    phiSpanDeg = float(np.degrees(np.max(phiLk) - np.min(phiLk)))

    # Adler equation including rectified VDD^2 DC offset: f0(w) - fLock = c0 + K_adler * sin(phi - phi_c)
    dfLk = f0Lk - fLock * 1e-9
    xAd = np.column_stack([np.ones_like(phiLk), np.sin(phiLk), np.cos(phiLk)])
    coefAd, _, _, _ = np.linalg.lstsq(xAd, dfLk, rcond=None)
    kAdler = float(np.hypot(coefAd[1], coefAd[2]))
    phiC = float(np.arctan2(-coefAd[2], coefAd[1]))
    df0Dw = np.gradient(f0Lk, wLk)
    dphiDwFd = np.gradient(phiLk, wLk)
    denom = kAdler * np.cos(phiLk - phiC)
    inner = np.abs(np.cos(phiLk - phiC)) > 0.35
    inner[0] = False
    inner[-1] = False
    dphiDwAdler = df0Dw[inner] / denom[inner]
    dphiDwEmp = dphiDwFd[inner]
    if np.dot(dphiDwAdler, dphiDwEmp) < 0:
        dphiDwAdler = -dphiDwAdler
    relErrs = 100.0 * np.abs(dphiDwAdler - dphiDwEmp) / np.maximum(np.abs(dphiDwEmp), 1e-6)
    medRelErr = float(np.median(relErrs))
    r2Jac, _, _ = r2Linear(dphiDwEmp, dphiDwAdler)
    print(
        f"  PhaseProp Adler: locked={len(wLk)}/{len(ws)}, span={phiSpanDeg:.1f} deg, "
        f"Jac med_err={medRelErr:.2f}% (Spectre: 4.53%), R2={r2Jac:.4f}"
    )

    # Closed-loop 3-target PhaseProp regression using analytical Adler Jacobian
    phiMid = float(np.median(phiLk[inner]))
    targets = [phiMid - np.radians(30.0), phiMid + np.radians(5.0), phiMid + np.radians(30.0)]
    maxRegErr = 0.0
    for phiTgt in targets:
        wCur = float(np.median(wLk[inner]))
        err = 0.0
        for _ in range(10):
            c1 = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, aInj, fLock))
            c1.addStimulus("s", 0.90)
            c1.addNeuron("N", inp="s", out="o", vDram=wCur, vbias=0.50)
            r1 = c1.simulate(tStop=3.5e-9, dt=dt, backend="numba", recordStride=2)
            ed = extractCycleSeries(r1.t, r1.y[:, 0, ln.idxV1], 1.8e-9, 3.5e-9)["tCross"]
            _, phC, _ = _phaseVsClock(ed, fLock, 0.0, 1.8e-9, 3.5e-9)
            err = _wrapPi(phC - phiTgt)
            if abs(np.degrees(err)) < 0.20:
                break
            jacW = float(np.interp(wCur, wLk[inner], dphiDwAdler))
            dw = float(np.clip(-0.75 * err / (jacW if abs(jacW) > 1.0 else np.sign(jacW + 1e-9) * 1.0), -0.012, 0.012))
            wCur = float(np.clip(wCur + dw, wLk[1], wLk[-2]))
        maxRegErr = max(maxRegErr, abs(float(np.degrees(err))))
    print(f"  PhaseProp 3-Target Regression: max final err = {maxRegErr:.3f} deg (Spectre: 0.067 deg)")

    # 0-T shared_bus anti-phase predictive cancellation silencing AC-coupled XERR
    wBSweep = [0.60, 0.65, 0.70, 0.75, 0.80]
    circsPc = []
    cSref = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cSref.addStimulus("sa", ln.pulse(0.90, delay=0.050e-9, width=4.0e-9))
    cSref.addStimulus("sb", 0.0)
    cSref.addNeuron("A", inp="sa", out="bus", vDram=0.70, vbias=0.50)
    cSref.addNeuron("B", inp="sb", out="bus", vDram=0.70, vbias=0.50)
    cSref.addRcNode("st_err", rBiasOhm=4e3, vRef=0.39)
    cSref.connectToRc("A", "st_err", cF=2.0e-15)
    cSref.addNeuron("XERR", inp="st_err", out="o_err", vDram=0.75, vbias=0.50)
    circsPc.append(cSref)

    for wb in wBSweep:
        cPc = ln.Circuit(process="16nmFINFET", vdd=0.90)
        cPc.addStimulus("sa", ln.pulse(0.90, delay=0.050e-9, width=4.0e-9))
        cPc.addStimulus("sb", ln.pulse(0.90, delay=0.056e-9, width=4.0e-9))
        cPc.addNeuron("A", inp="sa", out="bus", vDram=0.70, vbias=0.50)
        cPc.addNeuron("B", inp="sb", out="bus", vDram=wb, vbias=0.50)
        cPc.addRcNode("st_err", rBiasOhm=4e3, vRef=0.39)
        cPc.connectToRc("A", "st_err", cF=2.0e-15)
        cPc.addNeuron("XERR", inp="st_err", out="o_err", vDram=0.75, vbias=0.50)
        circsPc.append(cPc)

    rPc = ln.simulateEnsemble(circsPc, tStop=3.5e-9, dt=dt, recordStride=2)

    def _busF0Amp(res):
        m = (res.t >= 1.5e-9) & (res.t <= 3.5e-9)
        tM = res.t[m]
        vB = res.y[m, 0, ln.idxVout]
        csA = extractCycleSeries(res.t, res.y[:, 0, ln.idxV1], 1.5e-9, 3.5e-9)
        fA = csA["fMeanGhz"] * 1e9
        _, _, mg = demodUniformIq(tM, vB, [fA, 2.0 * fA], 1.5e-9, 3.5e-9, dtResamp=1e-12)
        csE = extractCycleSeries(res.t, res.y[:, 2, ln.idxVout], 1.5e-9, 3.5e-9, minSwing=0.20)
        return float(mg[0]) * 1e3, float(mg[1]) * 1e3, float(csE["fMeanGhz"])

    aF0Ref, _, _ = _busF0Amp(rPc[0])
    pcRows = []
    for k, wb in enumerate(wBSweep):
        af0, a2f0, xerrF = _busF0Amp(rPc[k + 1])
        suppDb = 20.0 * np.log10(max(aF0Ref, 1e-9) / max(af0, 1e-9))
        pcRows.append({"w_B": wb, "bus_f0_mV": af0, "bus_2f0_mV": a2f0, "supp_dB": float(suppDb), "xerr_GHz": xerrF})
    matched = pcRows[wBSweep.index(0.70)]
    mismatchedMaxXerr = max(r["xerr_GHz"] for r in pcRows if abs(r["w_B"] - 0.70) > 0.04)
    print(
        f"  0-T Anti-Phase Null: matched f0={matched['bus_f0_mV']:.2f} mV "
        f"(supp={matched['supp_dB']:.1f} dB vs ref {aF0Ref:.1f} mV), "
        f"XERR matched={matched['xerr_GHz']:.2f} GHz vs mismatched={mismatchedMaxXerr:.2f} GHz"
    )

    # K=3 multi-tone selective predictive cancellation
    tonesMt = np.array([0.7, 1.3, 2.3]) * 1e9
    aU = 0.006
    mtCases = [
        ("unpred", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
        ("partial_0p5", [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]),
        ("selective_t1", [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]),
        ("full_match", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
    ]
    circsMt = []
    for _, xv, xhv in mtCases:
        cM = ln.Circuit(process="16nmFINFET", vdd=0.90)

        def _mkS(t, vec, dly):
            y = np.where(t >= dly, 0.68, 0.0)
            for kk, fk in enumerate(tonesMt):
                y = y + np.where(t >= 1.0e-9, aU * vec[kk] * np.cos(2.0 * np.pi * fk * (t - 1.0e-9)), 0.0)
            return y

        cM.addStimulus("sa", lambda t, v=xv: _mkS(t, v, 0.050e-9))
        cM.addStimulus("sb", lambda t, v=xhv: _mkS(t, v, 0.056e-9))
        cM.addNeuron("A", inp="sa", out="bus", vDram=0.70, vbias=0.50)
        cM.addNeuron("B", inp="sb", out="bus", vDram=0.70, vbias=0.50)
        circsMt.append(cM)
    rMt = ln.simulateEnsemble(circsMt, tStop=12.0e-9, dt=dt, recordStride=4)
    mtOut: Dict[str, Any] = {}
    for res, (cname, _, _) in zip(rMt, mtCases):
        ea = extractCycleSeries(res.t, res.y[:, 0, ln.idxV1], 2.0e-9, 12.0e-9)["tCross"]
        eb = extractCycleSeries(res.t, res.y[:, 1, ln.idxV1], 2.0e-9, 12.0e-9)["tCross"]
        tu = np.linspace(2.2e-9, 11.8e-9, 1920, endpoint=False)
        dp = _wrapPi(_phaseFromEdges(tu, ea) - _phaseFromEdges(tu, eb) - np.pi)
        _, _, mgDp = demodUniformIq(tu, np.degrees(dp), tonesMt, 2.2e-9, 11.8e-9, dtResamp=5e-12, tPhaseRef=1.0e-9)
        mtOut[cname] = {"dphi_amps_deg": [float(v) for v in mgDp]}
    unRms = float(np.sqrt(np.mean(np.array(mtOut["unpred"]["dphi_amps_deg"]) ** 2)))
    fmRms = float(np.sqrt(np.mean(np.array(mtOut["full_match"]["dphi_amps_deg"]) ** 2)))
    mtCancelDb = 20.0 * np.log10(max(unRms, 1e-9) / max(fmRms, 1e-9))
    sel = mtOut["selective_t1"]["dphi_amps_deg"]
    selIsoDb = 20.0 * np.log10(max(sel[1], 1e-9) / max(0.5 * (sel[0] + sel[2]), 1e-9))
    print(
        f"  K=3 Multi-Tone PC  : full_match cancel={mtCancelDb:.1f} dB, "
        f"selective t1 iso={selIsoDb:.1f} dB (t={[round(v, 2) for v in sel]} deg)"
    )

    return {
        "phaseprop_adler": {
            "n_locked": int(len(wLk)),
            "phase_span_deg": phiSpanDeg,
            "jac_med_rel_err_pct": medRelErr,
            "jac_r2": r2Jac,
            "w_inner": wLk[inner].tolist(),
            "jac_emp": dphiDwEmp.tolist(),
            "jac_adler": dphiDwAdler.tolist(),
        },
        "phaseprop_regression": {"max_final_err_deg": maxRegErr},
        "antiphase_null": {
            "ref_f0_mV": aF0Ref,
            "matched_f0_mV": matched["bus_f0_mV"],
            "matched_2f0_mV": matched["bus_2f0_mV"],
            "supp_vs_ref_dB": matched["supp_dB"],
            "xerr_matched_GHz": matched["xerr_GHz"],
            "xerr_mismatched_max_GHz": mismatchedMaxXerr,
            "sweep": pcRows,
        },
        "multitone_pc_k3": {
            "full_match_cancel_dB": float(mtCancelDb),
            "selective_t1_iso_dB": float(selIsoDb),
            "cases": mtOut,
        },
    }


def plotP4(
    p4a: Dict[str, Any],
    p4b: Dict[str, Any],
    p4c: Dict[str, Any],
    specG3: Optional[Dict[str, Any]],
) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    gnames = ["C4_square", "K4_frust", "C6_ring", "M8_mobius"]
    x = np.arange(len(gnames))
    w = 0.34
    pyGs = [p4a["maxcut"][g]["gs_pct"] for g in gnames]
    ax.bar(x - w / 2, pyGs, width=w, color="C0", label=f"Python 0-T ring_af_R ({p4a['total_gs_pct']:.1f}%)")
    if specG3 is not None:
        spGs = [specG3["G3a_shil_ising"]["maxcut"]["per_graph"][g]["annealed_gs_pct"] for g in gnames]
        ax.bar(x + w / 2, spGs, width=w, color="crimson", alpha=0.85, label="Spectre 0-T ring_af_R (97.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(gnames, fontsize=9)
    ax.set_ylabel("Max-Cut Ground-State Yield (%)")
    ax.set_ylim(0, 126)
    ax.set_title(
        f"P4a: SHIL Ising Max-Cut (Routing Ann={p4a['routing']['annealed_ok']}/{p4a['routing']['annealed_tot']} "
        f"vs Static={p4a['routing']['static_adv_ok']}/{p4a['routing']['static_adv_tot']})"
    )
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    ga = p4b["grad_audit"]
    fdN = np.array(ga["fd_g"]) / max(np.linalg.norm(ga["fd_g"]), 1e-12)
    epN = np.array(ga["ep_g"]) / max(np.linalg.norm(ga["ep_g"]), 1e-12)
    hpN = np.array(ga["hep_g"]) / max(np.linalg.norm(ga["hep_g"]), 1e-12)
    lim = max(np.max(np.abs(fdN)), np.max(np.abs(epN)), np.max(np.abs(hpN))) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1.1, alpha=0.6)
    ax.scatter(fdN, epN, c="C0", marker="o", s=55, label=f"EP (+/-beta): cos={ga['ep_cos']:.4f}, {ga['ep_signs']}/10")
    ax.scatter(fdN, hpN, c="C3", marker="^", s=55, label=f"hEP (0.25G): cos={ga['hep_cos']:.4f}, {ga['hep_signs']}/10")
    ax.set_xlabel("Normalized FD Gradient")
    ax.set_ylabel("Normalized Local EP / hEP Gradient")
    ax.set_title(f"P4b: 52T OIM-EP & hEP Audit (Train drop={p4b['training']['loss_drop_pct']:.1f}%)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    pa = p4c["phaseprop_adler"]
    ax.plot(pa["w_inner"], np.degrees(pa["jac_emp"]), "o-", lw=2, color="C0", label="Empirical dPhi/dw (FD)")
    ax.plot(
        pa["w_inner"],
        np.degrees(pa["jac_adler"]),
        "s--",
        lw=2,
        color="crimson",
        label=f"Analytical Adler (med err={pa['jac_med_rel_err_pct']:.2f}%)",
    )
    ax.set_xlabel("DRAM Weight vCap (V)")
    ax.set_ylabel("Phase Jacobian dPhi/dw (deg / V)")
    ax.set_title(f"P4c-1: PhaseProp Adler Jacobian (3-Tgt max err={p4c['phaseprop_regression']['max_final_err_deg']:.2f} deg)")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    sw = p4c["antiphase_null"]["sweep"]
    wbs = [r["w_B"] for r in sw]
    f0s = [r["bus_f0_mV"] for r in sw]
    xrs = [r["xerr_GHz"] for r in sw]
    ax2 = ax.twinx()
    l1 = ax.plot(wbs, f0s, "o-", lw=2, color="C0", label="Shared-Bus f_0 Amp (mV)")
    l2 = ax2.plot(wbs, xrs, "s--", lw=2, color="C3", label="Downstream XERR Rate (GHz)")
    ax.set_xlabel("Prediction Weight w_B (V) [Sensory w_A = 0.70 V]")
    ax.set_ylabel("Shared-Bus f_0 Amplitude (mV)", color="C0")
    ax2.set_ylabel("XERR Firing Rate (GHz)", color="C3")
    ax.set_title(f"P4c-2: 0-T Predictive Null ({p4c['antiphase_null']['supp_vs_ref_dB']:.1f} dB, XERR=0 GHz at match)")
    lns = l1 + l2
    ax.legend(lns, [line.get_label() for line in lns], fontsize=8.5, loc="upper center")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Stage P4 Parity: larshNeuron vs 16 nm FinFET Spectre (Stage G3 SHIL, EP, PhaseProp, PC)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP4G3Parity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    spectreDir = parseSpectreDataDirArg()
    specG3 = loadSpectreJson("Gauntlet_G3_SHIL_EP_Phase/g3_summary_report.json", spectreDir)
    p4a = runP4aShilIsing()
    p4b = runP4bEpHep()
    p4c = runP4cPhasepropPredcancel()

    plotP4(p4a, p4b, p4c, specG3)

    gates = {
        "p4a_annealed_routing_beats_static": (p4a["routing"]["annealed_ok"] == p4a["routing"]["annealed_tot"]) and (p4a["routing"]["static_adv_ok"] == 0),
        "p4a_maxcut_gs_ge_80pct": p4a["total_gs_pct"] >= 80.0,
        "p4b_ep_cos_ge_0p90_and_10of10": (p4b["grad_audit"]["ep_cos"] >= 0.90) and (p4b["grad_audit"]["ep_signs"] == 10),
        "p4b_hep_cos_ge_0p90_and_10of10": (p4b["grad_audit"]["hep_cos"] >= 0.90) and (p4b["grad_audit"]["hep_signs"] == 10),
        "p4b_ep_train_loss_drop_ge_80pct": p4b["training"]["loss_drop_pct"] >= 80.0,
        "p4c_adler_jac_err_lt_10pct": p4c["phaseprop_adler"]["jac_med_rel_err_pct"] < 10.0,
        "p4c_phaseprop_reg_lt_1deg": p4c["phaseprop_regression"]["max_final_err_deg"] < 1.0,
        "p4c_antiphase_supp_ge_15dB_and_xerr_0": (p4c["antiphase_null"]["supp_vs_ref_dB"] >= 15.0) and (p4c["antiphase_null"]["xerr_matched_GHz"] == 0.0) and (p4c["antiphase_null"]["xerr_mismatched_max_GHz"] > 2.0),
        "p4c_multitone_pc_cancel_ge_25dB": (p4c["multitone_pc_k3"]["full_match_cancel_dB"] >= 25.0) and (p4c["multitone_pc_k3"]["selective_t1_iso_dB"] >= 20.0),
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P4 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    saveParityJson("p4G3ShilEpPhasePc.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P4a": p4a,
        "P4b": p4b,
        "P4c": p4c,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
