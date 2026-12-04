#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Two-stage physics-locked calibration for the ``16nmFINFET`` process model
using the L-stable implicit TR-BDF2 integrator:

  Stage 1: Fit 12-parameter decoupled compact NMOS and PMOS I-V models
           (independent subthreshold slope ``nSub``, moderate-inversion knee
           ``kappa``, and strong-inversion velocity saturation ``alpha``/``theta``)
           to isolated 16nm FinFET DC I-V curves.
  Stage 2: With I-V physics locked, fit physical device and parasitic
           capacitances against both:
             (a) 21 stratified multi-VDD points from the 226,981-pt 3D Spectre cube
             (b) Phase-aligned ``vOut`` cycle waveforms from 5 reference Spectre
                 transient files spanning VDD = 0.50..0.90 V and vDram = 0.60..0.90 V.

Writes fitted parameters to ``calibration/fitted16nmFinfet.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

libRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if libRoot not in sys.path:
    sys.path.insert(0, libRoot)

from larshNeuron.core.circuit import simulateBatch
from larshNeuron.core.devices import nmosIdsNumpy, pmosIsdNumpy
from larshNeuron.core.processes import CircuitParasitics, ProcessModel, TransistorParams, idxVout

calDir = os.path.dirname(os.path.abspath(__file__))
refDir = os.path.join(calDir, "referenceData")
cubePath = os.environ.get("LARSH_3D_CUBE_PATH", os.path.join(refDir, "full3dCube.npz"))
outJson = os.path.join(calDir, "fitted16nmFinfet.json")
thermalVt = 8.617333262e-5 * (27.0 + 273.15)


def fitNmosIv():
    """Fit the 12-parameter decoupled NMOS I-V model to TT DC sweep data."""
    df = pd.read_csv(os.path.join(refDir, "nmos_iv_tt.csv"))
    vsb = df["vsb_V"].to_numpy(dtype=np.float64)
    vgs = df["vgs_V"].to_numpy(dtype=np.float64)
    vds = df["vds_V"].to_numpy(dtype=np.float64)
    idsTrue = df["ids_A"].to_numpy(dtype=np.float64)

    vs = vsb
    vg = vs + vgs
    vd = vs + vds
    mask = vds > 0.0
    vg, vd, vs, idsTrue = vg[mask], vd[mask], vs[mask], idsTrue[mask]
    iScale = float(np.max(idsTrue))
    floorI = 1e-12

    # [log10(i0), vth0, nSub, sigmaD, gammaB, alpha, theta, vdsat0, mDsat, beta, lambdaClm, kappa]
    x0 = np.array([-5.6, 0.34, 1.20, 0.04, 0.02, 1.55, 0.02, 0.04, 0.30, 2.5, 0.05, 0.50])
    lb = np.array([-8.0, 0.15, 1.02, 0.00, 0.00, 0.70, 0.00, 0.01, 0.05, 0.8, 0.00, 0.01])
    ub = np.array([-3.0, 0.55, 1.50, 0.20, 0.30, 2.80, 1.00, 0.40, 2.00, 6.0, 1.00, 10.0])

    def unpack(x):
        p = x.copy()
        p[0] = 10.0 ** x[0]
        return p

    def resid(x):
        p = unpack(x)
        pred = nmosIdsNumpy(vg, vd, vs, p, thermalVt)
        rLin = (pred - idsTrue) / iScale
        rLog = 0.12 * (np.log10(np.maximum(pred, floorI)) - np.log10(np.maximum(idsTrue, floorI)))
        return np.concatenate([rLin, rLog])

    res = least_squares(resid, x0, bounds=(lb, ub), max_nfev=1200, ftol=1e-11, xtol=1e-11)
    pFit = unpack(res.x)
    pred = nmosIdsNumpy(vg, vd, vs, pFit, thermalVt)
    rmse = float(np.sqrt(np.mean((pred - idsTrue) ** 2)))
    nrmsePct = rmse / iScale * 100.0
    r2 = 1.0 - float(np.sum((pred - idsTrue) ** 2) / np.sum((idsTrue - np.mean(idsTrue)) ** 2))
    print(f"[Stage 1] NMOS I-V fit: R^2 = {r2:.6f}, NRMSE = {nrmsePct:.3f}%, nSub = {pFit[2]:.3f}, kappa = {pFit[11]:.3f}")
    return pFit, {"r2": r2, "nrmsePct": nrmsePct, "imaxUa": iScale * 1e6}


def fitPmosIv():
    """Fit the 12-parameter decoupled PMOS I-V model to TT DC sweep data."""
    df = pd.read_csv(os.path.join(refDir, "pmos_iv_tt.csv"))
    vsg = df["vsg_V"].to_numpy(dtype=np.float64)
    vsd = df["vsd_V"].to_numpy(dtype=np.float64)
    isdTrue = df["isd_A"].to_numpy(dtype=np.float64)

    vddRef = 0.90
    vg = vddRef - vsg
    vd = vddRef - vsd
    mask = vsd > 0.0
    vg, vd, isdTrue = vg[mask], vd[mask], isdTrue[mask]
    iScale = float(np.max(isdTrue))
    floorI = 1e-12

    x0 = np.array([-5.7, 0.34, 1.20, 0.04, 0.00, 1.55, 0.02, 0.04, 0.30, 2.5, 0.06, 0.50])
    lb = np.array([-8.0, 0.15, 1.02, 0.00, 0.00, 0.70, 0.00, 0.01, 0.05, 0.8, 0.00, 0.01])
    ub = np.array([-3.0, 0.55, 1.50, 0.20, 0.01, 2.80, 1.00, 0.40, 2.00, 6.0, 1.00, 10.0])

    def unpack(x):
        p = x.copy()
        p[0] = 10.0 ** x[0]
        return p

    def resid(x):
        p = unpack(x)
        pred = pmosIsdNumpy(vg, vd, vddRef, p, thermalVt)
        rLin = (pred - isdTrue) / iScale
        rLog = 0.12 * (np.log10(np.maximum(pred, floorI)) - np.log10(np.maximum(isdTrue, floorI)))
        return np.concatenate([rLin, rLog])

    res = least_squares(resid, x0, bounds=(lb, ub), max_nfev=1200, ftol=1e-11, xtol=1e-11)
    pFit = unpack(res.x)
    pred = pmosIsdNumpy(vg, vd, vddRef, pFit, thermalVt)
    rmse = float(np.sqrt(np.mean((pred - isdTrue) ** 2)))
    nrmsePct = rmse / iScale * 100.0
    r2 = 1.0 - float(np.sum((pred - isdTrue) ** 2) / np.sum((isdTrue - np.mean(isdTrue)) ** 2))
    print(f"[Stage 1] PMOS I-V fit: R^2 = {r2:.6f}, NRMSE = {nrmsePct:.3f}%, nSub = {pFit[2]:.3f}, kappa = {pFit[11]:.3f}")
    return pFit, {"r2": r2, "nrmsePct": nrmsePct, "imaxUa": iScale * 1e6}


def extractNormalizedCycle(t, v, tStart, nPts=40):
    """Extract one steady-state cycle normalized to phase phi in [0, 1] at rising midpoint."""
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
    frac0 = (mid - vs[i0]) / max(vs[i0 + 1] - vs[i0], 1e-12)
    frac1 = (mid - vs[i1]) / max(vs[i1 + 1] - vs[i1], 1e-12)
    t0 = ts[i0] + frac0 * (ts[i0 + 1] - ts[i0])
    t1 = ts[i1] + frac1 * (ts[i1 + 1] - ts[i1])
    if t1 <= t0:
        return None
    phiT = np.linspace(t0, t1, nPts, endpoint=False)
    return np.interp(phiT, ts, vs)


def buildCalibrationTargets():
    """Load 21 multi-VDD scalar cube targets and 5 phase-aligned reference waveforms."""
    cube = np.load(cubePath)
    vdds, vstims, vdrms = cube["vdds"], cube["vstims"], cube["vdrms"]
    freq, eps, pk, tr = cube["freq_isi_GHz"], cube["eps_fJ"], cube["v_out_peak_V"], cube["v_out_trough_V"]

    wfFiles = {
        0: "wf_vdd0p90_s0p90_w0p90.csv",
        1: "wf_vdd0p90_s0p90_w0p60.csv",
        2: "wf_vdd0p90_s0p55_w0p90.csv",
        3: "wf_vdd0p70_s0p70_w0p70.csv",
        4: "wf_vdd0p50_s0p80_w0p80.csv",
    }

    pts = [
        (0.90, 0.90, 0.90),
        (0.90, 0.90, 0.60),
        (0.90, 0.55, 0.90),
        (0.70, 0.70, 0.70),
        (0.50, 0.80, 0.80),
        (0.90, 0.90, 0.80),
        (0.90, 0.90, 0.70),
        (0.90, 0.90, 0.50),
        (0.90, 0.90, 0.42),
        (0.90, 0.70, 0.90),
        (0.90, 0.65, 0.65),
        (0.80, 0.80, 0.80),
        (0.80, 0.90, 0.60),
        (0.80, 0.60, 0.85),
        (0.70, 0.90, 0.90),
        (0.70, 0.55, 0.75),
        (0.60, 0.90, 0.90),
        (0.60, 0.80, 0.80),
        (0.60, 0.60, 0.60),
        (0.50, 0.90, 0.90),
        (0.40, 0.80, 0.80),
    ]

    targets = []
    for idx, (vd, vs, vw) in enumerate(pts):
        i = int(np.argmin(np.abs(vdds - vd)))
        j = int(np.argmin(np.abs(vstims - vs)))
        k = int(np.argmin(np.abs(vdrms - vw)))
        refCycle = None
        if idx in wfFiles:
            dfW = pd.read_csv(os.path.join(refDir, wfFiles[idx]))
            refCycle = extractNormalizedCycle(
                dfW["time"].to_numpy(), dfW["net26"].to_numpy(), tStart=6.5e-9, nPts=40
            )
        targets.append(
            {
                "vdd": float(vdds[i]),
                "vstim": float(vstims[j]),
                "vdram": float(vdrms[k]),
                "vbias": round((0.50 / 0.90) * float(vdds[i]), 4),
                "freqGhz": float(freq[i, j, k]),
                "epsFj": float(eps[i, j, k]),
                "vPeak": float(pk[i, j, k]),
                "vTrough": float(tr[i, j, k]),
                "refCycle": refCycle,
            }
        )
    return targets


def makeProcess(nmosIv, pmosIv, capVec):
    """Assemble a candidate 16nmFINFET ProcessModel from Stage-1 I-V and capacitance vector."""
    (
        cGateN,
        cGdN,
        cGsN,
        cJdN,
        cGateP,
        cGdP,
        cJdP,
        cRingExtra,
        cOutExtra,
        cSrcExtra,
        cVgndExtra,
        cVddScale,
        cVddQuad,
        cOutVddScale,
        iScaleN,
        iScaleP,
        dvthN,
        dvthP,
    ) = capVec

    nIv = nmosIv.copy()
    pIv = pmosIv.copy()
    nIv[0] *= iScaleN
    pIv[0] *= iScaleP
    nIv[1] += dvthN
    pIv[1] += dvthP

    return ProcessModel(
        name="16nmFINFET",
        nodeNm=16.0,
        vddNominal=0.90,
        tempC=27.0,
        description="16nm FinFET typical-typical (TT) compact model calibrated for Larsh Neuron circuits.",
        nmos=TransistorParams(
            i0=float(nIv[0]),
            vth0=float(nIv[1]),
            nSub=float(nIv[2]),
            sigmaD=float(nIv[3]),
            gammaB=float(nIv[4]),
            alpha=float(nIv[5]),
            theta=float(nIv[6]),
            vdsat0=float(nIv[7]),
            mDsat=float(nIv[8]),
            beta=float(nIv[9]),
            lambdaClm=float(nIv[10]),
            kappa=float(nIv[11]),
            cGate=float(cGateN * 1e-16),
            cGd=float(cGdN * 1e-16),
            cGs=float(cGsN * 1e-16),
            cJd=float(cJdN * 1e-16),
            cJs=float(cJdN * 1e-16),
        ),
        pmos=TransistorParams(
            i0=float(pIv[0]),
            vth0=float(pIv[1]),
            nSub=float(pIv[2]),
            sigmaD=float(pIv[3]),
            gammaB=float(pIv[4]),
            alpha=float(pIv[5]),
            theta=float(pIv[6]),
            vdsat0=float(pIv[7]),
            mDsat=float(pIv[8]),
            beta=float(pIv[9]),
            lambdaClm=float(pIv[10]),
            kappa=float(pIv[11]),
            cGate=float(cGateP * 1e-16),
            cGd=float(cGdP * 1e-16),
            cGs=float(cGdP * 1e-16),
            cJd=float(cJdP * 1e-16),
            cJs=float(cJdP * 1e-16),
        ),
        parasitics=CircuitParasitics(
            c0Dram=10.0e-15,
            cRingNode=float(cRingExtra * 1e-16),
            cVgndExtra=float(cVgndExtra * 1e-16),
            cTailExtra=0.20e-16,  # Shared M10/M12 diffusion on series-stacked tail mid-node net10
            cOutExtra=float(cOutExtra * 1e-16),
            cSrcExtra=float(cSrcExtra * 1e-16),
            cVddScale=float(cVddScale),
            cVddQuad=float(cVddQuad),
            cVddRef=0.70,
            cOutVddScale=float(cOutVddScale),
            gLeakDram=1.0e-15,
            vbiasRatio=0.50 / 0.90,
        ),
    )


def fitStage2Joint(nmosIv, pmosIv):
    """Jointly fit device/parasitic capacitances to 3D cube scalars and reference cycles."""
    targets = buildCalibrationTargets()
    vdds = [t["vdd"] for t in targets]
    vstims = [t["vstim"] for t in targets]
    vdrms = [t["vdram"] for t in targets]
    vbiass = [t["vbias"] for t in targets]

    # Initial guess in units of 1e-16 F (100 aF) for capacitances.
    x0 = np.array([
        0.55, 0.14, 0.14, 0.06,   # nmos: cGate, cGd, cGs, cJd
        0.45, 0.16, 0.08,         # pmos: cGate, cGd, cJd
        0.05, 0.02, 0.05, 0.25,   # extras: ring, out, src, vgnd
        0.50, -0.50, 0.00,        # cVddScale, cVddQuad, cOutVddScale
        1.00, 1.00, 0.00, 0.00,   # iScaleN, iScaleP, dvthN, dvthP
    ])
    lb = np.array([
        0.15, 0.02, 0.02, 0.01,
        0.15, 0.02, 0.01,
        0.00, 0.00, 0.00, 0.00,
        -0.50, -3.50, -1.20,
        0.92, 0.92, -0.018, -0.018,
    ])
    ub = np.array([
        2.00, 0.70, 0.70, 0.40,
        2.00, 0.70, 0.40,
        1.20, 0.40, 0.40, 1.20,
        2.50, 3.50, 1.50,
        1.08, 1.08, 0.018, 0.018,
    ])

    p0 = makeProcess(nmosIv, pmosIv, x0)
    simulateBatch(
        vdds[:2], vstims[:2], vdrms[:2], vbiass[:2],
        process=p0, tStop=1.5e-9, stimDelay=0.2e-9, stimWidth=1.1e-9,
        dt=0.40e-12, method="trbdf2", recordStride=2,
    )

    evalCount = [0]

    def resid(x):
        evalCount[0] += 1
        proc = makeProcess(nmosIv, pmosIv, x)
        resSim, mets = simulateBatch(
            vdds, vstims, vdrms, vbiass,
            process=proc,
            tStop=3.0e-9,
            stimDelay=0.25e-9,
            stimWidth=2.5e-9,
            dt=0.35e-12,
            backend="numba",
            method="trbdf2",
            parallel=True,
            recordStride=2,
        )
        errs = []
        for idx, (tRef, m) in enumerate(zip(targets, mets)):
            fPred = m["freqGhz"]
            ePred = m["epsFj"]
            pkPred = m["vOutPeakV"]
            trPred = m["vOutTroughV"]
            if not np.isfinite(ePred) or fPred <= 0.0:
                errs.extend([3.0, 3.0, 2.0, 2.0])
                if tRef["refCycle"] is not None:
                    errs.extend([1.0] * len(tRef["refCycle"]))
            else:
                rF = 2.5 * (fPred - tRef["freqGhz"]) / max(tRef["freqGhz"], 1.0)
                rE = 2.0 * (ePred - tRef["epsFj"]) / max(tRef["epsFj"], 0.05)
                rPk = 1.5 * (pkPred - tRef["vPeak"]) / tRef["vdd"]
                rTr = 2.0 * (trPred - tRef["vTrough"]) / tRef["vdd"]
                errs.extend([rF, rE, rPk, rTr])
                if tRef["refCycle"] is not None:
                    odeCyc = extractNormalizedCycle(
                        resSim.t, resSim.y[:, idx, idxVout], tStart=1.2e-9, nPts=40
                    )
                    if odeCyc is None:
                        errs.extend([1.0] * len(tRef["refCycle"]))
                    else:
                        # Weight 40 shape samples to roughly 1.5x the scalar residual norm.
                        wSh = 0.25 / tRef["vdd"]
                        errs.extend((wSh * (odeCyc - tRef["refCycle"])).tolist())
        return np.asarray(errs, dtype=np.float64)

    t0 = time.time()
    res = least_squares(resid, x0, bounds=(lb, ub), diff_step=2e-2, max_nfev=220, ftol=1e-5, xtol=1e-5)
    dtS = time.time() - t0
    procFit = makeProcess(nmosIv, pmosIv, res.x)

    _, mets = simulateBatch(
        vdds, vstims, vdrms, vbiass,
        process=procFit,
        tStop=3.5e-9,
        stimDelay=0.3e-9,
        stimWidth=2.9e-9,
        dt=0.25e-12,
        backend="numba",
        method="trbdf2",
        parallel=True,
        recordStride=2,
    )
    fErrs, eErrs, pkErrs, trErrs = [], [], [], []
    print(f"\n[Stage 2 TR-BDF2 Joint Fit] Done in {dtS:.1f}s ({evalCount[0]} evals):")
    print(f"{'VDD':>5} {'Vst':>5} {'Vdr':>5} | {'F_ref':>7} {'F_ode':>7} {'Err%':>6} | {'E_ref':>7} {'E_ode':>7} {'Err%':>6} | {'Pk_r':>5} {'Pk_o':>5} | {'Tr_r':>6} {'Tr_o':>6}")
    for tRef, m in zip(targets, mets):
        fe = abs(m["freqGhz"] - tRef["freqGhz"]) / tRef["freqGhz"] * 100.0
        ee = abs(m["epsFj"] - tRef["epsFj"]) / tRef["epsFj"] * 100.0
        pke = abs(m["vOutPeakV"] - tRef["vPeak"]) / tRef["vdd"] * 100.0
        tre = abs(m["vOutTroughV"] - tRef["vTrough"]) / tRef["vdd"] * 100.0
        fErrs.append(fe)
        eErrs.append(ee)
        pkErrs.append(pke)
        trErrs.append(tre)
        print(
            f"{tRef['vdd']:5.2f} {tRef['vstim']:5.2f} {tRef['vdram']:5.2f} | "
            f"{tRef['freqGhz']:7.2f} {m['freqGhz']:7.2f} {fe:6.2f} | "
            f"{tRef['epsFj']:7.4f} {m['epsFj']:7.4f} {ee:6.2f} | "
            f"{tRef['vPeak']:5.3f} {m['vOutPeakV']:5.3f} | "
            f"{tRef['vTrough']:6.3f} {m['vOutTroughV']:6.3f}"
        )

    summary = {
        "freqMapePct": float(np.mean(fErrs)),
        "freqMedianErrPct": float(np.median(fErrs)),
        "epsMapePct": float(np.mean(eErrs)),
        "epsMedianErrPct": float(np.median(eErrs)),
        "vpeakMapePctVdd": float(np.mean(pkErrs)),
        "vtroughMapePctVdd": float(np.mean(trErrs)),
    }
    print(
        f"\n[Stage 2 Summary] Freq MAPE={summary['freqMapePct']:.2f}% (Med {summary['freqMedianErrPct']:.2f}%), "
        f"EPS MAPE={summary['epsMapePct']:.2f}% (Med {summary['epsMedianErrPct']:.2f}%), "
        f"Vpeak Err={summary['vpeakMapePctVdd']:.2f}% VDD, Vtrough Err={summary['vtroughMapePctVdd']:.2f}% VDD"
    )
    return procFit, summary


def main() -> None:
    nmosIv, nStats = fitNmosIv()
    pmosIv, pStats = fitPmosIv()
    procFit, s2Stats = fitStage2Joint(nmosIv, pmosIv)

    payload = {
        "processName": procFit.name,
        "stage1Nmos": nStats,
        "stage1Pmos": pStats,
        "stage2Circuit": s2Stats,
        "nmos": procFit.nmos.__dict__,
        "pmos": procFit.pmos.__dict__,
        "parasitics": procFit.parasitics.__dict__,
    }
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved calibrated parameters -> {outJson}")


if __name__ == "__main__":
    main()
