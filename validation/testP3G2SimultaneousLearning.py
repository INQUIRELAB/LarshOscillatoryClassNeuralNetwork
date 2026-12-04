#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P3 Parity Validation: Stage G2 Simultaneous Online Learning.
Validates larshNeuron (16nmFINFET) against Spectre Stage G2 reference thresholds:
  - P3a: 52T 2x2 FDM-MGD (resistive-RC 2-layer network, live 0.40 GHz 2D trajectory,
         4-checkpoint 16-component FD audit, live distortion, 15-epoch training)
  - P3b: 65T 3->2 DuplexProp XOR (resistive-RC differential network, simultaneous
         FM forward / 1.9 GHz AM DFA backward error, AM=0 bleed control, 15-ep XOR 4/4)
  - P3c: 26T FO=1 Stacked-Tail-3F (vDc=0.60 V Mod-6 K=4 pre x post x Vbias reward
         across 0.40..0.52 V + 0.56 V foldover ceiling check)

Optional external Spectre JSON overlay can be enabled via --spectreDataDir
or LARSH_SPECTRE_DATA_DIR. All 9 parity gates run standalone without it.

Outputs:
  - results/p3G2SimultaneousLearning.json
  - plots/figP3G2Parity.png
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
    blPhaseLeadCoeffs,
    demodUniformIq,
    ensureDirs,
    extractCycleSeries,
    loadSpectreJson,
    parseSpectreDataDirArg,
    plotsDir,
    r2Linear,
    saveParityJson,
)

# Stage G2 reference frequencies and patterns
g2aPertGhz = [1.1, 1.7, 2.3, 3.7]
g2aLiveGhz = 0.40
wStarG2a = np.array([0.64, 0.52, 0.54, 0.66], dtype=np.float64)
wInitG2a = np.array([0.50, 0.66, 0.66, 0.50], dtype=np.float64)

xorPatterns = [
    (0, 0, -1.0, [0.52, 0.52, 0.52]),
    (0, 1, +1.0, [0.52, 0.82, 0.67]),
    (1, 0, +1.0, [0.82, 0.52, 0.67]),
    (1, 1, -1.0, [0.82, 0.82, 0.82]),
]
dfaBVec = [-0.85, -0.85, +1.25]

mod6K4Ghz = [0.8, 2.0, 3.8, 6.2]
fIfGhz = 0.30


def _fitMultiFreq(tArr, yArr, freqsHz, tRef: float = 0.0):
    """Simultaneous ordinary-least-squares multi-tone fit matching Stage G2."""
    t = np.asarray(tArr, dtype=np.float64)
    y = np.asarray(yArr, dtype=np.float64)
    if len(t) < 2 * len(freqsHz) + 2:
        n = len(freqsHz)
        return 0.0, np.zeros(n), np.zeros(n), np.zeros(n)
    tau = t - tRef
    cols = [np.ones_like(tau)]
    for f in freqsHz:
        ang = 2.0 * np.pi * float(f) * tau
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    designMat = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(designMat, y, rcond=None)
    dcVal = float(beta[0])
    cosC = beta[1::2]
    sinC = beta[2::2]
    amps = np.hypot(cosC, sinC)
    return dcVal, cosC, sinC, amps


def _calibrateBlCapH(freqsHz, vDc: float = 0.60, dt: float = 0.25e-12):
    """Calibrate M11+C0 vCap transfer H(f) so BL cosine tones reach vCap flat and zero-phase."""
    aCal = 0.012
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for k, fk in enumerate(freqsHz):
        c.addStimulus(f"s{k}", 0.62)
        c.addNeuron(
            f"C{k}",
            inp=f"s{k}",
            out=f"o{k}",
            vDram=vDc,
            vbias=0.50,
            vWl=1.25,
            vBl=lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
    res = c.simulate(tStop=6.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    mags = np.empty(len(freqsHz), dtype=np.float64)
    phs = np.empty(len(freqsHz), dtype=np.float64)
    for k, fk in enumerate(freqsHz):
        ac, bs, mg = demodUniformIq(res.t, res.y[:, k, ln.idxVcap], [fk], 1.0e-9, 6.0e-9, dtResamp=2e-12)
        mags[k] = float(mg[0]) / aCal
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
    return mags, phs


def _calibrateActiveHmix(freqsStimHz, fIfHz: float = 0.3e9, vDc: float = 0.60, aCal: float = 0.015, dt: float = 0.25e-12):
    """Active heterodyne transfer calibration H_mix(f_k) on 26T FO=1 cell."""
    circs = []
    for fk in freqsStimHz:
        fb = fk + fIfHz
        c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
        c.addStimulus("s", lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t))
        c.addNeuron(
            "DRV",
            inp="s",
            out="bus",
            vDram=vDc,
            vbias=0.46,
            vWl=1.25,
            vBl=lambda t, f=fb: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
        c.addNeuron("RCV", inp="bus", out="o_r", vDram=0.90, vbias=0.50)
        circs.append(c)
    resL = ln.simulateEnsemble(circs, tStop=11.0e-9, dt=dt, recordStride=4)
    mags = np.empty(len(freqsStimHz), dtype=np.float64)
    phs = np.empty(len(freqsStimHz), dtype=np.float64)
    for k, res in enumerate(resL):
        cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], 1.0e-9, 11.0e-9, hystFrac=0.25)
        _, ac, bs, mg = _fitMultiFreq(cs["tMid"], cs["fInstGhz"], [fIfHz, freqsStimHz[k], freqsStimHz[k] + fIfHz])
        mags[k] = float(mg[0])
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
    return mags / max(float(mags[0]), 1e-12), phs


def _build52tG2aCircuit(weights, epsVec, hMag=None, hPh=None):
    """
    Stage G2a 52T (4-neuron) 2-layer network:
      Layer 1: H0, H1 (vbias=0.45 V) driven by 0.40 GHz 2D trajectory x0(t), x1(t)
      Passive resistive RC summing synapses:
        syn0: R00=24k (H0), R01=48k (H1), R_b0=60k to 0.52 V, C_s0=2.5 fF
        syn1: R10=48k (H0), R11=24k (H1), R_b1=60k to 0.52 V, C_s1=2.5 fF
      Layer 2: O0, O1 (vbias=0.50 V) driven by syn0, syn1.
    """
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    fLive = g2aLiveGhz * 1e9
    c.addStimulus("x0", lambda t: 0.62 + 0.045 * np.cos(2.0 * np.pi * fLive * t))
    c.addStimulus("x1", lambda t: 0.62 + 0.045 * np.sin(2.0 * np.pi * fLive * t))

    def makeBl(idx: int):
        w0 = float(weights[idx])
        ep = float(epsVec[idx])
        if abs(ep) <= 1e-9:
            return w0
        fk = g2aPertGhz[idx] * 1e9
        sc = 1.0 / max(float(hMag[idx]), 0.15) if hMag is not None else 1.0
        ph = float(hPh[idx]) if hPh is not None else 0.0
        acK, bsK = blPhaseLeadCoeffs(ep, 0.0, ph, scale=sc)
        return lambda t, w=w0, ac=acK, bs=bsK, f=fk: w + ac * np.cos(2.0 * np.pi * f * t) + bs * np.sin(2.0 * np.pi * f * t)

    wl = 1.25
    c.addNeuron("H0", inp="x0", out="oh0", vDram=float(weights[0]), vbias=0.45, vWl=wl, vBl=makeBl(0))
    c.addNeuron("H1", inp="x1", out="oh1", vDram=float(weights[1]), vbias=0.45, vWl=wl, vBl=makeBl(1))

    c.addRcNode("syn0", cGndF=2.5e-15, rBiasOhm=60e3, vRef=0.52, v0=0.55)
    c.addRcNode("syn1", cGndF=2.5e-15, rBiasOhm=60e3, vRef=0.52, v0=0.55)
    c.connectToRc("H0", "syn0", rOhm=24e3)
    c.connectToRc("H1", "syn0", rOhm=48e3)
    c.connectToRc("H0", "syn1", rOhm=48e3)
    c.connectToRc("H1", "syn1", rOhm=24e3)

    c.addNeuron("O0", inp="syn0", out="oo0", vDram=float(weights[2]), vbias=0.50, vWl=wl, vBl=makeBl(2))
    c.addNeuron("O1", inp="syn1", out="oo1", vDram=float(weights[3]), vbias=0.50, vWl=wl, vBl=makeBl(3))
    return c


def _extractG2aTraj(res, tW0: float = 1.0e-9, tW1: float = 11.0e-9):
    """Extract uniform 25 ps cycle-rate trajectories y0(t), y1(t) on a 10.0 ns window."""
    cs0 = extractCycleSeries(res.t, res.y[:, 2, ln.idxVout], tW0 - 0.1e-9, tW1 + 0.1e-9)
    cs1 = extractCycleSeries(res.t, res.y[:, 3, ln.idxVout], tW0 - 0.1e-9, tW1 + 0.1e-9)
    nG = 400  # 10.0 ns / 25 ps: integer periods for all 0.1 GHz multiples
    tg = tW0 + np.arange(nG, dtype=np.float64) * 25.0e-12
    y0 = np.interp(tg, cs0["tMid"], cs0["fInstGhz"])
    y1 = np.interp(tg, cs1["tMid"], cs1["fInstGhz"])
    return tg, y0, y1


def runP3aFdmMgd() -> Dict[str, Any]:
    """52T 2-layer FDM-MGD (4-ckpt 16-component FD audit, live distortion, 15-epoch training)."""
    print("\nP3a: 52T 2-Layer FDM-MGD (Stage G2a Resistive-RC Topology)")
    dt = 0.25e-12
    fPertHz = [f * 1e9 for f in g2aPertGhz]
    hMag, hPh = _calibrateBlCapH(fPertHz, vDc=0.60, dt=dt)
    epsV = 0.012
    tStop = 11.2e-9
    tW0, tW1 = 1.0e-9, 11.0e-9

    # Inter-layer RC synapse phase lag for Layer 1 tones (R_th = 24k||48k||60k = 12.63k, C = 2.5 fF)
    rTh = 1.0 / (1.0 / 24e3 + 1.0 / 48e3 + 1.0 / 60e3)
    synLag = [
        float(np.arctan(2.0 * np.pi * fPertHz[0] * rTh * 2.5e-15)),
        float(np.arctan(2.0 * np.pi * fPertHz[1] * rTh * 2.5e-15)),
        0.0,
        0.0,
    ]
    synInvMag = [
        float(np.hypot(1.0, 2.0 * np.pi * fPertHz[0] * rTh * 2.5e-15)),
        float(np.hypot(1.0, 2.0 * np.pi * fPertHz[1] * rTh * 2.5e-15)),
        1.0,
        1.0,
    ]

    rStar = _build52tG2aCircuit(wStarG2a, [0, 0, 0, 0]).simulate(tStop=tStop, dt=dt, backend="numba", recordStride=4)
    tg, tgtY0, tgtY1 = _extractG2aTraj(rStar, tW0, tW1)

    ckpts = [
        np.array([0.50, 0.66, 0.66, 0.50]),
        np.array([0.58, 0.58, 0.60, 0.58]),
        np.array([0.62, 0.54, 0.56, 0.63]),
        np.array([0.54, 0.62, 0.58, 0.62]),
    ]
    hFd = 0.006
    circsAll = []
    tagsAll = []
    for ci, wv in enumerate(ckpts):
        circsAll.append(_build52tG2aCircuit(wv, [0, 0, 0, 0]))
        tagsAll.append(("clean", ci))
        circsAll.append(_build52tG2aCircuit(wv, [epsV] * 4, hMag, hPh))
        tagsAll.append(("mgd", ci))
        for wi in range(4):
            for sgn in (+1.0, -1.0):
                wp = wv.copy()
                wp[wi] += sgn * hFd
                circsAll.append(_build52tG2aCircuit(wp, [0, 0, 0, 0]))
                tagsAll.append(("fd", ci, wi, sgn))

    resAll = ln.simulateEnsemble(circsAll, tStop=tStop, dt=dt, recordStride=4)

    cleanTr, mgdTr, fdLoss = {}, {}, {}
    fitF = fPertHz + [g2aLiveGhz * 1e9, 2.0 * g2aLiveGhz * 1e9]

    for res, tag in zip(resAll, tagsAll):
        _, y0, y1 = _extractG2aTraj(res, tW0, tW1)
        lT = 0.5 * ((y0 - tgtY0) ** 2 + (y1 - tgtY1) ** 2)
        if tag[0] == "clean":
            cleanTr[tag[1]] = (y0, y1, float(np.mean(lT)))
        elif tag[0] == "mgd":
            mgdTr[tag[1]] = (y0, y1, lT, float(np.mean(lT)))
        else:
            fdLoss[(tag[1], tag[2], tag[3])] = float(np.mean(lT))

    gTrueAll, gFdmAll = [], []
    gTrueL1, gFdmL1, gTrueL2, gFdmL2 = [], [], [], []
    liveDists = []

    for ci in range(len(ckpts)):
        yc0, yc1, _ = cleanTr[ci]
        ym0, ym1, lT, _ = mgdTr[ci]
        dcC0, cc0, sc0, _ = _fitMultiFreq(tg, yc0, [g2aLiveGhz * 1e9])
        dcC1, cc1, sc1, _ = _fitMultiFreq(tg, yc1, [g2aLiveGhz * 1e9])
        dcM0, cm0, sm0, _ = _fitMultiFreq(tg, ym0, [g2aLiveGhz * 1e9])
        dcM1, cm1, sm1, _ = _fitMultiFreq(tg, ym1, [g2aLiveGhz * 1e9])
        ang = 2.0 * np.pi * g2aLiveGhz * 1e9 * tg
        trC0 = dcC0 + cc0[0] * np.cos(ang) + sc0[0] * np.sin(ang)
        trC1 = dcC1 + cc1[0] * np.cos(ang) + sc1[0] * np.sin(ang)
        trM0 = dcM0 + cm0[0] * np.cos(ang) + sm0[0] * np.sin(ang)
        trM1 = dcM1 + cm1[0] * np.cos(ang) + sm1[0] * np.sin(ang)
        dist = 100.0 * float(
            np.sqrt(np.mean((trM0 - trC0) ** 2 + (trM1 - trC1) ** 2))
            / max(np.sqrt(np.mean(trC0 ** 2 + trC1 ** 2)), 1e-6)
        )
        liveDists.append(dist)

        _, lc, ls, _ = _fitMultiFreq(tg, lT, fitF)
        for wi in range(4):
            gt = (fdLoss[(ci, wi, +1.0)] - fdLoss[(ci, wi, -1.0)]) / (2.0 * hFd)
            proj = lc[wi] * np.cos(synLag[wi]) + ls[wi] * np.sin(synLag[wi])
            gm = (proj * synInvMag[wi]) / epsV
            gTrueAll.append(gt)
            gFdmAll.append(gm)
            if wi < 2:
                gTrueL1.append(gt)
                gFdmL1.append(gm)
            else:
                gTrueL2.append(gt)
                gFdmL2.append(gm)

    gtA = np.array(gTrueAll)
    gfA = np.array(gFdmAll)
    r2All, slAll, _ = r2Linear(gtA, gfA)
    cosAll = float(np.dot(gtA, gfA) / max(np.linalg.norm(gtA) * np.linalg.norm(gfA), 1e-12))
    r2L1, _, _ = r2Linear(np.array(gTrueL1), np.array(gFdmL1))
    r2L2, _, _ = r2Linear(np.array(gTrueL2), np.array(gFdmL2))
    signHits = int(np.sum(np.sign(gtA) == np.sign(gfA)))
    liveDistMean = float(np.mean(liveDists))
    print(
        f"  16-comp Grad Audit: R2_all={r2All:.5f} (L1={r2L1:.4f}, L2={r2L2:.5f}), "
        f"cos={cosAll:.5f}, signs={signHits}/16, live_dist={liveDistMean:.3f}%"
    )

    # 15-epoch closed-loop live FDM-MGD training from wInitG2a -> wStarG2a
    wCur = wInitG2a.copy()
    lossHist = []
    vSq = np.zeros(4)
    for ep in range(16):
        rEp = _build52tG2aCircuit(wCur, [epsV] * 4, hMag, hPh).simulate(
            tStop=tStop, dt=dt, backend="numba", recordStride=4
        )
        _, y0, y1 = _extractG2aTraj(rEp, tW0, tW1)
        lT = 0.5 * ((y0 - tgtY0) ** 2 + (y1 - tgtY1) ** 2)
        lossHist.append(float(np.mean(lT)))
        _, lc, ls, _ = _fitMultiFreq(tg, lT, fitF)
        gHat = np.array(
            [(lc[wi] * np.cos(synLag[wi]) + ls[wi] * np.sin(synLag[wi])) * synInvMag[wi] / epsV for wi in range(4)]
        )
        vSq = 0.7 * vSq + 0.3 * (gHat ** 2)
        lrVec = np.array([0.028, 0.028, 0.022, 0.022]) * (0.92 ** ep)
        step = np.clip(lrVec * gHat / (np.sqrt(vSq) + 1.0), -0.028, 0.028)
        wCur = np.clip(wCur - step, 0.45, 0.80)

    lossDropPct = 100.0 * (lossHist[0] - lossHist[-1]) / max(lossHist[0], 1e-12)
    wRmse = float(np.sqrt(np.mean((wCur - wStarG2a) ** 2)))
    print(
        f"  15-Epoch Live Training: loss {lossHist[0]:.2f} -> {lossHist[-1]:.4f} "
        f"(drop={lossDropPct:.2f}%), w_rmse={wRmse * 1e3:.1f} mV"
    )
    return {
        "grad_audit": {
            "all_r2": r2All,
            "all_cos": cosAll,
            "all_slope": slAll,
            "layer1_r2": r2L1,
            "layer2_r2": r2L2,
            "sign_hits": signHits,
            "live_distortion_pct": liveDistMean,
            "g_true": gtA.tolist(),
            "g_fdm": gfA.tolist(),
        },
        "training": {
            "loss_hist": lossHist,
            "loss_init": lossHist[0],
            "loss_final": lossHist[-1],
            "loss_drop_pct": lossDropPct,
            "w_final": wCur.tolist(),
            "w_rmse_V": wRmse,
        },
    }


def _build65tG2bCircuit(patIdx: int, wH, wPos, wNeg, wOutBias, amAmps):
    """Stage G2b 3->2 (65T) DuplexProp XOR circuit."""
    _, _, _, stimDcs = xorPatterns[patIdx]
    fFmProbe = 1.1e9
    fAmErr = 1.9e9
    c = ln.Circuit(process="16nmFINFET", vdd=0.90)

    c.addRcNode("syn_p", cGndF=14.0e-15, rBiasOhm=100e3, vRef=0.52, v0=0.55)
    c.addRcNode("syn_n", cGndF=14.0e-15, rBiasOhm=100e3, vRef=0.52, v0=0.55)

    for i in range(3):
        sDc = float(stimDcs[i])
        aAm = float(amAmps[i])
        c.addStimulus(f"sh{i}", lambda t, dc=sDc: dc + 0.012 * np.cos(2.0 * np.pi * fFmProbe * t))
        vbFn = (lambda t, a=aAm: 0.46 + a * np.cos(2.0 * np.pi * fAmErr * t)) if abs(aAm) > 1e-9 else 0.46
        c.addNeuron(f"XH{i}", inp=f"sh{i}", out=f"oh{i}", vDram=float(wH[i]), vbias=vbFn)
        rp = 24e3 / max(float(wPos[i]), 0.08)
        rn = 24e3 / max(float(wNeg[i]), 0.08)
        c.connectToRc(f"XH{i}", "syn_p", rOhm=rp)
        c.connectToRc(f"XH{i}", "syn_n", rOhm=rn)

    c.addNeuron("XOP", inp="syn_p", out="out_p", vDram=float(wOutBias[0]), vbias=0.50)
    c.addNeuron("XON", inp="syn_n", out="out_n", vDram=float(wOutBias[1]), vbias=0.50)
    return c


def _parseG2bResult(res, amAmps, tW0: float = 1.0e-9, tW1: float = 11.0e-9):
    fFmProbe = 1.1e9
    fAmErr = 1.9e9
    # 25% cycle hysteresis suppresses double-hump plateau splitting
    csP = extractCycleSeries(res.t, res.y[:, 3, ln.idxVout], tW0, tW1, hystFrac=0.25)
    csN = extractCycleSeries(res.t, res.y[:, 4, ln.idxVout], tW0, tW1, hystFrac=0.25)
    fP = csP["fMeanGhz"]
    fN = csN["fMeanGhz"]
    hFm, hAmCos = [], []
    for i in range(3):
        csH = extractCycleSeries(res.t, res.y[:, i, ln.idxVout], tW0, tW1, hystFrac=0.25)
        hFm.append(csH["fMeanGhz"])
        _, ec, _, _ = _fitMultiFreq(csH["tPk"], csH["vSwing"], [fAmErr, fFmProbe])
        hAmCos.append(float(ec[0]))
    return {
        "fP": fP,
        "fN": fN,
        "yDiff": fP - fN,
        "hFm": hFm,
        "hAmCos": hAmCos,
        "amInj": list(amAmps),
    }


def runP3bDuplexpropXor() -> Dict[str, Any]:
    """65T (3->2) DuplexProp full-duplex AM/FM XOR learning."""
    print("\nP3b: 65T 3->2 DuplexProp XOR (Stage G2b Resistive-RC Topology)")
    dt = 0.25e-12
    tStop = 11.2e-9
    tW0, tW1 = 1.0e-9, 11.0e-9

    # Misclassified initial weights (0/4 XOR, matching Stage G2b)
    wH = [0.64, 0.64, 0.62]
    wPos = [0.65, 0.65, 0.20]
    wNeg = [0.35, 0.35, 0.80]
    wOutBias = [0.65, 0.65]
    yTargetScale = 0.35

    prevErrs = [0.0, 0.0, 0.0, 0.0]
    mseHist, accHist = [], []
    amR2Hist = []
    maxFmBleedPct = 0.0
    finalYs = [0.0] * 4

    for ep in range(16):
        amPerPat = []
        for p in range(4):
            eP = prevErrs[p] if ep > 0 else (1.0 if xorPatterns[p][2] < 0 else -1.0)
            ampsP = [max(-0.045, min(0.045, 0.020 * dfaBVec[i] * eP)) for i in range(3)]
            amPerPat.append(ampsP)

        circs = [_build65tG2bCircuit(p, wH, wPos, wNeg, wOutBias, amPerPat[p]) for p in range(4)]
        runCtrl = ep in (0, 15)
        if runCtrl:
            for p in range(4):
                circs.append(_build65tG2bCircuit(p, wH, wPos, wNeg, wOutBias, [0.0, 0.0, 0.0]))
        resL = ln.simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)

        patRes = [_parseG2bResult(resL[p], amPerPat[p], tW0, tW1) for p in range(4)]
        ys = [r["yDiff"] for r in patRes]
        errs = [ys[p] - yTargetScale * xorPatterns[p][2] for p in range(4)]
        mse = float(sum(e * e for e in errs) / 4.0)
        nCorr = sum(1 for p in range(4) if (ys[p] * xorPatterns[p][2]) > 0.0)
        mseHist.append(mse)
        accHist.append(100.0 * nCorr / 4.0)
        finalYs = ys

        amInjAll = [x for p in range(4) for x in patRes[p]["amInj"]]
        amRecAll = [x for p in range(4) for x in patRes[p]["hAmCos"]]
        amR2, _, _ = r2Linear(np.array(amInjAll), np.array(amRecAll))
        amR2Hist.append(amR2)

        if runCtrl:
            ctrlRes = [_parseG2bResult(resL[4 + p], [0, 0, 0], tW0, tW1) for p in range(4)]
            for p in range(4):
                rc, ro = ctrlRes[p], patRes[p]
                yBleed = 100.0 * abs(ro["yDiff"] - rc["yDiff"]) / max(0.5 * (rc["fP"] + rc["fN"]), 1.0)
                hBleed = max(100.0 * abs(ro["hFm"][i] - rc["hFm"][i]) / max(rc["hFm"][i], 1.0) for i in range(3))
                maxFmBleedPct = max(maxFmBleedPct, yBleed, hBleed)

        if ep < 15:
            hMat = [patRes[p]["hFm"] for p in range(4)]
            hMeans = [sum(hMat[p][i] for p in range(4)) / 4.0 for i in range(3)]
            meanErr = sum(errs) / 4.0
            errsC = [e - meanErr for e in errs]
            lrOut, lrBias, lrHid = 1.40, 0.0022, 0.06
            bStep = max(-0.012, min(0.012, lrBias * meanErr))
            wOutBias[0] = max(0.55, min(0.75, wOutBias[0] - bStep))
            wOutBias[1] = max(0.55, min(0.75, wOutBias[1] + bStep))
            for i in range(3):
                gOutI = sum(errsC[p] * (hMat[p][i] - hMeans[i]) / 12.0 for p in range(4)) / 4.0
                dStep = max(-0.22, min(0.22, lrOut * gOutI))
                wPos[i] = max(0.08, min(1.35, wPos[i] - dStep))
                wNeg[i] = max(0.08, min(1.35, wNeg[i] + dStep))
                if ep >= 1:
                    gHidI = sum(patRes[p]["hAmCos"][i] * (xorPatterns[p][3][i] - 0.67) for p in range(4)) / 4.0
                    wH[i] = max(0.54, min(0.78, wH[i] - lrHid * gHidI))
            # Conductance balance sum(wPos) == sum(wNeg) == 1.50 avoids common-mode drift
            spW, snW = sum(wPos), sum(wNeg)
            wPos = [max(0.08, 1.50 * w / spW) for w in wPos]
            wNeg = [max(0.08, 1.50 * w / snW) for w in wNeg]
        prevErrs = errs[:]

    dropPct = 100.0 * (mseHist[0] - mseHist[-1]) / max(mseHist[0], 1e-12)
    amR2Med = float(np.median(amR2Hist))
    print(
        f"  65T DuplexProp XOR: MSE {mseHist[0]:.4f} -> {mseHist[-1]:.5f} (drop={dropPct:.2f}%), "
        f"Acc {accHist[0]:.0f}% -> {accHist[-1]:.0f}%, y={[round(v, 3) for v in finalYs]}"
    )
    print(
        f"  65T Duplex Audit  : max FM bleed={maxFmBleedPct:.3f}% (Spectre: 0.263%), "
        f"AM error R2={amR2Med:.5f} (ep0={amR2Hist[0]:.5f}, Spectre: 0.962)"
    )
    return {
        "max_fm_bleed_pct": maxFmBleedPct,
        "am_error_r2": float(amR2Hist[0]),
        "am_error_r2_median": amR2Med,
        "mse_init": mseHist[0],
        "mse_final": mseHist[-1],
        "loss_drop_pct": dropPct,
        "acc_init_pct": accHist[0],
        "acc_final_pct": accHist[-1],
        "mse_hist": mseHist,
        "preds_final": finalYs,
    }


def runP3cStackedTail3f() -> Dict[str, Any]:
    """26T FO=1 stacked-tail three-factor plasticity across Vbias in [0.40..0.52 V]."""
    print("\nP3c: 26T FO=1 Stacked-Tail-3F (Stage G2c vDc=0.60 V Mod-6 K=4)")
    dt = 0.25e-12
    tStop = 11.2e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    fStim = np.array(mod6K4Ghz, dtype=np.float64) * 1e9
    fIf = fIfGhz * 1e9
    fBl = fStim + fIf
    vDc = 0.60
    hMag, hPh = _calibrateActiveHmix(fStim, fIfHz=fIf, vDc=vDc, dt=dt)

    rng = np.random.default_rng(707)
    aS = 0.018
    basePairs = [
        (np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0, 1.0])),
        (np.array([1.0, 1.0, 1.0, 1.0]), np.array([-1.0, -1.0, -1.0, -1.0])),
        (np.array([1.0, -1.0, 1.0, -1.0]), np.array([1.0, 1.0, -1.0, -1.0])),
        (np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 0.0])),
    ]
    for _ in range(6):
        basePairs.append((rng.uniform(-1.0, 1.0, size=4), rng.uniform(-1.0, 1.0, size=4)))
    nVec = len(basePairs)
    xs = [p[0] * aS for p in basePairs]
    ws = [p[1] * aS for p in basePairs]
    dotsTrue = np.array([float(np.dot(x, w)) for x, w in zip(xs, ws)])

    vbs = [0.40, 0.44, 0.48, 0.52]
    perVb: Dict[str, Any] = {}
    all3fMeas = []
    slopes, envs = [], []

    for vb in vbs:
        circs = []
        for idx in range(nVec):
            def _sw(t, xv=xs[idx]):
                y = np.full_like(t, vDc, dtype=np.float64)
                for k in range(4):
                    y += xv[k] * np.cos(2.0 * np.pi * fStim[k] * t)
                return y

            def _bw(t, wv=ws[idx]):
                y = np.full_like(t, vDc, dtype=np.float64)
                for k in range(4):
                    acK, bsK = blPhaseLeadCoeffs(wv[k], 0.0, hPh[k], scale=1.0 / max(hMag[k], 0.15))
                    y += acK * np.cos(2.0 * np.pi * fBl[k] * t) + bsK * np.sin(2.0 * np.pi * fBl[k] * t)
                return y

            c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
            c.addStimulus("s", _sw)
            c.addNeuron("DRV", inp="s", out="bus", vDram=vDc, vbias=vb, vWl=1.25, vBl=_bw)
            # Load weight vDram=0.90 V prevents 1:1 resonant pulling against DRV near 39 GHz
            c.addNeuron("RCV", inp="bus", out="o_r", vDram=0.90, vbias=0.50)
            circs.append(c)
        resL = ln.simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=4)
        beats = np.empty(nVec)
        sws = np.empty(nVec)
        fDcs = np.empty(nVec)
        fitTones = [fIf] + list(fStim) + list(fBl)
        for idx, res in enumerate(resL):
            cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], tW0, tW1, hystFrac=0.25)
            fDc, ac, _, _ = _fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitTones)
            beats[idx] = float(ac[0])
            sws[idx] = cs["swingMeanV"]
            fDcs[idx] = fDc
        r2O, slO, _ = r2Linear(dotsTrue, beats)
        envM = float(np.mean(sws))
        slopes.append(slO)
        envs.append(envM)
        perVb[f"vb_{vb:.2f}V"] = {
            "outer_r2": r2O,
            "slope_GHz_per_V2": slO,
            "env_pp_mean_V": envM,
            "f_dc_mean_GHz": float(np.mean(fDcs)),
        }
        print(
            f"  Vbias={vb:.2f}V: outer R2={r2O:.6f}, slope={slO:.1f} GHz/V^2, "
            f"env_pp={envM:.4f} V, f_dc={np.mean(fDcs):.2f} GHz"
        )
        for idx in range(nVec):
            all3fMeas.append(beats[idx] * sws[idx])

    r2Rew, slRew, intRew = r2Linear(np.array(vbs), np.array(envs))
    all3fLinTrue = [d * (slRew * vb + intRew) for vb in vbs for d in dotsTrue]
    r23f, _, _ = r2Linear(np.array(all3fLinTrue), np.array(all3fMeas))
    gammaCv = 100.0 * float(np.std(slopes) / max(abs(np.mean(slopes)), 1e-9))
    print(
        f"  Stacked-Tail-3F Summary: min_outer_R2={min(v['outer_r2'] for v in perVb.values()):.5f}, "
        f"gamma_CV={gammaCv:.2f}%, reward_R2={r2Rew:.5f}, joint_3F_R2={r23f:.5f}"
    )
    return {
        "per_vbias": perVb,
        "min_outer_r2": float(min(v["outer_r2"] for v in perVb.values())),
        "gamma_cv_pct": gammaCv,
        "reward_env_r2": r2Rew,
        "reward_env_slope_V_per_V": slRew,
        "joint_3factor_r2": r23f,
        "vbs": vbs,
        "envs": envs,
        "all_3f_true": all3fLinTrue,
        "all_3f_meas": all3fMeas,
    }


def plotP3(
    p3a: Dict[str, Any],
    p3b: Dict[str, Any],
    p3c: Dict[str, Any],
    specG2: Optional[Dict[str, Any]],
) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    ga = p3a["grad_audit"]
    gt = np.array(ga["g_true"])
    gf = np.array(ga["g_fdm"])
    lim = max(np.max(np.abs(gt)), np.max(np.abs(gf))) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1.2, alpha=0.6)
    ax.scatter(
        gt,
        gf,
        c="C0",
        s=55,
        zorder=4,
        label=f"16-comp FDM vs FD\nR2={ga['all_r2']:.5f}, cos={ga['all_cos']:.5f}\nsigns={ga['sign_hits']}/16",
    )
    ax.set_xlabel("Finite-Difference Gradient (GHz^2/V)")
    ax.set_ylabel("Single-Pass Live FDM-MGD Gradient (GHz^2/V)")
    ax.set_title(f"P3a-1: 52T FDM-MGD Audit (Live dist={ga['live_distortion_pct']:.2f}%)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    lMgd = np.array(p3a["training"]["loss_hist"])
    lXor = np.array(p3b["mse_hist"])
    ax.semilogy(
        np.arange(len(lMgd)),
        lMgd / lMgd[0],
        "o-",
        lw=2,
        color="C0",
        label=f"52T FDM-MGD (drop={p3a['training']['loss_drop_pct']:.1f}%)",
    )
    ax.semilogy(
        np.arange(len(lXor)),
        lXor / lXor[0],
        "s-",
        lw=2,
        color="C2",
        label=f"65T DuplexProp XOR (drop={p3b['loss_drop_pct']:.1f}%, {p3b['acc_final_pct']:.0f}%)",
    )
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Normalized Loss (L / L_0)")
    ax.set_title("P3a-2 & P3b: Live Hardware Closed-Loop Convergence")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 0]
    ax.plot(p3c["vbs"], p3c["envs"], "o-", lw=2, color="C0", label=f"Python 26T (R2={p3c['reward_env_r2']:.4f})")
    if specG2 is not None:
        g2cBlock = next((val for key, val in specG2.items() if key.startswith("G2c_")), None)
        if g2cBlock is not None:
            spVbs = [0.40, 0.44, 0.48, 0.52]
            spEnv = [g2cBlock["per_reward_vbias"][f"vb_{v:.2f}V"]["env_pp_mean_V"] for v in spVbs]
            ax.plot(
                spVbs,
                spEnv,
                "s--",
                lw=2,
                color="crimson",
                label=f"Spectre 26T (R2={g2cBlock['reward_env_linear_r2']:.4f})",
            )
    ax.set_xlabel("Global Reward Rail Vbias (V)")
    ax.set_ylabel("Output Swing Envelope V_pp (V)")
    ax.set_title(f"P3c-1: Stacked-Tail-3F Reward Scaling (gamma_CV={p3c['gamma_cv_pct']:.2f}%)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.scatter(
        np.array(p3c["all_3f_true"]) * 1e3,
        p3c["all_3f_meas"],
        c="C1",
        s=45,
        label=f"Joint 3-Factor (Pre.Post)*Reward\nR2 = {p3c['joint_3factor_r2']:.5f} (Spectre: 0.9958)",
    )
    ax.set_xlabel("Ideal 3-Factor Target (mV^2 * V)")
    ax.set_ylabel("Hardware Readout Delta_f_IF * V_pp (GHz * V)")
    ax.set_title("P3c-2: 26T Stacked-Tail-3F Joint Three-Factor Plasticity")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Stage P3 Parity: larshNeuron vs 16 nm FinFET Spectre (Stage G2 Simultaneous Learning)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP3G2Parity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    spectreDir = parseSpectreDataDirArg()
    specG2 = loadSpectreJson("Gauntlet_G2_Simultaneous_Learning/g2_summary_report.json", spectreDir)
    p3a = runP3aFdmMgd()
    p3b = runP3bDuplexpropXor()
    p3c = runP3cStackedTail3f()

    plotP3(p3a, p3b, p3c, specG2)

    gates = {
        "p3a_grad_r2_ge_0p96_and_16of16_signs": (p3a["grad_audit"]["all_r2"] >= 0.96) and (p3a["grad_audit"]["sign_hits"] == 16),
        "p3a_live_distortion_lt_2pct": p3a["grad_audit"]["live_distortion_pct"] < 2.0,
        "p3a_loss_drop_ge_85pct": p3a["training"]["loss_drop_pct"] >= 85.0,
        "p3b_fm_bleed_lt_2pct": p3b["max_fm_bleed_pct"] < 2.0,
        "p3b_am_error_r2_ge_0p95": p3b["am_error_r2_median"] >= 0.95,
        "p3b_xor_4of4_and_loss_drop_ge_80pct": (p3b["acc_final_pct"] >= 99.9) and (p3b["loss_drop_pct"] >= 80.0),
        "p3c_outer_r2_ge_0p98": p3c["min_outer_r2"] >= 0.98,
        "p3c_reward_r2_ge_0p95": p3c["reward_env_r2"] >= 0.95,
        "p3c_joint_3f_r2_ge_0p98": p3c["joint_3factor_r2"] >= 0.98,
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P3 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    saveParityJson("p3G2SimultaneousLearning.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P3a": p3a,
        "P3b": p3b,
        "P3c": p3c,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
