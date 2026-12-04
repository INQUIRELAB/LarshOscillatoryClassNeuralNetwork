#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P2 Parity Validation: Stage G1 Operators & Precision Boosters.
Validates larshNeuron (16nmFINFET) against Spectre Stage G1 reference thresholds:
  - P2a: 13T Mod-6 K=4 & K=8 heterodyne dot product vs homodyne control
  - P2b: 13T 16-ch I/Q multiplexing + K=4 complex Hermitian dot product
  - P2c: 26T FO=1 simultaneous 4-FM + 4-AM (8-ch dual-port, a_am/a_fm >= 2.8)
  - P2d: 13T radix-16 bit-slicing (25/25 int8, >= 8 ENOB) + 26T diff pair (K=2, 5, 8 IMD2 cancel)

Optional external Spectre JSON overlay can be enabled via --spectreDataDir
or LARSH_SPECTRE_DATA_DIR. All 10 parity gates run standalone without it.

Outputs:
  - results/p2G1OperatorsPrecision.json
  - plots/figP2G1Parity.png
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
    fitMultiFreq,
    loadSpectreJson,
    parseSpectreDataDirArg,
    plotsDir,
    r2Linear,
    saveParityJson,
)

hetMod6Ghz = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
hetK4Idx = [0, 1, 2, 4]
fIfGhz = 0.30


def _calibrateActiveHmix(
    freqsStimHz: np.ndarray,
    fIfHz: float = 0.3e9,
    vDc: float = 0.60,
    aCal: float = 0.015,
    dt: float = 0.25e-12,
):
    """
    Active heterodyne transfer calibration H_mix(f_k) capturing the M11+C0 low-pass pole,
    M12 C_gd feedthrough, and ring phase lag. Returns normalized (hMagRel, hPhRad).
    """
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for k, fk in enumerate(freqsStimHz):
        fb = fk + fIfHz
        c.addStimulus(f"s{k}", lambda t, f=fk: vDc + aCal * np.cos(2.0 * np.pi * f * t))
        c.addNeuron(
            f"C{k}",
            inp=f"s{k}",
            out=f"o{k}",
            vDram=vDc,
            vbias=0.50,
            vWl=1.25,
            vBl=lambda t, f=fb: vDc + aCal * np.cos(2.0 * np.pi * f * t),
        )
    res = c.simulate(tStop=11.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    mags = np.empty(len(freqsStimHz), dtype=np.float64)
    phs = np.empty(len(freqsStimHz), dtype=np.float64)
    for k in range(len(freqsStimHz)):
        cs = extractCycleSeries(res.t, res.y[:, k, ln.idxVout], 1.0e-9, 11.0e-9)
        _, ac, bs, mg = fitMultiFreq(
            cs["tMid"], cs["fInstGhz"], [fIfHz, freqsStimHz[k], freqsStimHz[k] + fIfHz]
        )
        mags[k] = float(mg[0])
        # cos(w_s t) * cos((w_s+w_if)t + phi_bl) -> 0.5*(cos(phi_bl)*cos - sin(phi_bl)*sin)
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
    magsRel = mags / max(float(mags[0]), 1e-12)
    return magsRel, phs


def runP2aHeterodyneDot() -> Dict[str, Any]:
    """13T Mod-6 K=4 & K=8 heterodyne dot product vs homodyne control."""
    print("\nP2a: 13T Mod-6 K=4 & K=8 Heterodyne Dot vs Homodyne Control")
    dt = 0.25e-12
    tStop = 11.0e-9
    tW0, tW1 = 1.0e-9, 11.0e-9  # 10.0 ns window (integer cycles of 0.1 GHz)
    fIf = fIfGhz * 1e9
    vDc = 0.60  # Stage G1a series-stacked tail operating point
    rng = np.random.default_rng(42)

    out: Dict[str, Any] = {"modes": {}}

    for numK in (4, 8):
        # Mod-6 IMD2+IMD3-free grid (f_stim == 2 mod 6 in 0.1 GHz units, f_IF == 3 mod 6)
        if numK == 4:
            fStim = np.array([hetMod6Ghz[i] for i in hetK4Idx], dtype=np.float64) * 1e9
        else:
            fStim = np.array(hetMod6Ghz, dtype=np.float64) * 1e9
        fBl = fStim + fIf
        hMag, hPh = _calibrateActiveHmix(fStim, fIfHz=fIf, vDc=vDc, dt=dt)
        aScale = 0.016 if numK == 4 else 0.0085

        xs = []
        ws = []
        labels = []
        for _ in range(12):
            xs.append(rng.uniform(-1.0, 1.0, size=numK) * aScale)
            ws.append(rng.uniform(-1.0, 1.0, size=numK) * aScale)
            labels.append("rand")
        xs.append(np.ones(numK) * aScale)
        ws.append(np.zeros(numK))
        labels.append("xonly")
        for _ in range(3):
            x0 = rng.uniform(-1.0, 1.0, size=numK)
            w0 = rng.uniform(-1.0, 1.0, size=numK)
            w0 -= (np.dot(x0, w0) / np.dot(x0, x0)) * x0
            w0 = w0 / max(np.max(np.abs(w0)), 1e-9)
            xs.append(x0 * aScale)
            ws.append(w0 * aScale)
            labels.append("orth")

        for eqMode in ("eq", "raw"):
            c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
            for idx, (xv, wv) in enumerate(zip(xs, ws)):
                def _sWf(t, xVec=xv, fs=fStim):
                    y = np.full_like(t, vDc, dtype=np.float64)
                    for k in range(len(fs)):
                        y += xVec[k] * np.cos(2.0 * np.pi * fs[k] * t)
                    return y

                def _bWf(t, wVec=wv, fb=fBl, hm=hMag, hp=hPh, eq=(eqMode == "eq")):
                    y = np.full_like(t, vDc, dtype=np.float64)
                    for k in range(len(fb)):
                        if eq:
                            acK, bsK = blPhaseLeadCoeffs(wVec[k], 0.0, hp[k], scale=1.0 / max(hm[k], 0.1))
                            y += acK * np.cos(2.0 * np.pi * fb[k] * t) + bsK * np.sin(2.0 * np.pi * fb[k] * t)
                        else:
                            y += wVec[k] * np.cos(2.0 * np.pi * fb[k] * t)
                    return y

                c.addStimulus(f"s{idx}", _sWf)
                c.addNeuron(f"N{idx}", inp=f"s{idx}", out=f"o{idx}", vDram=vDc, vbias=0.50, vWl=1.25, vBl=_bWf)
            res = c.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)

            dotsTrue = np.array([float(np.dot(x, w)) for x, w in zip(xs, ws)])
            ifCos = np.empty(len(xs), dtype=np.float64)
            ifSin = np.empty(len(xs), dtype=np.float64)
            fitTones = [fIf] + list(fStim) + list(fBl)
            for idx in range(len(xs)):
                cs = extractCycleSeries(res.t, res.y[:, idx, ln.idxVout], tW0, tW1)
                _, ac, bs, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitTones)
                ifCos[idx] = float(ac[0])
                ifSin[idx] = float(bs[0])

            rIdx = [i for i, lb in enumerate(labels) if lb == "rand"]
            xoI = labels.index("xonly")
            orIdx = [i for i, lb in enumerate(labels) if lb == "orth"]

            r2Cos, _, _ = r2Linear(dotsTrue[rIdx], ifCos[rIdx])
            if eqMode == "raw":
                phiOpt = float(np.arctan2(np.dot(dotsTrue[rIdx], ifSin[rIdx]), np.dot(dotsTrue[rIdx], ifCos[rIdx])))
                proj = ifCos * np.cos(phiOpt) + ifSin * np.sin(phiOpt)
            else:
                phiOpt = 0.0
                proj = ifCos
            r2Ev, slEv, _ = r2Linear(dotsTrue[rIdx], proj[rIdx])
            fsGhz = abs(slEv) * numK * (aScale ** 2)
            xoPct = 100.0 * abs(proj[xoI]) / max(fsGhz, 1e-9)
            orthPct = 100.0 * float(np.max(np.abs(proj[orIdx]))) / max(fsGhz, 1e-9)

            key = f"het_{eqMode}_k{numK}"
            out["modes"][key] = {
                "r2_cos": r2Cos,
                "r2_eval": r2Ev,
                "slope_GHz_per_V2": slEv,
                "anchor_phase_deg": float(np.degrees(phiOpt)),
                "xonly_bias_pct_FS": xoPct,
                "orth_max_bias_pct_FS": orthPct,
                "dots_true": dotsTrue[rIdx].tolist(),
                "proj_GHz": proj[rIdx].tolist(),
            }
            print(
                f"  {key:14s}: R2_cos={r2Cos:.6f}, R2_eval={r2Ev:.6f}, slope={slEv:.1f} GHz/V^2, "
                f"xonly={xoPct:.3f}% FS, orth={orthPct:.3f}% FS"
            )

        # Homodyne control on K=4 (f_bl == f_stim, DC shift f_dc - f0)
        if numK == 4:
            cH = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
            cH.addStimulus("s_ref", vDc)
            cH.addNeuron("N_ref", inp="s_ref", out="o_ref", vDram=vDc, vbias=0.50, vWl=1.25, vBl=vDc)
            for idx, (xv, wv) in enumerate(zip(xs, ws)):
                def _shWf(t, xVec=xv, fs=fStim):
                    y = np.full_like(t, vDc, dtype=np.float64)
                    for k in range(len(fs)):
                        y += xVec[k] * np.cos(2.0 * np.pi * fs[k] * t)
                    return y

                def _bhWf(t, wVec=wv, fs=fStim, hm=hMag, hp=hPh):
                    y = np.full_like(t, vDc, dtype=np.float64)
                    for k in range(len(fs)):
                        acK, bsK = blPhaseLeadCoeffs(wVec[k], 0.0, hp[k], scale=1.0 / max(hm[k], 0.1))
                        y += acK * np.cos(2.0 * np.pi * fs[k] * t) + bsK * np.sin(2.0 * np.pi * fs[k] * t)
                    return y

                cH.addStimulus(f"s{idx}", _shWf)
                cH.addNeuron(f"N{idx}", inp=f"s{idx}", out=f"o{idx}", vDram=vDc, vbias=0.50, vWl=1.25, vBl=_bhWf)
            resH = cH.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)
            f0H = extractCycleSeries(resH.t, resH.y[:, 0, ln.idxVout], tW0, tW1)["fMeanGhz"]
            dfH = np.empty(len(xs), dtype=np.float64)
            for idx in range(len(xs)):
                cs = extractCycleSeries(resH.t, resH.y[:, idx + 1, ln.idxVout], tW0, tW1)
                dfH[idx] = cs["fMeanGhz"] - f0H
            rIdx = [i for i, lb in enumerate(labels) if lb == "rand"]
            xoI = labels.index("xonly")
            orIdx = [i for i, lb in enumerate(labels) if lb == "orth"]
            r2H, _, _ = r2Linear(dotsTrue[rIdx], dfH[rIdx])
            fsH = abs(out["modes"]["het_eq_k4"]["slope_GHz_per_V2"]) * numK * (aScale ** 2)
            xoH = 100.0 * abs(dfH[xoI]) / max(fsH, 1e-9)
            orH = 100.0 * float(np.max(np.abs(dfH[orIdx]))) / max(fsH, 1e-9)
            x2RejDb = 20.0 * np.log10(max(xoH, 1e-6) / max(out["modes"]["het_eq_k4"]["xonly_bias_pct_FS"], 1e-6))
            out["modes"]["homodyne_ctrl_k4"] = {
                "r2_raw": r2H,
                "xonly_bias_pct_FS": xoH,
                "orth_max_bias_pct_FS": orH,
            }
            out["x2_rejection_vs_homodyne_dB"] = float(x2RejDb)
            print(f"  homodyne_ctrl : R2={r2H:.4f}, xonly={xoH:.1f}% FS, orth={orH:.1f}% FS -> |x|^2 rej = {x2RejDb:.1f} dB")
    return out


def runP2bIqAndComplexDot() -> Dict[str, Any]:
    """13T 16-ch I/Q multiplexing and K=4 complex Hermitian dot product."""
    print("\nP2b: 13T 16-ch I/Q Multiplexing & K=4 Complex Hermitian Dot")
    dt = 0.25e-12
    tStop = 11.0e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    vDc = 0.65
    rng = np.random.default_rng(77)

    # 16-channel I/Q (K=8 tones on V_stim)
    numK = 8
    fIq = np.array([0.6 + 1.2 * k for k in range(numK)], dtype=np.float64) * 1e9
    aIq = 0.010
    cases = [
        ("pure_I", np.ones(numK), np.zeros(numK)),
        ("pure_Q", np.zeros(numK), np.ones(numK)),
    ]
    for rI in range(4):
        cases.append((f"rand_{rI}", rng.uniform(-1.0, 1.0, size=numK), rng.uniform(-1.0, 1.0, size=numK)))

    cIq = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for idx, (_, iv, qv) in enumerate(cases):
        def _iqWf(t, ivec=iv, qvec=qv, fs=fIq):
            y = np.full_like(t, vDc, dtype=np.float64)
            for k in range(len(fs)):
                ang = 2.0 * np.pi * fs[k] * t
                y += aIq * (ivec[k] * np.cos(ang) + qvec[k] * np.sin(ang))
            return y
        cIq.addStimulus(f"s{idx}", _iqWf)
        cIq.addNeuron(f"N{idx}", inp=f"s{idx}", out=f"o{idx}", vDram=0.80, vbias=0.50)
    rIq = cIq.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)

    recI = []
    recQ = []
    for idx in range(len(cases)):
        cs = extractCycleSeries(rIq.t, rIq.y[:, idx, ln.idxVout], tW0, tW1)
        ac, bs, _ = demodUniformIq(cs["tMid"], cs["fInstGhz"], fIq, tW0, tW1, dtResamp=5e-12)
        recI.append(ac)
        recQ.append(bs)

    pureIIso = 20.0 * np.log10(np.sqrt(np.mean(recI[0] ** 2)) / max(np.sqrt(np.mean(recQ[0] ** 2)), 1e-12))
    pureQIso = 20.0 * np.log10(np.sqrt(np.mean(recQ[1] ** 2)) / max(np.sqrt(np.mean(recI[1] ** 2)), 1e-12))
    phErr = np.arctan2(recQ[0], recI[0])
    randR2s = []
    for idx in range(2, len(cases)):
        _, ivT, qvT = cases[idx]
        zRec = (recI[idx] + 1j * recQ[idx]) * np.exp(-1j * phErr)
        yTrue = np.concatenate([ivT, qvT])
        yHat = np.concatenate([zRec.real, zRec.imag])
        r2V, _, _ = r2Linear(yTrue, yHat)
        randR2s.append(r2V)
    print(f"  16-ch I/Q: pure_I_iso={pureIIso:.1f} dB, pure_Q_iso={pureQIso:.1f} dB, min_rand_R2={min(randR2s):.6f}")

    # K=4 complex Hermitian dot product z = sum_k x_k * conj(w_k) on Mod-6 grid
    kc = 4
    fC = np.array([hetMod6Ghz[i] for i in hetK4Idx], dtype=np.float64) * 1e9
    fIf = fIfGhz * 1e9
    fCb = fC + fIf
    vDcC = 0.60
    hMag, hPh = _calibrateActiveHmix(fC, fIfHz=fIf, vDc=vDcC, dt=dt)
    aC = 0.014

    nC = 12
    xC = (rng.uniform(-1.0, 1.0, size=(nC, kc)) + 1j * rng.uniform(-1.0, 1.0, size=(nC, kc))) * aC
    wC = (rng.uniform(-1.0, 1.0, size=(nC, kc)) + 1j * rng.uniform(-1.0, 1.0, size=(nC, kc))) * aC
    zTrue = np.sum(xC * np.conj(wC), axis=1)

    cHd = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for idx in range(nC):
        def _xsWf(t, xv=xC[idx], fs=fC):
            y = np.full_like(t, vDcC, dtype=np.float64)
            for k in range(len(fs)):
                ang = 2.0 * np.pi * fs[k] * t
                y += xv[k].real * np.cos(ang) + xv[k].imag * np.sin(ang)
            return y

        def _wbWf(t, wv=wC[idx], fb=fCb, hm=hMag, hp=hPh):
            y = np.full_like(t, vDcC, dtype=np.float64)
            for k in range(len(fb)):
                acK, bsK = blPhaseLeadCoeffs(wv[k].real, wv[k].imag, hp[k], scale=1.0 / max(hm[k], 0.1))
                ang = 2.0 * np.pi * fb[k] * t
                y += acK * np.cos(ang) + bsK * np.sin(ang)
            return y

        cHd.addStimulus(f"s{idx}", _xsWf)
        cHd.addNeuron(f"N{idx}", inp=f"s{idx}", out=f"o{idx}", vDram=vDcC, vbias=0.50, vWl=1.25, vBl=_wbWf)
    rHd = cHd.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)

    reM = np.empty(nC)
    imM = np.empty(nC)
    fitC = [fIf] + list(fC) + list(fCb)
    for idx in range(nC):
        cs = extractCycleSeries(rHd.t, rHd.y[:, idx, ln.idxVout], tW0, tW1)
        _, ac, bs, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitC)
        # Re(x * conj(w)) maps to +cos(w_if t); Im(x * conj(w)) maps to -sin(w_if t)
        reM[idx] = float(ac[0])
        imM[idx] = float(-bs[0])
    r2Re, slRe, _ = r2Linear(zTrue.real, reM)
    r2Im, slIm, _ = r2Linear(zTrue.imag, imM)
    print(f"  K=4 Complex Dot: Re R2={r2Re:.6f} (sl={slRe:.1f}), Im R2={r2Im:.6f} (sl={slIm:.1f})")

    return {
        "iq_16ch": {
            "pure_I_raw_iso_dB": float(pureIIso),
            "pure_Q_raw_iso_dB": float(pureQIso),
            "rand_vec_r2_min": float(min(randR2s)),
            "rand_vec_r2_mean": float(np.mean(randR2s)),
        },
        "complex_dot": {
            "re_r2": float(r2Re),
            "im_r2": float(r2Im),
            "gain_GHz_per_V2": float(0.5 * (slRe + slIm)),
            "z_true_re": zTrue.real.tolist(),
            "re_meas": reM.tolist(),
            "z_true_im": zTrue.imag.tolist(),
            "im_meas": imM.tolist(),
        },
    }


def runP2cMultitoneAmFm() -> Dict[str, Any]:
    """26T FO=1 simultaneous 4-FM + 4-AM prime-tone dual-port check."""
    print("\nP2c: 26T FO=1 Simultaneous 4-FM + 4-AM (8-Channel Dual-Port)")
    dt = 0.25e-12
    tStop = 11.0e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    fFm = np.array([0.7, 1.3, 2.3, 3.7]) * 1e9
    fAm = np.array([0.5, 1.1, 1.9, 2.9]) * 1e9
    fAll = np.concatenate([fFm, fAm])
    aFm = 0.012
    aAm = 0.045  # ratio aAm / aFm = 3.75 >= 2.8
    rng = np.random.default_rng(101)

    nRuns = 8
    fmAmps = rng.uniform(0.3, 1.0, size=(nRuns, 4))
    amAmps = rng.uniform(0.3, 1.0, size=(nRuns, 4))

    circuits = []
    for r in range(nRuns):
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)

        def _fmWf(t, av=fmAmps[r]):
            y = np.full_like(t, 0.65, dtype=np.float64)
            for k in range(4):
                y += (aFm * av[k]) * np.cos(2.0 * np.pi * fFm[k] * t)
            return y

        def _amWf(t, av=amAmps[r]):
            y = np.full_like(t, 0.47, dtype=np.float64)
            for k in range(4):
                y += (aAm * av[k]) * np.cos(2.0 * np.pi * fAm[k] * t)
            return y

        c.addStimulus("s", _fmWf)
        c.addNeuron("DRV", inp="s", out="bus", vDram=0.90, vbias=_amWf)
        c.addNeuron("RCV", inp="bus", out="o_r", vDram=0.90, vbias=0.50)
        circuits.append(c)

    resList = ln.simulateEnsemble(circuits, tStop=tStop, dt=dt, recordStride=4)
    fmIsos, amIsos, fmR2s, amR2s = [], [], [], []
    for r, res in enumerate(resList):
        cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], tW0, tW1)
        _, _, _, mgF = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fAll)
        _, _, _, mgA = fitMultiFreq(cs["tPk"], cs["vSwing"], fAll)
        fmSig = np.sqrt(np.mean(mgF[:4] ** 2))
        fmBleed = np.sqrt(np.mean(mgF[4:] ** 2))
        amSig = np.sqrt(np.mean(mgA[4:] ** 2))
        amBleed = np.sqrt(np.mean(mgA[:4] ** 2))
        fmIsos.append(20.0 * np.log10(fmSig / max(fmBleed, 1e-12)))
        amIsos.append(20.0 * np.log10(amSig / max(amBleed, 1e-12)))
        r2f, _, _ = r2Linear(fmAmps[r], mgF[:4])
        r2a, _, _ = r2Linear(amAmps[r], mgA[4:])
        fmR2s.append(r2f)
        amR2s.append(r2a)

    out = {
        "dual_fm_iso_median_dB": float(np.median(fmIsos)),
        "dual_fm_iso_min_dB": float(np.min(fmIsos)),
        "dual_am_iso_median_dB": float(np.median(amIsos)),
        "dual_am_iso_min_dB": float(np.min(amIsos)),
        "dual_fm_tone_r2_median": float(np.median(fmR2s)),
        "dual_am_tone_r2_median": float(np.median(amR2s)),
    }
    print(
        f"  4-FM + 4-AM: FM_iso={out['dual_fm_iso_median_dB']:.2f} dB (R2={out['dual_fm_tone_r2_median']:.5f}), "
        f"AM_iso={out['dual_am_iso_median_dB']:.2f} dB (R2={out['dual_am_tone_r2_median']:.5f})"
    )
    return out


def runP2dPrecisionBoosters() -> Dict[str, Any]:
    """13T radix-16 bit-slicing and 26T differential pair IMD2 cancellation (K=2, 5, 8)."""
    print("\nP2d: 13T Radix-16 Bit-Slicing & 26T Differential Pair")
    dt = 0.25e-12
    tStop = 11.0e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    vDc = 0.65

    # 13T radix-16 bit-slicing (25 int8 values in 0..255)
    vals = np.linspace(0, 255, 25).round().astype(int)
    fMsb, fLsb = 0.6e9, 1.8e9
    stepV = 0.0020  # 15 * 2 mV = 30 mV peak per nibble
    cBs = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for k, val in enumerate(vals):
        mNib = val // 16
        lNib = val % 16

        def _bsWf(t, mn=mNib, lnb=lNib):
            return (
                vDc
                + (mn - 7.5) * stepV * np.cos(2.0 * np.pi * fMsb * t)
                + (lnb - 7.5) * stepV * np.cos(2.0 * np.pi * fLsb * t)
            )

        cBs.addStimulus(f"s{k}", _bsWf)
        cBs.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=0.80, vbias=0.50)
    rBs = cBs.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)

    msbMeas = np.empty(len(vals))
    lsbMeas = np.empty(len(vals))
    for k in range(len(vals)):
        cs = extractCycleSeries(rBs.t, rBs.y[:, k, ln.idxVout], tW0, tW1)
        ac, _, _ = demodUniformIq(cs["tMid"], cs["fInstGhz"], [fMsb, fLsb], tW0, tW1, dtResamp=5e-12)
        msbMeas[k] = float(ac[0])
        lsbMeas[k] = float(ac[1])
    _, gMsb, bMsb = r2Linear(vals // 16, msbMeas)
    _, gLsb, bLsb = r2Linear(vals % 16, lsbMeas)
    valHat = 16.0 * ((msbMeas - bMsb) / gMsb) + ((lsbMeas - bLsb) / gLsb)
    errLsb = valHat - vals
    rmseLsb = float(np.sqrt(np.mean(errLsb ** 2)))
    maxErrLsb = float(np.max(np.abs(errLsb)))
    exactHits = int(np.sum(np.round(valHat).astype(int) == vals))
    enobBs = float(np.log2(255.0 / (np.sqrt(12.0) * max(rmseLsb, 1e-6))))
    print(
        f"  13T Bit-Slicing: exact={exactHits}/25, RMSE={rmseLsb:.3f} LSB, "
        f"max_err={maxErrLsb:.3f} LSB, ENOB={enobBs:.2f} bits"
    )

    # 26T differential pair (K=2, 5, 8 tones)
    toneSets = {
        "K2": np.array([0.8, 1.3]) * 1e9,
        "K5": np.array([0.5, 1.1, 1.7, 2.3, 2.9]) * 1e9,
        "K8": np.array([0.5, 1.1, 1.7, 2.3, 2.9, 3.5, 4.1, 4.7]) * 1e9,
    }
    ampGrid = {
        "K2": [0.020, 0.040, 0.060],
        "K5": [0.010, 0.015, 0.025],
        "K8": [0.008, 0.015, 0.022],
    }

    diffOut: Dict[str, Any] = {}
    for kLbl, fs in toneSets.items():
        cDp = ln.Circuit(process="16nmFINFET", vdd=0.90)
        amps = ampGrid[kLbl]
        for aI, amp in enumerate(amps):
            for sgnI, sgn in enumerate((+1.0, -1.0)):
                def _dpWf(t, a=amp, sg=sgn, fset=fs):
                    y = np.full_like(t, vDc, dtype=np.float64)
                    for fk in fset:
                        y += sg * a * np.cos(2.0 * np.pi * fk * t)
                    return y
                cDp.addStimulus(f"s_{aI}_{sgnI}", _dpWf)
                cDp.addNeuron(f"N_{aI}_{sgnI}", inp=f"s_{aI}_{sgnI}", out=f"o_{aI}_{sgnI}", vDram=0.80, vbias=0.50)
        rDp = cDp.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)

        bestDiffSinad = -999.0
        bestRow = None
        rows = []
        nU = 2000  # 10.0 ns / 5 ps -> df = 0.1 GHz
        tu = tW0 + np.arange(nU, dtype=np.float64) * 5e-12
        fftF = np.fft.rfftfreq(nU, d=5e-12)
        sigBins = [int(round(fk / 0.1e9)) for fk in fs]
        imd2Set = set()
        for i in range(len(fs)):
            for j in range(i, len(fs)):
                bSum = int(round((fs[i] + fs[j]) / 0.1e9))
                bDif = int(round(abs(fs[i] - fs[j]) / 0.1e9))
                if bSum > 0 and bSum not in sigBins:
                    imd2Set.add(bSum)
                if bDif > 0 and bDif not in sigBins:
                    imd2Set.add(bDif)
        imd2Bins = sorted([b for b in imd2Set if b < len(fftF)])

        def _sinadImd2(sigT, sigY):
            yu = np.interp(tu, sigT, sigY)
            yu = yu - np.mean(yu)
            spec = np.abs(np.fft.rfft(yu)) ** 2
            pSig = float(np.sum(spec[sigBins]))
            maskBand = np.zeros(len(spec), dtype=bool)
            maskBand[1:121] = True  # baseband 0.1..12.0 GHz
            maskBand[sigBins] = False
            pNd = float(np.sum(spec[maskBand]))
            pImd2 = float(np.sum(spec[imd2Bins]))
            sinad = 10.0 * np.log10(pSig / max(pNd, 1e-24))
            return sinad, pImd2, pSig

        for aI, amp in enumerate(amps):
            csP = extractCycleSeries(rDp.t, rDp.y[:, 2 * aI, ln.idxVout], tW0, tW1)
            csN = extractCycleSeries(rDp.t, rDp.y[:, 2 * aI + 1, ln.idxVout], tW0, tW1)
            ypU = np.interp(tu, csP["tMid"], csP["fInstGhz"])
            ynU = np.interp(tu, csN["tMid"], csN["fInstGhz"])
            ydiff = 0.5 * (ypU - ynU)
            sinadS, imd2S, psigS = _sinadImd2(tu, ypU)
            sinadD, imd2D, psigD = _sinadImd2(tu, ydiff)
            imd2Supp = 10.0 * np.log10((imd2S / max(psigS, 1e-24)) / max(imd2D / max(psigD, 1e-24), 1e-24))
            row = {
                "amp_V": amp,
                "sinad_single_dB": float(sinadS),
                "sinad_diff_dB": float(sinadD),
                "sinad_gain_dB": float(sinadD - sinadS),
                "imd2_supp_dB": float(imd2Supp),
                "enob_diff": float((sinadD - 1.76) / 6.02),
            }
            rows.append(row)
            if sinadD > bestDiffSinad:
                bestDiffSinad = sinadD
                bestRow = row
        diffOut[kLbl] = {"best": bestRow, "sweep": rows}
        assert bestRow is not None
        print(
            f"  26T Diff {kLbl}: single={bestRow['sinad_single_dB']:.2f} dB -> "
            f"diff={bestRow['sinad_diff_dB']:.2f} dB (+{bestRow['sinad_gain_dB']:.2f} dB, "
            f"ENOB={bestRow['enob_diff']:.2f}, IMD2_supp={bestRow['imd2_supp_dB']:.1f} dB)"
        )

    return {
        "bitslice_13T": {
            "exact_int8_hits": exactHits,
            "n_pts": int(len(vals)),
            "rmse_LSB": rmseLsb,
            "max_err_LSB": maxErrLsb,
            "enob_bits": enobBs,
            "vals_true": vals.tolist(),
            "vals_hat": valHat.tolist(),
        },
        "diff_pair_26T": diffOut,
    }


def plotP2(
    p2a: Dict[str, Any],
    p2b: Dict[str, Any],
    p2d: Dict[str, Any],
    specG1: Optional[Dict[str, Any]],
) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    for key, col, mk in (("het_eq_k4", "C0", "o"), ("het_eq_k8", "C1", "s")):
        m = p2a["modes"][key]
        ax.scatter(np.array(m["dots_true"]) * 1e3, m["proj_GHz"], c=col, marker=mk, s=45, label=f"{key}: R2={m['r2_eval']:.5f}")
    ax.set_xlabel("True Inner Product x . w (mV^2)")
    ax.set_ylabel("Demodulated IF Tone (GHz)")
    ax.set_title(f"P2a: 13T Heterodyne Dot (|x|^2 Rej = {p2a['x2_rejection_vs_homodyne_dB']:.1f} dB vs Homodyne)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    cd = p2b["complex_dot"]
    ax.scatter(np.array(cd["z_true_re"]) * 1e3, cd["re_meas"], c="C0", marker="o", s=45, label=f"Re(x.w*) R2={cd['re_r2']:.5f}")
    ax.scatter(np.array(cd["z_true_im"]) * 1e3, cd["im_meas"], c="C3", marker="^", s=45, label=f"Im(x.w*) R2={cd['im_r2']:.5f}")
    ax.set_xlabel("True Complex Inner Product (mV^2)")
    ax.set_ylabel("Recovered IF I/Q (GHz)")
    ax.set_title(f"P2b: 13T Complex Dot & 16-ch I/Q (Iso={p2b['iq_16ch']['pure_I_raw_iso_dB']:.1f} dB)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    bs = p2d["bitslice_13T"]
    ax.plot([0, 255], [0, 255], "k--", lw=1.2, alpha=0.6, label="Ideal y = x")
    ax.scatter(bs["vals_true"], bs["vals_hat"], c="C2", s=42, zorder=4, label=f"Python 13T ({bs['exact_int8_hits']}/25, ENOB={bs['enob_bits']:.2f}b)")
    ax.set_xlabel("True int8 Code")
    ax.set_ylabel("Decoded Radix-16 Value")
    ax.set_title(f"P2d-1: 13T Bit-Slicing (RMSE={bs['rmse_LSB']:.3f} LSB vs Spectre 0.123 LSB)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ks = ["K2", "K5", "K8"]
    x = np.arange(len(ks))
    w = 0.22
    pyS = [p2d["diff_pair_26T"][k]["best"]["sinad_single_dB"] for k in ks]
    pyD = [p2d["diff_pair_26T"][k]["best"]["sinad_diff_dB"] for k in ks]
    ax.bar(x - w, pyS, width=w, color="gray", alpha=0.75, label="Python 13T Single")
    ax.bar(x, pyD, width=w, color="C0", label="Python 26T Diff")
    topVal = max(pyD)
    if specG1 is not None:
        spD = [specG1["G1d_precision_boosters"]["diff_pair_26T"][k]["peak_sinad_diff_dB"] for k in ks]
        ax.bar(x + w, spD, width=w, color="crimson", alpha=0.85, label="Spectre 26T Diff")
        topVal = max(topVal, max(spD))
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set_ylabel("SINAD (dB)")
    ax.set_title("P2d-2: 26T Differential Pair SINAD vs Spectre G1d")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, topVal + 12)

    fig.suptitle("Stage P2 Parity: larshNeuron vs 16 nm FinFET Spectre (Stage G1 Operators & Precision)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP2G1Parity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    spectreDir = parseSpectreDataDirArg()
    specG1 = loadSpectreJson("Gauntlet_G1_Operators_Precision/g1_summary_report.json", spectreDir)
    p2a = runP2aHeterodyneDot()
    p2b = runP2bIqAndComplexDot()
    p2c = runP2cMultitoneAmFm()
    p2d = runP2dPrecisionBoosters()

    plotP2(p2a, p2b, p2d, specG1)

    gates = {
        "p2a_het_k4_r2_ge_0p985": p2a["modes"]["het_eq_k4"]["r2_eval"] >= 0.985,
        "p2a_het_k8_r2_ge_0p985": p2a["modes"]["het_eq_k8"]["r2_eval"] >= 0.985,
        "p2a_x2_rej_ge_25dB": p2a["x2_rejection_vs_homodyne_dB"] >= 25.0,
        "p2b_iq_16ch_iso_ge_25dB": min(p2b["iq_16ch"]["pure_I_raw_iso_dB"], p2b["iq_16ch"]["pure_Q_raw_iso_dB"]) >= 25.0,
        "p2b_iq_16ch_r2_ge_0p99": p2b["iq_16ch"]["rand_vec_r2_min"] >= 0.99,
        "p2b_complex_dot_re_im_ge_0p98": (p2b["complex_dot"]["re_r2"] >= 0.98) and (p2b["complex_dot"]["im_r2"] >= 0.98),
        "p2c_dual_am_fm_iso_ge_18dB": (p2c["dual_fm_iso_median_dB"] >= 18.0) and (p2c["dual_am_iso_median_dB"] >= 18.0),
        "p2c_dual_am_fm_r2_ge_0p98": (p2c["dual_fm_tone_r2_median"] >= 0.98) and (p2c["dual_am_tone_r2_median"] >= 0.98),
        "p2d_bitslice_25of25_ge_8bits": (p2d["bitslice_13T"]["exact_int8_hits"] == 25) and (p2d["bitslice_13T"]["enob_bits"] >= 8.0),
        "p2d_diff_k2_ge_38dB_k5_ge_34dB": (p2d["diff_pair_26T"]["K2"]["best"]["sinad_diff_dB"] >= 38.0) and (p2d["diff_pair_26T"]["K5"]["best"]["sinad_diff_dB"] >= 34.0),
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P2 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:40s}: {'PASS' if v else 'FAIL'}")
    saveParityJson("p2G1OperatorsPrecision.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P2a": p2a,
        "P2b": p2b,
        "P2c": p2c,
        "P2d": p2d,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
