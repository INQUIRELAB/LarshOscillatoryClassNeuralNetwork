#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P5 Parity Validation: Stage G4 Temporal STDP, VSA, Divisive Norm, Spectral-FF, & Theta-Gamma CFC.
Validates larshNeuron (16nmFINFET) against Spectre Stage G4 reference thresholds:
  - P5a: 52T n1-Adler Jeffress-STDP (200.4 kOhm T-summer, monotonic delay cal, -6 & +6 ps STDP learning)
  - P5b: 13T/26T D=16 I/Q VSA (4/4 orthogonal recall) & D=8 key-value associative retrieval
  - P5c: Dual Carandini-Heeger divisive norm (0-T X_SHUNT + M10-M12 stacked tail + K=3 ratio invariance)
         & 52T Spectral-FF (3*f_0 4-class local learning + equal-RMS 4-morphology rank=4)
  - P5d: 26T FO=1 Theta-Gamma CFC 4x4=16-item working memory (4.4 ns standard & 2.4 ns fast 6.67 Gitems/s)

All 9 parity gates run standalone without external Spectre reference files.

Outputs:
  - results/p5G4TemporalVsaNormFfCfc.json
  - plots/figP5G4Parity.png
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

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
    ensureDirs,
    extractCycleSeries,
    fitMultiFreq,
    plotsDir,
    r2Linear,
    saveParityJson,
)

hetMod6Ghz = [0.8, 2.0, 3.8, 5.0, 6.2, 7.4, 8.6, 10.4]
hetK4Idx = [0, 1, 2, 4]
fIfGhz = 0.30


def _wrapDtPs(dtPs: float, tPs: float) -> float:
    return ((dtPs + 0.5 * tPs) % tPs) - 0.5 * tPs


def _build52tJeffress(
    w0: float,
    w1: float,
    lagPs: float,
    vTh1: float = 0.343,
    vTh2: float = 0.195,
    fInGhz: float = 25.0,
):
    """Stage G4a 52T (4-cell) n1-Adler Jeffress-STDP with 200.4 kOhm resistive T-summer."""
    fIn = fInGhz * 1e9
    dly0 = 0.30e-9
    dly1 = dly0 + lagPs * 1e-12
    c = ln.Circuit(process="16nmFINFET", vdd=0.90)
    c.addStimulus("st_dc", 0.50)

    c.addNeuron("XD0", inp="st_dc", out="dly0", vDram=float(w0), vbias=0.50)
    c.addNeuron("XD1", inp="st_dc", out="dly1", vDram=float(w1), vbias=0.50)
    c.addAcInjection(
        "XD0", "v1", lambda t: np.where(t >= dly0, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly0)), 0.0), rOhm=30e3, cF=20e-15
    )
    c.addAcInjection(
        "XD1", "v1", lambda t: np.where(t >= dly1, 0.30 * np.cos(2.0 * np.pi * fIn * (t - dly1)), 0.0), rOhm=30e3, cF=20e-15
    )

    # Resistive T-summer (Z_iso = 2*65k + 65k^2/60k = 200.4 kOhm); 0.08 fF reflects M10 gate capacitance at 25 GHz
    c.addRcNode("ms0", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("ms1", cGndF=0.05e-15, rBiasOhm=1e12, vRef=0.0, v0=0.0)
    c.addRcNode("bus_1", cGndF=0.08e-15, rBiasOhm=60e3, vRef=vTh1, v0=vTh1)
    c.connectToRc("XD0", "ms0", cF=10e-15)
    c.connectToRc("XD1", "ms1", cF=10e-15)
    c.connectToRc("ms0", "bus_1", rOhm=65e3)
    c.connectToRc("ms1", "bus_1", rOhm=65e3)
    c.addNeuron("XCOINC", inp="bus_1", out="mid_c", vDram=0.72, vbias=0.50)

    # Subthreshold regenerative readout XOUT
    c.addRcNode("st_o", cGndF=0.10e-15, rBiasOhm=100e3, vRef=vTh2, v0=vTh2)
    c.connectToRc("XCOINC", "st_o", cF=6.0e-15)
    c.addNeuron("XOUT", inp="st_o", out="bus_2", vDram=0.72, vbias=0.50)
    return c


def _parseJeffress(res, lagPs: float, fInGhz: float = 25.0, tM0: float = 1.6e-9, tM1: float = 3.2e-9):
    tPs = 1000.0 / fInGhz
    perS = tPs * 1e-12
    tRef0 = 0.30e-9
    tRef1 = tRef0 + lagPs * 1e-12

    cs0 = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], tM0, tM1, minSwing=0.25)
    cs1 = extractCycleSeries(res.t, res.y[:, 1, ln.idxVout], tM0, tM1, minSwing=0.25)
    e0, e1 = cs0["tCross"], cs1["tCross"]

    def _circTau(edges, tref):
        if len(edges) < 5:
            return float("nan"), 0.0
        z = np.mean(np.exp(1j * 2.0 * np.pi * ((edges - tref) / perS)))
        ang = float(np.angle(z))
        if ang < 0:
            ang += 2.0 * np.pi
        return (ang / (2.0 * np.pi)) * tPs, float(np.abs(z))

    tau0, plv0 = _circTau(e0, tRef0)
    tau1, plv1 = _circTau(e1, tRef1)
    arr0, _ = _circTau(e0, tRef0)
    arr1, _ = _circTau(e1, tRef0)
    dtArr = _wrapDtPs(arr1 - arr0, tPs) if (np.isfinite(arr0) and np.isfinite(arr1)) else 0.0

    m = (res.t >= tM0) & (res.t <= tM1)
    vB2 = res.y[m, 3, ln.idxVout]
    swB2 = float(np.max(vB2) - np.min(vB2)) if len(vB2) else 0.0
    cs2 = extractCycleSeries(res.t, res.y[:, 3, ln.idxVout], tM0, tM1, minSwing=0.06)
    return {
        "lag_ps": lagPs,
        "tau0_ps": tau0,
        "tau1_ps": tau1,
        "plv0": plv0,
        "plv1": plv1,
        "dt_arr_ps": dtArr,
        "sw_bus2_V": swB2,
        "rate_bus2_GHz": cs2["fMeanGhz"],
    }


def runP5aJeffressStdp() -> Dict[str, Any]:
    """52T n1-Adler Jeffress-STDP delay calibration and closed-loop -6/+6 ps learning."""
    print("\nP5a: 52T n1-Adler Jeffress-STDP (200.4 kOhm T-Summer)")
    dt = 0.25e-12
    fInGhz = 25.0
    tStop = 3.2e-9

    thGrid = [0.31, 0.33, 0.35, 0.37, 0.39, 0.415]
    vTh2 = 0.21
    cTh = []
    for vt in thGrid:
        cTh.append(_build52tJeffress(0.82, 0.54, -6.0, vTh1=vt, vTh2=vTh2, fInGhz=fInGhz))
        cTh.append(_build52tJeffress(0.82, 0.54, +6.0, vTh1=vt, vTh2=vTh2, fInGhz=fInGhz))
    rTh = ln.simulateEnsemble(cTh, tStop=tStop, dt=dt, recordStride=4)
    bestVt1, bestScore = 0.35, -999.0
    for k, vt in enumerate(thGrid):
        pM = _parseJeffress(rTh[2 * k], -6.0, fInGhz)
        pD = _parseJeffress(rTh[2 * k + 1], +6.0, fInGhz)
        contrast = 20.0 * np.log10(max(pM["sw_bus2_V"], 1e-4) / max(pD["sw_bus2_V"], 1e-4))
        score = (
            contrast
            if (pM["sw_bus2_V"] > 0.50 and pD["sw_bus2_V"] < 0.08)
            else -100.0 + pM["sw_bus2_V"] * 10.0 - pD["sw_bus2_V"] * 15.0
        )
        if score > bestScore:
            bestScore = score
            bestVt1 = vt
    print(f"  Selected T-summer v_th1 = {bestVt1:.3f} V, v_th2 = {vTh2:.3f} V (Spectre: 0.343 / 0.195 V)")

    wCal = np.linspace(0.52, 0.88, 13)
    cCal = [_build52tJeffress(0.68, float(w1), 0.0, vTh1=bestVt1, vTh2=vTh2, fInGhz=fInGhz) for w1 in wCal]
    rCal = ln.simulateEnsemble(cCal, tStop=tStop, dt=dt, recordStride=4)
    dtCal = np.array([_parseJeffress(r, 0.0, fInGhz)["dt_arr_ps"] for r in rCal])
    plvCal = np.array([min(_parseJeffress(r, 0.0, fInGhz)["plv0"], _parseJeffress(r, 0.0, fInGhz)["plv1"]) for r in rCal])
    lk = plvCal > 0.95
    dtLk = dtCal[lk]
    wLk = wCal[lk]
    diffs = np.diff(dtLk)
    mono = bool(np.all(diffs <= 0.15) or np.all(diffs >= -0.15))
    tauSpan = float(np.max(dtLk) - np.min(dtLk)) if len(dtLk) >= 2 else 0.0
    slopePsPerV = float(np.polyfit(wLk, dtLk, 1)[0]) if len(wLk) >= 2 else -25.0
    print(
        f"  Delay Cal: locked={int(np.sum(lk))}/{len(wCal)}, span={tauSpan:.2f} ps "
        f"(Spectre: 10.06 ps), slope={slopePsPerV:.1f} ps/V, mono={mono}"
    )

    stdpOut: Dict[str, Any] = {}
    for lbl, lagTgt, lagDis in (("T_neg6", -6.0, +6.0), ("T_pos6", +6.0, -6.0)):
        w0, w1 = 0.65, 0.65
        dtHist = []
        lr = 0.45 / max(abs(slopePsPerV), 5.0)
        prevDt = None
        pt = None
        pdRes = None
        for _ in range(10):
            rPair = ln.simulateEnsemble(
                [
                    _build52tJeffress(w0, w1, lagTgt, vTh1=bestVt1, vTh2=vTh2, fInGhz=fInGhz),
                    _build52tJeffress(w0, w1, lagDis, vTh1=bestVt1, vTh2=vTh2, fInGhz=fInGhz),
                ],
                tStop=tStop,
                dt=dt,
                recordStride=4,
            )
            pt = _parseJeffress(rPair[0], lagTgt, fInGhz)
            pdRes = _parseJeffress(rPair[1], lagDis, fInGhz)
            dtErr = pt["dt_arr_ps"]
            dtHist.append(dtErr)
            if abs(dtErr) < 0.05:
                break
            if prevDt is not None and (dtErr * prevDt) < 0.0:
                lr *= 0.5
            dw = float(np.clip(-np.sign(slopePsPerV) * lr * dtErr, -0.07, 0.07))
            # Asymmetric update keeps the slow tap >= 0.53 V for full-rail XOUT firing
            dw1 = dw * (0.45 if (w1 < 0.65 and dw < 0) else 1.40)
            dw0 = (-dw) * (0.45 if (w0 < 0.65 and (-dw) < 0) else 1.40)
            w1 = float(np.clip(w1 + dw1, 0.53, 0.88))
            w0 = float(np.clip(w0 + dw0, 0.53, 0.88))
            prevDt = dtErr
        assert pt is not None and pdRes is not None
        contrastDb = 20.0 * np.log10(max(pt["sw_bus2_V"], 1e-4) / max(pdRes["sw_bus2_V"], 1e-4))
        stdpOut[lbl] = {
            "lag_target_ps": lagTgt,
            "init_dt_arr_ps": dtHist[0],
            "final_dt_arr_ps": dtHist[-1],
            "final_sw_target_V": pt["sw_bus2_V"],
            "final_sw_distract_V": pdRes["sw_bus2_V"],
            "final_contrast_dB": float(contrastDb),
            "final_w0": w0,
            "final_w1": w1,
            "epochs": len(dtHist),
        }
        print(
            f"  STDP {lbl}: dt_arr {dtHist[0]:+.2f} -> {dtHist[-1]:+.3f} ps, "
            f"sw_tgt={pt['sw_bus2_V']:.3f} V vs dis={pdRes['sw_bus2_V']:.4f} V (contrast={contrastDb:.1f} dB)"
        )

    return {
        "v_th1_V": bestVt1,
        "delay_cal": {"w_cal": wCal.tolist(), "dt_arr_ps": dtCal.tolist(), "tau_span_ps": tauSpan, "monotonic": mono},
        "stdp_training": stdpOut,
    }


def _calibrateActiveHmix13t(freqsStimHz, fIfHz: float = 0.3e9, vDc: float = 0.60, aCal: float = 0.015, dt: float = 0.25e-12):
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
    mags, phs = np.empty(len(freqsStimHz)), np.empty(len(freqsStimHz))
    for k, fk in enumerate(freqsStimHz):
        cs = extractCycleSeries(res.t, res.y[:, k, ln.idxVout], 1.0e-9, 11.0e-9)
        _, ac, bs, mg = fitMultiFreq(cs["tMid"], cs["fInstGhz"], [fIfHz, fk, fk + fIfHz])
        mags[k] = float(mg[0])
        phs[k] = float(np.arctan2(-bs[0], ac[0]))
    return mags / max(float(mags[0]), 1e-12), phs


def runP5bVsaKv() -> Dict[str, Any]:
    """13T/26T D=16 I/Q VSA (4/4 recall) and D=8 key-value associative retrieval."""
    print("\nP5b: 13T/26T D=16 I/Q VSA & D=8 Key-Value Memory")
    dt = 0.25e-12
    tStop = 11.0e-9
    tW0, tW1 = 1.0e-9, 11.0e-9
    vDc = 0.60
    fIf = fIfGhz * 1e9
    fSt8 = np.array(hetMod6Ghz, dtype=np.float64) * 1e9
    fBl8 = fSt8 + fIf
    hm8, hp8 = _calibrateActiveHmix13t(fSt8, fIfHz=fIf, vDc=vDc, dt=dt)

    # D=16 (8 complex I/Q tones) Walsh-Hadamard orthogonal codebook (4 items)
    h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
    h16 = np.kron(h4, h4)
    keys = h16[:4, :]
    vals = h16[4:8, :]
    mVsa = np.sum(keys * vals, axis=0) / 4.0
    aVsa = 0.0055

    pairs = []
    for qi in range(4):
        qUnbind = mVsa * keys[qi]
        for cj in range(4):
            pairs.append((qi, cj, qUnbind, vals[cj]))
    pairs.append((-1, -1, mVsa, np.zeros(16)))

    cVsa = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for pidx, (_, _, x16, w16) in enumerate(pairs):
        for sgnI, sgn in enumerate((+1.0, -1.0)):
            def _sx(t, vec=x16, sg=sgn):
                y = np.full_like(t, vDc, dtype=np.float64)
                for k in range(8):
                    ang = 2.0 * np.pi * fSt8[k] * t
                    y += sg * aVsa * (vec[2 * k] * np.cos(ang) + vec[2 * k + 1] * np.sin(ang))
                return y

            def _wb(t, vec=w16):
                y = np.full_like(t, vDc, dtype=np.float64)
                for k in range(8):
                    acK, bsK = blPhaseLeadCoeffs(
                        aVsa * vec[2 * k], aVsa * vec[2 * k + 1], hp8[k], scale=1.0 / max(hm8[k], 0.15)
                    )
                    ang = 2.0 * np.pi * fBl8[k] * t
                    y += acK * np.cos(ang) + bsK * np.sin(ang)
                return y

            cVsa.addStimulus(f"s_{pidx}_{sgnI}", _sx)
            cVsa.addNeuron(
                f"N_{pidx}_{sgnI}", inp=f"s_{pidx}_{sgnI}", out=f"o_{pidx}_{sgnI}", vDram=vDc, vbias=0.50, vWl=1.25, vBl=_wb
            )

    rVsa = cVsa.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)
    fitVsa = [fIf] + list(fSt8) + list(fBl8)
    mat13t = np.zeros((4, 4))
    mat26t = np.zeros((4, 4))
    z13t, z26t = 0.0, 0.0
    for pidx, (qi, cj, _, _) in enumerate(pairs):
        csP = extractCycleSeries(rVsa.t, rVsa.y[:, 2 * pidx, ln.idxVout], tW0, tW1)
        csN = extractCycleSeries(rVsa.t, rVsa.y[:, 2 * pidx + 1, ln.idxVout], tW0, tW1)
        _, acP, _, _ = fitMultiFreq(csP["tMid"], csP["fInstGhz"], fitVsa)
        _, acN, _, _ = fitMultiFreq(csN["tMid"], csN["fInstGhz"], fitVsa)
        v13 = float(acP[0])
        v26 = 0.5 * float(acP[0] - acN[0])
        if qi >= 0:
            mat13t[qi, cj] = v13
            mat26t[qi, cj] = v26
        else:
            z13t, z26t = abs(v13), abs(v26)

    def _vsaStats(mat, zval):
        hits = int(sum(int(np.argmax(mat[i]) == i) for i in range(4)))
        diag = np.diag(mat)
        off = mat[~np.eye(4, dtype=bool)]
        marginDb = 20.0 * np.log10(max(float(np.min(np.abs(diag))), 1e-9) / max(float(np.max(np.abs(off))), 1e-9))
        snrDb = 20.0 * np.log10(max(float(np.sqrt(np.mean(diag ** 2))), 1e-9) / max(float(np.sqrt(np.mean(off ** 2))), 1e-9))
        return {
            "recall_hits": hits,
            "worst_margin_dB": float(marginDb),
            "rms_snr_dB": float(snrDb),
            "zero_ctrl_GHz": float(zval),
            "matrix_GHz": mat.tolist(),
        }

    s13 = _vsaStats(mat13t, z13t)
    s26 = _vsaStats(mat26t, z26t)
    print(f"  D=16 VSA 13T: recall={s13['recall_hits']}/4, worst_margin={s13['worst_margin_dB']:.2f} dB, SNR={s13['rms_snr_dB']:.2f} dB (Spectre: 32.2 dB)")
    print(f"  D=16 VSA 26T: recall={s26['recall_hits']}/4, worst_margin={s26['worst_margin_dB']:.2f} dB, SNR={s26['rms_snr_dB']:.2f} dB (Spectre: 33.2 dB)")

    # D=8 key-value associative retrieval (8 real cosine tones on Mod-6 grid)
    h8 = np.kron(h4, np.array([[1, 1], [1, -1]], dtype=np.float64))
    kvKeys = [h8[idx] for idx in (1, 2, 4, 7, 3)]
    kvVals = [+1.00, -0.75, +0.50, -0.25, 0.00]
    mKv = sum(kvVals[m] * kvKeys[m] for m in range(4))
    aQKv, aMKv = 0.012, 0.009

    cKv = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)

    def _wkv(t):
        y = np.full_like(t, vDc, dtype=np.float64)
        for k in range(8):
            acK, bsK = blPhaseLeadCoeffs(aMKv * mKv[k], 0.0, hp8[k], scale=1.0 / max(hm8[k], 0.15))
            ang = 2.0 * np.pi * fBl8[k] * t
            y += acK * np.cos(ang) + bsK * np.sin(ang)
        return y

    for pidx in range(5):
        def _skv(t, vec=kvKeys[pidx]):
            y = np.full_like(t, vDc, dtype=np.float64)
            for k in range(8):
                y += aQKv * vec[k] * np.cos(2.0 * np.pi * fSt8[k] * t)
            return y
        cKv.addStimulus(f"s{pidx}", _skv)
        cKv.addNeuron(f"N{pidx}", inp=f"s{pidx}", out=f"o{pidx}", vDram=vDc, vbias=0.50, vWl=1.25, vBl=_wkv)
    rKv = cKv.simulate(tStop=tStop, dt=dt, backend="numba", parallel=True, recordStride=4)
    kvMeas = []
    for pidx in range(5):
        cs = extractCycleSeries(rKv.t, rKv.y[:, pidx, ln.idxVout], tW0, tW1)
        _, ac, _, _ = fitMultiFreq(cs["tMid"], cs["fInstGhz"], fitVsa)
        kvMeas.append(float(ac[0]))
    kvTrueA = np.array(kvVals)
    kvMeasA = np.array(kvMeas)
    r2Kv, slKv, _ = r2Linear(kvTrueA[:4], kvMeasA[:4])
    absLeakPct = 100.0 * float(abs(kvMeasA[4])) / max(abs(slKv), 1e-9)
    print(f"  D=8 KV Mem  : R2={r2Kv:.6f} (Spectre: 0.99993), absent_key_leak={absLeakPct:.3f}% FS (Spectre: 0.415%)")

    return {"vsa16_13T": s13, "vsa16_26T": s26, "kv8_13T": {"r2": r2Kv, "absent_key_leak_pct_FS": absLeakPct}}


def _fitCarandiniHeeger(sArr, yArr):
    """Fit y(s) = y_floor + y_span / (1 + (s / s50)^n) via grid search and linear LS."""
    s = np.asarray(sArr, dtype=np.float64)
    y = np.asarray(yArr, dtype=np.float64)
    bestR2, bestP = -1.0, (0.0, 0.0, 0.2, 2.0)
    ssTot = float(np.sum((y - np.mean(y)) ** 2))
    for nExp in np.linspace(1.0, 6.0, 26):
        for s50 in np.linspace(0.05, max(float(np.max(s)), 0.5) * 1.2, 40):
            g = 1.0 / (1.0 + (np.maximum(s, 0.0) / s50) ** nExp)
            designMat = np.column_stack([np.ones_like(g), g])
            coef, _, _, _ = np.linalg.lstsq(designMat, y, rcond=None)
            yhat = designMat @ coef
            r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / max(ssTot, 1e-24)
            if r2 > bestR2:
                bestR2 = r2
                bestP = (float(coef[0]), float(coef[1]), float(s50), float(nExp))
    return bestR2, bestP


def _exactRmsShapeFn(shape: str, fInGhz: float, vDc: float):
    """Zero-mean equal-RMS (sigma = 0.20 / sqrt(2) = 0.141421 V) periodic waveform."""
    sigma = 0.20 / np.sqrt(2.0)
    period = 1.0 / (fInGhz * 1e9)

    def _wf(t):
        ph = (t % period) / period
        if shape == "saw_fall":
            return np.where(ph < 0.04, ph / 0.04, 1.0 - (ph - 0.04) / 0.96)
        if shape == "saw_rise":
            return np.where(ph < 0.96, ph / 0.96, 1.0 - (ph - 0.96) / 0.04)
        if shape == "square50":
            return np.where(
                ph < 0.03,
                ph / 0.03,
                np.where(ph < 0.50, 1.0, np.where(ph < 0.53, 1.0 - (ph - 0.50) / 0.03, 0.0)),
            )
        if shape == "spike15":
            return np.where(
                ph < 0.02,
                ph / 0.02,
                np.where(ph < 0.15, 1.0, np.where(ph < 0.17, 1.0 - (ph - 0.15) / 0.02, 0.0)),
            )
        return np.sin(2.0 * np.pi * ph)

    tRef = np.linspace(0.0, period, 4096, endpoint=False)
    uRef = _wf(tRef)
    uMu = float(np.mean(uRef))
    uSd = float(np.std(uRef))

    def _fn(t):
        return vDc + sigma * ((_wf(t) - uMu) / max(uSd, 1e-12))

    return _fn


def runP5cDivnormSpecff() -> Dict[str, Any]:
    """Dual Carandini-Heeger divisive normalization, K=3 ratio invariance, and 52T Spectral-FF."""
    print("\nP5c: Dual Carandini-Heeger Divisive Norm & 52T Spectral-FF")
    dt = 0.25e-12

    # 0-T shared-bus shunting (X0 + silent XSHUNT -> bus -> XLOAD)
    poolVbs = [0.00, 0.25, 0.35, 0.42, 0.48, 0.54, 0.62, 0.72, 0.85]
    cSh = []
    for pvb in poolVbs:
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("s0", ln.sine(0.62, 0.040, 1.3e9))
        c.addStimulus("sz", 0.0)
        c.addNeuron("X0", inp="s0", out="bus", vDram=0.75, vbias=0.50)
        c.addNeuron("XSHUNT", inp="sz", out="bus", vDram=0.75, vbias=pvb)
        c.addNeuron("XLOAD", inp="bus", out="ol", vDram=0.75, vbias=0.50)
        cSh.append(c)
    rSh = ln.simulateEnsemble(cSh, tStop=5.0e-9, dt=dt, recordStride=4)
    envSh = [extractCycleSeries(r.t, r.y[:, 0, ln.idxVout], 1.0e-9, 5.0e-9)["swingMeanV"] for r in rSh]
    # Active shunting begins at v_shunt >= 0.42 V (M9 conducts above diode-knee threshold)
    actIdx = [i for i, v in enumerate(poolVbs) if v >= 0.42]
    sShAct = [poolVbs[i] - 0.42 for i in actIdx]
    eShAct = [envSh[i] for i in actIdx]
    r2Sh, _ = _fitCarandiniHeeger(sShAct, eShAct)
    suppSh = eShAct[-1] / max(eShAct[0], 1e-9)
    print(
        f"  DivNorm 0-T X_SHUNT (v>=0.42V): R2={r2Sh:.5f} (Spectre: 0.9999), "
        f"env {eShAct[0]:.3f}->{eShAct[-1]:.3f} V (ratio={suppSh:.3f} vs 0.349)"
    )

    # In-cell series-stacked tail M10-M12 divisive gain compression
    wPools = [0.90, 0.80, 0.72, 0.64, 0.56, 0.48, 0.42]
    cSt = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for k, wp in enumerate(wPools):
        cSt.addStimulus(f"s{k}", ln.sine(0.60, 0.040, 1.3e9))
        cSt.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=wp, vbias=0.50)
    rSt = cSt.simulate(tStop=6.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    fmSt = []
    for k in range(len(wPools)):
        cs = extractCycleSeries(rSt.t, rSt.y[:, k, ln.idxVout], 1.0e-9, 6.0e-9)
        _, _, _, mg = fitMultiFreq(cs["tMid"], cs["fInstGhz"], [1.3e9])
        fmSt.append(float(mg[0]))
    sSt = [0.90 - wp for wp in wPools]
    r2St, _ = _fitCarandiniHeeger(sSt, fmSt)
    suppSt = fmSt[-1] / max(fmSt[0], 1e-9)
    print(
        f"  DivNorm Stacked-Tail M12: R2={r2St:.5f} (Spectre: 0.9944), "
        f"FM {fmSt[0]:.2f}->{fmSt[-1]:.2f} GHz (ratio={suppSt:.3f} vs 0.078)"
    )

    # K=3 multi-tone ratio invariance under 0-T bus shunting
    mtPools = [0.00, 0.35, 0.48, 0.58, 0.70, 0.85]
    cMt = []
    for pvb in mtPools:
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus(
            "s0",
            lambda t: 0.62
            + 0.024 * np.cos(2.0 * np.pi * 1.0e9 * t)
            + 0.016 * np.cos(2.0 * np.pi * 3.0e9 * t)
            + 0.008 * np.cos(2.0 * np.pi * 5.0e9 * t),
        )
        c.addStimulus("sz", 0.0)
        c.addNeuron("X0", inp="s0", out="bus", vDram=0.75, vbias=0.50)
        c.addNeuron("XSHUNT", inp="sz", out="bus", vDram=0.75, vbias=pvb)
        c.addNeuron("XLOAD", inp="bus", out="ol", vDram=0.75, vbias=0.50)
        cMt.append(c)
    rMt = ln.simulateEnsemble(cMt, tStop=6.0e-9, dt=dt, recordStride=4)
    rt1, rt2, mtEnvs = [], [], []
    for r in rMt:
        cs = extractCycleSeries(r.t, r.y[:, 0, ln.idxVout], 1.0e-9, 6.0e-9)
        _, _, _, mg = fitMultiFreq(cs["tMid"], cs["fInstGhz"], [1.0e9, 3.0e9, 5.0e9])
        rt1.append(float(mg[1] / max(mg[0], 1e-6)))
        rt2.append(float(mg[2] / max(mg[0], 1e-6)))
        mtEnvs.append(cs["swingMeanV"])
    cvT1 = 100.0 * float(np.std(rt1) / max(np.mean(rt1), 1e-6))
    cvT2 = 100.0 * float(np.std(rt2) / max(np.mean(rt2), 1e-6))
    envRangeX = float(max(mtEnvs) / max(min(mtEnvs), 1e-6))
    print(
        f"  DivNorm K=3 Ratio  : env_range={envRangeX:.2f}x, "
        f"ratio_t1/t0 CV={cvT1:.2f}%, ratio_t2/t0 CV={cvT2:.2f}% (Spectre: 0.12%, 0.38%)"
    )

    # 52T Spectral-FF 3*f_0(w) local resonance classification (4-class closed-loop learning)
    ffFreqs = [20.0, 22.0, 23.8, 25.4]

    def evalFfLayer(wList, fList):
        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        for ci, fin in enumerate(fList):
            c.addStimulus(f"sf{ci}", ln.sine(0.34, 0.14, fin * 1e9))
            for ni, wn in enumerate(wList):
                c.addNeuron(f"N_{ci}_{ni}", inp=f"sf{ci}", out=f"o_{ci}_{ni}", vDram=float(wn), vbias=0.50)
        r = c.simulate(tStop=5.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
        gMat = np.zeros((len(fList), len(wList)))
        frMat = np.zeros((len(fList), len(wList)))
        m = (r.t >= 1.5e-9) & (r.t <= 5.0e-9)
        for ci, fin in enumerate(fList):
            fSub = (fin / 3.0) * 1e9
            for ni in range(len(wList)):
                idx = ci * len(wList) + ni
                cs = extractCycleSeries(r.t, r.y[:, idx, ln.idxVout], 1.5e-9, 5.0e-9, minSwing=0.04, hystFrac=0.25)
                frMat[ci, ni] = cs["fMeanGhz"]
                _, _, _, mg = fitMultiFreq(r.t[m], r.y[m, idx, ln.idxVout], [fSub])
                cohMv = float(mg[0]) * 1e3
                gMat[ci, ni] = cohMv * cohMv
        return gMat, frMat

    # Detuned initial weights (1/4 accuracy at init)
    wFf = [0.62, 0.72, 0.80, 0.72]
    gInit, _ = evalFfLayer(wFf, ffFreqs)
    initAcc = int(sum(1 for i in range(4) if gInit[i, i] > max(gInit[c, i] for c in range(4) if c != i)))

    hW = 0.010
    thetaG = 6000.0
    for ep in range(8):
        gCur, frCur = evalFfLayer(wFf, ffFreqs)
        gPos, _ = evalFfLayer([min(0.92, w + hW) for w in wFf], ffFreqs)
        gNeg, _ = evalFfLayer([max(0.49, w - hW) for w in wFf], ffFreqs)
        for i in range(4):
            def _ffObj(gm):
                gp = gm[i, i]
                lpVal = np.log1p(np.exp(np.clip(-(gp - thetaG) / 5000.0, -30.0, 30.0)))
                lnVal = np.mean([np.log1p(np.exp(np.clip((gm[c, i] - thetaG) / 5000.0, -30.0, 30.0))) for c in range(4) if c != i])
                return float(lpVal + lnVal)
            grad = (_ffObj(gPos) - _ffObj(gNeg)) / (2.0 * hW)
            if gCur[i, i] < 1500.0:
                step = +0.032 if frCur[i, i] < (ffFreqs[i] / 3.0) else -0.032
            else:
                maxS = 0.012 * (0.85 ** ep)
                step = float(np.clip(-0.010 * grad, -maxS, maxS))
            wFf[i] = float(np.clip(wFf[i] + step, 0.49, 0.92))

    gFin, _ = evalFfLayer(wFf, ffFreqs)
    finAcc = int(sum(1 for i in range(4) if gFin[i, i] > max(gFin[c, i] for c in range(4) if c != i)))
    margins = [float(gFin[i, i] / max(max(gFin[c, i] for c in range(4) if c != i), 1.0)) for i in range(4)]
    print(
        f"  52T Spectral-FF 3*f0: targets={ffFreqs} GHz, init={initAcc}/4 -> final={finAcc}/4, "
        f"min_margin={min(margins):.2f}x (Spectre: 4/4, 2.80x)"
    )

    # 52T equal-RMS 4-morphology Spectral-FF at f_in = 64 GHz
    morphShapes = ["saw_fall", "saw_rise", "square50", "spike15"]
    morphCfgs = [(0.36, 0.70), (0.44, 0.70), (0.44, 0.55), (0.48, 0.85)]
    cMo = ln.Circuit(process="16nmFINFET", vdd=0.90)
    rmsVals = []
    for si, sh in enumerate(morphShapes):
        for ni, (vdcI, wi) in enumerate(morphCfgs):
            wf = _exactRmsShapeFn(sh, 64.0, vdcI)
            cMo.addStimulus(f"s_{si}_{ni}", wf)
            cMo.addNeuron(f"M_{si}_{ni}", inp=f"s_{si}_{ni}", out=f"o_{si}_{ni}", vDram=wi, vbias=0.50)
    rMo = cMo.simulate(tStop=5.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    rateMat = np.zeros((4, 4))
    for si in range(4):
        m = (rMo.t >= 1.5e-9) & (rMo.t <= 5.0e-9)
        rmsVals.append(float(np.std(rMo.vStimEff[m, si * 4])))
        for ni in range(4):
            cs = extractCycleSeries(rMo.t, rMo.y[:, si * 4 + ni, ln.idxVout], 1.5e-9, 5.0e-9, minSwing=0.04)
            rateMat[si, ni] = cs["fMeanGhz"]
    rmsSpreadPct = 100.0 * (max(rmsVals) - min(rmsVals)) / max(np.mean(rmsVals), 1e-9)
    svals = np.linalg.svd(rateMat, compute_uv=False)
    featRank = int(np.sum(svals > 0.015 * svals[0]))
    sawAsymN1 = float(rateMat[0, 1] / max(rateMat[1, 1], 1e-6))
    print(
        f"  52T Equal-RMS Morph: RMS_spread={rmsSpreadPct:.3f}%, rank={featRank}/4 (Spectre: 4), "
        f"saw_fall/rise_N1={sawAsymN1:.3f}x (Spectre: 1.274x)"
    )

    return {
        "div_bus_shunt_0T": {"r2": r2Sh, "supp_ratio": suppSh, "pool_vbs": poolVbs, "envs": envSh},
        "div_stacked_tail_M12": {"r2": r2St, "supp_ratio": suppSt, "w_pools": wPools, "fm_amps": fmSt},
        "div_multitone_invariance": {"env_range_x": envRangeX, "cv_t1_pct": cvT1, "cv_t2_pct": cvT2},
        "spectral_ff_resonance": {
            "targets_GHz": ffFreqs,
            "init_acc": initAcc,
            "final_acc": finAcc,
            "min_margin_x": min(margins),
            "final_weights": wFf,
        },
        "spectral_ff_morphology": {
            "rms_spread_pct": rmsSpreadPct,
            "feature_rank": featRank,
            "saw_asym_N1": sawAsymN1,
            "rate_matrix_GHz": rateMat.tolist(),
        },
    }


def _runCfcBatch(
    thetaMode: str,
    tSlotNs: float,
    fGammaGhz: List[float],
    mats4x4: List[np.ndarray],
    aFm: float = 0.012,
    dt: float = 0.25e-12,
) -> Dict[str, Any]:
    guardNs = 0.05
    t0Ns = 1.0
    tThetaNs = 4.0 * tSlotNs
    fThetaHz = 1.0 / (tThetaNs * 1e-9)
    tStop = (t0Ns + tThetaNs + 0.20) * 1e-9
    fHz = [f * 1e9 for f in fGammaGhz]

    circs = []
    for mat in mats4x4:
        def _stimFn(t, matCur=mat):
            y = np.full_like(t, 0.65, dtype=np.float64)
            for s in range(4):
                ts0 = (t0Ns + s * tSlotNs) * 1e-9
                ts1 = ts0 + tSlotNs * 1e-9
                tref = ts0 + guardNs * 1e-9
                win = 0.5 * (np.tanh((t - ts0) / 12e-12) - np.tanh((t - ts1) / 12e-12))
                tones = np.zeros_like(t)
                for k, fk in enumerate(fHz):
                    tones += (aFm * matCur[s, k]) * np.cos(2.0 * np.pi * fk * (t - tref))
                y += win * tones
            return y

        if thetaMode == "sin_theta":
            vbFn: Any = lambda t: 0.485 + 0.035 * np.cos(2.0 * np.pi * fThetaHz * (t - t0Ns * 1e-9))
        elif thetaMode == "step_theta":
            lvls = [0.440, 0.467, 0.493, 0.520]

            def vbFn(t):
                y = np.full_like(t, 0.485, dtype=np.float64)
                for s in range(4):
                    ts0 = (t0Ns + s * tSlotNs) * 1e-9
                    ts1 = ts0 + tSlotNs * 1e-9
                    win = 0.5 * (np.tanh((t - ts0) / 12e-12) - np.tanh((t - ts1) / 12e-12))
                    y += (lvls[s] - 0.485) * win
                return y
        else:
            vbFn = 0.485

        c = ln.Circuit(process="16nmFINFET", vdd=0.90)
        c.addStimulus("st", _stimFn)
        c.addNeuron("X0", inp="st", out="out_0", vDram=0.80, vbias=vbFn)
        c.addNeuron("X1", inp="out_0", out="out_1", vDram=0.80, vbias=0.50)
        circs.append(c)

    resL = ln.simulateEnsemble(circs, tStop=tStop, dt=dt, recordStride=2)

    itemR2s, itemNrmses, thR2s, thPps, allRaw = [], [], [], [], []
    for res, mat in zip(resL, mats4x4):
        cs = extractCycleSeries(
            res.t, res.y[:, 0, ln.idxVout], (t0Ns - 0.05) * 1e-9, (t0Ns + tThetaNs + 0.05) * 1e-9, minSwing=0.10
        )
        tPk, env = cs["tPk"], cs["vSwing"]
        mTh = (tPk >= t0Ns * 1e-9) & (tPk <= (t0Ns + tThetaNs) * 1e-9)
        if thetaMode == "sin_theta" and np.sum(mTh) > 10:
            dcE, acE, bsE, mgE = fitMultiFreq(tPk[mTh], env[mTh], [fThetaHz], tPhaseRef=t0Ns * 1e-9)
            ang = 2.0 * np.pi * fThetaHz * (tPk[mTh] - t0Ns * 1e-9)
            ehat = dcE + acE[0] * np.cos(ang) + bsE[0] * np.sin(ang)
            thR2 = 1.0 - float(np.sum((env[mTh] - ehat) ** 2)) / max(
                float(np.sum((env[mTh] - np.mean(env[mTh])) ** 2)), 1e-24
            )
            thPp = float(2.0 * mgE[0])
        elif thetaMode == "step_theta" and np.sum(mTh) > 10:
            vbAt = np.full(int(np.sum(mTh)), 0.485)
            lvls = [0.440, 0.467, 0.493, 0.520]
            tsM = tPk[mTh]
            for s in range(4):
                ts0 = (t0Ns + s * tSlotNs) * 1e-9
                ts1 = ts0 + tSlotNs * 1e-9
                vbAt += (lvls[s] - 0.485) * 0.5 * (np.tanh((tsM - ts0) / 12e-12) - np.tanh((tsM - ts1) / 12e-12))
            thR2, _, _ = r2Linear(vbAt, env[mTh])
            thPp = float(np.max(env[mTh]) - np.min(env[mTh]))
        else:
            thR2 = 0.0
            thPp = float(np.max(env[mTh]) - np.min(env[mTh])) if np.sum(mTh) else 0.0
        thR2s.append(thR2)
        thPps.append(thPp)

        rawM, trueV = [], []
        for s in range(4):
            tIn0 = (t0Ns + s * tSlotNs + guardNs) * 1e-9
            tIn1 = (t0Ns + (s + 1) * tSlotNs - guardNs) * 1e-9
            ms = (cs["tMid"] >= tIn0) & (cs["tMid"] <= tIn1)
            _, acG, _, _ = fitMultiFreq(cs["tMid"][ms], cs["fInstGhz"][ms], fHz, tPhaseRef=tIn0)
            for k in range(4):
                rawM.append(float(acG[k]))
                trueV.append(float(mat[s, k]))
        rawA = np.array(rawM)
        truA = np.array(trueV)
        scale = float(np.dot(truA, rawA) / max(float(np.dot(truA, truA)), 1e-12))
        predA = rawA / scale if abs(scale) > 1e-9 else np.zeros_like(rawA)
        r2It, _, _ = r2Linear(truA, predA)
        nrmse = 100.0 * float(np.sqrt(np.mean((predA - truA) ** 2))) / 2.0  # span [-1, +1] = 2.0
        itemR2s.append(r2It)
        itemNrmses.append(nrmse)
        allRaw.append(rawA)

    return {
        "mean_item_r2": float(np.mean(itemR2s)),
        "min_item_r2": float(np.min(itemR2s)),
        "max_item_nrmse_pct": float(np.max(itemNrmses)),
        "mean_theta_r2": float(np.mean(thR2s)),
        "mean_theta_pp_V": float(np.mean(thPps)),
        "raw_first": allRaw[0].tolist(),
        "true_first": mats4x4[0].reshape(-1).tolist(),
    }


def runP5dThetaGammaCfc() -> Dict[str, Any]:
    """26T FO=1 Theta-Gamma CFC 4x4=16-item working memory (4.4 ns & 2.4 ns)."""
    print("\nP5d: 26T FO=1 Theta-Gamma CFC 4x4=16-Item Working Memory")
    rng = np.random.default_rng(2026)
    mats = [rng.choice([-1.0, -0.5, 0.5, 1.0], size=(4, 4)) for _ in range(4)]

    stdSin = _runCfcBatch("sin_theta", 1.10, [1.0, 3.0, 5.0, 7.0], mats)
    stdStp = _runCfcBatch("step_theta", 1.10, [1.0, 3.0, 5.0, 7.0], mats[:2])
    stdFlt = _runCfcBatch("flat_ctrl", 1.10, [1.0, 3.0, 5.0, 7.0], mats[:1])
    fastSin = _runCfcBatch("sin_theta", 0.60, [2.0, 6.0, 10.0, 14.0], mats[:2])

    rSin = np.array(stdSin["raw_first"])
    rFlt = np.array(stdFlt["raw_first"])
    bleedPct = 100.0 * float(np.sqrt(np.mean((rSin - rFlt) ** 2)) / max(np.sqrt(np.mean(rFlt ** 2)), 1e-9))

    print(
        f"  CFC sin_theta  4.4 ns: item R2={stdSin['mean_item_r2']:.5f} (NRMSE={stdSin['max_item_nrmse_pct']:.2f}%), "
        f"theta R2={stdSin['mean_theta_r2']:.4f} (pp={stdSin['mean_theta_pp_V']:.3f} V), bleed={bleedPct:.2f}%"
    )
    print(
        f"  CFC step_theta 4.4 ns: item R2={stdStp['mean_item_r2']:.5f} (NRMSE={stdStp['max_item_nrmse_pct']:.2f}%), "
        f"theta R2={stdStp['mean_theta_r2']:.4f}"
    )
    print(
        f"  CFC fast_theta 2.4 ns: item R2={fastSin['mean_item_r2']:.5f} (NRMSE={fastSin['max_item_nrmse_pct']:.2f}%), "
        f"theta R2={fastSin['mean_theta_r2']:.4f} (6.67 Gitems/s)"
    )

    return {
        "sin_theta_4p4ns": {**stdSin, "theta_to_gamma_bleed_pct": bleedPct},
        "step_theta_4p4ns": stdStp,
        "fast_theta_2p4ns": {**fastSin, "throughput_Gitems_per_s": 16.0 / 2.4},
    }


def plotP5(p5a: Dict[str, Any], p5b: Dict[str, Any], p5c: Dict[str, Any], p5d: Dict[str, Any]) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    dc = p5a["delay_cal"]
    ax.plot(dc["w_cal"], dc["dt_arr_ps"], "o-", lw=2, color="C0", label=f"Python 52T (span={dc['tau_span_ps']:.1f} ps)")
    ax.axhline(
        -6.0,
        color="C3",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label=f"Target -6 ps -> err={p5a['stdp_training']['T_neg6']['final_dt_arr_ps']:+.3f} ps ({p5a['stdp_training']['T_neg6']['final_contrast_dB']:.1f} dB)",
    )
    ax.axhline(
        +6.0,
        color="C2",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label=f"Target +6 ps -> err={p5a['stdp_training']['T_pos6']['final_dt_arr_ps']:+.3f} ps ({p5a['stdp_training']['T_pos6']['final_contrast_dB']:.1f} dB)",
    )
    ax.set_xlabel("Tap Weight w_1 (V) [w_0 = 0.68 V]")
    ax.set_ylabel("Arrival Timing Offset dt_arr (ps)")
    ax.set_title("P5a: 52T n1-Adler Jeffress-STDP Delay Cal & Learning")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    mat = np.abs(np.array(p5b["vsa16_26T"]["matrix_GHz"])) * 1e3
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] < 0.6 * np.max(mat) else "black",
                fontsize=9,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, label="|IF Readout| (MHz)")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"V{i}" for i in range(4)])
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"Q{i}" for i in range(4)])
    ax.set_title(
        f"P5b: D=16 I/Q VSA ({p5b['vsa16_26T']['recall_hits']}/4, "
        f"margin={p5b['vsa16_26T']['worst_margin_dB']:.1f} dB; KV R2={p5b['kv8_13T']['r2']:.5f})"
    )

    ax = axes[1, 0]
    sh = p5c["div_bus_shunt_0T"]
    st = p5c["div_stacked_tail_M12"]
    actSh = [i for i, v in enumerate(sh["pool_vbs"]) if v >= 0.42]
    ax.plot(
        [sh["pool_vbs"][i] - 0.42 for i in actSh],
        np.array([sh["envs"][i] for i in actSh]) / sh["envs"][actSh[0]],
        "o-",
        lw=2,
        color="C0",
        label=f"0-T X_SHUNT (v>=0.42V, R2={sh['r2']:.4f})",
    )
    ax.plot(
        [0.90 - w for w in st["w_pools"]],
        np.array(st["fm_amps"]) / st["fm_amps"][0],
        "s--",
        lw=2,
        color="C3",
        label=f"M10-M12 Stacked Tail (R2={st['r2']:.4f})",
    )
    ax.set_xlabel("Pooled Suppression Overdrive s_pool (V)")
    ax.set_ylabel("Normalized Response (y / y_0)")
    ax.set_ylim(0.0, 1.28)
    ax.set_title(
        f"P5c: Divisive Norm (K=3 CV={p5c['div_multitone_invariance']['cv_t1_pct']:.2f}%) & "
        f"FF ({p5c['spectral_ff_resonance']['final_acc']}/4, rank={p5c['spectral_ff_morphology']['feature_rank']})"
    )
    ax.legend(fontsize=8.3, loc="upper right")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for lbl, dct, col, mk in (
        ("4.4 ns Standard", p5d["sin_theta_4p4ns"], "C0", "o"),
        ("2.4 ns Fast (6.67 Gi/s)", p5d["fast_theta_2p4ns"], "C1", "^"),
    ):
        tr = np.array(dct["true_first"])
        rw = np.array(dct["raw_first"])
        sc = float(np.dot(tr, rw) / max(float(np.dot(tr, tr)), 1e-12))
        ax.scatter(
            tr,
            rw / sc,
            c=col,
            marker=mk,
            s=48,
            alpha=0.85,
            label=f"{lbl}: R2={dct['mean_item_r2']:.5f}, NRMSE={dct['max_item_nrmse_pct']:.2f}%",
        )
    ax.plot([-1.1, 1.1], [-1.1, 1.1], "k--", lw=1.1, alpha=0.6)
    ax.set_xlabel("True 4x4 Working-Memory Item Value")
    ax.set_ylabel("Demodulated Gamma Payload")
    ax.set_title(
        f"P5d: 26T Theta-Gamma CFC (Theta R2={p5d['sin_theta_4p4ns']['mean_theta_r2']:.3f}, "
        f"bleed={p5d['sin_theta_4p4ns']['theta_to_gamma_bleed_pct']:.2f}%)"
    )
    ax.legend(fontsize=8.3, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Stage P5 Parity: larshNeuron vs 16 nm FinFET Spectre (Stage G4 Temporal, VSA, Norm, FF, CFC)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP5G4Parity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    p5a = runP5aJeffressStdp()
    p5b = runP5bVsaKv()
    p5c = runP5cDivnormSpecff()
    p5d = runP5dThetaGammaCfc()

    plotP5(p5a, p5b, p5c, p5d)

    gates = {
        "p5a_delay_cal_mono_and_span_ge_6ps": p5a["delay_cal"]["monotonic"] and (p5a["delay_cal"]["tau_span_ps"] >= 6.0),
        "p5a_stdp_neg6_pos6_converged_ge_15dB": (
            abs(p5a["stdp_training"]["T_neg6"]["final_dt_arr_ps"]) < 0.25
            and abs(p5a["stdp_training"]["T_pos6"]["final_dt_arr_ps"]) < 0.25
            and p5a["stdp_training"]["T_neg6"]["final_contrast_dB"] >= 15.0
            and p5a["stdp_training"]["T_pos6"]["final_contrast_dB"] >= 15.0
        ),
        "p5b_vsa16_4of4_margin_ge_20dB": (
            p5b["vsa16_13T"]["recall_hits"] == 4
            and p5b["vsa16_13T"]["worst_margin_dB"] >= 20.0
            and p5b["vsa16_26T"]["recall_hits"] == 4
            and p5b["vsa16_26T"]["worst_margin_dB"] >= 20.0
        ),
        "p5b_kv8_r2_ge_0p99_leak_lt_3pct": (p5b["kv8_13T"]["r2"] >= 0.99) and (p5b["kv8_13T"]["absent_key_leak_pct_FS"] < 3.0),
        "p5c_dual_divnorm_r2_ge_0p95": (p5c["div_bus_shunt_0T"]["r2"] >= 0.95) and (p5c["div_stacked_tail_M12"]["r2"] >= 0.95),
        "p5c_divnorm_k3_cv_lt_3pct": max(p5c["div_multitone_invariance"]["cv_t1_pct"], p5c["div_multitone_invariance"]["cv_t2_pct"]) < 3.0,
        "p5c_spectral_ff_4of4_and_rank4": (p5c["spectral_ff_resonance"]["final_acc"] == 4) and (p5c["spectral_ff_morphology"]["feature_rank"] == 4),
        "p5d_cfc_4p4ns_r2_ge_0p97_theta_ge_0p90": (
            p5d["sin_theta_4p4ns"]["mean_item_r2"] >= 0.97
            and p5d["sin_theta_4p4ns"]["mean_theta_r2"] >= 0.90
            and p5d["sin_theta_4p4ns"]["theta_to_gamma_bleed_pct"] < 4.0
        ),
        "p5d_cfc_fast_2p4ns_r2_ge_0p95": p5d["fast_theta_2p4ns"]["mean_item_r2"] >= 0.95,
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P5 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    saveParityJson("p5G4TemporalVsaNormFfCfc.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P5a": p5a,
        "P5b": p5b,
        "P5c": p5c,
        "P5d": p5d,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
