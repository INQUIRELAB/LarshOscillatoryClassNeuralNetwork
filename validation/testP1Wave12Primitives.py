#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Stage P1 Parity Validation: Wave 1 & Wave 2 Core Physics Primitives.
Validates larshNeuron (16nmFINFET) against Spectre Wave 1 & Wave 2 reference thresholds:
  - P1a: Vbias AM at FO=0 & FO=1 + Vbias >= 0.54 V swing foldover
  - P1b: FM (stim, BL transparent, C0 direct), step settling, M11+C0 f_3dB pole & active H_mix
  - P1c: Type-I (stim, VDD) & Type-II (out_cap) PRC, 1:1 pure PM, 2:1 SHIL bistability & ~25 ps toggle
  - P1d: 4-quadrant stacked-tail mixing, envelope detection, shared_bus -180 deg sync,
         subthreshold 3*f0 resonance, and equal-RMS saw_fall > saw_rise asymmetry.

Optional external Spectre JSON overlays can be enabled via --spectreDataDir
or LARSH_SPECTRE_DATA_DIR. All 11 parity gates run standalone without them.

Outputs:
  - results/p1Wave12Primitives.json
  - plots/figP1Wave12Parity.png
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
    demodDcAndTones,
    demodUniformIq,
    ensureDirs,
    extractCycleSeries,
    extractShilSpinPhaseDeg,
    loadSpectreJson,
    parseSpectreDataDirArg,
    plotsDir,
    r2Linear,
    saveParityJson,
)


def runP1aAm() -> Dict[str, Any]:
    """Vbias AM at FO=0 & FO=1 (vbias_nom=0.50 V) and 0.54-0.56 V swing foldover."""
    print("\nP1a: Vbias AM (FO=0, FO=1) & 0.54-0.56 V Foldover")
    fMod = 1.0e9
    tStop = 4.5e-9
    dt = 0.25e-12
    amps = [0.05, 0.10, 0.15, 0.20]
    out: Dict[str, Any] = {}

    for foLabel, addRcv in (("FO0", False), ("FO1", True)):
        bestMAm = 0.0
        parFmAtMax = 0.0
        r2AtMax = 0.0
        fCar = 0.0
        ampRows = []
        for a in amps:
            c = ln.Circuit(process="16nmFINFET", vdd=0.90)
            c.addStimulus("s", 0.90)
            vbWf = ln.sine(0.50, a, fMod)
            c.addNeuron("N0", inp="s", out="n_out", vDram=0.90, vbias=vbWf)
            if addRcv:
                c.addNeuron("R0", inp="n_out", out="r_out", vDram=0.90, vbias=0.50)
            res = c.simulate(tStop=tStop, dt=dt, backend="numba", recordStride=4)
            cs = extractCycleSeries(
                res.t, res.y[:, 0, ln.idxVout], tStart=0.5e-9, tEnd=4.5e-9, hystFrac=0.08, minSwing=0.025
            )
            swDc, _, _, magS = demodDcAndTones(cs["tPk"], cs["vSwing"], [fMod], 1.5e-9, 4.5e-9)
            fDc, _, _, magF = demodDcAndTones(cs["tMid"], cs["fInstGhz"], [fMod], 1.5e-9, 4.5e-9)
            mAmPct = 100.0 * float(magS[0]) / max(swDc, 1e-6)
            parFmPct = 100.0 * float(magF[0]) / max(fDc, 1e-6)
            sel = (cs["tPk"] >= 1.5e-9) & (cs["tPk"] <= 4.5e-9)
            r2Am, _, _ = r2Linear(np.sin(2.0 * np.pi * fMod * cs["tPk"][sel]), cs["vSwing"][sel])
            ampRows.append({
                "amp_V": a,
                "m_am_pct": mAmPct,
                "par_fm_pct": parFmPct,
                "am_r2": r2Am,
                "f_car_GHz": fDc,
                "sw_dc_V": swDc,
            })
            if mAmPct > bestMAm:
                bestMAm = mAmPct
                parFmAtMax = parFmPct
                r2AtMax = r2Am
                fCar = fDc
        out[foLabel] = {
            "max_m_am_pct": bestMAm,
            "par_fm_at_max_pct": parFmAtMax,
            "am_r2_at_max": r2AtMax,
            "f_car_GHz": fCar,
            "sweep": ampRows,
        }
        print(
            f"  {foLabel}: max m_AM={bestMAm:.2f}%, par_FM={parFmAtMax:.3f}%, "
            f"R2={r2AtMax:.4f}, f_car={fCar:.2f} GHz"
        )

    # Vbias DC sweep at G2c operating point (V_stim=0.65 V, vDram=0.65 V, FO=1) verifying shoot-through foldover
    vbs = [0.36, 0.40, 0.44, 0.48, 0.50, 0.52, 0.54, 0.56, 0.60, 0.65, 0.75]
    swingsFo1 = []
    swingsFo0 = []
    for vb in vbs:
        for addRcv, lst in ((True, swingsFo1), (False, swingsFo0)):
            c = ln.Circuit(process="16nmFINFET", vdd=0.90)
            c.addStimulus("s", 0.65)
            c.addNeuron("N0", inp="s", out="n_out", vDram=0.65, vbias=vb)
            if addRcv:
                c.addNeuron("R0", inp="n_out", out="r_out", vDram=0.70, vbias=0.50)
            res = c.simulate(tStop=1.5e-9, dt=dt, backend="numba", recordStride=4)
            cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], tStart=0.5e-9, tEnd=1.5e-9)
            lst.append(cs["swingMeanV"])
    peakIdxFo1 = int(np.argmax(swingsFo1))
    out["vbias_dc_curve"] = {
        "vbias_V": vbs,
        "swing_FO1_V": swingsFo1,
        "swing_FO0_V": swingsFo0,
        "peak_vbias_FO1_V": vbs[peakIdxFo1],
        "peak_swing_FO1_V": swingsFo1[peakIdxFo1],
        "swing_at_0p65V_FO1_V": swingsFo1[vbs.index(0.65)],
        "foldover_present": swingsFo1[-1] < swingsFo1[peakIdxFo1] - 0.05,
    }
    print(
        f"  FO=1 Vbias curve (0.65V/0.65V): peak={swingsFo1[peakIdxFo1]:.3f} V "
        f"@ Vbias={vbs[peakIdxFo1]:.2f} V -> folds to {swingsFo1[-1]:.3f} V @ 0.75V"
    )
    return out


def runP1bFmAndPole() -> Dict[str, Any]:
    """FM (stim, BL transparent), step settling, M11+C0 f_3dB pole, and active H_mix."""
    print("\nP1b: FM (stim, BL), Step Settling, & M11+C0 Pole")
    dt = 0.25e-12
    fMod = 1.0e9
    out: Dict[str, Any] = {}

    # C2a stimulus FM (V_stim = 0.65 + 0.06 sin, vDram = 0.80)
    c = ln.Circuit(process="16nmFINFET", vdd=0.90)
    c.addStimulus("s", ln.sine(0.65, 0.06, fMod))
    c.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
    res = c.simulate(tStop=4.5e-9, dt=dt, backend="numba", recordStride=4)
    cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], 0.5e-9, 4.5e-9)
    fDc, _, _, magF = demodDcAndTones(cs["tMid"], cs["fInstGhz"], [fMod], 1.5e-9, 4.5e-9)
    swDc, _, _, magS = demodDcAndTones(cs["tPk"], cs["vSwing"], [fMod], 1.5e-9, 4.5e-9)
    sel = (cs["tMid"] >= 1.5e-9) & (cs["tMid"] <= 4.5e-9)
    r2Fm, _, _ = r2Linear(0.06 * np.sin(2.0 * np.pi * fMod * cs["tMid"][sel]), cs["fInstGhz"][sel])
    out["C2a_stim"] = {
        "f_carrier_GHz": fDc,
        "k_vco_GHz_per_V": float(magF[0]) / 0.06,
        "fm_r2": r2Fm,
        "par_am_pct": 100.0 * float(magS[0]) / max(swDc, 1e-6),
    }
    print(
        f"  C2a stim FM: f0={fDc:.2f} GHz, K_VCO={out['C2a_stim']['k_vco_GHz_per_V']:.2f} GHz/V, "
        f"R2={r2Fm:.4f}, par_AM={out['C2a_stim']['par_am_pct']:.2f}%"
    )

    # C2b BL transparent FM (WL=1.25 V, BL=0.72 + 0.06 sin, V_stim=0.90)
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    c.addStimulus("s", 0.90)
    c.addNeuron("N0", inp="s", out="o0", vDram=0.72, vbias=0.50, vWl=1.25, vBl=ln.sine(0.72, 0.06, fMod))
    res = c.simulate(tStop=4.5e-9, dt=dt, backend="numba", recordStride=4)
    cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], 0.5e-9, 4.5e-9)
    fDc, _, _, magF = demodDcAndTones(cs["tMid"], cs["fInstGhz"], [fMod], 1.5e-9, 4.5e-9)
    sel = (cs["tMid"] >= 1.5e-9) & (cs["tMid"] <= 4.5e-9)
    r2Bl, _, _ = r2Linear(0.06 * np.sin(2.0 * np.pi * fMod * cs["tMid"][sel]), cs["fInstGhz"][sel])
    out["C2b_bl_transparent"] = {
        "f_carrier_GHz": fDc,
        "k_vco_GHz_per_V": float(magF[0]) / 0.06,
        "fm_r2": r2Bl,
    }
    print(f"  C2b BL FM:   f0={fDc:.2f} GHz, K_VCO={out['C2b_bl_transparent']['k_vco_GHz_per_V']:.2f} GHz/V, R2={r2Bl:.4f}")

    # FM step response settling time (V_stim step 0.60 -> 0.72 V at t=1.0 ns)
    c = ln.Circuit(process="16nmFINFET", vdd=0.90)
    c.addStimulus("s", ln.pulse(0.72, delay=1.0e-9, width=1.5e-9, vLow=0.60, rise=2e-12, fall=2e-12))
    c.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
    res = c.simulate(tStop=2.0e-9, dt=dt, backend="numba", recordStride=2)
    cs = extractCycleSeries(res.t, res.y[:, 0, ln.idxVout], 0.3e-9, 1.9e-9)
    fPre = float(np.mean(cs["fInstGhz"][cs["tMid"] < 0.95e-9]))
    fPost = float(np.mean(cs["fInstGhz"][cs["tMid"] > 1.3e-9]))
    thresh = fPre + 0.90 * (fPost - fPre)
    after = np.where((cs["tMid"] >= 1.0e-9) & (cs["fInstGhz"] >= thresh))[0]
    tSettlePs = (cs["tMid"][after[0]] - 1.0e-9) * 1e12 if len(after) else float("nan")
    out["fm_step_settling_ps"] = float(tSettlePs)
    print(f"  FM step:     f_pre={fPre:.2f} -> f_post={fPost:.2f} GHz, 90% settling={tSettlePs:.1f} ps")

    # M11+C0 AC transfer function H_cap(f) at WL=1.25 V, BL_dc=0.65 V (G1a condition)
    freqsGhz = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.4]
    aBl = 0.04
    cPole = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for k, fg in enumerate(freqsGhz):
        cPole.addStimulus(f"s{k}", 0.65)
        cPole.addNeuron(
            f"N{k}",
            inp=f"s{k}",
            out=f"o{k}",
            vDram=0.65,
            vbias=0.50,
            vWl=1.25,
            vBl=ln.sine(0.65, aBl, fg * 1e9),
        )
    resP = cPole.simulate(tStop=4.5e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    hMag = []
    hPhDeg = []
    for k, fg in enumerate(freqsGhz):
        vcap = resP.y[:, k, ln.idxVcap]
        # 2.5 ns span at 10.4 GHz gives 26 integer cycles; 3.0 ns span fits 0.5..8.0 GHz
        tWinEnd = 4.0e-9 if abs(fg - 10.4) < 0.01 else 4.5e-9
        tWinStart = 1.5e-9
        ac, bs, mg = demodUniformIq(resP.t, vcap, [fg * 1e9], tWinStart, tWinEnd, dtResamp=2e-12)
        magRatio = float(mg[0]) / aBl
        phDeg = float(np.degrees(np.arctan2(ac[0], bs[0])))
        hMag.append(magRatio)
        hPhDeg.append(phDeg)
    fArr = np.array(freqsGhz)
    mArr = np.array(hMag)
    selP = mArr < 0.90
    if np.any(selP):
        f3dbEst = float(np.median(fArr[selP] / np.sqrt(np.maximum(1.0 / (mArr[selP] ** 2) - 1.0, 1e-6))))
    else:
        f3dbEst = float("nan")
    out["m11_c0_pole"] = {
        "freqs_GHz": freqsGhz,
        "h_cap_mag": hMag,
        "h_cap_phase_deg": hPhDeg,
        "f3db_est_GHz": f3dbEst,
        "h_1p0G_mag": hMag[freqsGhz.index(1.0)],
        "h_10p4G_mag": hMag[freqsGhz.index(10.4)],
        "h_10p4G_phase_deg": hPhDeg[freqsGhz.index(10.4)],
    }
    print(
        f"  M11+C0 pole: f_3dB={f3dbEst:.2f} GHz (Spectre: 5.81 GHz), "
        f"|H(10.4G)|={hMag[-1]:.3f} (Spectre: 0.480), ph={hPhDeg[-1]:.1f} deg (Spectre: -61.2 deg)"
    )

    # Active heterodyne H_mix(10.4G) / H_mix(1.0G) including M12 C_gd feedthrough
    fIf = 0.2e9
    mixGains: Dict[float, float] = {}
    for fCGhz in (1.0, 10.4):
        cM = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
        cM.addStimulus("s", ln.sine(0.65, 0.04, fCGhz * 1e9))
        cM.addNeuron(
            "N0",
            inp="s",
            out="o0",
            vDram=0.65,
            vbias=0.50,
            vWl=1.25,
            vBl=ln.sine(0.65, 0.04, (fCGhz + 0.2) * 1e9),
        )
        resM = cM.simulate(tStop=11.0e-9, dt=dt, backend="numba", recordStride=4)
        csM = extractCycleSeries(resM.t, resM.y[:, 0, ln.idxVout], 1.0e-9, 11.0e-9)
        _, _, mgIf = demodUniformIq(csM["tMid"], csM["fInstGhz"], [fIf], 1.0e-9, 11.0e-9)
        mixGains[fCGhz] = float(mgIf[0]) / (0.04 * 0.04)
    out["active_hmix_ratio_10p4G_to_1p0G"] = mixGains[10.4] / max(mixGains[1.0], 1e-9)
    out["active_hmix_1p0G_GHz_per_V2"] = mixGains[1.0]
    out["active_hmix_10p4G_GHz_per_V2"] = mixGains[10.4]
    print(
        f"  Active H_mix: 1.0G={mixGains[1.0]:.1f}, 10.4G={mixGains[10.4]:.1f} GHz/V^2 "
        f"-> ratio={out['active_hmix_ratio_10p4G_to_1p0G']:.3f} vs |H_cap|={hMag[-1]:.3f}"
    )
    return out


def runP1cPrcPmShil() -> Dict[str, Any]:
    """Type-I & Type-II PRC, 1:1 pure PM, 2:1 SHIL bistability, and ~25 ps toggle."""
    print("\nP1c: PRC (Type-I/II), 1:1 Pure PM, & 2:1 SHIL Toggle")
    dt = 0.25e-12
    out: Dict[str, Any] = {}

    cRef = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cRef.addStimulus("s", 0.65)
    cRef.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
    rRef = cRef.simulate(tStop=1.6e-9, dt=dt, backend="numba", recordStride=1)
    csRef = extractCycleSeries(rRef.t, rRef.y[:, 0, ln.idxVout], 0.4e-9, 1.55e-9)
    tC0 = float(csRef["tCross"][10])
    tPer0 = float(np.median(np.diff(csRef["tCross"])))
    tMeasIdx = 30
    tRefLate = float(csRef["tCross"][tMeasIdx])
    f0Hz = 1.0 / tPer0
    print(f"  PRC baseline: f0={f0Hz * 1e-9:.2f} GHz, T0={tPer0 * 1e12:.2f} ps")

    # Matched-dummy reference removes constant C_inj loading phase offset for out_cap PRC
    cRefCap = ln.Circuit(process="16nmFINFET", vdd=0.90)
    cRefCap.addStimulus("s", 0.65)
    cRefCap.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
    cRefCap.addAcShunt("N0", "vOut", rOhm=500.0, vRef=0.0, cF=0.5e-15)
    rRefCap = cRefCap.simulate(tStop=1.6e-9, dt=dt, backend="numba", recordStride=1)
    csRefCap = extractCycleSeries(rRefCap.t, rRefCap.y[:, 0, ln.idxVout], 0.4e-9, 1.55e-9)
    tC0Cap = float(csRefCap["tCross"][10])
    tPer0Cap = float(np.median(np.diff(csRefCap["tCross"])))
    tRefLateCap = float(csRefCap["tCross"][tMeasIdx])

    phases = np.linspace(0.0, 1.0, 12, endpoint=False)
    prcRes: Dict[str, Any] = {}
    for port in ("stim", "vdd", "out_cap"):
        dphis = []
        tcBase = tC0Cap if port == "out_cap" else tC0
        tUse = tPer0Cap if port == "out_cap" else tPer0
        tLateUse = tRefLateCap if port == "out_cap" else tRefLate
        for ph in phases:
            tP = tcBase + ph * tUse
            c = ln.Circuit(process="16nmFINFET", vdd=0.90)
            if port == "stim":
                c.addStimulus("s", ln.pulse(0.65 + 0.15, delay=tP, width=5e-12, vLow=0.65, rise=0.5e-12, fall=0.5e-12))
                c.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
            elif port == "vdd":
                c.setVddWaveform(ln.pulse(0.90 + 0.15, delay=tP, width=5e-12, vLow=0.90, rise=0.5e-12, fall=0.5e-12))
                c.addStimulus("s", 0.65)
                c.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
            else:
                c.addStimulus("s", 0.65)
                c.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
                c.addAcInjection(
                    "N0",
                    "vOut",
                    ln.pulse(0.18, delay=tP, width=5e-12, vLow=0.0, rise=0.5e-12, fall=0.5e-12),
                    rOhm=500.0,
                    cF=0.5e-15,
                )
            r = c.simulate(tStop=1.6e-9, dt=dt, backend="numba", recordStride=1)
            cs = extractCycleSeries(r.t, r.y[:, 0, ln.idxVout], 0.4e-9, 1.55e-9)
            tcNear = cs["tCross"][int(np.argmin(np.abs(cs["tCross"] - tLateUse)))]
            dphi = 360.0 * (tLateUse - tcNear) / tUse
            while dphi > 180.0:
                dphi -= 360.0
            while dphi < -180.0:
                dphi += 360.0
            dphis.append(float(dphi))
        mn, mx = float(np.min(dphis)), float(np.max(dphis))
        cls = "Type-II (bipolar)" if (mn < -0.5 and mx > 0.5) else "Type-I (monopolar)"
        prcRes[port] = {"phases": phases.tolist(), "dphi_deg": dphis, "min_deg": mn, "max_deg": mx, "class": cls}
        print(f"  PRC {port:8s}: min={mn:+.2f} deg, max={mx:+.2f} deg -> {cls}")
    out["prc"] = prcRes

    # 1:1 VDD injection locking -> pure PM (>90 deg phase span via vDram sweep)
    c0 = ln.Circuit(process="16nmFINFET", vdd=0.90)
    c0.addStimulus("s", 0.90)
    c0.addNeuron("N0", inp="s", out="o0", vDram=0.80, vbias=0.50)
    r0 = c0.simulate(tStop=1.2e-9, dt=dt, backend="numba", recordStride=2)
    fLock = extractCycleSeries(r0.t, r0.y[:, 0, ln.idxVout], 0.4e-9, 1.2e-9)["fMeanGhz"] * 1e9

    wsPm = np.linspace(0.74, 0.86, 13)
    cPm = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, 0.06, fLock))
    for k, vw in enumerate(wsPm):
        cPm.addStimulus(f"s{k}", 0.90)
        cPm.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=float(vw), vbias=0.50)
    rPm = cPm.simulate(tStop=3.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    lockedPhis = []
    maxFerr = 0.0
    for k in range(len(wsPm)):
        cs = extractCycleSeries(rPm.t, rPm.y[:, k, ln.idxV1], 1.2e-9, 3.0e-9)
        ferr = 100.0 * abs(cs["fMeanGhz"] * 1e9 - fLock) / fLock
        if ferr < 0.25:
            m = rPm.t >= 1.5e-9
            ts = rPm.t[m]
            vn = rPm.y[m, k, ln.idxV1] - np.mean(rPm.y[m, k, ln.idxV1])
            z = np.mean(vn * np.exp(-1j * 2.0 * np.pi * fLock * ts))
            lockedPhis.append(float(np.degrees(np.angle(z))))
            maxFerr = max(maxFerr, ferr)
    if len(lockedPhis) >= 2:
        unwrapped = np.degrees(np.unwrap(np.radians(lockedPhis)))
        pmSpan = float(np.max(unwrapped) - np.min(unwrapped))
    else:
        pmSpan = 0.0
    out["pure_pm_1to1"] = {
        "f_lock_GHz": fLock * 1e-9,
        "n_locked": len(lockedPhis),
        "phase_span_deg": pmSpan,
        "max_freq_err_pct": maxFerr,
    }
    print(
        f"  1:1 Pure PM: f_lock={fLock * 1e-9:.2f} GHz, locked={len(lockedPhis)}/{len(wsPm)}, "
        f"span={pmSpan:.1f} deg, max_ferr={maxFerr:.4f}%"
    )

    # 2:1 SHIL bistability ({0, 180 deg}) and deterministic pulse-width toggle
    fPump = 2.0 * fLock
    icA = np.array([0.90, 0.90, 0.62, 0.75, 0.0, 0.0, 0.0, 0.80])
    icB = np.array([0.62, 0.90, 0.90, 0.75, 0.0, 0.0, 0.0, 0.80])
    cShil = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, 0.08, fPump))
    cShil.addStimulus("sa", 0.90)
    cShil.addStimulus("sb", 0.90)
    cShil.addNeuron("A", inp="sa", out="oa", vDram=0.80, vbias=0.50, ic=icA)
    cShil.addNeuron("B", inp="sb", out="ob", vDram=0.80, vbias=0.50, ic=icB)
    rSh = cShil.simulate(tStop=3.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    phiA = extractShilSpinPhaseDeg(rSh.t, rSh.y[:, 0, ln.idxV1], fPump, 1.5e-9, 3.0e-9)
    phiB = extractShilSpinPhaseDeg(rSh.t, rSh.y[:, 1, ln.idxV1], fPump, 1.5e-9, 3.0e-9)
    sepDeg = abs(((phiB - phiA + 180.0) % 360.0) - 180.0)
    print(f"  2:1 SHIL bistability: f_pump={fPump * 1e-9:.2f} GHz, phi_A={phiA:.1f} deg, phi_B={phiB:.1f} deg, sep={sepDeg:.2f} deg")

    widthsPs = [10.0, 14.0, 18.0, 22.0, 25.0, 28.0, 32.0, 36.0, 40.0, 45.0]
    cTog = ln.Circuit(process="16nmFINFET", vdd=ln.sine(0.90, 0.08, fPump))
    for k, wPs in enumerate(widthsPs):
        cTog.addStimulus(
            f"s{k}", ln.pulse(0.50, delay=1.5e-9, width=wPs * 1e-12, vLow=0.90, rise=1e-12, fall=1e-12)
        )
        cTog.addNeuron(f"T{k}", inp=f"s{k}", out=f"o{k}", vDram=0.80, vbias=0.50, ic=icA)
    rTog = cTog.simulate(tStop=3.5e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    togRows = []
    for k, wPs in enumerate(widthsPs):
        phPre = extractShilSpinPhaseDeg(rTog.t, rTog.y[:, k, ln.idxV1], fPump, 0.6e-9, 1.45e-9)
        phPost = extractShilSpinPhaseDeg(rTog.t, rTog.y[:, k, ln.idxV1], fPump, 2.3e-9, 3.5e-9)
        dphi = abs(((phPost - phPre + 180.0) % 360.0) - 180.0)
        togRows.append({"width_ps": wPs, "delta_phi_deg": float(dphi), "flipped": bool(dphi > 150.0)})
    flippedWs = [r["width_ps"] for r in togRows if r["flipped"]]
    out["shil_2to1"] = {
        "f_pump_GHz": fPump * 1e-9,
        "bistable_sep_deg": float(sepDeg),
        "bistable_pass": bool(abs(sepDeg - 180.0) < 10.0),
        "toggle_sweep": togRows,
        "flipped_widths_ps": flippedWs,
        "toggle_pass": len(flippedWs) > 0,
    }
    print(f"  SHIL toggle: flipped at widths={flippedWs} ps")
    return out


def runP1dWave2Primitives() -> Dict[str, Any]:
    """4-quadrant stacked-tail mixing, envelope |x|^2, shared_bus -180 deg sync, 3*f0 lock, morphology."""
    print("\nP1d: Wave 2 Primitives (Mix, Env, Shared-Bus -180, 3*f0, Morphology)")
    dt = 0.25e-12
    out: Dict[str, Any] = {}

    # 4-quadrant signed series-stacked tail mixing (M10 x M12 beat product)
    f1, f2 = 1.0e9, 1.5e9
    fBeat = f2 - f1
    pairs = [(a1, a2) for a1 in (-0.04, -0.02, 0.0, 0.02, 0.04) for a2 in (-0.04, 0.02, 0.04)]
    cMix = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for k, (a1, a2) in enumerate(pairs):
        cMix.addStimulus(f"s{k}", ln.sine(0.65, a1, f1))
        cMix.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=0.65, vbias=0.50, vWl=1.25, vBl=ln.sine(0.65, a2, f2))
    rMix = cMix.simulate(tStop=6.5e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    prods = []
    beats = []
    for k, (a1, a2) in enumerate(pairs):
        cs = extractCycleSeries(rMix.t, rMix.y[:, k, ln.idxVout], 0.5e-9, 6.5e-9)
        ac, _, _ = demodUniformIq(cs["tMid"], cs["fInstGhz"], [fBeat], 2.5e-9, 6.5e-9)
        # sin(w1*t)*sin(w2*t) = 0.5*(cos((w2-w1)*t) - cos((w2+w1)*t)): cosine component carries signed product
        prods.append(a1 * a2)
        beats.append(float(ac[0]))
    r24q, slope4q, _ = r2Linear(np.array(prods), np.array(beats))
    out["stacked_tail_4quad_mix"] = {"signed_product_r2": r24q, "slope_GHz_per_V2": slope4q}
    print(f"  4-Quad Mix:  R2={r24q:.5f} (Spectre: 0.99881), slope={slope4q:.1f} GHz/V^2")

    # Rectifying-knee envelope extraction
    fEnv = 0.8e9
    fSub = 8.0e9
    ampsEnv = [0.02, 0.04, 0.06, 0.08, 0.10]
    cEnv = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for k, ae in enumerate(ampsEnv):
        def _envWf(t, a=ae):
            return 0.48 + a * (1.0 + 0.8 * np.sin(2.0 * np.pi * fEnv * t)) * np.sin(2.0 * np.pi * fSub * t)
        cEnv.addStimulus(f"s{k}", _envWf)
        cEnv.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=0.80, vbias=0.50)
    rEnv = cEnv.simulate(tStop=5.5e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    envMags = []
    for k in range(len(ampsEnv)):
        cs = extractCycleSeries(rEnv.t, rEnv.y[:, k, ln.idxVout], 0.5e-9, 5.5e-9)
        _, _, mg = demodUniformIq(cs["tMid"], cs["fInstGhz"], [fEnv], 1.5e-9, 5.25e-9)
        envMags.append(float(mg[0]))
    r2Env, _, _ = r2Linear(np.array(ampsEnv) ** 2, np.array(envMags))
    out["envelope_extraction"] = {"baseband_r2_vs_a2": r2Env, "max_fenv_GHz": float(np.max(envMags))}
    print(f"  Envelope |x|^2: R2={r2Env:.4f} (Spectre: 0.899-0.974), max_fenv={np.max(envMags):.2f} GHz")

    # Staggered shared_bus -180 deg mutual lock vs uncoupled control (w_A=0.70 V, 6 ps stagger)
    wsB = [0.68, 0.69, 0.70, 0.71, 0.72]
    busLocked = 0
    busDphis = []
    busPlvs = []
    ctrlPlvs = []
    for wb in wsB:
        cb = ln.Circuit(process="16nmFINFET", vdd=0.90)
        cb.addStimulus("sa", ln.pulse(0.90, delay=0.050e-9, width=4.0e-9))
        cb.addStimulus("sb", ln.pulse(0.90, delay=0.056e-9, width=4.0e-9))
        cb.addNeuron("A", inp="sa", out="shared_bus", vDram=0.70, vbias=0.50)
        cb.addNeuron("B", inp="sb", out="shared_bus", vDram=wb, vbias=0.50)
        rb = cb.simulate(tStop=3.5e-9, dt=dt, backend="numba", recordStride=2)
        cA = extractCycleSeries(rb.t, rb.y[:, 0, ln.idxV1], 1.5e-9, 3.5e-9)["tCross"]
        cB = extractCycleSeries(rb.t, rb.y[:, 1, ln.idxV1], 1.5e-9, 3.5e-9)["tCross"]
        per = float(np.median(np.diff(cA)))
        zs = [np.exp(1j * 2.0 * np.pi * (tr - cB[int(np.argmin(np.abs(cB - tr)))]) / per) for tr in cA[1:-1]]
        plv = float(np.abs(np.mean(zs)))
        dphi = float(np.degrees(np.angle(np.mean(zs))))
        busPlvs.append(plv)
        busDphis.append(dphi)
        if plv > 0.95:
            busLocked += 1

        # Uncoupled control over 6 ns window for unbiased baseline PLV
        if abs(wb - 0.70) > 0.015:
            cu = ln.Circuit(process="16nmFINFET", vdd=0.90)
            cu.addStimulus("sa", ln.pulse(0.90, delay=0.050e-9, width=7.0e-9))
            cu.addStimulus("sb", ln.pulse(0.90, delay=0.056e-9, width=7.0e-9))
            cu.addNeuron("A", inp="sa", out="oa", vDram=0.70, vbias=0.50)
            cu.addNeuron("B", inp="sb", out="ob", vDram=wb, vbias=0.50)
            ru = cu.simulate(tStop=6.5e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
            uA = extractCycleSeries(ru.t, ru.y[:, 0, ln.idxV1], 0.5e-9, 6.5e-9)["tCross"]
            uB = extractCycleSeries(ru.t, ru.y[:, 1, ln.idxV1], 0.5e-9, 6.5e-9)["tCross"]
            perU = float(np.median(np.diff(uA)))
            zsu = [np.exp(1j * 2.0 * np.pi * (tr - uB[int(np.argmin(np.abs(uB - tr)))]) / perU) for tr in uA[1:-1]]
            ctrlPlvs.append(float(np.abs(np.mean(zsu))))
    out["shared_bus_sync"] = {
        "ws_b": wsB,
        "locked_pts": busLocked,
        "plvs": busPlvs,
        "dphis_deg": busDphis,
        "uncoupled_max_plv": float(np.max(ctrlPlvs)),
    }
    print(
        f"  Shared-Bus Sync: locked={busLocked}/5, PLVs={[round(x, 4) for x in busPlvs]}, "
        f"dphis={[round(x, 1) for x in busDphis]} deg, ctrl_max_PLV={np.max(ctrlPlvs):.4f}"
    )

    # Subthreshold 3*f0 resonance across w = [0.55, 0.65, 0.75, 0.90]
    ws3f = [0.55, 0.65, 0.75, 0.90]
    fsIn = np.linspace(16.0, 32.0, 17)
    cRes = ln.Circuit(process="16nmFINFET", vdd=0.90)
    idxMap = []
    for w in ws3f:
        for fg in fsIn:
            nm = f"R_{w:.2f}_{fg:.0f}"
            cRes.addStimulus(f"s_{nm}", ln.sine(0.36, 0.22, fg * 1e9))
            cRes.addNeuron(nm, inp=f"s_{nm}", out=f"o_{nm}", vDram=w, vbias=0.50)
            idxMap.append((w, fg))
    r3f = cRes.simulate(tStop=2.0e-9, dt=dt, backend="numba", parallel=True, recordStride=4)
    peaks3f: Dict[str, Any] = {}
    for w in ws3f:
        bestRms = 0.0
        bestFg = 0.0
        bestRate = 0.0
        for k, (wk, fg) in enumerate(idxMap):
            if wk != w:
                continue
            m = r3f.t >= 0.6e-9
            vO = r3f.y[m, k, ln.idxVout]
            vRmsMv = float(np.std(vO)) * 1e3
            cs = extractCycleSeries(r3f.t, r3f.y[:, k, ln.idxVout], 0.6e-9, 2.0e-9, minSwing=0.15)
            if vRmsMv > bestRms:
                bestRms = vRmsMv
                bestFg = fg
                bestRate = cs["fMeanGhz"]
        peaks3f[f"w={w:.2f}"] = {
            "peak_f_in_GHz": float(bestFg),
            "peak_v_rms_mV": float(bestRms),
            "rate_GHz": float(bestRate),
            "ratio_fin_over_rate": float(bestFg / max(bestRate, 1e-6)) if bestRate > 0.5 else 0.0,
        }
        print(
            f"  3*f0 Resonance w={w:.2f}: peak f_in={bestFg:.1f} GHz, v_rms={bestRms:.1f} mV, "
            f"rate={bestRate:.2f} GHz (ratio={peaks3f[f'w={w:.2f}']['ratio_fin_over_rate']:.2f})"
        )
    out["resonance_3f0"] = peaks3f

    # Equal-RMS waveform morphology asymmetry (V_dc=0.44 V, w=0.90 V, RMS=0.1414 V, f=50 GHz)
    fSh = 50.0e9
    vDc = 0.44
    rmsTgt = 0.141421356

    def makeShapeWf(kind: str):
        def _fn(t):
            ph = np.mod(fSh * t, 1.0)
            if kind == "sine":
                x = np.sin(2.0 * np.pi * ph)
            elif kind == "square50":
                x = np.tanh(12.0 * np.sin(2.0 * np.pi * ph))
            elif kind == "saw_fall":
                x = np.where(ph < 0.08, -1.0 + 2.0 * (ph / 0.08), 1.0 - 2.0 * ((ph - 0.08) / 0.92))
            elif kind == "saw_rise":
                x = np.where(ph < 0.92, -1.0 + 2.0 * (ph / 0.92), 1.0 - 2.0 * ((ph - 0.92) / 0.08))
            else:
                x = np.where(ph < 0.15, np.sin(np.pi * ph / 0.15), 0.0)
            x = x - np.mean(x)
            rms = np.sqrt(np.mean(x * x))
            return vDc + (rmsTgt / max(rms, 1e-12)) * x
        return _fn

    shapes = ["sine", "square50", "saw_fall", "saw_rise", "spike15"]
    cSh = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for k, sh in enumerate(shapes):
        cSh.addStimulus(f"s{k}", makeShapeWf(sh))
        cSh.addNeuron(f"N{k}", inp=f"s{k}", out=f"o{k}", vDram=0.90, vbias=0.50)
    rSh = cSh.simulate(tStop=2.0e-9, dt=dt, backend="numba", parallel=True, recordStride=2)
    shapeRates: Dict[str, float] = {}
    for k, sh in enumerate(shapes):
        cs = extractCycleSeries(rSh.t, rSh.y[:, k, ln.idxVout], 0.5e-9, 2.0e-9)
        shapeRates[sh] = float(cs["fMeanGhz"])
    asymRatio = shapeRates["saw_fall"] / max(shapeRates["saw_rise"], 1e-6)
    out["equal_rms_morphology"] = {
        "f_drive_GHz": fSh * 1e-9,
        "rates_GHz": shapeRates,
        "saw_fall_vs_rise_ratio": float(asymRatio),
    }
    print(
        f"  Equal-RMS Shapes ({fSh * 1e-9:.0f} GHz): "
        f"{ {k: round(v, 2) for k, v in shapeRates.items()} } | saw_fall/saw_rise={asymRatio:.3f}"
    )
    return out


def plotP1(
    p1a: Dict[str, Any],
    p1b: Dict[str, Any],
    p1c: Dict[str, Any],
    p1d: Dict[str, Any],
    specW1: Optional[Dict[str, Any]],
    specW2s: Optional[Dict[str, Any]],
) -> None:
    ensureDirs()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    ax = axes[0, 0]
    vbs = p1a["vbias_dc_curve"]["vbias_V"]
    ax.plot(vbs, p1a["vbias_dc_curve"]["swing_FO0_V"], "o-", lw=2, label="FO=0 Swing (Python)")
    ax.plot(vbs, p1a["vbias_dc_curve"]["swing_FO1_V"], "s-", lw=2, label="FO=1 Swing (Python)")
    ax.axvline(0.54, color="crimson", ls="--", lw=1.2, label="Spectre 0.54V foldover")
    ax.set_xlabel("Vbias (V)")
    ax.set_ylabel("Output Swing (V)")
    ax.set_title(f"P1a: Vbias AM & Foldover\nFO0 m_AM={p1a['FO0']['max_m_am_pct']:.1f}% | FO1={p1a['FO1']['max_m_am_pct']:.1f}%")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    fg = p1b["m11_c0_pole"]["freqs_GHz"]
    hm = p1b["m11_c0_pole"]["h_cap_mag"]
    ax.plot(fg, hm, "o-", lw=2, color="C0", label=f"Python |H_cap| (f3dB={p1b['m11_c0_pole']['f3db_est_GHz']:.2f}G)")
    ax.scatter([1.0, 10.4], [0.9767, 0.4803], marker="*", s=130, color="crimson", zorder=5, label="Spectre G1a (f3dB=5.81G)")
    ax.axhline(1.0 / np.sqrt(2.0), color="gray", ls=":", lw=1)
    ax.set_xlabel("Modulation Frequency (GHz)")
    ax.set_ylabel("|H_cap(f)|")
    ax.set_title("P1b: M11+C0 Low-Pass Pole (WL=1.25V)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    for port, col, mk in (("stim", "C0", "o"), ("vdd", "C1", "s"), ("out_cap", "C2", "^")):
        pr = p1c["prc"][port]
        ax.plot(pr["phases"], pr["dphi_deg"], f"{mk}-", lw=1.8, color=col, label=f"{port} ({pr['class'].split()[0]})")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Perturbation Phase (cycle fraction)")
    ax.set_ylabel("Phase Shift Delta-Phi (deg)")
    ax.set_ylim(-4.0, 31.0)
    ax.set_title("P1c: Type-I (stim, VDD) vs Type-II (out_cap) PRC")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    wsPy = [r["width_ps"] for r in p1c["shil_2to1"]["toggle_sweep"]]
    dpPy = [r["delta_phi_deg"] for r in p1c["shil_2to1"]["toggle_sweep"]]
    ax.plot(wsPy, dpPy, "o-", lw=2, color="C0", label="Python (16nmFINFET)")
    if specW1 is not None:
        wsSp = [r["width_ps"] for r in specW1["Wave1_Supplement"]["shil_flip_sweep"]]
        dpSp = [r["delta_phi_deg"] for r in specW1["Wave1_Supplement"]["shil_flip_sweep"]]
        ax.plot(wsSp, dpSp, "s--", lw=1.6, color="crimson", alpha=0.85, label="Spectre (Wave 1 Supp)")
    ax.axhline(180.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Stimulus Pulse Width (ps)")
    ax.set_ylabel("|Delta-Phi| (deg)")
    ax.set_title(f"P1c: 2:1 SHIL Bistable Toggle (sep={p1c['shil_2to1']['bistable_sep_deg']:.1f} deg)")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ws3 = [0.55, 0.65, 0.75, 0.90]
    pyF = [p1d["resonance_3f0"][f"w={w:.2f}"]["peak_f_in_GHz"] for w in ws3]
    ax.plot(ws3, pyF, "o-", lw=2, color="C0", label="Python 3*f0 Peak")
    if specW2s is not None:
        spF = [specW2s["C6_supp_ac_zoom"]["zoom_3f0_peaks"][f"w={w:.2f}"]["peak_f_in_GHz"] for w in ws3]
        ax.plot(ws3, spF, "s--", lw=2, color="crimson", label="Spectre 3*f0 Peak")
    ax.set_xlabel("DRAM Weight vCap (V)")
    ax.set_ylabel("Resonant Input Freq f_in = 3*f0 (GHz)")
    ax.set_title("P1d: Weight-Tunable 3*f0 Subharmonic Lock")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    shapes = ["saw_fall", "saw_rise", "sine", "square50", "spike15"]
    pyR = [p1d["equal_rms_morphology"]["rates_GHz"][s] for s in shapes]
    x = np.arange(len(shapes))
    bars = ax.bar(x, pyR, color=["C0", "C3", "C2", "C1", "C4"], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(shapes, rotation=20, fontsize=8.5)
    ax.set_ylabel("Mean Firing Rate (GHz)")
    ax.set_title(f"P1d: Equal-RMS Shape Asymmetry\nsaw_fall/saw_rise = {p1d['equal_rms_morphology']['saw_fall_vs_rise_ratio']:.3f}x")
    ax.grid(True, axis="y", alpha=0.3)
    for b, val in zip(bars, pyR):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(pyR) * 1.18)

    fig.suptitle("Stage P1 Parity: larshNeuron vs 16 nm FinFET Spectre (Wave 1 & Wave 2)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outPng = os.path.join(plotsDir, "figP1Wave12Parity.png")
    fig.savefig(outPng, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {outPng}")


def main() -> None:
    t0 = time.perf_counter()
    spectreDir = parseSpectreDataDirArg()
    specW1 = loadSpectreJson("Wave1_Modulation/wave1_summary_report.json", spectreDir)
    specW2s = loadSpectreJson("Wave2_Multiplex_Sync_Resonance/wave2_supp_summary_report.json", spectreDir)

    p1a = runP1aAm()
    p1b = runP1bFmAndPole()
    p1c = runP1cPrcPmShil()
    p1d = runP1dWave2Primitives()

    plotP1(p1a, p1b, p1c, p1d, specW1, specW2s)

    gates = {
        "p1a_am_fo1_gt_fo0_and_low_par_fm": (p1a["FO1"]["max_m_am_pct"] > p1a["FO0"]["max_m_am_pct"]) and (p1a["FO1"]["par_fm_at_max_pct"] < 3.0),
        "p1a_vbias_foldover": bool(p1a["vbias_dc_curve"]["foldover_present"]),
        "p1b_fm_kvco_and_fast_step": (p1b["C2a_stim"]["k_vco_GHz_per_V"] > 80.0) and (p1b["fm_step_settling_ps"] < 30.0),
        "p1b_m11_c0_pole_present": (2.5 <= p1b["m11_c0_pole"]["f3db_est_GHz"] <= 10.0),
        "p1c_prc_typeI_and_typeII": ("Type-I" in p1c["prc"]["stim"]["class"]) and ("Type-I" in p1c["prc"]["vdd"]["class"]) and ("Type-II" in p1c["prc"]["out_cap"]["class"]),
        "p1c_pure_pm_gt_90deg": p1c["pure_pm_1to1"]["phase_span_deg"] >= 90.0,
        "p1c_shil_bistable_and_toggle": p1c["shil_2to1"]["bistable_pass"] and p1c["shil_2to1"]["toggle_pass"],
        "p1d_4quad_mix_r2_ge_0p98": p1d["stacked_tail_4quad_mix"]["signed_product_r2"] >= 0.98,
        "p1d_shared_bus_antiphase_sync": p1d["shared_bus_sync"]["locked_pts"] >= 4 and p1d["shared_bus_sync"]["uncoupled_max_plv"] < 0.10,
        "p1d_3f0_tunable_resonance": p1d["resonance_3f0"]["w=0.90"]["peak_f_in_GHz"] > p1d["resonance_3f0"]["w=0.55"]["peak_f_in_GHz"],
        "p1d_equal_rms_saw_asym": p1d["equal_rms_morphology"]["saw_fall_vs_rise_ratio"] > 1.03,
    }
    elapsed = time.perf_counter() - t0
    print(f"\nStage P1 Gates ({sum(gates.values())}/{len(gates)} PASS) in {elapsed:.1f}s:")
    for k, v in gates.items():
        print(f"  {k:40s}: {'PASS' if v else 'FAIL'}")

    saveParityJson("p1Wave12Primitives.json", {
        "elapsed_s": elapsed,
        "gates": gates,
        "all_pass": all(gates.values()),
        "P1a": p1a,
        "P1b": p1b,
        "P1c": p1c,
        "P1d": p1d,
    })
    if not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
