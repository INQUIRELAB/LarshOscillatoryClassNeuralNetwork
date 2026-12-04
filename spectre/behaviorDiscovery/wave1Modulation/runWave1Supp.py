#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Wave 1 supplemental Spectre worker: fan-out AM, matched-cap PRC, fine 1:1 lock, and SHIL flip."""

from __future__ import annotations

import argparse
import cmath
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

scriptDir = Path(__file__).resolve().parent
if str(scriptDir) not in sys.path:
    sys.path.insert(0, str(scriptDir))

from runWave1 import (  # noqa: E402
    c1Fields,
    c3LockFields,
    c3PrcFields,
    computePowerMetrics,
    dftMagAtFreq,
    extractCycles,
    fitHarmonicSeries,
    iterNutasciiBlocks,
    pdkInclude,
    resampleUniform,
    runSpectreJob,
    saveTraceCsv,
    subcktDef,
    vWl,
    wrapPi,
    writeCsv,
)


def measureFreeRefCustomStim(vdd: float, wDram: float, vStim: float, workRoot: str):
    """Measure free-running period t0, frequency f0, and rising edge near 4.0 ns."""
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"ref_v{vdd:.2f}_w{wDram:.2f}_s{vStim:.2f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    scs = "\n".join([
        f"// Free ref | VDD={vdd:.3f} w={wDram:.3f} stim={vStim:.3f}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        f"V_VDD  (vdd_rail 0)  vsource dc={vdd:.4f} type=dc",
        f"V_BIAS (vbias_net 0) vsource dc={vbiasNom:.4f} type=dc",
        f"V_WL   (wl_net 0)    vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        f"V_BL   (bl_net 0)    vsource dc={wDram:.4f} type=dc",
        f"V_STIM (stim_net 0)  vsource type=pulse val0=0 val1={vStim:.4f} delay=2.5n rise=10p fall=10p width=20n period=100n",
        "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=7n skipdc=yes maxstep=1p outputstart=3.8n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawPath, _ = runSpectreJob(shardDir, scs)
    tEdge0, period0 = 4.0e-9, 20.0e-12
    for sig in iterNutasciiBlocks(rawPath):
        tU, vU = resampleUniform(sig["time"], sig["vout"], 3.9e-9, 6.8e-9, 1.0e-12)
        tRise, _, _, _, _, _ = extractCycles(tU, vU, minSwing=0.04)
        edges = [tr for tr in tRise if tr >= 4.0e-9]
        if len(edges) >= 8:
            tEdge0 = edges[0]
            period0 = sum(edges[k + 1] - edges[k] for k in range(len(edges) - 1)) / (len(edges) - 1)
    shutil.rmtree(shardDir, ignore_errors=True)
    return period0, 1.0 / (period0 * 1e9), tEdge0


def runC1bFanoutShard(args):
    fo, vdd, fMGhz, ampList, workRoot, wfDir = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"c1b_fo{fo}_v{vdd:.2f}_fm{fMGhz:.1f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    ampsStr = " ".join(f"{a:.4f}" for a in ampList)

    lines = [
        f"// C1b vbias AM with fan-out={fo} downstream M10 gates",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters f_m={fMGhz:.6f}G",
        f"parameters amp_m={ampList[0]:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        subcktDef,
        "V_VDD_DC (vdd_rail 0)       vsource dc=vdd_val type=dc",
        "V_WL     (wl_net 0)         vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL     (bl_net 0)         vsource dc=vdd_val type=dc",
        "V_STIM   (stim_net 0)       vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
        "V_BIAS_D (vb_mid 0)         vsource dc=vbias_nom type=dc",
        "V_BIAS_A (vbias_net vb_mid) vsource type=sine sinedc=0 ampl=amp_m freq=f_m delay=3.5n",
        "V_BIAS_L (vbias_load 0)     vsource dc=vbias_nom type=dc",
        "X0 (vdd_rail 0 stim_net bl_net wl_net vbias_net vout cap0 vgnd0 n1_0) larsh_cell",
    ]
    icParts = ["vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0"]
    for k in range(fo):
        lines.append(
            f"XL{k} (vdd_rail 0 vout bl_net wl_net vbias_load vout_l{k} cap_l{k} vgnd_l{k} n1_l{k}) larsh_cell"
        )
        icParts.append(
            f"vout_l{k}=0 cap_l{k}=0 vgnd_l{k}=0 n1_l{k}=0 XL{k}.net2=0 XL{k}.net9=0 XL{k}.net10=0 XL{k}.net15=0"
        )
    lines.extend([
        "ic " + " \\\n   ".join(icParts),
        "save vout vdd_rail vbias_net cap0 V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_amp sweep param=amp_m values=[{ampsStr}] {{",
        "    tran tran stop=14n skipdc=yes maxstep=2p outputstart=4n strobeperiod=2p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    fMHz = fMGhz * 1e9
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        ampM = ampList[idx]
        tAll, vAll = sig["time"], sig["vout"]
        tU, vU = resampleUniform(tAll, vAll, 4.0e-9, 14.0e-9, 2.0e-12)
        eFj, pUw = computePowerMetrics(tAll, sig["vdd_rail"], sig["V_VDD_DC:p"], 4.0e-9, 14.0e-9)
        tRise, tPk, vPk, vVal, envPp, (tFr, fInst) = extractCycles(tU, vU, minSwing=0.025)
        amFit = (
            fitHarmonicSeries(tPk, envPp, fMHz, nHarm=3)
            if len(tPk) >= 10
            else {"dc": 0, "a1": 0, "r2_fund": 0, "thd_db": 0, "nrmse_pct": 100}
        )
        fmFit = (
            fitHarmonicSeries(tFr, fInst, fMHz, nHarm=3)
            if len(tFr) >= 10
            else {"dc": 0, "a1": 0, "r2_fund": 0}
        )
        fCar = fmFit["dc"]
        mAm = amFit["a1"] / amFit["dc"] if amFit["dc"] > 1e-6 else 0.0
        parFmPct = (fmFit["a1"] / fCar * 100.0) if fCar > 1e-6 else 0.0
        sCar = dftMagAtFreq(vU, 2e-12, fCar * 1e9) if fCar > 0.1 else 0.0
        sLsb = dftMagAtFreq(vU, 2e-12, fCar * 1e9 - fMHz) if fCar * 1e9 > fMHz else 0.0
        sUsb = dftMagAtFreq(vU, 2e-12, fCar * 1e9 + fMHz) if fCar > 0.1 else 0.0
        sbDbc = 20.0 * math.log10(max(0.5 * (sLsb + sUsb), 1e-12) / max(sCar, 1e-12)) if sCar > 1e-6 else -120.0
        rows.append({
            "sample_id": f"{tag}_a{idx:02d}",
            "mech": f"C1b_vbias_FO{fo}",
            "vdd_V": vdd,
            "v_dc_V": vbiasNom,
            "w_dram_V": vdd,
            "f_m_GHz": fMGhz,
            "amp_m_V": ampM,
            "spike_count": len(tRise),
            "f_carrier_GHz": round(fCar, 5),
            "env_dc_V": round(amFit["dc"], 5),
            "env_min_V": round(min(envPp), 5) if envPp else 0.0,
            "env_max_V": round(max(envPp), 5) if envPp else 0.0,
            "v_pk_dc_V": round(sum(vPk) / len(vPk), 5) if vPk else 0.0,
            "v_val_dc_V": round(sum(vVal) / len(vVal), 5) if vVal else 0.0,
            "am_amp_V": round(amFit["a1"], 5),
            "m_am_index": round(mAm, 5),
            "am_r2": round(amFit["r2_fund"], 5),
            "am_thd_db": round(amFit["thd_db"], 3),
            "am_nrmse_pct": round(amFit["nrmse_pct"], 3),
            "parasitic_fm_GHz": round(fmFit["a1"], 5),
            "parasitic_fm_pct": round(parFmPct, 4),
            "fm_r2": round(fmFit["r2_fund"], 5),
            "spec_carrier_V": round(sCar, 5),
            "spec_lsb_V": round(sLsb, 5),
            "spec_usb_V": round(sUsb, 5),
            "sideband_ratio_dBc": round(sbDbc, 3),
            "e_win_fJ": round(eFj, 4),
            "p_avg_uW": round(pUw, 4),
            "cap_hold_V": round(sum(sig["cap0"]) / len(sig["cap0"]), 5),
        })
        if wfDir and fo == 0 and abs(ampM - 0.15) < 1e-3:
            tw, vw = resampleUniform(tAll, vAll, 4.0e-9, 7.0e-9, 2.0e-12)
            _, mw = resampleUniform(tAll, sig["vbias_net"], 4.0e-9, 7.0e-9, 2.0e-12)
            aTag = f"{ampM:.2f}".replace(".", "p")
            saveTraceCsv(
                os.path.join(wfDir, f"wf_C1b_vbias_v0p90_fm1G_a{aTag}.csv"),
                {"time_s": tw, "vout_V": vw, "vmod_V": mw},
            )
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runOutcapPrcMatchedShard(args):
    cFf, vdd, wDram, widthPs, dv, period0, tEdge0, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    f0Ghz = 1.0 / (period0 * 1e9)
    tag = (
        f"prc_outcap{cFf:.1f}f_wp{widthPs:.0f}_dv{dv:+.2f}"
        .replace(".", "p")
        .replace("+", "pos")
        .replace("-", "neg")
    )
    shardDir = os.path.join(workRoot, tag)
    numPhi = 32
    phiVals = [k / float(numPhi) for k in range(numPhi)]
    phiStr = " ".join(f"{p:.6f}" for p in phiVals)

    lines = [
        f"// Matched-dummy out_cap PRC | C={cFf}fF dv={dv}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters w_val={wDram:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        f"parameters t_edge0={tEdge0:.9e}",
        f"parameters T0_val={period0:.9e}",
        "parameters phi_frac=0.0",
        "parameters t_kick=t_edge0+phi_frac*T0_val",
        f"parameters w_pulse={widthPs:.3f}p",
        f"parameters dv_val={dv:.4f}",
        subcktDef,
        "V_VDD_R  (vdd_r 0)  vsource dc=vdd_val type=dc",
        "V_BIAS   (vbias 0)  vsource dc=vbias_nom type=dc",
        "V_WL     (wl 0)     vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL     (bl 0)     vsource dc=w_val type=dc",
        "V_STIM_R (stim_r 0) vsource type=pulse val0=0 val1=vdd_val delay=2.5n rise=10p fall=10p width=20n period=100n",
        # Matched capacitance on reference and test removes static loading phase offset
        f"C_DUMMY  (0     vout_ref)  capacitor c={cFf:.3f}f",
        "V_KICK   (vkick 0)         vsource type=pulse val0=0 val1=dv_val delay=t_kick rise=2p fall=2p width=w_pulse period=100n",
        f"C_INJ    (vkick vout_test) capacitor c={cFf:.3f}f",
        "X_REF  (vdd_r 0 stim_r bl wl vbias vout_ref  cap_r vgnd_r n1_r) larsh_cell",
        "X_TEST (vdd_r 0 stim_r bl wl vbias vout_test cap_t vgnd_t n1_t) larsh_cell",
        "ic vout_ref=0 cap_r=0 vgnd_r=0 n1_r=0 X_REF.net2=0 X_REF.net9=0 X_REF.net10=0 X_REF.net15=0 \\",
        "   vout_test=0 cap_t=0 vgnd_t=0 n1_t=0 X_TEST.net2=0 X_TEST.net9=0 X_TEST.net10=0 X_TEST.net15=0",
        "save vout_ref vout_test",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_phi sweep param=phi_frac values=[{phiStr}] {{",
        "    tran tran stop=8.0n skipdc=yes maxstep=1p outputstart=5.5n strobeperiod=1p annotate=no maxiters=5",
        "}",
    ]
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        phiFrac = phiVals[idx]
        tU, vr = resampleUniform(sig["time"], sig["vout_ref"], 5.8e-9, 7.8e-9, 1.0e-12)
        _, vt = resampleUniform(sig["time"], sig["vout_test"], 5.8e-9, 7.8e-9, 1.0e-12)
        er, _, _, _, _, _ = extractCycles(tU, vr, minSwing=0.04)
        et, _, _, _, _, _ = extractCycles(tU, vt, minSwing=0.04)
        zSum, cnt = 0.0j, 0
        if len(er) >= 5 and len(et) >= 5:
            tLoc = (er[-1] - er[0]) / (len(er) - 1)
            j = 0
            for tr in er:
                while j < len(et) - 1 and abs(et[j + 1] - tr) < abs(et[j] - tr):
                    j += 1
                dphi = wrapPi(-2.0 * math.pi * ((et[j] - tr) / tLoc))
                zSum += cmath.exp(1j * dphi)
                cnt += 1
            dphiMean = cmath.phase(zSum / cnt)
            dtPs = -dphiMean / (2.0 * math.pi) * tLoc * 1e12
        else:
            dphiMean, dtPs = 0.0, 0.0
        rows.append({
            "sample_id": f"{tag}_p{idx:02d}",
            "vdd_V": vdd,
            "w_dram_V": wDram,
            "port": f"out_cap_{cFf:.1f}fF",
            "width_ps": widthPs,
            "dv_V": dv,
            "phi_frac": round(phiFrac, 6),
            "t0_period_ps": round(period0 * 1e12, 4),
            "f0_GHz": round(f0Ghz, 4),
            "delta_t_ps": round(dtPs, 4),
            "delta_phi_rad": round(dphiMean, 5),
            "delta_phi_deg": round(math.degrees(dphiMean), 3),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runHiresLockPmShard(args):
    lockMode, injPort, vdd, vStimDc, wNom, ampInj, f0Free, sweepVals, workRoot = args
    vbiasNom = round((0.50 / 0.90) * vdd, 4)
    tag = f"hr_{lockMode}_{injPort}_s{vStimDc:.2f}_a{ampInj:.3f}".replace(".", "p")
    shardDir = os.path.join(workRoot, tag)
    isPm = lockMode == "pm_w_sweep"
    valsStr = " ".join(f"{v:.5f}" for v in sweepVals)

    lines = [
        f"// High-res {lockMode} | {tag}",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        f"parameters vdd_val={vdd:.4f}",
        f"parameters vbias_nom={vbiasNom:.4f}",
        f"parameters vstim_dc={vStimDc:.4f}",
        f"parameters vwl_val={vWl:.4f}",
        f"parameters amp_inj={ampInj:.4f}",
        f"parameters f0_free={f0Free:.6f}G",
    ]
    if isPm:
        lines.extend([
            f"parameters w_val={sweepVals[0]:.4f}",
            f"parameters f_inj={f0Free:.6f}G",
        ])
    else:
        lines.extend([
            f"parameters w_val={wNom:.4f}",
            f"parameters f_ratio={sweepVals[0]:.5f}",
            "parameters f_inj=f0_free*f_ratio",
        ])
    lines.extend([
        subcktDef,
        "V_BIAS (vbias 0) vsource dc=vbias_nom type=dc",
        "V_WL   (wl 0)    vsource type=pulse val0=0 val1=vwl_val delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL   (bl 0)    vsource dc=w_val type=dc",
    ])
    if injPort == "vdd":
        lines.extend([
            "V_VDD_DC (vdd_mid 0)        vsource dc=vdd_val type=dc",
            "V_VDD_A  (vdd_rail vdd_mid) vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.0n",
            "V_STIM   (stim_net 0)       vsource type=pulse val0=0 val1=vstim_dc delay=2.5n rise=10p fall=10p width=20n period=100n",
            "X0 (vdd_rail 0 stim_net bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        ])
    else:
        lines.extend([
            "V_VDD_DC (vdd_rail 0)        vsource dc=vdd_val type=dc",
            "V_STIM_D (stim_mid 0)        vsource type=pulse val0=0 val1=vstim_dc delay=2.5n rise=10p fall=10p width=20n period=100n",
            "V_STIM_A (stim_net stim_mid) vsource type=sine sinedc=0 ampl=amp_inj freq=f_inj delay=3.0n",
            "X0 (vdd_rail 0 stim_net bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        ])
    lines.extend([
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout vdd_rail V_VDD_DC:p",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_main sweep param={'w_val' if isPm else 'f_ratio'} values=[{valsStr}] {{",
        "    tran tran stop=12n skipdc=yes maxstep=1.5p outputstart=4.5n strobeperiod=1.5p annotate=no maxiters=5",
        "}",
    ])
    rawPath, _ = runSpectreJob(shardDir, "\n".join(lines))
    rows = []
    for idx, sig in enumerate(iterNutasciiBlocks(rawPath)):
        val = sweepVals[idx]
        wCur = val if isPm else wNom
        fRatio = 1.0 if isPm else val
        fInjGhz = f0Free * fRatio
        tAll = sig["time"]
        _, pUw = computePowerMetrics(tAll, sig["vdd_rail"], sig["V_VDD_DC:p"], 5.0e-9, 12.0e-9)
        tU, vU = resampleUniform(tAll, sig["vout"], 5.0e-9, 12.0e-9, 1.5e-12)
        tRise, _, _, _, envPp, (_, fInst) = extractCycles(tU, vU, minSwing=0.04)
        fOut = sum(fInst) / len(fInst) if fInst else 0.0
        lockErrPct = abs(fOut - fInjGhz) / max(fInjGhz, 1e-6) * 100.0
        if len(tRise) >= 10:
            z = sum(cmath.exp(1j * 2.0 * math.pi * (fInjGhz * 1e9) * (tr - 3.0e-9)) for tr in tRise) / len(tRise)
            plv, phiMean = abs(z), cmath.phase(z)
        else:
            plv, phiMean = 0.0, 0.0
        isLocked = 1 if (lockErrPct < 0.25 and plv >= 0.90) else 0
        rows.append({
            "sample_id": f"{tag}_i{idx:02d}",
            "lock_mode": lockMode,
            "inj_port": f"{injPort}_s{vStimDc:.2f}",
            "vdd_V": vdd,
            "w_dram_V": round(wCur, 4),
            "amp_inj_V": ampInj,
            "f0_free_GHz": round(f0Free, 4),
            "f_inj_GHz": round(fInjGhz, 4),
            "f_inj_ratio": round(fRatio, 5),
            "f_out_GHz": round(fOut, 4),
            "lock_err_pct": round(lockErrPct, 4),
            "is_locked": isLocked,
            "plv": round(plv, 5),
            "phase_mean_rad": round(phiMean, 5),
            "phase_mean_deg": round(math.degrees(phiMean), 3),
            "v_swing_V": round(sum(envPp) / len(envPp), 4) if envPp else 0.0,
            "p_avg_uW": round(pUw, 4),
        })
    shutil.rmtree(shardDir, ignore_errors=True)
    return rows


def runShilFlipAndCleanPm(f0Vdd90W70: float, workRoot: str, wfDir: str):
    """Map 2:1 SHIL flip width threshold and capture double-toggle BPSK and locked PM traces."""
    summary = {}
    widthsPs = [14.0, 16.0, 18.0, 20.0, 22.0, 25.0, 28.0, 32.0, 36.0, 40.0, 45.0, 50.0]
    wStr = " ".join(f"{w:.1f}p" for w in widthsPs)

    sdSw = os.path.join(workRoot, "shil_flip_sweep")
    scsSw = "\n".join([
        "// 2:1 SHIL Spin-Flip Width Threshold Sweep",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        "parameters w_flip=20p",
        subcktDef,
        "V_VDD_D (vdd_m 0)      vsource dc=0.90 type=dc",
        f"V_VDD_A (vdd_r vdd_m)  vsource type=sine sinedc=0 ampl=0.06 freq={2.0 * f0Vdd90W70:.6f}G delay=2.5n",
        "V_BIAS  (vbias 0)      vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)         vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL    (bl 0)         vsource dc=0.70 type=dc",
        "V_ST_D  (st_m 0)       vsource type=pulse val0=0 val1=0.90 delay=2.0n rise=10p fall=10p width=20n period=100n",
        "V_FLIP  (stim st_m)    vsource type=pulse val0=0 val1=-0.50 delay=6.0n rise=2p fall=2p width=w_flip period=100n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        f"sw_w sweep param=w_flip values=[{wStr}] {{",
        "    tran tran stop=10n skipdc=yes maxstep=1p outputstart=4.0n strobeperiod=1p annotate=no maxiters=5",
        "}",
    ])
    rawSw, _ = runSpectreJob(sdSw, scsSw)
    flipRows = []
    bestFlipW = 25.0
    foundFlip = False
    for idx, sig in enumerate(iterNutasciiBlocks(rawSw)):
        wp = widthsPs[idx]
        tu, vu = resampleUniform(sig["time"], sig["vout"], 4.2e-9, 9.8e-9, 1.0e-12)
        edges, _, _, _, _, _ = extractCycles(tu, vu, minSwing=0.04)
        ePre = [tr for tr in edges if 4.3e-9 <= tr <= 5.9e-9]
        ePost = [tr for tr in edges if 8.0e-9 <= tr <= 9.7e-9]
        if len(ePre) >= 8 and len(ePost) >= 8:
            zPre = sum(cmath.exp(1j * 2.0 * math.pi * (f0Vdd90W70 * 1e9) * (tr - 2.5e-9)) for tr in ePre) / len(ePre)
            zPost = sum(cmath.exp(1j * 2.0 * math.pi * (f0Vdd90W70 * 1e9) * (tr - 2.5e-9)) for tr in ePost) / len(ePost)
            dphi = abs(math.degrees(wrapPi(cmath.phase(zPost) - cmath.phase(zPre))))
            plvPost = abs(zPost)
        else:
            dphi, plvPost = 0.0, 0.0
        flipped = 1 if (plvPost >= 0.90 and abs(dphi - 180.0) <= 15.0) else 0
        flipRows.append({"width_ps": wp, "delta_phi_deg": round(dphi, 2), "plv_post": round(plvPost, 4), "flipped_pi": flipped})
        if flipped and not foundFlip:
            bestFlipW = wp
            foundFlip = True
    shutil.rmtree(sdSw, ignore_errors=True)
    summary["shil_flip_sweep"] = flipRows
    summary["selected_flip_width_ps"] = bestFlipW

    sdB = os.path.join(workRoot, "shil_double_toggle")
    wNs = bestFlipW * 1e-3
    t1a, t1b, t1c, t1d = 6.998, 7.0, 7.0 + wNs, 7.0 + wNs + 0.002
    t2a, t2b, t2c, t2d = 10.998, 11.0, 11.0 + wNs, 11.0 + wNs + 0.002
    scsB = "\n".join([
        f"// Clean 2:1 SHIL 0 -> 180 -> 0 deg Toggle (width={bestFlipW}ps)",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD_D (vdd_m 0)      vsource dc=0.90 type=dc",
        f"V_VDD_A (vdd_r vdd_m)  vsource type=sine sinedc=0 ampl=0.06 freq={2.0 * f0Vdd90W70:.6f}G delay=2.5n",
        "V_BIAS  (vbias 0)      vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)         vsource type=pulse val0=0 val1={vWl:.4f} delay=0.5n rise=10p fall=10p width=1.5n period=100n",
        "V_BL    (bl 0)         vsource dc=0.70 type=dc",
        "V_ST_D  (st_m 0)       vsource type=pulse val0=0 val1=0.90 delay=2.0n rise=10p fall=10p width=20n period=100n",
        f"V_FLIP  (stim st_m)    vsource type=pwl wave=[0 0 {t1a:.6f}n 0 {t1b:.6f}n -0.50 {t1c:.6f}n -0.50 {t1d:.6f}n 0 {t2a:.6f}n 0 {t2b:.6f}n -0.50 {t2c:.6f}n -0.50 {t2d:.6f}n 0 15n 0]",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout stim",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=15n skipdc=yes maxstep=1p outputstart=3.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawB, _ = runSpectreJob(sdB, scsB)
    for sig in iterNutasciiBlocks(rawB):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 3.5e-9, 15.0e-9, 1.0e-12)
        _, su = resampleUniform(sig["time"], sig["stim"], 3.5e-9, 15.0e-9, 1.0e-12)
        saveTraceCsv(
            os.path.join(wfDir, "wf_c3c_shil_bpsk_clean_toggle.csv"),
            {"time_s": tu, "vout_V": vu, "stim_V": su},
        )
    shutil.rmtree(sdB, ignore_errors=True)

    sdC = os.path.join(workRoot, "pm_1to1_clean")
    scsC = "\n".join([
        "// Clean Weight-Keyed Pure PM Strictly Inside 1:1 VDD Lock",
        "simulator lang=spectre",
        "global 0",
        "parameters temperature=27",
        pdkInclude,
        subcktDef,
        "V_VDD_D (vdd_m 0)      vsource dc=0.90 type=dc",
        f"V_VDD_A (vdd_r vdd_m)  vsource type=sine sinedc=0 ampl=0.10 freq={f0Vdd90W70:.6f}G delay=2.5n",
        "V_BIAS  (vbias 0)      vsource dc=0.50 type=dc",
        f"V_WL    (wl 0)         vsource dc={vWl:.4f} type=dc",
        "V_BL    (bl 0)         vsource type=pwl wave=[0 0.700 5.0n 0.700 5.02n 0.688 8.0n 0.688 8.02n 0.714 11.0n 0.714 11.02n 0.688 14n 0.688]",
        "V_STIM  (stim 0)       vsource type=pulse val0=0 val1=0.90 delay=2.0n rise=10p fall=10p width=20n period=100n",
        "X0 (vdd_r 0 stim bl wl vbias vout cap0 vgnd0 n1_0) larsh_cell",
        "ic vout=0 cap0=0 vgnd0=0 n1_0=0 X0.net2=0 X0.net9=0 X0.net10=0 X0.net15=0",
        "save vout cap0",
        'simulatorOptions options psfversion="1.4.0" reltol=1e-4 vabstol=1e-6 iabstol=1e-12 temp=27 tnom=27 gmin=1e-12',
        "tran tran stop=14n skipdc=yes maxstep=1p outputstart=3.5n strobeperiod=1p annotate=no maxiters=5",
    ])
    rawC, _ = runSpectreJob(sdC, scsC)
    for sig in iterNutasciiBlocks(rawC):
        tu, vu = resampleUniform(sig["time"], sig["vout"], 3.5e-9, 14.0e-9, 1.0e-12)
        _, cu = resampleUniform(sig["time"], sig["cap0"], 3.5e-9, 14.0e-9, 1.0e-12)
        saveTraceCsv(
            os.path.join(wfDir, "wf_c3c_pm_1to1_clean_locked.csv"),
            {"time_s": tu, "vout_V": vu, "cap_V": cu},
        )
    shutil.rmtree(sdC, ignore_errors=True)
    summary["f0_vdd90_w70_GHz"] = round(f0Vdd90W70, 4)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Wave 1 Supplemental Spectre Worker")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--outDir", "--out-dir", dest="outDir", type=str, default=os.path.join(os.getcwd(), "results"))
    parser.add_argument("--workRoot", "--work-root", dest="workRoot", type=str, default=os.path.join(os.getcwd(), "tmp_supp"))
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.outDir, exist_ok=True)
    wfDir = os.path.join(args.outDir, "waveforms")
    os.makedirs(wfDir, exist_ok=True)
    shutil.rmtree(args.workRoot, ignore_errors=True)
    os.makedirs(args.workRoot, exist_ok=True)

    print("Wave 1 supplement step 1: free-running references", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        fA = ex.submit(measureFreeRefCustomStim, 0.90, 0.70, 0.90, args.workRoot)
        fB = ex.submit(measureFreeRefCustomStim, 0.90, 0.70, 0.65, args.workRoot)
        t090, f090, te90 = fA.result()
        t065, f065, _ = fB.result()
    print(f"  Ref stim=0.90V -> f0={f090:.4f} GHz (T0={t090 * 1e12:.3f} ps)", flush=True)
    print(f"  Ref stim=0.65V -> f0={f065:.4f} GHz (T0={t065 * 1e12:.3f} ps)", flush=True)

    foTasks = [
        (fo, 0.90, 1.0, [0.05, 0.10, 0.15, 0.20, 0.25], args.workRoot, wfDir)
        for fo in (0, 1, 4)
    ]
    prcTasks = [
        (cFf, 0.90, 0.70, 5.0, dv, t090, te90, args.workRoot)
        for cFf in (0.5, 2.0)
        for dv in (-0.25, -0.10, +0.10, +0.25)
    ]
    ratiosHr = [round(0.94 + 0.004 * k, 5) for k in range(31)]
    wPmHr = [round(0.670 + 0.0025 * k, 4) for k in range(25)]

    lockTasks = []
    for a in (0.01, 0.02, 0.04, 0.06, 0.08, 0.10):
        lockTasks.append(("lock_1to1_hr", "vdd", 0.90, 0.90, 0.70, a, f090, ratiosHr, args.workRoot))
    for a in (0.02, 0.04, 0.06, 0.08, 0.10, 0.14):
        lockTasks.append(("lock_1to1_hr", "stim", 0.90, 0.65, 0.70, a, f065, ratiosHr, args.workRoot))
    for a in (0.04, 0.06, 0.08, 0.10):
        lockTasks.append(("pm_w_sweep", "vdd", 0.90, 0.90, 0.70, a, f090, wPmHr, args.workRoot))
    for a in (0.06, 0.10, 0.14):
        lockTasks.append(("pm_w_sweep", "stim", 0.90, 0.65, 0.70, a, f065, wPmHr, args.workRoot))

    numTotal = len(foTasks) + len(prcTasks) + len(lockTasks) + 1
    print(f"Running {numTotal} supplemental shards across {args.workers} workers", flush=True)

    foRows, prcRows, lockRows = [], [], []
    shilMeta = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for tk in foTasks:
            futs[ex.submit(runC1bFanoutShard, tk)] = "fo"
        for tk in prcTasks:
            futs[ex.submit(runOutcapPrcMatchedShard, tk)] = "prc"
        for tk in lockTasks:
            futs[ex.submit(runHiresLockPmShard, tk)] = "lock"
        futs[ex.submit(runShilFlipAndCleanPm, f090, args.workRoot, wfDir)] = "shil"

        done = 0
        for fut in as_completed(futs):
            kind = futs[fut]
            res = fut.result()
            if kind == "fo":
                foRows.extend(res)
            elif kind == "prc":
                prcRows.extend(res)
            elif kind == "lock":
                lockRows.extend(res)
            else:
                shilMeta = res
            done += 1
            if done % 8 == 0 or done == numTotal:
                print(f"  [SUPP] {done}/{numTotal} shards done | {time.time() - t0:.1f}s", flush=True)

    foRows.sort(key=lambda r: (r["mech"], r["amp_m_V"]))
    prcRows.sort(key=lambda r: (r["port"], r["dv_V"], r["phi_frac"]))
    lockRows.sort(key=lambda r: (r["lock_mode"], r["inj_port"], r["amp_inj_V"], r["f_inj_ratio"], r["w_dram_V"]))

    writeCsv(os.path.join(args.outDir, "c1b_fanout_am.csv"), c1Fields, foRows)
    writeCsv(os.path.join(args.outDir, "c3a_outcap_prc_matched.csv"), c3PrcFields, prcRows)
    writeCsv(os.path.join(args.outDir, "c3b_hires_1to1_and_pm.csv"), c3LockFields, lockRows)
    with open(os.path.join(args.outDir, "c3_supp_meta.json"), "w", encoding="utf-8") as jf:
        json.dump(shilMeta, jf, indent=2)

    shutil.rmtree(args.workRoot, ignore_errors=True)
    print(f"Wave 1 supplement done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
