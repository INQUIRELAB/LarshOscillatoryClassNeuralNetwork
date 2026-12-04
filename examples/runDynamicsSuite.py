#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Driving-force, bifurcation, Floquet/iPRC, and Spectre-vs-ODE parity driver.

Loads external 16 nm FinFET Spectre reference CSV datasets, runs matching
8-node continuous ODE dynamical analyses (equilibria, Hungarian continuation,
2D Hopf maps, Monodromy/Floquet, adjoint iPRC, VTC nullclines, and branch
currents), writes summary metrics JSON, and renders 8 publication figures.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from larshNeuron.core import dynamics as dyn
from larshNeuron.core.circuit import Circuit, dc
from larshNeuron.plotting import dynamicsPlots as dplt


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 8-node ODE dynamical analysis and Spectre parity plotting."
    )
    parser.add_argument(
        "--dataRoot",
        type=str,
        required=True,
        help="Root directory containing cat3_driving_force/ and cat4_bifurcation_stability/ CSVs.",
    )
    parser.add_argument(
        "--full3dCsv",
        type=str,
        required=True,
        help="Path to full 3D 10 mV characterization summary CSV.",
    )
    parser.add_argument(
        "--full3d90Slice",
        type=str,
        required=True,
        help="Path to VDD=0.90 V characterization slice CSV.",
    )
    parser.add_argument(
        "--plotDir",
        type=str,
        default=None,
        help="Output figure directory (defaults to <dataRoot>/plots).",
    )
    parser.add_argument(
        "--recomputeOde",
        action="store_true",
        help="Recompute ODE dynamical grids even if cache exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    t0 = time.time()
    dataRoot = Path(args.dataRoot)
    cat3Dir = dataRoot / "cat3_driving_force"
    cat4Dir = dataRoot / "cat4_bifurcation_stability"
    plotDir = Path(args.plotDir) if args.plotDir else (dataRoot / "plots")
    os.makedirs(plotDir, exist_ok=True)

    print("[1/6] Loading Spectre Category 3 and Category 4 CSV datasets...")
    dfCat3Sum = pd.read_csv(cat3Dir / "d2_cat3_summary.csv")
    dfNom = pd.read_csv(cat3Dir / "cat3_v90_s0p90_w0p90_vb0p50.csv")
    dfFm = pd.read_csv(cat3Dir / "cat3_v90_s0p65_w0p65_vb0p50.csv")
    dfKnee = pd.read_csv(cat3Dir / "cat3_v90_s0p42_w0p90_vb0p50.csv")
    dfEdge = pd.read_csv(cat3Dir / "cat3_v60_s0p60_w0p60_vb0p333.csv")
    dfVb40 = pd.read_csv(cat3Dir / "cat3_v90_s0p90_w0p90_vb0p40.csv")
    dfVb60 = pd.read_csv(cat3Dir / "cat3_v90_s0p90_w0p90_vb0p60.csv")
    dfStartup = pd.read_csv(cat3Dir / "cat3_v90_s0p90_w0p90_startup.csv")

    dfD1a90 = pd.read_csv(cat4Dir / "d1a_2d_vstim_vdram_vdd0p90.csv")
    dfD1a15 = pd.read_csv(cat4Dir / "d1a_2d_vstim_vdram_vdd0p15.csv")
    dfD1b = pd.read_csv(cat4Dir / "d1b_2d_vstim_vdd.csv")
    dfHopf = pd.read_csv(cat4Dir / "d1c_hopf_vdd_scaling_hysteresis.csv")
    dfNomStep = pd.read_csv(cat4Dir / "d1c_nominal_step_hysteresis.csv")
    dfRamp = pd.read_csv(cat4Dir / "d1c_bidirectional_ramp_vdd0p90.csv")
    dfFlqSum = pd.read_csv(cat4Dir / "d1d_floquet_contraction_summary.csv")
    dfVtc = pd.read_csv(cat4Dir / "d1e_vtc_nullclines_potential.csv")
    dfFull3d90 = pd.read_csv(args.full3d90Slice)
    dfFull3dAll = pd.read_csv(
        args.full3dCsv,
        usecols=["vdd_V", "v_stim_V", "v_dram_bl_V", "v_out_swing_V", "freq_isi_GHz", "eps_fJ"],
    )

    flqTraces = {
        lbl: pd.read_csv(cat4Dir / f"d1d_floquet_trace_{lbl}.csv")
        for lbl in dfFlqSum["label"].values
    }

    cachePkl = dataRoot / "odeDynamicalCache.pkl"
    if cachePkl.is_file() and not args.recomputeOde:
        print(f"[2/6] Loading cached ODE dynamical grids ({time.time() - t0:.1f}s)...")
        with open(cachePkl, "rb") as handle:
            cached = pickle.load(handle)
        odeVddCont = cached["odeVddCont"]
        ode1dStim = cached["ode1dStim"]
        odeGrid15 = cached["odeGrid15"]
        odeGrid90 = cached["odeGrid90"]
        odeVddGrid = cached["odeVddGrid"]
        odeNomTraces = cached["odeNomTraces"]
        odeNomCurrents = cached["odeNomCurrents"]
        odeFlqResults = cached["odeFlqResults"]
        odeVtc90 = cached["odeVtc90"]
    else:
        print(f"[2/6] Running 8-node continuous ODE dynamical analyses ({time.time() - t0:.1f}s)...")
        odeVddCont = dyn.continue1dEquilibria(
            "vdd", np.linspace(0.04, 0.16, 49), coupledVddInputs=True
        )
        spStimVals = np.sort(dfD1a90["v_stim_V"].unique())
        ode1dStim = dyn.continue1dEquilibria(
            "vStim", spStimVals, vDram=0.90, vdd=0.90, vbias=0.50
        )
        odeGrid15 = dyn.scan2dStabilityGrid(
            np.linspace(0.0, 0.15, 25), np.linspace(0.0, 0.15, 25), mode="vstimVdram", vdd=0.15
        )
        odeGrid90 = dyn.scan2dStabilityGrid(
            np.linspace(0.0, 0.90, 31), np.linspace(0.0, 0.90, 31),
            mode="vstimVdram", vdd=0.90, vbias=0.50,
        )
        vddOdeY = np.concatenate([np.linspace(0.04, 0.22, 25), np.linspace(0.25, 0.90, 14)])
        odeVddGrid = dyn.scan2dStabilityGrid(
            np.linspace(0.0, 0.90, 25), vddOdeY, mode="vstimVdd"
        )

        ckt = Circuit(process="16nmFINFET", vdd=0.90, vbias=0.50, dynamicDram=False, quiescentIc=False)
        ckt.addStimulus("in", dc(0.90))
        ckt.addNeuron("N0", inp="in", out="out", vDram=0.90, ic=[0.8, 0.1, 0.5, 0.1, 0.05, 0.0, 0.0, 0.90])
        resOde90 = ckt.simulate(tStop=0.6e-9, dt=0.05e-12, method="trbdf2", backend="numba")
        odeNomTraces = resOde90.neuronTraces("N0")
        odeNomCurrents = dyn.extractOdeBranchCurrents(resOde90, "N0", vbias=0.50)

        odeFlqResults: Dict[str, Any] = {}
        for lbl, vddK, vsK, vdK in [
            ("v90_s0p35_w0p90", 0.90, 0.35, 0.90),
            ("v90_s0p42_w0p90", 0.90, 0.42, 0.90),
            ("v90_s0p55_w0p90", 0.90, 0.55, 0.90),
            ("v90_s0p65_w0p65", 0.90, 0.65, 0.65),
            ("v90_s0p90_w0p90", 0.90, 0.90, 0.90),
            ("v60_s0p60_w0p60", 0.60, 0.60, 0.60),
        ]:
            vbK = 0.50 if abs(vddK - 0.90) < 1e-3 else vddK * 5.0 / 9.0
            settle = 2.5 if vsK <= 0.36 else 1.5
            odeFlqResults[lbl] = dyn.computeLimitCycleFloquetAndIprc(
                vsK, vdK, vdd=vddK, vbias=vbK, settleNs=settle
            )

        odeVtc90 = dyn.computeOdeVtcAndPotential(0.90, 0.90, vdd=0.90)
        with open(cachePkl, "wb") as handle:
            pickle.dump(
                {
                    "odeVddCont": odeVddCont,
                    "ode1dStim": ode1dStim,
                    "odeGrid15": odeGrid15,
                    "odeGrid90": odeGrid90,
                    "odeVddGrid": odeVddGrid,
                    "odeNomTraces": odeNomTraces,
                    "odeNomCurrents": odeNomCurrents,
                    "odeFlqResults": odeFlqResults,
                    "odeVtc90": odeVtc90,
                },
                handle,
            )

    print(f"[3/6] Computing quantitative dynamical and parity metrics ({time.time() - t0:.1f}s)...")
    pivH = dfHopf.pivot(index="vdd_V", columns="ic_mode", values=["ring_pp_V", "f_ring_Hz"]).sort_index()
    vHArr = pivH.index.values
    ppQ = pivH[("ring_pp_V", "quiet")].values
    ppP = pivH[("ring_pp_V", "perturbed")].values
    fqArr = pivH[("f_ring_Hz", "quiet")].values

    subB90 = dfD1b[np.isclose(dfD1b["v_stim_V"], 0.90)].sort_values("vdd_V")
    idxCross = int(np.where(subB90["alpha_dom_Hz"].values > 0)[0][0])
    v1c, v2c = subB90["vdd_V"].values[idxCross - 1], subB90["vdd_V"].values[idxCross]
    a1c, a2c = subB90["alpha_dom_Hz"].values[idxCross - 1], subB90["alpha_dom_Hz"].values[idxCross]
    vddHopfSpV90 = float(v1c + (0.0 - a1c) / (a2c - a1c) * (v2c - v1c))

    mHopfFit = (vHArr >= 0.086) & (vHArr <= 0.115)
    bestR2, bestVh, bestBeta = -1.0, 0.0825, 0.5
    for vhTry in np.linspace(0.0805, 0.0835, 61):
        lx = np.log(vHArr[mHopfFit] - vhTry)
        ly = np.log(ppQ[mHopfFit])
        bFit, aFit = np.polyfit(lx, ly, 1)
        pred = aFit + bFit * lx
        r2Val = 1.0 - float(np.sum((ly - pred) ** 2) / np.sum((ly - np.mean(ly)) ** 2))
        if r2Val > bestR2:
            bestR2, bestVh, bestBeta = r2Val, float(vhTry), float(bFit)

    vh05 = 0.0825
    c05 = float(np.mean(ppQ[mHopfFit] / np.sqrt(vHArr[mHopfFit] - vh05)))
    pred05 = c05 * np.sqrt(vHArr[mHopfFit] - vh05)
    r2Sqrt = 1.0 - float(
        np.sum((ppQ[mHopfFit] - pred05) ** 2) / np.sum((ppQ[mHopfFit] - np.mean(ppQ[mHopfFit])) ** 2)
    )
    hystHopfMv = float(np.max(np.abs(ppQ[vHArr >= 0.086] - ppP[vHArr >= 0.086])) * 1e3)

    nomHyst: Dict[str, Dict[str, float]] = {}
    for tag in ("vdd0p90_w0p90", "vdd0p90_w0p50", "vdd0p60_w0p60"):
        s = dfNomStep[dfNomStep["tag"] == tag].pivot(
            index="v_stim_V", columns="ic_mode", values=["f_ring_GHz", "out_pp_V", "ring_pp_V"]
        )
        sAct = s[s.index >= 0.22]
        nomHyst[tag] = {
            "maxOutPpDiffMv": float((s[("out_pp_V", "quiet")] - s[("out_pp_V", "from_high")]).abs().max() * 1e3),
            "maxRingPpDiffMv": float((sAct[("ring_pp_V", "quiet")] - sAct[("ring_pp_V", "from_high")]).abs().max() * 1e3),
            "maxFreqDiffGhzActive": float((sAct[("f_ring_GHz", "quiet")] - sAct[("f_ring_GHz", "from_high")]).abs().max()),
        }

    sp90 = dfD1a90[np.isclose(dfD1a90["v_dram_V"], 0.90)].sort_values("v_stim_V")
    eqErrN1Mv = np.abs(ode1dStim["yEq"][:, 0] - sp90["net1_eq_V"].values) * 1e3
    eqErrN8Mv = np.abs(ode1dStim["yEq"][:, 3] - sp90["net8_eq_V"].values) * 1e3
    mActP = sp90["v_stim_V"].values >= 0.35
    alphaRelErrPct = (
        np.abs(ode1dStim["alphaDomHz"][mActP] - sp90["alpha_dom_Hz"].values[mActP])
        / sp90["alpha_dom_Hz"].values[mActP]
        * 100.0
    )

    vtcGains: Dict[str, Dict[str, float]] = {}
    for key in dfVtc["label"].unique():
        sub = dfVtc[dfVtc["label"] == key]
        idxEq = int(np.argmin(np.abs(sub["vout_vtc_V"].values - sub["vin_V"].values)))
        vtcGains[key] = {
            "vEqV": float(sub["vin_V"].values[idxEq]),
            "avAtEq": float(abs(sub["av_slope"].values[idxEq])),
            "avMax": float(np.max(np.abs(sub["av_slope"].values))),
        }

    lmNom = dyn.extractPhysicalCycleLandmarks(
        dfNom["time"].values, dfNom["net1"].values, dfNom["net2"].values,
        dfNom["net9"].values, dfNom["net26"].values,
        -dfNom["M0:d"].values, dfNom["M1:d"].values,
        -dfNom["M6:d"].values, dfNom["M7:d"].values,
    )
    fsNom = dyn.computeFrenetSerretGeometry(
        dfNom["time"].values, dfNom["net1"].values, dfNom["net2"].values, dfNom["net9"].values,
        sgWindow=21, sgPoly=4, crossFloorFrac=0.08,
    )
    i0, i1 = lmNom["slice"]
    kapCyc = fsNom["curvature"][i0:i1 + 1]
    tauCyc = fsNom["torsion"][i0:i1 + 1]
    clkNom = dyn.computeClarke3Phase(
        dfNom["net1"].values[i0:i1 + 1],
        dfNom["net2"].values[i0:i1 + 1],
        dfNom["net9"].values[i0:i1 + 1],
    )

    hopfPts = odeVddCont["hopfPoints"]
    metrics = {
        "hopfBifurcation": {
            "spectrePzVddHAtVstim0p90V": vddHopfSpV90,
            "spectreTranCoupledVddHBestFitV": bestVh,
            "spectreTranAmplitudeExponentBeta": bestBeta,
            "spectreTranBetaFitR2": bestR2,
            "spectreTranCanonicalSqrtR2": r2Sqrt,
            "spectreHopfOnsetFreqMhz": float(fqArr[np.argmin(np.abs(vHArr - 0.083))] * 1e-6),
            "spectreHopfHysteresisMaxMv": hystHopfMv,
            "odeCoupledVddHV": float(hopfPts[0, 0]) if len(hopfPts) else None,
            "odeCoupledFHMhz": float(hopfPts[0, 1] * 1e-6) if len(hopfPts) else None,
            "d1aVdd0p15StablePts": int((dfD1a15["alpha_dom_Hz"] <= 0).sum()),
            "d1aVdd0p15UnstablePts": int((dfD1a15["alpha_dom_Hz"] > 0).sum()),
            "d1bStablePts": int((dfD1b["alpha_dom_Hz"] <= 0).sum()),
            "d1bUnstablePts": int((dfD1b["alpha_dom_Hz"] > 0).sum()),
        },
        "nominalHysteresis": nomHyst,
        "vtcBarkhausenGains": vtcGains,
        "spectreVsOdeParity": {
            "eqNet1MedianErrMv": float(np.median(eqErrN1Mv)),
            "eqNet1MaxErrMv": float(np.max(eqErrN1Mv)),
            "eqNet8MedianErrMv": float(np.median(eqErrN8Mv)),
            "eqNet8MaxErrMv": float(np.max(eqErrN8Mv)),
            "alphaDomActiveMedianErrPct": float(np.median(alphaRelErrPct)),
            "alphaDom0p90VSpectreGhz": float(sp90["alpha_dom_Hz"].values[-1] * 1e-9),
            "alphaDom0p90VOdeGhz": float(ode1dStim["alphaDomHz"][-1] * 1e-9),
        },
        "floquetAndIprc": {
            "spectreSummary": dfFlqSum.to_dict(orient="records"),
            "odeSummary": {
                k: {
                    "freqGhz": float(v["freqGhz"]),
                    "tPs": float(v["tPeriodS"] * 1e12),
                    "closureErrV": float(v["closureErrV"]),
                    "muTrivial": float(v["muTrivial"]),
                    "muTransverseMax": float(v["muTransverseMax"]),
                    "tauPerpPs": float(v["tauPerpPs"]),
                    "tauPerpOverT": float(v["tauPerpPs"] / (v["tPeriodS"] * 1e12)),
                    "iprcStimMin": float(np.min(v["prcVstimDegPerVPs"])),
                    "iprcStimMax": float(np.max(v["prcVstimDegPerVPs"])),
                    "iprcVddMin": float(np.min(v["prcVddDegPerVPs"])),
                    "iprcVddMax": float(np.max(v["prcVddDegPerVPs"])),
                    "iprcVoutMin": float(np.min(v["prcVoutDegPerV"])),
                    "iprcVoutMax": float(np.max(v["prcVoutDegPerV"])),
                }
                for k, v in odeFlqResults.items()
            },
        },
        "cat3DrivingForceAndGeometry": {
            "summaryRows": dfCat3Sum.to_dict(orient="records"),
            "nomTPs": lmNom["tCyclePs"],
            "nomClarkeRMeanV": float(np.mean(clkNom["rClarke"])),
            "nomClarkeRCvPct": float(np.std(clkNom["rClarke"]) / np.mean(clkNom["rClarke"]) * 100.0),
            "nomClarkeU0PpMv": float((np.max(clkNom["u0"]) - np.min(clkNom["u0"])) * 1e3),
            "nomFrenetKappaMaxPerV": float(np.max(kapCyc)),
            "nomFrenetKappaMedianPerV": float(np.median(kapCyc)),
            "nomFrenetTauAbsP90PerV": float(np.nanpercentile(np.abs(tauCyc), 90)),
            "nomLandmarks": lmNom["landmarks"],
        },
    }
    metricsPath = dataRoot / "cat3Cat4AllMetrics.json"
    with open(metricsPath, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"[4/6] Saved metrics JSON -> {metricsPath}")

    print("[5/6] Rendering 8 publication figures (600 DPI PNG + vector PDF)...")
    dplt.plotCat3DrivingCurrents(
        dfNom, dfVb40, dfNom, dfVb60, dfCat3Sum,
        saveBase=str(plotDir / "fig_cat3_01_driving_currents"),
    )
    dplt.plotCat3PhasePortraits(
        dfNom, dfFm, dfKnee, dfEdge, odeNomTraces,
        saveBase=str(plotDir / "fig_cat3_02_phase_portraits"),
    )
    dplt.plotCat3ClarkeAndCylindrical(
        dfNom, dfStartup,
        saveBase=str(plotDir / "fig_cat3_03_clarke_and_cylindrical_3d"),
    )
    dplt.plotCat4_1dContinuationAndExcitability(
        dfD1b, dfHopf, dfNomStep, dfRamp, odeVddCont,
        saveBase=str(plotDir / "fig_cat4_01_1d_continuation_and_excitability"),
    )
    dplt.plotCat4_2dVstimVdram(
        dfD1a15, dfD1a90, dfFull3d90, odeGrid90, odeGrid15,
        saveBase=str(plotDir / "fig_cat4_02_2d_bifurcation_vstim_vdram"),
    )
    dplt.plotCat4_2dVstimVdd(
        dfD1b, dfFull3dAll, odeVddGrid,
        saveBase=str(plotDir / "fig_cat4_03_2d_bifurcation_vstim_vdd"),
    )
    dplt.plotCat4FloquetIprcNullclines(
        dfFlqSum, flqTraces, odeFlqResults, dfVtc,
        saveBase=str(plotDir / "fig_cat4_04_floquet_iprc_and_nullclines"),
    )
    dplt.plotCat4SpectreVsOdeParity(
        dfD1a90, ode1dStim, dfVtc[dfVtc["label"] == "vdd0p90_s0p90"], odeVtc90,
        dfNom, odeNomTraces, odeNomCurrents, dfFlqSum, odeFlqResults,
        saveBase=str(plotDir / "fig_cat4_05_spectre_vs_ode_dynamical_parity"),
    )
    print(f"[6/6] Completed 8 figures in {time.time() - t0:.1f}s -> {plotDir}")


if __name__ == "__main__":
    main()
