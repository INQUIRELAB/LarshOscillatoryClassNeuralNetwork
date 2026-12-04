#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Render the three FitzHugh-Nagumo-style bifurcation and robustness atlas figures.

Reads external 16 nm FinFET Spectre CSV datasets specified via CLI arguments and
saves 600 DPI PNG plus vector PDF outputs for global bifurcation, 2D nullclines
and waveform morphing, and PVT / Monte Carlo / load / noise robustness.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from larshNeuron.plotting.fhnStylePlots import (
    plotFhnAtlas01GlobalBifurcation,
    plotFhnAtlas02Nullclines2dAndWaveformMorph,
    plotFhnAtlas03ReviewerRobustness,
)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the three FHN-style bifurcation and robustness atlas figures."
    )
    parser.add_argument(
        "--dataRoot",
        type=str,
        required=True,
        help="Root directory containing cat3_driving_force/, cat4_bifurcation_stability/, cat4_fhn_atlas/, and cat4_reviewer_audit/.",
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
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    t0 = time.time()
    dataRoot = Path(args.dataRoot)
    cat3Dir = dataRoot / "cat3_driving_force"
    cat4Dir = dataRoot / "cat4_bifurcation_stability"
    fhnDir = dataRoot / "cat4_fhn_atlas"
    audDir = dataRoot / "cat4_reviewer_audit"
    plotDir = Path(args.plotDir) if args.plotDir else (dataRoot / "plots")
    os.makedirs(plotDir, exist_ok=True)

    print("[1/4] Loading 16 nm FinFET Spectre reference datasets...")
    dfS1 = pd.read_csv(fhnDir / "s1_subhopf_damped_resonator_trace.csv")
    dfS1b = pd.read_csv(fhnDir / "s1b_nearhopf_sinusoidal_trace.csv")
    dfS2 = pd.read_csv(fhnDir / "s2_c1_vdd_continuation_extrema.csv")
    dfS2b = pd.read_csv(fhnDir / "s2b_c2_vstim_vdd0p90_extrema.csv")
    dfS3 = pd.read_csv(fhnDir / "s3_c3_vstim_at_vdd0p15_extrema.csv")
    dfS4 = pd.read_csv(fhnDir / "s4_low_vdd_em6_grid.csv")

    dfA1 = pd.read_csv(audDir / "a1_unified_em6_gapfill.csv")
    dfA2Pss = pd.read_csv(audDir / "a2_pss_exact_extrema_and_vbias.csv")
    dfPpv = pd.read_csv(audDir / "a2_pss_ppv_nominal.csv")
    dfPvt = pd.read_csv(audDir / "a3_pvt_corners.csv")
    dfMc100 = pd.read_csv(audDir / "a3_mc100_hopf_em6.csv")
    dfLoad = pd.read_csv(audDir / "a4_load_and_pex_proxy.csv")
    dfN78 = pd.read_csv(audDir / "a5_tran_noise_subhopf_78mV.csv")
    dfN95 = pd.read_csv(audDir / "a5_tran_noise_nearhopf_95mV.csv")
    dfNsum = pd.read_csv(audDir / "a5_tran_noise_summary.csv")

    dfDark = pd.read_csv(cat3Dir / "cat3_v90_s0p34_w0p90_vb0p50.csv")
    dfNom = pd.read_csv(cat3Dir / "cat3_v90_s0p90_w0p90_vb0p50.csv")
    dfD1b = pd.read_csv(cat4Dir / "d1b_2d_vstim_vdd.csv")
    dfD1a15 = pd.read_csv(cat4Dir / "d1a_2d_vstim_vdram_vdd0p15.csv")
    dfD1c = pd.read_csv(cat4Dir / "d1c_nominal_step_hysteresis.csv")
    dfVtc = pd.read_csv(cat4Dir / "d1e_vtc_nullclines_potential.csv")

    dfF3d90 = pd.read_csv(args.full3d90Slice)
    dfF3d = pd.read_csv(
        args.full3dCsv,
        usecols=["vdd_V", "v_stim_V", "v_dram_bl_V", "v_out_swing_V", "freq_isi_GHz"],
    )
    dfF3dDiag = dfF3d[np.isclose(dfF3d["v_dram_bl_V"], dfF3d["vdd_V"], atol=1e-4)].copy()

    print(f"[2/4] Rendering Atlas 1 (global bifurcation)... ({time.time() - t0:.1f}s)")
    p1Png, _ = plotFhnAtlas01GlobalBifurcation(
        dfS1Damped=dfS1,
        dfDarkTrace=dfDark,
        dfNomTrace=dfNom,
        dfD1b=dfD1b,
        dfS2C1=dfS2,
        dfS2bC2=dfS2b,
        dfS3C3=dfS3,
        dfS4Grid=dfS4,
        dfD1c=dfD1c,
        dfFull3dDiag=dfF3dDiag,
        outBase=str(plotDir / "fig_fhn_atlas_01_global_bifurcation"),
        dfA1Gapfill=dfA1,
        dfA2Pss=dfA2Pss,
    )
    print(f"  Saved: {p1Png}")

    print(f"[3/4] Rendering Atlas 2 (2D nullclines and waveform morphing)... ({time.time() - t0:.1f}s)")
    p2Png, _ = plotFhnAtlas02Nullclines2dAndWaveformMorph(
        dfVtc=dfVtc,
        dfD1a15=dfD1a15,
        dfFull3d90=dfF3d90,
        dfS1bSin=dfS1b,
        dfNomTrace=dfNom,
        dfS2C1=dfS2,
        outBase=str(plotDir / "fig_fhn_atlas_02_nullclines_2d_and_waveform_morph"),
        dfA2Pss=dfA2Pss,
    )
    print(f"  Saved: {p2Png}")

    print(f"[4/4] Rendering Atlas 3 (PVT, MC100, load, noise, PPV)... ({time.time() - t0:.1f}s)")
    p3Png, _ = plotFhnAtlas03ReviewerRobustness(
        dfPvt=dfPvt,
        dfMc100=dfMc100,
        dfLoad=dfLoad,
        dfNoise78=dfN78,
        dfNoise95=dfN95,
        dfNoiseSum=dfNsum,
        dfPpv=dfPpv,
        dfA2Pss=dfA2Pss,
        dfS2C1=dfS2,
        outBase=str(plotDir / "fig_fhn_atlas_03_pvt_mc_load_noise_robustness"),
    )
    print(f"  Saved: {p3Png}")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
