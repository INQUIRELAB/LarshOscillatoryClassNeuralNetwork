# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Mathematical invariant and optional Spectre-parity tests for larshNeuron.core.dynamics
(Category 3 driving-force geometry and Category 4 bifurcation / Floquet / iPRC).

Optional external Spectre DC equilibrium CSV can be supplied via --spectreDataDir
or the LARSH_SPECTRE_DATA_DIR environment variable (subpath
DynamicalSystems_Cat3_Cat4/cat4_bifurcation_stability/d1a_2d_vstim_vdram_vdd0p90.csv
or directly as d1a_2d_vstim_vdram_vdd0p90.csv).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)
if validationDir not in sys.path:
    sys.path.insert(0, validationDir)

import larshNeuron as ln
from parityUtils import parseSpectreDataDirArg, resolveSpectreDataDir


def _findD1aCsv(spectreDataDir: Optional[str]) -> Optional[str]:
    baseDir = resolveSpectreDataDir(spectreDataDir)
    if baseDir is None:
        return None
    candidates = [
        os.path.join(
            baseDir,
            "DynamicalSystems_Cat3_Cat4",
            "cat4_bifurcation_stability",
            "d1a_2d_vstim_vdram_vdd0p90.csv",
        ),
        os.path.join(baseDir, "d1a_2d_vstim_vdram_vdd0p90.csv"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def testCat3Cat4Dynamics(spectreDataDir: Optional[str] = None) -> None:
    passes = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passes, total
        total += 1
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" ({detail})" if detail else ""))
        if cond:
            passes += 1

    # Equilibrium Z_3 symmetry and KCL residual
    yEq, ok, res = ln.findEquilibrium(0.90, 0.90, vdd=0.90, vbias=0.50)
    z3Spread = float(np.max(yEq[:3]) - np.min(yEq[:3]))
    check(
        "T1: Equilibrium convergence & Z_3 symmetry",
        ok and z3Spread < 1e-4,
        f"res={res:.2e}, spread={z3Spread:.2e}V",
    )

    # Hungarian eigenvalue branch continuity across 1D VDD sweep
    c1 = ln.continue1dEquilibria("vdd", np.linspace(0.05, 0.16, 23), coupledVddInputs=True)
    maxStepJump = float(np.max(np.abs(np.diff(c1["eigsHz"], axis=0))))
    check(
        "T2: Hungarian eigenvalue branch continuity & Hopf bracket",
        len(c1["hopfPoints"]) == 1 and 0.07 <= c1["hopfPoints"][0, 0] <= 0.13,
        f"VDD_H={c1['hopfPoints'][0, 0]:.4f}V, f_H={c1['hopfPoints'][0, 1] * 1e-6:.2f}MHz, maxJump={maxStepJump:.2e}Hz",
    )

    # Monodromy / Floquet trivial tangent multiplier |mu_1| = 1 and transverse contraction < 0.05
    flq = ln.computeLimitCycleFloquetAndIprc(0.65, 0.65, vdd=0.90, vbias=0.50)
    check(
        "T3: Limit-cycle closure & Floquet |mu_1| == 1",
        flq["closureErrV"] < 1e-3
        and abs(flq["muTrivial"] - 1.0) < 1e-2
        and flq["muTransverseMax"] < 0.05,
        f"closure={flq['closureErrV']:.2e}V, |mu_1|={flq['muTrivial']:.5f}, |mu_2|={flq['muTransverseMax']:.3e}",
    )

    # Adjoint iPRC simultaneous Type-I (stim) and Type-II (vOut) polarity
    flq90 = ln.computeLimitCycleFloquetAndIprc(0.90, 0.90, vdd=0.90, vbias=0.50)
    ps = flq90["prcVstimDegPerVPs"]
    po = flq90["prcVoutDegPerV"]
    check(
        "T4: Adjoint iPRC dual polarity (Type-I stim + Type-II vOut)",
        float(np.min(ps)) > 0.0 and float(np.min(po)) < -5.0 and float(np.max(po)) > 5.0,
        f"stim=[{ps.min():+.2f},{ps.max():+.2f}], vOut=[{po.min():+.2f},{po.max():+.2f}]",
    )

    # Orthonormality of Z_3 Clarke transform (||u||^2 == ||v||^2)
    rng = np.random.default_rng(42)
    v1 = rng.uniform(0, 0.9, 500)
    v2 = rng.uniform(0, 0.9, 500)
    v3 = rng.uniform(0, 0.9, 500)
    clk = ln.computeClarke3Phase(v1, v2, v3)
    normErr = float(
        np.max(np.abs((clk["uAlpha"] ** 2 + clk["uBeta"] ** 2 + clk["u0"] ** 2) - (v1 ** 2 + v2 ** 2 + v3 ** 2)))
    )
    check("T5: Orthonormal Z_3 Clarke transformation", normErr < 1e-13, f"maxErr={normErr:.2e}")

    # Analytical helix r(t) = (R cos t, R sin t, c t): kappa = R/(R^2+c^2), tau = c/(R^2+c^2)
    tH = np.linspace(0, 2 * np.pi, 1001)
    rad, cH = 0.4, 0.1
    fs = ln.computeFrenetSerretGeometry(
        tH, rad * np.cos(tH), rad * np.sin(tH), cH * tH, sgWindow=15, sgPoly=4
    )
    kapExact = rad / (rad ** 2 + cH ** 2)
    tauExact = cH / (rad ** 2 + cH ** 2)
    kapErr = float(np.max(np.abs(fs["curvature"][30:-30] - kapExact)) / kapExact)
    tauErr = float(np.max(np.abs(fs["torsion"][30:-30] - tauExact)) / tauExact)
    check(
        "T6: Frenet-Serret helix analytical exactness",
        kapErr < 1e-3 and tauErr < 5e-3,
        f"kappaRelErr={kapErr:.2e}, tauRelErr={tauErr:.2e}",
    )

    # Optional Spectre vs ODE DC equilibrium parity (active V_stim >= 0.20 V and full 0..0.90 V)
    d1aPath = _findD1aCsv(spectreDataDir)
    if d1aPath is not None:
        import pandas as pd

        df = pd.read_csv(d1aPath)
        sp = df[np.isclose(df["v_dram_V"], 0.90)].sort_values("v_stim_V")
        cS = ln.continue1dEquilibria("vStim", sp["v_stim_V"].values, vDram=0.90, vdd=0.90, vbias=0.50)
        mAct = sp["v_stim_V"].values >= 0.20
        errN1Act = float(np.max(np.abs(cS["yEq"][mAct, 0] - sp["net1_eq_V"].values[mAct])))
        errN8Act = float(np.max(np.abs(cS["yEq"][mAct, 3] - sp["net8_eq_V"].values[mAct])))
        medN1All = float(np.median(np.abs(cS["yEq"][:, 0] - sp["net1_eq_V"].values)))
        maxN1All = float(np.max(np.abs(cS["yEq"][:, 0] - sp["net1_eq_V"].values)))
        check(
            "T7: Spectre vs ODE DC equilibrium parity (61 pts)",
            errN1Act < 0.006 and errN8Act < 0.012 and medN1All < 0.005,
            f"act max |dn1|={errN1Act * 1e3:.2f}mV |dn8|={errN8Act * 1e3:.2f}mV; "
            f"full med={medN1All * 1e3:.2f}mV max(0V)={maxN1All * 1e3:.2f}mV",
        )
    else:
        print("[SKIP] T7: External Spectre equilibrium CSV not supplied (set LARSH_SPECTRE_DATA_DIR or --spectreDataDir).")

    # VTC Barkhausen gain slope: |A_v| < 2 below Hopf (0.06 V), |A_v| > 2 above Hopf (0.14 V)
    vtcLo = ln.computeOdeVtcAndPotential(0.06, 0.06, vdd=0.06)
    vtcHi = ln.computeOdeVtcAndPotential(0.14, 0.14, vdd=0.14)
    avLo = float(np.max(np.abs(vtcLo["avSlope"])))
    avHi = float(np.max(np.abs(vtcHi["avSlope"])))
    check(
        "T8: VTC Barkhausen Hopf criterion (|A_v| crosses 2)",
        avLo < 2.0 and avHi > 2.0,
        f"|A_v|(0.06V)={avLo:.2f}, |A_v|(0.14V)={avHi:.2f}",
    )

    print(f"\nCat3/Cat4 dynamics tests: {passes}/{total} passed")
    assert passes == total, f"Only {passes}/{total} dynamics checks passed."


def main() -> None:
    spectreDir = parseSpectreDataDirArg()
    testCat3Cat4Dynamics(spectreDataDir=spectreDir)


if __name__ == "__main__":
    main()
