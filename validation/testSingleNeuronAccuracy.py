#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Single-neuron accuracy and dynamic DRAM validation for larshNeuron:
  1. Optional out-of-sample check across 100 points from an external 3D Spectre cube
  2. Optional phase-aligned waveform overlay against a Spectre transient CSV
  3. Live dynamic DRAM write-and-hold check (dynamicDram=True, WL=1.25 V pulse charging C0)

Supply external proprietary Spectre reference files via --spectreDataDir or
LARSH_SPECTRE_DATA_DIR. When absent, the external comparisons skip gracefully
while the live ODE dynamic-DRAM check still executes.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Optional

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
from parityUtils import parseSpectreDataDirArg, resolveSpectreDataDir

plotDir = os.path.join(validationDir, "plots")


def _locateOptionalFile(baseDir: Optional[str], candidates: list[str]) -> Optional[str]:
    if baseDir is None:
        return None
    for rel in candidates:
        full = os.path.join(baseDir, rel)
        if os.path.isfile(full):
            return full
    return None


def phaseAlignSingleCycle(
    tRef: np.ndarray,
    vRef: np.ndarray,
    tOde: np.ndarray,
    vOde: np.ndarray,
    tStartRef: float,
    tStartOde: float,
    nCycles: float = 2.5,
):
    """Align two periodic waveforms at a rising midpoint crossing for cycle-shape comparison."""

    def extract(t: np.ndarray, v: np.ndarray, t0: float):
        m = t >= t0
        ts, vs = t[m], v[m]
        mid = 0.5 * (np.max(vs[:2000]) + np.min(vs[:2000]))
        cross = np.where((vs[:-1] < mid) & (vs[1:] >= mid))[0]
        if len(cross) < 3:
            return (ts - ts[0]) * 1e12, vs, float((ts[-1] - ts[0]) * 1e12)
        i0 = cross[0]
        frac = (mid - vs[i0]) / max(vs[i0 + 1] - vs[i0], 1e-12)
        tCross0 = ts[i0] + frac * (ts[i0 + 1] - ts[i0])
        period = (ts[cross[2]] - ts[cross[0]]) / 2.0
        tEnd = tCross0 + nCycles * period
        sel = (ts >= tCross0) & (ts <= tEnd)
        return (ts[sel] - tCross0) * 1e12, vs[sel], period * 1e12

    trPs, vr, perR = extract(tRef, vRef, tStartRef)
    toPs, vo, perO = extract(tOde, vOde, tStartOde)
    phi = np.linspace(0.0, 1.0, 200)
    vrPhi = np.interp(phi * perR, trPs, vr)
    voPhi = np.interp(phi * perO, toPs, vo)
    swing = max(np.max(vrPhi) - np.min(vrPhi), 1e-6)
    shapeNrmsePct = float(np.sqrt(np.mean((voPhi - vrPhi) ** 2)) / swing * 100.0)
    return trPs, vr, toPs, vo, shapeNrmsePct


def testSingleNeuronDynamicDram() -> None:
    """Verify live dynamic DRAM write pulse (WL=1.25 V, BL=0.90 V) and hold oscillation."""
    proc = ln.getProcess("16nmFINFET")
    net90 = ln.Circuit(process=proc, vdd=0.90, vbias=0.50, dynamicDram=True)
    net90.addStimulus("stim", ln.pulse(0.90, delay=2.0e-9, width=4.0e-9))
    net90.addNeuron(
        "N0",
        inp="stim",
        out="out",
        vDram=0.90,
        vWl=ln.pulse(1.25, delay=0.5e-9, width=1.0e-9),
        vBl=ln.dc(0.90),
    )
    res90 = net90.simulate(tStop=6.5e-9, dt=0.20e-12, backend="numba")
    tr90 = res90.neuronTraces("N0")
    m90 = res90.metrics("N0")
    vcapHold = float(np.mean(tr90["vCap"][(tr90["t"] >= 2.0e-9) & (tr90["t"] <= 6.0e-9)]))
    assert 0.70 < vcapHold <= 0.95, f"Unexpected held vCap: {vcapHold:.4f} V"
    assert m90["freqGhz"] > 40.0, f"Unexpected spiking frequency: {m90['freqGhz']:.2f} GHz"
    assert np.isfinite(m90["epsFj"]) and m90["epsFj"] > 0.0


def runValidation(spectreDataDir: Optional[str] = None) -> None:
    os.makedirs(plotDir, exist_ok=True)
    proc = ln.getProcess("16nmFINFET")
    print(f"Loaded process: {proc.name} (available: {ln.listProcesses()})")

    baseDir = resolveSpectreDataDir(spectreDataDir)
    cubePath = _locateOptionalFile(
        baseDir,
        [
            "full_3d_226981pt_cube.npz",
            os.path.join("Full3DCharacterization_10mV", "full_3d_226981pt_cube.npz"),
        ],
    )
    wfPath = _locateOptionalFile(
        baseDir,
        [
            "wf_vdd0p90_s0p90_w0p90.csv",
            os.path.join("reference_data", "wf_vdd0p90_s0p90_w0p90.csv"),
        ],
    )

    cubeData = None
    if cubePath is not None:
        cube = np.load(cubePath)
        vddsAx, vstimsAx, vdrmsAx = cube["vdds"], cube["vstims"], cube["vdrms"]
        fCube = cube["freq_isi_GHz"]
        eCube = cube["eps_fJ"]
        pkCube = cube["v_out_peak_V"]
        trCube = cube["v_out_trough_V"]

        rng = np.random.default_rng(42)
        iCand = np.where(vddsAx >= 0.40 - 1e-9)[0]
        jCand = np.where(vstimsAx >= 0.50 - 1e-9)[0]
        kCand = np.where(vdrmsAx >= 0.50 - 1e-9)[0]

        pts = []
        while len(pts) < 100:
            i = int(rng.choice(iCand))
            j = int(rng.choice(jCand))
            k = int(rng.choice(kCand))
            if fCube[i, j, k] >= 3.0 and np.isfinite(eCube[i, j, k]):
                pts.append((i, j, k))

        vddL = [float(vddsAx[i]) for i, _, _ in pts]
        vsL = [float(vstimsAx[j]) for _, j, _ in pts]
        vdL = [float(vdrmsAx[k]) for _, _, k in pts]
        vbL = [round((0.50 / 0.90) * v, 4) for v in vddL]

        t0 = time.time()
        _, mets = ln.simulateBatch(
            vddL,
            vsL,
            vdL,
            vbL,
            process=proc,
            tStop=3.5e-9,
            stimDelay=0.3e-9,
            stimWidth=2.9e-9,
            dt=0.25e-12,
            backend="numba",
            parallel=True,
            recordStride=4,
        )
        dtBatch = time.time() - t0

        fRef = np.array([fCube[i, j, k] for i, j, k in pts])
        eRef = np.array([eCube[i, j, k] for i, j, k in pts])
        pkRef = np.array([pkCube[i, j, k] for i, j, k in pts])
        trRef = np.array([trCube[i, j, k] for i, j, k in pts])

        fOde = np.array([m["freqGhz"] for m in mets])
        eOde = np.array([m["epsFj"] for m in mets])
        pkOde = np.array([m["vOutPeakV"] for m in mets])
        trOde = np.array([m["vOutTroughV"] for m in mets])
        vddArr = np.array(vddL)

        fErr = np.abs(fOde - fRef) / fRef * 100.0
        eErr = np.abs(eOde - eRef) / eRef * 100.0
        pkErr = np.abs(pkOde - pkRef) / vddArr * 100.0
        trErr = np.abs(trOde - trRef) / vddArr * 100.0

        r2F = 1.0 - np.sum((fOde - fRef) ** 2) / np.sum((fRef - np.mean(fRef)) ** 2)
        r2E = 1.0 - np.sum((eOde - eRef) ** 2) / np.sum((eRef - np.mean(eRef)) ** 2)

        print(f"\n[100-pt Out-of-Sample 3D Validation] Simulated in {dtBatch:.2f}s ({dtBatch / 100 * 1e3:.1f} ms/neuron)")
        print(f"  Frequency : R^2 = {r2F:.5f}, Mean Err = {np.mean(fErr):.2f}%, Median Err = {np.median(fErr):.2f}%")
        print(f"  EPS (fJ)  : R^2 = {r2E:.5f}, Mean Err = {np.mean(eErr):.2f}%, Median Err = {np.median(eErr):.2f}%")
        print(f"  vOut Peak : Mean Err = {np.mean(pkErr):.2f}% VDD (Median {np.median(pkErr):.2f}%)")
        print(f"  vOut Trgh : Mean Err = {np.mean(trErr):.2f}% VDD (Median {np.median(trErr):.2f}%)")
        cubeData = (fRef, fOde, eRef, eOde, vddArr, fErr, eErr, r2F, r2E)
    else:
        print("[SKIP] 3D Spectre reference cube not supplied (set LARSH_SPECTRE_DATA_DIR or --spectreDataDir).")

    net90 = ln.Circuit(process=proc, vdd=0.90, vbias=0.50, dynamicDram=True)
    net90.addStimulus("stim", ln.pulse(0.90, delay=2.0e-9, width=4.0e-9))
    net90.addNeuron(
        "N0",
        inp="stim",
        out="out",
        vDram=0.90,
        vWl=ln.pulse(1.25, delay=0.5e-9, width=1.0e-9),
        vBl=ln.dc(0.90),
    )
    res90 = net90.simulate(tStop=6.5e-9, dt=0.20e-12, backend="numba")
    tr90 = res90.neuronTraces("N0")
    m90 = res90.metrics("N0")
    vcapHold = float(np.mean(tr90["vCap"][(tr90["t"] >= 2.0e-9) & (tr90["t"] <= 6.0e-9)]))
    print("\n[Dynamic DRAM Check @ 0.90V]")
    print(f"  WL=1.25V / BL=0.90V charged vCap to {vcapHold:.4f} V (ripple = {m90['vCapRippleMv']:.3f} mV)")

    wfData = None
    if wfPath is not None:
        import pandas as pd

        df90 = pd.read_csv(wfPath)
        wfData = phaseAlignSingleCycle(
            df90["time"].to_numpy(),
            df90["net26"].to_numpy(),
            tr90["t"],
            tr90["vOut"],
            tStartRef=6.5e-9,
            tStartOde=3.5e-9,
        )
        print(f"  Phase-aligned vOut cycle shape NRMSE = {wfData[4]:.2f}% of swing")
    else:
        print("[SKIP] Reference waveform wf_vdd0p90_s0p90_w0p90.csv not supplied.")

    if cubeData is not None and wfData is not None:
        fRef, fOde, eRef, eOde, vddArr, fErr, eErr, r2F, r2E = cubeData
        trPs, vr, toPs, vo, shapeErr90 = wfData
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        ax = axes[0, 0]
        sc = ax.scatter(fRef, fOde, c=vddArr, cmap="viridis", s=32, alpha=0.85, edgecolors="k", lw=0.4)
        ax.plot([0, 70], [0, 70], "r--", lw=1.2, label="Ideal 1:1")
        ax.set_xlabel("Spectre Frequency (GHz)")
        ax.set_ylabel("larshNeuron Frequency (GHz)")
        ax.set_title(f"Out-of-Sample Frequency Parity (R^2={r2F:.4f}, Med Err={np.median(fErr):.2f}%)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.colorbar(sc, ax=ax, label="VDD (V)")

        ax = axes[0, 1]
        sc2 = ax.scatter(eRef, eOde, c=vddArr, cmap="viridis", s=32, alpha=0.85, edgecolors="k", lw=0.4)
        ax.plot([0, 0.80], [0, 0.80], "r--", lw=1.2, label="Ideal 1:1")
        ax.set_xlabel("Spectre Min-to-Min EPS (fJ)")
        ax.set_ylabel("larshNeuron EPS (fJ)")
        ax.set_title(f"Out-of-Sample EPS Parity (R^2={r2E:.4f}, Med Err={np.median(eErr):.2f}%)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.colorbar(sc2, ax=ax, label="VDD (V)")

        ax = axes[1, 0]
        ax.plot(trPs, vr, "k-", lw=2.0, label="Spectre Reference (net26)")
        ax.plot(toPs, vo, "r--", lw=1.8, label="larshNeuron (vOut)")
        ax.set_xlabel("Phase-Aligned Time (ps)")
        ax.set_ylabel("Output Voltage (V)")
        ax.set_title(f"Phase-Aligned Spike Waveform @ 0.90V (Shape NRMSE={shapeErr90:.2f}%)")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        tNs = tr90["t"] * 1e9
        ax.plot(tNs, tr90["vCap"], "b-", lw=2.0, label="vCap (net4)")
        ax.plot(tNs, tr90["vStim"], "g--", lw=1.2, label="vStim (net43)")
        ax.plot(tNs, tr90["vVgnd"], "m-", lw=1.0, alpha=0.8, label="vVgnd (net8)")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Voltage (V)")
        ax.set_title(f"Dynamic DRAM Write (WL=1.25V) & Hold (vCap={vcapHold:.3f}V)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        fig.suptitle("larshNeuron [16nmFINFET] - Spectre Accuracy Validation", fontsize=13, fontweight="bold")
        fig.tight_layout()
        outPng = os.path.join(plotDir, "accuracyValidation.png")
        fig.savefig(outPng, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved validation plot -> {outPng}")


def main() -> None:
    spectreDir = parseSpectreDataDirArg()
    runValidation(spectreDataDir=spectreDir)


if __name__ == "__main__":
    main()
