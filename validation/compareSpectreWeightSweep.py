#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Side-by-side comparison of larshNeuron (16nmFINFET) vs Spectre for the 0.1 V
stepped DRAM weight sweep (vDram = 0.0..0.9 V) at V_stim = 0.9 V, VDD = 0.9 V,
Vbias = 0.50 V, WL = 1.2 V (t = 0..20 ns).

Supply the optional external Spectre nutascii sweep file (dram_weight_sweep.raw)
via --rawPath, --spectreDataDir, or LARSH_SPECTRE_DATA_DIR. Proprietary Spectre
waveforms are not bundled; if absent, the script exits cleanly after reporting a skip.

Generates two figures in validation/plots/ when reference data are present:
  1. spectreVsPythonWeightStepsGrid.png  (10-panel per-step waveform overlay)
  2. spectreVsPythonWeightSummary.png    (4-panel Freq / EPS / vCap / Swing comparison)
"""

from __future__ import annotations

import argparse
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
from parityUtils import resolveSpectreDataDir

plotDir = os.path.join(validationDir, "plots")


def _resolveRawPath(rawPath: Optional[str], spectreDataDir: Optional[str]) -> Optional[str]:
    if rawPath and os.path.isfile(rawPath):
        return rawPath
    baseDir = resolveSpectreDataDir(spectreDataDir)
    if baseDir is None:
        return None
    for rel in (
        "dram_weight_sweep.raw",
        os.path.join("SingleNeuronTesting", "dram_weight_sweep.raw"),
    ):
        cand = os.path.join(baseDir, rel)
        if os.path.isfile(cand):
            return cand
    return None


def parseNutasciiBlocks(path: str):
    """Parser for Spectre nutascii .raw sweep files."""
    blocks = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        if lines[i].startswith("No. Variables:"):
            nVars = int(lines[i].split(":")[1].strip())
            i += 1
            nPts = int(lines[i].split(":")[1].strip())
            i += 1
            varNames = []
            while i < n and not lines[i].startswith("Variables:"):
                i += 1
            first = lines[i].split("Variables:", 1)[1].strip()
            if first:
                varNames.append(first.split()[1])
            i += 1
            while len(varNames) < nVars and i < n:
                parts = lines[i].strip().split()
                if len(parts) >= 2:
                    varNames.append(parts[1])
                i += 1
            while i < n and not lines[i].startswith("Values:"):
                i += 1
            i += 1

            arr = np.empty((nPts, nVars), dtype=np.float64)
            pt = 0
            while pt < nPts and i < n:
                toks = lines[i].strip().split()
                if not toks:
                    i += 1
                    continue
                vals = toks[1:]
                i += 1
                while len(vals) < nVars and i < n:
                    vals.extend(lines[i].strip().split())
                    i += 1
                arr[pt, :] = [float(x) for x in vals[:nVars]]
                pt += 1
            blocks.append({vn: arr[:, k] for k, vn in enumerate(varNames)})
        else:
            i += 1
    return blocks


def phaseAlignWindow(
    tS: np.ndarray,
    vS: np.ndarray,
    tP: np.ndarray,
    vP: np.ndarray,
    tRefStart: float = 8.0e-9,
    nCycles: float = 3.5,
):
    """Align Spectre and Python waveforms on a steady-state rising midpoint crossing."""

    def getWin(t: np.ndarray, v: np.ndarray):
        m = (t >= tRefStart) & (t <= 14.5e-9)
        ts, vs = t[m], v[m]
        mid = 0.5 * (np.max(vs) + np.min(vs))
        cross = np.where((vs[:-1] < mid) & (vs[1:] >= mid))[0]
        if len(cross) < 3:
            return (ts - ts[0]) * 1e12, vs, np.nan
        i0 = cross[0]
        frac = (mid - vs[i0]) / max(vs[i0 + 1] - vs[i0], 1e-12)
        t0 = ts[i0] + frac * (ts[i0 + 1] - ts[i0])
        per = (ts[cross[2]] - ts[cross[0]]) / 2.0
        sel = (ts >= t0) & (ts <= t0 + nCycles * per)
        return (ts[sel] - t0) * 1e12, vs[sel], per * 1e12

    tsPs, vsW, perS = getWin(tS, vS)
    tpPs, vpW, perP = getWin(tP, vP)
    return tsPs, vsW, tpPs, vpW, perS, perP


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 0.1 V DRAM weight sweep against Spectre .raw file.")
    parser.add_argument("--rawPath", type=str, default=None, help="Path to dram_weight_sweep.raw.")
    parser.add_argument("--spectreDataDir", type=str, default=None, help="Optional Spectre reference directory.")
    args = parser.parse_args()

    rawPath = _resolveRawPath(args.rawPath, args.spectreDataDir)
    if rawPath is None:
        print(
            "[SKIP] External Spectre sweep dram_weight_sweep.raw not supplied. "
            "Pass --rawPath, --spectreDataDir, or set LARSH_SPECTRE_DATA_DIR."
        )
        return

    os.makedirs(plotDir, exist_ok=True)
    print(f"Parsing Spectre reference sweep: {rawPath}")
    specBlocks = parseNutasciiBlocks(rawPath)
    vdramSteps = [round(0.1 * k, 1) for k in range(len(specBlocks))]
    print(f"Loaded {len(specBlocks)} Spectre weight steps: {vdramSteps}")

    t0 = time.perf_counter()
    net = ln.Circuit(process="16nmFINFET", vdd=0.90, vbias=0.50, dynamicDram=True)
    for k, vw in enumerate(vdramSteps):
        ndIn = f"stim_{k}"
        net.addStimulus(ndIn, ln.pulse(0.90, delay=5.0e-9, width=10.0e-9, rise=10e-12, fall=10e-12))
        net.addNeuron(
            f"W_{k}",
            inp=ndIn,
            out=f"out_{k}",
            vDram=vw,
            vdd=0.90,
            vbias=0.50,
            vWl=ln.pulse(1.20, delay=1.0e-9, width=2.0e-9, rise=10e-12, fall=10e-12),
            vBl=ln.dc(vw),
        )
    resPy = net.simulate(tStop=20.0e-9, dt=0.25e-12, backend="numba", parallel=True, recordStride=4)
    dtPy = time.perf_counter() - t0
    print(f"larshNeuron simulated all 10 x 20 ns cases (80,000 RK4 steps) in {dtPy:.2f} s\n")

    rows = []
    print(
        f"{'vDram':>6} | {'Vcap_S':>6} {'Vcap_P':>6} | {'F_Spec':>7} {'F_Py':>7} {'Err%':>6} | "
        f"{'E_Spec':>7} {'E_Py':>7} {'Err%':>6} | {'Pk_S':>5} {'Pk_P':>5} | {'Tr_S':>5} {'Tr_P':>5}"
    )
    print("-" * 102)

    for k, (vw, blk) in enumerate(zip(vdramSteps, specBlocks)):
        tS = blk["time"]
        voutS = blk["net26"]
        ivddS = -blk["V3:p"]  # Spectre V3:p is negative when current leaves the positive terminal
        vstimS = blk["net43"]
        vcapS = blk["net4"]
        ms = ln.analyzeNeuronWaveform(tS, voutS, ivddS, vstimS, vdd=0.90, vCap=vcapS)
        vcapHoldS = float(np.mean(vcapS[(tS >= 5.0e-9) & (tS <= 15.0e-9)]))

        trP = resPy.neuronTraces(f"W_{k}")
        mp = resPy.metrics(f"W_{k}")
        vcapHoldP = float(np.mean(trP["vCap"][(trP["t"] >= 5.0e-9) & (trP["t"] <= 15.0e-9)]))

        fErr = abs(mp["freqGhz"] - ms["freqGhz"]) / ms["freqGhz"] * 100.0 if ms["freqGhz"] > 0.1 else np.nan
        eErr = (
            abs(mp["epsFj"] - ms["epsFj"]) / ms["epsFj"] * 100.0
            if np.isfinite(ms["epsFj"]) and np.isfinite(mp["epsFj"])
            else np.nan
        )

        rows.append(
            {
                "vdram": vw,
                "vcapS": vcapHoldS,
                "vcapP": vcapHoldP,
                "ms": ms,
                "mp": mp,
                "fErr": fErr,
                "eErr": eErr,
                "tS": tS,
                "voutS": voutS,
                "vcapSTr": vcapS,
                "trP": trP,
            }
        )

        feStr = f"{fErr:6.2f}" if np.isfinite(fErr) else "   n/a"
        eeStr = f"{eErr:6.2f}" if np.isfinite(eErr) else "   n/a"
        esStr = f"{ms['epsFj']:7.4f}" if np.isfinite(ms["epsFj"]) else "    n/a"
        epStr = f"{mp['epsFj']:7.4f}" if np.isfinite(mp["epsFj"]) else "    n/a"
        print(
            f"{vw:6.1f} | {vcapHoldS:6.3f} {vcapHoldP:6.3f} | "
            f"{ms['freqGhz']:7.2f} {mp['freqGhz']:7.2f} {feStr} | "
            f"{esStr} {epStr} {eeStr} | "
            f"{ms['vOutPeakV']:5.3f} {mp['vOutPeakV']:5.3f} | "
            f"{ms['vOutTroughV']:5.3f} {mp['vOutTroughV']:5.3f}"
        )

    activeFErrs = [r["fErr"] for r in rows if np.isfinite(r["fErr"])]
    activeEErrs = [r["eErr"] for r in rows if np.isfinite(r["eErr"])]
    print("-" * 102)
    print(
        f"Active steps (0.4-0.9 V): Mean Freq Err = {np.mean(activeFErrs):.2f}% (Med {np.median(activeFErrs):.2f}%), "
        f"Mean EPS Err = {np.mean(activeEErrs):.2f}% (Med {np.median(activeEErrs):.2f}%)"
    )

    fig, axes = plt.subplots(5, 2, figsize=(14, 15))
    axes = axes.ravel()
    for idx, r in enumerate(rows):
        ax = axes[idx]
        vw = r["vdram"]
        ms, mp = r["ms"], r["mp"]
        isActive = ms["freqGhz"] > 0.1 or mp["freqGhz"] > 0.1

        if not isActive:
            ax.plot(r["tS"] * 1e9, r["voutS"], "k-", lw=1.8, label="Spectre vOut")
            ax.plot(r["trP"]["t"] * 1e9, r["trP"]["vOut"], "r--", lw=1.6, label="Python vOut")
            ax.plot(r["tS"] * 1e9, r["vcapSTr"], "b-", lw=1.0, alpha=0.65, label="Spectre vCap")
            ax.plot(r["trP"]["t"] * 1e9, r["trP"]["vCap"], "c:", lw=1.4, label="Python vCap")
            ax.set_xlabel("Time (ns)")
            ax.set_ylim(-0.05, 1.00)
            ax.set_title(
                f"vDram = {vw:.1f} V (SILENT) | vCap: Spec={r['vcapS']:.3f}V, Py={r['vcapP']:.3f}V",
                fontsize=10,
                fontweight="bold",
            )
            if idx == 0:
                ax.legend(loc="upper right", fontsize=8, ncol=2)
        else:
            tsPs, vsW, tpPs, vpW, _, _ = phaseAlignWindow(
                r["tS"], r["voutS"], r["trP"]["t"], r["trP"]["vOut"], nCycles=3.5
            )
            ax.plot(tsPs, vsW, "k-", lw=2.0, label="Spectre vOut")
            ax.plot(tpPs, vpW, "r--", lw=1.8, label="Python vOut")
            ax.axhline(r["vcapS"], color="b", lw=1.0, alpha=0.65, label="Spectre vCap")
            ax.axhline(r["vcapP"], color="c", lw=1.4, ls=":", label="Python vCap")
            ax.set_xlabel("Phase-Aligned Time (ps)")
            ax.set_ylim(-0.08, 1.02)
            feTxt = f"{r['fErr']:.2f}%" if np.isfinite(r["fErr"]) else "n/a"
            eeTxt = f"{r['eErr']:.2f}%" if np.isfinite(r["eErr"]) else "n/a"
            ax.set_title(
                f"vDram = {vw:.1f} V | F: {ms['freqGhz']:.2f} vs {mp['freqGhz']:.2f} GHz ({feTxt}) | "
                f"EPS: {ms['epsFj']:.3f} vs {mp['epsFj']:.3f} fJ ({eeTxt})",
                fontsize=9.5,
                fontweight="bold",
            )
            if idx == 4:
                ax.legend(loc="upper right", fontsize=8.0, ncol=2)

        ax.set_ylabel("Voltage (V)")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "0.1 V DRAM Weight Sweep @ V_stim = 0.9 V, VDD = 0.9 V, Vbias = 0.50 V, WL = 1.2 V\n"
        "Spectre Reference (Black) vs larshNeuron 16nmFINFET (Red Dashed)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    outGrid = os.path.join(plotDir, "spectreVsPythonWeightStepsGrid.png")
    fig.savefig(outGrid, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 10-panel step comparison -> {outGrid}")

    fig2, ax2 = plt.subplots(2, 2, figsize=(12.5, 9))
    vArr = np.array([r["vdram"] for r in rows])
    fS = np.array([r["ms"]["freqGhz"] for r in rows])
    fP = np.array([r["mp"]["freqGhz"] for r in rows])
    eS = np.array([r["ms"]["epsFj"] for r in rows])
    eP = np.array([r["mp"]["epsFj"] for r in rows])
    vcS = np.array([r["vcapS"] for r in rows])
    vcP = np.array([r["vcapP"] for r in rows])
    pkS = np.array([r["ms"]["vOutPeakV"] for r in rows])
    pkP = np.array([r["mp"]["vOutPeakV"] for r in rows])
    trS = np.array([r["ms"]["vOutTroughV"] for r in rows])
    trP = np.array([r["mp"]["vOutTroughV"] for r in rows])

    a = ax2[0, 0]
    a.plot(vArr, fS, "ko-", lw=2.0, ms=6, label="Spectre")
    a.plot(vArr, fP, "r^--", lw=1.8, ms=6, label="larshNeuron")
    a.set_xlabel("DRAM Bitline Weight Voltage vDram (V)")
    a.set_ylabel("Spiking Frequency (GHz)")
    a.set_title(f"Spiking Frequency vs Weight (Med Err = {np.median(activeFErrs):.2f}%)")
    a.legend()
    a.grid(True, alpha=0.3)

    a = ax2[0, 1]
    mE = np.isfinite(eS) & np.isfinite(eP)
    a.plot(vArr[mE], eS[mE], "ko-", lw=2.0, ms=6, label="Spectre")
    a.plot(vArr[mE], eP[mE], "r^--", lw=1.8, ms=6, label="larshNeuron")
    a.set_xlabel("DRAM Bitline Weight Voltage vDram (V)")
    a.set_ylabel("Min-to-Min EPS (fJ)")
    a.set_title(f"Energy per Spike vs Weight (Med Err = {np.median(activeEErrs):.2f}%)")
    a.legend()
    a.grid(True, alpha=0.3)

    a = ax2[1, 0]
    a.plot(vArr, vcS, "ko-", lw=2.0, ms=6, label="Spectre V(net4)")
    a.plot(vArr, vcP, "r^--", lw=1.8, ms=6, label="larshNeuron vCap")
    a.plot([0, 0.9], [0, 0.9], "b:", lw=1.2, label="Ideal 1:1 BL")
    a.set_xlabel("DRAM Bitline Voltage vDram (V)")
    a.set_ylabel("Held Capacitor Voltage vCap (V)")
    a.set_title("DRAM Write Retention (WL = 1.2 V, 2 ns pulse)")
    a.legend()
    a.grid(True, alpha=0.3)

    a = ax2[1, 1]
    a.plot(vArr, pkS, "ko-", lw=2.0, ms=5, label="Spectre Peak")
    a.plot(vArr, pkP, "r^--", lw=1.6, ms=5, label="Python Peak")
    a.plot(vArr, trS, "bs-", lw=2.0, ms=5, label="Spectre Trough")
    a.plot(vArr, trP, "cv--", lw=1.6, ms=5, label="Python Trough")
    a.set_xlabel("DRAM Bitline Weight Voltage vDram (V)")
    a.set_ylabel("Output Voltage (V)")
    a.set_title("Output Buffer Peak & Trough vs Weight")
    a.legend(ncol=2, fontsize=8.5)
    a.grid(True, alpha=0.3)

    fig2.suptitle(
        "Spectre vs larshNeuron [16nmFINFET] - 0.1 V Weight Sweep Summary (V_stim = 0.9 V)",
        fontsize=13,
        fontweight="bold",
    )
    fig2.tight_layout()
    outSum = os.path.join(plotDir, "spectreVsPythonWeightSummary.png")
    fig2.savefig(outSum, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved 4-panel summary comparison -> {outSum}")


if __name__ == "__main__":
    main()
