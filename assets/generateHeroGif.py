#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Render the repository hero GIF from live 8-node 16 nm FinFET ODE simulations.

Generates a seamless periodic three-panel animation using genuine continuous-time
trajectories from ``larshNeuron``:
  a. Orthonormal Clarke 3-phase ring portrait (uAlpha vs. uBeta) across the
     supercritical Class-2 Andronov-Hopf transition.
  b. Sliding steady-state time window of vOut, v1, and v3 waveforms with live
     operating-point metrics and regime indicator.
  c. FM frequency-tuning curves (f0 vs. vStim) at two eDRAM weights paired with
     the instantaneous Hann-windowed FFT amplitude spectrum of vOut.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from larshNeuron.core.circuit import Circuit, dc
    from larshNeuron.core.devices import hasNumba
    from larshNeuron.core.dynamics import computeClarke3Phase
    from larshNeuron.core.metrics import analyzeNeuronWaveform
    from larshNeuron.core.processes import idxV1, idxV2, idxV3, idxVcap, idxVout
except ImportError:
    repoRoot = Path(__file__).resolve().parent.parent
    if str(repoRoot) not in sys.path:
        sys.path.insert(0, str(repoRoot))
    from larshNeuron.core.circuit import Circuit, dc
    from larshNeuron.core.devices import hasNumba
    from larshNeuron.core.dynamics import computeClarke3Phase
    from larshNeuron.core.metrics import analyzeNeuronWaveform
    from larshNeuron.core.processes import idxV1, idxV2, idxV3, idxVcap, idxVout

# Locked scientific ink palette (pure white canvas, restrained high-contrast inks)
cInk = "#111111"
cMuted = "#555555"
cGray = "#8C8C8C"
cGrid = "#DCDCDC"
cSigBlue = "#1F5A8A"
cSigBlue2 = "#4C82B0"
cSigGreen = "#2A6B4A"
cSigRust = "#B84A1E"

cTintCutoff = "#F3F3F3"
cTintFm = "#EEF3F7"
cTintHigh = "#F9F1ED"

maxGifSizeMb = 5.0
stateIndices = (idxV1, idxV2, idxV3, idxVout, idxVcap)


@dataclass
class OperatingPoint:
    """Settled 8-node ODE trace segment and extracted scalar metrics."""

    vStim: float
    vDram: float
    tSec: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    v3: np.ndarray
    vOut: np.ndarray
    vCap: np.ndarray
    uAlpha: np.ndarray
    uBeta: np.ndarray
    rClarke: np.ndarray
    phiClarke: np.ndarray
    freqGhz: float
    epsFj: float
    vOutSwingV: float
    spikeCount: float
    specFreqGhz: np.ndarray
    specAmpV: np.ndarray


def parseArgs(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 3-panel Larsh Neuron hero GIF from live 8-node ODE runs."
    )
    parser.add_argument(
        "--outPath",
        type=str,
        default="assets/larshNeuronHero.gif",
        help="Destination path for the animated GIF (default: assets/larshNeuronHero.gif).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=72,
        help="Number of animation frames in one seamless loop (default: 72).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=18,
        help="Playback rate in frames per second (default: 18).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=110,
        help="Output raster resolution in DPI for the 11.2 x 3.8 in canvas (default: 110).",
    )
    parser.add_argument(
        "--previewPng",
        type=str,
        default=None,
        help="Optional output path for a static middle-frame PNG preview.",
    )
    parser.add_argument(
        "--windowPs",
        type=float,
        default=250.0,
        help="Displayed waveform window duration in picoseconds (default: 250.0).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("auto", "numba", "numpy"),
        default="auto",
        help="ODE solver backend (default: auto, selects numba when available).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=("trbdf2", "rk4"),
        default="trbdf2",
        help="Time integrator (default: trbdf2; L-stable across 0.22-0.90 V).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Low-frame, shorter-window mode for quick visual verification.",
    )
    return parser.parse_args(argv)


def importPlotDeps():
    """Import headless matplotlib and Pillow with a clear install hint."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
        from matplotlib.patches import Polygon
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "Matplotlib and Pillow are required to generate the hero GIF. "
            "Install them with: pip install larshNeuron[plot] "
            "(or pip install -e \".[plot]\" inside a local clone)."
        ) from exc
    return matplotlib, plt, LineCollection, GridSpec, GridSpecFromSubplotSpec, Polygon, Image


def hexToRgbFloat(hexColor: str) -> np.ndarray:
    """Convert a #RRGGBB string into an RGB float array in [0, 1]."""
    clean = hexColor.lstrip("#")
    return np.array(
        [int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)],
        dtype=np.float64,
    ) / 255.0


def blendHexToWhite(hexColor: str, weights: np.ndarray) -> np.ndarray:
    """Blend an ink color against pure white to avoid GIF alpha-dither artifacts."""
    base = hexToRgbFloat(hexColor)
    white = np.ones(3, dtype=np.float64)
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)[:, None]
    return white[None, :] * (1.0 - w) + base[None, :] * w


def buildSweepSchedule(
    nFrames: int,
    vMin: float = 0.22,
    vMax: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a seamless cosine vStim loop and deduplicate symmetric up/down points."""
    if nFrames < 4:
        raise ValueError(f"--frames must be at least 4, got {nFrames}.")
    frameIdx = np.arange(nFrames, dtype=np.float64)
    phase = 2.0 * np.pi * frameIdx / float(nFrames)
    rawStim = vMin + (vMax - vMin) * 0.5 * (1.0 - np.cos(phase))
    # Quantize to 0.1 mV so rising and falling half-cycles share exact ODE runs.
    frameStim = np.round(rawStim, 4)
    uniqueStim, inverseIdx = np.unique(frameStim, return_inverse=True)
    return frameStim, uniqueStim, inverseIdx


def computeVoltageSpectrum(
    tSec: np.ndarray,
    vOut: np.ndarray,
    maxFreqGhz: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hann-windowed FFT amplitude spectrum in volts."""
    nSig = len(vOut)
    if nSig < 16:
        return np.array([0.0, maxFreqGhz]), np.array([0.0, 0.0])
    dtSec = float(tSec[1] - tSec[0])
    vAc = vOut - float(np.mean(vOut))
    win = np.hanning(nSig)
    winSum = float(np.sum(win))
    nFft = max(16384, 1 << int(np.ceil(np.log2(nSig * 4))))
    spec = np.fft.rfft(vAc * win, n=nFft)
    ampV = (2.0 / max(winSum, 1.0e-18)) * np.abs(spec)
    freqGhz = np.fft.rfftfreq(nFft, d=dtSec) * 1.0e-9
    mask = freqGhz <= maxFreqGhz
    return freqGhz[mask], ampV[mask]


def classifyRegime(freqGhz: float, rPeak: float) -> Tuple[str, str, str]:
    """Return (label, backgroundTintHex, textInkHex) for the operating regime."""
    if freqGhz <= 0.0 and rPeak < 0.04:
        return "Cutoff", cTintCutoff, cMuted
    if freqGhz <= 0.0:
        return "Dark Osc. (Off)", cTintCutoff, cMuted
    if freqGhz < 12.0:
        return "Threshold", cTintFm, cSigBlue
    if freqGhz < 45.0:
        return "Tunable FM", cTintFm, cSigBlue
    return "High-Speed GHz", cTintHigh, cSigRust


def selectPhaseAnchoredIndex(
    op: OperatingPoint,
    frameIdx: int,
    nFrames: int,
    nWinSamples: int,
    cyclesPerLoop: int = 4,
) -> Tuple[int, int]:
    """Pick a settled sample index whose Clarke angle advances cleanly per frame.

    Returns ``(kEnd, nCycleSamples)``. Keeps ``kEnd >= nWinSamples`` so the
    waveform window ``[kEnd - nWinSamples : kEnd + 1]`` always stays inside the
    settled ODE recording.
    """
    nLen = len(op.tSec)
    if nLen <= nWinSamples + 2:
        return nLen - 1, 0

    if op.freqGhz <= 0.5 or float(np.max(op.rClarke[-nWinSamples:])) < 0.03:
        return nLen - 1, 0

    dtSec = float(op.tSec[1] - op.tSec[0])
    periodSec = 1.0e-9 / op.freqGhz
    nCycle = max(6, int(round(periodSec / max(dtSec, 1.0e-18))))
    searchStart = max(nWinSamples, nLen - nCycle - 1)
    if searchStart >= nLen - 1:
        return nLen - 1, nCycle

    phiSeg = op.phiClarke[searchStart:nLen]
    rotSign = 1.0 if float(phiSeg[-1] - phiSeg[0]) >= 0.0 else -1.0
    phiTarget = (rotSign * 2.0 * np.pi * cyclesPerLoop * frameIdx / float(nFrames)) % (2.0 * np.pi)
    phiWrapped = np.mod(phiSeg, 2.0 * np.pi)
    angErr = np.abs(np.angle(np.exp(1j * (phiWrapped - phiTarget))))
    kEnd = searchStart + int(np.argmin(angErr))
    return kEnd, nCycle


def simulateOperatingSweeps(
    uniqueStim: np.ndarray,
    refStim: np.ndarray,
    vdd: float,
    vbias: float,
    vDramActive: float,
    vDramRef: float,
    tStop: float,
    tSettle: float,
    tKeep: float,
    dt: float,
    recordStride: int,
    backend: str,
    method: str,
    maxFreqGhz: float,
) -> Tuple[List[OperatingPoint], np.ndarray]:
    """Run one batched uncoupled 16 nm FinFET 8-node ODE sweep for both weights."""
    ckt = Circuit(
        process="16nmFINFET",
        vdd=vdd,
        vbias=vbias,
        dynamicDram=False,
        quiescentIc=True,
    )

    activeNames: List[str] = []
    for k, vs in enumerate(uniqueStim):
        nName = f"A{k}"
        sName = f"stimA{k}"
        oName = f"outA{k}"
        ckt.addStimulus(sName, dc(float(vs)))
        ckt.addNeuron(name=nName, inp=sName, out=oName, vDram=vDramActive)
        activeNames.append(nName)

    refNames: List[str] = []
    for j, vs in enumerate(refStim):
        nName = f"R{j}"
        sName = f"stimR{j}"
        oName = f"outR{j}"
        ckt.addStimulus(sName, dc(float(vs)))
        ckt.addNeuron(name=nName, inp=sName, out=oName, vDram=vDramRef)
        refNames.append(nName)

    useParallel = backend == "numba"
    res = ckt.simulate(
        tStop=tStop,
        dt=dt,
        backend=backend,
        method=method,
        parallel=useParallel,
        recordStride=recordStride,
    )

    if not np.all(np.isfinite(res.y)):
        raise RuntimeError(
            f"Non-finite ODE state encountered with method={method!r}, dt={dt:.3e} s. "
            "Use --method trbdf2 or a smaller explicit RK4 timestep."
        )

    tAll = res.t
    iSettle = int(np.searchsorted(tAll, tSettle))
    iKeep = max(iSettle, int(np.searchsorted(tAll, max(tSettle, tStop - tKeep))))
    iSpec = max(iSettle, int(np.searchsorted(tAll, max(tSettle, tStop - 1.0e-9))))

    # Confirm expected canonical state layout before slicing stored arrays.
    if res.y.shape[2] <= max(stateIndices):
        raise RuntimeError(f"Expected 8-node state vector, got shape {res.y.shape}.")

    activePoints: List[OperatingPoint] = []
    for k, nName in enumerate(activeNames):
        traces = res.neuronTraces(nName)
        mSteady = analyzeNeuronWaveform(
            t=traces["t"][iSettle:],
            vOut=traces["vOut"][iSettle:],
            iVdd=traces["iVdd"][iSettle:],
            vStim=traces["vStim"][iSettle:],
            vdd=vdd,
            vCap=traces["vCap"][iSettle:],
        )

        tSeg = np.array(traces["t"][iKeep:], dtype=np.float64, copy=True)
        v1Seg = np.array(traces["v1"][iKeep:], dtype=np.float64, copy=True)
        v2Seg = np.array(traces["v2"][iKeep:], dtype=np.float64, copy=True)
        v3Seg = np.array(traces["v3"][iKeep:], dtype=np.float64, copy=True)
        vOutSeg = np.array(traces["vOut"][iKeep:], dtype=np.float64, copy=True)
        vCapSeg = np.array(traces["vCap"][iKeep:], dtype=np.float64, copy=True)

        clarke = computeClarke3Phase(v1Seg, v2Seg, v3Seg)
        specFreq, specAmp = computeVoltageSpectrum(
            traces["t"][iSpec:],
            traces["vOut"][iSpec:],
            maxFreqGhz=maxFreqGhz,
        )

        activePoints.append(
            OperatingPoint(
                vStim=float(uniqueStim[k]),
                vDram=vDramActive,
                tSec=tSeg,
                v1=v1Seg,
                v2=v2Seg,
                v3=v3Seg,
                vOut=vOutSeg,
                vCap=vCapSeg,
                uAlpha=clarke["uAlpha"],
                uBeta=clarke["uBeta"],
                rClarke=clarke["rClarke"],
                phiClarke=clarke["phiClarke"],
                freqGhz=float(mSteady["freqGhz"]),
                epsFj=float(mSteady["epsFj"]),
                vOutSwingV=float(mSteady["vOutSwingV"]),
                spikeCount=float(mSteady["spikeCount"]),
                specFreqGhz=specFreq,
                specAmpV=specAmp,
            )
        )

    refFreqGhz = np.zeros(len(refNames), dtype=np.float64)
    for j, nName in enumerate(refNames):
        traces = res.neuronTraces(nName)
        mRef = analyzeNeuronWaveform(
            t=traces["t"][iSettle:],
            vOut=traces["vOut"][iSettle:],
            iVdd=traces["iVdd"][iSettle:],
            vStim=traces["vStim"][iSettle:],
            vdd=vdd,
            vCap=traces["vCap"][iSettle:],
        )
        refFreqGhz[j] = float(mRef["freqGhz"])

    return activePoints, refFreqGhz


def styleOpenAxes(ax) -> None:
    """Apply restrained open L-shaped print axes matching project guidelines."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(cInk)
    ax.spines["bottom"].set_color(cInk)
    ax.spines["left"].set_linewidth(0.80)
    ax.spines["bottom"].set_linewidth(0.80)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        colors=cInk,
        width=0.72,
        length=3.0,
        labelsize=6.9,
        pad=2.4,
    )


def renderHeroGif(
    outPath: Path,
    frameStim: np.ndarray,
    uniqueStim: np.ndarray,
    inverseIdx: np.ndarray,
    activePoints: List[OperatingPoint],
    refStim: np.ndarray,
    refFreqGhz: np.ndarray,
    vdd: float,
    vbias: float,
    vDramActive: float,
    vDramRef: float,
    windowPs: float,
    fps: int,
    dpi: int,
    maxFreqGhz: float,
    previewPng: Optional[Path],
) -> float:
    """Render all animation frames and export an adaptive-palette looping GIF."""
    mpl, plt, LineCollection, GridSpec, GridSpecFromSubplotSpec, Polygon, Image = importPlotDeps()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": cInk,
            "axes.linewidth": 0.80,
            "xtick.color": cInk,
            "ytick.color": cInk,
            "text.color": cInk,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )

    nFrames = len(frameStim)
    activeFreqGhz = np.array([op.freqGhz for op in activePoints], dtype=np.float64)
    fMaxCurve = float(max(np.max(activeFreqGhz), np.max(refFreqGhz), 10.0))
    fAxisMax = float(np.ceil((fMaxCurve * 1.12) / 10.0) * 10.0)

    maxClarke = max(
        float(max(np.max(np.abs(op.uAlpha)), np.max(np.abs(op.uBeta))))
        for op in activePoints
    )
    clarkeLim = max(0.68, float(np.ceil(maxClarke * 1.24 * 20.0) / 20.0))

    maxSpecAmp = max(float(np.max(op.specAmpV)) for op in activePoints)
    specYMax = max(0.35, float(np.ceil(maxSpecAmp * 1.22 * 10.0) / 10.0))

    # Estimate cutoff boundary directly from the simulated active frequency curve.
    oscIdx = np.flatnonzero(activeFreqGhz > 0.0)
    vCutoffEdge = float(uniqueStim[oscIdx[0]]) if len(oscIdx) > 0 else 0.30

    fig = plt.figure(figsize=(11.2, 3.8), dpi=dpi, facecolor="#FFFFFF")
    fig.text(
        0.5,
        0.962,
        "13T+1C CMOS Larsh Neuron -- Live 8-Node 16 nm FinFET ODE Dynamics",
        ha="center",
        va="top",
        fontsize=10.3,
        fontweight="bold",
        color=cInk,
    )
    fig.text(
        0.5,
        0.908,
        (
            f"Pre-tapeout schematic ODE sweep: "
            f"$V_{{\\mathrm{{DD}}}} = {vdd:.2f}\\ \\mathrm{{V}}$, "
            f"$V_{{\\mathrm{{bias}}}} = {vbias:.2f}\\ \\mathrm{{V}}$, "
            f"$V_{{\\mathrm{{dram}}}} = {vDramActive:.2f}\\ \\mathrm{{V}}$ "
            f"($C_0 = 10\\ \\mathrm{{fF}}$, series-stacked tail)"
        ),
        ha="center",
        va="top",
        fontsize=7.3,
        color=cMuted,
    )

    outerGs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.02, 1.38, 1.16],
        left=0.056,
        right=0.982,
        top=0.795,
        bottom=0.145,
        wspace=0.28,
    )
    axClarke = fig.add_subplot(outerGs[0, 0])
    axWave = fig.add_subplot(outerGs[0, 1])
    rightGs = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outerGs[0, 2],
        height_ratios=[1.56, 0.86],
        hspace=0.52,
    )
    axFm = fig.add_subplot(rightGs[0, 0])
    axFft = fig.add_subplot(rightGs[1, 0])

    for ax in (axClarke, axWave, axFm, axFft):
        styleOpenAxes(ax)

    # Panel a: orthonormal Clarke 3-phase ring portrait
    axClarke.set_aspect("equal", adjustable="box")
    axClarke.set_xlim(-clarkeLim, clarkeLim)
    axClarke.set_ylim(-clarkeLim, clarkeLim)
    axClarke.axhline(0.0, color=cGrid, linewidth=0.65, zorder=0)
    axClarke.axvline(0.0, color=cGrid, linewidth=0.65, zorder=0)

    # Subtle Z3 projection spokes for ring nodes v1 (0 deg), v2 (+120 deg), v3 (-120 deg)
    spokeRadius = 0.88 * clarkeLim
    labelRadius = 0.94 * clarkeLim
    for deg, lbl in ((0.0, r"$v_1$"), (120.0, r"$v_2$"), (-120.0, r"$v_3$")):
        rad = np.deg2rad(deg)
        axClarke.plot(
            [0.0, spokeRadius * np.cos(rad)],
            [0.0, spokeRadius * np.sin(rad)],
            color=cGrid,
            linestyle=":",
            linewidth=0.75,
            zorder=0,
        )
        axClarke.text(
            labelRadius * np.cos(rad),
            labelRadius * np.sin(rad),
            lbl,
            fontsize=6.4,
            color=cGray,
            ha="center",
            va="center",
        )

    # Subtle ghost orbits sampled directly from the genuine sweep points
    for targetV in (0.38, 0.52, 0.68, 0.90):
        gIdx = int(np.argmin(np.abs(uniqueStim - targetV)))
        gOp = activePoints[gIdx]
        if gOp.freqGhz > 0.5:
            dtG = float(gOp.tSec[1] - gOp.tSec[0])
            nCycG = max(8, int(round((1.0e-9 / gOp.freqGhz) / dtG)))
            i0 = max(0, len(gOp.tSec) - nCycG - 2)
            axClarke.plot(
                gOp.uAlpha[i0:],
                gOp.uBeta[i0:],
                color=cGrid,
                linewidth=0.75,
                zorder=1,
            )

    axClarke.plot(0.0, 0.0, marker="+", color=cGray, markersize=5.0, markeredgewidth=0.75, zorder=1)
    orbitLine, = axClarke.plot([], [], color=cSigBlue2, linewidth=1.10, zorder=2)
    trailCollection = LineCollection([], linewidths=[], zorder=3, capstyle="round")
    axClarke.add_collection(trailCollection)
    clarkeDot, = axClarke.plot(
        [],
        [],
        marker="o",
        color=cSigRust,
        markersize=5.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.85,
        zorder=4,
    )
    clarkeRadiusText = axClarke.text(
        0.97,
        0.97,
        "",
        transform=axClarke.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color=cInk,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor=cGrid, linewidth=0.55),
        zorder=5,
    )
    axClarke.set_xlabel(r"$u_\alpha$ (V)", fontsize=7.6, labelpad=3.0)
    axClarke.set_ylabel(r"$u_\beta$ (V)", fontsize=7.6, labelpad=2.5)
    axClarke.set_title(
        "Clarke 3-Phase Ring Portrait",
        fontsize=8.5,
        fontweight="bold",
        color=cInk,
        pad=9.0,
    )
    axClarke.text(
        -0.17,
        1.075,
        "a",
        transform=axClarke.transAxes,
        fontsize=12.0,
        fontweight="bold",
        color=cInk,
        va="bottom",
        ha="left",
    )

    # Panel b: 8-node output and ring waveforms with headroom for readout strip
    axWave.set_xlim(-windowPs, 6.0)
    axWave.set_ylim(-0.14, 1.24)
    axWave.set_yticks([0.0, 0.3, 0.6, 0.9])
    axWave.axhline(0.0, color=cGrid, linewidth=0.60, zorder=0)
    axWave.axhline(vdd, color=cGrid, linestyle="--", linewidth=0.55, zorder=0)
    axWave.axvline(0.0, color=cGray, linestyle=":", linewidth=0.70, zorder=1)

    lineV3, = axWave.plot([], [], color=cSigGreen, linewidth=0.95, alpha=0.78, label=r"$v_3$", zorder=2)
    lineV1, = axWave.plot([], [], color=cSigBlue, linewidth=1.10, alpha=0.88, label=r"$v_1$", zorder=3)
    lineVout, = axWave.plot([], [], color=cSigRust, linewidth=1.65, label=r"$V_{\mathrm{out}}$", zorder=4)
    dotV3, = axWave.plot([], [], marker="o", color=cSigGreen, markersize=3.0, zorder=5)
    dotV1, = axWave.plot([], [], marker="o", color=cSigBlue, markersize=3.2, zorder=5)
    dotVout, = axWave.plot(
        [],
        [],
        marker="o",
        color=cSigRust,
        markersize=5.0,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.75,
        zorder=6,
    )

    axWave.legend(
        loc="upper left",
        bbox_to_anchor=(0.005, 0.992),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=cGrid,
        framealpha=1.0,
        fontsize=6.4,
        handlelength=1.4,
        columnspacing=0.9,
        borderpad=0.25,
    )
    regimeTagText = axWave.text(
        0.992,
        0.972,
        "",
        transform=axWave.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        fontweight="bold",
        color=cInk,
        bbox=dict(boxstyle="square,pad=0.25", facecolor=cTintCutoff, edgecolor=cGrid, linewidth=0.60),
        zorder=6,
    )
    metricsBoxText = axWave.text(
        0.50,
        0.865,
        "",
        transform=axWave.transAxes,
        ha="center",
        va="top",
        fontsize=6.35,
        color=cInk,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor=cGrid, linewidth=0.55),
        zorder=6,
    )
    axWave.set_xlabel("Time Relative to Live Sample (ps)", fontsize=7.6, labelpad=3.0)
    axWave.set_ylabel("Node Voltage (V)", fontsize=7.6, labelpad=2.5)
    axWave.set_title(
        "8-Node 16 nm FinFET Output & Ring Waveforms",
        fontsize=8.5,
        fontweight="bold",
        color=cInk,
        pad=9.0,
    )
    axWave.text(
        -0.125,
        1.075,
        "b",
        transform=axWave.transAxes,
        fontsize=12.0,
        fontweight="bold",
        color=cInk,
        va="bottom",
        ha="left",
    )

    # Panel c (upper): FM frequency-tuning curves for two eDRAM weights
    vMinPlot = float(uniqueStim[0]) - 0.015
    vMaxPlot = float(uniqueStim[-1]) + 0.015
    axFm.set_xlim(vMinPlot, vMaxPlot)
    axFm.set_ylim(-2.5, fAxisMax)
    axFm.axvspan(vMinPlot, vCutoffEdge, color=cTintCutoff, zorder=0)
    axFm.axvline(vCutoffEdge, color=cGray, linestyle="--", linewidth=0.60, zorder=0)
    axFm.axhline(0.0, color=cGrid, linewidth=0.55, zorder=0)

    axFm.plot(
        refStim,
        refFreqGhz,
        color=cSigGreen,
        linewidth=1.35,
        label=rf"$V_{{\mathrm{{dram}}}} = {vDramRef:.2f}$ V",
        zorder=2,
    )
    axFm.plot(
        uniqueStim,
        activeFreqGhz,
        color=cSigBlue,
        linewidth=1.70,
        label=rf"$V_{{\mathrm{{dram}}}} = {vDramActive:.2f}$ V",
        zorder=3,
    )
    crossV = axFm.axvline(uniqueStim[0], color=cMuted, linestyle="--", linewidth=0.70, zorder=3)
    crossH = axFm.axhline(0.0, color=cMuted, linestyle="--", linewidth=0.70, zorder=3)
    fmDot, = axFm.plot(
        [],
        [],
        marker="o",
        color=cSigRust,
        markersize=5.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.85,
        zorder=5,
    )
    axFm.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=cGrid,
        framealpha=1.0,
        fontsize=6.1,
        handlelength=1.4,
        borderpad=0.24,
    )
    axFm.text(
        0.5 * (vMinPlot + vCutoffEdge),
        0.08 * fAxisMax,
        "Off",
        ha="center",
        va="bottom",
        fontsize=5.7,
        color=cMuted,
    )
    axFm.set_xlabel(r"$V_{\mathrm{stim}}$ (V)", fontsize=7.3, labelpad=2.0)
    axFm.set_ylabel(r"$f_0$ (GHz)", fontsize=7.3, labelpad=2.5)
    axFm.set_title(
        "FM Tuning & Live Output Spectrum",
        fontsize=8.5,
        fontweight="bold",
        color=cInk,
        pad=9.0,
    )
    axFm.text(
        -0.16,
        1.12,
        "c",
        transform=axFm.transAxes,
        fontsize=12.0,
        fontweight="bold",
        color=cInk,
        va="bottom",
        ha="left",
    )

    # Panel c (lower): instantaneous Hann-windowed FFT amplitude track (no overlapping inset)
    axFft.set_xlim(0.0, maxFreqGhz)
    axFft.set_ylim(0.0, specYMax)
    axFft.set_xticks([0, 30, 60, 90, 120, 150])
    fftFill = Polygon(
        np.array([[0.0, 0.0], [maxFreqGhz, 0.0]]),
        closed=True,
        facecolor="#D7E4EE",
        edgecolor="none",
        zorder=1,
    )
    axFft.add_patch(fftFill)
    fftLine, = axFft.plot([], [], color=cSigBlue, linewidth=0.95, zorder=2)
    fftPeakLine = axFft.axvline(0.0, color=cSigRust, linestyle="--", linewidth=0.80, visible=False, zorder=3)
    fftPeakText = axFft.text(
        0.985,
        0.92,
        "",
        transform=axFft.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        color=cMuted,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=4,
    )
    axFft.set_xlabel("Frequency (GHz)", fontsize=7.2, labelpad=2.2)
    axFft.set_ylabel(r"$|V_{\mathrm{out}}|$ (V)", fontsize=7.0, labelpad=2.5)

    adaptiveMethod = getattr(getattr(Image, "Palette", Image), "ADAPTIVE", 1)
    noDither = getattr(getattr(Image, "Dither", Image), "NONE", 0)
    midFrameIdx = nFrames // 2
    rgbFrames: List = []

    for fIdx in range(nFrames):
        op = activePoints[int(inverseIdx[fIdx])]
        dtSec = float(op.tSec[1] - op.tSec[0])
        nWinSamples = max(10, int(round((windowPs * 1.0e-12) / max(dtSec, 1.0e-18))))
        nWinSamples = min(nWinSamples, len(op.tSec) - 1)

        kEnd, nCycle = selectPhaseAnchoredIndex(
            op=op,
            frameIdx=fIdx,
            nFrames=nFrames,
            nWinSamples=nWinSamples,
            cyclesPerLoop=4,
        )
        kStart = max(0, kEnd - nWinSamples)

        # Update Panel a (Clarke portrait orbit, trailing fade arc, and live dot)
        if nCycle >= 6 and op.freqGhz > 0.5:
            iOrb0 = max(0, kEnd - nCycle - 1)
            orbitLine.set_data(op.uAlpha[iOrb0 : kEnd + 1], op.uBeta[iOrb0 : kEnd + 1])
            nTrail = max(8, min(int(round(0.72 * nCycle)), kEnd))
            uATrail = op.uAlpha[kEnd - nTrail : kEnd + 1]
            uBTrail = op.uBeta[kEnd - nTrail : kEnd + 1]
            pts = np.column_stack([uATrail, uBTrail]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            fade = np.linspace(0.08, 1.0, len(segs)) ** 1.45
            trailCollection.set_segments(segs)
            trailCollection.set_color(blendHexToWhite(cSigRust, fade))
            trailCollection.set_linewidths(0.85 + 1.65 * fade)
            trailCollection.set_visible(True)
            rNow = float(np.mean(op.rClarke[iOrb0 : kEnd + 1]))
            clarkeRadiusText.set_text(rf"$\langle r \rangle = {rNow:.3f}$ V")
        else:
            orbitLine.set_data([], [])
            trailCollection.set_visible(False)
            trailCollection.set_segments([])
            rNow = float(op.rClarke[kEnd])
            stateTag = "fixed pt" if rNow < 0.04 else "dark osc."
            clarkeRadiusText.set_text(rf"$r = {rNow:.3f}$ V ({stateTag})")

        clarkeDot.set_data([float(op.uAlpha[kEnd])], [float(op.uBeta[kEnd])])

        # Update Panel b (sliding steady-state waveform window and live readout)
        tRelPs = (op.tSec[kStart : kEnd + 1] - op.tSec[kEnd]) * 1.0e12
        v1W = op.v1[kStart : kEnd + 1]
        v3W = op.v3[kStart : kEnd + 1]
        vOutW = op.vOut[kStart : kEnd + 1]
        lineV3.set_data(tRelPs, v3W)
        lineV1.set_data(tRelPs, v1W)
        lineVout.set_data(tRelPs, vOutW)
        dotV3.set_data([0.0], [float(v3W[-1])])
        dotV1.set_data([0.0], [float(v1W[-1])])
        dotVout.set_data([0.0], [float(vOutW[-1])])

        rPeak = float(np.max(op.rClarke[kStart : kEnd + 1]))
        regLabel, regBg, regInk = classifyRegime(op.freqGhz, rPeak)
        regimeTagText.set_text(regLabel)
        regimeTagText.set_color(regInk)
        regimeTagText.get_bbox_patch().set_facecolor(regBg)

        epsStr = f"{op.epsFj:.2f} fJ" if np.isfinite(op.epsFj) else "--"
        metricsBoxText.set_text(
            f"$V_{{\\mathrm{{stim}}}}$={op.vStim:.2f} V  |  "
            f"$V_{{\\mathrm{{dram}}}}$={op.vDram:.2f} V  |  "
            f"$f_0$={op.freqGhz:.1f} GHz  |  "
            f"$E$/spike={epsStr}"
        )

        # Update Panel c (FM tracking crosshair and FFT track)
        crossV.set_xdata([op.vStim, op.vStim])
        crossH.set_ydata([op.freqGhz, op.freqGhz])
        fmDot.set_data([op.vStim], [op.freqGhz])

        sFreq = op.specFreqGhz
        sAmp = op.specAmpV
        fftLine.set_data(sFreq, sAmp)
        polyXy = np.empty((len(sFreq) + 2, 2), dtype=np.float64)
        polyXy[0] = (sFreq[0], 0.0)
        polyXy[1:-1, 0] = sFreq
        polyXy[1:-1, 1] = sAmp
        polyXy[-1] = (sFreq[-1], 0.0)
        fftFill.set_xy(polyXy)

        if op.freqGhz > 0.5 and op.freqGhz <= maxFreqGhz:
            fftPeakLine.set_xdata([op.freqGhz, op.freqGhz])
            fftPeakLine.set_visible(True)
            harmLabel = f"$f_0$ = {op.freqGhz:.1f} GHz"
            if 2.0 * op.freqGhz <= maxFreqGhz:
                harmLabel += f", $2f_0$ = {2.0 * op.freqGhz:.1f} GHz"
            fftPeakText.set_text(harmLabel)
            fftPeakText.set_color(cInk)
        else:
            fftPeakLine.set_visible(False)
            fftPeakText.set_text("Quiescent (0 GHz)")
            fftPeakText.set_color(cMuted)

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgbCopy = np.ascontiguousarray(rgba[:, :, :3])
        img = Image.fromarray(rgbCopy, mode="RGB")
        rgbFrames.append(img)

        if previewPng is not None and fIdx == midFrameIdx:
            previewPng.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(previewPng, dpi=max(dpi, 180), facecolor="#FFFFFF")

    plt.close(fig)

    # Quantize all frames against one shared adaptive palette so neutral tints stay flicker-free.
    sampleIndices = sorted({0, nFrames // 5, nFrames // 3, midFrameIdx})
    sampleStrip = np.vstack([np.asarray(rgbFrames[i]) for i in sampleIndices])
    masterPalette = Image.fromarray(sampleStrip, mode="RGB").quantize(
        colors=128,
        method=adaptiveMethod,
        dither=noDither,
    )
    pilFrames = [
        frame.quantize(palette=masterPalette, dither=noDither)
        for frame in rgbFrames
    ]

    outPath.parent.mkdir(parents=True, exist_ok=True)
    durationMs = max(20, int(round(1000.0 / max(fps, 1))))
    pilFrames[0].save(
        outPath,
        format="GIF",
        save_all=True,
        append_images=pilFrames[1:],
        optimize=True,
        duration=durationMs,
        loop=0,
        disposal=2,
    )

    sizeMb = outPath.stat().st_size / (1024.0 * 1024.0)
    return float(sizeMb)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parseArgs(argv)
    tStart = time.perf_counter()

    nFrames = args.frames
    dpi = args.dpi
    if args.fast:
        nFrames = min(nFrames, 24)
        dpi = min(dpi, 96)
        tStop = 1.8e-9
        tSettle = 0.7e-9
        tKeep = 0.9e-9
        nRefPts = 17
    else:
        tStop = 3.0e-9
        tSettle = 1.0e-9
        tKeep = 1.2e-9
        nRefPts = 29

    minKeep = (max(args.windowPs, 20.0) * 1.0e-12) * 1.6 + 0.3e-9
    tKeep = max(tKeep, minKeep)
    tStop = max(tStop, tSettle + tKeep)

    if args.backend == "auto":
        backend = "numba" if hasNumba else "numpy"
    elif args.backend == "numba" and not hasNumba:
        print("Numba is unavailable in this environment; falling back to numpy backend.")
        backend = "numpy"
    else:
        backend = args.backend

    method = args.method
    if method == "rk4":
        # Deep-triode M7 discharge RC is ~23 fs at VDD = 0.90 V; clamp dt for explicit stability.
        dt = 0.05e-12
        recordStride = 5
    else:
        dt = 0.25e-12
        recordStride = 2 if args.fast else 1

    vdd = 0.90
    vbias = 0.50
    vDramActive = 0.85
    vDramRef = 0.65
    maxFreqGhz = 150.0

    frameStim, uniqueStim, inverseIdx = buildSweepSchedule(
        nFrames=nFrames,
        vMin=0.22,
        vMax=0.90,
    )
    refStim = np.linspace(0.22, 0.90, nRefPts, dtype=np.float64)

    print(
        f"Simulating {len(uniqueStim)} active + {len(refStim)} reference "
        f"8-node 16nmFINFET ODE trajectories "
        f"(backend={backend}, method={method}, dt={dt * 1e12:.2f} ps, tStop={tStop * 1e9:.1f} ns)..."
    )
    activePoints, refFreqGhz = simulateOperatingSweeps(
        uniqueStim=uniqueStim,
        refStim=refStim,
        vdd=vdd,
        vbias=vbias,
        vDramActive=vDramActive,
        vDramRef=vDramRef,
        tStop=tStop,
        tSettle=tSettle,
        tKeep=tKeep,
        dt=dt,
        recordStride=recordStride,
        backend=backend,
        method=method,
        maxFreqGhz=maxFreqGhz,
    )
    tSim = time.perf_counter() - tStart
    peakFreq = max(op.freqGhz for op in activePoints)
    print(f"ODE sweep completed in {tSim:.2f} s (peak f0 = {peakFreq:.2f} GHz at Vdram = {vDramActive:.2f} V).")

    outPath = Path(args.outPath)
    previewPath = Path(args.previewPng) if args.previewPng else None
    print(f"Rendering {nFrames} frames at {args.fps} fps, {dpi} dpi to {outPath}...")
    sizeMb = renderHeroGif(
        outPath=outPath,
        frameStim=frameStim,
        uniqueStim=uniqueStim,
        inverseIdx=inverseIdx,
        activePoints=activePoints,
        refStim=refStim,
        refFreqGhz=refFreqGhz,
        vdd=vdd,
        vbias=vbias,
        vDramActive=vDramActive,
        vDramRef=vDramRef,
        windowPs=args.windowPs,
        fps=args.fps,
        dpi=dpi,
        maxFreqGhz=maxFreqGhz,
        previewPng=previewPath,
    )

    elapsed = time.perf_counter() - tStart
    status = "PASS" if sizeMb <= maxGifSizeMb else "WARN"
    print(
        f"Saved {outPath} ({sizeMb:.2f} MB; {status} vs. {maxGifSizeMb:.1f} MB target) "
        f"in {elapsed:.2f} s total."
    )
    if previewPath is not None:
        print(f"Saved static middle-frame preview to {previewPath}.")


if __name__ == "__main__":
    main()
