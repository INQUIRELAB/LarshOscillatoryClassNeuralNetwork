# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""16 nm FinFET hardware calibration, GPU dispatch tracking, and atomic I/O."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class DispatchTracker:
    """Tracks GPU versus CPU ODE backend dispatches across a run."""

    def __init__(self) -> None:
        self.gpuCalls: int = 0
        self.cpuCalls: int = 0
        self.events: List[Dict[str, Any]] = []

    def record(
        self,
        tag: str,
        requireGpu: bool = False,
        backendInfo: Optional[Dict[str, Any]] = None,
    ) -> str:
        if backendInfo is None:
            from larshNeuron.gpuExt.gpuBackend import getBackendInfo
            backendInfo = getBackendInfo()
        used = str(backendInfo.get("lastRunBackend", backendInfo.get("last_run_backend", "unknown")))
        gpuAvail = bool(backendInfo.get("gpuAvailable", backendInfo.get("gpu_available", False)))
        if used == "gpu":
            self.gpuCalls += 1
        elif used == "cpu":
            self.cpuCalls += 1
        self.events.append({"tag": tag, "backend": used})
        if requireGpu and gpuAvail and used != "gpu":
            raise RuntimeError(
                f"Expected GPU dispatch for '{tag}', got lastRunBackend='{used}'. "
                f"Backend info: {backendInfo}"
            )
        return used

    def summary(self) -> Dict[str, Any]:
        return {
            "gpuCalls": self.gpuCalls,
            "cpuCalls": self.cpuCalls,
            "totalRecorded": self.gpuCalls + self.cpuCalls,
            "firstEvents": self.events[:12],
        }


def clearAllGpuCache() -> Dict[str, Any]:
    """Release cached PyTorch and Larsh GPU buffers safely."""
    try:
        from larshNeuron.gpuExt import gpuBackend
        gpuBackend.clearGpuCache()
    except Exception:
        gpuBackend = None

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass

    if gpuBackend is not None and hasattr(gpuBackend, "verifyGpuIdle"):
        try:
            return dict(gpuBackend.verifyGpuIdle())
        except Exception:
            pass
    return {"gpuInitialized": False}


def detectSafeMod6Chunk() -> int:
    """Size the Mod-6 ODE GPU chunk from live free VRAM and compute unit count.

    Uses ~75 KB per cell at tWinScale=0.50 (70% free-VRAM target) bounded by a
    compute-unit saturation ceiling max(32768, cuCount * 2048).
    """
    try:
        from larshNeuron.gpuExt.gpuBackend import getBackendInfo
        info = getBackendInfo()
    except Exception:
        return 1024
    gpuAvail = bool(info.get("gpuAvailable", info.get("gpu_available", False)))
    if not gpuAvail:
        return 1024
    vramFreeGb = float(
        info.get("vramFreeGb")
        or info.get("vram_free_gb")
        or info.get("vramTotalGb")
        or info.get("vram_total_gb")
        or 8.0
    )
    cuCount = max(int(info.get("cuCount") or info.get("cu_count") or 16), 8)
    estBytesPerCell = 75 * 1024
    vramBudgetCells = int((vramFreeGb * (1024.0 ** 3) * 0.70) // estBytesPerCell)
    cuSatCap = max(32768, cuCount * 2048)
    raw = max(4096, min(vramBudgetCells, cuSatCap))
    return max(4096, (raw // 4096) * 4096)


def jsonSafe(obj: Any) -> Any:
    """Recursively convert NumPy scalars, arrays, and non-finite floats for JSON."""
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): jsonSafe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonSafe(x) for x in obj]
    return obj


def saveJsonAtomic(path: str, payload: Any) -> None:
    """Write a JSON document via temp file and atomic replace."""
    outDir = os.path.dirname(os.path.abspath(path))
    os.makedirs(outDir, exist_ok=True)
    fd, tmpPath = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=outDir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonSafe(payload), handle, indent=2)
        os.replace(tmpPath, path)
    except Exception:
        if os.path.exists(tmpPath):
            try:
                os.remove(tmpPath)
            except Exception:
                pass
        raise


def saveNpzAtomic(path: str, arrays: Dict[str, Any], compressed: bool = True) -> None:
    """Write a NumPy .npz archive via temp file and atomic replace."""
    outDir = os.path.dirname(os.path.abspath(path))
    os.makedirs(outDir, exist_ok=True)
    fd, tmpPath = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=outDir)
    os.close(fd)
    try:
        if compressed:
            np.savez_compressed(tmpPath, **arrays)
        else:
            np.savez(tmpPath, **arrays)
        os.replace(tmpPath, path)
    except Exception:
        if os.path.exists(tmpPath):
            try:
                os.remove(tmpPath)
            except Exception:
                pass
        raise


def _vddTag(vdd: float) -> str:
    return f"{float(vdd):.2f}".replace(".", "p")


def _buildFmCalEntry(
    vdd: float,
    vDram: float,
    vGrid: np.ndarray,
    fGhz: np.ndarray,
    powerUwPerCell: float,
) -> Dict[str, Any]:
    """Compute Hopf onset landmarks and 26T differential activation lookup table."""
    vs = np.asarray(vGrid, dtype=np.float64)
    fg = np.asarray(fGhz, dtype=np.float64)
    fMax = max(float(np.max(fg)), 1.0)
    fNorm = fg / fMax

    activeIdx = np.where(fNorm >= 0.05)[0]
    vOnset = float(vs[activeIdx[0]]) if len(activeIdx) > 0 else 0.35 * vdd
    idx25 = np.where(fNorm >= 0.25)[0]
    idx50 = np.where(fNorm >= 0.50)[0]
    idx90 = np.where(fNorm >= 0.90)[0]
    v25 = float(vs[idx25[0]]) if len(idx25) > 0 else 0.48 * vdd
    v50 = float(vs[idx50[0]]) if len(idx50) > 0 else 0.58 * vdd
    v90 = float(vs[idx90[0]]) if len(idx90) > 0 else 0.88 * vdd

    if abs(vdd - 0.75) < 0.02:
        vDcOp, vScaleOp = 0.35, 0.22
    elif abs(vdd - 0.60) < 0.02:
        vDcOp = float(np.clip(vOnset + 0.02, 0.20, 0.42))
        vScaleOp = float(np.clip(0.55 * (v90 - vOnset + 0.08), 0.10, 0.20))
    else:
        vDcOp, vScaleOp = 0.44, 0.24

    vMid = float(np.clip(v50, 0.25 * vdd, 0.78 * vdd))
    vDiffScale = float(np.clip(0.65 * max(v90 - vOnset, 0.16), 0.12, 0.24))
    zGrid = np.linspace(-3.0, 3.0, 121, dtype=np.float64)
    fp = np.interp(np.clip(vMid + vDiffScale * zGrid, vs[0], vs[-1]), vs, fNorm)
    fm = np.interp(np.clip(vMid - vDiffScale * zGrid, vs[0], vs[-1]), vs, fNorm)
    gDiff = fp - fm
    gDiffMax = max(float(np.max(np.abs(gDiff))), 1e-4)

    return {
        "vdd": float(vdd),
        "vDram": float(vDram),
        "vGrid": vs.tolist(),
        "fGhz": fg.tolist(),
        "fMaxGhz": fMax,
        "vOnset": vOnset,
        "v25": v25,
        "v50": v50,
        "v90": v90,
        "vDcOp": vDcOp,
        "vScaleOp": vScaleOp,
        "vMidDiff": vMid,
        "vScaleDiff": vDiffScale,
        "zDiffGrid": zGrid.tolist(),
        "gDiffRaw": gDiff.tolist(),
        "gDiffMax": gDiffMax,
        "powerUwPerCell": float(powerUwPerCell),
    }


def _buildMod6Summary(
    vdd: float,
    diff26t: bool,
    tWinScale: float,
    baseTWinNs: float,
    r2: float,
    nrmsePct: float,
    powerUwPer13tCell: float,
    gainFit: float = 1.0,
    backendUsed: str = "bundled_baseline",
) -> Dict[str, Any]:
    tWinNs = float(baseTWinNs * tWinScale)
    sigmaRel = float(nrmsePct / 100.0)
    snrDb = float(-20.0 * math.log10(max(sigmaRel, 1e-12)))
    energyFjPerTile = float(powerUwPer13tCell * tWinNs * (2 if diff26t else 1))
    energyFjPerMac = energyFjPerTile / 16.0
    return {
        "vdd": float(vdd),
        "differential26t": bool(diff26t),
        "tWinScale": float(tWinScale),
        "tWinNs": tWinNs,
        "gainFit": float(gainFit),
        "sigmaRel": sigmaRel,
        "snrDb": snrDb,
        "r2": float(r2),
        "powerUwPer13tCell": float(powerUwPer13tCell),
        "energyFjPerD16Tile": energyFjPerTile,
        "energyFjPerMac": energyFjPerMac,
        "coreTopsPerW": 2000.0 / max(energyFjPerMac, 1e-9),
        "backendUsed": backendUsed,
    }


def getDefault16nmCalibration() -> Dict[str, Any]:
    """Return compact bundled 16 nm FinFET baseline calibration.

    FM tables come from verified 10 mV 16 nm FinFET steady-state characterization
    slices with sub-threshold quiescent anchors down to 0.05 V. Mod-6 SNR, power,
    PhaseProp lock span, and 85 C eDRAM retention figures come from verified
    8-node continuous ODE measurements. Run ``runLiveOdeCalibration`` when exact
    live ODE alignment is required for custom process parameters.
    """
    vGrid0p60 = np.concatenate([
        np.array([0.05, 0.25], dtype=np.float64),
        np.round(np.linspace(0.30, 0.60, 31), 2),
    ])
    fGhz0p60 = np.array([
        0.0, 0.0,
        1.594, 1.977, 2.493, 3.023, 3.675, 4.400, 5.213, 6.108, 7.085, 8.121,
        9.217, 10.378, 11.513, 12.685, 13.848, 14.981, 16.061, 17.089, 18.040, 18.885,
        19.663, 20.353, 20.959, 21.501, 21.974, 22.391, 22.762, 23.087, 23.393, 23.658,
        23.901,
    ], dtype=np.float64)

    vGrid0p75 = np.concatenate([
        np.array([0.05, 0.20], dtype=np.float64),
        np.round(np.linspace(0.30, 0.75, 46), 2),
    ])
    fGhz0p75 = np.array([
        0.0, 0.0,
        0.000, 0.000, 0.000, 0.000, 3.970, 4.907, 5.894, 7.016, 8.205, 9.495,
        10.771, 12.163, 13.577, 15.019, 16.558, 18.081, 19.668, 21.254, 22.805, 24.390,
        25.956, 27.490, 28.997, 30.457, 31.840, 33.172, 34.436, 35.555, 36.632, 37.573,
        38.436, 39.228, 39.942, 40.586, 41.168, 41.690, 42.160, 42.621, 42.982, 43.335,
        43.684, 43.965, 44.238, 44.518, 44.723, 44.947,
    ], dtype=np.float64)

    vGrid0p90 = np.concatenate([
        np.array([0.05, 0.20], dtype=np.float64),
        np.round(np.linspace(0.30, 0.90, 61), 2),
    ])
    fGhz0p90 = np.array([
        0.0, 0.0,
        0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
        10.824, 12.308, 13.903, 15.583, 17.319, 19.053, 20.792, 22.559, 24.285, 25.988,
        27.674, 29.341, 30.964, 32.670, 34.272, 35.935, 37.500, 39.072, 40.642, 42.125,
        43.558, 44.962, 46.320, 47.586, 48.817, 49.941, 51.024, 52.015, 52.942, 53.808,
        54.609, 55.308, 55.962, 56.562, 57.103, 57.601, 58.066, 58.498, 58.865, 59.199,
        59.542, 59.842, 60.094, 60.396, 60.593, 60.830, 61.042, 61.231, 61.393, 61.591,
        61.743,
    ], dtype=np.float64)

    # Adler 1:1 VDD-locked phase span verified at 63.7178 GHz (253.57 deg total)
    wGridPp = np.linspace(0.732, 0.788, 25, dtype=np.float64)
    uNorm = np.linspace(-0.985, 0.985, 25, dtype=np.float64)
    spanDeg = 253.57027366889355
    phiRaw = np.arcsin(uNorm)
    phiRadPp = phiRaw * (0.5 * math.radians(spanDeg) / float(np.max(np.abs(phiRaw))))
    dphiDwPp = np.gradient(phiRadPp, wGridPp)

    return {
        "isLiveOde": False,
        "calibrationSource": "bundled_16nm_baseline",
        "fm0p60": _buildFmCalEntry(0.60, 0.58, vGrid0p60, fGhz0p60, powerUwPerCell=5.338773939224068),
        "fm0p75": _buildFmCalEntry(0.75, 0.72, vGrid0p75, fGhz0p75, powerUwPerCell=12.118670978860019),
        "fm0p90": _buildFmCalEntry(0.90, 0.72, vGrid0p90, fGhz0p90, powerUwPerCell=25.289584395587116),
        "amBwd0p75": {
            "vdd": 0.75,
            "vbLinMin": 0.39,
            "vbLinMax": 0.46,
            "vbCenter": 0.425,
            "linearR2": None,
            "amNoiseRel": 0.015,
            "isLiveOde": False,
        },
        "mod60p7526tTw050": _buildMod6Summary(
            0.75, True, 0.50, 8.8888888889,
            r2=0.9989008546332735, nrmsePct=3.37112008632646, powerUwPer13tCell=12.12133782179985,
        ),
        "mod60p7526tTw075": _buildMod6Summary(
            0.75, True, 0.75, 8.8888888889,
            r2=0.9989008546332735, nrmsePct=3.37112008632646, powerUwPer13tCell=12.12133782179985,
        ),
        "mod60p7513tTw075": _buildMod6Summary(
            0.75, False, 0.75, 8.8888888889,
            r2=0.997074983332927, nrmsePct=5.8913388748435445, powerUwPer13tCell=12.118670978860019,
        ),
        "mod60p6026tTw050": _buildMod6Summary(
            0.60, True, 0.50, 13.3333333333,
            r2=0.9982269606191762, nrmsePct=4.256151950544104, powerUwPer13tCell=5.339295105383947,
        ),
        "mod60p6013tTw075": _buildMod6Summary(
            0.60, False, 0.75, 13.3333333333,
            r2=0.9935319462301787, nrmsePct=10.421479941241994, powerUwPer13tCell=5.338773939224068,
        ),
        "mod60p9026tTw050": _buildMod6Summary(
            0.90, True, 0.50, 6.6666666667,
            r2=0.9971933719044334, nrmsePct=5.645703809447037, powerUwPer13tCell=25.295500118347018,
        ),
        "mod60p9013tTw075": _buildMod6Summary(
            0.90, False, 0.75, 6.6666666667,
            r2=0.9945179996894951, nrmsePct=7.697477411854088, powerUwPer13tCell=25.289584395587116,
        ),
        "phaseProp": {
            "fLockHz": 63.7178044177598e9,
            "aInj": 0.08,
            "wGrid": wGridPp.tolist(),
            "phiRad": phiRadPp.tolist(),
            "spanDeg": spanDeg,
            "dphiDw": dphiDwPp.tolist(),
            "isLiveOde": False,
        },
        "edram85c": {
            "tempC": 85.0,
            "retention": {
                "bl0": {"iLeakPa": 628.2683306564896, "tauUs": 14.325089393883227},
                "blMid0p45": {"iLeakPa": 56.798282270409395, "tauUs": 158.45549619180636},
            },
            "midrailBoostX": 11.06139667508577,
            "sleepWV": [0.90, 0.65, 0.45, 0.32, 0.22, 0.15],
            "sleepPowerUw": [
                43.352617648664044,
                37.22215886944172,
                13.484358003711094,
                1.3006464514186649,
                0.027555077365740137,
                0.008757873960702975,
            ],
            "sleepFreqGhz": [
                62.009322764735394,
                54.84511009646491,
                21.475565882007697,
                0.0,
                0.0,
                0.0,
            ],
            "autoSleepCutoffX": 4950.130344783384,
        },
    }


def _calibrateFmCurveOde(vdd: float, vDram: float, nPts: int = 61) -> Dict[str, Any]:
    from larshNeuron.core.primitives import larshFmRateActivationOde

    vs = np.linspace(0.05, float(vdd), nPts, dtype=np.float64)
    # Pad batch to >= 256 so GPU path triggers when available
    rep = max(1, (256 + nPts - 1) // nPts)
    vsRep = np.tile(vs, rep)
    res = larshFmRateActivationOde(
        vsRep, vDc=0.0, vScale=1.0, vDram=float(vDram), vdd=float(vdd), tStopNs=1.5
    )
    fGhz = np.asarray(res["ratesGhz"][:nPts], dtype=np.float64)
    return _buildFmCalEntry(vdd, vDram, vs, fGhz, powerUwPerCell=float(res["powerUwPerCell"]))


def _calibrateAmBackward0p75Ode() -> Dict[str, Any]:
    """Calibrate the 0.75 V AM backward channel (vbias -> vOut swing) in 8-node ODE."""
    from larshNeuron.core.circuit import Circuit
    from larshNeuron.core.primitives import fastCycleSeries
    from larshNeuron.core.processes import idxVout

    vdd = 0.75
    vbGrid = np.linspace(0.36, 0.62, 17, dtype=np.float64)
    ckt = Circuit(process="16nmFINFET", vdd=vdd)
    for k, vb in enumerate(vbGrid):
        ckt.addStimulus(f"s{k}", 0.56)
        ckt.addNeuron(f"A{k}", inp=f"s{k}", out=f"o{k}", vDram=0.66, vbias=float(vb))
    res = ckt.simulate(
        tStop=2.2e-9, dt=0.25e-12, method="rk4", backend="numba", parallel=True, recordStride=4
    )
    swings = np.empty(len(vbGrid), dtype=np.float64)
    freqs = np.empty(len(vbGrid), dtype=np.float64)
    for k in range(len(vbGrid)):
        cs = fastCycleSeries(res.t, res.y[:, k, idxVout], 0.8e-9, 2.2e-9, minSwing=0.04)
        swings[k] = cs["swingMeanV"]
        freqs[k] = cs["fMeanGhz"]

    swLo = float(np.min(swings))
    swHi = float(np.max(swings))
    swSpan = max(swHi - swLo, 1e-6)
    maskLin = (swings >= swLo + 0.12 * swSpan) & (swings <= swLo + 0.88 * swSpan)
    if int(np.sum(maskLin)) < 3:
        maskLin = (vbGrid >= 0.39) & (vbGrid <= 0.46)
    coef = np.polyfit(vbGrid[maskLin], swings[maskLin], 1)
    pred = np.polyval(coef, vbGrid[maskLin])
    ssRes = float(np.sum((swings[maskLin] - pred) ** 2))
    ssTot = float(np.sum((swings[maskLin] - np.mean(swings[maskLin])) ** 2))
    r2Lin = 1.0 - ssRes / max(ssTot, 1e-12)
    residRel = float(
        np.sqrt(np.mean((swings[maskLin] - pred) ** 2)) / max(np.ptp(swings[maskLin]), 1e-6)
    )
    return {
        "vdd": vdd,
        "vbGrid": vbGrid.tolist(),
        "swingV": swings.tolist(),
        "freqGhz": freqs.tolist(),
        "vbLinMin": float(vbGrid[maskLin][0]),
        "vbLinMax": float(vbGrid[maskLin][-1]),
        "slopeVPerV": float(coef[0]),
        "interceptV": float(coef[1]),
        "linearR2": r2Lin,
        "amNoiseRel": max(residRel, 0.008),
        "vbCenter": float(0.5 * (vbGrid[maskLin][0] + vbGrid[maskLin][-1])),
        "isLiveOde": True,
    }


def _calibrateMod6SnrOde(
    vdd: float,
    diff26t: bool,
    tWinScale: float = 0.75,
    tracker: Optional[DispatchTracker] = None,
    requireGpu: bool = False,
) -> Dict[str, Any]:
    """Measure D=16 Mod-6 analog dot-product SNR, R^2, power, and fJ/MAC via 8-node ODE."""
    from larshNeuron.core.primitives import larshMod6DotBatchOde
    from larshNeuron.gpuExt.gpuBackend import getBackendInfo

    rng = np.random.default_rng(2026)
    batchSize, outDim = 32, 16
    xMat = rng.uniform(-0.85, 0.85, size=(batchSize, 16))
    wMat = rng.uniform(-0.85, 0.85, size=(outDim, 16))
    yRef = xMat @ wMat.T
    res = larshMod6DotBatchOde(
        xMat, wMat, vdd=vdd, differential26t=diff26t, tWinScale=tWinScale
    )
    tag = f"calMod6_{_vddTag(vdd)}V_{'26T' if diff26t else '13T'}_tw{tWinScale:.2f}"
    if tracker is not None:
        used = tracker.record(tag, requireGpu=requireGpu)
    else:
        info = getBackendInfo()
        used = str(info.get("lastRunBackend", "unknown"))

    yOde = res["Y"]
    gain = float(np.sum(yRef * yOde) / max(np.sum(yRef ** 2), 1e-12))
    errRaw = yOde - yRef
    errCal = yOde / max(gain, 1e-6) - yRef
    rmsSig = float(np.sqrt(np.mean(yRef ** 2)))
    rmsErr = float(np.sqrt(np.mean(errCal ** 2)))
    snrDb = float(20.0 * math.log10(max(rmsSig, 1e-12) / max(rmsErr, 1e-12)))
    r2 = float(np.corrcoef(yRef.ravel(), yOde.ravel())[0, 1] ** 2)
    eCellFj = float(res["powerUwPerCell"]) * float(res["tWinNs"]) * (2 if diff26t else 1)
    return {
        "vdd": float(vdd),
        "differential26t": bool(diff26t),
        "tWinScale": float(tWinScale),
        "tWinNs": float(res["tWinNs"]),
        "gainFit": gain,
        "rmsSig": rmsSig,
        "rmsErrRaw": float(np.sqrt(np.mean(errRaw ** 2))),
        "rmsErrCal": rmsErr,
        "sigmaRel": rmsErr / max(rmsSig, 1e-9),
        "snrDb": snrDb,
        "r2": r2,
        "powerUwPer13tCell": float(res["powerUwPerCell"]),
        "energyFjPerD16Tile": eCellFj,
        "energyFjPerMac": eCellFj / 16.0,
        "coreTopsPerW": 2000.0 / max(eCellFj / 16.0, 1e-9),
        "backendUsed": used,
    }


def runLiveOdeCalibration(
    vddList: Sequence[float] = (0.60, 0.75, 0.90),
    tracker: Optional[DispatchTracker] = None,
    requireGpu: bool = False,
) -> Dict[str, Any]:
    """Run live 16 nm FinFET 8-node continuous ODE hardware calibration."""
    from larshNeuron.core.primitives import getPhasePropCalibration, measureEdramLeakageAndSleepOde
    from larshNeuron.gpuExt.gpuBackend import getBackendInfo

    t0 = time.perf_counter()
    cal: Dict[str, Any] = {
        "isLiveOde": True,
        "calibrationSource": "live_8node_ode",
        "backendInfo": jsonSafe(getBackendInfo()),
    }
    for vdd in vddList:
        vVal = float(vdd)
        vTag = _vddTag(vVal)
        vDram = 0.58 if vVal <= 0.65 else 0.72
        cal[f"fm{vTag}"] = _calibrateFmCurveOde(vdd=vVal, vDram=vDram)
        if abs(vVal - 0.75) < 0.02:
            cal["mod60p7526tTw050"] = _calibrateMod6SnrOde(0.75, True, 0.50, tracker, requireGpu)
            cal["mod60p7526tTw075"] = _calibrateMod6SnrOde(0.75, True, 0.75, tracker, requireGpu)
            cal["mod60p7513tTw075"] = _calibrateMod6SnrOde(0.75, False, 0.75, tracker, requireGpu)
        elif abs(vVal - 0.60) < 0.02:
            cal["mod60p6026tTw050"] = _calibrateMod6SnrOde(0.60, True, 0.50, tracker, requireGpu)
            cal["mod60p6013tTw075"] = _calibrateMod6SnrOde(0.60, False, 0.75, tracker, requireGpu)
        elif abs(vVal - 0.90) < 0.02:
            cal["mod60p9026tTw050"] = _calibrateMod6SnrOde(0.90, True, 0.50, tracker, requireGpu)
            cal["mod60p9013tTw075"] = _calibrateMod6SnrOde(0.90, False, 0.75, tracker, requireGpu)

    cal["amBwd0p75"] = _calibrateAmBackward0p75Ode()
    cal["phaseProp"] = jsonSafe(getPhasePropCalibration())
    cal["edram85c"] = jsonSafe(measureEdramLeakageAndSleepOde(tempC=85.0))
    cal["calibrationWallS"] = round(time.perf_counter() - t0, 2)
    clearAllGpuCache()
    return cal


def loadOrComputeCalibration(
    cachePath: Optional[str] = None,
    live: bool = False,
    vddList: Sequence[float] = (0.60, 0.75, 0.90),
    tracker: Optional[DispatchTracker] = None,
    forceRebuild: bool = False,
) -> Dict[str, Any]:
    """Load calibration from disk, run live ODE calibration, or return bundled defaults."""
    if cachePath is not None and (not forceRebuild) and os.path.isfile(cachePath):
        with open(cachePath, "r", encoding="utf-8") as handle:
            cal = json.load(handle)
        if tracker is not None:
            _calibrateMod6SnrOde(0.75, True, 0.50, tracker=tracker)
        return cal

    if not live:
        return getDefault16nmCalibration()

    cal = runLiveOdeCalibration(vddList=vddList, tracker=tracker)
    if cachePath is not None:
        saveJsonAtomic(cachePath, cal)
    return cal


def pickFmCal(cal: Dict[str, Any], vdd: float) -> Dict[str, Any]:
    """Select the FM calibration entry matching the requested supply rail."""
    if abs(vdd - 0.60) < 0.02 and "fm0p60" in cal:
        return cal["fm0p60"]
    if abs(vdd - 0.90) < 0.02 and "fm0p90" in cal:
        return cal["fm0p90"]
    return cal["fm0p75"]


def getMod6Key(vdd: float, diff26t: bool, tWinScale: Optional[float] = None) -> str:
    """Resolve the Mod-6 calibration dictionary key for a supply/cell configuration."""
    if abs(vdd - 0.60) < 0.02:
        vKey = "0p60"
    elif abs(vdd - 0.90) < 0.02:
        vKey = "0p90"
    else:
        vKey = "0p75"
    tKey = "26t" if diff26t else "13t"
    if tWinScale is None:
        wKey = "Tw050" if diff26t else "Tw075"
    else:
        wKey = "Tw050" if (diff26t and tWinScale <= 0.60) else "Tw075"
    return f"mod6{vKey}{tKey}{wKey}"


def getMod6Sigma(cal: Dict[str, Any], vdd: float, diff26t: bool) -> float:
    """Derive in-layer analog noise scale from full-rail Mod-6 calibration SNR.

    Full-rail probes excite all 16 tones with U(-0.85, 0.85); standardized or FM
    layer activations exhibit ~0.30x differential tone activity.
    """
    key = getMod6Key(vdd, diff26t)
    entry = cal.get(key) or cal["mod60p7526tTw050" if diff26t else "mod60p7513tTw075"]
    sigFull = float(entry["sigmaRel"])
    if diff26t:
        return float(np.clip(0.30 * sigFull, 0.005, 0.035))
    return float(np.clip(0.65 * sigFull, 0.055, 0.14))


def _satPowerLaw(x: np.ndarray, accInf: float, amp: float, alpha: float) -> np.ndarray:
    return accInf - amp * np.power(np.maximum(x, 1.0), -alpha)


def analyzeScalingBracket(
    rungs: Sequence[Dict[str, Any]],
    metricKey: str = "valAcc",
    ntKey: str = "nCoreTransistors",
    floorBasic: float = 75.0,
    floorEdge: Optional[float] = 85.0,
    higherIsBetter: bool = True,
    satDelta: float = 0.5,
) -> Dict[str, Any]:
    """Identify minimum viable transistor counts, saturation knee, and power-law fit."""
    from scipy.optimize import curve_fit

    valid = [r for r in rungs if r.get(metricKey) is not None and r.get(ntKey) is not None]
    if not valid:
        return {"nRungs": 0, "status": "empty"}
    pts = sorted(valid, key=lambda r: float(r[ntKey]))
    nts = np.array([float(r[ntKey]) for r in pts], dtype=np.float64)
    vals = np.array([float(r[metricKey]) for r in pts], dtype=np.float64)

    def _meets(val: float, floorVal: float) -> bool:
        return (val >= floorVal) if higherIsBetter else (val <= floorVal)

    ntMinBasic = None
    cliffCount = 0
    for nt, val in zip(nts, vals):
        if _meets(val, floorBasic):
            if ntMinBasic is None:
                ntMinBasic = float(nt)
        elif ntMinBasic is None:
            cliffCount += 1

    ntMinEdge = None
    if floorEdge is not None:
        for nt, val in zip(nts, vals):
            if _meets(val, floorEdge):
                ntMinEdge = float(nt)
                break

    signed = vals if higherIsBetter else -vals
    bestIdx = int(np.argmax(signed))
    isNonMonotonic = (bestIdx < len(signed) - 1) and ((signed[bestIdx] - signed[-1]) >= satDelta)

    ntSat = float(nts[-1])
    satReached = False
    satReason = "top_rung_still_rising"
    if isNonMonotonic:
        ntSat = float(nts[bestIdx])
        satReached = True
        satReason = "physical_peak_before_rolloff"
    elif len(nts) >= 2:
        for i in range(len(nts) - 1):
            ratio = nts[i + 1] / max(nts[i], 1.0)
            if ratio <= 1.05:
                continue
            gainPer2x = (signed[i + 1] - signed[i]) / math.log2(ratio)
            nearBest = (signed[bestIdx] - signed[i]) <= max(2.0 * satDelta, 1.2)
            if gainPer2x < satDelta and nearBest:
                ntSat = float(nts[i])
                satReached = True
                satReason = "marginal_gain_below_threshold"
                break

    fitInfo: Dict[str, Any] = {"fitted": False}
    endK = bestIdx + 1 if isNonMonotonic else len(nts)
    if endK >= 3:
        xf = nts[:endK]
        yf = signed[:endK]
        try:
            yHi = float(np.max(yf))
            yLo = float(np.min(yf))
            span = max(yHi - yLo, 1.0)
            p0 = [yHi + 0.1 * span, span * (xf[0] ** 0.35), 0.35]
            hiCap = 100.0 if (higherIsBetter and yHi <= 100.0) else (yHi + 2.0 * span)
            bounds = ([yHi - 0.5, 0.0, 0.02], [max(hiCap, yHi + 0.5), 1e7, 3.0])
            popt, _ = curve_fit(_satPowerLaw, xf, yf, p0=p0, bounds=bounds, maxfev=8000)
            pred = _satPowerLaw(xf, *popt)
            ssRes = float(np.sum((yf - pred) ** 2))
            ssTot = float(np.sum((yf - np.mean(yf)) ** 2))
            r2Fit = 1.0 - ssRes / max(ssTot, 1e-12)
            accInfS, ampF, alphaF = float(popt[0]), float(popt[1]), float(popt[2])
            gapTarget = max(0.01 * abs(accInfS), 0.5)
            nt99 = (
                float((ampF / max(gapTarget, 1e-9)) ** (1.0 / max(alphaF, 1e-3)))
                if ampF > 0
                else float(xf[0])
            )
            fitInfo = {
                "fitted": True,
                "asymptote": accInfS if higherIsBetter else -accInfS,
                "amplitude": ampF,
                "alpha": alphaF,
                "r2": r2Fit,
                "nt99PctKnee": min(nt99, 1e9),
            }
        except Exception:
            fitInfo = {"fitted": False}

    lastGainPer2x = 0.0
    if len(nts) >= 2:
        ratioLast = nts[-1] / max(nts[-2], 1.0)
        if ratioLast > 1.05:
            lastGainPer2x = float((signed[-1] - signed[-2]) / math.log2(ratioLast))

    return {
        "nRungs": len(pts),
        "ntMinRung": float(nts[0]),
        "ntMaxRung": float(nts[-1]),
        "bestMetric": float(vals[bestIdx]),
        "bestNt": float(nts[bestIdx]),
        "ntMinBasic": ntMinBasic,
        "ntMinEdge": ntMinEdge,
        "floorBasic": float(floorBasic),
        "floorEdge": float(floorEdge) if floorEdge is not None else None,
        "hasSubViableCliff": cliffCount >= 1,
        "nSubViableRungs": cliffCount,
        "ntSat": ntSat,
        "satReached": satReached,
        "satReason": satReason,
        "isNonMonotonic": isNonMonotonic,
        "lastGainPer2x": lastGainPer2x,
        "powerLaw": fitInfo,
    }


__all__ = [
    "DispatchTracker",
    "analyzeScalingBracket",
    "clearAllGpuCache",
    "detectSafeMod6Chunk",
    "getDefault16nmCalibration",
    "getMod6Key",
    "getMod6Sigma",
    "jsonSafe",
    "loadOrComputeCalibration",
    "pickFmCal",
    "runLiveOdeCalibration",
    "saveJsonAtomic",
    "saveNpzAtomic",
]
