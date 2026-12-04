#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
GPU strategy benchmark for larshNeuron.

Compares throughput and numerical parity against the multi-threaded Numba CPU engine:
  - Strategy A:  FP64 GPU ODE + ping-pong CPU cycles / OLS
  - Strategy C:  FP64 GPU ODE + on-GPU streaming cycles / OLS
  - Strategy B1: Unit-scaled mixed FP32-IEEE GPU ODE + on-GPU cycles / OLS
  - Strategy B2: Unit-scaled mixed FP32-FastSFU GPU ODE + on-GPU cycles / OLS
  - Strategy D:  Heterogeneous CPU + GPU concurrent batch splitting

Also evaluates Circuit.simulate(method="rk4", parallel=True), FM-rate activation,
and coupled 64-spin Ising MRF replicas.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import larshNeuron as ln
from larshNeuron.core import primitives as lp
from larshNeuron.gpuExt import gpuBackend as gb


def _solveOlsChunk(
    tMid: np.ndarray,
    fInst: np.ndarray,
    nCyc: np.ndarray,
    freqsAll: np.ndarray,
) -> np.ndarray:
    """LAPACK lstsq OLS projection matching larshMod6DotBatchOde."""
    nC = int(nCyc.shape[0])
    minCyc = 2 * len(freqsAll) + 2
    rawIf = np.zeros(nC, dtype=np.float64)
    maxN = int(np.max(nCyc)) if nC > 0 else 0
    if maxN < minCyc:
        return rawIf
    xCh = lp._mod6BuildOlsDesignNb(tMid, nCyc, maxN, freqsAll)
    for i in range(nC):
        nc = int(nCyc[i])
        if nc >= minCyc:
            beta, _, _, _ = np.linalg.lstsq(xCh[i, :nc], fInst[i, :nc], rcond=None)
            rawIf[i] = float(beta[1])
    return rawIf


def _prepareMod6Inputs(
    batchSize: int,
    numCols: int,
    vdd: float,
    differential26t: bool,
    tWinScale: float,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    x16 = rng.uniform(-0.85, 0.85, size=(batchSize, 16))
    w16 = rng.uniform(-0.85, 0.85, size=(numCols, 16))
    vddK = round(float(vdd), 2)
    cfg = lp.vddMod6Presets[vddK]
    hMag, hPh, gammaDot, _ = lp.getMod6Calibration(vddK, kTones=8)
    basis = lp._getMod6Basis(vddK, tWinScale)

    vDc = float(cfg["vDc"])
    aX = float(cfg["aX"])
    aW = float(cfg["aW"])

    wAc = np.empty((numCols, 8), dtype=np.float64)
    wBs = np.empty((numCols, 8), dtype=np.float64)
    for k in range(8):
        sc = aW / max(float(hMag[k]), 0.15)
        cp = math.cos(-float(hPh[k]))
        sp = math.sin(-float(hPh[k]))
        wi = w16[:, 2 * k]
        wq = w16[:, 2 * k + 1]
        wAc[:, k] = (wi * cp + wq * sp) * sc
        wBs[:, k] = (-wi * sp + wq * cp) * sc
    blMat = np.ascontiguousarray(vDc + (basis["cosB"] @ wAc.T) + (basis["sinB"] @ wBs.T))
    stDelta = np.ascontiguousarray(
        aX * ((basis["cosS"] @ x16[:, 0::2].T) + (basis["sinS"] @ x16[:, 1::2].T))
    )

    nSgn = 2 if differential26t else 1
    totalPairs = batchSize * numCols * nSgn
    return {
        "x16": x16,
        "w16": w16,
        "vddK": vddK,
        "cfg": cfg,
        "basis": basis,
        "gammaDot": gammaDot,
        "vDc": vDc,
        "aX": aX,
        "aW": aW,
        "blMat": blMat,
        "stDelta": stDelta,
        "nSgn": nSgn,
        "totalPairs": totalPairs,
        "batchSize": batchSize,
        "numCols": numCols,
        "differential26t": differential26t,
        "tWinScale": tWinScale,
    }


def _runMod6CpuRef(inp: Dict[str, Any]) -> Tuple[np.ndarray, float, float]:
    ln.setComputeDevice("cpu")
    t0 = time.perf_counter()
    res = lp.larshMod6DotBatchOde(
        inp["x16"],
        inp["w16"],
        vdd=inp["vddK"],
        differential26t=inp["differential26t"],
        tWinScale=inp["tWinScale"],
    )
    dtS = time.perf_counter() - t0
    return res["y"], float(res["powerUwPerCell"]), dtS


def _pickKey(mapping: Dict[str, Any], primary: str, fallback: str) -> Any:
    return mapping[primary] if primary in mapping else mapping[fallback]


def _runMod6GpuStrategy(
    inp: Dict[str, Any],
    precMode: int,
    cycleMode: str,
    blockSize: int = 0,
    chunkCells: Optional[int] = None,
) -> Tuple[np.ndarray, float, float]:
    basis = inp["basis"]
    cfg = inp["cfg"]
    totalPairs = inp["totalPairs"]
    freqsAll = _pickKey(basis, "freqsAll", "freqs_all")
    tWin = _pickKey(basis, "tWin", "t_win")
    nWin = len(tWin)
    mmZero = np.zeros((1, 8), dtype=np.float64)
    rawIf = np.zeros(totalPairs, dtype=np.float64)

    def _onCycles(s0: int, s1: int, tm: np.ndarray, fi: np.ndarray, nc: np.ndarray, _iv: np.ndarray) -> None:
        rawIf[s0:s1] = _solveOlsChunk(tm, fi, nc, freqsAll)

    def _onWave(s0: int, s1: int, vw: np.ndarray, _iv: np.ndarray) -> None:
        cnt = s1 - s0
        maxCyc = (nWin // 2 + 2) if nWin > 0 else 1
        tm = np.empty((cnt, maxCyc), dtype=np.float64)
        fi = np.empty((cnt, maxCyc), dtype=np.float64)
        nc = np.zeros(cnt, dtype=np.int64)
        if nWin >= 20:
            for i in range(cnt):
                vCol = np.ascontiguousarray(vw[:nWin, i])
                _, tM, fI, _, _ = lp._extractCyclesCoreNb(tWin, vCol, 0.15, 0.04)
                nI = tM.shape[0]
                nc[i] = nI
                tm[i, :nI] = tM
                fi[i, :nI] = fI
        rawIf[s0:s1] = _solveOlsChunk(tm, fi, nc, freqsAll)

    t0 = time.perf_counter()
    out = gb.runMod6Gpu(
        totalPairs=totalPairs,
        bSize=inp["batchSize"],
        mCount=inp["numCols"],
        nSgn=inp["nSgn"],
        differential26t=inp["differential26t"],
        tGrid=_pickKey(basis, "tGrid", "t_grid"),
        tWin=tWin,
        winI0=basis["winI0"],
        winI1=basis["winI1"],
        nRec=basis["nRec"],
        stride=basis["stride"],
        stDeltaStepMajor=inp["stDelta"],
        blMatStepMajor=inp["blMat"],
        vDc=inp["vDc"],
        vWl=float(cfg["vWl"]),
        vbias=float(cfg["vbias"]),
        vdd=float(cfg["vdd"]),
        nmosP=basis["nmosP"],
        pmosP=basis["pmosP"],
        cInv=_pickKey(basis, "cInv", "c_inv"),
        cMat=_pickKey(basis, "cMat", "c_mat"),
        cVdd=basis["cVdd"],
        isSparse=basis["isSparse"],
        vt=basis["vt"],
        gLeak=basis["gLeak"],
        cOd=basis["cOd"],
        cTp=basis["cTp"],
        cTn=basis["cTn"],
        cIp=basis["cIp"],
        cIn=_pickKey(basis, "cIn", "c_in"),
        mmArr=mmZero,
        hasMm=False,
        gidlP=basis["gidlP"],
        hasGidl=basis["hasGidl"],
        freqsAll=freqsAll,
        precMode=precMode,
        cycleMode=cycleMode,
        blockSize=blockSize,
        chunkCellsOverride=chunkCells,
        onCyclesChunk=_onCycles if cycleMode == "gpu" else None,
        onWaveChunk=_onWave if cycleMode == "cpuPingpong" else None,
    )
    if cycleMode == "gpuOls" and out.get("rawIf") is not None:
        rawIf = out["rawIf"]
    scaleToDot = inp["gammaDot"] * inp["aX"] * inp["aW"]
    if inp["differential26t"]:
        raw3 = rawIf.reshape(inp["batchSize"], inp["numCols"], 2)
        yDot = 0.5 * (raw3[:, :, 0] - raw3[:, :, 1]) / max(scaleToDot, 1e-12)
    else:
        yDot = rawIf.reshape(inp["batchSize"], inp["numCols"]) / max(scaleToDot, 1e-12)
    pUw = (float(np.sum(out["ivMeans"])) / max(totalPairs, 1)) * float(cfg["vdd"]) * 1e6
    dtS = time.perf_counter() - t0
    return yDot, pUw, dtS


def _runMod6HeteroSplit(
    inp: Dict[str, Any],
    gpuFrac: float,
    precMode: int,
) -> Tuple[np.ndarray, float, float]:
    """Strategy D: split batch concurrently across GPU and multi-threaded CPU."""
    batchSize = inp["batchSize"]
    bGpu = max(1, min(batchSize - 1, int(round(batchSize * gpuFrac))))
    xGpu, xCpu = inp["x16"][:bGpu], inp["x16"][bGpu:]
    inpGpu = _prepareMod6Inputs(bGpu, inp["numCols"], inp["vddK"], inp["differential26t"], inp["tWinScale"])
    inpGpu["x16"] = xGpu
    inpGpu["w16"] = inp["w16"]
    inpGpu["stDelta"] = np.ascontiguousarray(inp["stDelta"][:, :bGpu])
    inpGpu["blMat"] = inp["blMat"]

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fGpu = pool.submit(_runMod6GpuStrategy, inpGpu, precMode, "gpu")
        fCpu = pool.submit(
            lp.larshMod6DotBatchOde,
            xCpu,
            inp["w16"],
            vdd=inp["vddK"],
            differential26t=inp["differential26t"],
            tWinScale=inp["tWinScale"],
        )
        yG, pG, _ = fGpu.result()
        rC = fCpu.result()
    yAll = np.vstack([yG, rC["y"]])
    pAll = (pG * bGpu + float(rC["powerUwPerCell"]) * (batchSize - bGpu)) / batchSize
    dtS = time.perf_counter() - t0
    return yAll, pAll, dtS


def _parityMetrics(yRef: np.ndarray, yTest: np.ndarray) -> Tuple[float, float, float]:
    diff = yTest - yRef
    maxAbs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ssRes = float(np.sum(diff * diff))
    ssTot = float(np.sum((yRef - np.mean(yRef)) ** 2))
    r2 = 1.0 - (ssRes / max(ssTot, 1e-30))
    return maxAbs, rmse, r2


def main() -> None:
    print("larshNeuron GPU Backend Status")
    info = ln.getBackendInfo()
    for k, v in info.items():
        print(f"  {k}: {v}")

    if not ln.isGpuAvailable():
        print("\n[SKIP] GPU extension is not built or no compatible GPU is active.")
        print("       Build the extension inside larshNeuron/gpuExt/ first.")
        return

    print("\nTest 1: Circuit.simulate(method='rk4', parallel=True, N=256)")
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    vStims = np.linspace(0.25, 0.85, 256)
    for i, vs in enumerate(vStims):
        c.addStimulus(f"s{i}", float(vs))
        c.addNeuron(f"N{i}", inp=f"s{i}", out=f"o{i}", vDram=0.72)

    ln.setComputeDevice("cpu")
    _ = c.simulate(tStop=0.2e-9, dt=0.20e-12, method="rk4", parallel=True, recordStride=4)
    t0 = time.perf_counter()
    resCpu = c.simulate(tStop=2.0e-9, dt=0.20e-12, method="rk4", parallel=True, recordStride=4)
    tCpu = time.perf_counter() - t0
    print(f"  CPU (Numba parallel) | last={ln.getLastRunBackend()} | time={tCpu:.4f}s", flush=True)

    for pm, label in ((0, "GPU FP64"), (1, "GPU Mixed FP32-IEEE"), (2, "GPU Mixed FP32-SFU")):
        ln.setComputeDevice("gpu", precMode=pm)
        _ = c.simulate(tStop=0.2e-9, dt=0.20e-12, method="rk4", parallel=True, recordStride=4)
        t0 = time.perf_counter()
        resGpu = c.simulate(tStop=2.0e-9, dt=0.20e-12, method="rk4", parallel=True, recordStride=4)
        tGpu = time.perf_counter() - t0
        maxDv = float(np.max(np.abs(resGpu.y - resCpu.y)))
        maxDi = float(np.max(np.abs(resGpu.iVdd - resCpu.iVdd)))
        mCpu = resCpu.metrics(128)
        mGpu = resGpu.metrics(128)
        df = abs(mGpu["freqGhz"] - mCpu["freqGhz"])
        deps = abs(mGpu["epsFj"] - mCpu["epsFj"])
        print(
            f"  {label:<20s} | last={ln.getLastRunBackend()} | time={tGpu:.4f}s "
            f"({tCpu / max(tGpu, 1e-9):.2f}x) | max|dV|={maxDv:.3e} | max|dI|={maxDi:.3e} | "
            f"|df|={df:.3e} GHz | |dEPS|={deps:.3e} fJ",
            flush=True,
        )

    for batchSize, numCols, diff26, vdd, tw in (
        (32, 16, False, 0.90, 1.0),
        (128, 16, False, 0.90, 0.5),
        (256, 16, True, 0.90, 0.5),
    ):
        nCells = batchSize * numCols * (2 if diff26 else 1)
        print(f"\nTest 2: Mod-6 ({'26T' if diff26 else '13T'}, VDD={vdd:.2f}V, w={tw}, N={nCells} cells)")
        inp = _prepareMod6Inputs(batchSize, numCols, vdd, diff26, tw)
        yRef, pRef, tCpuM6 = _runMod6CpuRef(inp)
        print(f"  CPU Numba parallel             | time={tCpuM6:7.4f}s | 1.00x | pCell={pRef:.3f} uW")

        strategies = [
            ("Strat A:  FP64 + CPU PingPong", 0, "cpuPingpong"),
            ("Strat C:  FP64 + GPU OLS     ", 0, "gpuOls"),
            ("Strat B1: FP32-IEEE + GPU OLS", 1, "gpuOls"),
            ("Strat B2: FP32-SFU  + GPU OLS", 2, "gpuOls"),
        ]
        for name, pm, cm in strategies:
            _ = _runMod6GpuStrategy(inp, precMode=pm, cycleMode=cm)
            yG, pG, tG = _runMod6GpuStrategy(inp, precMode=pm, cycleMode=cm)
            maxE, rmse, r2 = _parityMetrics(yRef, yG)
            dp = abs(pG - pRef)
            print(
                f"  {name} | time={tG:7.4f}s | {tCpuM6 / max(tG, 1e-9):5.2f}x | "
                f"max|dY|={maxE:.3e} | RMSE={rmse:.3e} | R2={r2:.7f} | |dP|={dp:.3e} uW"
            )

        if nCells >= 2048:
            yH, _, tH = _runMod6HeteroSplit(inp, gpuFrac=0.75, precMode=0)
            maxE, rmse, r2 = _parityMetrics(yRef, yH)
            print(
                f"  Strat D: Hetero 75% GPU FP64   | time={tH:7.4f}s | {tCpuM6 / max(tH, 1e-9):5.2f}x | "
                f"max|dY|={maxE:.3e} | RMSE={rmse:.3e} | R2={r2:.7f}"
            )

    for nFm in (1152, 8192):
        print(f"\nTest 3: FM-Rate (N={nFm} cells, VDD=0.75V)")
        rng = np.random.default_rng(77)
        xIn = rng.uniform(-1.0, 1.0, size=(nFm // 16, 16))
        ln.setComputeDevice("cpu")
        t0 = time.perf_counter()
        rCpu = lp.larshFmRateActivationOde(xIn, vdd=0.75, tStopNs=1.5)
        tCpuFm = time.perf_counter() - t0
        ratesRef = rCpu["ratesGhz"].ravel()
        pRef = float(rCpu["powerUwPerCell"])
        print(f"  CPU Numba parallel             | time={tCpuFm:7.4f}s | 1.00x | pCell={pRef:.3f} uW")

        vsFlat = np.ascontiguousarray(np.clip(0.52 + 0.14 * xIn, 0.05, 0.75).ravel(), dtype=np.float64)
        dt = 0.20e-12
        stride = 4
        tStop = 1.5e-9
        nSteps = int(round(tStop / dt)) + 1
        tGrid = np.linspace(0.0, tStop, nSteps, dtype=np.float64)
        nRec = (nSteps - 1) // stride + 1
        recSteps = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
        tRec = np.ascontiguousarray(tGrid[recSteps])
        winI0 = int(np.searchsorted(tRec, 0.50e-9, side="left"))
        winI1 = int(np.searchsorted(tRec, tStop, side="right"))
        powI0 = winI0
        powI1 = nRec
        tWin = np.ascontiguousarray(tRec[winI0:winI1])
        pack = lp._getFmProcPack(0.75)
        nmosP, pmosP, cInv, cMat, cVdd, isSp, vt, gl, cod, ctp, ctn, cip, cin, _ = pack
        mmZero = np.zeros((1, 8), dtype=np.float64)

        for pm, label in (
            (0, "GPU FP64 + GPU Cycles        "),
            (1, "GPU FP32-IEEE + GPU Cycles   "),
            (2, "GPU FP32-SFU  + GPU Cycles   "),
        ):
            _ = gb.runFmRateGpu(
                vsFlat, 16, tGrid, tWin, winI0, winI1, powI0, powI1, nRec, stride,
                0.72, 0.50, 0.75, nmosP, pmosP, cInv, cMat, cVdd, isSp,
                vt, gl, cod, ctp, ctn, cip, cin, mmZero, False, precMode=pm,
            )
            t0 = time.perf_counter()
            ratesG, ivG = gb.runFmRateGpu(
                vsFlat, 16, tGrid, tWin, winI0, winI1, powI0, powI1, nRec, stride,
                0.72, 0.50, 0.75, nmosP, pmosP, cInv, cMat, cVdd, isSp,
                vt, gl, cod, ctp, ctn, cip, cin, mmZero, False, precMode=pm,
            )
            tG = time.perf_counter() - t0
            maxDf = float(np.max(np.abs(ratesG - ratesRef)))
            meanDf = float(np.mean(np.abs(ratesG - ratesRef)))
            pG = float(np.mean(ivG)) * 0.75 * 1e6
            print(
                f"  {label} | time={tG:7.4f}s | {tCpuFm / max(tG, 1e-9):5.2f}x | "
                f"max|df|={maxDf:.3e} GHz | mean|df|={meanDf:.3e} GHz | |dP|={abs(pG - pRef):.3e} uW"
            )

    print("\nTest 4: Coupled 64-Spin Ising MRF (B=16, Annealed TR-BDF2 Replicas)")
    rngIs = np.random.default_rng(42)
    grids = rngIs.choice([-1.0, 1.0], size=(16, 8, 8))
    ln.setComputeDevice("cpu")
    _ = lp.larshIsingMrfDenoiseOde(grids[:1], mode="annealed")
    t0 = time.perf_counter()
    rcIs = lp.larshIsingMrfDenoiseOde(grids, mode="annealed")
    tCpuIs = time.perf_counter() - t0
    print(f"  CPU Numba parallel             | time={tCpuIs:7.4f}s | 1.00x | last={ln.getLastRunBackend()}")

    ln.setComputeDevice("gpu", precMode=2)
    _ = lp.larshIsingMrfDenoiseOde(grids[:1], mode="annealed")
    t0 = time.perf_counter()
    rgIs = lp.larshIsingMrfDenoiseOde(grids, mode="annealed")
    tGpuIs = time.perf_counter() - t0
    spinDiff = int(np.sum(rcIs["denoisedGrids"] != rgIs["denoisedGrids"]))
    dphi = np.abs(rcIs["phasesDeg"] - rgIs["phasesDeg"])
    dphi = float(np.max(np.minimum(dphi, 360.0 - dphi)))
    print(
        f"  GPU FP32-SFU+FP64st            | time={tGpuIs:7.4f}s | {tCpuIs / max(tGpuIs, 1e-9):5.2f}x | "
        f"spinDiff={spinDiff}/{16 * 64} | max|dphi|={dphi:.3e} deg"
    )

    ln.clearGpuCache()
    print("\nPost-Run VRAM Check:")
    print(" ", ln.verifyGpuIdle())


if __name__ == "__main__":
    main()
