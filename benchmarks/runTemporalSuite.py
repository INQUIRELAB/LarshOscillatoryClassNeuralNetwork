#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""CLI driver for continuous-time temporal benchmarks (H5 ChronoSpace suite).

Tasks:
  - vowels: UCI/Deterding (or Hillenbrand 1995) 7-vowel classification with
    heterogeneous oscillator reservoir scaling and 0.25x..2.50x volume sweep
    (highlighting 0.25x whisper rescue via 0-T DivNorm).
  - morph: 4-class equal-RMS asymmetric pulse morphology (zero FFT) plus live
    0-T anti-phase predictive coding glitch alarm trace.
  - aoa: Family-4 52T Jeffress-STDP spatial angle-of-arrival scaling over
    [-60, +60] deg.
  - cfc: 13T VSA Kanerva capacity and 26T single-wire Theta-Gamma CFC working
    memory transport verification.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from benchmarks.datasets import loadSpokenVowels
from larshNeuron.core.primitives import larshDivNormOde, larshPredictiveAnomalyOde
from larshNeuron.training import (
    clearAllGpuCache,
    evalEqualRmsMorphOde,
    evalJeffressAoaOde,
    evalReservoirVowelsOde,
    evalSpecNetOde,
    evalVsaAndCfcOde,
    hasTorch,
    loadOrComputeCalibration,
    saveJsonAtomic,
    trainSpecNet,
)


def runVowelsTask(cal: Dict[str, Any], seed: int, quick: bool) -> Dict[str, Any]:
    """Run 7-vowel reservoir scaling and 0.25x..2.50x volume DivNorm rescue."""
    vw = loadSpokenVowels(speakerGroup="w", seed=seed)
    nResList = (4, 8, 16) if quick else (4, 8, 16, 32, 64, 128)
    reservoirRungs = evalReservoirVowelsOde(
        vw["xTrFull"], vw["yTrFull"], vw["xTeFull"], vw["yTe"],
        nResList=nResList, numClasses=vw["numClasses"], seed=seed,
    )

    out: Dict[str, Any] = {
        "dataset": vw["name"],
        "source": vw["source"],
        "vowelNames": vw["vowelNames"],
        "nTrain": vw["nTrainTotal"],
        "nTest": vw["nTest"],
        "reservoirRungs": reservoirRungs,
    }

    if hasTorch:
        dIn = int(vw["xTr"].shape[1])
        trained = trainSpecNet(
            vw["xTr"], vw["yTr"], vw["xVal"], vw["yVal"], vw["xTe"], vw["yTe"],
            dims=[dIn, 16, vw["numClasses"]], cal=cal, vdd=0.75, diff26t=True,
            useDivNorm=False, useSkip=False, maxEpochs=100 if quick else 140,
            batchSize=32, lr=0.015, seed=seed,
        )
        wDict = trained["weights"]
        xTe = vw["xTe"].astype(np.float64)
        yTe = vw["yTe"]
        rmsNom = float(np.mean(np.sqrt(np.mean(xTe ** 2, axis=1))))
        volScales = [0.25, 0.50, 1.00, 1.80, 2.50]
        noDnAcc: List[float] = []
        withDnAcc: List[float] = []
        for scale in volScales:
            xScaled = xTe * scale
            rNo = evalSpecNetOde(xScaled, wDict, cal=cal, vdd=0.75, diff26t=True, useDivNorm=False)
            noDnAcc.append(100.0 * float(np.mean(rNo["logitsOde"].argmax(axis=1) == yTe)))
            dnRes = larshDivNormOde(xScaled, vdd=0.90, rmsTarget=rmsNom)
            rYes = evalSpecNetOde(dnRes["xNorm"], wDict, cal=cal, vdd=0.75, diff26t=True, useDivNorm=False)
            withDnAcc.append(100.0 * float(np.mean(rYes["logitsOde"].argmax(axis=1) == yTe)))
        out["specNetValAcc"] = float(trained["valAcc"])
        out["volumeSweep"] = {
            "scales": volScales,
            "noDivNormAccOde": noDnAcc,
            "withDivNormAccOde": withDnAcc,
            "whisper0p25xRescuePp": float(withDnAcc[0] - noDnAcc[0]),
        }
    else:
        out["volumeSweep"] = {"skipped": "PyTorch not installed for Tier-1 SpecNet training."}
    return out


def runMorphTask(quick: bool) -> Dict[str, Any]:
    """Run equal-RMS 4-morphology classification (no FFT) and XERR glitch alarm."""
    nCellsList = (1, 2, 4, 8) if quick else (1, 2, 4, 8, 16)
    nTr = 12 if quick else 30
    nTe = 16 if quick else 40
    morph = evalEqualRmsMorphOde(nCellsList=nCellsList, nTrPerClass=nTr, nTePerClass=nTe)
    errSeq = np.array([
        0.0, 0.01, 0.0, 0.02, 0.0, 0.01,
        0.55, 0.80, 0.62,
        0.01, 0.0, 0.02, 0.0, 0.01, 0.0,
    ])
    alarm = larshPredictiveAnomalyOde(errSeq, vdd=0.90)
    morph["predictiveAlarm"] = {
        "beatIdx": list(range(len(errSeq))),
        "errSeq": errSeq.tolist(),
        "xerrGhz": alarm["xerrGhz"].tolist(),
        "busF0Mv": alarm["busF0Mv"].tolist(),
    }
    return morph


def runAoaTask(quick: bool) -> Dict[str, Any]:
    """Run Family-4 52T Jeffress-STDP spatial AoA bin-count scaling."""
    binCounts = (3, 5, 7) if quick else (3, 5, 7, 9, 11, 15)
    nPerAngle = 4 if quick else 10
    rungs = evalJeffressAoaOde(binCounts=binCounts, nPerAngle=nPerAngle, jitterPs=0.25)
    return {"binCounts": list(binCounts), "nPerAngle": nPerAngle, "rungs": rungs}


def runCfcTask(cal: Dict[str, Any], seed: int, quick: bool) -> Dict[str, Any]:
    """Run 13T VSA Kanerva bundle capacity and 26T Theta-Gamma CFC link verification."""
    dimsD = (8, 16, 32) if quick else (8, 16, 32, 64)
    kItems = (2, 4, 6) if quick else (2, 4, 6, 8)
    return evalVsaAndCfcOde(
        cal=cal,
        dimsD=dimsD,
        kItemsList=kItems,
        nTrials=8 if quick else 24,
        nMcDies=3 if quick else 10,
        seed=seed,
    )


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run continuous-time temporal, morphology, AoA, and CFC ODE benchmarks."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=["all", "vowels", "morph", "aoa", "cfc"],
        help="Temporal suite subtasks to execute.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--quick", action="store_true", help="Use compact rung/trial counts.")
    parser.add_argument(
        "--outDir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "temporal"),
        help="Directory for output JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    outDir = Path(args.outDir)
    os.makedirs(outDir, exist_ok=True)
    selected = {"vowels", "morph", "aoa", "cfc"} if "all" in args.tasks else set(args.tasks)

    t0 = time.perf_counter()
    cal = loadOrComputeCalibration(live=False)
    payload: Dict[str, Any] = {"seed": args.seed, "quick": bool(args.quick)}

    if "vowels" in selected:
        print("[Temporal 1/4] Running 7-vowel reservoir + DivNorm whisper rescue...", flush=True)
        payload["vowels"] = runVowelsTask(cal=cal, seed=args.seed, quick=args.quick)
    if "morph" in selected:
        print("[Temporal 2/4] Running equal-RMS 4-morphology pulse classification...", flush=True)
        payload["equalRmsMorph"] = runMorphTask(quick=args.quick)
    if "aoa" in selected:
        print("[Temporal 3/4] Running Family-4 Jeffress-STDP AoA scaling...", flush=True)
        payload["jeffressAoa"] = runAoaTask(quick=args.quick)
    if "cfc" in selected:
        print("[Temporal 4/4] Running 13T VSA Kanerva + 26T Theta-Gamma CFC memory...", flush=True)
        payload["vsaAndCfc"] = runCfcTask(cal=cal, seed=args.seed, quick=args.quick)

    payload["totalWallS"] = round(time.perf_counter() - t0, 2)
    clearAllGpuCache()
    outPath = outDir / f"temporalSuite_s{args.seed}.json"
    saveJsonAtomic(str(outPath), payload)
    print(f"Saved temporal suite report -> {outPath} ({payload['totalWallS']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
