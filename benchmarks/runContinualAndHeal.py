#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""CLI driver for 5+5 split continual learning and live Pelgrom die self-healing."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from benchmarks.datasets import loadVisionDataset
from larshNeuron.core.primitives import samplePelgromChip
from larshNeuron.training import (
    clearAllGpuCache,
    detectSafeMod6Chunk,
    evalSpecNetOde,
    healPelgromDieOde,
    loadOrComputeCalibration,
    runSplitContinual,
    saveJsonAtomic,
    trainSpecNet,
)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 2-task (5+5) eDRAM EWC continual learning and Pelgrom die healing."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashionMnist",
        choices=["mnist", "fashionMnist"],
        help="Vision dataset name.",
    )
    parser.add_argument("--hidden", type=int, default=32, help="Hidden width of 2-layer SpecNet.")
    parser.add_argument("--ewcLambda", type=float, default=180.0, help="Fisher-EWC penalty weight.")
    parser.add_argument("--numDies", type=int, default=3, help="Number of mismatched 16 nm dies to heal.")
    parser.add_argument(
        "--mismatchScale",
        type=float,
        default=1.6,
        help="Pelgrom LocalMCOnly sigma multiplier (e.g., 1.0 nominal, 1.6 severe).",
    )
    parser.add_argument("--healSteps", type=int, default=15, help="Stage-2 Walsh-Hadamard MGD steps.")
    parser.add_argument("--numOdeSamples", type=int, default=120, help="Stratified ODE test samples.")
    parser.add_argument("--baseEpochs", type=int, default=80, help="Epochs for baseline healing model.")
    parser.add_argument("--skipOdeContinual", action="store_true", help="Skip Tier-2 ODE check on continual endpoints.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--outDir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "continualHeal"),
        help="Directory for output JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    outDir = Path(args.outDir)
    os.makedirs(outDir, exist_ok=True)
    t0 = time.perf_counter()

    cal = loadOrComputeCalibration(live=False)
    ds = loadVisionDataset(args.dataset, seed=args.seed, nOdeTest=args.numOdeSamples)
    maxCells = detectSafeMod6Chunk()

    print(f"[1/2] Running split 0-4 -> 5-9 continual learning ({ds['name']}, H={args.hidden})...", flush=True)
    clRes = runSplitContinual(
        ds, nHidden=args.hidden, cal=cal, dIn=64, ewcLambda=args.ewcLambda, seed=args.seed
    )
    wNaive = clRes.pop("weightsNaive")
    wEwc = clRes.pop("weightsEwc")
    print(
        f"  Task-A init TIL={clRes['taskAInitTil']:.2f}% | "
        f"Naive TIL={clRes['naive']['tilAvg']:.2f}% CIL={clRes['naive']['cilAvg']:.2f}% | "
        f"EWC+VSA TIL={clRes['ewcVsa']['tilAvg']:.2f}% CIL={clRes['ewcVsa']['cilAvg']:.2f}%",
        flush=True,
    )

    if not args.skipOdeContinual:
        idx = ds["odeTestIdx"]
        xSub, ySub = ds["dctTe"][idx, :64], ds["yTe"][idx]
        ma, mb = (ySub < 5), (ySub >= 5)
        rn = evalSpecNetOde(xSub, wNaive, cal=cal, vdd=0.75, diff26t=True, useDivNorm=True, maxCells=maxCells)
        re = evalSpecNetOde(xSub, wEwc, cal=cal, vdd=0.75, diff26t=True, useDivNorm=True, maxCells=maxCells)
        ln, le = rn["logitsOde"], re["logitsOde"]
        clRes["tier2OdeCheck"] = {
            "numSamples": int(len(ySub)),
            "naiveTilA": 100.0 * float(np.mean(ln[ma, :5].argmax(axis=1) == ySub[ma])),
            "naiveTilB": 100.0 * float(np.mean((ln[mb, 5:].argmax(axis=1) + 5) == ySub[mb])),
            "ewcTilA": 100.0 * float(np.mean(le[ma, :5].argmax(axis=1) == ySub[ma])),
            "ewcTilB": 100.0 * float(np.mean((le[mb, 5:].argmax(axis=1) + 5) == ySub[mb])),
        }

    print(
        f"[2/2] Training baseline SpecNet & healing {args.numDies} dies "
        f"({args.mismatchScale:.1f}x Pelgrom mismatch)...",
        flush=True,
    )
    base = trainSpecNet(
        ds["dctTr"][:, :64], ds["yTr"],
        ds["dctVal"][:, :64], ds["yVal"],
        ds["dctTe"][:, :64], ds["yTe"],
        dims=[64, args.hidden, 10], cal=cal, vdd=0.75, diff26t=True,
        useDivNorm=True, useSkip=False, maxEpochs=args.baseEpochs, seed=args.seed,
    )
    idxTe = ds["odeTestIdx"]
    xTe = ds["dctTe"][idxTe, :64].astype(np.float64)
    yTe = ds["yTe"][idxTe]
    xCal = ds["dctVal"][:120, :64].astype(np.float64)
    yCal = ds["yVal"][:120]

    nCellsDie = (((64 + 15) // 16) * args.hidden + ((args.hidden + 15) // 16) * 10) * 2 + args.hidden
    dieReports: List[Dict[str, Any]] = []
    for di in range(args.numDies):
        mm = samplePelgromChip(nCellsDie, seed=3000 + args.seed * 17 + di) * float(args.mismatchScale)
        hr = healPelgromDieOde(
            base["weights"], xCal, yCal, xTe, yTe,
            dieMismatch=mm, cal=cal, nSteps=args.healSteps, kProbes=8,
            seed=100 + di, maxCells=maxCells,
        )
        hr.pop("weightsHealed", None)
        hr["dieIndex"] = di
        dieReports.append(hr)
        print(
            f"  Die {di}: raw13T={hr['accRaw13t']:.2f}%  raw26T={hr['accRaw26t']:.2f}%  "
            f"stage1Trim={hr['accStage1VblTrim']:.2f}%  stage2Walsh={hr['accStage2WalshL1L2']:.2f}%",
            flush=True,
        )

    payload = {
        "dataset": ds["name"],
        "hidden": int(args.hidden),
        "ewcLambda": float(args.ewcLambda),
        "seed": args.seed,
        "splitContinual": clRes,
        "pelgromHealing": {
            "baselineTestAccSurr": float(base["testAccSurr"]),
            "mismatchScale": float(args.mismatchScale),
            "healSteps": int(args.healSteps),
            "numOdeSamples": int(len(yTe)),
            "dies": dieReports,
            "meanRaw13t": float(np.mean([d["accRaw13t"] for d in dieReports])),
            "meanRaw26t": float(np.mean([d["accRaw26t"] for d in dieReports])),
            "meanStage1": float(np.mean([d["accStage1VblTrim"] for d in dieReports])),
            "meanStage2": float(np.mean([d["accStage2WalshL1L2"] for d in dieReports])),
        },
        "totalWallS": round(time.perf_counter() - t0, 2),
    }
    clearAllGpuCache()
    outPath = outDir / f"continualAndHeal_{ds['name']}_h{args.hidden}_s{args.seed}.json"
    saveJsonAtomic(str(outPath), payload)
    print(f"Saved continual & healing report -> {outPath}", flush=True)


if __name__ == "__main__":
    main()
