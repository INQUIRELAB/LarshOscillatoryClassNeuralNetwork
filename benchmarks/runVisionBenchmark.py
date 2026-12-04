#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""CLI driver for Tier-1 surrogate vision benchmarks (MNIST and Fashion-MNIST)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.datasets import loadVisionDataset
from larshNeuron.training import (
    clearAllGpuCache,
    loadOrComputeCalibration,
    saveJsonAtomic,
    saveNpzAtomic,
    trainConvSpecNet,
    trainDeepEp,
    trainDuplexDfa,
    trainLarshOmni,
    trainPhaseNet,
    trainReward3f,
    trainSpecNet,
    trainSpectralEp,
    trainSpectralFf,
    trainVsaOnlineHd,
    trainWalshMgd,
)

allModelNames = ("M1", "M2", "M2C", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "H2", "LarshOmni")

complexityWidths: Dict[str, int] = {
    "micro": 8,
    "compact": 16,
    "standard": 32,
    "wide": 64,
    "deep": 64,
}

convSpecsByComplexity: Dict[str, Dict[str, Any]] = {
    "micro": {"depth": 1, "c1": 4, "s1": 3, "hFc": 0},
    "compact": {"depth": 1, "c1": 8, "s1": 3, "hFc": 16},
    "standard": {"depth": 2, "c1": 16, "c2": 16, "s1": 3, "hFc": 32},
    "wide": {"depth": 2, "c1": 32, "c2": 32, "s1": 2, "hFc": 64},
    "deep": {"depth": 3, "c1": 16, "c2": 32, "c3": 32, "s1": 2, "hFc": 64},
}


def runSingleModel(
    modelName: str,
    ds: Dict[str, Any],
    cal: Dict[str, Any],
    complexity: str,
    epochs: int,
    seed: int,
    vdd: float,
    outDir: Path,
) -> Dict[str, Any]:
    """Train one benchmark model and write its checkpoint and summary."""
    width = complexityWidths[complexity]
    depth = 3 if complexity == "deep" else 2
    dIn = 64
    numClasses = 10

    xTr, yTr = ds["dctTr"][:, :dIn], ds["yTr"]
    xVal, yVal = ds["dctVal"][:, :dIn], ds["yVal"]
    xTe, yTe = ds["dctTe"][:, :dIn], ds["yTe"]

    if modelName == "M1":
        dims = [dIn, width, numClasses]
        res = trainSpecNet(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dims=dims, cal=cal, vdd=0.90, diff26t=False,
            useDivNorm=False, useSkip=False, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M2":
        dims = [dIn] + [width] * (depth - 1) + [numClasses]
        res = trainSpecNet(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dims=dims, cal=cal, vdd=vdd, diff26t=True,
            useDivNorm=True, useSkip=(depth >= 3), maxEpochs=epochs, seed=seed,
            augImgs28=ds["xTr28"], augKDct=ds["kDct128"],
            augMu=ds["dctMu"], augSd=ds["dctSd"], allowHflip=ds["allowHflip"],
        )
    elif modelName == "M2C":
        spec = dict(convSpecsByComplexity[complexity])
        res = trainConvSpecNet(
            ds["xTr28"], yTr, ds["xVal28"], yVal, ds["xTe28"], yTe,
            spec=spec, cal=cal, allowHflip=ds["allowHflip"],
            vdd=vdd, diff26t=True, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M3":
        dims = [dIn] + [width] * (depth - 1) + [numClasses]
        res = trainDuplexDfa(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dims=dims, cal=cal, vdd=vdd, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M4":
        dims = [dIn, min(width, 32), numClasses] if complexity != "micro" else [dIn, numClasses]
        res = trainWalshMgd(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dims=dims, cal=cal, vdd=vdd, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M5":
        nInOsc = min(16, max(8, width // 2))
        nHidOsc = 16 if complexity in ("wide", "deep") else 0
        res = trainDeepEp(
            xTr, yTr, xVal, yVal, xTe, yTe,
            nIn=nInOsc, nHid=nHidOsc, numClasses=numClasses,
            gBudgetUs=400.0,
            maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M6":
        hiddenDims = [width, width] if complexity in ("wide", "deep") else [width]
        res = trainSpectralFf(
            xTr, yTr, xVal, yVal, xTe, yTe,
            hiddenDims=hiddenDims, numClasses=numClasses, cal=cal,
            vdd=vdd, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M7":
        kIn = min(32, max(8, width // 2))
        cdims = [kIn, width, numClasses] if complexity in ("standard", "wide", "deep") else [kIn, numClasses]
        res = trainPhaseNet(
            ds["fftTr64"], yTr, ds["fftVal64"], yVal, ds["fftTe64"], yTe,
            complexDims=cdims, cal=cal, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "M8":
        dimD = max(64, width * 8)
        res = trainVsaOnlineHd(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dimD=dimD, numClasses=numClasses, cal=cal, seed=seed,
        )
    elif modelName == "M9":
        dims = [dIn, min(width, 32), numClasses] if complexity != "micro" else [dIn, numClasses]
        res = trainReward3f(
            xTr, yTr, xVal, yVal, xTe, yTe,
            dims=dims, cal=cal, vdd=vdd, maxEpochs=epochs, seed=seed,
        )
    elif modelName == "H2":
        nLat = min(24, max(8, width // 2))
        res = trainSpectralEp(
            xTr, yTr, xVal, yVal, xTe, yTe,
            nLat=nLat, cal=cal, numClasses=numClasses, seed=seed,
        )
    elif modelName == "LarshOmni":
        res = trainLarshOmni(
            ds, nHidden=width, cal=cal, dIn=dIn, maxEpochs=epochs, seed=seed,
        )
    else:
        raise ValueError(f"Unsupported model: {modelName}")

    weights = res.pop("weights", {})
    res.pop("logitsTeSurr", None)
    res.pop("logitsValSurr", None)
    res.pop("logitsTe1pass", None)

    ckptPath = outDir / f"{ds['name']}_{modelName}_{complexity}_s{seed}.npz"
    if weights:
        saveNpzAtomic(str(ckptPath), weights)

    summary = {
        "model": modelName,
        "dataset": ds["name"],
        "complexity": complexity,
        "seed": seed,
        "checkpoint": ckptPath.name if weights else None,
        **res,
    }
    print(
        f"[{modelName:9s} | {ds['name']:12s} | {complexity:8s}] "
        f"val={summary['valAcc']:.2f}%  test={summary['testAccSurr']:.2f}%  "
        f"coreT={summary.get('nCoreTransistors', 0)}  wall={summary.get('wallS', 0.0):.1f}s",
        flush=True,
    )
    return summary


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Tier-1 calibrated surrogate vision benchmarks."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="M2",
        choices=list(allModelNames) + ["all"],
        help="Model architecture identifier or 'all'.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashionMnist",
        choices=["mnist", "fashionMnist"],
        help="Vision dataset name (55k train / 5k val / 10k test split).",
    )
    parser.add_argument(
        "--complexity",
        type=str,
        default="standard",
        choices=list(complexityWidths.keys()),
        help="Preset network capacity rung.",
    )
    parser.add_argument("--epochs", type=int, default=120, help="Maximum training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--vdd", type=float, default=0.75, help="Nominal supply voltage (V).")
    parser.add_argument(
        "--liveCal",
        action="store_true",
        help="Measure live 8-node ODE hardware calibration instead of bundled defaults.",
    )
    parser.add_argument(
        "--outDir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "vision"),
        help="Directory for output JSON summaries and .npz weight checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    outDir = Path(args.outDir)
    os.makedirs(outDir, exist_ok=True)

    calCache = str(outDir / "hwCalibration16nm.json") if args.liveCal else None
    cal = loadOrComputeCalibration(cachePath=calCache, live=args.liveCal)
    ds = loadVisionDataset(args.dataset, seed=args.seed)

    targets: List[str] = list(allModelNames) if args.model == "all" else [args.model]
    results: Dict[str, Any] = {}
    for modelName in targets:
        results[modelName] = runSingleModel(
            modelName=modelName,
            ds=ds,
            cal=cal,
            complexity=args.complexity,
            epochs=args.epochs,
            seed=args.seed,
            vdd=args.vdd,
            outDir=outDir,
        )
        clearAllGpuCache()

    summaryPath = outDir / f"vision_{ds['name']}_{args.model}_{args.complexity}_s{args.seed}.json"
    saveJsonAtomic(
        str(summaryPath),
        {
            "dataset": ds["name"],
            "source": ds["source"],
            "complexity": args.complexity,
            "epochs": args.epochs,
            "seed": args.seed,
            "vdd": args.vdd,
            "calibrationSource": cal.get("calibrationSource", "unknown"),
            "results": results,
        },
    )
    print(f"Saved summary -> {summaryPath}", flush=True)


if __name__ == "__main__":
    main()
