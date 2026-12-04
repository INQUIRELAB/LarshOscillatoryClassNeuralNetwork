#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""CLI driver for 2:1 SHIL Ising MRF denoising and 0-T XERR anomaly AUROC."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from benchmarks.datasets import applyBipolarNoise, downsampleSquare, loadVisionDataset
from larshNeuron.training import (
    DispatchTracker,
    clearAllGpuCache,
    evalIsingMrfOde,
    evalPredCodeBankOde,
    saveJsonAtomic,
)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Family-3 2:1 SHIL Ising MRF denoising and XERR OOD AUROC benchmarks."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashionMnist",
        choices=["mnist", "fashionMnist"],
        help="In-distribution vision dataset (cross-OOD uses the opposite dataset).",
    )
    parser.add_argument(
        "--gridSizes",
        type=int,
        nargs="+",
        default=[8],
        help="Square Ising lattice side lengths L (e.g., 6 8 12).",
    )
    parser.add_argument("--flipProb", type=float, default=0.25, help="Bit-flip corruption rate.")
    parser.add_argument("--numIsing", type=int, default=16, help="Images denoised per lattice size.")
    parser.add_argument("--numOod", type=int, default=200, help="Samples per split for XERR AUROC.")
    parser.add_argument(
        "--bankSizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="Spectral sub-band counts M_ch for XERR predictive-coding bank.",
    )
    parser.add_argument("--rFerroOhm", type=float, default=36e3, help="Ferromagnetic coupling resistor (ohm).")
    parser.add_argument("--rFieldOhm", type=float, default=44e3, help="Data-field injection resistor (ohm).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--outDir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "isingOod"),
        help="Directory for output JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    outDir = Path(args.outDir)
    os.makedirs(outDir, exist_ok=True)
    t0 = time.perf_counter()

    dsId = loadVisionDataset(args.dataset, seed=args.seed, nOdeTest=max(args.numIsing, args.numOod))
    oodName = "mnist" if dsId["name"] == "fashionMnist" else "fashionMnist"
    dsOod = loadVisionDataset(oodName, seed=args.seed, nOdeTest=args.numOod)
    tracker = DispatchTracker()

    isingRows: List[Dict[str, Any]] = []
    idxIsing = dsId["odeTestIdx"][:args.numIsing]
    imgsSub = dsId["xTe28"][idxIsing]
    for side in args.gridSizes:
        imgsL = downsampleSquare(imgsSub, side)
        cleanBin, noisyBin = applyBipolarNoise(
            imgsL, flipProb=args.flipProb, thresh=dsId["binThresh"], seed=args.seed + side
        )
        rawPixAcc = 100.0 * float(np.mean(noisyBin == cleanBin))
        ann = evalIsingMrfOde(
            noisyBin, mode="annealed", rFerroOhm=args.rFerroOhm, rFieldOhm=args.rFieldOhm,
            tracker=tracker,
        )
        sta = evalIsingMrfOde(
            noisyBin, mode="static", rFerroOhm=args.rFerroOhm, rFieldOhm=args.rFieldOhm,
            tracker=tracker,
        )
        annPixAcc = 100.0 * float(np.mean(ann["denoisedBin"] == cleanBin))
        staPixAcc = 100.0 * float(np.mean(sta["denoisedBin"] == cleanBin))
        row = {
            "gridSize": int(side),
            "nSpins": int(side * side),
            "nCoreTransistors": int(ann["nCoreTransistors"]),
            "flipProb": float(args.flipProb),
            "numImages": int(len(idxIsing)),
            "rawNoisyPixAcc": rawPixAcc,
            "annealedPixAcc": annPixAcc,
            "staticPixAcc": staPixAcc,
            "annealedGainPp": annPixAcc - rawPixAcc,
            "annealedEnergyFjPerImage": float(ann["energyFjPerImage"]),
            "annealedPowerUw": float(ann["arrayPowerUw"]),
        }
        isingRows.append(row)
        print(
            f"[Ising {side}x{side}] noisy={rawPixAcc:.2f}%  static={staPixAcc:.2f}%  "
            f"annealed={annPixAcc:.2f}%  gain={row['annealedGainPp']:+.2f} pp",
            flush=True,
        )

    # Zero-transistor XERR predictive coding corruption & cross-dataset OOD AUROC
    dIn = 64
    xTr = dsId["dctTr"][:, :dIn].astype(np.float64)
    yTr = dsId["yTr"]
    predTmpl = np.vstack([xTr[yTr == c].mean(axis=0) for c in range(10)])

    idxOod = dsId["odeTestIdx"][:args.numOod]
    xId = dsId["dctTe"][idxOod, :dIn].astype(np.float64)
    rng = np.random.default_rng(args.seed + 505)
    xCorr = np.clip(xId + rng.normal(0.0, 0.45, size=xId.shape), -1.0, 1.0)
    rawOodDct = dsOod["xTe28"][dsOod["odeTestIdx"][:args.numOod]].reshape(-1, 784).astype(np.float64) @ dsId["kDct128"][:, :dIn]
    xOod = np.clip((rawOodDct - dsId["dctMu"][:dIn]) / dsId["dctSd"][:dIn], -3.0, 3.0) / 3.0

    oodRows = evalPredCodeBankOde(xId, xCorr, xOod, predTmpl=predTmpl, bankSizes=args.bankSizes)
    for row in oodRows:
        print(
            f"[XERR bank M={row['mChannels']:2d} | {row['nCoreTransistors']:3d}T] "
            f"corrAUROC={row['aurocCorrupted']:.4f}  oodAUROC={row['aurocOod']:.4f}  "
            f"combined={row['aurocCombined']:.4f}",
            flush=True,
        )

    payload = {
        "inDistDataset": dsId["name"],
        "crossOodDataset": oodName,
        "seed": args.seed,
        "isingMrf": isingRows,
        "predCodeXerrBank": oodRows,
        "dispatch": tracker.summary(),
        "totalWallS": round(time.perf_counter() - t0, 2),
    }
    clearAllGpuCache()
    outPath = outDir / f"isingAndOod_{dsId['name']}_s{args.seed}.json"
    saveJsonAtomic(str(outPath), payload)
    print(f"Saved Ising & OOD report -> {outPath}", flush=True)


if __name__ == "__main__":
    main()
