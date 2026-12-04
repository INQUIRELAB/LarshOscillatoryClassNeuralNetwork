#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""CLI driver for Tier-2 continuous 8-node ODE verification of saved weights."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from benchmarks.datasets import loadVisionDataset
from larshNeuron.training import (
    DispatchTracker,
    clearAllGpuCache,
    detectSafeMod6Chunk,
    evalConvSpecNetOde,
    evalDuplexDfaOde,
    evalOimEpLayerOde,
    evalPhaseNetOde,
    evalSpecNetOde,
    evalSpectralFfOde,
    evalVsaOde,
    loadOrComputeCalibration,
    saveJsonAtomic,
)


def _inferConvSpecFromWeights(weights: Dict[str, np.ndarray], stride1: int) -> Dict[str, Any]:
    c1 = int(weights["conv1_weight"].shape[0])
    depth = 3 if "dw3_weight" in weights else (2 if "dw2_weight" in weights else 1)
    c2 = int(weights["pw2_weight"].shape[0]) if depth >= 2 else 0
    c3 = int(weights["pw3_weight"].shape[0]) if depth >= 3 else 0
    hFc = int(weights["fc1_weight"].shape[0]) if "fc1_weight" in weights else 0
    return {"depth": depth, "c1": c1, "c2": c2, "c3": c3, "s1": stride1, "hFc": hFc}


def _buildConvLayersMeta(spec: Dict[str, Any], numClasses: int = 10):
    depth = int(spec["depth"])
    c1, s1 = int(spec["c1"]), int(spec["s1"])
    h = (28 + 2 - 4) // s1 + 1
    meta = [{"kind": "conv", "cIn": 1, "cOut": c1, "k": 4, "hOut": h, "wOut": h}]
    cCur = c1
    if depth == 1:
        h //= 2
        meta.append({"kind": "avgpool2x2"})
    else:
        if s1 == 2:
            h //= 2
            meta.append({"kind": "avgpool2x2"})
        h -= 1
        meta.append({"kind": "dw", "c": c1, "k": 4, "hOut": h, "wOut": h})
        c2 = int(spec["c2"])
        meta.append({"kind": "pw", "cIn": c1, "cOut": c2, "hOut": h, "wOut": h})
        h //= 2
        meta.append({"kind": "avgpool2x2"})
        cCur = c2
        if depth == 3:
            c3 = int(spec["c3"])
            meta.append({"kind": "dw", "c": c2, "k": 3, "hOut": h, "wOut": h})
            meta.append({"kind": "pw", "cIn": c2, "cOut": c3, "hOut": h, "wOut": h})
            if h >= 4:
                h //= 2
                meta.append({"kind": "avgpool2x2"})
            cCur = c3
    flatDim = cCur * h * h
    hFc = int(spec["hFc"])
    if hFc > 0:
        meta.append({"kind": "fc", "dIn": flatDim, "dOut": hFc})
        meta.append({"kind": "fc", "dIn": hFc, "dOut": numClasses})
    else:
        meta.append({"kind": "fc", "dIn": flatDim, "dOut": numClasses})
    return meta


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify saved Tier-1 .npz weights with continuous 8-node ODE evaluation."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .npz weight archive.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["M1", "M2", "M2C", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "H2", "LarshOmni"],
        help="Model type matching the checkpoint.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashionMnist",
        choices=["mnist", "fashionMnist", "uciDigits"],
        help="Evaluation dataset.",
    )
    parser.add_argument("--numSamples", type=int, default=100, help="Number of stratified test samples.")
    parser.add_argument("--vdd", type=float, default=0.75, help="Supply voltage (V).")
    parser.add_argument("--stride1", type=int, default=3, help="First conv stride for M2C checkpoints.")
    parser.add_argument("--gBudgetUs", type=float, default=400.0, help="Conductance cap (uS) for M5/H2 (400 uS for v2 1.2 fF EP heads; 180 uS for 4-cell 20 fF tile).")
    parser.add_argument("--single13t", action="store_true", help="Evaluate dense tiles as bare 13T.")
    parser.add_argument("--maxCells", type=int, default=0, help="Override GPU chunk cells (0=auto).")
    parser.add_argument("--seed", type=int, default=42, help="Stratified subset random seed.")
    parser.add_argument(
        "--outDir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "tier2Ode"),
        help="Directory for ODE verification JSON reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    outDir = Path(args.outDir)
    os.makedirs(outDir, exist_ok=True)

    npz = np.load(args.checkpoint, allow_pickle=False)
    weights = {k: npz[k] for k in npz.files}

    ds = loadVisionDataset(args.dataset, seed=args.seed, nOdeTest=args.numSamples)
    idx = ds["odeTestIdx"]
    ySub = ds["yTe"][idx]
    cal = loadOrComputeCalibration(live=False)
    tracker = DispatchTracker()
    maxCells = args.maxCells if args.maxCells > 0 else detectSafeMod6Chunk()
    diff26t = (not args.single13t) and (args.model not in ("M1", "M8"))

    t0 = time.perf_counter()
    if args.model in ("M1", "M2", "M4", "M9"):
        ev = evalSpecNetOde(
            ds["dctTe"][idx], weights, cal=cal, vdd=args.vdd, diff26t=diff26t,
            useDivNorm=(args.model == "M2"), maxCells=maxCells, tracker=tracker, tag=args.model,
        )
    elif args.model == "LarshOmni":
        imgs = ds["xTe28"][idx].astype(np.float64)
        rms = np.sqrt(np.mean(imgs * imgs, axis=(1, 2), keepdims=True) + 1e-6)
        rmsTarget = float(weights["rmsTarget"][0])
        imgsNorm = imgs * np.clip(rmsTarget / rms, 0.22, 4.8)
        dIn = int(weights["dims"][0])
        rawDct = imgsNorm.reshape(len(imgs), -1) @ ds["kDct128"][:, :dIn]
        xDn = np.clip((rawDct - weights["muDn"]) / weights["sdDn"], -3.0, 3.0) / 3.0
        ev = evalSpecNetOde(
            xDn, weights, cal=cal, vdd=args.vdd, diff26t=True,
            useDivNorm=True, useSkip=False, maxCells=maxCells, tracker=tracker, tag="LarshOmni",
        )
    elif args.model == "M2C":
        spec = _inferConvSpecFromWeights(weights, stride1=args.stride1)
        layersMeta = _buildConvLayersMeta(spec)
        ev = evalConvSpecNetOde(
            ds["xTe28"][idx], weights, spec=spec, layersMeta=layersMeta, cal=cal,
            vdd=args.vdd, diff26t=diff26t, maxCells=maxCells, tracker=tracker, tag="M2C",
        )
    elif args.model == "M3":
        ev = evalDuplexDfaOde(
            ds["dctTe"][idx], weights, cal=cal, maxCells=maxCells, tracker=tracker, tag="M3",
        )
    elif args.model == "M5":
        g1 = weights["G1"] if "G1" in weights else weights["gW"]
        nIn = g1.shape[1]
        ev = evalOimEpLayerOde(ds["dctTe"][idx, :nIn], g1, gBudgetUs=args.gBudgetUs)
    elif args.model == "H2":
        dIn = int(weights["dims"][0])
        encW = {"dims": weights["dims"][:2], "W1": weights["W1"], "b1": weights["b1"]}
        encEv = evalSpecNetOde(
            ds["dctTe"][idx, :dIn], encW, cal=cal, vdd=0.75, diff26t=True,
            useDivNorm=False, useSkip=False, maxCells=maxCells, tracker=tracker, tag="H2_enc",
        )
        fmCal = cal["fm0p75"]
        vg = np.asarray(fmCal["vGrid"], dtype=np.float64)
        fn = np.asarray(fmCal["fGhz"], dtype=np.float64) / float(fmCal["fMaxGhz"])
        actLat = np.interp(
            np.clip(float(fmCal["vDcOp"]) + float(fmCal["vScaleOp"]) * encEv["logitsOde"], vg[0], vg[-1]),
            vg,
            fn,
        )
        hLat = np.clip(2.0 * actLat - 1.0, -1.0, 1.0)
        gW = weights["gW"] if "gW" in weights else weights["G_w"]
        epEv = evalOimEpLayerOde(hLat, gW, gBudgetUs=args.gBudgetUs)
        ev = {
            "logitsOde": epEv["logitsOde"],
            "lockedFrac": epEv["lockedFrac"],
            "energyFjPerSample": encEv["energyFjPerSample"] + epEv["energyFjPerSample"],
            "nCoreTransistors": encEv["nCoreTransistors"] + epEv["nCoreTransistors"],
        }
    elif args.model == "M6":
        ev = evalSpectralFfOde(
            ds["dctTe"][idx], weights, numClasses=10, cal=cal,
            maxCells=maxCells, tracker=tracker, tag="M6",
        )
    elif args.model == "M7":
        ev = evalPhaseNetOde(ds["fftTe64"][idx], weights, cal=cal)
    elif args.model == "M8":
        ev = evalVsaOde(
            ds["dctTe"][idx], weights, cal=cal, maxCells=maxCells, tracker=tracker, tag="M8",
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    wallS = round(time.perf_counter() - t0, 2)
    logitsOde = ev["logitsOde"]
    accOde = 100.0 * float(np.mean(logitsOde.argmax(axis=1) == ySub))

    report: Dict[str, Any] = {
        "model": args.model,
        "dataset": ds["name"],
        "checkpoint": Path(args.checkpoint).name,
        "numSamples": int(len(ySub)),
        "vdd": float(args.vdd),
        "diff26t": bool(diff26t),
        "accOde": accOde,
        "energyFjPerSample": float(ev["energyFjPerSample"]),
        "nCoreTransistors": int(ev["nCoreTransistors"]),
        "wallS": wallS,
        "dispatch": tracker.summary(),
    }
    if "logitsOde1pass" in ev:
        report["accOde1pass"] = 100.0 * float(np.mean(ev["logitsOde1pass"].argmax(axis=1) == ySub))
    if "lockedFrac" in ev:
        report["lockedFrac"] = float(ev["lockedFrac"])

    clearAllGpuCache()
    outPath = outDir / f"tier2Ode_{ds['name']}_{args.model}_n{len(ySub)}.json"
    saveJsonAtomic(str(outPath), report)
    print(
        f"[Tier-2 ODE | {args.model} | {ds['name']} | N={len(ySub)}] "
        f"acc={accOde:.2f}%  energy={report['energyFjPerSample']:.1f} fJ/sample  "
        f"coreT={report['nCoreTransistors']}  wall={wallS:.1f}s -> {outPath}",
        flush=True,
    )


if __name__ == "__main__":
    main()
