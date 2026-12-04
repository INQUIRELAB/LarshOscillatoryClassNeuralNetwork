# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Dataset loaders, spectral/patch encoders, and stress generators for benchmarks.

Supports:
  - Fashion-MNIST and MNIST with zero-leakage 55,000 / 5,000 / 10,000 splits
  - UCI 8x8 optical handwritten digits (scikit-learn)
  - 2D Two Moons and Concentric Circles diagnostic manifolds
  - Spoken vowel formants (Hillenbrand 1995 or UCI Deterding 1989 OpenML v2)
  - Equal-RMS 4-morphology asymmetric pulse waveforms
  - Sub-nanosecond directional angle-of-arrival (AoA) lag datasets
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dctn
from sklearn.datasets import load_digits, make_circles, make_moons
from sklearn.model_selection import StratifiedShuffleSplit

benchDir = Path(__file__).resolve().parent
dataDir = benchDir / "data"
resultsDir = benchDir / "results"
figuresDir = benchDir / "figures"

fashionClassNames = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Boot",
]
digitClassNames = [str(i) for i in range(10)]
romera7Vowels = ["iy", "ih", "eh", "ae", "ah", "aw", "uw"]

hillenbrandUrls = [
    "https://raw.githubusercontent.com/jrmeyer/vowel-formants/master/vowdata.dat",
    "https://raw.githubusercontent.com/drammock/phonetics-data/master/hillenbrand1995/vowdata.dat",
    "https://homepages.wmich.edu/~hillenbr/voweldata/vowdata.dat",
]

_downsampleCache: Dict[Tuple[int, int], np.ndarray] = {}
_dctBasisCache: Dict[Tuple[int, int, int], np.ndarray] = {}
_fftBasisCache: Dict[Tuple[int, int, int], np.ndarray] = {}


def ensureDirs(cacheDir: Optional[Path] = None) -> Path:
    """Create cache, results, and figure directories if missing."""
    root = dataDir if cacheDir is None else Path(cacheDir)
    root.mkdir(parents=True, exist_ok=True)
    resultsDir.mkdir(parents=True, exist_ok=True)
    figuresDir.mkdir(parents=True, exist_ok=True)
    return root


def _dct1dOrthoRows(m: int, length: int) -> np.ndarray:
    k = np.arange(m, dtype=np.float64)[:, None]
    n = np.arange(length, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * length)) * np.sqrt(2.0 / length)
    mat[0] *= 1.0 / np.sqrt(2.0)
    return mat


def buildDct2Matrix(height: int, width: int, kDim: int) -> np.ndarray:
    """Return [height*width, kDim] orthonormal zig-zag 2D-DCT projection matrix."""
    key = (int(height), int(width), int(kDim))
    cached = _dctBasisCache.get(key)
    if cached is not None:
        return cached
    lim = max(1, min(height, width, int(np.ceil(np.sqrt(2.0 * kDim))) + 2))
    zz: List[Tuple[int, int]] = []
    for s in range(2 * lim - 1):
        if s % 2 == 0:
            for r in range(min(s, lim - 1), max(0, s - lim + 1) - 1, -1):
                zz.append((r, s - r))
        else:
            for r in range(max(0, s - lim + 1), min(s, lim - 1) + 1):
                zz.append((r, s - r))
    zz = zz[:kDim]
    dH = _dct1dOrthoRows(lim, height)
    dW = _dct1dOrthoRows(lim, width)
    kMat = np.ascontiguousarray(
        np.column_stack([(dH[r][:, None] * dW[c][None, :]).ravel() for r, c in zz]),
        dtype=np.float64,
    )
    _dctBasisCache[key] = kMat
    return kMat


def extractDct2Features(imgs: np.ndarray, kDim: int = 64) -> np.ndarray:
    """Extract top ``kDim`` low-frequency 2D-DCT coefficients from [N, H, W]."""
    arr = np.ascontiguousarray(imgs, dtype=np.float64)
    n, height, width = arr.shape
    if height * width <= 4096:
        return np.ascontiguousarray(arr.reshape(n, height * width) @ buildDct2Matrix(height, width, kDim))
    lim = max(1, min(height, width, int(np.ceil(np.sqrt(2.0 * kDim))) + 2))
    zz: List[Tuple[int, int]] = []
    for s in range(2 * lim - 1):
        if s % 2 == 0:
            for r in range(min(s, lim - 1), max(0, s - lim + 1) - 1, -1):
                zz.append((r, s - r))
        else:
            for r in range(max(0, s - lim + 1), min(s, lim - 1) + 1):
                zz.append((r, s - r))
    zz = zz[:kDim]
    zzR = np.array([p[0] for p in zz], dtype=np.int64)
    zzC = np.array([p[1] for p in zz], dtype=np.int64)
    coeffs = dctn(arr, axes=(1, 2), norm="ortho")
    return np.ascontiguousarray(coeffs[:, zzR, zzC])


def buildFft2ComplexMatrix(height: int, width: int, kComplex: int) -> np.ndarray:
    """Return [height*width, kComplex] complex128 low-frequency 2D-FFT basis."""
    key = (int(height), int(width), int(kComplex))
    cached = _fftBasisCache.get(key)
    if cached is not None:
        return cached
    rad = max(5, int(np.ceil(np.sqrt(kComplex))) + 2)
    radR = min(rad, height // 2)
    radC = min(rad, width // 2)
    coords: List[Tuple[int, int]] = []
    for r in range(0, radR + 1):
        for col in range(-radC, radC + 1):
            if r == 0 and col < 0:
                continue
            coords.append((r % height, col % width))

    def _radKey(rc: Tuple[int, int]) -> Tuple[int, int, int]:
        rr = rc[0] if rc[0] <= height // 2 else rc[0] - height
        cc = rc[1] if rc[1] <= width // 2 else rc[1] - width
        return (rr * rr + cc * cc, abs(rr), abs(cc))

    uniq = sorted(list(dict.fromkeys(coords)), key=_radKey)[:kComplex]
    rIdx = np.arange(height, dtype=np.float64)[:, None]
    cIdx = np.arange(width, dtype=np.float64)[None, :]
    scale = 1.0 / np.sqrt(float(height * width))
    kC = np.ascontiguousarray(
        np.column_stack([
            (np.exp(-2j * np.pi * (r * rIdx / float(height) + col * cIdx / float(width))) * scale).ravel()
            for r, col in uniq
        ]),
        dtype=np.complex128,
    )
    _fftBasisCache[key] = kC
    return kC


def extractFft2Complex(imgs: np.ndarray, kComplex: int = 16) -> np.ndarray:
    """Extract low-frequency complex 2D-FFT modes (no conjugate duplicates)."""
    arr = np.ascontiguousarray(imgs, dtype=np.float64)
    n, height, width = arr.shape
    kC = buildFft2ComplexMatrix(height, width, kComplex)
    return np.ascontiguousarray(arr.reshape(n, height * width) @ kC, dtype=np.complex128)


def downsampleSquare(imgs: np.ndarray, outSize: int) -> np.ndarray:
    """Exact area-averaged downsampling from [N, H, H] to [N, outSize, outSize]."""
    arr = np.asarray(imgs, dtype=np.float64)
    n, height, width = arr.shape
    if height != width:
        raise ValueError(f"Expected square images, got {(height, width)}")
    if height == outSize:
        return arr.copy()
    key = (height, int(outSize))
    kMat = _downsampleCache.get(key)
    if kMat is None:
        wMat = np.zeros((outSize, height), dtype=np.float64)
        edges = np.linspace(0.0, float(height), outSize + 1)
        for b in range(outSize):
            lo, hi = edges[b], edges[b + 1]
            for j in range(height):
                ov = max(0.0, min(hi, j + 1.0) - max(lo, float(j)))
                wMat[b, j] = ov / (hi - lo)
        kMat = np.ascontiguousarray(np.kron(wMat, wMat).T, dtype=np.float64)
        _downsampleCache[key] = kMat
    out = (arr.reshape(n, height * height) @ kMat).reshape(n, outSize, outSize)
    return np.clip(out, 0.0, 1.0)


def downsample28To8(imgs28: np.ndarray) -> np.ndarray:
    """Area-averaged downsampling from [N, 28, 28] to [N, 8, 8]."""
    return downsampleSquare(imgs28, 8)


def extractQuadrants4x16(imgs8x8: np.ndarray) -> np.ndarray:
    """Split [N, 8, 8] image into four 4x4 quadrants -> [N, 4, 16]."""
    arr = np.asarray(imgs8x8, dtype=np.float64)
    n = arr.shape[0]
    return np.ascontiguousarray(
        arr.reshape(n, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4).reshape(n, 4, 16)
    )


def extractPatches4x4(imgs28: np.ndarray, stride: int = 3, pad: int = 1) -> np.ndarray:
    """Extract 4x4 spatial patches from [N, 28, 28] -> [N, hOut, wOut, 16]."""
    arr = np.asarray(imgs28, dtype=np.float32)
    n, height, width = arr.shape
    padded = np.pad(arr, ((0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    hOut = (height + 2 * pad - 4) // stride + 1
    wOut = (width + 2 * pad - 4) // stride + 1
    out = np.empty((n, hOut, wOut, 16), dtype=np.float32)
    for r in range(hOut):
        r0 = stride * r
        for c in range(wOut):
            c0 = stride * c
            out[:, r, c, :] = padded[:, r0:r0 + 4, c0:c0 + 4].reshape(n, 16)
    return out


def passiveAvgPool2x2(x: np.ndarray) -> np.ndarray:
    """Passive 4-wire 2x2 average pooling over [N, C, H, W] (zero active transistors)."""
    h2 = (x.shape[2] // 2) * 2
    w2 = (x.shape[3] // 2) * 2
    return 0.25 * (
        x[:, :, 0:h2:2, 0:w2:2]
        + x[:, :, 0:h2:2, 1:w2:2]
        + x[:, :, 1:h2:2, 0:w2:2]
        + x[:, :, 1:h2:2, 1:w2:2]
    )


def buildSharedPatchFrontendWeights(cOut: int = 16, seed: int = 2026) -> np.ndarray:
    """Build fixed orthogonalized 4x4 (D=16) edge and random spatial filters in [-1, 1]."""
    rng = np.random.default_rng(seed)
    gMat = np.zeros((max(cOut, 16), 16), dtype=np.float64)
    yGrid, xGrid = np.mgrid[-1.5:2.0:1.0, -1.5:2.0:1.0]
    for i in range(4):
        th = i * np.pi / 4.0
        xr = xGrid * np.cos(th) + yGrid * np.sin(th)
        yr = -xGrid * np.sin(th) + yGrid * np.cos(th)
        env = np.exp(-(xr ** 2 + 0.6 * yr ** 2) / 2.2)
        fSin = env * np.sin(1.4 * xr)
        fCos = env * np.cos(1.4 * xr)
        fSin -= fSin.mean()
        fCos -= fCos.mean()
        gMat[2 * i] = fSin.ravel() / (np.linalg.norm(fSin) + 1e-9)
        gMat[2 * i + 1] = fCos.ravel() / (np.linalg.norm(fCos) + 1e-9)
    rMat = rng.normal(0.0, 1.0, size=(16, max(cOut, 16)))
    qMat, _ = np.linalg.qr(rMat)
    gMat[8:16] = qMat.T[:8]
    if cOut > 16:
        extra = rng.normal(0.0, 1.0, size=(cOut - 16, 16))
        extra -= extra.mean(axis=1, keepdims=True)
        extra /= np.linalg.norm(extra, axis=1, keepdims=True) + 1e-9
        gMat[16:cOut] = extra
    wMat = gMat[:cOut].copy()
    wMat /= np.maximum(np.max(np.abs(wMat), axis=1, keepdims=True), 1e-9)
    return np.ascontiguousarray(wMat, dtype=np.float64)


def applySharedPatchFrontendSurr(
    imgs28: np.ndarray,
    wFe: np.ndarray,
    fmCal: Dict[str, Any],
    poolGrid: int = 2,
    useDiff26t: bool = False,
) -> np.ndarray:
    """Evaluate fixed 4x4 patch front-end surrogate with passive 2x2 average pooling."""
    patches = extractPatches4x4(imgs28, stride=3, pad=1)
    n = patches.shape[0]
    cOut = wFe.shape[0]
    zMat = (patches.reshape(-1, 16).astype(np.float64) @ wFe.T).reshape(n, 9, 9, cOut)
    if useDiff26t:
        zg = np.asarray(fmCal["zDiffGrid"], dtype=np.float64)
        gd = np.asarray(fmCal["gDiffRaw"], dtype=np.float64) / float(fmCal["gDiffMax"])
        act = np.interp(np.clip(zMat * 0.75, zg[0], zg[-1]), zg, gd)
    else:
        vg = np.asarray(fmCal["vGrid"], dtype=np.float64)
        fn = np.asarray(fmCal["fGhz"], dtype=np.float64) / float(fmCal["fMaxGhz"])
        vIn = np.clip(float(fmCal["vDcOp"]) + float(fmCal["vScaleOp"]) * zMat, vg[0], vg[-1])
        act = np.interp(vIn, vg, fn)
    aChw = np.transpose(act, (0, 3, 1, 2))
    p1 = passiveAvgPool2x2(aChw)
    if poolGrid == 4:
        return np.ascontiguousarray(p1.reshape(n, cOut * 16), dtype=np.float64)
    p2 = passiveAvgPool2x2(p1)
    return np.ascontiguousarray(p2.reshape(n, cOut * 4), dtype=np.float64)


def standardizeSplit(
    xTr: np.ndarray,
    xVal: np.ndarray,
    xTe: np.ndarray,
    clipSigma: float = 3.0,
) -> Dict[str, Any]:
    """Fit mean/std strictly on ``xTr`` and scale all splits into [-1, +1]."""
    mu = np.mean(xTr, axis=0, dtype=np.float64)
    sd = np.std(xTr, axis=0, dtype=np.float64) + 1e-6

    def _tf(xArr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(
            np.clip((xArr.astype(np.float64) - mu) / sd, -clipSigma, clipSigma) / clipSigma,
            dtype=np.float32,
        )

    return {
        "xTr": _tf(xTr),
        "xVal": _tf(xVal),
        "xTe": _tf(xTe),
        "mu": mu.astype(np.float64),
        "sd": sd.astype(np.float64),
        "clipSigma": float(clipSigma),
    }


def _normalizeDatasetName(name: str) -> str:
    key = name.strip().lower().replace("-", "").replace("_", "")
    if key in ("fashionmnist", "fmnist"):
        return "fashionMnist"
    if key == "mnist":
        return "mnist"
    if key in ("ucidigits", "digits"):
        return "uciDigits"
    raise ValueError(f"Unknown vision dataset: {name!r}. Use 'mnist', 'fashionMnist', or 'uciDigits'.")


def _readOrDownloadIdx(canonName: str, root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    subDir = "FashionMNIST" if canonName == "fashionMnist" else "MNIST"
    rawDir = root / subDir / "raw"
    trImgP = rawDir / "train-images-idx3-ubyte"
    trLblP = rawDir / "train-labels-idx1-ubyte"
    teImgP = rawDir / "t10k-images-idx3-ubyte"
    teLblP = rawDir / "t10k-labels-idx1-ubyte"
    if all(p.is_file() for p in (trImgP, trLblP, teImgP, teLblP)):
        x60 = np.frombuffer(trImgP.read_bytes(), dtype=np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255.0
        y60 = np.frombuffer(trLblP.read_bytes(), dtype=np.uint8, offset=8).astype(np.int64)
        xTe = np.frombuffer(teImgP.read_bytes(), dtype=np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255.0
        yTe = np.frombuffer(teLblP.read_bytes(), dtype=np.uint8, offset=8).astype(np.int64)
        return x60, y60, xTe, yTe, subDir

    import torchvision
    dsCls = torchvision.datasets.FashionMNIST if canonName == "fashionMnist" else torchvision.datasets.MNIST
    trDs = dsCls(root=str(root), train=True, download=True)
    teDs = dsCls(root=str(root), train=False, download=True)
    x60 = trDs.data.numpy().astype(np.float32) / 255.0
    y60 = trDs.targets.numpy().astype(np.int64)
    xTe = teDs.data.numpy().astype(np.float32) / 255.0
    yTe = teDs.targets.numpy().astype(np.int64)
    return x60, y60, xTe, yTe, dsCls.__name__


def loadVisionDataset(
    name: str,
    seed: int = 42,
    nVal: int = 5000,
    nOdeTest: int = 500,
    cacheDir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load zero-leakage vision dataset with precomputed DCT, FFT, and 8x8 views.

    For ``mnist`` and ``fashionMnist``, splits the official 60,000 training set
    into 55,000 train and ``nVal`` (default 5,000) stratified validation samples,
    leaving the official 10,000 test set untouched until final evaluation.
    """
    root = ensureDirs(cacheDir)
    canon = _normalizeDatasetName(name)

    if canon in ("fashionMnist", "mnist"):
        x60, y60, xTe, yTe, clsLabel = _readOrDownloadIdx(canon, root)
        sssVal = StratifiedShuffleSplit(n_splits=1, test_size=nVal, random_state=seed)
        trIdx, valIdx = next(sssVal.split(x60, y60))
        xTr, yTr = np.ascontiguousarray(x60[trIdx]), np.ascontiguousarray(y60[trIdx])
        xVal, yVal = np.ascontiguousarray(x60[valIdx]), np.ascontiguousarray(y60[valIdx])

        nOdeEff = min(int(nOdeTest), len(yTe))
        if nOdeEff < len(yTe):
            sssOde = StratifiedShuffleSplit(n_splits=1, train_size=nOdeEff, random_state=seed)
            odeIdx, _ = next(sssOde.split(xTe, yTe))
            odeIdx = np.sort(odeIdx).astype(np.int64)
        else:
            odeIdx = np.arange(len(yTe), dtype=np.int64)

        kDct128 = buildDct2Matrix(28, 28, 128)
        dTr = xTr.reshape(len(xTr), 784).astype(np.float64) @ kDct128
        dVal = xVal.reshape(len(xVal), 784).astype(np.float64) @ kDct128
        dTe = xTe.reshape(len(xTe), 784).astype(np.float64) @ kDct128
        dctStd = standardizeSplit(dTr, dVal, dTe, clipSigma=3.0)

        kFft64 = buildFft2ComplexMatrix(28, 28, 64)
        fTr = (xTr.reshape(len(xTr), 784).astype(np.float64) @ kFft64).astype(np.complex64)
        fVal = (xVal.reshape(len(xVal), 784).astype(np.float64) @ kFft64).astype(np.complex64)
        fTe = (xTe.reshape(len(xTe), 784).astype(np.float64) @ kFft64).astype(np.complex64)
        fftRms = np.sqrt(np.mean(np.abs(fTr.astype(np.complex128)) ** 2, axis=0) + 1e-8)

        xTr8 = downsampleSquare(xTr, 8).astype(np.float32)
        xVal8 = downsampleSquare(xVal, 8).astype(np.float32)
        xTe8 = downsampleSquare(xTe, 8).astype(np.float32)

        classNames = list(fashionClassNames) if canon == "fashionMnist" else list(digitClassNames)
        binThresh = 0.28 if canon == "fashionMnist" else 0.16
        allowHflip = canon == "fashionMnist"
        srcDesc = (
            f"torchvision.{clsLabel} ({len(yTr)} train / {len(yVal)} val / "
            f"{len(yTe)} official test, stratified {len(odeIdx)} ODE subset)"
        )
    else:
        digits = load_digits()
        imgs = digits.images.astype(np.float32) / 16.0
        yAll = digits.target.astype(np.int64)
        sssTe = StratifiedShuffleSplit(n_splits=1, test_size=540, random_state=seed)
        trAllIdx, teIdx = next(sssTe.split(imgs, yAll))
        valSize = min(200, len(trAllIdx) // 5)
        sssVal = StratifiedShuffleSplit(n_splits=1, test_size=valSize, random_state=seed)
        trRel, valRel = next(sssVal.split(imgs[trAllIdx], yAll[trAllIdx]))
        trIdx = trAllIdx[trRel]
        valIdx = trAllIdx[valRel]

        xTr8, yTr = np.ascontiguousarray(imgs[trIdx]), np.ascontiguousarray(yAll[trIdx])
        xVal8, yVal = np.ascontiguousarray(imgs[valIdx]), np.ascontiguousarray(yAll[valIdx])
        xTe8, yTe = np.ascontiguousarray(imgs[teIdx]), np.ascontiguousarray(yAll[teIdx])
        xTr, xVal, xTe = xTr8, xVal8, xTe8
        odeIdx = np.arange(min(int(nOdeTest), len(yTe)), dtype=np.int64)

        kDct128 = buildDct2Matrix(8, 8, 64)
        dTr = xTr8.reshape(len(xTr8), 64).astype(np.float64) @ kDct128
        dVal = xVal8.reshape(len(xVal8), 64).astype(np.float64) @ kDct128
        dTe = xTe8.reshape(len(xTe8), 64).astype(np.float64) @ kDct128
        dctStd = standardizeSplit(dTr, dVal, dTe, clipSigma=3.0)

        kFft64 = buildFft2ComplexMatrix(8, 8, 32)
        fTr = (xTr8.reshape(len(xTr8), 64).astype(np.float64) @ kFft64).astype(np.complex64)
        fVal = (xVal8.reshape(len(xVal8), 64).astype(np.float64) @ kFft64).astype(np.complex64)
        fTe = (xTe8.reshape(len(xTe8), 64).astype(np.float64) @ kFft64).astype(np.complex64)
        fftRms = np.sqrt(np.mean(np.abs(fTr.astype(np.complex128)) ** 2, axis=0) + 1e-8)

        classNames = list(digitClassNames)
        binThresh = 0.25
        allowHflip = False
        srcDesc = f"sklearn.datasets.load_digits ({len(yTr)} train / {len(yVal)} val / {len(yTe)} test)"

    return {
        "name": canon,
        "source": srcDesc,
        "classNames": classNames,
        "binThresh": binThresh,
        "allowHflip": allowHflip,
        "trIdx": trIdx.astype(np.int64),
        "valIdx": valIdx.astype(np.int64),
        "odeTestIdx": odeIdx,
        "xTr28": xTr,
        "yTr": yTr,
        "xVal28": xVal,
        "yVal": yVal,
        "xTe28": xTe,
        "yTe": yTe,
        "xTr8": xTr8,
        "xVal8": xVal8,
        "xTe8": xTe8,
        "xTrQ4x16": extractQuadrants4x16(xTr8),
        "xTeQ4x16": extractQuadrants4x16(xTe8),
        "kDct128": kDct128,
        "dctTrRaw": dTr.astype(np.float32),
        "dctValRaw": dVal.astype(np.float32),
        "dctTeRaw": dTe.astype(np.float32),
        "dctTr": dctStd["xTr"],
        "dctVal": dctStd["xVal"],
        "dctTe": dctStd["xTe"],
        "dctMu": dctStd["mu"],
        "dctSd": dctStd["sd"],
        "kFft64": kFft64,
        "fftTr64": (fTr / fftRms[None, :]).astype(np.complex64),
        "fftVal64": (fVal / fftRms[None, :]).astype(np.complex64),
        "fftTe64": (fTe / fftRms[None, :]).astype(np.complex64),
        "fftRms": fftRms,
    }


def applyContrastShift(xImgs: np.ndarray, scale: float) -> np.ndarray:
    """Apply multiplicative contrast shift clipped to [0.0, 2.5]."""
    return np.clip(np.asarray(xImgs, dtype=np.float64) * float(scale), 0.0, 2.5)


def applyBipolarNoise(
    imgsL: np.ndarray,
    flipProb: float = 0.25,
    thresh: float = 0.28,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return clean and bit-flipped bipolar {-1, +1} grids for Ising MRF denoising."""
    rng = np.random.default_rng(seed)
    cleanBin = np.where(imgsL >= thresh, 1.0, -1.0)
    flips = rng.random(cleanBin.shape) < float(flipProb)
    noisyBin = np.where(flips, -cleanBin, cleanBin)
    return cleanBin, noisyBin


def buildSplitContinualTasks(dataset: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Split a 10-class dataset dictionary into Task A (0..4) and Task B (5..9)."""
    def _subset(lo: int, hi: int) -> Dict[str, np.ndarray]:
        mTr = (dataset["yTr"] >= lo) & (dataset["yTr"] <= hi)
        mTe = (dataset["yTe"] >= lo) & (dataset["yTe"] <= hi)
        return {
            "xTr8": dataset["xTr8"][mTr],
            "dctTr": dataset["dctTr"][mTr],
            "yTr": dataset["yTr"][mTr],
            "xTe8": dataset["xTe8"][mTe],
            "dctTe": dataset["dctTe"][mTe],
            "yTe": dataset["yTe"][mTe],
        }

    return _subset(0, 4), _subset(5, 9)


def buildCompositional2x2Scenes(
    x8: np.ndarray,
    y: np.ndarray,
    nScenes: int = 80,
    numClasses: int = 4,
    seed: int = 777,
) -> Dict[str, Any]:
    """Assemble 2x2 visual scenes with four distinct classes per scene."""
    rng = np.random.default_rng(seed)
    byCls = [np.where(y == cls)[0] for cls in range(numClasses)]
    scenes = np.empty((nScenes, 4, 8, 8), dtype=np.float64)
    labels = np.empty((nScenes, 4), dtype=np.int64)
    for s in range(nScenes):
        perm = rng.permutation(numClasses)[:4]
        labels[s] = perm
        for q, cls in enumerate(perm):
            scenes[s, q] = x8[int(rng.choice(byCls[cls]))]
    return {
        "scenes4x8x8": scenes,
        "labels4": labels,
        "roleNames": ["Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right"],
    }


def load2dManifolds(nTrain: int = 240, nTest: int = 160, seed: int = 42) -> Dict[str, Any]:
    """Generate standardized Two Moons and Concentric Circles 2D benchmarks."""
    xM, yM = make_moons(n_samples=nTrain + nTest, noise=0.16, random_state=seed)
    xC, yC = make_circles(n_samples=nTrain + nTest, noise=0.10, factor=0.45, random_state=seed + 1)

    def _split(xArr: np.ndarray, yArr: np.ndarray) -> Dict[str, np.ndarray]:
        mu = np.mean(xArr[:nTrain], axis=0)
        sd = np.std(xArr[:nTrain], axis=0) + 1e-6
        xn = (xArr - mu) / sd
        return {
            "xTr": xn[:nTrain],
            "yTr": yArr[:nTrain].astype(np.int64),
            "xTe": xn[nTrain:],
            "yTe": yArr[nTrain:].astype(np.int64),
        }

    return {"moons": _split(xM, yM), "circles": _split(xC, yC)}


def _parseHillenbrandVowdata(
    filepath: Path,
    speakerGroup: str = "w",
    vowels: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    targetVowels = list(romera7Vowels) if vowels is None else vowels
    vMap = {v: i for i, v in enumerate(targetVowels)}
    rowsF: List[List[float]] = []
    rowsY: List[int] = []
    rowsSpk: List[str] = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            toks = line.strip().split()
            if len(toks) < 6:
                continue
            code = toks[0].lower()
            if len(code) < 5 or code[0] not in ("m", "w", "b", "g"):
                continue
            if speakerGroup != "all" and code[0] != speakerGroup:
                continue
            vStr = code[3:]
            if vStr not in vMap:
                continue
            try:
                dur = float(toks[1])
                f0 = float(toks[2])
                f1 = float(toks[3])
                f2 = float(toks[4])
                f3 = float(toks[5])
            except ValueError:
                continue
            if f1 <= 0 or f2 <= 0 or f3 <= 0:
                continue
            rowsF.append([f1, f2, f3, f0, dur])
            rowsY.append(vMap[vStr])
            rowsSpk.append(code[:3])
    if len(rowsF) < 50:
        return None
    return {
        "xRaw": np.array(rowsF, dtype=np.float64),
        "y": np.array(rowsY, dtype=np.int64),
        "speakers": rowsSpk,
        "vowelNames": targetVowels,
    }


def loadSpokenVowels(
    speakerGroup: str = "w",
    seed: int = 42,
    valFrac: float = 0.20,
    cacheDir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load speaker-disjoint 7-vowel formants (Hillenbrand 1995 or UCI Deterding v2)."""
    root = ensureDirs(cacheDir)
    h95Path = root / "hillenbrand_vowdata.dat"
    if not h95Path.exists():
        for url in hillenbrandUrls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LarshNeuronBenchmark/1.0"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw = resp.read()
                if len(raw) > 10000 and b"iy" in raw:
                    h95Path.write_bytes(raw)
                    break
            except Exception:
                continue

    parsed = _parseHillenbrandVowdata(h95Path, speakerGroup=speakerGroup) if h95Path.exists() else None
    if parsed is not None:
        xAll = parsed["xRaw"]
        yAll = parsed["y"]
        uniqSpk = sorted(set(parsed["speakers"]))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(uniqSpk))
        nTrSpk = int(round(0.70 * len(uniqSpk)))
        trSpks = {uniqSpk[i] for i in perm[:nTrSpk]}
        trMask = np.array([s in trSpks for s in parsed["speakers"]], dtype=bool)
        teMask = ~trMask
        xTrAll, yTrAll = xAll[trMask], yAll[trMask]
        xTeRaw, yTe = xAll[teMask], yAll[teMask]
        dsName = "hillenbrand1995Vowels7"
        srcDesc = (
            f"Hillenbrand et al. (1995, JASA 97:3099) speaker formants "
            f"(group='{speakerGroup}', {len(uniqSpk)} speakers, 70/30 speaker-disjoint split)"
        )
        vowelNames = parsed["vowelNames"]
        featNames = ["f1Hz", "f2Hz", "f3Hz", "f0Hz", "durMs"]
        isHillenbrand = True
    else:
        from sklearn.datasets import fetch_openml
        oml = fetch_openml(name="vowel", version=2, as_frame=True, data_home=str(root))
        df = oml.frame
        featCols = [c for c in df.columns if c.lower().startswith("feature") or c.lower().startswith("x")]
        if len(featCols) < 4:
            featCols = [c for c in df.columns if "feature" in c.lower()]
        xRaw = df[featCols].to_numpy(dtype=np.float64)
        yRaw = df[oml.target.name].astype("category").cat.codes.to_numpy(dtype=np.int64)
        catNames = list(df[oml.target.name].astype("category").cat.categories)
        keep = yRaw < 7
        x7, y7 = xRaw[keep], yRaw[keep]
        if "Train_or_Test" in df.columns:
            trMask = df["Train_or_Test"].astype(str).to_numpy()[keep] == "Train"
            teMask = ~trMask
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
            trI, _ = next(sss.split(x7, y7))
            trMask = np.zeros(len(y7), dtype=bool)
            trMask[trI] = True
            teMask = ~trMask
        xTrAll, yTrAll = x7[trMask], y7[trMask]
        xTeRaw, yTe = x7[teMask], y7[teMask]
        dsName = "uciDeterdingVowels7"
        srcDesc = "UCI / Deterding (1989) Spoken Vowels (OpenML v2, speaker-disjoint split, 7 vowels)"
        vowelNames = [str(catNames[i]) for i in range(7)]
        featNames = list(featCols)
        isHillenbrand = False

    sssVal = StratifiedShuffleSplit(n_splits=1, test_size=valFrac, random_state=seed)
    trI, vaI = next(sssVal.split(xTrAll, yTrAll))
    std = standardizeSplit(xTrAll[trI], xTrAll[vaI], xTeRaw, clipSigma=3.0)
    muFull = np.mean(xTrAll, axis=0)
    sdFull = np.std(xTrAll, axis=0) + 1e-6

    return {
        "name": dsName,
        "source": srcDesc,
        "vowelNames": vowelNames,
        "featureNames": featNames,
        "numClasses": len(vowelNames),
        "isHillenbrandExact": isHillenbrand,
        "xTrRaw": xTrAll,
        "xTeRaw": xTeRaw,
        "xTr": std["xTr"],
        "yTr": yTrAll[trI],
        "xVal": std["xVal"],
        "yVal": yTrAll[vaI],
        "xTe": std["xTe"],
        "yTe": yTe,
        "mu": std["mu"],
        "sd": std["sd"],
        "xTrFull": (np.clip((xTrAll - muFull) / sdFull, -3.0, 3.0) / 3.0).astype(np.float32),
        "yTrFull": yTrAll,
        "xTeFull": (np.clip((xTeRaw - muFull) / sdFull, -3.0, 3.0) / 3.0).astype(np.float32),
        "muFull": muFull,
        "sdFull": sdFull,
        "nTrainTotal": int(len(yTrAll)),
        "nTest": int(len(yTe)),
    }


def generateAoaWaveforms(
    anglesDeg: Optional[Sequence[float]] = None,
    nBins: int = 7,
    maxLagPs: float = 6.0,
    nPerAngle: int = 12,
    jitterPs: float = 0.25,
    seed: int = 314,
) -> Dict[str, Any]:
    """Generate planar-wavefront differential arrival-time lags across [-60, +60] deg."""
    if anglesDeg is None:
        angles = np.linspace(-60.0, 60.0, int(nBins), dtype=np.float64)
    else:
        angles = np.asarray(anglesDeg, dtype=np.float64)
    rng = np.random.default_rng(seed + len(angles))
    lagsNom = maxLagPs * np.sin(np.radians(angles)) / np.sin(np.radians(60.0))
    lagsAll: List[float] = []
    yAll: List[int] = []
    angAll: List[float] = []
    for ci, (ang, ln) in enumerate(zip(angles, lagsNom)):
        for _ in range(nPerAngle):
            lagsAll.append(float(ln + rng.normal(0.0, jitterPs)))
            yAll.append(ci)
            angAll.append(float(ang))
    return {
        "nBins": int(len(angles)),
        "anglesDeg": angles,
        "lagsNomPs": lagsNom,
        "lagsPs": np.array(lagsAll, dtype=np.float64),
        "y": np.array(yAll, dtype=np.int64),
        "anglesSampleDeg": np.array(angAll, dtype=np.float64),
        "jitterPs": float(jitterPs),
    }


def generateEqualRmsPulses(
    shapes: Sequence[str] = ("saw_fall", "saw_rise", "square50", "spike15"),
    fInGhz: float = 64.0,
    vDc: float = 0.44,
    vRms: float = 0.14,
    nSamples: int = 200,
    nCycles: float = 2.0,
    noiseStd: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample equal-RMS asymmetric pulse morphologies over ``nCycles`` cycles."""
    tAxis = np.linspace(0.0, nCycles / (fInGhz * 1e9), int(nSamples), dtype=np.float64)
    phase = np.mod(tAxis * (fInGhz * 1e9), 1.0)
    rng = np.random.default_rng(seed)
    waveforms: Dict[str, np.ndarray] = {}
    for shape in shapes:
        if shape == "saw_fall":
            raw = 1.0 - 2.0 * phase
        elif shape == "saw_rise":
            raw = 2.0 * phase - 1.0
        elif shape == "square50":
            raw = np.where(phase < 0.5, 1.0, -1.0)
        elif shape == "spike15":
            raw = np.where(phase < 0.15, 1.0, 0.0)
        else:
            raise ValueError(f"Unsupported waveform shape: {shape!r}")
        centered = raw - np.mean(raw)
        normed = centered / max(float(np.std(centered)), 1e-12) * float(vRms)
        if noiseStd > 0.0:
            normed = normed + rng.normal(0.0, noiseStd, size=normed.shape)
        waveforms[shape] = vDc + normed
    return {
        "tS": tAxis,
        "tPs": tAxis * 1e12,
        "fInGhz": float(fInGhz),
        "vDc": float(vDc),
        "vRms": float(vRms),
        "shapes": list(shapes),
        "waveformsV": waveforms,
    }


__all__ = [
    "applyBipolarNoise",
    "applyContrastShift",
    "applySharedPatchFrontendSurr",
    "benchDir",
    "buildCompositional2x2Scenes",
    "buildDct2Matrix",
    "buildFft2ComplexMatrix",
    "buildSharedPatchFrontendWeights",
    "buildSplitContinualTasks",
    "dataDir",
    "digitClassNames",
    "downsample28To8",
    "downsampleSquare",
    "ensureDirs",
    "extractDct2Features",
    "extractFft2Complex",
    "extractPatches4x4",
    "extractQuadrants4x16",
    "fashionClassNames",
    "figuresDir",
    "generateAoaWaveforms",
    "generateEqualRmsPulses",
    "hillenbrandUrls",
    "load2dManifolds",
    "loadSpokenVowels",
    "loadVisionDataset",
    "passiveAvgPool2x2",
    "resultsDir",
    "romera7Vowels",
    "standardizeSplit",
]
