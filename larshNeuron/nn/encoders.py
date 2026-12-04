# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""NumPy spatial, spectral, patch, and bipolar-noise input encoders for D=16 tiling."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


def _calField(cal: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in cal:
            return cal[key]
    raise KeyError(f"Missing calibration field; tried {keys}.")


def _dct1dRows(numModes: int, length: int) -> np.ndarray:
    k = np.arange(numModes, dtype=np.float64)[:, None]
    n = np.arange(length, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * length)) * np.sqrt(2.0 / length)
    mat[0] *= 1.0 / np.sqrt(2.0)
    return mat


def buildDct2Matrix(height: int, width: int, kDim: int) -> np.ndarray:
    """Return ``[height*width, kDim]`` orthonormal zig-zag 2D-DCT projection matrix."""
    h, w, kd = int(height), int(width), int(kDim)
    if kd <= 0 or kd > h * w:
        raise ValueError(f"kDim={kd} must lie in [1, {h * w}].")
    lim = min(max(h, w), int(np.ceil(np.sqrt(2.0 * kd))) + 2)
    limH = min(h, max(lim, 1))
    limW = min(w, max(lim, 1))
    zz: List[Tuple[int, int]] = []
    for s in range(limH + limW - 1):
        if s % 2 == 0:
            rStart = min(s, limH - 1)
            rEnd = max(0, s - limW + 1)
            for r in range(rStart, rEnd - 1, -1):
                zz.append((r, s - r))
        else:
            rStart = max(0, s - limW + 1)
            rEnd = min(s, limH - 1)
            for r in range(rStart, rEnd + 1):
                zz.append((r, s - r))
        if len(zz) >= kd:
            break
    zz = zz[:kd]
    dh = _dct1dRows(limH, h)
    dw = _dct1dRows(limW, w)
    basis = np.column_stack([(dh[r][:, None] * dw[c][None, :]).ravel() for r, c in zz])
    return np.ascontiguousarray(basis, dtype=np.float64)


def extractDct2(images: np.ndarray, kDim: int) -> np.ndarray:
    """Project batch ``[N, H, W]`` onto the first ``kDim`` zig-zag 2D-DCT modes."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image batch [N, H, W], got shape {arr.shape}.")
    n, h, w = arr.shape
    basis = buildDct2Matrix(h, w, kDim)
    return np.ascontiguousarray(arr.reshape(n, h * w) @ basis)


def buildFft2ComplexMatrix(height: int, width: int, kComplex: int) -> np.ndarray:
    """Return ``[height*width, kComplex]`` complex128 low-frequency 2D-FFT basis."""
    h, w, kc = int(height), int(width), int(kComplex)
    if kc <= 0:
        raise ValueError(f"kComplex must be positive, got {kc}.")
    rad = max(5, int(np.ceil(np.sqrt(kc))) + 2)
    radR = min(rad, h // 2)
    radC = min(rad, w // 2)
    coords: List[Tuple[int, int]] = []
    for r in range(0, radR + 1):
        for col in range(-radC, radC + 1):
            if r == 0 and col < 0:
                continue
            coords.append((r % h, col % w))

    def _radiusKey(rc: Tuple[int, int]) -> Tuple[int, int, int]:
        rr = rc[0] if rc[0] <= h // 2 else rc[0] - h
        cc = rc[1] if rc[1] <= w // 2 else rc[1] - w
        return (rr * rr + cc * cc, abs(rr), abs(cc))

    uniqueCoords = sorted(list(dict.fromkeys(coords)), key=_radiusKey)[:kc]
    if len(uniqueCoords) < kc:
        raise ValueError(
            f"Requested kComplex={kc} exceeds unique non-conjugate modes ({len(uniqueCoords)}) for {h}x{w}."
        )
    rIdx = np.arange(h, dtype=np.float64)[:, None]
    cIdx = np.arange(w, dtype=np.float64)[None, :]
    scale = 1.0 / np.sqrt(float(h * w))
    basis = np.column_stack([
        (np.exp(-2j * np.pi * (r * rIdx / float(h) + col * cIdx / float(w))) * scale).ravel()
        for r, col in uniqueCoords
    ])
    return np.ascontiguousarray(basis, dtype=np.complex128)


def extractFft2Complex(images: np.ndarray, kComplex: int) -> np.ndarray:
    """Project batch ``[N, H, W]`` onto ``kComplex`` non-conjugate low-frequency FFT modes."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image batch [N, H, W], got shape {arr.shape}.")
    n, h, w = arr.shape
    basis = buildFft2ComplexMatrix(h, w, kComplex)
    return np.ascontiguousarray(arr.reshape(n, h * w) @ basis)


_downsampleCache: Dict[Tuple[int, int], np.ndarray] = {}


def downsampleSquare(images: np.ndarray, outSize: int) -> np.ndarray:
    """Exact area-averaged downsampling from ``[N, H, H]`` in ``[0, 1]`` to ``[N, outSize, outSize]``."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D batch [N, H, W], got shape {arr.shape}.")
    n, h, w = arr.shape
    if h != w:
        raise ValueError(f"Expected square images, got {(h, w)}.")
    outS = int(outSize)
    if outS <= 0:
        raise ValueError(f"outSize must be positive, got {outS}.")
    if h == outS:
        return arr.copy()
    key = (h, outS)
    kernel = _downsampleCache.get(key)
    if kernel is None:
        weights1d = np.zeros((outS, h), dtype=np.float64)
        edges = np.linspace(0.0, float(h), outS + 1)
        for b in range(outS):
            lo, hi = edges[b], edges[b + 1]
            span = hi - lo
            for j in range(h):
                overlap = max(0.0, min(hi, j + 1.0) - max(lo, float(j)))
                weights1d[b, j] = overlap / span
        kernel = np.ascontiguousarray(np.kron(weights1d, weights1d).T, dtype=np.float64)
        _downsampleCache[key] = kernel
    out = (arr.reshape(n, h * h) @ kernel).reshape(n, outS, outS)
    return np.clip(out, 0.0, 1.0)


def applyBipolarNoise(
    imagesL: np.ndarray,
    flipProb: float = 0.25,
    thresh: float = 0.28,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray]:
    """Binarize images to ``{-1.0, +1.0}`` and flip spins with probability ``flipProb``."""
    arr = np.asarray(imagesL, dtype=np.float64)
    rng = np.random.default_rng(seed)
    cleanPm1 = np.where(arr >= float(thresh), 1.0, -1.0)
    flips = rng.random(cleanPm1.shape) < float(flipProb)
    noisyPm1 = np.where(flips, -cleanPm1, cleanPm1)
    return cleanPm1, noisyPm1


def extractPatches4x4(
    images: np.ndarray,
    stride: int = 3,
    pad: int = 1,
) -> np.ndarray:
    """Extract overlapping 4x4 (``D = 16``) patches from ``[N, H, W]`` -> ``[N, Ho, Wo, 16]``.

    On standard 28x28 inputs with ``stride = 3`` and ``pad = 1`` this produces
    ``9 x 9 = 81`` tiles matching exact Mod-6 ``D = 16`` I/Q width.
    """
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image batch [N, H, W], got shape {arr.shape}.")
    n, h, w = arr.shape
    st = int(stride)
    pd = int(pad)
    if pd > 0:
        padded = np.pad(arr, ((0, 0), (pd, pd), (pd, pd)), mode="constant", constant_values=0.0)
    else:
        padded = arr
    hOut = (h + 2 * pd - 4) // st + 1
    wOut = (w + 2 * pd - 4) // st + 1
    out = np.empty((n, hOut, wOut, 16), dtype=np.float32)
    for r in range(hOut):
        r0 = st * r
        for c in range(wOut):
            c0 = st * c
            out[:, r, c, :] = padded[:, r0:r0 + 4, c0:c0 + 4].reshape(n, 16)
    return out


def passiveAvgPool2x2(x: np.ndarray) -> np.ndarray:
    """Passive 4-wire 2x2 average pooling (0 extra active transistors).

    Maps ``[N, C, H, W]`` to ``[N, C, H//2, W//2]`` with floor rounding on odd borders.
    """
    arr = np.asarray(x)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4-axis tensor [N, C, H, W], got shape {arr.shape}.")
    h2 = (arr.shape[2] // 2) * 2
    w2 = (arr.shape[3] // 2) * 2
    return 0.25 * (
        arr[:, :, 0:h2:2, 0:w2:2]
        + arr[:, :, 0:h2:2, 1:w2:2]
        + arr[:, :, 1:h2:2, 0:w2:2]
        + arr[:, :, 1:h2:2, 1:w2:2]
    )


def buildSharedPatchFrontendWeights(cOut: int = 16, seed: int = 2026) -> np.ndarray:
    """Build fixed orthogonalized 4x4 (``D = 16``) spatial filter bank in ``[-1, +1]``.

    Combines 8 oriented zero-mean 4x4 Gabor-like edge/bar filters with QR-orthogonalized
    random projections, row-normalized to the physical bitline carrier amplitude rail.
    """
    co = int(cOut)
    if co <= 0:
        raise ValueError(f"cOut must be positive, got {co}.")
    rng = np.random.default_rng(seed)
    bank = np.zeros((max(co, 16), 16), dtype=np.float64)
    y, x = np.mgrid[-1.5:2.0:1.0, -1.5:2.0:1.0]
    for i in range(4):
        th = i * np.pi / 4.0
        xr = x * np.cos(th) + y * np.sin(th)
        yr = -x * np.sin(th) + y * np.cos(th)
        env = np.exp(-(xr ** 2 + 0.6 * yr ** 2) / 2.2)
        fSin = env * np.sin(1.4 * xr)
        fCos = env * np.cos(1.4 * xr)
        fSin -= fSin.mean()
        fCos -= fCos.mean()
        bank[2 * i] = fSin.ravel() / (np.linalg.norm(fSin) + 1.0e-9)
        bank[2 * i + 1] = fCos.ravel() / (np.linalg.norm(fCos) + 1.0e-9)

    randMat = rng.normal(0.0, 1.0, size=(16, max(co, 16)))
    qMat, _ = np.linalg.qr(randMat)
    bank[8:16] = qMat.T[:8]
    if co > 16:
        extra = rng.normal(0.0, 1.0, size=(co - 16, 16))
        extra -= extra.mean(axis=1, keepdims=True)
        extra /= np.linalg.norm(extra, axis=1, keepdims=True) + 1.0e-9
        bank[16:co] = extra

    w = bank[:co].copy()
    w /= np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1.0e-9)
    return np.ascontiguousarray(w, dtype=np.float64)


def applySharedPatchFrontendSurrogate(
    images: np.ndarray,
    wFrontend: np.ndarray,
    fmCal: Mapping[str, Any],
    poolGrid: int = 2,
    useDiff26t: bool = False,
    stride: int = 3,
    pad: int = 1,
) -> np.ndarray:
    """Run fixed 4x4 Mod-6 patch filter bank with calibrated activation and passive pooling.

    Returns flattened features ``[N, cOut * poolGrid * poolGrid]``.
    """
    patches = extractPatches4x4(images, stride=stride, pad=pad)
    n, hOut, wOut, _ = patches.shape
    wFe = np.asarray(wFrontend, dtype=np.float64)
    cOut = wFe.shape[0]
    z = (patches.reshape(-1, 16).astype(np.float64) @ wFe.T).reshape(n, hOut, wOut, cOut)

    if useDiff26t:
        zg = np.asarray(_calField(fmCal, "zDiffGrid", "z_diff_grid"), dtype=np.float64)
        gd = np.asarray(_calField(fmCal, "gDiffRaw", "g_diff_raw"), dtype=np.float64)
        gMax = float(_calField(fmCal, "gDiffMax", "g_diff_max"))
        act = np.interp(np.clip(z * 0.75, zg[0], zg[-1]), zg, gd / max(gMax, 1.0e-6))
    else:
        vg = np.asarray(_calField(fmCal, "vGrid", "v_grid"), dtype=np.float64)
        fg = np.asarray(_calField(fmCal, "fGhz", "f_ghz"), dtype=np.float64)
        fMax = float(_calField(fmCal, "fMaxGhz", "f_max_ghz"))
        vDc = float(_calField(fmCal, "vDcOp", "v_dc_op"))
        vSc = float(_calField(fmCal, "vScaleOp", "v_scale_op"))
        vIn = np.clip(vDc + vSc * z, vg[0], vg[-1])
        act = np.interp(vIn, vg, fg / max(fMax, 1.0e-6))

    actChw = np.transpose(act, (0, 3, 1, 2))
    p1 = passiveAvgPool2x2(actChw)
    if int(poolGrid) == 4 or p1.shape[2] < 2 or p1.shape[3] < 2:
        return np.ascontiguousarray(p1.reshape(n, -1), dtype=np.float64)
    p2 = passiveAvgPool2x2(p1)
    return np.ascontiguousarray(p2.reshape(n, -1), dtype=np.float64)


def standardizeSplit(
    xTrain: np.ndarray,
    xVal: Optional[np.ndarray] = None,
    xTest: Optional[np.ndarray] = None,
    clipSigma: float = 3.0,
) -> Dict[str, Any]:
    """Standardize splits using strictly training-set mean/std and map to ``[-1, +1]``."""
    xTr = np.asarray(xTrain, dtype=np.float64)
    mu = np.mean(xTr, axis=0, dtype=np.float64)
    sd = np.std(xTr, axis=0, dtype=np.float64) + 1.0e-6
    cs = float(clipSigma)
    if cs <= 0.0:
        raise ValueError(f"clipSigma must be positive, got {cs}.")

    def _transform(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return np.ascontiguousarray(np.clip((arr - mu) / sd, -cs, cs) / cs, dtype=np.float32)

    out: Dict[str, Any] = {
        "xTrain": _transform(xTr),
        "mu": mu.astype(np.float64),
        "sd": sd.astype(np.float64),
        "clipSigma": cs,
    }
    if xVal is not None:
        out["xVal"] = _transform(xVal)
    if xTest is not None:
        out["xTest"] = _transform(xTest)
    return out


def generateAoaDelays(
    numBins: int,
    maxLagPs: float = 6.0,
    samplesPerAngle: int = 10,
    jitterPs: float = 0.25,
    seed: int = 314,
) -> Dict[str, Any]:
    """Generate evenly spaced azimuth arrival angles over ``[-60, +60] deg`` and ps lags."""
    nb = int(numBins)
    angles = np.linspace(-60.0, 60.0, nb, dtype=np.float64)
    lagsNom = float(maxLagPs) * np.sin(np.radians(angles)) / np.sin(np.radians(60.0))
    rng = np.random.default_rng(int(seed) + nb)
    lagsAll: List[float] = []
    labelsAll: List[int] = []
    anglesAll: List[float] = []
    for clsIdx, (ang, lagNom) in enumerate(zip(angles, lagsNom)):
        for _ in range(int(samplesPerAngle)):
            lagsAll.append(float(lagNom + rng.normal(0.0, float(jitterPs))))
            labelsAll.append(clsIdx)
            anglesAll.append(float(ang))
    return {
        "numBins": nb,
        "anglesDeg": angles,
        "lagsNomPs": lagsNom,
        "lagsPs": np.asarray(lagsAll, dtype=np.float64),
        "labels": np.asarray(labelsAll, dtype=np.int64),
        "anglesSampleDeg": np.asarray(anglesAll, dtype=np.float64),
        "jitterPs": float(jitterPs),
    }


class Dct2Encoder:
    """Stateful orthonormal zig-zag 2D-DCT encoder with optional train-fit standardization."""

    def __init__(
        self,
        height: int = 28,
        width: int = 28,
        kDim: int = 64,
        clipSigma: Optional[float] = 3.0,
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.kDim = int(kDim)
        self.clipSigma = None if clipSigma is None else float(clipSigma)
        self.basis: np.ndarray = buildDct2Matrix(self.height, self.width, self.kDim)
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    def project(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim == 2 and arr.shape[1] == self.height * self.width:
            flat = arr
        elif arr.ndim == 3 and arr.shape[1:] == (self.height, self.width):
            flat = arr.reshape(arr.shape[0], self.height * self.width)
        else:
            raise ValueError(
                f"Expected [N, {self.height}, {self.width}] or flat images, got {arr.shape}."
            )
        return np.ascontiguousarray(flat @ self.basis, dtype=np.float64)

    def fit(self, images: np.ndarray) -> "Dct2Encoder":
        raw = self.project(images)
        self.mu = np.mean(raw, axis=0, dtype=np.float64)
        self.sd = np.std(raw, axis=0, dtype=np.float64) + 1.0e-6
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        raw = self.project(images)
        if self.mu is not None and self.sd is not None and self.clipSigma is not None:
            norm = np.clip((raw - self.mu) / self.sd, -self.clipSigma, self.clipSigma) / self.clipSigma
            return np.ascontiguousarray(norm, dtype=np.float32)
        return np.ascontiguousarray(raw, dtype=np.float32)

    def fitTransform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.transform(images)


class Fft2ComplexEncoder:
    """Stateful complex low-frequency 2D-FFT encoder with train-fit RMS normalization."""

    def __init__(self, height: int = 28, width: int = 28, kComplex: int = 64) -> None:
        self.height = int(height)
        self.width = int(width)
        self.kComplex = int(kComplex)
        self.basis: np.ndarray = buildFft2ComplexMatrix(self.height, self.width, self.kComplex)
        self.rms: Optional[np.ndarray] = None

    def project(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 3 or arr.shape[1:] != (self.height, self.width):
            raise ValueError(f"Expected [N, {self.height}, {self.width}], got {arr.shape}.")
        return np.ascontiguousarray(arr.reshape(arr.shape[0], self.height * self.width) @ self.basis)

    def fit(self, images: np.ndarray) -> "Fft2ComplexEncoder":
        raw = self.project(images)
        self.rms = np.sqrt(np.mean(np.abs(raw) ** 2, axis=0) + 1.0e-8)
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        raw = self.project(images)
        if self.rms is not None:
            raw = raw / self.rms[None, :]
        return np.ascontiguousarray(raw, dtype=np.complex64)

    def fitTransform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.transform(images)


class Patch4x4Encoder:
    """Extract overlapping 4x4 (``D = 16``) spatial tiles for native Mod-6 evaluation."""

    def __init__(self, stride: int = 3, pad: int = 1, flattenSpatial: bool = False) -> None:
        self.stride = int(stride)
        self.pad = int(pad)
        self.flattenSpatial = bool(flattenSpatial)

    def transform(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        patches = extractPatches4x4(arr, stride=self.stride, pad=self.pad)
        if self.flattenSpatial:
            return np.ascontiguousarray(patches.reshape(patches.shape[0], -1, 16))
        return patches

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.transform(images)


class SharedPatchFrontend:
    """Fixed 4x4 26T Mod-6 spatial patch front-end with 2x2 passive average pooling."""

    def __init__(
        self,
        cOut: int = 16,
        poolGrid: int = 2,
        useDiff26t: bool = False,
        fmCal: Optional[Mapping[str, Any]] = None,
        seed: int = 2026,
        stride: int = 3,
        pad: int = 1,
        clipSigma: Optional[float] = 3.0,
    ) -> None:
        self.cOut = int(cOut)
        self.poolGrid = int(poolGrid)
        self.useDiff26t = bool(useDiff26t)
        self.stride = int(stride)
        self.pad = int(pad)
        self.clipSigma = None if clipSigma is None else float(clipSigma)
        self.weights: np.ndarray = buildSharedPatchFrontendWeights(cOut=self.cOut, seed=seed)
        self.fmCal: Optional[Mapping[str, Any]] = fmCal
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    @property
    def coreTransistors(self) -> int:
        """Time-multiplexed 26T active transistor count for the fixed filter bank."""
        return self.cOut * 26

    def _getFmCal(self) -> Mapping[str, Any]:
        if self.fmCal is not None:
            return self.fmCal
        from .layers import resolveFmCalibration

        return resolveFmCalibration(None, vdd=0.75)

    def _extractRaw(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        return applySharedPatchFrontendSurrogate(
            arr,
            self.weights,
            self._getFmCal(),
            poolGrid=self.poolGrid,
            useDiff26t=self.useDiff26t,
            stride=self.stride,
            pad=self.pad,
        )

    def fit(self, images: np.ndarray) -> "SharedPatchFrontend":
        raw = self._extractRaw(images)
        self.mu = np.mean(raw, axis=0, dtype=np.float64)
        self.sd = np.std(raw, axis=0, dtype=np.float64) + 1.0e-6
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        raw = self._extractRaw(images)
        if self.mu is not None and self.sd is not None and self.clipSigma is not None:
            norm = np.clip((raw - self.mu) / self.sd, -self.clipSigma, self.clipSigma) / self.clipSigma
            return np.ascontiguousarray(norm, dtype=np.float32)
        return np.ascontiguousarray(raw, dtype=np.float32)

    def fitTransform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.transform(images)


class BipolarNoiseEncoder:
    """Area-averaged downsampler + bipolar ``{-1, +1}`` spin-flip channel for Ising grids."""

    def __init__(
        self,
        outSize: Optional[int] = 8,
        flipProb: float = 0.25,
        thresh: float = 0.28,
        seed: int = 101,
    ) -> None:
        self.outSize = None if outSize is None else int(outSize)
        self.flipProb = float(flipProb)
        self.thresh = float(thresh)
        self.seed = int(seed)

    def encode(
        self,
        images: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(images, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if self.outSize is not None:
            arr = downsampleSquare(arr, self.outSize)
        return applyBipolarNoise(
            arr,
            flipProb=self.flipProb,
            thresh=self.thresh,
            seed=self.seed if seed is None else int(seed),
        )

    def __call__(self, images: np.ndarray, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        return self.encode(images, seed=seed)


__all__ = [
    "buildDct2Matrix",
    "extractDct2",
    "buildFft2ComplexMatrix",
    "extractFft2Complex",
    "downsampleSquare",
    "applyBipolarNoise",
    "extractPatches4x4",
    "passiveAvgPool2x2",
    "buildSharedPatchFrontendWeights",
    "applySharedPatchFrontendSurrogate",
    "standardizeSplit",
    "generateAoaDelays",
    "Dct2Encoder",
    "Fft2ComplexEncoder",
    "Patch4x4Encoder",
    "SharedPatchFrontend",
    "BipolarNoiseEncoder",
]
