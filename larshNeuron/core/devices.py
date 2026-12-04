# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
Branchless, smooth, symmetric compact FinFET device current kernels.

Implemented across three compute backends with identical mathematical equations:
  - NumPy (vectorized CPU reference)
  - Numba (JIT-compiled scalar and parallel CPU kernels)
  - PyTorch (differentiable CPU / GPU tensor kernels)
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
    hasNumba = True
except ImportError:  # pragma: no cover
    hasNumba = False

    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


def _getTorch():
    """Lazy-import PyTorch to avoid startup latency and Windows OpenMP DLL conflicts."""
    import torch
    import torch.nn.functional as fNn
    return torch, fNn


hasTorch = True  # Checked lazily when backend='torch' is requested


# NumPy backend (vectorized)

def _softplusNp(u: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(u)) without overflow."""
    return np.where(u > 30.0, u, np.where(u < -30.0, np.exp(u), np.log1p(np.exp(np.clip(u, -30.0, 30.0)))))


def nmosIdsNumpy(vg, vd, vs, p: np.ndarray, vt: float):
    """
    Symmetric NMOS drain-to-source current Ids (A) with bulk tied to 0 V.
    Positive when vd > vs; smoothly reverses when vd < vs (e.g., pass gate M11).
    """
    i0, vth0, nSub, sigmaD, gammaB, alpha, theta, vdsat0, mDsat, beta, lam, kappa = p
    vdsSigned = vd - vs
    vds = np.sqrt(vdsSigned * vdsSigned + 1.0e-12)
    vLo = 0.5 * (vd + vs - vds)
    vgsEff = vg - vLo

    nvt = nSub * vt
    vth = vth0 - sigmaD * vds + gammaB * vLo
    u = (vgsEff - vth) / nvt
    q = _softplusNp(u)

    iSat = i0 * q * np.power(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vds / vdsat
    fSat = (vdsSigned / vdsat) / np.power(1.0 + np.power(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vds)


def pmosIsdNumpy(vg, vd, vdd, p: np.ndarray, vt: float):
    """
    Symmetric PMOS source-to-drain current Isd (A) with source and bulk tied to vdd.
    Positive when vd < vdd (charging drain node toward vdd).
    """
    i0, vth0, nSub, sigmaD, _gammaB, alpha, theta, vdsat0, mDsat, beta, lam, kappa = p
    vsdSigned = vdd - vd
    vsd = np.sqrt(vsdSigned * vsdSigned + 1.0e-12)
    vHi = 0.5 * (vdd + vd + vsd)
    vsgEff = vHi - vg

    nvt = nSub * vt
    vth = vth0 - sigmaD * vsd
    u = (vsgEff - vth) / nvt
    q = _softplusNp(u)

    iSat = i0 * q * np.power(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vsd / vdsat
    fSat = (vsdSigned / vdsat) / np.power(1.0 + np.power(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vsd)


# Numba backend (bit-exact scalar and batched device kernels)

@njit(cache=True, error_model="numpy")
def _softplusNb(u: float) -> float:
    if u > 30.0:
        return u
    if u < -30.0:
        return math.exp(u)
    return math.log1p(math.exp(u))


@njit(inline="always", error_model="numpy")
def _nmosIdsUNb(
    vg: float,
    vd: float,
    vs: float,
    i0: float,
    vth0: float,
    nvt: float,
    sigmaD: float,
    gammaB: float,
    alphaM1: float,
    theta: float,
    vdsat0: float,
    mDsatNvt: float,
    beta: float,
    invBeta: float,
    lam: float,
    kappa: float,
) -> float:
    """Bit-exact inlined NMOS kernel with pre-unpacked scalar parameters."""
    vdsSigned = vd - vs
    vds = math.sqrt(vdsSigned * vdsSigned + 1.0e-12)
    vLo = 0.5 * (vd + vs - vds)
    vgsEff = vg - vLo
    vth = vth0 - sigmaD * vds + gammaB * vLo
    u = (vgsEff - vth) / nvt
    if u > 30.0:
        q = u
    elif u < -30.0:
        q = math.exp(u)
    else:
        q = math.log1p(math.exp(u))
    iSat = i0 * q * math.pow(1.0 + kappa * q, alphaM1) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsatNvt * q
    x = vds / vdsat
    fSat = (vdsSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), invBeta)
    return iSat * fSat * (1.0 + lam * vds)


@njit(inline="always", error_model="numpy")
def _pmosIsdUNb(
    vg: float,
    vd: float,
    vdd: float,
    i0: float,
    vth0: float,
    nvt: float,
    sigmaD: float,
    alphaM1: float,
    theta: float,
    vdsat0: float,
    mDsatNvt: float,
    beta: float,
    invBeta: float,
    lam: float,
    kappa: float,
) -> float:
    """Bit-exact inlined PMOS kernel with pre-unpacked scalar parameters."""
    vsdSigned = vdd - vd
    vsd = math.sqrt(vsdSigned * vsdSigned + 1.0e-12)
    vHi = 0.5 * (vdd + vd + vsd)
    vsgEff = vHi - vg
    vth = vth0 - sigmaD * vsd
    u = (vsgEff - vth) / nvt
    if u > 30.0:
        q = u
    elif u < -30.0:
        q = math.exp(u)
    else:
        q = math.log1p(math.exp(u))
    iSat = i0 * q * math.pow(1.0 + kappa * q, alphaM1) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsatNvt * q
    x = vsd / vdsat
    fSat = (vsdSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), invBeta)
    return iSat * fSat * (1.0 + lam * vsd)


@njit(cache=True, error_model="numpy")
def nmosIdsNb(vg: float, vd: float, vs: float, p: np.ndarray, vt: float) -> float:
    i0 = p[0]
    vth0 = p[1]
    nSub = p[2]
    sigmaD = p[3]
    gammaB = p[4]
    alpha = p[5]
    theta = p[6]
    vdsat0 = p[7]
    mDsat = p[8]
    beta = p[9]
    lam = p[10]
    kappa = p[11]

    vdsSigned = vd - vs
    vds = math.sqrt(vdsSigned * vdsSigned + 1.0e-12)
    vLo = 0.5 * (vd + vs - vds)
    vgsEff = vg - vLo

    nvt = nSub * vt
    vth = vth0 - sigmaD * vds + gammaB * vLo
    q = _softplusNb((vgsEff - vth) / nvt)

    iSat = i0 * q * math.pow(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vds / vdsat
    fSat = (vdsSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vds)


@njit(cache=True, error_model="numpy")
def pmosIsdNb(vg: float, vd: float, vdd: float, p: np.ndarray, vt: float) -> float:
    i0 = p[0]
    vth0 = p[1]
    nSub = p[2]
    sigmaD = p[3]
    alpha = p[5]
    theta = p[6]
    vdsat0 = p[7]
    mDsat = p[8]
    beta = p[9]
    lam = p[10]
    kappa = p[11]

    vsdSigned = vdd - vd
    vsd = math.sqrt(vsdSigned * vsdSigned + 1.0e-12)
    vHi = 0.5 * (vdd + vd + vsd)
    vsgEff = vHi - vg

    nvt = nSub * vt
    vth = vth0 - sigmaD * vsd
    q = _softplusNb((vsgEff - vth) / nvt)

    iSat = i0 * q * math.pow(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vsd / vdsat
    fSat = (vsdSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vsd)


@njit(cache=True, error_model="numpy")
def nmosIdsBatchNb(
    vgA: np.ndarray,
    vdA: np.ndarray,
    vsA: np.ndarray,
    outA: np.ndarray,
    n: int,
    p: np.ndarray,
    vt: float,
) -> None:
    """Bit-exact batched NMOS kernel (hoisted scalars, 0.0 ULP vs ``nmosIdsNb``)."""
    i0 = p[0]
    vth0 = p[1]
    nvt = p[2] * vt
    sigmaD = p[3]
    gammaB = p[4]
    alphaM1 = p[5] - 1.0
    theta = p[6]
    vdsat0 = p[7]
    mDsatNvt = p[8] * nvt
    beta = p[9]
    invBeta = 1.0 / beta
    lam = p[10]
    kappa = p[11]

    for i in range(n):
        vg = vgA[i]
        vd = vdA[i]
        vs = vsA[i]
        vdsSigned = vd - vs
        vds = math.sqrt(vdsSigned * vdsSigned + 1.0e-12)
        vLo = 0.5 * (vd + vs - vds)
        vgsEff = vg - vLo
        vth = vth0 - sigmaD * vds + gammaB * vLo
        q = _softplusNb((vgsEff - vth) / nvt)
        iSat = i0 * q * math.pow(1.0 + kappa * q, alphaM1) / (1.0 + theta * q)
        vdsat = vdsat0 + mDsatNvt * q
        x = vds / vdsat
        fSat = (vdsSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), invBeta)
        outA[i] = iSat * fSat * (1.0 + lam * vds)


@njit(cache=True, error_model="numpy")
def pmosIsdBatchNb(
    vgA: np.ndarray,
    vdA: np.ndarray,
    vddA: np.ndarray,
    outA: np.ndarray,
    n: int,
    p: np.ndarray,
    vt: float,
) -> None:
    """Bit-exact batched PMOS kernel (hoisted scalars, 0.0 ULP vs ``pmosIsdNb``)."""
    i0 = p[0]
    vth0 = p[1]
    nvt = p[2] * vt
    sigmaD = p[3]
    alphaM1 = p[5] - 1.0
    theta = p[6]
    vdsat0 = p[7]
    mDsatNvt = p[8] * nvt
    beta = p[9]
    invBeta = 1.0 / beta
    lam = p[10]
    kappa = p[11]

    for i in range(n):
        vg = vgA[i]
        vd = vdA[i]
        vdd = vddA[i]
        vsdSigned = vdd - vd
        vsd = math.sqrt(vsdSigned * vsdSigned + 1.0e-12)
        vHi = 0.5 * (vdd + vd + vsd)
        vsgEff = vHi - vg
        vth = vth0 - sigmaD * vsd
        q = _softplusNb((vsgEff - vth) / nvt)
        iSat = i0 * q * math.pow(1.0 + kappa * q, alphaM1) / (1.0 + theta * q)
        vdsat = vdsat0 + mDsatNvt * q
        x = vsd / vdsat
        fSat = (vsdSigned / vdsat) / math.pow(1.0 + math.pow(x, beta), invBeta)
        outA[i] = iSat * fSat * (1.0 + lam * vsd)


@njit(cache=True, error_model="numpy")
def invWeightBatchNb(
    vgsA: np.ndarray,
    vth: float,
    outA: np.ndarray,
    n: int,
) -> None:
    """Bit-exact batched gate-inversion sigmoid (0.0 ULP vs ``_invWeightNb``)."""
    for i in range(n):
        u = (vgsA[i] - vth) / 0.08
        if u > 30.0:
            outA[i] = 1.0
        elif u < -30.0:
            outA[i] = 0.0
        else:
            outA[i] = 1.0 / (1.0 + math.exp(-u))


# PyTorch backend (CPU / GPU / autograd)

def nmosIdsTorch(vg, vd, vs, p, vt: float):
    """Differentiable PyTorch NMOS current kernel (CPU or GPU)."""
    torch, fNn = _getTorch()
    i0, vth0, nSub, sigmaD, gammaB, alpha, theta, vdsat0, mDsat, beta, lam, kappa = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]
    )
    vdsSigned = vd - vs
    vds = torch.sqrt(vdsSigned * vdsSigned + 1.0e-12)
    vLo = 0.5 * (vd + vs - vds)
    vgsEff = vg - vLo

    nvt = nSub * vt
    vth = vth0 - sigmaD * vds + gammaB * vLo
    q = fNn.softplus((vgsEff - vth) / nvt)

    iSat = i0 * q * torch.pow(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vds / vdsat
    fSat = (vdsSigned / vdsat) / torch.pow(1.0 + torch.pow(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vds)


def pmosIsdTorch(vg, vd, vdd, p, vt: float):
    """Differentiable PyTorch PMOS current kernel (CPU or GPU)."""
    torch, fNn = _getTorch()
    i0, vth0, nSub, sigmaD, _gammaB, alpha, theta, vdsat0, mDsat, beta, lam, kappa = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]
    )
    vsdSigned = vdd - vd
    vsd = torch.sqrt(vsdSigned * vsdSigned + 1.0e-12)
    vHi = 0.5 * (vdd + vd + vsd)
    vsgEff = vHi - vg

    nvt = nSub * vt
    vth = vth0 - sigmaD * vsd
    q = fNn.softplus((vsgEff - vth) / nvt)

    iSat = i0 * q * torch.pow(1.0 + kappa * q, alpha - 1.0) / (1.0 + theta * q)
    vdsat = vdsat0 + mDsat * nvt * q
    x = vsd / vdsat
    fSat = (vsdSigned / vdsat) / torch.pow(1.0 + torch.pow(x, beta), 1.0 / beta)
    return iSat * fSat * (1.0 + lam * vsd)
