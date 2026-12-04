# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
8-node physical KCL ODE system for the 13T + 1C eDRAM-weighted Larsh Neuron.

State layout per neuron (shape [N, 8]):
    0: v1    (net1)  - Ring stage 3 out / stage 1 in
    1: v2    (net2)  - Ring stage 1 out / stage 2 in
    2: v3    (net9)  - Ring stage 2 out / stage 3 in
    3: vVgnd (net8)  - Ring virtual ground
    4: vTail (net10) - Series-stacked tail intermediate node (M10-M12)
    5: vOut  (net26) - Output buffer spike node
    6: vSrc  (net15) - Output pull-down mid-node (M7-M8||M9)
    7: vCap  (net4)  - eDRAM weight capacitor C0 (dynamic state or static variable)

All three compute backends (NumPy, Numba, PyTorch) implement identical equations,
including dynamic FinFET C-V capacitances, multi-bus SPD Schur KCL, time-varying
VDD displacement current (cVdd * dVDD/dt), external nodal current injection (iExt),
per-neuron Pelgrom device mismatch, and 16 nm FinFET M11 GIDL + M12 gate leakage.
"""

from __future__ import annotations

import math
import numpy as np

from .devices import (
    hasNumba,
    hasTorch,
    _nmosIdsUNb,
    _pmosIsdUNb,
    invWeightBatchNb,
    njit,
    nmosIdsBatchNb,
    nmosIdsNb,
    nmosIdsNumpy,
    nmosIdsTorch,
    pmosIsdBatchNb,
    pmosIsdNb,
    pmosIsdNumpy,
    pmosIsdTorch,
)
from .processes import (
    idxV1,
    idxV2,
    idxV3,
    idxVcap,
    idxVtail,
    idxVout,
    idxVsrc,
    idxVvgnd,
    numStates,
)


# Smooth Meyer triode, gate-inversion C-V, and 16 nm FinFET GIDL helpers

def _invWeightNp(vgs, vth):
    u = np.clip((vgs - vth) / 0.08, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-u))


def _triodeWeightNp(vgs, vdsAbs, vth, vdsat=0.14):
    fOn = _invWeightNp(vgs, vth)
    r = vdsAbs / vdsat
    return fOn / (1.0 + r * r)


def _m10InvFracNp(vgs):
    u = np.clip((vgs - 0.40) / 0.095, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-u))


def _m11GidlNp(vCap, vWl, gidlP):
    """Smooth 16nm FinFET M12 gate-tunneling + M11 drain-to-gate GIDL leakage (A)."""
    ig0 = float(gidlP[0])
    vCapS = float(gidlP[1])
    id0 = float(gidlP[2])
    vDgS = float(gidlP[3])
    vDgRef = float(gidlP[4])
    if ig0 <= 0.0 and id0 <= 0.0:
        return np.zeros_like(vCap)
    vcPos = np.maximum(vCap, 0.0)
    iGate = np.where(
        vCap > 0.0,
        ig0 * np.expm1(np.clip(vcPos / vCapS, 0.0, 20.0)),
        0.0,
    )
    vDg = vCap - vWl
    iGidl = (
        id0
        * np.exp(np.clip((vDg - vDgRef) / vDgS, -30.0, 20.0))
        * (1.0 - np.exp(-vcPos / 0.05))
    )
    return iGate + iGidl


@njit(cache=True, error_model="numpy")
def _invWeightNb(vgs: float, vth: float) -> float:
    u = (vgs - vth) / 0.08
    if u > 30.0:
        return 1.0
    if u < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-u))


@njit(cache=True, error_model="numpy")
def _triodeWeightNb(vgs: float, vdsAbs: float, vth: float, vdsat: float = 0.14) -> float:
    fOn = _invWeightNb(vgs, vth)
    r = vdsAbs / vdsat
    return fOn / (1.0 + r * r)


@njit(cache=True, error_model="numpy")
def _m10InvFracNb(vgs: float) -> float:
    """Smooth M10 channel inversion fraction calibrated to 16nm FinFET AC C-V (Vds=0.5V)."""
    u = (vgs - 0.40) / 0.095
    if u > 30.0:
        return 1.0
    if u < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-u))


@njit(cache=True, error_model="numpy")
def _m11GidlNb(vCap: float, vWl: float, gidlP: np.ndarray) -> float:
    """Smooth 16nm FinFET M12 gate-tunneling + M11 drain-to-gate GIDL leakage (A)."""
    ig0 = gidlP[0]
    id0 = gidlP[2]
    if ig0 <= 0.0 and id0 <= 0.0:
        return 0.0
    if vCap <= 0.0:
        return 0.0
    xG = vCap / gidlP[1]
    if xG > 20.0:
        xG = 20.0
    iGate = ig0 * math.expm1(xG)
    xD = (vCap - vWl - gidlP[4]) / gidlP[3]
    if xD > 20.0:
        xD = 20.0
    elif xD < -30.0:
        xD = -30.0
    iGidl = id0 * math.exp(xD) * (1.0 - math.exp(-vCap / 0.05))
    return iGate + iGidl


@njit(cache=True, error_model="numpy")
def _isLarshSparseCmatNb(cMat: np.ndarray) -> bool:
    """Return True if cMat matches the strictly diagonally-dominant 8-net Larsh sparsity pattern."""
    acc = (
        abs(cMat[0, 4]) + abs(cMat[0, 7])
        + abs(cMat[1, 4]) + abs(cMat[1, 5]) + abs(cMat[1, 6]) + abs(cMat[1, 7])
        + abs(cMat[2, 4]) + abs(cMat[2, 6]) + abs(cMat[2, 7])
        + abs(cMat[3, 4]) + abs(cMat[3, 5]) + abs(cMat[3, 6]) + abs(cMat[3, 7])
        + abs(cMat[4, 5]) + abs(cMat[4, 6])
        + abs(cMat[5, 6]) + abs(cMat[5, 7])
        + abs(cMat[6, 7])
    )
    if acc != 0.0:
        return False
    # Verify strict diagonal dominance so pivoted GE never performs row swaps
    for r in range(8):
        diag = abs(cMat[r, r])
        for c in range(8):
            if c != r and abs(cMat[r, c]) >= diag:
                return False
    return True


@njit(cache=True, inline="always", error_model="numpy")
def _solveExactLarsh8x8Nb(
    c00: float, c01: float, c02: float, c03: float, c05: float, c06: float,
    c11: float, c12: float, c13: float,
    c22: float, c23: float, c25: float,
    c33: float, c44: float, c47: float, c55: float, c66: float, c77: float,
    b0: float, b1: float, b2: float, b3: float, b4: float, b5: float, b6: float, b7: float,
    dynamicDram: bool,
    outDy: np.ndarray,
) -> None:
    """
    Bit-exact (0.0 ULP diff vs _solveSpd8x8Nb) zero-allocation 8x8 linear solve
    performing the exact k=0..7 elimination order while skipping structural zeros.
    """
    # Independent 2x2 block {4 (vTail), 7 (vCap)}: k=4 eliminates row 7
    l74 = c47 * (1.0 / c44)
    a77 = c77 - l74 * c47
    r7 = b7 - l74 * b4
    x7 = r7 / a77
    x4 = (b4 - c47 * x7) / c44
    outDy[4] = x4
    outDy[7] = x7 if dynamicDram else 0.0

    # Block {0, 1, 2, 3, 5, 6} in exact k=0, 1, 2, 3, 5, 6 elimination order
    inv0 = 1.0 / c00
    l10 = c01 * inv0
    a11 = c11 - l10 * c01; a12 = c12 - l10 * c02; a13 = c13 - l10 * c03; a15 = -l10 * c05; a16 = -l10 * c06; r1 = b1 - l10 * b0
    l20 = c02 * inv0
    a21 = c12 - l20 * c01; a22 = c22 - l20 * c02; a23 = c23 - l20 * c03; a25 = c25 - l20 * c05; a26 = -l20 * c06; r2 = b2 - l20 * b0
    l30 = c03 * inv0
    a31 = c13 - l30 * c01; a32 = c23 - l30 * c02; a33 = c33 - l30 * c03; a35 = -l30 * c05; a36 = -l30 * c06; r3 = b3 - l30 * b0
    l50 = c05 * inv0
    a51 = -l50 * c01; a52 = c25 - l50 * c02; a53 = -l50 * c03; a55 = c55 - l50 * c05; a56 = -l50 * c06; r5 = b5 - l50 * b0
    l60 = c06 * inv0
    a61 = -l60 * c01; a62 = -l60 * c02; a63 = -l60 * c03; a65 = -l60 * c05; a66 = c66 - l60 * c06; r6 = b6 - l60 * b0

    inv1 = 1.0 / a11
    l21 = a21 * inv1
    a22 -= l21 * a12; a23 -= l21 * a13; a25 -= l21 * a15; a26 -= l21 * a16; r2 -= l21 * r1
    l31 = a31 * inv1
    a32 -= l31 * a12; a33 -= l31 * a13; a35 -= l31 * a15; a36 -= l31 * a16; r3 -= l31 * r1
    l51 = a51 * inv1
    a52 -= l51 * a12; a53 -= l51 * a13; a55 -= l51 * a15; a56 -= l51 * a16; r5 -= l51 * r1
    l61 = a61 * inv1
    a62 -= l61 * a12; a63 -= l61 * a13; a65 -= l61 * a15; a66 -= l61 * a16; r6 -= l61 * r1

    inv2 = 1.0 / a22
    l32 = a32 * inv2
    a33 -= l32 * a23; a35 -= l32 * a25; a36 -= l32 * a26; r3 -= l32 * r2
    l52 = a52 * inv2
    a53 -= l52 * a23; a55 -= l52 * a25; a56 -= l52 * a26; r5 -= l52 * r2
    l62 = a62 * inv2
    a63 -= l62 * a23; a65 -= l62 * a25; a66 -= l62 * a26; r6 -= l62 * r2

    inv3 = 1.0 / a33
    l53 = a53 * inv3
    a55 -= l53 * a35; a56 -= l53 * a36; r5 -= l53 * r3
    l63 = a63 * inv3
    a65 -= l63 * a35; a66 -= l63 * a36; r6 -= l63 * r3

    inv5 = 1.0 / a55
    l65 = a65 * inv5
    a66 -= l65 * a56; r6 -= l65 * r5

    x6 = r6 / a66
    x5 = (r5 - a56 * x6) / a55
    x3 = (r3 - a35 * x5 - a36 * x6) / a33
    x2 = (r2 - a23 * x3 - a25 * x5 - a26 * x6) / a22
    x1 = (r1 - a12 * x2 - a13 * x3 - a15 * x5 - a16 * x6) / a11
    x0 = (b0 - c01 * x1 - c02 * x2 - c03 * x3 - c05 * x5 - c06 * x6) / c00

    outDy[0] = x0
    outDy[1] = x1
    outDy[2] = x2
    outDy[3] = x3
    outDy[5] = x5
    outDy[6] = x6


@njit(cache=True, inline="always", error_model="numpy")
def _solveExactLarsh7x7BusNb(
    c00: float, c01: float, c02: float, c03: float, c06: float,
    c11: float, c12: float, c13: float,
    c22: float, c23: float,
    c33: float, c44: float, c47: float, c66: float, c77: float,
    b10: float, b11: float, b12: float, b13: float, b14: float, b15: float, b16: float,
    uOut0: float, uOut2: float,
    hasInBus: bool, uIn3: float, uIn4: float,
    outZ: np.ndarray, outQo: np.ndarray, outQi: np.ndarray,
) -> None:
    """
    Bit-exact (0.0 ULP diff vs _solve7x7TwoRhsNb / _solve7x7ThreeRhsNb) zero-allocation 7x7 solve
    for multi-bus Schur reduction.
    """
    inv4 = 1.0 / c44
    l64 = c47 * inv4
    a6647 = c77 - l64 * c47
    r16 = b16 - l64 * b14
    invA6647 = 1.0 / a6647
    z6 = r16 * invA6647
    z4 = (b14 - c47 * z6) * inv4
    outZ[4] = z4
    outZ[6] = z6
    outQo[4] = 0.0
    outQo[6] = 0.0
    if hasInBus:
        r36 = -l64 * uIn4
        qi6 = r36 * invA6647
        qi4 = (uIn4 - c47 * qi6) * inv4
        outQi[4] = qi4
        outQi[6] = qi6
    else:
        outQi[4] = 0.0
        outQi[6] = 0.0

    inv0 = 1.0 / c00
    l10 = c01 * inv0
    a11 = c11 - l10 * c01; a12 = c12 - l10 * c02; a13 = c13 - l10 * c03; a15 = -l10 * c06
    r11 = b11 - l10 * b10; r21 = -l10 * uOut0
    l20 = c02 * inv0
    a21 = c12 - l20 * c01; a22 = c22 - l20 * c02; a23 = c23 - l20 * c03; a25 = -l20 * c06
    r12 = b12 - l20 * b10; r22 = uOut2 - l20 * uOut0
    l30 = c03 * inv0
    a31 = c13 - l30 * c01; a32 = c23 - l30 * c02; a33 = c33 - l30 * c03; a35 = -l30 * c06
    r13 = b13 - l30 * b10; r23 = -l30 * uOut0
    l50 = c06 * inv0
    a51 = -l50 * c01; a52 = -l50 * c02; a53 = -l50 * c03; a55 = c66 - l50 * c06
    r15 = b15 - l50 * b10; r25 = -l50 * uOut0

    inv1 = 1.0 / a11
    l21 = a21 * inv1
    a22 -= l21 * a12; a23 -= l21 * a13; a25 -= l21 * a15; r12 -= l21 * r11; r22 -= l21 * r21
    l31 = a31 * inv1
    a32 -= l31 * a12; a33 -= l31 * a13; a35 -= l31 * a15; r13 -= l31 * r11; r23 -= l31 * r21
    l51 = a51 * inv1
    a52 -= l51 * a12; a53 -= l51 * a13; a55 -= l51 * a15; r15 -= l51 * r11; r25 -= l51 * r21

    inv2 = 1.0 / a22
    l32 = a32 * inv2
    a33 -= l32 * a23; a35 -= l32 * a25; r13 -= l32 * r12; r23 -= l32 * r22
    l52 = a52 * inv2
    a53 -= l52 * a23; a55 -= l52 * a25; r15 -= l52 * r12; r25 -= l52 * r22

    inv3 = 1.0 / a33
    l53 = a53 * inv3
    a55 -= l53 * a35; r15 -= l53 * r13; r25 -= l53 * r23

    inv5 = 1.0 / a55
    z5 = r15 * inv5; qo5 = r25 * inv5
    z3 = (r13 - a35 * z5) * inv3; qo3 = (r23 - a35 * qo5) * inv3
    z2 = (r12 - a23 * z3 - a25 * z5) * inv2; qo2 = (r22 - a23 * qo3 - a25 * qo5) * inv2
    z1 = (r11 - a12 * z2 - a13 * z3 - a15 * z5) * inv1; qo1 = (r21 - a12 * qo2 - a13 * qo3 - a15 * qo5) * inv1
    z0 = (b10 - c01 * z1 - c02 * z2 - c03 * z3 - c06 * z5) * inv0
    qo0 = (uOut0 - c01 * qo1 - c02 * qo2 - c03 * qo3 - c06 * qo5) * inv0

    outZ[0] = z0; outZ[1] = z1; outZ[2] = z2; outZ[3] = z3; outZ[5] = z5
    outQo[0] = qo0; outQo[1] = qo1; outQo[2] = qo2; outQo[3] = qo3; outQo[5] = qo5

    if hasInBus:
        r35 = -l53 * uIn3
        qi5 = r35 * inv5
        qi3 = (uIn3 - a35 * qi5) * inv3
        qi2 = (-a23 * qi3 - a25 * qi5) * inv2
        qi1 = (-a12 * qi2 - a13 * qi3 - a15 * qi5) * inv1
        qi0 = (-c01 * qi1 - c02 * qi2 - c03 * qi3 - c06 * qi5) * inv0
        outQi[0] = qi0; outQi[1] = qi1; outQi[2] = qi2; outQi[3] = qi3; outQi[5] = qi5
    else:
        outQi[0] = 0.0; outQi[1] = 0.0; outQi[2] = 0.0; outQi[3] = 0.0; outQi[5] = 0.0


@njit(cache=True)
def _stampDynamicCapsNb(
    cW: np.ndarray,
    v1: float,
    v2: float,
    v3: float,
    vVgnd: float,
    vOut: float,
    vSrc: float,
    vdd: float,
    vthP: float,
    vthN: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
) -> None:
    """
    Stamp smooth, strictly passive SPD FinFET dynamic C-V capacitances into cW:
      - Gate-to-source inversion channel capacitance (cInvP, cInvN)
      - Meyer triode gate-to-drain channel capacitance (cTriodeP, cTriodeN)
    Reuses a single fOn(Vgs) sigmoid per device (zero extra exp() calls).
    """
    invVdsat2 = 1.0 / (0.14 * 0.14)
    if cTriodeP > 0.0 or cInvP > 0.0:
        # M0 (g=0, d=1, s=vdd)
        f0 = _invWeightNb(vdd - v1, vthP)
        if cInvP > 0.0:
            cW[0, 0] += cInvP * f0
        if cTriodeP > 0.0:
            dv = vdd - v2
            dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
            cW[0, 0] += dc; cW[1, 1] += dc; cW[0, 1] -= dc; cW[1, 0] -= dc
        # M3 (g=1, d=2, s=vdd)
        f3 = _invWeightNb(vdd - v2, vthP)
        if cInvP > 0.0:
            cW[1, 1] += cInvP * f3
        if cTriodeP > 0.0:
            dv = vdd - v3
            dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
            cW[1, 1] += dc; cW[2, 2] += dc; cW[1, 2] -= dc; cW[2, 1] -= dc
        # M4 (g=2, d=0, s=vdd)
        f4 = _invWeightNb(vdd - v3, vthP)
        if cInvP > 0.0:
            cW[2, 2] += cInvP * f4
        if cTriodeP > 0.0:
            dv = vdd - v1
            dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
            cW[2, 2] += dc; cW[0, 0] += dc; cW[2, 0] -= dc; cW[0, 2] -= dc
        # M6 (g=2, d=5, s=vdd) -> reuses f4 (same gate v3, source vdd); triode only
        if cTriodeP > 0.0:
            dv = vdd - vOut
            dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
            cW[2, 2] += dc; cW[5, 5] += dc; cW[2, 5] -= dc; cW[5, 2] -= dc

    if cTriodeN > 0.0 or cInvN > 0.0:
        # M1 (g=0, d=1, s=3)
        f1 = _invWeightNb(v1 - vVgnd, vthN)
        if cInvN > 0.0:
            di = cInvN * f1
            cW[0, 0] += di; cW[3, 3] += di; cW[0, 3] -= di; cW[3, 0] -= di
        if cTriodeN > 0.0:
            dv = v2 - vVgnd
            dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
            cW[0, 0] += dc; cW[1, 1] += dc; cW[0, 1] -= dc; cW[1, 0] -= dc
        # M2 (g=1, d=2, s=3)
        f2 = _invWeightNb(v2 - vVgnd, vthN)
        if cInvN > 0.0:
            di = cInvN * f2
            cW[1, 1] += di; cW[3, 3] += di; cW[1, 3] -= di; cW[3, 1] -= di
        if cTriodeN > 0.0:
            dv = v3 - vVgnd
            dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
            cW[1, 1] += dc; cW[2, 2] += dc; cW[1, 2] -= dc; cW[2, 1] -= dc
        # M5 (g=2, d=0, s=3)
        f5 = _invWeightNb(v3 - vVgnd, vthN)
        if cInvN > 0.0:
            di = cInvN * f5
            cW[2, 2] += di; cW[3, 3] += di; cW[2, 3] -= di; cW[3, 2] -= di
        if cTriodeN > 0.0:
            dv = v1 - vVgnd
            dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
            cW[2, 2] += dc; cW[0, 0] += dc; cW[2, 0] -= dc; cW[0, 2] -= dc
        # M7 (g=0, d=5, s=6) -> triode only (buffer pull-down stays on static cGate)
        if cTriodeN > 0.0:
            f7 = _invWeightNb(v1 - vSrc, vthN)
            dv = vOut - vSrc
            dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
            cW[0, 0] += dc; cW[5, 5] += dc; cW[0, 5] -= dc; cW[5, 0] -= dc


@njit(cache=True)
def _solveSpd8x8Nb(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> None:
    """In-place 8x8 Gaussian elimination with partial pivoting (modifies A, b)."""
    for k in range(8):
        maxV = abs(A[k, k])
        piv = k
        for i in range(k + 1, 8):
            v = abs(A[i, k])
            if v > maxV:
                maxV = v
                piv = i
        if piv != k:
            for j in range(k, 8):
                tmp = A[k, j]
                A[k, j] = A[piv, j]
                A[piv, j] = tmp
            tmpB = b[k]
            b[k] = b[piv]
            b[piv] = tmpB
        akk = A[k, k]
        if abs(akk) < 1e-35:
            akk = 1e-35
        invAkk = 1.0 / akk
        for i in range(k + 1, 8):
            lik = A[i, k] * invAkk
            for j in range(k + 1, 8):
                A[i, j] -= lik * A[k, j]
            b[i] -= lik * b[k]
    for i in range(7, -1, -1):
        s = b[i]
        for j in range(i + 1, 8):
            s -= A[i, j] * x[j]
        x[i] = s / A[i, i]


@njit(cache=True)
def _solve7x7TwoRhsNb(
    A: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
) -> None:
    """In-place 7x7 Gaussian elimination with partial pivoting for two RHS vectors."""
    for k in range(7):
        maxV = abs(A[k, k])
        piv = k
        for i in range(k + 1, 7):
            v = abs(A[i, k])
            if v > maxV:
                maxV = v
                piv = i
        if piv != k:
            for j in range(k, 7):
                tmp = A[k, j]
                A[k, j] = A[piv, j]
                A[piv, j] = tmp
            tmp1 = b1[k]
            b1[k] = b1[piv]
            b1[piv] = tmp1
            tmp2 = b2[k]
            b2[k] = b2[piv]
            b2[piv] = tmp2
        akk = A[k, k]
        if abs(akk) < 1e-35:
            akk = 1e-35
        invAkk = 1.0 / akk
        for i in range(k + 1, 7):
            lik = A[i, k] * invAkk
            for j in range(k + 1, 7):
                A[i, j] -= lik * A[k, j]
            b1[i] -= lik * b1[k]
            b2[i] -= lik * b2[k]
    for i in range(6, -1, -1):
        s1 = b1[i]
        s2 = b2[i]
        for j in range(i + 1, 7):
            aij = A[i, j]
            s1 -= aij * x1[j]
            s2 -= aij * x2[j]
        invAii = 1.0 / A[i, i]
        x1[i] = s1 * invAii
        x2[i] = s2 * invAii


@njit(cache=True)
def _solve7x7ThreeRhsNb(
    A: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    x3: np.ndarray,
) -> None:
    """In-place 7x7 Gaussian elimination with partial pivoting for three RHS vectors."""
    for k in range(7):
        maxV = abs(A[k, k])
        piv = k
        for i in range(k + 1, 7):
            v = abs(A[i, k])
            if v > maxV:
                maxV = v
                piv = i
        if piv != k:
            for j in range(k, 7):
                tmp = A[k, j]
                A[k, j] = A[piv, j]
                A[piv, j] = tmp
            t1 = b1[k]; b1[k] = b1[piv]; b1[piv] = t1
            t2 = b2[k]; b2[k] = b2[piv]; b2[piv] = t2
            t3 = b3[k]; b3[k] = b3[piv]; b3[piv] = t3
        akk = A[k, k]
        if abs(akk) < 1e-35:
            akk = 1e-35
        invAkk = 1.0 / akk
        for i in range(k + 1, 7):
            lik = A[i, k] * invAkk
            for j in range(k + 1, 7):
                A[i, j] -= lik * A[k, j]
            b1[i] -= lik * b1[k]
            b2[i] -= lik * b2[k]
            b3[i] -= lik * b3[k]
    for i in range(6, -1, -1):
        s1 = b1[i]
        s2 = b2[i]
        s3 = b3[i]
        for j in range(i + 1, 7):
            aij = A[i, j]
            s1 -= aij * x1[j]
            s2 -= aij * x2[j]
            s3 -= aij * x3[j]
        invAii = 1.0 / A[i, i]
        x1[i] = s1 * invAii
        x2[i] = s2 * invAii
        x3[i] = s3 * invAii


@njit(cache=True)
def _solveBxbNb(S: np.ndarray, r: np.ndarray, x: np.ndarray) -> None:
    """In-place B x B Gaussian elimination with partial pivoting for SPD Schur bus solve."""
    B = r.shape[0]
    for k in range(B):
        maxV = abs(S[k, k])
        piv = k
        for i in range(k + 1, B):
            v = abs(S[i, k])
            if v > maxV:
                maxV = v
                piv = i
        if piv != k:
            for j in range(k, B):
                tmp = S[k, j]
                S[k, j] = S[piv, j]
                S[piv, j] = tmp
            tr = r[k]
            r[k] = r[piv]
            r[piv] = tr
        skk = S[k, k]
        if abs(skk) < 1e-35:
            skk = 1e-35
        invSkk = 1.0 / skk
        for i in range(k + 1, B):
            lik = S[i, k] * invSkk
            for j in range(k + 1, B):
                S[i, j] -= lik * S[k, j]
            r[i] -= lik * r[k]
    for i in range(B - 1, -1, -1):
        s = r[i]
        for j in range(i + 1, B):
            s -= S[i, j] * x[j]
        x[i] = s / S[i, i]


# NumPy vectorized RHS

def _evalCurrentsNumpy(
    Y: np.ndarray,
    vStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vdd: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cVdd: np.ndarray | None = None,
    dvddDt: np.ndarray | None = None,
    iExt: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
):
    """Evaluate all 13T currents + displacement/external/GIDL nodal currents in NumPy."""
    v1 = Y[:, idxV1]
    v2 = Y[:, idxV2]
    v3 = Y[:, idxV3]
    vVgnd = Y[:, idxVvgnd]
    vTail = Y[:, idxVtail]
    vOut = Y[:, idxVout]
    vSrc = Y[:, idxVsrc]
    vCap = Y[:, idxVcap]

    if mismatch is not None:
        dvthRn = mismatch[:, 0]
        dvthRp = mismatch[:, 1]
        dvthM10 = mismatch[:, 2]
        dvthM12 = mismatch[:, 3]
        dvthBuf = mismatch[:, 4]
        dvthM11 = mismatch[:, 5]
        sM10 = 1.0 + mismatch[:, 6]
        sM12 = 1.0 + mismatch[:, 7]
    else:
        dvthRn = dvthRp = dvthM10 = dvthM12 = dvthBuf = dvthM11 = 0.0
        sM10 = sM12 = 1.0

    # Ring oscillator 6T core
    iM0 = pmosIsdNumpy(v1 + dvthRp, v2, vdd, pmosP, vt)
    iM3 = pmosIsdNumpy(v2 + dvthRp, v3, vdd, pmosP, vt)
    iM4 = pmosIsdNumpy(v3 + dvthRp, v1, vdd, pmosP, vt)

    iM1 = nmosIdsNumpy(v1 - dvthRn, v2, vVgnd, nmosP, vt)
    iM2 = nmosIdsNumpy(v2 - dvthRn, v3, vVgnd, nmosP, vt)
    iM5 = nmosIdsNumpy(v3 - dvthRn, v1, vVgnd, nmosP, vt)

    # Quad-state output buffer 4T
    iM6 = pmosIsdNumpy(v3 + dvthBuf, vOut, vdd, pmosP, vt)
    iM7 = nmosIdsNumpy(v1 - dvthBuf, vOut, vSrc, nmosP, vt)
    iM8 = nmosIdsNumpy(vSrc - dvthBuf, vSrc, 0.0, nmosP, vt)
    iM9 = nmosIdsNumpy(vBias - dvthBuf, vSrc, 0.0, nmosP, vt)

    # Series-stacked tail ground shunt 2T
    iM10 = nmosIdsNumpy(vStim - dvthM10, vVgnd, vTail, nmosP, vt) * sM10
    iM12 = nmosIdsNumpy(vCap - dvthM12, vTail, 0.0, nmosP, vt) * sM12

    # DRAM write transistor M11 + GIDL/tunneling leakage
    if dynamicDram:
        iM11 = nmosIdsNumpy(vWl - dvthM11, vBl, vCap, nmosP, vt)
        iCapNet = iM11 - gLeakDram * vCap
        if gidlP is not None and gidlP.size >= 5:
            iCapNet = iCapNet - _m11GidlNp(vCap, vWl, gidlP)
    else:
        iCapNet = np.zeros_like(v1)

    iNet = np.empty_like(Y)
    iNet[:, idxV1] = iM4 - iM5
    iNet[:, idxV2] = iM0 - iM1
    iNet[:, idxV3] = iM3 - iM2
    iNet[:, idxVvgnd] = iM1 + iM2 + iM5 - iM10
    iNet[:, idxVtail] = iM10 - iM12
    iNet[:, idxVout] = iM6 - iM7
    iNet[:, idxVsrc] = iM7 - iM8 - iM9
    iNet[:, idxVcap] = iCapNet

    if dvddDt is not None and cVdd is not None:
        if cVdd.ndim == 1:
            iNet += dvddDt[:, None] * cVdd[None, :]
        else:
            iNet += dvddDt[:, None] * cVdd

    if iExt is not None:
        iNet += iExt

    iVdd = iM0 + iM3 + iM4 + iM6
    return iNet, iVdd


def _buildDynamicCNumpy(
    Y: np.ndarray,
    vdd: np.ndarray,
    cMat: np.ndarray,
    vthP: float,
    vthN: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
) -> np.ndarray:
    N = Y.shape[0]
    if cMat.ndim == 2:
        cDyn = np.broadcast_to(cMat, (N, 8, 8)).copy()
    else:
        cDyn = cMat.copy()
    v1, v2, v3 = Y[:, 0], Y[:, 1], Y[:, 2]
    vVgnd, vOut, vSrc = Y[:, 3], Y[:, 5], Y[:, 6]
    if cTriodeP > 0.0 or cInvP > 0.0:
        for gIdx, dIdx, vgV, vdV in (
            (idxV1, idxV2, v1, v2),
            (idxV2, idxV3, v2, v3),
            (idxV3, idxV1, v3, v1),
            (idxV3, idxVout, v3, vOut),
        ):
            fOn = _invWeightNp(vdd - vgV, vthP)
            if cInvP > 0.0 and dIdx != idxVout:
                cDyn[:, gIdx, gIdx] += cInvP * fOn
            if cTriodeP > 0.0:
                r = (vdd - vdV) / 0.14
                dc = cTriodeP * fOn / (1.0 + r * r)
                cDyn[:, gIdx, gIdx] += dc
                cDyn[:, dIdx, dIdx] += dc
                cDyn[:, gIdx, dIdx] -= dc
                cDyn[:, dIdx, gIdx] -= dc
    if cTriodeN > 0.0 or cInvN > 0.0:
        for gIdx, dIdx, sIdx, vgV, vdV, vsV in (
            (idxV1, idxV2, idxVvgnd, v1, v2, vVgnd),
            (idxV2, idxV3, idxVvgnd, v2, v3, vVgnd),
            (idxV3, idxV1, idxVvgnd, v3, v1, vVgnd),
            (idxV1, idxVout, idxVsrc, v1, vOut, vSrc),
        ):
            fOn = _invWeightNp(vgV - vsV, vthN)
            if cInvN > 0.0 and dIdx != idxVout:
                di = cInvN * fOn
                cDyn[:, gIdx, gIdx] += di
                cDyn[:, sIdx, sIdx] += di
                cDyn[:, gIdx, sIdx] -= di
                cDyn[:, sIdx, gIdx] -= di
            if cTriodeN > 0.0:
                r = (vdV - vsV) / 0.14
                dc = cTriodeN * fOn / (1.0 + r * r)
                cDyn[:, gIdx, gIdx] += dc
                cDyn[:, dIdx, dIdx] += dc
                cDyn[:, gIdx, dIdx] -= dc
                cDyn[:, dIdx, gIdx] -= dc
    return cDyn


def larshOdeRhsNumpy(
    Y: np.ndarray,
    vStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vdd: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool = True,
    cRingOdCoeff: float = 0.0,
    cMat: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    dvddDt: np.ndarray | None = None,
    iExt: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
):
    """
    Compute dY/dt (shape [N, 8]) and instantaneous supply current Ivdd (shape [N,])
    for a batch/network of N Larsh Neurons.
    """
    iNet, iVdd = _evalCurrentsNumpy(
        Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP, vt, gLeakDram,
        dynamicDram, cVdd, dvddDt, iExt, mismatch, gidlP,
    )

    if (cTriodeP > 0.0 or cTriodeN > 0.0 or cInvP > 0.0 or cInvN > 0.0) and cMat is not None:
        cDyn = _buildDynamicCNumpy(
            Y, vdd, cMat, float(pmosP[1]), float(nmosP[1]),
            cTriodeP, cTriodeN, cInvP, cInvN,
        )
        dY = np.linalg.solve(cDyn, iNet[..., None])[..., 0]
    elif cInv.ndim == 2:
        dY = iNet @ cInv.T
    else:
        dY = np.einsum("nij,nj->ni", cInv, iNet)

    if not dynamicDram:
        dY[:, idxVcap] = 0.0

    if cRingOdCoeff != 0.0:
        vddWt = np.clip((vdd - 0.50) / 0.40, 0.0, 1.5)
        odNorm = (0.38 - Y[:, idxVvgnd] / np.maximum(vdd, 0.20)) * vddWt
        odScale = 1.0 / np.clip(1.0 + cRingOdCoeff * odNorm, 0.78, 1.25)
        dY[:, idxV1] *= odScale
        dY[:, idxV2] *= odScale
        dY[:, idxV3] *= odScale

    return dY, iVdd


def larshOdeRhsNumpyBus(
    Y: np.ndarray,
    vStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vdd: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    busGroups: list[np.ndarray] | None,
    cRingOdCoeff: float = 0.0,
    cMat: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus: np.ndarray | None = None,
    neuronInBus: np.ndarray | None = None,
    cM10Base: np.ndarray | None = None,
    dvddDt: np.ndarray | None = None,
    iExt: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
):
    """
    NumPy vectorized RHS with exact passive SPD multi-bus Schur-complement KCL
    (mathematically identical to Numba ``larshNeuronBusSchur3Nb``).
    """
    hasMultiBus = (
        neuronOutBus is not None
        and busGroups is not None
        and len(busGroups) > 0
        and cMat is not None
    )
    if not hasMultiBus:
        return larshOdeRhsNumpy(
            Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP,
            cInv, cVdd, vt, gLeakDram, dynamicDram,
            cRingOdCoeff, cMat, cTriodeP, cTriodeN, cInvP, cInvN,
            dvddDt, iExt, mismatch, gidlP,
        )

    N = Y.shape[0]
    nBuses = len(busGroups)
    iNet, iVdd = _evalCurrentsNumpy(
        Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP, vt, gLeakDram,
        dynamicDram, cVdd, dvddDt, iExt, mismatch, gidlP,
    )
    cDyn = _buildDynamicCNumpy(
        Y, vdd, cMat, float(pmosP[1]), float(nmosP[1]),
        cTriodeP, cTriodeN, cInvP, cInvN,
    )

    dY = np.empty_like(Y)
    # Uncoupled neurons
    maskUnc = neuronOutBus < 0
    if np.any(maskUnc):
        dY[maskUnc] = np.linalg.solve(cDyn[maskUnc], iNet[maskUnc, :, None])[..., 0]
        if not dynamicDram:
            dY[maskUnc, idxVcap] = 0.0

    # Coupled bus neurons via exact 7x7 3-RHS Schur complement
    maskBus = ~maskUnc
    if np.any(maskBus):
        idxB = np.nonzero(maskBus)[0]
        intIdx = np.array([0, 1, 2, 3, 4, 6, 7], dtype=np.int64)
        cB = cDyn[idxB]
        iB = iNet[idxB]
        aB = cB[:, intIdx, :][:, :, intIdx].copy()   # (M, 7, 7)
        uOut = cB[:, intIdx, 5]                       # (M, 7)
        iInt = iB[:, intIdx]                          # (M, 7)
        i5 = iB[:, 5]                                  # (M,)
        c55 = cB[:, 5, 5]                               # (M,)

        boB = neuronOutBus[idxB]
        biB = neuronInBus[idxB] if neuronInBus is not None else np.full(len(idxB), -1, dtype=np.int64)
        hasIn = biB >= 0

        uIn = np.zeros_like(uOut)
        cGgM10 = np.zeros(len(idxB), dtype=np.float64)
        if np.any(hasIn):
            sel = np.nonzero(hasIn)[0]
            gSel = idxB[sel]
            fM10 = _m10InvFracNp(vStim[gSel] - Y[gSel, idxVtail])
            cGdM10 = 14.0e-18 + 32.0e-18 * fM10
            cGsM10 = 15.3e-18 + 33.5e-18 * fM10
            cGgM10[sel] = cGdM10 + cGsM10 + 3.0e-18
            if cM10Base is not None:
                aB[sel, 3, 3] += np.maximum(0.0, cGdM10 - cM10Base[gSel, 0])
                aB[sel, 4, 4] += np.maximum(0.0, cGsM10 - cM10Base[gSel, 1])
            uIn[sel, 3] = -cGdM10
            uIn[sel, 4] = -cGsM10

        rhs3 = np.stack([iInt, uOut, uIn], axis=-1)   # (M, 7, 3)
        sol3 = np.linalg.solve(aB, rhs3)
        zB = sol3[:, :, 0]
        qoB = sol3[:, :, 1]
        qiB = sol3[:, :, 2]

        sOo = c55 - (uOut[:, 0] * qoB[:, 0] + uOut[:, 2] * qoB[:, 2])
        rO = i5 - (uOut[:, 0] * zB[:, 0] + uOut[:, 2] * zB[:, 2])

        sBus = np.zeros((nBuses, nBuses), dtype=np.float64)
        rBus = np.zeros(nBuses, dtype=np.float64)
        np.add.at(sBus, (boB, boB), sOo)
        np.add.at(rBus, boB, rO)

        if np.any(hasIn):
            sel = np.nonzero(hasIn)[0]
            biS = biB[sel]
            boS = boB[sel]
            u3 = uIn[sel, 3]
            u4 = uIn[sel, 4]
            sIi = cGgM10[sel] - (u3 * qiB[sel, 3] + u4 * qiB[sel, 4])
            rI = -(u3 * zB[sel, 3] + u4 * zB[sel, 4])
            sIo = -(u3 * qoB[sel, 3] + u4 * qoB[sel, 4])
            np.add.at(sBus, (biS, biS), sIi)
            np.add.at(rBus, biS, rI)
            np.add.at(sBus, (biS, boS), sIo)
            np.add.at(sBus, (boS, biS), sIo)

        dvBus = np.linalg.solve(sBus, rBus)
        dvo = dvBus[boB]
        dvi = np.where(hasIn, dvBus[np.maximum(biB, 0)], 0.0)
        dxInt = zB - qoB * dvo[:, None] - qiB * dvi[:, None]
        if not dynamicDram:
            dxInt[:, 6] = 0.0

        dY[idxB, 5] = dvo
        for locK, stI in enumerate(intIdx):
            dY[idxB, stI] = dxInt[:, locK]

    if cRingOdCoeff != 0.0:
        vddWt = np.clip((vdd - 0.50) / 0.40, 0.0, 1.5)
        odNorm = (0.38 - Y[:, idxVvgnd] / np.maximum(vdd, 0.20)) * vddWt
        odScale = 1.0 / np.clip(1.0 + cRingOdCoeff * odNorm, 0.78, 1.25)
        dY[:, idxV1] *= odScale
        dY[:, idxV2] *= odScale
        dY[:, idxV3] *= odScale

    return dY, iVdd


# Numba scalar-per-neuron RHS (for fused integrators)

@njit(cache=True, error_model="numpy")
def _larshNeuronRhsCoreNb(
    yRow: np.ndarray,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    dvddDt: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    outDy: np.ndarray,
    cRingOdCoeff: float,
    cMat: np.ndarray,
    hasCMat: bool,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExtRow: np.ndarray,
    hasIExt: bool,
    mmRow: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
) -> float:
    """
    Core zero-allocation Numba RHS for a single neuron supporting full physics:
    dynamic C-V, dVDD/dt displacement injection, external nodal currents,
    Pelgrom mismatch, and 16nm FinFET M11 GIDL + M12 gate leakage.
    """
    v1 = yRow[0]
    v2 = yRow[1]
    v3 = yRow[2]
    vVgnd = yRow[3]
    vTail = yRow[4]
    vOut = yRow[5]
    vSrc = yRow[6]
    vCap = yRow[7]

    if hasMm:
        dvthRn = mmRow[0]
        dvthRp = mmRow[1]
        dvthM10 = mmRow[2]
        dvthM12 = mmRow[3]
        dvthBuf = mmRow[4]
        dvthM11 = mmRow[5]
        sM10 = 1.0 + mmRow[6]
        sM12 = 1.0 + mmRow[7]
    else:
        dvthRn = 0.0
        dvthRp = 0.0
        dvthM10 = 0.0
        dvthM12 = 0.0
        dvthBuf = 0.0
        dvthM11 = 0.0
        sM10 = 1.0
        sM12 = 1.0

    pi0 = pmosP[0]; pvth0 = pmosP[1]; pnvt = pmosP[2] * vt; psigd = pmosP[3]
    pam1 = pmosP[5] - 1.0; pth = pmosP[6]; pvds0 = pmosP[7]; pmnvt = pmosP[8] * pnvt
    pbeta = pmosP[9]; pinvb = 1.0 / pbeta; plam = pmosP[10]; pkap = pmosP[11]

    ni0 = nmosP[0]; nvth0 = nmosP[1]; nnvt = nmosP[2] * vt; nsigd = nmosP[3]; ngamb = nmosP[4]
    nam1 = nmosP[5] - 1.0; nth = nmosP[6]; nvds0 = nmosP[7]; nmnvt = nmosP[8] * nnvt
    nbeta = nmosP[9]; ninvb = 1.0 / nbeta; nlam = nmosP[10]; nkap = nmosP[11]

    iM0 = _pmosIsdUNb(v1 + dvthRp, v2, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM3 = _pmosIsdUNb(v2 + dvthRp, v3, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM4 = _pmosIsdUNb(v3 + dvthRp, v1, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)

    iM1 = _nmosIdsUNb(v1 - dvthRn, v2, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM2 = _nmosIdsUNb(v2 - dvthRn, v3, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM5 = _nmosIdsUNb(v3 - dvthRn, v1, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)

    iM6 = _pmosIsdUNb(v3 + dvthBuf, vOut, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM7 = _nmosIdsUNb(v1 - dvthBuf, vOut, vSrc, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM8 = _nmosIdsUNb(vSrc - dvthBuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM9 = _nmosIdsUNb(vBias - dvthBuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)

    iM10 = _nmosIdsUNb(vStim - dvthM10, vVgnd, vTail, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM10
    iM12 = _nmosIdsUNb(vCap - dvthM12, vTail, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM12

    if dynamicDram:
        iM11 = _nmosIdsUNb(vWl - dvthM11, vBl, vCap, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
        iCap = iM11 - gLeakDram * vCap
        if hasGidl:
            iCap -= _m11GidlNb(vCap, vWl, gidlP)
    else:
        iCap = 0.0

    i0 = iM4 - iM5
    i1 = iM0 - iM1
    i2 = iM3 - iM2
    i3 = iM1 + iM2 + iM5 - iM10
    i4 = iM10 - iM12
    i5 = iM6 - iM7
    i6 = iM7 - iM8 - iM9
    i7 = iCap

    if dvddDt != 0.0:
        i0 += cVdd[0] * dvddDt
        i1 += cVdd[1] * dvddDt
        i2 += cVdd[2] * dvddDt
        i3 += cVdd[3] * dvddDt
        i4 += cVdd[4] * dvddDt
        i5 += cVdd[5] * dvddDt
        i6 += cVdd[6] * dvddDt
        i7 += cVdd[7] * dvddDt

    if hasIExt:
        i0 += iExtRow[0]
        i1 += iExtRow[1]
        i2 += iExtRow[2]
        i3 += iExtRow[3]
        i4 += iExtRow[4]
        i5 += iExtRow[5]
        i6 += iExtRow[6]
        i7 += iExtRow[7]

    if (cTriodeP > 0.0 or cTriodeN > 0.0 or cInvP > 0.0 or cInvN > 0.0) and hasCMat:
        if _isLarshSparseCmatNb(cMat):
            c00 = cMat[0, 0]; c01 = cMat[0, 1]; c02 = cMat[0, 2]; c03 = cMat[0, 3]
            c05 = cMat[0, 5]; c06 = cMat[0, 6]
            c11 = cMat[1, 1]; c12 = cMat[1, 2]; c13 = cMat[1, 3]
            c22 = cMat[2, 2]; c23 = cMat[2, 3]; c25 = cMat[2, 5]
            c33 = cMat[3, 3]; c44 = cMat[4, 4]; c47 = cMat[4, 7]
            c55 = cMat[5, 5]; c66 = cMat[6, 6]; c77 = cMat[7, 7]
            invVdsat2 = 1.0 / (0.14 * 0.14)
            vthP = pmosP[1]
            vthN = nmosP[1]
            if cTriodeP > 0.0 or cInvP > 0.0:
                f0 = _invWeightNb(vdd - v1, vthP)
                if cInvP > 0.0:
                    c00 += cInvP * f0
                if cTriodeP > 0.0:
                    dv = vdd - v2
                    dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                f3 = _invWeightNb(vdd - v2, vthP)
                if cInvP > 0.0:
                    c11 += cInvP * f3
                if cTriodeP > 0.0:
                    dv = vdd - v3
                    dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                f4 = _invWeightNb(vdd - v3, vthP)
                if cInvP > 0.0:
                    c22 += cInvP * f4
                if cTriodeP > 0.0:
                    dv = vdd - v1
                    dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vdd - vOut
                    dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c55 += dc; c25 -= dc
            if cTriodeN > 0.0 or cInvN > 0.0:
                f1 = _invWeightNb(v1 - vVgnd, vthN)
                if cInvN > 0.0:
                    di = cInvN * f1
                    c00 += di; c33 += di; c03 -= di
                if cTriodeN > 0.0:
                    dv = v2 - vVgnd
                    dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                f2 = _invWeightNb(v2 - vVgnd, vthN)
                if cInvN > 0.0:
                    di = cInvN * f2
                    c11 += di; c33 += di; c13 -= di
                if cTriodeN > 0.0:
                    dv = v3 - vVgnd
                    dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                f5 = _invWeightNb(v3 - vVgnd, vthN)
                if cInvN > 0.0:
                    di = cInvN * f5
                    c22 += di; c33 += di; c23 -= di
                if cTriodeN > 0.0:
                    dv = v1 - vVgnd
                    dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                if cTriodeN > 0.0:
                    f7 = _invWeightNb(v1 - vSrc, vthN)
                    dv = vOut - vSrc
                    dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c55 += dc; c05 -= dc
            _solveExactLarsh8x8Nb(
                c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                c33, c44, c47, c55, c66, c77,
                i0, i1, i2, i3, i4, i5, i6, i7, dynamicDram, outDy,
            )
        else:
            cW = cMat.copy()
            bW = np.empty(8, dtype=np.float64)
            bW[0] = i0; bW[1] = i1; bW[2] = i2; bW[3] = i3
            bW[4] = i4; bW[5] = i5; bW[6] = i6; bW[7] = i7
            _stampDynamicCapsNb(
                cW, v1, v2, v3, vVgnd, vOut, vSrc, vdd,
                pmosP[1], nmosP[1], cTriodeP, cTriodeN, cInvP, cInvN,
            )
            _solveSpd8x8Nb(cW, bW, outDy)
            if not dynamicDram:
                outDy[7] = 0.0
    else:
        for r in range(8):
            val = (
                cInv[r, 0] * i0
                + cInv[r, 1] * i1
                + cInv[r, 2] * i2
                + cInv[r, 3] * i3
                + cInv[r, 4] * i4
                + cInv[r, 5] * i5
                + cInv[r, 6] * i6
                + cInv[r, 7] * i7
            )
            if r == 7 and not dynamicDram:
                val = 0.0
            outDy[r] = val

    if cRingOdCoeff != 0.0:
        vddSafe = vdd if vdd > 0.20 else 0.20
        vddWt = (vdd - 0.50) / 0.40
        if vddWt < 0.0:
            vddWt = 0.0
        elif vddWt > 1.5:
            vddWt = 1.5
        factor = 1.0 + cRingOdCoeff * (0.38 - vVgnd / vddSafe) * vddWt
        if factor < 0.78:
            factor = 0.78
        elif factor > 1.25:
            factor = 1.25
        invOd = 1.0 / factor
        outDy[0] *= invOd
        outDy[1] *= invOd
        outDy[2] *= invOd

    return iM0 + iM3 + iM4 + iM6


@njit(cache=True)
def larshNeuronRhsNb(
    yRow: np.ndarray,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    outDy: np.ndarray,
    cRingOdCoeff: float = 0.0,
    cMat: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
) -> float:
    """Backward-compatible single-neuron Numba RHS wrapper."""
    z8 = np.zeros(8, dtype=np.float64)
    z5 = np.zeros(5, dtype=np.float64)
    if cMat is None:
        return _larshNeuronRhsCoreNb(
            yRow, vStim, vBl, vWl, vBias, vdd, 0.0,
            nmosP, pmosP, cInv, cVdd, vt, gLeakDram, dynamicDram, outDy,
            cRingOdCoeff, cInv, False, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, z8, False, z5, False,
        )
    return _larshNeuronRhsCoreNb(
        yRow, vStim, vBl, vWl, vBias, vdd, 0.0,
        nmosP, pmosP, cInv, cVdd, vt, gLeakDram, dynamicDram, outDy,
        cRingOdCoeff, cMat, True, cTriodeP, cTriodeN, cInvP, cInvN,
        z8, False, z8, False, z5, False,
    )


@njit(cache=True, error_model="numpy")
def _larshNeuronBusSchur3CoreNb(
    yRow: np.ndarray,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    dvddDt: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cTriodeP: float,
    cTriodeN: float,
    hasInBus: bool,
    cM10GdBase: float,
    cM10GsBase: float,
    outZ: np.ndarray,
    outQOut: np.ndarray,
    outQIn: np.ndarray,
    cInvP: float,
    cInvN: float,
    iExtRow: np.ndarray,
    hasIExt: bool,
    mmRow: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
):
    """
    Core exact passive SPD multi-bus Schur-complement reduction for one neuron,
    supporting dVDD/dt, external nodal current injection, Pelgrom mismatch, and GIDL.
    """
    v1 = yRow[0]
    v2 = yRow[1]
    v3 = yRow[2]
    vVgnd = yRow[3]
    vTail = yRow[4]
    vOut = yRow[5]
    vSrc = yRow[6]
    vCap = yRow[7]

    if hasMm:
        dvthRn = mmRow[0]
        dvthRp = mmRow[1]
        dvthM10 = mmRow[2]
        dvthM12 = mmRow[3]
        dvthBuf = mmRow[4]
        dvthM11 = mmRow[5]
        sM10 = 1.0 + mmRow[6]
        sM12 = 1.0 + mmRow[7]
    else:
        dvthRn = 0.0
        dvthRp = 0.0
        dvthM10 = 0.0
        dvthM12 = 0.0
        dvthBuf = 0.0
        dvthM11 = 0.0
        sM10 = 1.0
        sM12 = 1.0

    pi0 = pmosP[0]; pvth0 = pmosP[1]; pnvt = pmosP[2] * vt; psigd = pmosP[3]
    pam1 = pmosP[5] - 1.0; pth = pmosP[6]; pvds0 = pmosP[7]; pmnvt = pmosP[8] * pnvt
    pbeta = pmosP[9]; pinvb = 1.0 / pbeta; plam = pmosP[10]; pkap = pmosP[11]

    ni0 = nmosP[0]; nvth0 = nmosP[1]; nnvt = nmosP[2] * vt; nsigd = nmosP[3]; ngamb = nmosP[4]
    nam1 = nmosP[5] - 1.0; nth = nmosP[6]; nvds0 = nmosP[7]; nmnvt = nmosP[8] * nnvt
    nbeta = nmosP[9]; ninvb = 1.0 / nbeta; nlam = nmosP[10]; nkap = nmosP[11]

    iM0 = _pmosIsdUNb(v1 + dvthRp, v2, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM3 = _pmosIsdUNb(v2 + dvthRp, v3, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM4 = _pmosIsdUNb(v3 + dvthRp, v1, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)

    iM1 = _nmosIdsUNb(v1 - dvthRn, v2, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM2 = _nmosIdsUNb(v2 - dvthRn, v3, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM5 = _nmosIdsUNb(v3 - dvthRn, v1, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)

    iM6 = _pmosIsdUNb(v3 + dvthBuf, vOut, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM7 = _nmosIdsUNb(v1 - dvthBuf, vOut, vSrc, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM8 = _nmosIdsUNb(vSrc - dvthBuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM9 = _nmosIdsUNb(vBias - dvthBuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)

    iM10 = _nmosIdsUNb(vStim - dvthM10, vVgnd, vTail, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM10
    iM12 = _nmosIdsUNb(vCap - dvthM12, vTail, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM12

    if dynamicDram:
        iM11 = _nmosIdsUNb(vWl - dvthM11, vBl, vCap, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
        iCap = iM11 - gLeakDram * vCap
        if hasGidl:
            iCap -= _m11GidlNb(vCap, vWl, gidlP)
    else:
        iCap = 0.0

    b10 = iM4 - iM5
    b11 = iM0 - iM1
    b12 = iM3 - iM2
    b13 = iM1 + iM2 + iM5 - iM10
    b14 = iM10 - iM12
    b15 = iM7 - iM8 - iM9
    b16 = iCap
    i5Tot = iM6 - iM7

    if dvddDt != 0.0:
        b10 += cVdd[0] * dvddDt
        b11 += cVdd[1] * dvddDt
        b12 += cVdd[2] * dvddDt
        b13 += cVdd[3] * dvddDt
        b14 += cVdd[4] * dvddDt
        b15 += cVdd[6] * dvddDt
        b16 += cVdd[7] * dvddDt
        i5Tot += cVdd[5] * dvddDt

    if hasIExt:
        b10 += iExtRow[0]
        b11 += iExtRow[1]
        b12 += iExtRow[2]
        b13 += iExtRow[3]
        b14 += iExtRow[4]
        b15 += iExtRow[6]
        b16 += iExtRow[7]
        i5Tot += iExtRow[5]

    if _isLarshSparseCmatNb(cMat):
        c00 = cMat[0, 0]; c01 = cMat[0, 1]; c02 = cMat[0, 2]; c03 = cMat[0, 3]
        c05 = cMat[0, 5]; c06 = cMat[0, 6]
        c11 = cMat[1, 1]; c12 = cMat[1, 2]; c13 = cMat[1, 3]
        c22 = cMat[2, 2]; c23 = cMat[2, 3]; c25 = cMat[2, 5]
        c33 = cMat[3, 3]; c44 = cMat[4, 4]; c47 = cMat[4, 7]
        c55 = cMat[5, 5]; c66 = cMat[6, 6]; c77 = cMat[7, 7]
        invVdsat2 = 1.0 / (0.14 * 0.14)
        vthP = pmosP[1]
        vthN = nmosP[1]
        if cTriodeP > 0.0 or cInvP > 0.0:
            f0 = _invWeightNb(vdd - v1, vthP)
            if cInvP > 0.0:
                c00 += cInvP * f0
            if cTriodeP > 0.0:
                dv = vdd - v2; dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                c00 += dc; c11 += dc; c01 -= dc
            f3 = _invWeightNb(vdd - v2, vthP)
            if cInvP > 0.0:
                c11 += cInvP * f3
            if cTriodeP > 0.0:
                dv = vdd - v3; dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                c11 += dc; c22 += dc; c12 -= dc
            f4 = _invWeightNb(vdd - v3, vthP)
            if cInvP > 0.0:
                c22 += cInvP * f4
            if cTriodeP > 0.0:
                dv = vdd - v1; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                c22 += dc; c00 += dc; c02 -= dc
                dv = vdd - vOut; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                c22 += dc; c55 += dc; c25 -= dc
        if cTriodeN > 0.0 or cInvN > 0.0:
            f1 = _invWeightNb(v1 - vVgnd, vthN)
            if cInvN > 0.0:
                di = cInvN * f1; c00 += di; c33 += di; c03 -= di
            if cTriodeN > 0.0:
                dv = v2 - vVgnd; dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                c00 += dc; c11 += dc; c01 -= dc
            f2 = _invWeightNb(v2 - vVgnd, vthN)
            if cInvN > 0.0:
                di = cInvN * f2; c11 += di; c33 += di; c13 -= di
            if cTriodeN > 0.0:
                dv = v3 - vVgnd; dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                c11 += dc; c22 += dc; c12 -= dc
            f5 = _invWeightNb(v3 - vVgnd, vthN)
            if cInvN > 0.0:
                di = cInvN * f5; c22 += di; c33 += di; c23 -= di
            if cTriodeN > 0.0:
                dv = v1 - vVgnd; dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                c22 += dc; c00 += dc; c02 -= dc
            if cTriodeN > 0.0:
                f7 = _invWeightNb(v1 - vSrc, vthN)
                dv = vOut - vSrc; dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                c00 += dc; c55 += dc; c05 -= dc

        uOut0 = c05
        uOut2 = c25
        uIn3 = 0.0
        uIn4 = 0.0
        cGgM10 = 0.0
        if hasInBus:
            fM10 = _m10InvFracNb(vStim - vTail)
            cGdM10 = 14.0e-18 + 32.0e-18 * fM10
            cGsM10 = 15.3e-18 + 33.5e-18 * fM10
            cGgM10 = cGdM10 + cGsM10 + 3.0e-18
            dGd = cGdM10 - cM10GdBase
            if dGd > 0.0:
                c33 += dGd
            dGs = cGsM10 - cM10GsBase
            if dGs > 0.0:
                c44 += dGs
            uIn3 = -cGdM10
            uIn4 = -cGsM10

        _solveExactLarsh7x7BusNb(
            c00, c01, c02, c03, c06, c11, c12, c13, c22, c23,
            c33, c44, c47, c66, c77,
            b10, b11, b12, b13, b14, b15, b16,
            uOut0, uOut2, hasInBus, uIn3, uIn4,
            outZ, outQOut, outQIn,
        )
        sOo = c55 - (uOut0 * outQOut[0] + uOut2 * outQOut[2])
        rO = i5Tot - (uOut0 * outZ[0] + uOut2 * outZ[2])
        if hasInBus:
            sIi = cGgM10 - (uIn3 * outQIn[3] + uIn4 * outQIn[4])
            rI = -(uIn3 * outZ[3] + uIn4 * outZ[4])
            sIo = -(uIn3 * outQOut[3] + uIn4 * outQOut[4])
        else:
            sIi = 0.0
            rI = 0.0
            sIo = 0.0
        return sOo, rO, sIi, rI, sIo, iM0 + iM3 + iM4 + iM6

    cW = cMat.copy()
    if cTriodeP > 0.0 or cTriodeN > 0.0 or cInvP > 0.0 or cInvN > 0.0:
        _stampDynamicCapsNb(
            cW, v1, v2, v3, vVgnd, vOut, vSrc, vdd,
            pmosP[1], nmosP[1], cTriodeP, cTriodeN, cInvP, cInvN,
        )

    A = np.empty((7, 7), dtype=np.float64)
    b1 = np.empty(7, dtype=np.float64)
    b2 = np.empty(7, dtype=np.float64)
    b3 = np.zeros(7, dtype=np.float64)
    for r in range(7):
        sr = r if r < 5 else r + 1
        b2[r] = cW[sr, 5]
        for c in range(7):
            sc = c if c < 5 else c + 1
            A[r, c] = cW[sr, sc]

    b1[0] = b10; b1[1] = b11; b1[2] = b12; b1[3] = b13
    b1[4] = b14; b1[5] = b15; b1[6] = b16

    uOut0 = cW[0, 5]
    uOut2 = cW[2, 5]

    if hasInBus:
        fM10 = _m10InvFracNb(vStim - vTail)
        cGdM10 = 14.0e-18 + 32.0e-18 * fM10
        cGsM10 = 15.3e-18 + 33.5e-18 * fM10
        cGgM10 = cGdM10 + cGsM10 + 3.0e-18
        dGd = cGdM10 - cM10GdBase
        if dGd > 0.0:
            A[3, 3] += dGd
        dGs = cGsM10 - cM10GsBase
        if dGs > 0.0:
            A[4, 4] += dGs
        uIn3 = -cGdM10
        uIn4 = -cGsM10
        b3[3] = uIn3
        b3[4] = uIn4
        _solve7x7ThreeRhsNb(A, b1, b2, b3, outZ, outQOut, outQIn)
        sOo = cW[5, 5] - (uOut0 * outQOut[0] + uOut2 * outQOut[2])
        rO = i5Tot - (uOut0 * outZ[0] + uOut2 * outZ[2])
        sIi = cGgM10 - (uIn3 * outQIn[3] + uIn4 * outQIn[4])
        rI = -(uIn3 * outZ[3] + uIn4 * outZ[4])
        sIo = -(uIn3 * outQOut[3] + uIn4 * outQOut[4])
    else:
        _solve7x7TwoRhsNb(A, b1, b2, outZ, outQOut)
        for r in range(7):
            outQIn[r] = 0.0
        sOo = cW[5, 5] - (uOut0 * outQOut[0] + uOut2 * outQOut[2])
        rO = i5Tot - (uOut0 * outZ[0] + uOut2 * outZ[2])
        sIi = 0.0
        rI = 0.0
        sIo = 0.0

    return sOo, rO, sIi, rI, sIo, iM0 + iM3 + iM4 + iM6


@njit(cache=True, error_model="numpy", inline="never")
def _larshNeuronRhsCachedNb(
    yRow: np.ndarray,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    dvddDt: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparseCmat: bool,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    outDy: np.ndarray,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExtRow: np.ndarray,
    hasIExt: bool,
    mmRow: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    saveCache: bool,
    mCurRow: np.ndarray,
    fSigRow: np.ndarray,
) -> float:
    """
    Bit-exact zero-allocation single-neuron RHS with optional current/sigmoid cache
    population for ``_larshNeuronSparseFdJacNb``.
    """
    v1 = yRow[0]; v2 = yRow[1]; v3 = yRow[2]; vVgnd = yRow[3]
    vTail = yRow[4]; vOut = yRow[5]; vSrc = yRow[6]; vCap = yRow[7]
    vs = vStim if vStim > 0.0 else 0.0

    if hasMm:
        drn = mmRow[0]; drp = mmRow[1]; dm10 = mmRow[2]; dm12 = mmRow[3]
        dbuf = mmRow[4]; dm11 = mmRow[5]; sM10 = 1.0 + mmRow[6]; sM12 = 1.0 + mmRow[7]
    else:
        drn = 0.0; drp = 0.0; dm10 = 0.0; dm12 = 0.0
        dbuf = 0.0; dm11 = 0.0; sM10 = 1.0; sM12 = 1.0

    pi0 = pmosP[0]; pvth0 = pmosP[1]; pnvt = pmosP[2] * vt; psigd = pmosP[3]
    pam1 = pmosP[5] - 1.0; pth = pmosP[6]; pvds0 = pmosP[7]; pmnvt = pmosP[8] * pnvt
    pbeta = pmosP[9]; pinvb = 1.0 / pbeta; plam = pmosP[10]; pkap = pmosP[11]

    ni0 = nmosP[0]; nvth0 = nmosP[1]; nnvt = nmosP[2] * vt; nsigd = nmosP[3]; ngamb = nmosP[4]
    nam1 = nmosP[5] - 1.0; nth = nmosP[6]; nvds0 = nmosP[7]; nmnvt = nmosP[8] * nnvt
    nbeta = nmosP[9]; ninvb = 1.0 / nbeta; nlam = nmosP[10]; nkap = nmosP[11]

    iM0 = _pmosIsdUNb(v1 + drp, v2, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM3 = _pmosIsdUNb(v2 + drp, v3, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM4 = _pmosIsdUNb(v3 + drp, v1, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
    iM6 = _pmosIsdUNb(v3 + dbuf, vOut, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)

    iM1 = _nmosIdsUNb(v1 - drn, v2, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM2 = _nmosIdsUNb(v2 - drn, v3, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM5 = _nmosIdsUNb(v3 - drn, v1, vVgnd, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM7 = _nmosIdsUNb(v1 - dbuf, vOut, vSrc, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM8 = _nmosIdsUNb(vSrc - dbuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM9 = _nmosIdsUNb(vBias - dbuf, vSrc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
    iM10 = _nmosIdsUNb(vs - dm10, vVgnd, vTail, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM10
    iM12 = _nmosIdsUNb(vCap - dm12, vTail, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * sM12

    if dynamicDram:
        iM11 = _nmosIdsUNb(vWl - dm11, vBl, vCap, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
        iCap = iM11 - gLeakDram * vCap
        if hasGidl:
            iCap -= _m11GidlNb(vCap, vWl, gidlP)
    else:
        iM11 = 0.0
        iCap = 0.0

    if saveCache:
        mCurRow[0] = iM0; mCurRow[1] = iM3; mCurRow[2] = iM4; mCurRow[3] = iM6
        mCurRow[4] = iM1; mCurRow[5] = iM2; mCurRow[6] = iM5; mCurRow[7] = iM7
        mCurRow[8] = iM8; mCurRow[9] = iM9; mCurRow[10] = iM10; mCurRow[11] = iM12
        mCurRow[12] = iM11

    b0 = iM4 - iM5
    b1 = iM0 - iM1
    b2 = iM3 - iM2
    b3 = iM1 + iM2 + iM5 - iM10
    b4 = iM10 - iM12
    b5 = iM6 - iM7
    b6 = iM7 - iM8 - iM9
    b7 = iCap

    if dvddDt != 0.0:
        b0 += cVdd[0] * dvddDt; b1 += cVdd[1] * dvddDt
        b2 += cVdd[2] * dvddDt; b3 += cVdd[3] * dvddDt
        b4 += cVdd[4] * dvddDt; b5 += cVdd[5] * dvddDt
        b6 += cVdd[6] * dvddDt; b7 += cVdd[7] * dvddDt

    if hasIExt:
        b0 += iExtRow[0]; b1 += iExtRow[1]
        b2 += iExtRow[2]; b3 += iExtRow[3]
        b4 += iExtRow[4]; b5 += iExtRow[5]
        b6 += iExtRow[6]; b7 += iExtRow[7]

    hasDynP = (cTriodeP > 0.0) or (cInvP > 0.0)
    hasDynN = (cTriodeN > 0.0) or (cInvN > 0.0)
    if hasDynP or hasDynN:
        if isSparseCmat:
            c00 = cMat[0, 0]; c01 = cMat[0, 1]; c02 = cMat[0, 2]; c03 = cMat[0, 3]
            c05 = cMat[0, 5]; c06 = cMat[0, 6]
            c11 = cMat[1, 1]; c12 = cMat[1, 2]; c13 = cMat[1, 3]
            c22 = cMat[2, 2]; c23 = cMat[2, 3]; c25 = cMat[2, 5]
            c33 = cMat[3, 3]; c44 = cMat[4, 4]; c47 = cMat[4, 7]
            c55 = cMat[5, 5]; c66 = cMat[6, 6]; c77 = cMat[7, 7]
            invVdsat2 = 1.0 / (0.14 * 0.14)
            f0 = 0.0; f3 = 0.0; f4 = 0.0; f1 = 0.0; f2 = 0.0; f5 = 0.0; f7 = 0.0
            if hasDynP:
                f0 = _invWeightNb(vdd - v1, pvth0)
                f3 = _invWeightNb(vdd - v2, pvth0)
                f4 = _invWeightNb(vdd - v3, pvth0)
                if cInvP > 0.0:
                    c00 += cInvP * f0; c11 += cInvP * f3; c22 += cInvP * f4
                if cTriodeP > 0.0:
                    dv = vdd - v2; dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = vdd - v3; dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = vdd - v1; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vdd - vOut; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c55 += dc; c25 -= dc
            if hasDynN:
                f1 = _invWeightNb(v1 - vVgnd, nvth0)
                f2 = _invWeightNb(v2 - vVgnd, nvth0)
                f5 = _invWeightNb(v3 - vVgnd, nvth0)
                if cInvN > 0.0:
                    di = cInvN * f1; c00 += di; c33 += di; c03 -= di
                    di = cInvN * f2; c11 += di; c33 += di; c13 -= di
                    di = cInvN * f5; c22 += di; c33 += di; c23 -= di
                if cTriodeN > 0.0:
                    dv = v2 - vVgnd; dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = v3 - vVgnd; dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = v1 - vVgnd; dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    f7 = _invWeightNb(v1 - vSrc, nvth0)
                    dv = vOut - vSrc; dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c55 += dc; c05 -= dc
            if saveCache:
                fSigRow[0] = f0; fSigRow[1] = f3; fSigRow[2] = f4
                fSigRow[3] = f1; fSigRow[4] = f2; fSigRow[5] = f5; fSigRow[6] = f7
            _solveExactLarsh8x8Nb(
                c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                c33, c44, c47, c55, c66, c77,
                b0, b1, b2, b3, b4, b5, b6, b7, dynamicDram, outDy,
            )
        else:
            cW = cMat.copy()
            bW = np.empty(8, dtype=np.float64)
            bW[0] = b0; bW[1] = b1; bW[2] = b2; bW[3] = b3
            bW[4] = b4; bW[5] = b5; bW[6] = b6; bW[7] = b7
            _stampDynamicCapsNb(
                cW, v1, v2, v3, vVgnd, vOut, vSrc, vdd,
                pvth0, nvth0, cTriodeP, cTriodeN, cInvP, cInvN,
            )
            _solveSpd8x8Nb(cW, bW, outDy)
            if not dynamicDram:
                outDy[7] = 0.0
    else:
        for r in range(8):
            val = (
                cInv[r, 0] * b0 + cInv[r, 1] * b1 + cInv[r, 2] * b2 + cInv[r, 3] * b3
                + cInv[r, 4] * b4 + cInv[r, 5] * b5 + cInv[r, 6] * b6 + cInv[r, 7] * b7
            )
            if r == 7 and not dynamicDram:
                val = 0.0
            outDy[r] = val

    if cRingOdCoeff != 0.0:
        vddSafe = vdd if vdd > 0.20 else 0.20
        vddWt = (vdd - 0.50) / 0.40
        if vddWt < 0.0:
            vddWt = 0.0
        elif vddWt > 1.5:
            vddWt = 1.5
        factor = 1.0 + cRingOdCoeff * (0.38 - vVgnd / vddSafe) * vddWt
        if factor < 0.78:
            factor = 0.78
        elif factor > 1.25:
            factor = 1.25
        invOd = 1.0 / factor
        outDy[0] *= invOd; outDy[1] *= invOd; outDy[2] *= invOd

    return iM0 + iM3 + iM4 + iM6


@njit(cache=True, error_model="numpy", inline="never")
def _larshNeuronSparseFdJacNb(
    yRow: np.ndarray,
    fBase: np.ndarray,
    mCurRow: np.ndarray,
    fSigRow: np.ndarray,
    adt: float,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    dvddDt: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExtRow: np.ndarray,
    gSelfRow: np.ndarray,
    hasIExt: bool,
    mmRow: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    M: np.ndarray,
    fPert: np.ndarray,
) -> None:
    """
    Bit-exact (0.0 ULP vs full FD) sparse-dependency Jacobian M = I - adt * J(y)
    for a single non-bus neuron with sparse Larsh cMat. Evaluates ONLY the 8 PMOS
    + 17/19 NMOS + 3/8 sigmoids that actually change across the 7/8 FD columns
    (3.4x fewer transistor evaluations than dense FD, zero heap allocation).
    """
    eps = 1.0e-6
    invEps = 1.0 / eps
    nCols = 8 if dynamicDram else 7
    hasDynP = (cTriodeP > 0.0) or (cInvP > 0.0)
    hasDynN = (cTriodeN > 0.0) or (cInvN > 0.0)
    hasDyn = hasDynP or hasDynN

    v1Base = yRow[0]; v2Base = yRow[1]; v3Base = yRow[2]; vvBase = yRow[3]
    vcBase = yRow[4]; voBase = yRow[5]; vsrBase = yRow[6]; vcapBase = yRow[7]
    vs = vStim if vStim > 0.0 else 0.0

    if hasMm:
        drn = mmRow[0]; drp = mmRow[1]; dm10 = mmRow[2]; dm12 = mmRow[3]
        dbuf = mmRow[4]; dm11 = mmRow[5]; s10 = 1.0 + mmRow[6]; s12 = 1.0 + mmRow[7]
    else:
        drn = 0.0; drp = 0.0; dm10 = 0.0; dm12 = 0.0
        dbuf = 0.0; dm11 = 0.0; s10 = 1.0; s12 = 1.0

    pi0 = pmosP[0]; pvth0 = pmosP[1]; pnvt = pmosP[2] * vt; psigd = pmosP[3]
    pam1 = pmosP[5] - 1.0; pth = pmosP[6]; pvds0 = pmosP[7]; pmnvt = pmosP[8] * pnvt
    pbeta = pmosP[9]; pinvb = 1.0 / pbeta; plam = pmosP[10]; pkap = pmosP[11]

    ni0 = nmosP[0]; nvth0 = nmosP[1]; nnvt = nmosP[2] * vt; nsigd = nmosP[3]; ngamb = nmosP[4]
    nam1 = nmosP[5] - 1.0; nth = nmosP[6]; nvds0 = nmosP[7]; nmnvt = nmosP[8] * nnvt
    nbeta = nmosP[9]; ninvb = 1.0 / nbeta; nlam = nmosP[10]; nkap = nmosP[11]

    m0Base = mCurRow[0]; m3Base = mCurRow[1]; m4Base = mCurRow[2]; m6Base = mCurRow[3]
    m1Base = mCurRow[4]; m2Base = mCurRow[5]; m5Base = mCurRow[6]; m7Base = mCurRow[7]
    m8Base = mCurRow[8]; m9Base = mCurRow[9]; m10Base = mCurRow[10]; m12Base = mCurRow[11]
    m11Base = mCurRow[12]

    if dynamicDram:
        icapBase = m11Base - gLeakDram * vcapBase
        if hasGidl:
            icapBase -= _m11GidlNb(vcapBase, vWl, gidlP)
    else:
        icapBase = 0.0

    c00B = cMat[0, 0]; c01B = cMat[0, 1]; c02B = cMat[0, 2]; c03B = cMat[0, 3]
    c05B = cMat[0, 5]; c06B = cMat[0, 6]
    c11B = cMat[1, 1]; c12B = cMat[1, 2]; c13B = cMat[1, 3]
    c22B = cMat[2, 2]; c23B = cMat[2, 3]; c25B = cMat[2, 5]
    c33B = cMat[3, 3]; c44B = cMat[4, 4]; c47B = cMat[4, 7]
    c55B = cMat[5, 5]; c66B = cMat[6, 6]; c77B = cMat[7, 7]

    f0Base = fSigRow[0]; f3Base = fSigRow[1]; f4Base = fSigRow[2]
    f1Base = fSigRow[3]; f2Base = fSigRow[4]; f5Base = fSigRow[5]; f7Base = fSigRow[6]
    invVdsat2 = 1.0 / (0.14 * 0.14)

    if cRingOdCoeff != 0.0:
        vddSafe = vdd if vdd > 0.20 else 0.20
        vddWt = (vdd - 0.50) / 0.40
        if vddWt < 0.0:
            vddWt = 0.0
        elif vddWt > 1.5:
            vddWt = 1.5
        fac0 = 1.0 + cRingOdCoeff * (0.38 - vvBase / vddSafe) * vddWt
        if fac0 < 0.78:
            fac0 = 0.78
        elif fac0 > 1.25:
            fac0 = 1.25
        invOd0 = 1.0 / fac0
    else:
        vddSafe = 0.90
        vddWt = 0.0
        invOd0 = 1.0

    if not dynamicDram:
        for r in range(7):
            M[r, 7] = 0.0
        M[7, 7] = 1.0

    for col in range(nCols):
        m0 = m0Base; m3 = m3Base; m4 = m4Base; m6 = m6Base
        m1 = m1Base; m2 = m2Base; m5 = m5Base; m7 = m7Base
        m8 = m8Base; m9 = m9Base; m10 = m10Base; m12 = m12Base
        icap = icapBase
        v1 = v1Base; v2 = v2Base; v3 = v3Base; vv = vvBase; vo = voBase; vsr = vsrBase
        f0 = f0Base; f3 = f3Base; f4 = f4Base; f1 = f1Base; f2 = f2Base; f5 = f5Base; f7 = f7Base

        if col == 0:
            v1 = v1Base + eps
            m0 = _pmosIsdUNb(v1 + drp, v2Base, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m4 = _pmosIsdUNb(v3Base + drp, v1, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m1 = _nmosIdsUNb(v1 - drn, v2Base, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m5 = _nmosIdsUNb(v3Base - drn, v1, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m7 = _nmosIdsUNb(v1 - dbuf, voBase, vsrBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            if hasDynP: f0 = _invWeightNb(vdd - v1, pvth0)
            if hasDynN:
                f1 = _invWeightNb(v1 - vvBase, nvth0)
                if cTriodeN > 0.0: f7 = _invWeightNb(v1 - vsrBase, nvth0)
        elif col == 1:
            v2 = v2Base + eps
            m0 = _pmosIsdUNb(v1Base + drp, v2, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m3 = _pmosIsdUNb(v2 + drp, v3Base, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m1 = _nmosIdsUNb(v1Base - drn, v2, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m2 = _nmosIdsUNb(v2 - drn, v3Base, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            if hasDynP: f3 = _invWeightNb(vdd - v2, pvth0)
            if hasDynN: f2 = _invWeightNb(v2 - vvBase, nvth0)
        elif col == 2:
            v3 = v3Base + eps
            m3 = _pmosIsdUNb(v2Base + drp, v3, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m4 = _pmosIsdUNb(v3 + drp, v1Base, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m6 = _pmosIsdUNb(v3 + dbuf, voBase, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m2 = _nmosIdsUNb(v2Base - drn, v3, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m5 = _nmosIdsUNb(v3 - drn, v1Base, vvBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            if hasDynP: f4 = _invWeightNb(vdd - v3, pvth0)
            if hasDynN: f5 = _invWeightNb(v3 - vvBase, nvth0)
        elif col == 3:
            vv = vvBase + eps
            m1 = _nmosIdsUNb(v1Base - drn, v2Base, vv, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m2 = _nmosIdsUNb(v2Base - drn, v3Base, vv, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m5 = _nmosIdsUNb(v3Base - drn, v1Base, vv, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m10 = _nmosIdsUNb(vs - dm10, vv, vcBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * s10
            if hasDynN:
                f1 = _invWeightNb(v1Base - vv, nvth0)
                f2 = _invWeightNb(v2Base - vv, nvth0)
                f5 = _invWeightNb(v3Base - vv, nvth0)
        elif col == 4:
            vc = vcBase + eps
            m10 = _nmosIdsUNb(vs - dm10, vvBase, vc, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * s10
            m12 = _nmosIdsUNb(vcapBase - dm12, vc, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * s12
        elif col == 5:
            vo = voBase + eps
            m6 = _pmosIsdUNb(v3Base + dbuf, vo, vdd, pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap)
            m7 = _nmosIdsUNb(v1Base - dbuf, vo, vsrBase, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
        elif col == 6:
            vsr = vsrBase + eps
            m7 = _nmosIdsUNb(v1Base - dbuf, voBase, vsr, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m8 = _nmosIdsUNb(vsr - dbuf, vsr, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            m9 = _nmosIdsUNb(vBias - dbuf, vsr, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            if hasDynN and cTriodeN > 0.0: f7 = _invWeightNb(v1Base - vsr, nvth0)
        else:
            vcapP = vcapBase + eps
            m12 = _nmosIdsUNb(vcapP - dm12, vcBase, 0.0, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap) * s12
            m11 = _nmosIdsUNb(vWl - dm11, vBl, vcapP, ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap)
            icap = m11 - gLeakDram * vcapP
            if hasGidl:
                icap -= _m11GidlNb(vcapP, vWl, gidlP)

        b0 = m4 - m5
        b1 = m0 - m1
        b2 = m3 - m2
        b3 = m1 + m2 + m5 - m10
        b4 = m10 - m12
        b5 = m6 - m7
        b6 = m7 - m8 - m9
        b7 = icap

        if dvddDt != 0.0:
            b0 += cVdd[0] * dvddDt; b1 += cVdd[1] * dvddDt
            b2 += cVdd[2] * dvddDt; b3 += cVdd[3] * dvddDt
            b4 += cVdd[4] * dvddDt; b5 += cVdd[5] * dvddDt
            b6 += cVdd[6] * dvddDt; b7 += cVdd[7] * dvddDt

        if hasIExt:
            b0 += (iExtRow[0] - gSelfRow[0] * eps) if col == 0 else iExtRow[0]
            b1 += (iExtRow[1] - gSelfRow[1] * eps) if col == 1 else iExtRow[1]
            b2 += (iExtRow[2] - gSelfRow[2] * eps) if col == 2 else iExtRow[2]
            b3 += (iExtRow[3] - gSelfRow[3] * eps) if col == 3 else iExtRow[3]
            b4 += (iExtRow[4] - gSelfRow[4] * eps) if col == 4 else iExtRow[4]
            b5 += (iExtRow[5] - gSelfRow[5] * eps) if col == 5 else iExtRow[5]
            b6 += (iExtRow[6] - gSelfRow[6] * eps) if col == 6 else iExtRow[6]
            b7 += (iExtRow[7] - gSelfRow[7] * eps) if col == 7 else iExtRow[7]

        if hasDyn:
            c00 = c00B; c01 = c01B; c02 = c02B; c03 = c03B; c05 = c05B
            c11 = c11B; c12 = c12B; c13 = c13B
            c22 = c22B; c23 = c23B; c25 = c25B
            c33 = c33B; c55 = c55B
            if hasDynP:
                if cInvP > 0.0:
                    c00 += cInvP * f0; c11 += cInvP * f3; c22 += cInvP * f4
                if cTriodeP > 0.0:
                    dv = vdd - v2; dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = vdd - v3; dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = vdd - v1; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vdd - vo; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c55 += dc; c25 -= dc
            if hasDynN:
                if cInvN > 0.0:
                    di = cInvN * f1; c00 += di; c33 += di; c03 -= di
                    di = cInvN * f2; c11 += di; c33 += di; c13 -= di
                    di = cInvN * f5; c22 += di; c33 += di; c23 -= di
                if cTriodeN > 0.0:
                    dv = v2 - vv; dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = v3 - vv; dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = v1 - vv; dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vo - vsr; dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c55 += dc; c05 -= dc
            _solveExactLarsh8x8Nb(
                c00, c01, c02, c03, c05, c06B, c11, c12, c13, c22, c23, c25,
                c33, c44B, c47B, c55, c66B, c77B,
                b0, b1, b2, b3, b4, b5, b6, b7, dynamicDram, fPert,
            )
        else:
            for r in range(8):
                val = (
                    cInv[r, 0] * b0 + cInv[r, 1] * b1 + cInv[r, 2] * b2 + cInv[r, 3] * b3
                    + cInv[r, 4] * b4 + cInv[r, 5] * b5 + cInv[r, 6] * b6 + cInv[r, 7] * b7
                )
                if r == 7 and not dynamicDram:
                    val = 0.0
                fPert[r] = val

        if cRingOdCoeff != 0.0:
            if col == 3:
                fac3 = 1.0 + cRingOdCoeff * (0.38 - vv / vddSafe) * vddWt
                if fac3 < 0.78:
                    fac3 = 0.78
                elif fac3 > 1.25:
                    fac3 = 1.25
                invOd = 1.0 / fac3
            else:
                invOd = invOd0
            fPert[0] *= invOd; fPert[1] *= invOd; fPert[2] *= invOd

        for r in range(8):
            baseVal = 1.0 if r == col else 0.0
            M[r, col] = baseVal - adt * (fPert[r] - fBase[r]) * invEps


@njit(cache=True, error_model="numpy", inline="never")
def _larshBatchRhsNb(
    Y: np.ndarray,
    vStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vddA: np.ndarray,
    dvddA: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cMatBatch: np.ndarray,
    cVddBatch: np.ndarray,
    isSparseCmat: bool,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExtBuf: np.ndarray,
    hasIExt: bool,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    outDy: np.ndarray,
    outIvdd: np.ndarray,
    pVg: np.ndarray,
    pVd: np.ndarray,
    pVdd: np.ndarray,
    pOut: np.ndarray,
    nVg: np.ndarray,
    nVd: np.ndarray,
    nVs: np.ndarray,
    nOut: np.ndarray,
    spVgs: np.ndarray,
    spOut: np.ndarray,
    snVgs: np.ndarray,
    snOut: np.ndarray,
    saveCache: bool,
    mCurCache: np.ndarray,
    fSigCache: np.ndarray,
) -> None:
    """
    SIMD-batched Numba RHS evaluating all N non-bus neurons in one <= 2 ULP
    double-double PMOS + NMOS + sigmoid vector pass with bit-exact 8x8 solves.
    """
    nNeurons = Y.shape[0]
    nNmos = 9 if dynamicDram else 8
    hasDynP = (cTriodeP > 0.0) or (cInvP > 0.0)
    hasDynN = (cTriodeN > 0.0) or (cInvN > 0.0)
    hasDyn = hasDynP or hasDynN

    for i in range(nNeurons):
        v1 = Y[i, 0]; v2 = Y[i, 1]; v3 = Y[i, 2]; vVgnd = Y[i, 3]
        vTail = Y[i, 4]; vOut = Y[i, 5]; vSrc = Y[i, 6]; vCap = Y[i, 7]
        vs = vStim[i]
        if vs < 0.0:
            vs = 0.0
        vdd = vddA[i]
        if hasMm:
            drn = mismatch[i, 0]; drp = mismatch[i, 1]
            dm10 = mismatch[i, 2]; dm12 = mismatch[i, 3]
            dbuf = mismatch[i, 4]; dm11 = mismatch[i, 5]
        else:
            drn = 0.0; drp = 0.0; dm10 = 0.0; dm12 = 0.0; dbuf = 0.0; dm11 = 0.0

        pb = 4 * i
        pVg[pb] = v1 + drp;      pVd[pb] = v2;    pVdd[pb] = vdd
        pVg[pb + 1] = v2 + drp;  pVd[pb + 1] = v3; pVdd[pb + 1] = vdd
        pVg[pb + 2] = v3 + drp;  pVd[pb + 2] = v1; pVdd[pb + 2] = vdd
        pVg[pb + 3] = v3 + dbuf; pVd[pb + 3] = vOut; pVdd[pb + 3] = vdd

        nb = nNmos * i
        nVg[nb] = v1 - drn;         nVd[nb] = v2;     nVs[nb] = vVgnd
        nVg[nb + 1] = v2 - drn;     nVd[nb + 1] = v3; nVs[nb + 1] = vVgnd
        nVg[nb + 2] = v3 - drn;     nVd[nb + 2] = v1; nVs[nb + 2] = vVgnd
        nVg[nb + 3] = v1 - dbuf;    nVd[nb + 3] = vOut; nVs[nb + 3] = vSrc
        nVg[nb + 4] = vSrc - dbuf; nVd[nb + 4] = vSrc; nVs[nb + 4] = 0.0
        nVg[nb + 5] = vBias[i] - dbuf; nVd[nb + 5] = vSrc; nVs[nb + 5] = 0.0
        nVg[nb + 6] = vs - dm10;    nVd[nb + 6] = vVgnd; nVs[nb + 6] = vTail
        nVg[nb + 7] = vCap - dm12; nVd[nb + 7] = vTail; nVs[nb + 7] = 0.0
        if dynamicDram:
            nVg[nb + 8] = vWl[i] - dm11; nVd[nb + 8] = vBl[i]; nVs[nb + 8] = vCap

        if hasDynP:
            spb = 3 * i
            spVgs[spb] = vdd - v1; spVgs[spb + 1] = vdd - v2; spVgs[spb + 2] = vdd - v3
        if hasDynN:
            snb = 4 * i
            snVgs[snb] = v1 - vVgnd; snVgs[snb + 1] = v2 - vVgnd
            snVgs[snb + 2] = v3 - vVgnd; snVgs[snb + 3] = v1 - vSrc

    pmosIsdBatchNb(pVg, pVd, pVdd, pOut, 4 * nNeurons, pmosP, vt)
    nmosIdsBatchNb(nVg, nVd, nVs, nOut, nNmos * nNeurons, nmosP, vt)
    if hasDynP:
        invWeightBatchNb(spVgs, pmosP[1], spOut, 3 * nNeurons)
    if hasDynN:
        invWeightBatchNb(snVgs, nmosP[1], snOut, 4 * nNeurons)

    invVdsat2 = 1.0 / (0.14 * 0.14)
    for i in range(nNeurons):
        pb = 4 * i
        nb = nNmos * i
        sM10 = (1.0 + mismatch[i, 6]) if hasMm else 1.0
        sM12 = (1.0 + mismatch[i, 7]) if hasMm else 1.0

        iM0 = pOut[pb]; iM3 = pOut[pb + 1]; iM4 = pOut[pb + 2]; iM6 = pOut[pb + 3]
        iM1 = nOut[nb]; iM2 = nOut[nb + 1]; iM5 = nOut[nb + 2]; iM7 = nOut[nb + 3]
        iM8 = nOut[nb + 4]; iM9 = nOut[nb + 5]
        iM10 = nOut[nb + 6] * sM10
        iM12 = nOut[nb + 7] * sM12

        vCap = Y[i, 7]
        if dynamicDram:
            iM11 = nOut[nb + 8]
            iCap = iM11 - gLeakDram * vCap
            if hasGidl:
                iCap -= _m11GidlNb(vCap, vWl[i], gidlP)
        else:
            iM11 = 0.0
            iCap = 0.0

        if saveCache:
            mCurCache[i, 0] = iM0; mCurCache[i, 1] = iM3; mCurCache[i, 2] = iM4; mCurCache[i, 3] = iM6
            mCurCache[i, 4] = iM1; mCurCache[i, 5] = iM2; mCurCache[i, 6] = iM5; mCurCache[i, 7] = iM7
            mCurCache[i, 8] = iM8; mCurCache[i, 9] = iM9; mCurCache[i, 10] = iM10; mCurCache[i, 11] = iM12
            mCurCache[i, 12] = iM11

        b0 = iM4 - iM5
        b1 = iM0 - iM1
        b2 = iM3 - iM2
        b3 = iM1 + iM2 + iM5 - iM10
        b4 = iM10 - iM12
        b5 = iM6 - iM7
        b6 = iM7 - iM8 - iM9
        b7 = iCap

        dvd = dvddA[i]
        if dvd != 0.0:
            b0 += cVddBatch[i, 0] * dvd; b1 += cVddBatch[i, 1] * dvd
            b2 += cVddBatch[i, 2] * dvd; b3 += cVddBatch[i, 3] * dvd
            b4 += cVddBatch[i, 4] * dvd; b5 += cVddBatch[i, 5] * dvd
            b6 += cVddBatch[i, 6] * dvd; b7 += cVddBatch[i, 7] * dvd

        if hasIExt:
            b0 += iExtBuf[i, 0]; b1 += iExtBuf[i, 1]
            b2 += iExtBuf[i, 2]; b3 += iExtBuf[i, 3]
            b4 += iExtBuf[i, 4]; b5 += iExtBuf[i, 5]
            b6 += iExtBuf[i, 6]; b7 += iExtBuf[i, 7]

        v1 = Y[i, 0]; v2 = Y[i, 1]; v3 = Y[i, 2]; vVgnd = Y[i, 3]
        vOut = Y[i, 5]; vSrc = Y[i, 6]; vdd = vddA[i]

        if hasDyn:
            f0 = spOut[3 * i] if hasDynP else 0.0
            f3 = spOut[3 * i + 1] if hasDynP else 0.0
            f4 = spOut[3 * i + 2] if hasDynP else 0.0
            f1 = snOut[4 * i] if hasDynN else 0.0
            f2 = snOut[4 * i + 1] if hasDynN else 0.0
            f5 = snOut[4 * i + 2] if hasDynN else 0.0
            f7 = snOut[4 * i + 3] if hasDynN else 0.0
            if saveCache:
                fSigCache[i, 0] = f0; fSigCache[i, 1] = f3; fSigCache[i, 2] = f4
                fSigCache[i, 3] = f1; fSigCache[i, 4] = f2; fSigCache[i, 5] = f5; fSigCache[i, 6] = f7

            cm = cMatBatch[i]
            if isSparseCmat:
                c00 = cm[0, 0]; c01 = cm[0, 1]; c02 = cm[0, 2]; c03 = cm[0, 3]
                c05 = cm[0, 5]; c06 = cm[0, 6]
                c11 = cm[1, 1]; c12 = cm[1, 2]; c13 = cm[1, 3]
                c22 = cm[2, 2]; c23 = cm[2, 3]; c25 = cm[2, 5]
                c33 = cm[3, 3]; c44 = cm[4, 4]; c47 = cm[4, 7]
                c55 = cm[5, 5]; c66 = cm[6, 6]; c77 = cm[7, 7]
                if hasDynP:
                    if cInvP > 0.0:
                        c00 += cInvP * f0; c11 += cInvP * f3; c22 += cInvP * f4
                    if cTriodeP > 0.0:
                        dv = vdd - v2; dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                        c00 += dc; c11 += dc; c01 -= dc
                        dv = vdd - v3; dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                        c11 += dc; c22 += dc; c12 -= dc
                        dv = vdd - v1; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                        c22 += dc; c00 += dc; c02 -= dc
                        dv = vdd - vOut; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                        c22 += dc; c55 += dc; c25 -= dc
                if hasDynN:
                    if cInvN > 0.0:
                        di = cInvN * f1; c00 += di; c33 += di; c03 -= di
                        di = cInvN * f2; c11 += di; c33 += di; c13 -= di
                        di = cInvN * f5; c22 += di; c33 += di; c23 -= di
                    if cTriodeN > 0.0:
                        dv = v2 - vVgnd; dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                        c00 += dc; c11 += dc; c01 -= dc
                        dv = v3 - vVgnd; dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                        c11 += dc; c22 += dc; c12 -= dc
                        dv = v1 - vVgnd; dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                        c22 += dc; c00 += dc; c02 -= dc
                        dv = vOut - vSrc; dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                        c00 += dc; c55 += dc; c05 -= dc
                _solveExactLarsh8x8Nb(
                    c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                    c33, c44, c47, c55, c66, c77,
                    b0, b1, b2, b3, b4, b5, b6, b7, dynamicDram, outDy[i],
                )
            else:
                cW = cm.copy()
                bW = np.empty(8, dtype=np.float64)
                bW[0] = b0; bW[1] = b1; bW[2] = b2; bW[3] = b3
                bW[4] = b4; bW[5] = b5; bW[6] = b6; bW[7] = b7
                _stampDynamicCapsNb(
                    cW, v1, v2, v3, vVgnd, vOut, vSrc, vdd,
                    pmosP[1], nmosP[1], cTriodeP, cTriodeN, cInvP, cInvN,
                )
                _solveSpd8x8Nb(cW, bW, outDy[i])
                if not dynamicDram:
                    outDy[i, 7] = 0.0
        else:
            ci = cInvBatch[i]
            for r in range(8):
                val = (
                    ci[r, 0] * b0 + ci[r, 1] * b1 + ci[r, 2] * b2 + ci[r, 3] * b3
                    + ci[r, 4] * b4 + ci[r, 5] * b5 + ci[r, 6] * b6 + ci[r, 7] * b7
                )
                if r == 7 and not dynamicDram:
                    val = 0.0
                outDy[i, r] = val

        if cRingOdCoeff != 0.0:
            vddSafe = vdd if vdd > 0.20 else 0.20
            vddWt = (vdd - 0.50) / 0.40
            if vddWt < 0.0:
                vddWt = 0.0
            elif vddWt > 1.5:
                vddWt = 1.5
            factor = 1.0 + cRingOdCoeff * (0.38 - vVgnd / vddSafe) * vddWt
            if factor < 0.78:
                factor = 0.78
            elif factor > 1.25:
                factor = 1.25
            invOd = 1.0 / factor
            outDy[i, 0] *= invOd
            outDy[i, 1] *= invOd
            outDy[i, 2] *= invOd

        outIvdd[i] = iM0 + iM3 + iM4 + iM6


@njit(cache=True, error_model="numpy", inline="never")
def _larshBatchBusSchur3Nb(
    Y: np.ndarray,
    vStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vddA: np.ndarray,
    dvddA: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cMatBatch: np.ndarray,
    cVddBatch: np.ndarray,
    isSparseCmat: bool,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    nBuses: int,
    iExtBuf: np.ndarray,
    hasIExt: bool,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    outDy: np.ndarray,
    outIvdd: np.ndarray,
    pVg: np.ndarray,
    pVd: np.ndarray,
    pVdd: np.ndarray,
    pOut: np.ndarray,
    nVg: np.ndarray,
    nVd: np.ndarray,
    nVs: np.ndarray,
    nOut: np.ndarray,
    spVgs: np.ndarray,
    spOut: np.ndarray,
    snVgs: np.ndarray,
    snOut: np.ndarray,
    sBus: np.ndarray,
    rBus: np.ndarray,
    dvBus: np.ndarray,
    zAll: np.ndarray,
    qoAll: np.ndarray,
    qiAll: np.ndarray,
) -> None:
    """
    SIMD-batched exact passive SPD multi-bus Schur-complement RHS for coupled circuits
    (<= 2 ULP double-double SIMD transistors + bit-exact 7x7/8x8 solves, zero heap alloc).
    """
    nNeurons = Y.shape[0]
    nNmos = 9 if dynamicDram else 8
    hasDynP = (cTriodeP > 0.0) or (cInvP > 0.0)
    hasDynN = (cTriodeN > 0.0) or (cInvN > 0.0)
    hasDyn = hasDynP or hasDynN

    for i in range(nNeurons):
        v1 = Y[i, 0]; v2 = Y[i, 1]; v3 = Y[i, 2]; vVgnd = Y[i, 3]
        vTail = Y[i, 4]; vOut = Y[i, 5]; vSrc = Y[i, 6]; vCap = Y[i, 7]
        vs = vStim[i]
        if vs < 0.0:
            vs = 0.0
        vdd = vddA[i]
        if hasMm:
            drn = mismatch[i, 0]; drp = mismatch[i, 1]
            dm10 = mismatch[i, 2]; dm12 = mismatch[i, 3]
            dbuf = mismatch[i, 4]; dm11 = mismatch[i, 5]
        else:
            drn = 0.0; drp = 0.0; dm10 = 0.0; dm12 = 0.0; dbuf = 0.0; dm11 = 0.0

        pb = 4 * i
        pVg[pb] = v1 + drp;      pVd[pb] = v2;    pVdd[pb] = vdd
        pVg[pb + 1] = v2 + drp;  pVd[pb + 1] = v3; pVdd[pb + 1] = vdd
        pVg[pb + 2] = v3 + drp;  pVd[pb + 2] = v1; pVdd[pb + 2] = vdd
        pVg[pb + 3] = v3 + dbuf; pVd[pb + 3] = vOut; pVdd[pb + 3] = vdd

        nb = nNmos * i
        nVg[nb] = v1 - drn;         nVd[nb] = v2;     nVs[nb] = vVgnd
        nVg[nb + 1] = v2 - drn;     nVd[nb + 1] = v3; nVs[nb + 1] = vVgnd
        nVg[nb + 2] = v3 - drn;     nVd[nb + 2] = v1; nVs[nb + 2] = vVgnd
        nVg[nb + 3] = v1 - dbuf;    nVd[nb + 3] = vOut; nVs[nb + 3] = vSrc
        nVg[nb + 4] = vSrc - dbuf; nVd[nb + 4] = vSrc; nVs[nb + 4] = 0.0
        nVg[nb + 5] = vBias[i] - dbuf; nVd[nb + 5] = vSrc; nVs[nb + 5] = 0.0
        nVg[nb + 6] = vs - dm10;    nVd[nb + 6] = vVgnd; nVs[nb + 6] = vTail
        nVg[nb + 7] = vCap - dm12; nVd[nb + 7] = vTail; nVs[nb + 7] = 0.0
        if dynamicDram:
            nVg[nb + 8] = vWl[i] - dm11; nVd[nb + 8] = vBl[i]; nVs[nb + 8] = vCap

        if hasDynP:
            spb = 3 * i
            spVgs[spb] = vdd - v1; spVgs[spb + 1] = vdd - v2; spVgs[spb + 2] = vdd - v3
        if hasDynN:
            snb = 4 * i
            snVgs[snb] = v1 - vVgnd; snVgs[snb + 1] = v2 - vVgnd
            snVgs[snb + 2] = v3 - vVgnd; snVgs[snb + 3] = v1 - vSrc

    pmosIsdBatchNb(pVg, pVd, pVdd, pOut, 4 * nNeurons, pmosP, vt)
    nmosIdsBatchNb(nVg, nVd, nVs, nOut, nNmos * nNeurons, nmosP, vt)
    if hasDynP:
        invWeightBatchNb(spVgs, pmosP[1], spOut, 3 * nNeurons)
    if hasDynN:
        invWeightBatchNb(snVgs, nmosP[1], snOut, 4 * nNeurons)

    for b1 in range(nBuses):
        rBus[b1] = 0.0
        dvBus[b1] = 0.0
        for b2 in range(nBuses):
            sBus[b1, b2] = 0.0

    invVdsat2 = 1.0 / (0.14 * 0.14)
    for i in range(nNeurons):
        pb = 4 * i
        nb = nNmos * i
        sM10 = (1.0 + mismatch[i, 6]) if hasMm else 1.0
        sM12 = (1.0 + mismatch[i, 7]) if hasMm else 1.0

        iM0 = pOut[pb]; iM3 = pOut[pb + 1]; iM4 = pOut[pb + 2]; iM6 = pOut[pb + 3]
        iM1 = nOut[nb]; iM2 = nOut[nb + 1]; iM5 = nOut[nb + 2]; iM7 = nOut[nb + 3]
        iM8 = nOut[nb + 4]; iM9 = nOut[nb + 5]
        iM10 = nOut[nb + 6] * sM10
        iM12 = nOut[nb + 7] * sM12

        vCap = Y[i, 7]
        if dynamicDram:
            iCap = nOut[nb + 8] - gLeakDram * vCap
            if hasGidl:
                iCap -= _m11GidlNb(vCap, vWl[i], gidlP)
        else:
            iCap = 0.0

        b0 = iM4 - iM5
        b1 = iM0 - iM1
        b2 = iM3 - iM2
        b3 = iM1 + iM2 + iM5 - iM10
        b4 = iM10 - iM12
        b5 = iM6 - iM7
        b6 = iM7 - iM8 - iM9
        b7 = iCap

        dvd = dvddA[i]
        if dvd != 0.0:
            b0 += cVddBatch[i, 0] * dvd; b1 += cVddBatch[i, 1] * dvd
            b2 += cVddBatch[i, 2] * dvd; b3 += cVddBatch[i, 3] * dvd
            b4 += cVddBatch[i, 4] * dvd; b5 += cVddBatch[i, 5] * dvd
            b6 += cVddBatch[i, 6] * dvd; b7 += cVddBatch[i, 7] * dvd

        if hasIExt:
            b0 += iExtBuf[i, 0]; b1 += iExtBuf[i, 1]
            b2 += iExtBuf[i, 2]; b3 += iExtBuf[i, 3]
            b4 += iExtBuf[i, 4]; b5 += iExtBuf[i, 5]
            b6 += iExtBuf[i, 6]; b7 += iExtBuf[i, 7]

        outIvdd[i] = iM0 + iM3 + iM4 + iM6
        v1 = Y[i, 0]; v2 = Y[i, 1]; v3 = Y[i, 2]; vVgnd = Y[i, 3]
        vTail = Y[i, 4]; vOut = Y[i, 5]; vSrc = Y[i, 6]; vdd = vddA[i]
        vs = vStim[i]
        if vs < 0.0:
            vs = 0.0

        bo = neuronOutBus[i]
        bi = neuronInBus[i]
        cm = cMatBatch[i]

        if isSparseCmat:
            c00 = cm[0, 0]; c01 = cm[0, 1]; c02 = cm[0, 2]; c03 = cm[0, 3]
            c05 = cm[0, 5]; c06 = cm[0, 6]
            c11 = cm[1, 1]; c12 = cm[1, 2]; c13 = cm[1, 3]
            c22 = cm[2, 2]; c23 = cm[2, 3]; c25 = cm[2, 5]
            c33 = cm[3, 3]; c44 = cm[4, 4]; c47 = cm[4, 7]
            c55 = cm[5, 5]; c66 = cm[6, 6]; c77 = cm[7, 7]
            if hasDynP:
                f0 = spOut[3 * i]; f3 = spOut[3 * i + 1]; f4 = spOut[3 * i + 2]
                if cInvP > 0.0:
                    c00 += cInvP * f0; c11 += cInvP * f3; c22 += cInvP * f4
                if cTriodeP > 0.0:
                    dv = vdd - v2; dc = cTriodeP * f0 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = vdd - v3; dc = cTriodeP * f3 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = vdd - v1; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vdd - vOut; dc = cTriodeP * f4 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c55 += dc; c25 -= dc
            if hasDynN:
                f1 = snOut[4 * i]; f2 = snOut[4 * i + 1]; f5 = snOut[4 * i + 2]; f7 = snOut[4 * i + 3]
                if cInvN > 0.0:
                    di = cInvN * f1; c00 += di; c33 += di; c03 -= di
                    di = cInvN * f2; c11 += di; c33 += di; c13 -= di
                    di = cInvN * f5; c22 += di; c33 += di; c23 -= di
                if cTriodeN > 0.0:
                    dv = v2 - vVgnd; dc = cTriodeN * f1 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c11 += dc; c01 -= dc
                    dv = v3 - vVgnd; dc = cTriodeN * f2 / (1.0 + dv * dv * invVdsat2)
                    c11 += dc; c22 += dc; c12 -= dc
                    dv = v1 - vVgnd; dc = cTriodeN * f5 / (1.0 + dv * dv * invVdsat2)
                    c22 += dc; c00 += dc; c02 -= dc
                    dv = vOut - vSrc; dc = cTriodeN * f7 / (1.0 + dv * dv * invVdsat2)
                    c00 += dc; c55 += dc; c05 -= dc

            if bo < 0:
                if hasDyn:
                    _solveExactLarsh8x8Nb(
                        c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                        c33, c44, c47, c55, c66, c77,
                        b0, b1, b2, b3, b4, b5, b6, b7, dynamicDram, outDy[i],
                    )
                else:
                    ci = cInvBatch[i]
                    for r in range(8):
                        val = (
                            ci[r, 0] * b0 + ci[r, 1] * b1 + ci[r, 2] * b2 + ci[r, 3] * b3
                            + ci[r, 4] * b4 + ci[r, 5] * b5 + ci[r, 6] * b6 + ci[r, 7] * b7
                        )
                        if r == 7 and not dynamicDram:
                            val = 0.0
                        outDy[i, r] = val
                if cRingOdCoeff != 0.0:
                    vddSafe = vdd if vdd > 0.20 else 0.20
                    vddWt = (vdd - 0.50) / 0.40
                    if vddWt < 0.0:
                        vddWt = 0.0
                    elif vddWt > 1.5:
                        vddWt = 1.5
                    factor = 1.0 + cRingOdCoeff * (0.38 - vVgnd / vddSafe) * vddWt
                    if factor < 0.78:
                        factor = 0.78
                    elif factor > 1.25:
                        factor = 1.25
                    invOd = 1.0 / factor
                    outDy[i, 0] *= invOd; outDy[i, 1] *= invOd; outDy[i, 2] *= invOd
            else:
                uOut0 = c05; uOut2 = c25
                uIn3 = 0.0; uIn4 = 0.0; cGgM10 = 0.0
                hasIn = bi >= 0
                if hasIn:
                    fM10 = _m10InvFracNb(vs - vTail)
                    cGdM10 = 14.0e-18 + 32.0e-18 * fM10
                    cGsM10 = 15.3e-18 + 33.5e-18 * fM10
                    cGgM10 = cGdM10 + cGsM10 + 3.0e-18
                    dGd = cGdM10 - cM10Base[i, 0]
                    if dGd > 0.0:
                        c33 += dGd
                    dGs = cGsM10 - cM10Base[i, 1]
                    if dGs > 0.0:
                        c44 += dGs
                    uIn3 = -cGdM10
                    uIn4 = -cGsM10
                _solveExactLarsh7x7BusNb(
                    c00, c01, c02, c03, c06, c11, c12, c13, c22, c23,
                    c33, c44, c47, c66, c77,
                    b0, b1, b2, b3, b4, b6, b7,
                    uOut0, uOut2, hasIn, uIn3, uIn4,
                    zAll[i], qoAll[i], qiAll[i],
                )
                sOo = c55 - (uOut0 * qoAll[i, 0] + uOut2 * qoAll[i, 2])
                rO = b5 - (uOut0 * zAll[i, 0] + uOut2 * zAll[i, 2])
                sBus[bo, bo] += sOo
                rBus[bo] += rO
                if hasIn:
                    sIi = cGgM10 - (uIn3 * qiAll[i, 3] + uIn4 * qiAll[i, 4])
                    rI = -(uIn3 * zAll[i, 3] + uIn4 * zAll[i, 4])
                    sIo = -(uIn3 * qoAll[i, 3] + uIn4 * qoAll[i, 4])
                    sBus[bi, bi] += sIi
                    rBus[bi] += rI
                    sBus[bi, bo] += sIo
                    sBus[bo, bi] += sIo
        else:
            if bo < 0:
                outIvdd[i] = _larshNeuronRhsCoreNb(
                    Y[i], vs, vBl[i], vWl[i], vBias[i], vdd, dvd,
                    nmosP, pmosP, cInvBatch[i], cVddBatch[i], vt, gLeakDram, dynamicDram,
                    outDy[i], cRingOdCoeff, cm, True,
                    cTriodeP, cTriodeN, cInvP, cInvN,
                    iExtBuf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                )
            else:
                sOo, rO, sIi, rI, sIo, iv = _larshNeuronBusSchur3CoreNb(
                    Y[i], vs, vBl[i], vWl[i], vBias[i], vdd, dvd,
                    nmosP, pmosP, cm, cVddBatch[i], vt, gLeakDram, dynamicDram,
                    cTriodeP, cTriodeN, bi >= 0,
                    cM10Base[i, 0], cM10Base[i, 1],
                    zAll[i], qoAll[i], qiAll[i], cInvP, cInvN,
                    iExtBuf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                )
                outIvdd[i] = iv
                sBus[bo, bo] += sOo
                rBus[bo] += rO
                if bi >= 0:
                    sBus[bi, bi] += sIi
                    rBus[bi] += rI
                    sBus[bi, bo] += sIo
                    sBus[bo, bi] += sIo

    _solveBxbNb(sBus, rBus, dvBus)

    for i in range(nNeurons):
        bo = neuronOutBus[i]
        if bo < 0:
            continue
        bi = neuronInBus[i]
        dvo = dvBus[bo]
        dvi = dvBus[bi] if bi >= 0 else 0.0

        outDy[i, 0] = zAll[i, 0] - qoAll[i, 0] * dvo - qiAll[i, 0] * dvi
        outDy[i, 1] = zAll[i, 1] - qoAll[i, 1] * dvo - qiAll[i, 1] * dvi
        outDy[i, 2] = zAll[i, 2] - qoAll[i, 2] * dvo - qiAll[i, 2] * dvi
        outDy[i, 3] = zAll[i, 3] - qoAll[i, 3] * dvo - qiAll[i, 3] * dvi
        outDy[i, 4] = zAll[i, 4] - qoAll[i, 4] * dvo - qiAll[i, 4] * dvi
        outDy[i, 5] = dvo
        outDy[i, 6] = zAll[i, 5] - qoAll[i, 5] * dvo - qiAll[i, 5] * dvi
        outDy[i, 7] = (zAll[i, 6] - qoAll[i, 6] * dvo - qiAll[i, 6] * dvi) if dynamicDram else 0.0

        if cRingOdCoeff != 0.0:
            vd = vddA[i]
            vddSafe = vd if vd > 0.20 else 0.20
            vddWt = (vd - 0.50) / 0.40
            if vddWt < 0.0:
                vddWt = 0.0
            elif vddWt > 1.5:
                vddWt = 1.5
            factor = 1.0 + cRingOdCoeff * (0.38 - Y[i, 3] / vddSafe) * vddWt
            if factor < 0.78:
                factor = 0.78
            elif factor > 1.25:
                factor = 1.25
            invOd = 1.0 / factor
            outDy[i, 0] *= invOd
            outDy[i, 1] *= invOd
            outDy[i, 2] *= invOd


@njit(cache=True)
def larshNeuronBusSchur3Nb(
    yRow: np.ndarray,
    vStim: float,
    vBl: float,
    vWl: float,
    vBias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cMat: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cTriodeP: float,
    cTriodeN: float,
    hasInBus: bool,
    cM10GdBase: float,
    cM10GsBase: float,
    outZ: np.ndarray,
    outQOut: np.ndarray,
    outQIn: np.ndarray,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
):
    """Backward-compatible wrapper for multi-bus Schur reduction."""
    z8 = np.zeros(8, dtype=np.float64)
    z5 = np.zeros(5, dtype=np.float64)
    return _larshNeuronBusSchur3CoreNb(
        yRow, vStim, vBl, vWl, vBias, vdd, 0.0,
        nmosP, pmosP, cMat, z8, vt, gLeakDram, dynamicDram,
        cTriodeP, cTriodeN, hasInBus, cM10GdBase, cM10GsBase,
        outZ, outQOut, outQIn, cInvP, cInvN,
        z8, False, z8, False, z5, False,
    )


# PyTorch vectorized RHS (CPU / GPU / autograd)

def _invWeightTorch(vgs, vth):
    import torch
    u = torch.clamp((vgs - vth) / 0.08, min=-30.0, max=30.0)
    return torch.sigmoid(u)


def _m10InvFracTorch(vgs):
    import torch
    u = torch.clamp((vgs - 0.40) / 0.095, min=-30.0, max=30.0)
    return torch.sigmoid(u)


def _m11GidlTorch(vCap, vWl, gidlP):
    import torch
    ig0 = gidlP[0]
    vCapS = gidlP[1]
    id0 = gidlP[2]
    vDgS = gidlP[3]
    vDgRef = gidlP[4]
    vcPos = torch.clamp(vCap, min=0.0)
    iGate = torch.where(
        vCap > 0.0,
        ig0 * torch.expm1(torch.clamp(vcPos / vCapS, min=0.0, max=20.0)),
        torch.zeros_like(vCap),
    )
    vDg = vCap - vWl
    iGidl = (
        id0
        * torch.exp(torch.clamp((vDg - vDgRef) / vDgS, min=-30.0, max=20.0))
        * (1.0 - torch.exp(-vcPos / 0.05))
    )
    return iGate + iGidl


def _evalCurrentsTorch(
    Y,
    vStim,
    vBl,
    vWl,
    vBias,
    vdd,
    nmosP,
    pmosP,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cVdd=None,
    dvddDt=None,
    iExt=None,
    mismatch=None,
    gidlP=None,
):
    import torch

    v1 = Y[:, idxV1]
    v2 = Y[:, idxV2]
    v3 = Y[:, idxV3]
    vVgnd = Y[:, idxVvgnd]
    vTail = Y[:, idxVtail]
    vOut = Y[:, idxVout]
    vSrc = Y[:, idxVsrc]
    vCap = Y[:, idxVcap]
    z = torch.zeros_like(vSrc)

    if mismatch is not None:
        dvthRn = mismatch[:, 0]
        dvthRp = mismatch[:, 1]
        dvthM10 = mismatch[:, 2]
        dvthM12 = mismatch[:, 3]
        dvthBuf = mismatch[:, 4]
        dvthM11 = mismatch[:, 5]
        sM10 = 1.0 + mismatch[:, 6]
        sM12 = 1.0 + mismatch[:, 7]
    else:
        dvthRn = dvthRp = dvthM10 = dvthM12 = dvthBuf = dvthM11 = 0.0
        sM10 = sM12 = 1.0

    iM0 = pmosIsdTorch(v1 + dvthRp, v2, vdd, pmosP, vt)
    iM3 = pmosIsdTorch(v2 + dvthRp, v3, vdd, pmosP, vt)
    iM4 = pmosIsdTorch(v3 + dvthRp, v1, vdd, pmosP, vt)

    iM1 = nmosIdsTorch(v1 - dvthRn, v2, vVgnd, nmosP, vt)
    iM2 = nmosIdsTorch(v2 - dvthRn, v3, vVgnd, nmosP, vt)
    iM5 = nmosIdsTorch(v3 - dvthRn, v1, vVgnd, nmosP, vt)

    iM6 = pmosIsdTorch(v3 + dvthBuf, vOut, vdd, pmosP, vt)
    iM7 = nmosIdsTorch(v1 - dvthBuf, vOut, vSrc, nmosP, vt)
    iM8 = nmosIdsTorch(vSrc - dvthBuf, vSrc, z, nmosP, vt)
    iM9 = nmosIdsTorch(vBias - dvthBuf, vSrc, z, nmosP, vt)

    iM10 = nmosIdsTorch(vStim - dvthM10, vVgnd, vTail, nmosP, vt) * sM10
    iM12 = nmosIdsTorch(vCap - dvthM12, vTail, z, nmosP, vt) * sM12

    if dynamicDram:
        iM11 = nmosIdsTorch(vWl - dvthM11, vBl, vCap, nmosP, vt)
        iCapNet = iM11 - gLeakDram * vCap
        if gidlP is not None:
            iCapNet = iCapNet - _m11GidlTorch(vCap, vWl, gidlP)
    else:
        iCapNet = z

    iNet = torch.stack(
        [
            iM4 - iM5,
            iM0 - iM1,
            iM3 - iM2,
            iM1 + iM2 + iM5 - iM10,
            iM10 - iM12,
            iM6 - iM7,
            iM7 - iM8 - iM9,
            iCapNet,
        ],
        dim=-1,
    )

    if dvddDt is not None and cVdd is not None:
        if cVdd.ndim == 1:
            iNet = iNet + dvddDt.unsqueeze(-1) * cVdd.unsqueeze(0)
        else:
            iNet = iNet + dvddDt.unsqueeze(-1) * cVdd

    if iExt is not None:
        iNet = iNet + iExt

    iVdd = iM0 + iM3 + iM4 + iM6
    return iNet, iVdd


def _buildDynamicCTorch(
    Y,
    vdd,
    cMat,
    vthP,
    vthN,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
):
    N = Y.shape[0]
    if cMat.ndim == 2:
        cDyn = cMat.unsqueeze(0).expand(N, 8, 8).clone()
    else:
        cDyn = cMat.clone()

    v1, v2, v3 = Y[:, 0], Y[:, 1], Y[:, 2]
    vVgnd, vOut, vSrc = Y[:, 3], Y[:, 5], Y[:, 6]
    invVdsat2 = 1.0 / (0.14 * 0.14)

    if cTriodeP > 0.0 or cInvP > 0.0:
        for gIdx, dIdx, vgV, vdV in (
            (idxV1, idxV2, v1, v2),
            (idxV2, idxV3, v2, v3),
            (idxV3, idxV1, v3, v1),
            (idxV3, idxVout, v3, vOut),
        ):
            fOn = _invWeightTorch(vdd - vgV, vthP)
            if cInvP > 0.0 and dIdx != idxVout:
                cDyn[:, gIdx, gIdx] = cDyn[:, gIdx, gIdx] + cInvP * fOn
            if cTriodeP > 0.0:
                dv = vdd - vdV
                dc = cTriodeP * fOn / (1.0 + dv * dv * invVdsat2)
                cDyn[:, gIdx, gIdx] = cDyn[:, gIdx, gIdx] + dc
                cDyn[:, dIdx, dIdx] = cDyn[:, dIdx, dIdx] + dc
                cDyn[:, gIdx, dIdx] = cDyn[:, gIdx, dIdx] - dc
                cDyn[:, dIdx, gIdx] = cDyn[:, dIdx, gIdx] - dc

    if cTriodeN > 0.0 or cInvN > 0.0:
        for gIdx, dIdx, sIdx, vgV, vdV, vsV in (
            (idxV1, idxV2, idxVvgnd, v1, v2, vVgnd),
            (idxV2, idxV3, idxVvgnd, v2, v3, vVgnd),
            (idxV3, idxV1, idxVvgnd, v3, v1, vVgnd),
            (idxV1, idxVout, idxVsrc, v1, vOut, vSrc),
        ):
            fOn = _invWeightTorch(vgV - vsV, vthN)
            if cInvN > 0.0 and dIdx != idxVout:
                di = cInvN * fOn
                cDyn[:, gIdx, gIdx] = cDyn[:, gIdx, gIdx] + di
                cDyn[:, sIdx, sIdx] = cDyn[:, sIdx, sIdx] + di
                cDyn[:, gIdx, sIdx] = cDyn[:, gIdx, sIdx] - di
                cDyn[:, sIdx, gIdx] = cDyn[:, sIdx, gIdx] - di
            if cTriodeN > 0.0:
                dv = vdV - vsV
                dc = cTriodeN * fOn / (1.0 + dv * dv * invVdsat2)
                cDyn[:, gIdx, gIdx] = cDyn[:, gIdx, gIdx] + dc
                cDyn[:, dIdx, dIdx] = cDyn[:, dIdx, dIdx] + dc
                cDyn[:, gIdx, dIdx] = cDyn[:, gIdx, dIdx] - dc
                cDyn[:, dIdx, gIdx] = cDyn[:, dIdx, gIdx] - dc

    return cDyn


def larshOdeRhsTorch(
    Y,
    vStim,
    vBl,
    vWl,
    vBias,
    vdd,
    nmosP,
    pmosP,
    cInv,
    cVdd,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool = True,
    cRingOdCoeff: float = 0.0,
    cMat=None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    dvddDt=None,
    iExt=None,
    mismatch=None,
    gidlP=None,
):
    """Differentiable PyTorch RHS for CPU or CUDA GPU execution (full 16nm FinFET parity)."""
    import torch

    iNet, iVdd = _evalCurrentsTorch(
        Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP, vt, gLeakDram,
        dynamicDram, cVdd, dvddDt, iExt, mismatch, gidlP,
    )

    if (cTriodeP > 0.0 or cTriodeN > 0.0 or cInvP > 0.0 or cInvN > 0.0) and cMat is not None:
        cDyn = _buildDynamicCTorch(
            Y, vdd, cMat, pmosP[1], nmosP[1],
            cTriodeP, cTriodeN, cInvP, cInvN,
        )
        dY = torch.linalg.solve(cDyn, iNet.unsqueeze(-1)).squeeze(-1)
    elif cInv.ndim == 2:
        dY = torch.matmul(iNet, cInv.T)
    else:
        dY = torch.einsum("nij,nj->ni", cInv, iNet)

    if not dynamicDram:
        mask = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=dY.dtype, device=dY.device)
        dY = dY * mask

    if cRingOdCoeff != 0.0:
        vddWt = torch.clamp((vdd - 0.50) / 0.40, min=0.0, max=1.5)
        odNorm = (0.38 - Y[:, idxVvgnd] / torch.clamp(vdd, min=0.20)) * vddWt
        odScale = 1.0 / torch.clamp(1.0 + cRingOdCoeff * odNorm, min=0.78, max=1.25)
        ones = torch.ones_like(odScale)
        odVec = torch.stack([odScale, odScale, odScale, ones, ones, ones, ones, ones], dim=-1)
        dY = dY * odVec

    return dY, iVdd


def larshOdeRhsTorchBus(
    Y,
    vStim,
    vBl,
    vWl,
    vBias,
    vdd,
    nmosP,
    pmosP,
    cInv,
    cVdd,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    nBuses: int,
    cRingOdCoeff: float = 0.0,
    cMat=None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus=None,
    neuronInBus=None,
    cM10Base=None,
    dvddDt=None,
    iExt=None,
    mismatch=None,
    gidlP=None,
    intIdxT=None,
):
    """
    GPU-vectorized PyTorch RHS with exact passive SPD multi-bus Schur KCL
    (mathematically identical to Numba ``_larshNeuronBusSchur3CoreNb``).
    Zero CPU-GPU syncs inside stepping loop.
    """
    import torch

    if nBuses <= 0 or neuronOutBus is None or cMat is None:
        return larshOdeRhsTorch(
            Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP,
            cInv, cVdd, vt, gLeakDram, dynamicDram,
            cRingOdCoeff, cMat, cTriodeP, cTriodeN, cInvP, cInvN,
            dvddDt, iExt, mismatch, gidlP,
        )

    dev = Y.device
    dt = Y.dtype
    iNet, iVdd = _evalCurrentsTorch(
        Y, vStim, vBl, vWl, vBias, vdd, nmosP, pmosP, vt, gLeakDram,
        dynamicDram, cVdd, dvddDt, iExt, mismatch, gidlP,
    )
    cDyn = _buildDynamicCTorch(
        Y, vdd, cMat, pmosP[1], nmosP[1],
        cTriodeP, cTriodeN, cInvP, cInvN,
    )

    if intIdxT is None:
        intIdxT = torch.tensor([0, 1, 2, 3, 4, 6, 7], dtype=torch.long, device=dev)

    # Solve all neurons cleanly: maskBus vs maskUnc
    maskBus = neuronOutBus >= 0
    dY = torch.empty_like(Y)

    # Uncoupled subset
    idxU = torch.nonzero(~maskBus, as_tuple=True)[0]
    if idxU.numel() > 0:
        dyU = torch.linalg.solve(cDyn[idxU], iNet[idxU].unsqueeze(-1)).squeeze(-1)
        if not dynamicDram:
            dyU[:, idxVcap] = 0.0
        dY[idxU] = dyU

    # Coupled bus subset
    idxB = torch.nonzero(maskBus, as_tuple=True)[0]
    if idxB.numel() > 0:
        cB = cDyn[idxB]
        iB = iNet[idxB]
        aB = cB[:, intIdxT, :][:, :, intIdxT].clone()   # (M, 7, 7)
        uOut = cB[:, intIdxT, 5]                          # (M, 7)
        iInt = iB[:, intIdxT]                             # (M, 7)
        i5 = iB[:, 5]
        c55 = cB[:, 5, 5]

        boB = neuronOutBus[idxB]
        biB = neuronInBus[idxB] if neuronInBus is not None else torch.full_like(boB, -1)
        hasIn = biB >= 0

        uIn = torch.zeros_like(uOut)
        cGgM10 = torch.zeros(idxB.numel(), dtype=dt, device=dev)

        sel = torch.nonzero(hasIn, as_tuple=True)[0]
        if sel.numel() > 0:
            gSel = idxB[sel]
            fM10 = _m10InvFracTorch(vStim[gSel] - Y[gSel, idxVtail])
            cGdM10 = 14.0e-18 + 32.0e-18 * fM10
            cGsM10 = 15.3e-18 + 33.5e-18 * fM10
            cGgM10[sel] = cGdM10 + cGsM10 + 3.0e-18
            if cM10Base is not None:
                aB[sel, 3, 3] = aB[sel, 3, 3] + torch.clamp(cGdM10 - cM10Base[gSel, 0], min=0.0)
                aB[sel, 4, 4] = aB[sel, 4, 4] + torch.clamp(cGsM10 - cM10Base[gSel, 1], min=0.0)
            uIn[sel, 3] = -cGdM10
            uIn[sel, 4] = -cGsM10

        rhs3 = torch.stack([iInt, uOut, uIn], dim=-1)      # (M, 7, 3)
        sol3 = torch.linalg.solve(aB, rhs3)
        zB = sol3[:, :, 0]
        qoB = sol3[:, :, 1]
        qiB = sol3[:, :, 2]

        sOo = c55 - (uOut[:, 0] * qoB[:, 0] + uOut[:, 2] * qoB[:, 2])
        rO = i5 - (uOut[:, 0] * zB[:, 0] + uOut[:, 2] * zB[:, 2])

        sFlat = torch.zeros(nBuses * nBuses, dtype=dt, device=dev)
        rBus = torch.zeros(nBuses, dtype=dt, device=dev)
        sFlat.index_add_(0, boB * nBuses + boB, sOo)
        rBus.index_add_(0, boB, rO)

        if sel.numel() > 0:
            biS = biB[sel]
            boS = boB[sel]
            u3 = uIn[sel, 3]
            u4 = uIn[sel, 4]
            sIi = cGgM10[sel] - (u3 * qiB[sel, 3] + u4 * qiB[sel, 4])
            rI = -(u3 * zB[sel, 3] + u4 * zB[sel, 4])
            sIo = -(u3 * qoB[sel, 3] + u4 * qoB[sel, 4])
            sFlat.index_add_(0, biS * nBuses + biS, sIi)
            rBus.index_add_(0, biS, rI)
            sFlat.index_add_(0, biS * nBuses + boS, sIo)
            sFlat.index_add_(0, boS * nBuses + biS, sIo)

        sBus = sFlat.view(nBuses, nBuses)
        dvBus = torch.linalg.solve(sBus, rBus)

        dvo = dvBus[boB]
        dvi = torch.where(hasIn, dvBus[torch.clamp(biB, min=0)], torch.zeros_like(dvo))
        dxInt = zB - qoB * dvo.unsqueeze(-1) - qiB * dvi.unsqueeze(-1)
        if not dynamicDram:
            dxInt[:, 6] = 0.0

        dyB = torch.empty((idxB.numel(), 8), dtype=dt, device=dev)
        dyB[:, 0] = dxInt[:, 0]
        dyB[:, 1] = dxInt[:, 1]
        dyB[:, 2] = dxInt[:, 2]
        dyB[:, 3] = dxInt[:, 3]
        dyB[:, 4] = dxInt[:, 4]
        dyB[:, 5] = dvo
        dyB[:, 6] = dxInt[:, 5]
        dyB[:, 7] = dxInt[:, 6]
        dY[idxB] = dyB

    if cRingOdCoeff != 0.0:
        vddWt = torch.clamp((vdd - 0.50) / 0.40, min=0.0, max=1.5)
        odNorm = (0.38 - Y[:, idxVvgnd] / torch.clamp(vdd, min=0.20)) * vddWt
        odScale = 1.0 / torch.clamp(1.0 + cRingOdCoeff * odNorm, min=0.78, max=1.25)
        ones = torch.ones_like(odScale)
        odVec = torch.stack([odScale, odScale, odScale, ones, ones, ones, ones, ones], dim=-1)
        dY = dY * odVec

    return dY, iVdd
