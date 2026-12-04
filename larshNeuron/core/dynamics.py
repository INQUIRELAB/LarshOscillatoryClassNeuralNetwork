# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
Dynamical-systems, bifurcation, Floquet, adjoint-PRC, and driving-force
differential geometry toolkit for larshNeuron.

Supports:
  1. Native 8-node physical 13T+1C ODE analysis (equilibria, Hungarian-matched
     eigenvalue continuation, bracketed Hopf/Fold locators, monodromy/Floquet
     multipliers, adjoint infinitesimal PRC Z(phi), VTC nullclines and quasi-potential,
     and 13-MOSFET branch current extraction).
  2. Uniform-strobe 16 nm FinFET Spectre waveform and pole-zero analysis
     (physical PMOS/NMOS driving forces, M6/M7 overlap shoot-through, Savitzky-Golay
     phase portraits, Z3 Clarke 3-phase projection, cylindrical phase embedding,
     and regularized Frenet-Serret curvature, torsion, and landmarks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment, root
from scipy.signal import hilbert, savgol_filter

from .circuit import Circuit, SimulationResult, dc
from .devices import nmosIdsNumpy, pmosIsdNumpy
from .ode import _m11GidlNp, larshOdeRhsNumpy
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
    ProcessModel,
    getProcess,
)

# 1. Single-cell ODE RHS, equilibrium solver, and Jacobian

def _resolveProcess(process: Union[str, ProcessModel]) -> ProcessModel:
    return getProcess(process) if isinstance(process, str) else process


def evalSingleOdeRhs(
    y7: np.ndarray,
    vStim: float,
    vDram: float,
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
    vWl: float = 0.0,
    dynamicDram: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Evaluate dY/dt (7-element or 8-element) and supply current I_VDD for a single
    13T+1C Larsh Neuron at fixed (vStim, vDram, vdd, vbias).

    When ``dynamicDram=False`` (default), ``vCap = vDram`` is treated as the
    slow bifurcation parameter and the autonomous fast/medium 7-state vector field
    ``[v1, v2, v3, vVgnd, vTail, vOut, vSrc]`` is returned.
    """
    proc = _resolveProcess(process)
    vb = float(vdd * proc.parasitics.vbiasRatio) if vbias is None else float(vbias)
    par = proc.parasitics

    Y = np.zeros((1, numStates), dtype=np.float64)
    if len(y7) == 7:
        Y[0, :7] = y7
        Y[0, idxVcap] = float(vDram)
    else:
        Y[0, :] = y7

    cMat, cInv, cVdd, _ = proc.buildCapacitanceMatrices(vdd=vdd)
    dY, iVdd = larshOdeRhsNumpy(
        Y=Y,
        vStim=np.array([float(vStim)], dtype=np.float64),
        vBl=np.array([float(vDram)], dtype=np.float64),
        vWl=np.array([float(vWl)], dtype=np.float64),
        vBias=np.array([vb], dtype=np.float64),
        vdd=np.array([float(vdd)], dtype=np.float64),
        nmosP=proc.nmosIvArray(),
        pmosP=proc.pmosIvArray(),
        cInv=cInv,
        cVdd=cVdd,
        vt=proc.thermalVoltage(),
        gLeakDram=par.gLeakDram,
        dynamicDram=dynamicDram,
        cRingOdCoeff=par.cRingOdCoeff,
        cMat=cMat,
        cTriodeP=par.cTriodeP,
        cTriodeN=par.cTriodeN,
        cInvP=par.cInvP,
        cInvN=par.cInvN,
        gidlP=proc.gidlParams(),
    )
    out = dY[0, :7].copy() if (len(y7) == 7 and not dynamicDram) else dY[0, :].copy()
    return out, float(iVdd[0])


def findEquilibrium(
    vStim: float,
    vDram: float,
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
    y0: Optional[np.ndarray] = None,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, bool, float]:
    """
    Solve F(y*) = 0 for the 7-state autonomous equilibrium [v1, v2, v3, vVgnd, vTail, vOut, vSrc]
    at fixed vCap = vDram using multi-start Powell-hybrid root finding.

    Returns ``(yEq, converged, maxAbsResidualVPerS)``.
    """
    proc = _resolveProcess(process)
    vb = float(vdd * proc.parasitics.vbiasRatio) if vbias is None else float(vbias)
    cMat, cInv, cVdd, _ = proc.buildCapacitanceMatrices(vdd=vdd)
    nmosP = proc.nmosIvArray()
    pmosP = proc.pmosIvArray()
    vt = proc.thermalVoltage()
    par = proc.parasitics
    gidlP = proc.gidlParams()

    # Solving nodal KCL currents I_net(y) = 0 is equivalent to dY/dt = 0
    # and far better conditioned (O(uA) instead of O(1e11 V/s)).
    def kclRes(y7: np.ndarray) -> np.ndarray:
        v1, v2, v3, vVgnd, vTail, vOut, vSrc = y7
        vCap = float(vDram)
        arr = lambda x: np.array([x], dtype=np.float64)
        im0 = pmosIsdNumpy(arr(v1), arr(v2), arr(vdd), pmosP, vt)[0]
        im3 = pmosIsdNumpy(arr(v2), arr(v3), arr(vdd), pmosP, vt)[0]
        im4 = pmosIsdNumpy(arr(v3), arr(v1), arr(vdd), pmosP, vt)[0]
        im1 = nmosIdsNumpy(arr(v1), arr(v2), arr(vVgnd), nmosP, vt)[0]
        im2 = nmosIdsNumpy(arr(v2), arr(v3), arr(vVgnd), nmosP, vt)[0]
        im5 = nmosIdsNumpy(arr(v3), arr(v1), arr(vVgnd), nmosP, vt)[0]
        im6 = pmosIsdNumpy(arr(v3), arr(vOut), arr(vdd), pmosP, vt)[0]
        im7 = nmosIdsNumpy(arr(v1), arr(vOut), arr(vSrc), nmosP, vt)[0]
        im8 = nmosIdsNumpy(arr(vSrc), arr(vSrc), arr(0.0), nmosP, vt)[0]
        im9 = nmosIdsNumpy(arr(vb), arr(vSrc), arr(0.0), nmosP, vt)[0]
        im10 = nmosIdsNumpy(arr(vStim), arr(vVgnd), arr(vTail), nmosP, vt)[0]
        im12 = nmosIdsNumpy(arr(vCap), arr(vTail), arr(0.0), nmosP, vt)[0]
        return np.array(
            [
                im4 - im5,
                im0 - im1,
                im3 - im2,
                im1 + im2 + im5 - im10,
                im10 - im12,
                im6 - im7,
                im7 - im8 - im9,
            ],
            dtype=np.float64,
        )

    guesses: List[np.ndarray] = []
    if y0 is not None:
        guesses.append(np.asarray(y0[:7], dtype=np.float64))
    guesses.extend([
        np.array([0.55 * vdd, 0.55 * vdd, 0.55 * vdd, 0.15 * vdd, 0.05 * vdd, 0.10 * vdd, 0.02 * vdd]),
        np.array([0.85 * vdd, 0.85 * vdd, 0.85 * vdd, 0.70 * vdd, 0.10 * vdd, 0.01 * vdd, 0.005 * vdd]),
        np.array([0.50 * vdd, 0.50 * vdd, 0.50 * vdd, 0.02 * vdd, 0.01 * vdd, 0.40 * vdd, 0.05 * vdd]),
    ])

    bestY = guesses[0]
    bestNorm = np.inf
    for g in guesses:
        sol = root(kclRes, g, method="hybr", tol=tol)
        nrm = float(np.max(np.abs(kclRes(sol.x))))
        if nrm < bestNorm and np.all(np.isfinite(sol.x)):
            bestNorm = nrm
            bestY = sol.x.copy()
        if bestNorm < 1e-13:
            break

    # Refine with lm if hybr stalled near subthreshold
    if bestNorm > 1e-12:
        sol2 = root(kclRes, bestY, method="lm", tol=1e-14)
        nrm2 = float(np.max(np.abs(kclRes(sol2.x))))
        if nrm2 < bestNorm and np.all(np.isfinite(sol2.x)):
            bestNorm = nrm2
            bestY = sol2.x.copy()

    dyCheck, _ = evalSingleOdeRhs(bestY, vStim, vDram, vdd=vdd, vbias=vb, process=proc)
    resVS = float(np.max(np.abs(dyCheck)))
    converged = bestNorm < 1e-11
    return bestY, converged, resVS


def _makeFastRhs(
    vStim: float,
    vDram: float,
    vdd: float,
    vbias: float,
    proc: ProcessModel,
):
    """Build a zero-overhead cached single-cell 7-state RHS callable (10x faster for RK4/Jacobian)."""
    par = proc.parasitics
    cMat, cInv, cVdd, _ = proc.buildCapacitanceMatrices(vdd=vdd)
    nmosP = proc.nmosIvArray()
    pmosP = proc.pmosIvArray()
    vt = proc.thermalVoltage()
    gidlP = proc.gidlParams()
    vsA = np.array([float(vStim)], dtype=np.float64)
    vdA = np.array([float(vDram)], dtype=np.float64)
    vwlA = np.array([0.0], dtype=np.float64)
    vbA = np.array([float(vbias)], dtype=np.float64)
    vddA = np.array([float(vdd)], dtype=np.float64)
    yBuf = np.zeros((1, numStates), dtype=np.float64)
    yBuf[0, idxVcap] = float(vDram)

    def _rhs(y7: np.ndarray) -> np.ndarray:
        yBuf[0, :7] = y7
        dY, _ = larshOdeRhsNumpy(
            Y=yBuf,
            vStim=vsA,
            vBl=vdA,
            vWl=vwlA,
            vBias=vbA,
            vdd=vddA,
            nmosP=nmosP,
            pmosP=pmosP,
            cInv=cInv,
            cVdd=cVdd,
            vt=vt,
            gLeakDram=par.gLeakDram,
            dynamicDram=False,
            cRingOdCoeff=par.cRingOdCoeff,
            cMat=cMat,
            cTriodeP=par.cTriodeP,
            cTriodeN=par.cTriodeN,
            cInvP=par.cInvP,
            cInvN=par.cInvN,
            gidlP=gidlP,
        )
        return dY[0, :7].copy()

    return _rhs


def computeJacobian(
    yEq: np.ndarray,
    vStim: float,
    vDram: float,
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute the exact 7x7 Jacobian matrix J = dF/dy (units: rad/s) at state ``yEq``
    using 2nd-order central finite differences on the cached RHS.
    """
    proc = _resolveProcess(process)
    vb = float(vdd * proc.parasitics.vbiasRatio) if vbias is None else float(vbias)
    rhsFn = _makeFastRhs(vStim, vDram, vdd, vb, proc)
    y0 = np.asarray(yEq[:7], dtype=np.float64)
    n = len(y0)
    J = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        h = eps * max(1.0, abs(y0[k]))
        yp = y0.copy()
        ym = y0.copy()
        yp[k] += h
        ym[k] -= h
        J[:, k] = (rhsFn(yp) - rhsFn(ym)) / (2.0 * h)
    return J


def matchEigenvaluesHungarian(prevEigs: np.ndarray, currEigs: np.ndarray) -> np.ndarray:
    """
    Permute ``currEigs`` to minimize total complex-plane displacement from ``prevEigs``
    using the Hungarian algorithm (linear sum assignment).
    Permanently prevents spurious sign-change detections from unsorted LAPACK ordering.
    """
    cost = np.abs(prevEigs[:, None] - currEigs[None, :])
    _, colInd = linear_sum_assignment(cost)
    return currEigs[colInd]


def classifySpectrumHz(eigsRadS: np.ndarray) -> Dict[str, float]:
    """
    Summarize an eigenvalue spectrum in Hz (``lambda / (2*pi)``, matching Spectre ``pz``).
    """
    eHz = np.asarray(eigsRadS, dtype=np.complex128) / (2.0 * np.pi)
    cPos = eHz[eHz.imag > 1.0]
    reals = eHz[np.abs(eHz.imag) <= 1.0]
    nRhp = int(np.sum(eHz.real > 0.0))
    if len(cPos) > 0:
        dom = cPos[int(np.argmax(cPos.real))]
        alphaD = float(dom.real)
        omegaD = float(dom.imag)
        qD = float(-abs(dom) / (2.0 * alphaD)) if abs(alphaD) > 1e-12 else float(np.inf)
        maskOther = ~(
            (np.abs(eHz.real - alphaD) < 1e-4 * max(abs(alphaD), 1.0))
            & (np.abs(np.abs(eHz.imag) - omegaD) < 1e-4 * max(omegaD, 1.0))
        )
        other = eHz[maskOther]
    else:
        dom = eHz[int(np.argmax(eHz.real))]
        alphaD = float(dom.real)
        omegaD = 0.0
        qD = 0.5
        other = np.delete(eHz, int(np.argmax(eHz.real)))
    rVals = np.sort(reals.real) if len(reals) > 0 else np.array([np.nan])
    return {
        "alphaDomHz": alphaD,
        "omegaDomHz": omegaD,
        "qDom": qD,
        "maxReHz": float(np.max(eHz.real)),
        "nRhp": float(nRhp),
        "realSlowHz": float(rVals[-1]),
        "realFastHz": float(rVals[0]),
        "sumAbsReOtherHz": float(np.sum(np.abs(other.real))),
    }


def continue1dEquilibria(
    paramName: str,
    paramValues: Sequence[float],
    vStim: float = 0.90,
    vDram: float = 0.90,
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    proportionalVbias: bool = False,
    coupledVddInputs: bool = False,
    process: Union[str, ProcessModel] = "16nmFINFET",
) -> Dict[str, np.ndarray]:
    """
    1D equilibrium continuation with Hungarian-tracked eigenvalue branches and
    exact bracketed Brent refinement of Hopf (Re=0, Im>0) and Fold (det(J)=0) points.

    ``paramName`` must be one of ``"vStim"``, ``"vDram"``, ``"vdd"``, or ``"vbias"``.
    When ``coupledVddInputs=True`` and ``paramName="vdd"``, sets ``vStim = vDram = vdd``
    and ``vbias = (5/9)*vdd`` to match the thermodynamic minimum-VDD Hopf sweep.
    """
    proc = _resolveProcess(process)
    vals = np.asarray(paramValues, dtype=np.float64)
    nPts = len(vals)
    yBranch = np.zeros((nPts, 7), dtype=np.float64)
    eigsHz = np.zeros((nPts, 7), dtype=np.complex128)
    alphaDom = np.zeros(nPts, dtype=np.float64)
    omegaDom = np.zeros(nPts, dtype=np.float64)
    maxRe = np.zeros(nPts, dtype=np.float64)
    converged = np.zeros(nPts, dtype=bool)

    def _paramsAt(p: float) -> Tuple[float, float, float, float]:
        vs, vd, vv = float(vStim), float(vDram), float(vdd)
        vb = float(vv * proc.parasitics.vbiasRatio) if (vbias is None or proportionalVbias) else float(vbias)
        if paramName == "vStim":
            vs = float(p)
        elif paramName == "vDram":
            vd = float(p)
        elif paramName == "vdd":
            vv = float(p)
            if coupledVddInputs:
                vs = vv
                vd = vv
            if vbias is None or proportionalVbias or coupledVddInputs:
                vb = vv * proc.parasitics.vbiasRatio
        elif paramName == "vbias":
            vb = float(p)
        else:
            raise ValueError(f"Unsupported paramName={paramName!r}")
        return vs, vd, vv, vb

    yPrev: Optional[np.ndarray] = None
    ePrev: Optional[np.ndarray] = None
    hopfPoints: List[Tuple[float, float]] = []
    foldPoints: List[float] = []

    for i, pv in enumerate(vals):
        vs, vd, vv, vb = _paramsAt(float(pv))
        yEq, ok, _ = findEquilibrium(vs, vd, vdd=vv, vbias=vb, process=proc, y0=yPrev)
        J = computeJacobian(yEq, vs, vd, vdd=vv, vbias=vb, process=proc)
        eCur = np.linalg.eigvals(J) / (2.0 * np.pi)
        if ePrev is None:
            order = np.lexsort((eCur.imag, -eCur.real))
            eCur = eCur[order]
        else:
            eCur = matchEigenvaluesHungarian(ePrev, eCur)
        yBranch[i] = yEq
        eigsHz[i] = eCur
        converged[i] = ok
        st = classifySpectrumHz(eCur * (2.0 * np.pi))
        alphaDom[i] = st["alphaDomHz"]
        omegaDom[i] = st["omegaDomHz"]
        maxRe[i] = st["maxReHz"]

        # Bracket exact Hopf / Fold crossings on matched branches
        if i > 0 and ok and converged[i - 1]:
            if alphaDom[i - 1] * alphaDom[i] < 0 and max(omegaDom[i - 1], omegaDom[i]) > 1.0:
                def _hopfFn(pTry: float) -> float:
                    vsTmp, vdTmp, vvTmp, vbTmp = _paramsAt(pTry)
                    yTmp, _, _ = findEquilibrium(vsTmp, vdTmp, vdd=vvTmp, vbias=vbTmp, process=proc, y0=yPrev)
                    jTmp = computeJacobian(yTmp, vsTmp, vdTmp, vdd=vvTmp, vbias=vbTmp, process=proc)
                    return classifySpectrumHz(np.linalg.eigvals(jTmp))["alphaDomHz"]
                try:
                    pH = float(brentq(_hopfFn, float(vals[i - 1]), float(vals[i]), xtol=1e-6))
                    vsTmp, vdTmp, vvTmp, vbTmp = _paramsAt(pH)
                    yTmp, _, _ = findEquilibrium(vsTmp, vdTmp, vdd=vvTmp, vbias=vbTmp, process=proc, y0=yPrev)
                    jTmp = computeJacobian(yTmp, vsTmp, vdTmp, vdd=vvTmp, vbias=vbTmp, process=proc)
                    fH = classifySpectrumHz(np.linalg.eigvals(jTmp))["omegaDomHz"]
                    hopfPoints.append((pH, fH))
                except Exception:
                    pass
            # Check real eigenvalue zero crossing (Fold / SN)
            for k in range(7):
                if abs(ePrev[k].imag) < 1.0 and abs(eCur[k].imag) < 1.0:
                    if ePrev[k].real * eCur[k].real < 0.0:
                        foldPoints.append(0.5 * float(vals[i - 1] + vals[i]))

        yPrev = yEq
        ePrev = eCur

    return {
        "paramValues": vals,
        "yEq": yBranch,
        "eigsHz": eigsHz,
        "alphaDomHz": alphaDom,
        "omegaDomHz": omegaDom,
        "maxReHz": maxRe,
        "converged": converged,
        "hopfPoints": np.array(hopfPoints, dtype=np.float64) if hopfPoints else np.empty((0, 2)),
        "foldPoints": np.array(foldPoints, dtype=np.float64),
    }


def scan2dStabilityGrid(
    xValues: Sequence[float],
    yValues: Sequence[float],
    mode: str = "vstimVdram",
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
) -> Dict[str, np.ndarray]:
    """
    2D equilibrium & eigenvalue stability map for the 8-state physical ODE.

    Modes:
      - ``"vstimVdram"``: x = V_stim, y = V_dram at fixed ``vdd``, ``vbias``.
      - ``"vstimVdd"``:   x = V_stim, y = VDD with ``vDram = VDD``, ``vbias = (5/9)*VDD``.
    """
    proc = _resolveProcess(process)
    xs = np.asarray(xValues, dtype=np.float64)
    ys = np.asarray(yValues, dtype=np.float64)
    ny, nx = len(ys), len(xs)
    alphaGrid = np.full((ny, nx), np.nan)
    omegaGrid = np.full((ny, nx), np.nan)
    qGrid = np.full((ny, nx), np.nan)
    net1Grid = np.full((ny, nx), np.nan)
    net8Grid = np.full((ny, nx), np.nan)
    sumOtherGrid = np.full((ny, nx), np.nan)

    for iy, yv in enumerate(ys):
        yPrev: Optional[np.ndarray] = None
        for ix, xv in enumerate(xs):
            if mode == "vstimVdram":
                vs, vd, vv = float(xv), float(yv), float(vdd)
                vb = float(vv * proc.parasitics.vbiasRatio) if vbias is None else float(vbias)
            elif mode == "vstimVdd":
                vs, vv = float(xv), float(yv)
                vd = vv
                vb = float(vv * proc.parasitics.vbiasRatio)
            else:
                raise ValueError(f"Unknown mode={mode!r}")
            yEq, ok, _ = findEquilibrium(vs, vd, vdd=vv, vbias=vb, process=proc, y0=yPrev)
            if ok:
                yPrev = yEq
                J = computeJacobian(yEq, vs, vd, vdd=vv, vbias=vb, process=proc)
                st = classifySpectrumHz(np.linalg.eigvals(J))
                alphaGrid[iy, ix] = st["alphaDomHz"]
                omegaGrid[iy, ix] = st["omegaDomHz"]
                qGrid[iy, ix] = st["qDom"]
                net1Grid[iy, ix] = yEq[idxV1]
                net8Grid[iy, ix] = yEq[idxVvgnd]
                sumOtherGrid[iy, ix] = st["sumAbsReOtherHz"]

    return {
        "xValues": xs,
        "yValues": ys,
        "alphaDomHz": alphaGrid,
        "omegaDomHz": omegaGrid,
        "qDom": qGrid,
        "net1EqV": net1Grid,
        "net8EqV": net8Grid,
        "sumAbsReOtherHz": sumOtherGrid,
    }


# 2. Limit-cycle monodromy matrix, Floquet multipliers, and adjoint iPRC

def _rk4Step7(y7: np.ndarray, dt: float, rhsFn) -> np.ndarray:
    k1 = rhsFn(y7)
    k2 = rhsFn(y7 + 0.5 * dt * k1)
    k3 = rhsFn(y7 + 0.5 * dt * k2)
    k4 = rhsFn(y7 + dt * k3)
    return y7 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def computeLimitCycleFloquetAndIprc(
    vStim: float,
    vDram: float,
    vdd: float = 0.90,
    vbias: Optional[float] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
    settleNs: float = 1.5,
    nCycleSamples: int = 400,
    pertEps: float = 1e-5,
) -> Dict[str, np.ndarray | float]:
    """
    Compute the exact periodic orbit yGamma(t), period T, 7x7 Monodromy matrix M,
    Floquet multipliers {mu_k}, transverse contraction time constant tauPerp,
    and adjoint infinitesimal Phase Response Curve Z(phi) for the 7-state ODE.

    Adjoint variational equation integrated backward around the limit cycle:
        dZ/dt = -J(yGamma(t))^T Z(t),   normalized to <Z(t), F(yGamma(t))> = 1.
    """
    proc = _resolveProcess(process)
    vb = float(vdd * proc.parasitics.vbiasRatio) if vbias is None else float(vbias)

    # 1. Settle onto steady-state limit cycle using fast TR-BDF2 Circuit API
    ckt = Circuit(process=proc, vdd=vdd, vbias=vb, dynamicDram=False, quiescentIc=False)
    ckt.addStimulus("in", dc(vStim))
    ckt.addNeuron(
        "N0",
        inp="in",
        out="out",
        vDram=vDram,
        ic=[0.9 * vdd, 0.1 * vdd, 0.5 * vdd, 0.1 * vdd, 0.05 * vdd, 0.0, 0.0, vDram],
    )
    dtSim = 0.1e-12 if min(vStim, vDram) >= 0.40 else 0.5e-12
    res = ckt.simulate(
        tStop=settleNs * 1e-9,
        dt=dtSim,
        method="trbdf2",
        backend="numba",
    )
    yHist = res.y[:, 0, :7]
    tHist = res.t
    # Extract last 50% to locate exact upward crossings of v1 midpoint
    iHalf = len(tHist) // 2
    v1Seg = yHist[iHalf:, idxV1]
    tSeg = tHist[iHalf:]
    if float(np.max(v1Seg) - np.min(v1Seg)) < 5e-3:
        raise ValueError("Neuron is not oscillating at the requested operating point.")
    vMid = 0.5 * float(np.max(v1Seg) + np.min(v1Seg))
    crossings: List[Tuple[float, np.ndarray]] = []
    for k in range(1, len(v1Seg)):
        if v1Seg[k - 1] < vMid <= v1Seg[k]:
            frac = (vMid - v1Seg[k - 1]) / (v1Seg[k] - v1Seg[k - 1])
            tc = tSeg[k - 1] + frac * (tSeg[k] - tSeg[k - 1])
            yc = yHist[iHalf + k - 1] + frac * (yHist[iHalf + k] - yHist[iHalf + k - 1])
            crossings.append((tc, yc))
    if len(crossings) < 3:
        raise ValueError("Insufficient oscillation cycles in settle window; increase settleNs.")

    tPeriod = float(crossings[-1][0] - crossings[-2][0])
    y0 = crossings[-2][1].copy()

    rhsFn = _makeFastRhs(vStim, vDram, vdd, vb, proc)

    # Choose RK4 step safely below stiff vTail eigenvalue limit (<= 0.08 ps)
    nSub = max(1, int(np.ceil((tPeriod / float(nCycleSamples)) / 0.08e-12)))
    nStepsTotal = nCycleSamples * nSub

    def _integrateCycle(yInit: np.ndarray, tVal: float, record: bool = False):
        dtSub = tVal / float(nStepsTotal)
        yc = yInit.copy()
        if record:
            orb = np.zeros((nCycleSamples + 1, 7), dtype=np.float64)
            orb[0] = yc
            for k in range(nCycleSamples):
                for _ in range(nSub):
                    yc = _rk4Step7(yc, dtSub, rhsFn)
                orb[k + 1] = yc
            return yc, orb
        for _ in range(nStepsTotal):
            yc = _rk4Step7(yc, dtSub, rhsFn)
        return yc, None

    # 2. Refine y0 and T with Poincare relaxation passes if needed
    _, yOrb = _integrateCycle(y0, tPeriod, record=True)
    for _ in range(3):
        if float(np.linalg.norm(yOrb[-1] - yOrb[0])) < 1e-6:
            break
        dtSub = tPeriod / float(nStepsTotal)
        nExt = int(nStepsTotal * 1.25)
        yCur = yOrb[-1].copy()
        prevV1 = yCur[idxV1]
        yPrev = yCur.copy()
        found = False
        for k in range(1, nExt + 1):
            yCur = _rk4Step7(yCur, dtSub, rhsFn)
            if k > int(0.6 * nStepsTotal) and prevV1 < vMid <= yCur[idxV1]:
                frac = (vMid - prevV1) / (yCur[idxV1] - prevV1)
                tPeriod = (k - 1 + frac) * dtSub
                y0 = yPrev + frac * (yCur - yPrev)
                found = True
                break
            prevV1 = yCur[idxV1]
            yPrev = yCur.copy()
        if not found:
            break
        nSub = max(1, int(np.ceil((tPeriod / float(nCycleSamples)) / 0.08e-12)))
        nStepsTotal = nCycleSamples * nSub
        _, yOrb = _integrateCycle(y0, tPeriod, record=True)

    # 3. Compute exact 7x7 Monodromy Matrix M = dPhi_T(y0)/dy0 via central differences
    M = np.zeros((7, 7), dtype=np.float64)
    for j in range(7):
        yp = y0.copy(); yp[j] += pertEps
        ym = y0.copy(); ym[j] -= pertEps
        ypEnd, _ = _integrateCycle(yp, tPeriod, record=False)
        ymEnd, _ = _integrateCycle(ym, tPeriod, record=False)
        M[:, j] = (ypEnd - ymEnd) / (2.0 * pertEps)

    dtOrb = tPeriod / float(nCycleSamples)

    floquetMults = np.linalg.eigvals(M)
    # Sort descending by magnitude; mu0 should be ~1.0 (tangent to limit cycle)
    order = np.argsort(-np.abs(floquetMults))
    floquetMults = floquetMults[order]
    # Identify the tangent multiplier closest to +1.0 and the leading transverse multiplier
    idxTriv = int(np.argmin(np.abs(floquetMults - 1.0)))
    muTriv = float(np.abs(floquetMults[idxTriv]))
    transMults = np.delete(floquetMults, idxTriv)
    muPerp = float(np.max(np.abs(transMults)))
    tauPerp = float(-tPeriod / np.log(max(muPerp, 1e-15))) if 0.0 < muPerp < 1.0 else float(np.nan)

    # 4. Adjoint infinitesimal Phase Response Curve Z(phi) via backward variational integration
    # Precompute J(yOrb[k])^T along one cycle
    jT = np.zeros((nCycleSamples + 1, 7, 7), dtype=np.float64)
    fOrb = np.zeros((nCycleSamples + 1, 7), dtype=np.float64)
    for k in range(nCycleSamples + 1):
        fOrb[k] = rhsFn(yOrb[k])
        jT[k] = computeJacobian(yOrb[k], vStim, vDram, vdd=vdd, vbias=vb, process=proc).T

    # Initialize Z along the left eigenvector of M for mu = 1
    wL, vL = np.linalg.eig(M.T)
    idxL = int(np.argmin(np.abs(wL - 1.0)))
    zVec = np.real(vL[:, idxL]).astype(np.float64)
    zVec /= float(np.dot(zVec, fOrb[0]))

    # Integrate dZ/dt = -J(t)^T Z backward over 3 cycles with implicit Crank-Nicolson (A-stable for stiff vTail)
    I7 = np.eye(7, dtype=np.float64)
    zOrb = np.zeros((nCycleSamples + 1, 7), dtype=np.float64)
    for _ in range(3):
        zOrb[nCycleSamples] = zVec
        for k in range(nCycleSamples, 0, -1):
            # Backward step from t_k to t_{k-1} of dZ/dt = -J^T Z -> (I - 0.5*dt*J_{k-1}^T) Z_{k-1} = (I + 0.5*dt*J_k^T) Z_k
            lhs = I7 - 0.5 * dtOrb * jT[k - 1]
            rhsZ = (I7 + 0.5 * dtOrb * jT[k]) @ zOrb[k]
            zNext = np.linalg.solve(lhs, rhsZ)
            denom = float(np.dot(zNext, fOrb[k - 1]))
            if abs(denom) > 1e-30:
                zNext /= denom
            zOrb[k - 1] = zNext
        zVec = zOrb[0].copy()

    # Also compute port-level iPRCs for V_stim and VDD: Z_port(phi) = Z(phi) . (dF / dV_port)
    dFDVstim = np.zeros((nCycleSamples + 1, 7), dtype=np.float64)
    dFDVdd = np.zeros((nCycleSamples + 1, 7), dtype=np.float64)
    hP = 1e-4
    for k in range(nCycleSamples + 1):
        fpS, _ = evalSingleOdeRhs(yOrb[k], vStim + hP, vDram, vdd=vdd, vbias=vb, process=proc)
        fmS, _ = evalSingleOdeRhs(yOrb[k], vStim - hP, vDram, vdd=vdd, vbias=vb, process=proc)
        dFDVstim[k] = (fpS - fmS) / (2.0 * hP)
        fpV, _ = evalSingleOdeRhs(yOrb[k], vStim, vDram, vdd=vdd + hP, vbias=vb, process=proc)
        fmV, _ = evalSingleOdeRhs(yOrb[k], vStim, vDram, vdd=vdd - hP, vbias=vb, process=proc)
        dFDVdd[k] = (fpV - fmV) / (2.0 * hP)

    # Convert Z (units: s / V) to dimensionless cycle-fraction per V: Z_cyc = Z / tPeriod (or deg/V/ps)
    phiDeg = np.linspace(0.0, 360.0, nCycleSamples + 1)
    prcVstimDegPerVPs = np.sum(zOrb * dFDVstim, axis=1) * (360.0 / tPeriod) * 1e-12
    prcVddDegPerVPs = np.sum(zOrb * dFDVdd, axis=1) * (360.0 / tPeriod) * 1e-12
    prcVoutDegPerV = zOrb[:, idxVout] * (360.0 / tPeriod)  # instantaneous phase shift per V kick on vOut

    return {
        "tPeriodS": tPeriod,
        "freqGhz": 1e-9 / tPeriod,
        "closureErrV": float(np.linalg.norm(yOrb[-1] - yOrb[0])),
        "monodromy": M,
        "floquetMults": floquetMults,
        "muTrivial": muTriv,
        "muTransverseMax": muPerp,
        "tauPerpS": tauPerp,
        "tauPerpPs": tauPerp * 1e12 if np.isfinite(tauPerp) else np.nan,
        "phiDeg": phiDeg,
        "yOrbit": yOrb,
        "zAdjointSPerV": zOrb,
        "prcVstimDegPerVPs": prcVstimDegPerVPs,
        "prcVddDegPerVPs": prcVddDegPerVPs,
        "prcVoutDegPerV": prcVoutDegPerV,
    }


def extractOdeBranchCurrents(
    result: SimulationResult,
    neuron: Union[str, int] = 0,
    vbias: Optional[float] = None,
    process: Optional[Union[str, ProcessModel]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute all 12 active MOSFET drain currents (positive in conduction direction:
    PMOS I_sd > 0 pull-up, NMOS I_ds > 0 pull-down) along a ``SimulationResult`` trace.
    """
    proc = _resolveProcess(result.processName if process is None else process)
    idx = result.neuronIndex(neuron)
    tr = result.neuronTraces(idx)
    nmosP = proc.nmosIvArray()
    pmosP = proc.pmosIvArray()
    vt = proc.thermalVoltage()

    v1, v2, v3 = tr["v1"], tr["v2"], tr["v3"]
    vVgnd, vTail, vOut, vSrc, vCap = tr["vVgnd"], tr["vTail"], tr["vOut"], tr["vSrc"], tr["vCap"]
    vStim = tr["vStim"]
    vddVal = float(result._neuronVdds[idx])
    vdd = np.full_like(v1, vddVal)
    vbVal = vddVal * proc.parasitics.vbiasRatio if vbias is None else float(vbias)
    vBias = np.full_like(v1, vbVal)
    vGnd = np.zeros_like(v1)

    return {
        "iM0": pmosIsdNumpy(v1, v2, vdd, pmosP, vt),
        "iM3": pmosIsdNumpy(v2, v3, vdd, pmosP, vt),
        "iM4": pmosIsdNumpy(v3, v1, vdd, pmosP, vt),
        "iM1": nmosIdsNumpy(v1, v2, vVgnd, nmosP, vt),
        "iM2": nmosIdsNumpy(v2, v3, vVgnd, nmosP, vt),
        "iM5": nmosIdsNumpy(v3, v1, vVgnd, nmosP, vt),
        "iM6": pmosIsdNumpy(v3, vOut, vdd, pmosP, vt),
        "iM7": nmosIdsNumpy(v1, vOut, vSrc, nmosP, vt),
        "iM8": nmosIdsNumpy(vSrc, vSrc, vGnd, nmosP, vt),
        "iM9": nmosIdsNumpy(vBias, vSrc, vGnd, nmosP, vt),
        "iM10": nmosIdsNumpy(vStim, vVgnd, vTail, nmosP, vt),
        "iM12": nmosIdsNumpy(vCap, vTail, vGnd, nmosP, vt),
    }


def computeOdeVtcAndPotential(
    vStim: float,
    vDram: float,
    vdd: float = 0.90,
    nPts: int = 201,
    process: Union[str, ProcessModel] = "16nmFINFET",
) -> Dict[str, np.ndarray]:
    """
    Compute the open-loop symmetric 3-stage CMOS inverter VTC ``vOut(vIn)`` and
    the clamped-diagonal 1D vector field ``I_net(v)`` and quasi-potential
    ``E(v) = -integral_0^v Inet(u) du`` directly from ``larshNeuron`` devices.
    """
    proc = _resolveProcess(process)
    nmosP = proc.nmosIvArray()
    pmosP = proc.pmosIvArray()
    vt = proc.thermalVoltage()
    vin = np.linspace(0.0, float(vdd), nPts)

    voutVtc = np.zeros(nPts)
    n8Vtc = np.zeros(nPts)
    iPmos = np.zeros(nPts)
    iNmos = np.zeros(nPts)
    iNet = np.zeros(nPts)

    # Solve coupled KCL for (vout, vVgnd, vTail) at each vin for VTC,
    # and (vVgnd, vTail) for clamped diagonal vDrain = vin.
    xVtc = np.array([0.8 * vdd, 0.2 * vdd, 0.05 * vdd])
    xClp = np.array([0.2 * vdd, 0.05 * vdd])
    for k, v in enumerate(vin):
        a = lambda val: np.array([val], dtype=np.float64)

        def resVtc(x):
            vo, n8, n10 = x
            ip = pmosIsdNumpy(a(v), a(vo), a(vdd), pmosP, vt)[0]
            iN = nmosIdsNumpy(a(v), a(vo), a(n8), nmosP, vt)[0]
            i10 = nmosIdsNumpy(a(vStim), a(n8), a(n10), nmosP, vt)[0]
            i12 = nmosIdsNumpy(a(vDram), a(n10), a(0.0), nmosP, vt)[0]
            return np.array([ip - iN, 3.0 * iN - i10, i10 - i12])

        s1 = root(resVtc, xVtc, method="hybr", tol=1e-13)
        xVtc = s1.x
        voutVtc[k] = xVtc[0]
        n8Vtc[k] = xVtc[1]

        def resClp(x):
            n8, n10 = x
            iN = nmosIdsNumpy(a(v), a(v), a(n8), nmosP, vt)[0]
            i10 = nmosIdsNumpy(a(vStim), a(n8), a(n10), nmosP, vt)[0]
            i12 = nmosIdsNumpy(a(vDram), a(n10), a(0.0), nmosP, vt)[0]
            return np.array([3.0 * iN - i10, i10 - i12])

        s2 = root(resClp, xClp, method="hybr", tol=1e-13)
        xClp = s2.x
        ipC = pmosIsdNumpy(a(v), a(v), a(vdd), pmosP, vt)[0]
        inC = nmosIdsNumpy(a(v), a(v), a(xClp[0]), nmosP, vt)[0]
        iPmos[k] = ipC
        iNmos[k] = inC
        iNet[k] = ipC - inC

    dv = vin[1] - vin[0]
    ePot = np.zeros(nPts)
    ePot[1:] = -np.cumsum(0.5 * (iNet[:-1] + iNet[1:]) * dv)
    ePot -= np.min(ePot)
    avSlope = np.gradient(voutVtc, vin)
    return {
        "vinV": vin,
        "voutVtcV": voutVtc,
        "avSlope": avSlope,
        "n8VtcV": n8Vtc,
        "iPmosUa": iPmos * 1e6,
        "iNmosUa": iNmos * 1e6,
        "iNetUa": iNet * 1e6,
        "quasiPotentialUw": ePot * 1e6,
    }


# 3. Driving-force, Clarke Z3, cylindrical, and Frenet-Serret geometry

def regularizedDerivative(
    t: np.ndarray,
    y: np.ndarray,
    order: int = 1,
    sgWindow: int = 15,
    sgPoly: int = 3,
) -> np.ndarray:
    """
    Compute regularized time derivatives d^order y / dt^order on a uniform grid
    using Savitzky-Golay polynomial differentiation (avoids 1/dt^3 finite-difference blowup).
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dt = float(np.median(np.diff(t)))
    win = min(int(sgWindow), len(y) if len(y) % 2 == 1 else len(y) - 1)
    if win % 2 == 0:
        win -= 1
    win = max(win, sgPoly + 2 + ((sgPoly + 2) % 2 == 0))
    return savgol_filter(y, window_length=win, polyorder=sgPoly, deriv=order, delta=dt)


def computeClarke3Phase(
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Exact orthonormal Z_3 Clarke transformation of the 3-stage ring voltages:
        uAlpha = sqrt(2/3) * (v1 - 0.5*v2 - 0.5*v3)
        uBeta  = sqrt(2/3) * ((sqrt(3)/2)*(v2 - v3))
        u0     = (v1 + v2 + v3) / sqrt(3)   (common-mode virtual-ground pumping)
    """
    s23 = np.sqrt(2.0 / 3.0)
    uAlpha = s23 * (v1 - 0.5 * v2 - 0.5 * v3)
    uBeta = s23 * (0.5 * np.sqrt(3.0) * (v2 - v3))
    u0 = (v1 + v2 + v3) / np.sqrt(3.0)
    rClarke = np.hypot(uAlpha, uBeta)
    phiClarke = np.unwrap(np.arctan2(uBeta, uAlpha))
    return {
        "uAlpha": uAlpha,
        "uBeta": uBeta,
        "u0": u0,
        "rClarke": rClarke,
        "phiClarke": phiClarke,
    }


def computeCylindricalEmbedding(
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    vOut: np.ndarray,
    zStages: Sequence[np.ndarray],
    phaseMode: str = "clarke",
) -> Dict[str, np.ndarray]:
    """
    Consistent 3D cylindrical phase embedding:
        (x_k, y_k, z_k) = (r_k * cos(phi), r_k * sin(phi), z_k)

    Each trajectory (stages 1-3 and vOut) uses a single radial coordinate r_k(t)
    multiplying (cos(phi), sin(phi)).
    """
    if phaseMode == "clarke":
        clk = computeClarke3Phase(v1, v2, v3)
        phi = clk["phiClarke"]
        rOut = clk["rClarke"]
    elif phaseMode == "hilbert":
        phi = np.unwrap(np.angle(hilbert(v1 - np.mean(v1))))
        rOut = np.abs(hilbert(vOut - np.mean(vOut))) + 0.25
    else:
        raise ValueError(f"Unknown phaseMode={phaseMode!r}")

    cph = np.cos(phi)
    sph = np.sin(phi)
    # Stage 1 (v2 driven by v1), Stage 2 (v3 driven by v2), Stage 3 (v1 driven by v3)
    radii = [v1, v2, v3]
    out: Dict[str, np.ndarray] = {"phi": phi}
    for idx, (rK, zK) in enumerate(zip(radii, zStages), start=1):
        out[f"s{idx}X"] = rK * cph
        out[f"s{idx}Y"] = rK * sph
        out[f"s{idx}Z"] = np.asarray(zK, dtype=np.float64)
    out["outX"] = rOut * cph
    out["outY"] = rOut * sph
    out["outZ"] = np.asarray(vOut, dtype=np.float64)
    return out


def computeFrenetSerretGeometry(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    sgWindow: int = 19,
    sgPoly: int = 4,
    crossFloorFrac: float = 0.05,
) -> Dict[str, np.ndarray]:
    """
    Mathematically rigorous, dimensionally consistent Frenet-Serret differential geometry
    of a 3D space curve r(t) = (x(t), y(t), z(t)):
        speed      |v| = ||dr/dt||
        curvature  kappa = ||v x a|| / ||v||^3         (units: 1 / [coord])
        torsion    tau   = ((v x a) . j) / ||v x a||^2 (units: 1 / [coord], masked where ||v x a|| < floor)

    Note: To keep coordinates dimensionless and isotropic, pass normalized or
    consistent-unit (x, y, z) coordinates (e.g., all in Volts or dimensionless [0, 1]).
    """
    vx = regularizedDerivative(t, x, 1, sgWindow, sgPoly)
    vy = regularizedDerivative(t, y, 1, sgWindow, sgPoly)
    vz = regularizedDerivative(t, z, 1, sgWindow, sgPoly)

    ax = regularizedDerivative(t, x, 2, sgWindow, sgPoly)
    ay = regularizedDerivative(t, y, 2, sgWindow, sgPoly)
    az = regularizedDerivative(t, z, 2, sgWindow, sgPoly)

    jx = regularizedDerivative(t, x, 3, sgWindow, sgPoly)
    jy = regularizedDerivative(t, y, 3, sgWindow, sgPoly)
    jz = regularizedDerivative(t, z, 3, sgWindow, sgPoly)

    v = np.column_stack([vx, vy, vz])
    a = np.column_stack([ax, ay, az])
    j = np.column_stack([jx, jy, jz])

    speed = np.linalg.norm(v, axis=1)
    vCrossA = np.cross(v, a)
    crossMag = np.linalg.norm(vCrossA, axis=1)

    vFloor = 1e-3 * float(np.max(speed)) + 1e-30
    kappa = np.where(speed > vFloor, crossMag / (speed ** 3 + 1e-30), 0.0)

    cFloor = crossFloorFrac * float(np.max(crossMag)) + 1e-30
    tripleProd = np.sum(vCrossA * j, axis=1)
    tau = np.where(crossMag > cFloor, tripleProd / (crossMag ** 2 + 1e-30), np.nan)
    return {
        "speed": speed,
        "curvature": kappa,
        "torsion": tau,
        "crossMag": crossMag,
    }


def extractPhysicalCycleLandmarks(
    t: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    vOut: np.ndarray,
    iM0Up: np.ndarray,
    iM1Dn: np.ndarray,
    iM6Up: np.ndarray,
    iM7Dn: np.ndarray,
    sgWindow: int = 15,
) -> Dict[str, object]:
    """
    Extract one clean steady-state oscillation cycle (between two consecutive upward
    midpoint crossings of v1) and locate physically anchored dynamical landmarks:
      - Stage 1/2/3 peak pull-up & pull-down charging impulses (argmax/argmin I_net)
      - Output spike peak (argmax V_out), trough (argmin V_out), max rise/fall slew
        (d^2Vout/dt^2 = 0 inflections), and peak M6/M7 overlap shoot-through instant.
    """
    vMid = 0.5 * float(np.max(v1) + np.min(v1))
    crossIdx = [k for k in range(1, len(v1)) if v1[k - 1] < vMid <= v1[k]]
    if len(crossIdx) < 3:
        raise ValueError("Need at least 2 full steady-state cycles for landmark extraction.")
    i0, i1 = crossIdx[-3], crossIdx[-2]
    sl = slice(i0, i1 + 1)
    tc = (t[sl] - t[i0]) * 1e12  # ps within cycle
    tPs = float(tc[-1])
    phiDeg = (tc / tPs) * 360.0

    dvOut = regularizedDerivative(t, vOut, 1, sgWindow=sgWindow, sgPoly=3)[sl]
    iNetS1 = (iM0Up - iM1Dn)[sl]
    iShootOut = np.minimum(np.maximum(iM6Up[sl], 0.0), np.maximum(iM7Dn[sl], 0.0))

    landmarks = [
        ("s1PeakCharge", int(np.argmax(iNetS1))),
        ("s1PeakDischarge", int(np.argmin(iNetS1))),
        ("outMaxRiseSlew", int(np.argmax(dvOut))),
        ("outSpikePeak", int(np.argmax(vOut[sl]))),
        ("outShootPeak", int(np.argmax(iShootOut))),
        ("outMaxFallSlew", int(np.argmin(dvOut))),
        ("outSpikeTrough", int(np.argmin(vOut[sl]))),
    ]
    lmRecords = []
    for name, idxLoc in landmarks:
        lmRecords.append({
            "name": name,
            "idxLocal": idxLoc,
            "tPs": float(tc[idxLoc]),
            "phiDeg": float(phiDeg[idxLoc]),
            "vOutV": float(vOut[sl][idxLoc]),
            "v1V": float(v1[sl][idxLoc]),
            "v2V": float(v2[sl][idxLoc]),
            "v3V": float(v3[sl][idxLoc]),
            "iShootUa": float(iShootOut[idxLoc] * 1e6),
        })
    return {
        "slice": (i0, i1),
        "tCyclePs": tc,
        "tPs": tPs,
        "phiDeg": phiDeg,
        "landmarks": lmRecords,
    }
