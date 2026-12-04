# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
High-performance fused ODE integrators for larshNeuron.

Supports:
  - L-stable implicit TR-BDF2 and fixed-step RK4 across three backends:
    ``numba`` (fused CPU / multi-core ``prange`` independent and coupled-replica),
    ``numpy`` (vectorized reference), and ``torch`` (CPU / GPU vectorized).
  - Physical multi-neuron circuit coupling fused directly inside the integrator:
      * Exact passive SPD multi-bus Schur-complement KCL
      * Weighted synaptic fan-in
      * Series R / AC-coupled (R, C) branches between arbitrary neuron nets and sources
      * Passive RC summing nodes with exact charge-variable pure-C coupling
      * Time-varying VDD(t) + cVdd * dVDD/dt displacement injection and Vbias(t)
      * Per-neuron Pelgrom device mismatch and 16 nm FinFET M11 GIDL + M12 gate leakage
"""

from __future__ import annotations

import numpy as np

from .devices import hasNumba, hasTorch, njit
from .ode import (
    _isLarshSparseCmatNb,
    _larshBatchBusSchur3Nb,
    _larshBatchRhsNb,
    _larshNeuronBusSchur3CoreNb,
    _larshNeuronRhsCachedNb,
    _larshNeuronRhsCoreNb,
    _larshNeuronSparseFdJacNb,
    _solveBxbNb,
    larshOdeRhsNumpyBus,
    larshOdeRhsTorchBus,
)
from .processes import idxVcap, idxVout, numStates

if hasNumba:
    from numba import prange
else:  # pragma: no cover
    prange = range


# Passive network (AC couplers and RC summing nodes) helpers

@njit(cache=True, error_model="numpy")
def _evalPassivesNb(
    Y: np.ndarray,
    vC: np.ndarray,
    uRc: np.ndarray,
    acExt: np.ndarray,
    rcVref: np.ndarray,
    rcExt: np.ndarray,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    neuronRcIn: np.ndarray,
    hasAc: bool,
    hasRc: bool,
    iExtBuf: np.ndarray,
    vStimBuf: np.ndarray,
    vRcBuf: np.ndarray,
    dvCOut: np.ndarray,
    duRcOut: np.ndarray,
) -> None:
    """Evaluate all passive AC couplers and RC summing nodes (exact KCL + charge variable)."""
    nNeurons = Y.shape[0]
    if hasAc or hasRc:
        for i in range(nNeurons):
            for s in range(numStates):
                iExtBuf[i, s] = 0.0

    # 1. AC / Resistive couplers
    if hasAc:
        mAc = acG.shape[0]
        for k in range(mAc):
            an = acAN[k]
            aS = acAS[k]
            bn = acBN[k]
            bS = acBS[k]
            va = Y[an, aS] if an >= 0 else acExt[aS]
            vb = Y[bn, bS] if bn >= 0 else acExt[bS]
            ik = acG[k] * (va - vb - vC[k])
            if an >= 0:
                iExtBuf[an, aS] -= ik
            if bn >= 0:
                iExtBuf[bn, bS] += ik
            dvCOut[k] = ik * acInvC[k]

    # 2. Passive RC summing nodes (pure-C charge variable + resistive edges)
    if hasRc:
        mRc = rcCTot.shape[0]
        eRc = rcEDst.shape[0]
        for m in range(mRc):
            vRcBuf[m] = uRc[m]
        # Reconstruct vRc in topological order (edges sorted by dstRc in _compile)
        for e in range(eRc):
            cr = rcECRatio[e]
            if cr != 0.0:
                dst = rcEDst[e]
                kd = rcEKind[e]
                sn = rcESrcN[e]
                if kd == 0:
                    vSrc = Y[sn, rcESrcS[e]]
                elif kd == 1:
                    vSrc = vRcBuf[sn]
                else:
                    vSrc = rcExt[sn]
                vRcBuf[dst] += cr * vSrc

        # Accumulate resistive currents into duRcOut (temporarily holds iRc)
        for m in range(mRc):
            duRcOut[m] = rcGRef[m] * (rcVref[m] - vRcBuf[m])
        for e in range(eRc):
            ge = rcEG[e]
            if ge > 0.0:
                dst = rcEDst[e]
                kd = rcEKind[e]
                sn = rcESrcN[e]
                if kd == 0:
                    ss = rcESrcS[e]
                    vSrc = Y[sn, ss]
                    ie = ge * (vSrc - vRcBuf[dst])
                    duRcOut[dst] += ie
                    iExtBuf[sn, ss] -= ie
                elif kd == 1:
                    vSrc = vRcBuf[sn]
                    ie = ge * (vSrc - vRcBuf[dst])
                    duRcOut[dst] += ie
                    duRcOut[sn] -= ie
                else:
                    vSrc = rcExt[sn]
                    ie = ge * (vSrc - vRcBuf[dst])
                    duRcOut[dst] += ie
        for m in range(mRc):
            duRcOut[m] /= rcCTot[m]

        # Deliver RC node voltages onto connected neuron stimulus gates
        for i in range(nNeurons):
            rm = neuronRcIn[i]
            if rm >= 0:
                vStimBuf[i] += vRcBuf[rm]


def _evalPassivesNumpy(
    Y: np.ndarray,
    vC: np.ndarray,
    uRc: np.ndarray,
    acExt: np.ndarray,
    rcVref: np.ndarray,
    rcExt: np.ndarray,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    neuronRcIn: np.ndarray,
):
    nNeurons = Y.shape[0]
    hasAc = acG.shape[0] > 0
    hasRc = rcCTot.shape[0] > 0
    iExt = np.zeros_like(Y) if (hasAc or hasRc) else None
    dvC = np.zeros_like(vC)
    duRc = np.zeros_like(uRc)
    vRc = np.zeros_like(uRc)
    vStimAdd = np.zeros(nNeurons, dtype=np.float64)

    if hasAc:
        for k in range(acG.shape[0]):
            an, aS = int(acAN[k]), int(acAS[k])
            bn, bS = int(acBN[k]), int(acBS[k])
            va = Y[an, aS] if an >= 0 else acExt[aS]
            vb = Y[bn, bS] if bn >= 0 else acExt[bS]
            ik = acG[k] * (va - vb - vC[k])
            if an >= 0:
                iExt[an, aS] -= ik
            if bn >= 0:
                iExt[bn, bS] += ik
            dvC[k] = ik * acInvC[k]

    if hasRc:
        vRc[:] = uRc
        for e in range(rcEDst.shape[0]):
            cr = rcECRatio[e]
            if cr != 0.0:
                dst = int(rcEDst[e])
                kd = int(rcEKind[e])
                sn = int(rcESrcN[e])
                if kd == 0:
                    vSrc = Y[sn, int(rcESrcS[e])]
                elif kd == 1:
                    vSrc = vRc[sn]
                else:
                    vSrc = rcExt[sn]
                vRc[dst] += cr * vSrc

        iRc = rcGRef * (rcVref - vRc)
        for e in range(rcEDst.shape[0]):
            ge = rcEG[e]
            if ge > 0.0:
                dst = int(rcEDst[e])
                kd = int(rcEKind[e])
                sn = int(rcESrcN[e])
                if kd == 0:
                    ss = int(rcESrcS[e])
                    ie = ge * (Y[sn, ss] - vRc[dst])
                    iRc[dst] += ie
                    iExt[sn, ss] -= ie
                elif kd == 1:
                    ie = ge * (vRc[sn] - vRc[dst])
                    iRc[dst] += ie
                    iRc[sn] -= ie
                else:
                    ie = ge * (rcExt[sn] - vRc[dst])
                    iRc[dst] += ie
        duRc = iRc / rcCTot

        maskR = neuronRcIn >= 0
        if np.any(maskR):
            vStimAdd[maskR] = vRc[neuronRcIn[maskR]]

    return iExt, vStimAdd, vRc, dvC, duRc


def _evalPassivesTorch(
    Y,
    vC,
    uRc,
    acExt,
    rcVref,
    rcExt,
    acAN,
    acAS,
    acBN,
    acBS,
    acG,
    acInvC,
    rcCTot,
    rcGRef,
    rcEDst,
    rcEKind,
    rcESrcN,
    rcESrcS,
    rcEG,
    rcECRatio,
    neuronRcIn,
    acANPy,
    acASPy,
    acBNPy,
    acBSPy,
    rcEDstPy,
    rcEKindPy,
    rcESrcNPy,
    rcESrcSPy,
    rcEHasCPy,
    rcEHasGPy,
):
    import torch

    hasAc = acG.numel() > 0
    hasRc = rcCTot.numel() > 0
    iExt = torch.zeros_like(Y) if (hasAc or hasRc) else None
    dvC = torch.zeros_like(vC)
    duRc = torch.zeros_like(uRc)
    vRc = torch.zeros_like(uRc)
    vStimAdd = torch.zeros(Y.shape[0], dtype=Y.dtype, device=Y.device)

    if hasAc:
        # Vectorized AC coupler gather/scatter (zero CPU-GPU syncs)
        maskAn = acAN >= 0
        maskBn = acBN >= 0
        va = torch.where(
            maskAn,
            Y[torch.clamp(acAN, min=0), torch.where(maskAn, acAS, torch.zeros_like(acAS))],
            acExt[torch.where(maskAn, torch.zeros_like(acAS), acAS)] if acExt.numel() > 0 else torch.zeros_like(vC),
        )
        vb = torch.where(
            maskBn,
            Y[torch.clamp(acBN, min=0), torch.where(maskBn, acBS, torch.zeros_like(acBS))],
            acExt[torch.where(maskBn, torch.zeros_like(acBS), acBS)] if acExt.numel() > 0 else torch.zeros_like(vC),
        )
        ik = acG * (va - vb - vC)
        dvC = ik * acInvC
        iFlat = iExt.view(-1)
        idxA = torch.nonzero(maskAn, as_tuple=True)[0]
        if idxA.numel() > 0:
            iFlat.index_add_(0, acAN[idxA] * 8 + acAS[idxA], -ik[idxA])
        idxB = torch.nonzero(maskBn, as_tuple=True)[0]
        if idxB.numel() > 0:
            iFlat.index_add_(0, acBN[idxB] * 8 + acBS[idxB], ik[idxB])

    if hasRc:
        vRc = uRc.clone()
        # Topological pure-C reconstruction
        for e in rcEHasCPy:
            dst = rcEDstPy[e]
            kd = rcEKindPy[e]
            sn = rcESrcNPy[e]
            if kd == 0:
                vSrc = Y[sn, rcESrcSPy[e]]
            elif kd == 1:
                vSrc = vRc[sn]
            else:
                vSrc = rcExt[sn]
            vRc[dst] = vRc[dst] + rcECRatio[e] * vSrc

        iRc = rcGRef * (rcVref - vRc)
        for e in rcEHasGPy:
            dst = rcEDstPy[e]
            kd = rcEKindPy[e]
            sn = rcESrcNPy[e]
            ge = rcEG[e]
            if kd == 0:
                ss = rcESrcSPy[e]
                ie = ge * (Y[sn, ss] - vRc[dst])
                iRc[dst] = iRc[dst] + ie
                iExt[sn, ss] = iExt[sn, ss] - ie
            elif kd == 1:
                ie = ge * (vRc[sn] - vRc[dst])
                iRc[dst] = iRc[dst] + ie
                iRc[sn] = iRc[sn] - ie
            else:
                ie = ge * (rcExt[sn] - vRc[dst])
                iRc[dst] = iRc[dst] + ie
        duRc = iRc / rcCTot

        maskR = neuronRcIn >= 0
        if torch.any(maskR):
            vStimAdd = torch.where(maskR, vRc[torch.clamp(neuronRcIn, min=0)], vStimAdd)

    return iExt, vStimAdd, vRc, dvC, duRc


# Numba fused network RHS and RK4 solvers

@njit(cache=True)
def _evalNetworkRhsNb(
    Y: np.ndarray,
    vC: np.ndarray,
    uRc: np.ndarray,
    extStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vdd: np.ndarray,
    dvddDt: np.ndarray,
    acExt: np.ndarray,
    rcVref: np.ndarray,
    rcExt: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    hasSyn: bool,
    hasBus: bool,
    outDy: np.ndarray,
    outIvdd: np.ndarray,
    vStimBuf: np.ndarray,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    neuronRcIn: np.ndarray,
    hasAc: bool,
    hasRc: bool,
    iExtBuf: np.ndarray,
    vRcBuf: np.ndarray,
    dvCOut: np.ndarray,
    duRcOut: np.ndarray,
) -> None:
    nNeurons = Y.shape[0]

    # 1. Compute effective stimulus per neuron
    for i in range(nNeurons):
        vStimBuf[i] = extStim[i]

    if hasSyn:
        nEdges = synSrc.shape[0]
        for e in range(nEdges):
            vStimBuf[synDst[e]] += synW[e] * Y[synSrc[e], idxVout]

    # 1b. Evaluate passive AC couplers & RC summing nodes
    hasIExt = hasAc or hasRc
    if hasIExt:
        _evalPassivesNb(
            Y, vC, uRc, acExt, rcVref, rcExt,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vStimBuf, vRcBuf, dvCOut, duRcOut,
        )

    # 2. Evaluate per-neuron KCL RHS via exact passive SPD multi-bus Schur complement
    if not hasBus:
        for i in range(nNeurons):
            vs = vStimBuf[i]
            if vs < 0.0:
                vs = 0.0
            outIvdd[i] = _larshNeuronRhsCoreNb(
                Y[i], vs, vBl[i], vWl[i], vBias[i], vdd[i], dvddDt[i],
                nmosP, pmosP, cInvBatch[i], cVddBatch[i], vt, gLeakDram, dynamicDram,
                outDy[i], cRingOdCoeff, cMatBatch[i], True,
                cTriodeP, cTriodeN, cInvP, cInvN,
                iExtBuf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
            )
    else:
        nBuses = busOffsets.shape[0] - 1
        sBus = np.zeros((nBuses, nBuses), dtype=np.float64)
        rBus = np.zeros(nBuses, dtype=np.float64)
        dvBus = np.zeros(nBuses, dtype=np.float64)

        zAll = np.empty((nNeurons, 7), dtype=np.float64)
        qoAll = np.empty((nNeurons, 7), dtype=np.float64)
        qiAll = np.empty((nNeurons, 7), dtype=np.float64)

        for i in range(nNeurons):
            vs = vStimBuf[i]
            if vs < 0.0:
                vs = 0.0
            bo = neuronOutBus[i]
            bi = neuronInBus[i]
            if bo < 0:
                outIvdd[i] = _larshNeuronRhsCoreNb(
                    Y[i], vs, vBl[i], vWl[i], vBias[i], vdd[i], dvddDt[i],
                    nmosP, pmosP, cInvBatch[i], cVddBatch[i], vt, gLeakDram, dynamicDram,
                    outDy[i], cRingOdCoeff, cMatBatch[i], True,
                    cTriodeP, cTriodeN, cInvP, cInvN,
                    iExtBuf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                )
            else:
                sOo, rO, sIi, rI, sIo, iv = _larshNeuronBusSchur3CoreNb(
                    Y[i], vs, vBl[i], vWl[i], vBias[i], vdd[i], dvddDt[i],
                    nmosP, pmosP, cMatBatch[i], cVddBatch[i], vt, gLeakDram, dynamicDram,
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
                vd = vdd[i]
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


@njit(cache=True, error_model="numpy", inline="never")
def _evalNetworkRhsFastNb(
    Y: np.ndarray,
    vC: np.ndarray,
    uRc: np.ndarray,
    extStim: np.ndarray,
    vBl: np.ndarray,
    vWl: np.ndarray,
    vBias: np.ndarray,
    vdd: np.ndarray,
    dvddDt: np.ndarray,
    acExt: np.ndarray,
    rcVref: np.ndarray,
    rcExt: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    hasSyn: bool,
    hasBus: bool,
    isSparseCmat: bool,
    outDy: np.ndarray,
    outIvdd: np.ndarray,
    vStimBuf: np.ndarray,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    neuronRcIn: np.ndarray,
    hasAc: bool,
    hasRc: bool,
    iExtBuf: np.ndarray,
    vRcBuf: np.ndarray,
    dvCOut: np.ndarray,
    duRcOut: np.ndarray,
    # Pre-allocated SIMD & bus scratch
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
    saveCache: bool,
    mCurCache: np.ndarray,
    fSigCache: np.ndarray,
) -> None:
    """Zero-allocation SIMD-batched network RHS used by fused RK4 and TR-BDF2 solvers."""
    nNeurons = Y.shape[0]
    for i in range(nNeurons):
        vStimBuf[i] = extStim[i]

    if hasSyn:
        nEdges = synSrc.shape[0]
        for e in range(nEdges):
            vStimBuf[synDst[e]] += synW[e] * Y[synSrc[e], idxVout]

    hasIExt = hasAc or hasRc
    if hasIExt:
        _evalPassivesNb(
            Y, vC, uRc, acExt, rcVref, rcExt,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vStimBuf, vRcBuf, dvCOut, duRcOut,
        )

    if not hasBus:
        for i in range(nNeurons):
            vs = vStimBuf[i]
            if vs < 0.0:
                vs = 0.0
            mcI = mCurCache[i] if saveCache else mCurCache[0]
            fsI = fSigCache[i] if saveCache else fSigCache[0]
            outIvdd[i] = _larshNeuronRhsCachedNb(
                Y[i], vs, vBl[i], vWl[i], vBias[i], vdd[i], dvddDt[i],
                nmosP, pmosP, cInvBatch[i], cMatBatch[i], cVddBatch[i],
                isSparseCmat, vt, gLeakDram, dynamicDram, outDy[i],
                cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                iExtBuf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                saveCache, mcI, fsI,
            )
    else:
        nBuses = busOffsets.shape[0] - 1
        _larshBatchBusSchur3Nb(
            Y, vStimBuf, vBl, vWl, vBias, vdd, dvddDt,
            nmosP, pmosP, cInvBatch, cMatBatch, cVddBatch, isSparseCmat,
            vt, gLeakDram, dynamicDram, cRingOdCoeff,
            cTriodeP, cTriodeN, cInvP, cInvN,
            neuronOutBus, neuronInBus, cM10Base, nBuses,
            iExtBuf, hasIExt, mismatch, hasMm, gidlP, hasGidl,
            outDy, outIvdd,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
        )


@njit(cache=True, error_model="numpy")
def solveRk4Numba(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    acVc0: np.ndarray,
    acExtT: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcVrefT: np.ndarray,
    rcU0: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    rcExtT: np.ndarray,
    neuronRcIn: np.ndarray,
):
    """Fused fixed-step RK4 integrator in Numba with SIMD-batched full physics parity."""
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1

    hasSyn = synSrc.shape[0] > 0
    nBuses = busOffsets.shape[0] - 1
    hasBus = nBuses > 0
    mAc = acG.shape[0]
    mRc = rcCTot.shape[0]
    hasAc = mAc > 0
    hasRc = mRc > 0
    nAcExt = acExtT.shape[1]
    nRcExt = rcExtT.shape[1]

    isSparseCmat = True
    for i in range(nNeurons):
        if not _isLarshSparseCmatNb(cMatBatch[i]):
            isSparseCmat = False
            break

    tRec = np.empty(nRec, dtype=np.float64)
    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)
    vrcRec = np.empty((nRec, mRc), dtype=np.float64)

    Y = y0.copy()
    yTmp = np.empty_like(Y)
    k1 = np.empty_like(Y); k2 = np.empty_like(Y); k3 = np.empty_like(Y); k4 = np.empty_like(Y)
    vC = acVc0.copy()
    vCTmp = np.empty_like(vC)
    kc1 = np.empty_like(vC); kc2 = np.empty_like(vC); kc3 = np.empty_like(vC); kc4 = np.empty_like(vC)
    uRc = rcU0.copy()
    uRcTmp = np.empty_like(uRc)
    kr1 = np.empty_like(uRc); kr2 = np.empty_like(uRc); kr3 = np.empty_like(uRc); kr4 = np.empty_like(uRc)
    vRcBuf = np.empty(mRc, dtype=np.float64)

    iv1 = np.empty(nNeurons, dtype=np.float64)
    ivTmp = np.empty(nNeurons, dtype=np.float64)
    vStimBuf = np.empty(nNeurons, dtype=np.float64)
    iExtBuf = np.zeros((nNeurons, numStates), dtype=np.float64)
    extMid = np.empty(nNeurons, dtype=np.float64)
    blMid = np.empty(nNeurons, dtype=np.float64)
    wlMid = np.empty(nNeurons, dtype=np.float64)
    vbMid = np.empty(nNeurons, dtype=np.float64)
    vdMid = np.empty(nNeurons, dtype=np.float64)
    dvdMid = np.empty(nNeurons, dtype=np.float64)
    acExtMid = np.empty(nAcExt, dtype=np.float64)
    rcVrefMid = np.empty(mRc, dtype=np.float64)
    rcExtMid = np.empty(nRcExt, dtype=np.float64)

    # Pre-allocated SIMD & bus scratch
    pVg = np.empty(4 * nNeurons, dtype=np.float64)
    pVd = np.empty(4 * nNeurons, dtype=np.float64)
    pVdd = np.empty(4 * nNeurons, dtype=np.float64)
    pOut = np.empty(4 * nNeurons, dtype=np.float64)
    nVg = np.empty(9 * nNeurons, dtype=np.float64)
    nVd = np.empty(9 * nNeurons, dtype=np.float64)
    nVs = np.empty(9 * nNeurons, dtype=np.float64)
    nOut = np.empty(9 * nNeurons, dtype=np.float64)
    spVgs = np.empty(3 * nNeurons, dtype=np.float64)
    spOut = np.empty(3 * nNeurons, dtype=np.float64)
    snVgs = np.empty(4 * nNeurons, dtype=np.float64)
    snOut = np.empty(4 * nNeurons, dtype=np.float64)
    nbSz = nBuses if hasBus else 1
    sBus = np.empty((nbSz, nbSz), dtype=np.float64)
    rBus = np.empty(nbSz, dtype=np.float64)
    dvBus = np.empty(nbSz, dtype=np.float64)
    zAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    qoAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    qiAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    dummyM = np.empty((1, 13), dtype=np.float64)
    dummyF = np.empty((1, 7), dtype=np.float64)

    recIdx = 0
    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        halfDt = 0.5 * dt

        _evalNetworkRhsFastNb(
            Y, vC, uRc, extStimT[step], vBlT[step], vWlT[step],
            vBiasT[step], vddT[step], dvddDtT[step],
            acExtT[step], rcVrefT[step], rcExtT[step],
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            k1, iv1, vStimBuf, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vRcBuf, kc1, kr1,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, dummyM, dummyF,
        )

        if step % recordStride == 0:
            tRec[recIdx] = tGrid[step]
            for i in range(nNeurons):
                iRec[recIdx, i] = iv1[i]
                for s in range(numStates):
                    yRec[recIdx, i, s] = Y[i, s]
            for m in range(mRc):
                vrcRec[recIdx, m] = vRcBuf[m]
            recIdx += 1

        for i in range(nNeurons):
            extMid[i] = 0.5 * (extStimT[step, i] + extStimT[step + 1, i])
            blMid[i] = 0.5 * (vBlT[step, i] + vBlT[step + 1, i])
            wlMid[i] = 0.5 * (vWlT[step, i] + vWlT[step + 1, i])
            vbMid[i] = 0.5 * (vBiasT[step, i] + vBiasT[step + 1, i])
            vdMid[i] = 0.5 * (vddT[step, i] + vddT[step + 1, i])
            dvdMid[i] = 0.5 * (dvddDtT[step, i] + dvddDtT[step + 1, i])
        for j in range(nAcExt):
            acExtMid[j] = 0.5 * (acExtT[step, j] + acExtT[step + 1, j])
        for m in range(mRc):
            rcVrefMid[m] = 0.5 * (rcVrefT[step, m] + rcVrefT[step + 1, m])
        for j in range(nRcExt):
            rcExtMid[j] = 0.5 * (rcExtT[step, j] + rcExtT[step + 1, j])

        # k2
        for i in range(nNeurons):
            for s in range(numStates):
                yTmp[i, s] = Y[i, s] + halfDt * k1[i, s]
        for k in range(mAc):
            vCTmp[k] = vC[k] + halfDt * kc1[k]
        for m in range(mRc):
            uRcTmp[m] = uRc[m] + halfDt * kr1[m]
        _evalNetworkRhsFastNb(
            yTmp, vCTmp, uRcTmp, extMid, blMid, wlMid,
            vbMid, vdMid, dvdMid, acExtMid, rcVrefMid, rcExtMid,
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            k2, ivTmp, vStimBuf, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vRcBuf, kc2, kr2,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, dummyM, dummyF,
        )

        # k3
        for i in range(nNeurons):
            for s in range(numStates):
                yTmp[i, s] = Y[i, s] + halfDt * k2[i, s]
        for k in range(mAc):
            vCTmp[k] = vC[k] + halfDt * kc2[k]
        for m in range(mRc):
            uRcTmp[m] = uRc[m] + halfDt * kr2[m]
        _evalNetworkRhsFastNb(
            yTmp, vCTmp, uRcTmp, extMid, blMid, wlMid,
            vbMid, vdMid, dvdMid, acExtMid, rcVrefMid, rcExtMid,
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            k3, ivTmp, vStimBuf, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vRcBuf, kc3, kr3,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, dummyM, dummyF,
        )

        # k4
        for i in range(nNeurons):
            for s in range(numStates):
                yTmp[i, s] = Y[i, s] + dt * k3[i, s]
        for k in range(mAc):
            vCTmp[k] = vC[k] + dt * kc3[k]
        for m in range(mRc):
            uRcTmp[m] = uRc[m] + dt * kr3[m]
        _evalNetworkRhsFastNb(
            yTmp, vCTmp, uRcTmp, extStimT[step + 1], vBlT[step + 1], vWlT[step + 1],
            vBiasT[step + 1], vddT[step + 1], dvddDtT[step + 1],
            acExtT[step + 1], rcVrefT[step + 1], rcExtT[step + 1],
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            k4, ivTmp, vStimBuf, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vRcBuf, kc4, kr4,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, dummyM, dummyF,
        )

        cStep = dt / 6.0
        for i in range(nNeurons):
            for s in range(numStates):
                Y[i, s] += cStep * (k1[i, s] + 2.0 * k2[i, s] + 2.0 * k3[i, s] + k4[i, s])
        for k in range(mAc):
            vC[k] += cStep * (kc1[k] + 2.0 * kc2[k] + 2.0 * kc3[k] + kc4[k])
        for m in range(mRc):
            uRc[m] += cStep * (kr1[m] + 2.0 * kr2[m] + 2.0 * kr3[m] + kr4[m])

    if recIdx < nRec:
        _evalNetworkRhsFastNb(
            Y, vC, uRc, extStimT[nSteps - 1], vBlT[nSteps - 1], vWlT[nSteps - 1],
            vBiasT[nSteps - 1], vddT[nSteps - 1], dvddDtT[nSteps - 1],
            acExtT[nSteps - 1], rcVrefT[nSteps - 1], rcExtT[nSteps - 1],
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            k1, iv1, vStimBuf, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExtBuf, vRcBuf, kc1, kr1,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, dummyM, dummyF,
        )
        tRec[recIdx] = tGrid[nSteps - 1]
        for i in range(nNeurons):
            iRec[recIdx, i] = iv1[i]
            for s in range(numStates):
                yRec[recIdx, i, s] = Y[i, s]
        for m in range(mRc):
            vrcRec[recIdx, m] = vRcBuf[m]

    return tRec, yRec, iRec, vrcRec


@njit(cache=True, error_model="numpy", inline="never")
def _rk4SingleWorkerNb(
    i: int,
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    yRec: np.ndarray,
    iRec: np.ndarray,
) -> None:
    """Integrate one independent RK4 neuron with zero heap allocations inside the loop."""
    nSteps = tGrid.shape[0]
    nRec = yRec.shape[0]

    y = y0[i].copy()
    yt = np.empty(numStates, dtype=np.float64)
    k1 = np.empty(numStates, dtype=np.float64)
    k2 = np.empty(numStates, dtype=np.float64)
    k3 = np.empty(numStates, dtype=np.float64)
    k4 = np.empty(numStates, dtype=np.float64)
    z8 = np.zeros(numStates, dtype=np.float64)

    ci = cInvBatch[i]
    cm = cMatBatch[i]
    cv = cVddBatch[i]
    mmI = mismatch[i]
    isSparseI = _isLarshSparseCmatNb(cm)
    dm = np.empty(13, dtype=np.float64)
    df = np.empty(7, dtype=np.float64)

    s0 = extStimT[0, i]; b0 = vBlT[0, i]; w0 = vWlT[0, i]
    vb0 = vBiasT[0, i]; vd0 = vddT[0, i]; dvd0 = dvddDtT[0, i]

    recIdx = 0
    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        hdt = 0.5 * dt
        s1 = extStimT[step + 1, i]; b1 = vBlT[step + 1, i]; w1 = vWlT[step + 1, i]
        vb1 = vBiasT[step + 1, i]; vd1 = vddT[step + 1, i]; dvd1 = dvddDtT[step + 1, i]

        sm = 0.5 * (s0 + s1)
        bm = 0.5 * (b0 + b1)
        wm = 0.5 * (w0 + w1)
        vbm = 0.5 * (vb0 + vb1)
        vdm = 0.5 * (vd0 + vd1)
        dvdm = 0.5 * (dvd0 + dvd1)

        s0C = s0 if s0 > 0.0 else 0.0
        smC = sm if sm > 0.0 else 0.0
        s1C = s1 if s1 > 0.0 else 0.0

        iv = _larshNeuronRhsCachedNb(
            y, s0C, b0, w0, vb0, vd0, dvd0, nmosP, pmosP, ci, cm, cv, isSparseI,
            vt, gLeakDram, dynamicDram, k1,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        if step % recordStride == 0:
            iRec[recIdx, i] = iv
            for s in range(numStates):
                yRec[recIdx, i, s] = y[s]
            recIdx += 1

        for s in range(numStates):
            yt[s] = y[s] + hdt * k1[s]
        _larshNeuronRhsCachedNb(
            yt, smC, bm, wm, vbm, vdm, dvdm, nmosP, pmosP, ci, cm, cv, isSparseI,
            vt, gLeakDram, dynamicDram, k2,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )

        for s in range(numStates):
            yt[s] = y[s] + hdt * k2[s]
        _larshNeuronRhsCachedNb(
            yt, smC, bm, wm, vbm, vdm, dvdm, nmosP, pmosP, ci, cm, cv, isSparseI,
            vt, gLeakDram, dynamicDram, k3,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )

        for s in range(numStates):
            yt[s] = y[s] + dt * k3[s]
        _larshNeuronRhsCachedNb(
            yt, s1C, b1, w1, vb1, vd1, dvd1, nmosP, pmosP, ci, cm, cv, isSparseI,
            vt, gLeakDram, dynamicDram, k4,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )

        cStep = dt / 6.0
        for s in range(numStates):
            y[s] += cStep * (k1[s] + 2.0 * k2[s] + 2.0 * k3[s] + k4[s])

        s0 = s1; b0 = b1; w0 = w1; vb0 = vb1; vd0 = vd1; dvd0 = dvd1

    if recIdx < nRec:
        s0C = s0 if s0 > 0.0 else 0.0
        iv = _larshNeuronRhsCachedNb(
            y, s0C, b0, w0, vb0, vd0, dvd0, nmosP, pmosP, ci, cm, cv, isSparseI,
            vt, gLeakDram, dynamicDram, k1,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl, False, dm, df,
        )
        iRec[recIdx, i] = iv
        for s in range(numStates):
            yRec[recIdx, i, s] = y[s]


@njit(parallel=True, cache=True, error_model="numpy")
def solveIndependentBatchNumbaParallel(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
):
    """Multi-core parallel RK4 solver for N independent neurons / parameter sweeps."""
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1

    tRec = np.empty(nRec, dtype=np.float64)
    for r in range(nRec):
        idx = r * recordStride
        if idx >= nSteps:
            idx = nSteps - 1
        tRec[r] = tGrid[idx]

    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)

    for i in prange(nNeurons):
        _rk4SingleWorkerNb(
            i, y0, tGrid, extStimT, vBlT, vWlT,
            vBiasT, vddT, dvddDtT, nmosP, pmosP, cInvBatch, cVddBatch,
            vt, gLeakDram, dynamicDram, recordStride, cRingOdCoeff,
            cMatBatch, cTriodeP, cTriodeN, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl, yRec, iRec,
        )

    return tRec, yRec, iRec


# L-stable implicit TR-BDF2 solvers

_trbdf2Gamma = 2.0 - 1.4142135623730951          # 0.585786437626905
_trbdf2A = 0.5 * _trbdf2Gamma                    # 0.2928932188134525
_trbdf2Cg = 1.0 / (_trbdf2Gamma * (2.0 - _trbdf2Gamma))
_trbdf2Cn = -((1.0 - _trbdf2Gamma) ** 2) / (_trbdf2Gamma * (2.0 - _trbdf2Gamma))


@njit(cache=True, error_model="numpy")
def _luFactor8x8(A: np.ndarray, piv: np.ndarray) -> None:
    """In-place 8x8 LU factorization with partial pivoting."""
    for i in range(8):
        piv[i] = i
    for k in range(8):
        maxVal = abs(A[k, k])
        maxRow = k
        for i in range(k + 1, 8):
            v = abs(A[i, k])
            if v > maxVal:
                maxVal = v
                maxRow = i
        if maxRow != k:
            tmpP = piv[k]
            piv[k] = piv[maxRow]
            piv[maxRow] = tmpP
            for j in range(8):
                tmp = A[k, j]
                A[k, j] = A[maxRow, j]
                A[maxRow, j] = tmp
        akk = A[k, k]
        if abs(akk) < 1e-30:
            akk = 1e-30
            A[k, k] = akk
        invAkk = 1.0 / akk
        for i in range(k + 1, 8):
            lik = A[i, k] * invAkk
            A[i, k] = lik
            for j in range(k + 1, 8):
                A[i, j] -= lik * A[k, j]


@njit(cache=True, error_model="numpy")
def _luSolve8x8(LU: np.ndarray, piv: np.ndarray, b: np.ndarray, x: np.ndarray) -> None:
    """Solve (LU) x = P b in-place for 8x8 system."""
    for i in range(8):
        x[i] = b[piv[i]]
    for i in range(1, 8):
        s = x[i]
        for j in range(i):
            s -= LU[i, j] * x[j]
        x[i] = s
    for i in range(7, -1, -1):
        s = x[i]
        for j in range(i + 1, 8):
            s -= LU[i, j] * x[j]
        x[i] = s / LU[i, i]


@njit(cache=True, error_model="numpy")
def _buildAndFactorMNb(
    y: np.ndarray,
    f0: np.ndarray,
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
    cVdd: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    M: np.ndarray,
    piv: np.ndarray,
    yPert: np.ndarray,
    fPert: np.ndarray,
    cRingOdCoeff: float,
    cMat: np.ndarray,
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
    iExtP: np.ndarray,
) -> None:
    """Build M = I - adt * J(y) via finite differences (including passive gSelf) and LU-factor."""
    eps = 1.0e-6
    invEps = 1.0 / eps
    for r in range(8):
        yPert[r] = y[r]
        iExtP[r] = iExtRow[r]
        for c in range(8):
            M[r, c] = 1.0 if r == c else 0.0

    nCols = 8 if dynamicDram else 7
    for c in range(nCols):
        orig = yPert[c]
        yPert[c] = orig + eps
        if hasIExt:
            iExtP[c] = iExtRow[c] - gSelfRow[c] * eps
        _larshNeuronRhsCoreNb(
            yPert, vStim, vBl, vWl, vBias, vdd, dvddDt,
            nmosP, pmosP, cInv, cVdd, vt, gLeakDram, dynamicDram, fPert,
            cRingOdCoeff, cMat, True, cTriodeP, cTriodeN, cInvP, cInvN,
            iExtP, hasIExt, mmRow, hasMm, gidlP, hasGidl,
        )
        yPert[c] = orig
        if hasIExt:
            iExtP[c] = iExtRow[c]
        for r in range(8):
            M[r, c] -= adt * (fPert[r] - f0[r]) * invEps

    _luFactor8x8(M, piv)


@njit(cache=True, error_model="numpy", inline="never")
def _trbdf2StepSingleNb(
    y: np.ndarray,
    fN: np.ndarray,
    dt: float,
    s0: float, b0: float, w0: float, vb0: float, vd0: float, dvd0: float,
    s1: float, b1: float, w1: float, vb1: float, vd1: float, dvd1: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    ci: np.ndarray,
    cm: np.ndarray,
    cVdd: np.ndarray,
    isSparseCmat: bool,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    M: np.ndarray,
    piv: np.ndarray,
    yPert: np.ndarray,
    fPert: np.ndarray,
    yG: np.ndarray,
    rhsBuf: np.ndarray,
    resBuf: np.ndarray,
    dxBuf: np.ndarray,
    z8: np.ndarray,
    iExtP: np.ndarray,
    mCur: np.ndarray,
    fSig: np.ndarray,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mmRow: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
) -> None:
    """One L-stable TR-BDF2 step for a single uncoupled neuron (updates y in-place)."""
    adt = _trbdf2A * dt
    sg = s0 + _trbdf2Gamma * (s1 - s0)
    bg = b0 + _trbdf2Gamma * (b1 - b0)
    wg = w0 + _trbdf2Gamma * (w1 - w0)
    vbg = vb0 + _trbdf2Gamma * (vb1 - vb0)
    vdg = vd0 + _trbdf2Gamma * (vd1 - vd0)
    dvdg = dvd0 + _trbdf2Gamma * (dvd1 - dvd0)
    if s0 < 0.0: s0 = 0.0
    if sg < 0.0: sg = 0.0
    if s1 < 0.0: s1 = 0.0

    if isSparseCmat:
        _larshNeuronSparseFdJacNb(
            y, fN, mCur, fSig, adt,
            s0, b0, w0, vb0, vd0, dvd0,
            nmosP, pmosP, ci, cm, cVdd,
            vt, gLeakDram, dynamicDram, cRingOdCoeff,
            cTriodeP, cTriodeN, cInvP, cInvN,
            z8, z8, False, mmRow, hasMm, gidlP, hasGidl,
            M, fPert,
        )
        _luFactor8x8(M, piv)
    else:
        _buildAndFactorMNb(
            y, fN, adt, s0, b0, w0, vb0, vd0, dvd0, nmosP, pmosP, ci, cVdd,
            vt, gLeakDram, dynamicDram, M, piv, yPert, fPert,
            cRingOdCoeff, cm, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, z8, False, mmRow, hasMm, gidlP, hasGidl, iExtP,
        )

    # Stage 1: Trapezoidal to t + gamma*dt
    for r in range(8):
        rhsBuf[r] = y[r] + adt * fN[r]
        yG[r] = y[r]

    for it in range(10):
        _larshNeuronRhsCachedNb(
            yG, sg, bg, wg, vbg, vdg, dvdg, nmosP, pmosP, ci, cm, cVdd, isSparseCmat,
            vt, gLeakDram, dynamicDram, fPert,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmRow, hasMm, gidlP, hasGidl, False, mCur, fSig,
        )
        for r in range(8):
            resBuf[r] = yG[r] - adt * fPert[r] - rhsBuf[r]
        _luSolve8x8(M, piv, resBuf, dxBuf)
        maxDx = 0.0
        for r in range(8):
            yG[r] -= dxBuf[r]
            adx = abs(dxBuf[r])
            if adx > maxDx:
                maxDx = adx
        if maxDx < 1.0e-10:
            break
        if it == 2 and maxDx > 1.0e-5:
            if isSparseCmat:
                _larshNeuronRhsCachedNb(
                    yG, sg, bg, wg, vbg, vdg, dvdg,
                    nmosP, pmosP, ci, cm, cVdd, True,
                    vt, gLeakDram, dynamicDram, fPert,
                    cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, False, mmRow, hasMm, gidlP, hasGidl,
                    True, mCur, fSig,
                )
                _larshNeuronSparseFdJacNb(
                    yG, fPert, mCur, fSig, adt,
                    sg, bg, wg, vbg, vdg, dvdg,
                    nmosP, pmosP, ci, cm, cVdd,
                    vt, gLeakDram, dynamicDram, cRingOdCoeff,
                    cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, z8, False, mmRow, hasMm, gidlP, hasGidl,
                    M, resBuf,
                )
                _luFactor8x8(M, piv)
            else:
                _larshNeuronRhsCoreNb(
                    yG, sg, bg, wg, vbg, vdg, dvdg, nmosP, pmosP, ci, cVdd,
                    vt, gLeakDram, dynamicDram, fPert,
                    cRingOdCoeff, cm, True, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, False, mmRow, hasMm, gidlP, hasGidl,
                )
                _buildAndFactorMNb(
                    yG, fPert, adt, sg, bg, wg, vbg, vdg, dvdg, nmosP, pmosP, ci, cVdd,
                    vt, gLeakDram, dynamicDram, M, piv, yPert, resBuf,
                    cRingOdCoeff, cm, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, z8, False, mmRow, hasMm, gidlP, hasGidl, iExtP,
                )

    # Stage 2: BDF2 to t + dt
    for r in range(8):
        rhsBuf[r] = _trbdf2Cg * yG[r] + _trbdf2Cn * y[r]
        y[r] = yG[r]

    for it in range(10):
        _larshNeuronRhsCachedNb(
            y, s1, b1, w1, vb1, vd1, dvd1, nmosP, pmosP, ci, cm, cVdd, isSparseCmat,
            vt, gLeakDram, dynamicDram, fPert,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmRow, hasMm, gidlP, hasGidl, False, mCur, fSig,
        )
        for r in range(8):
            resBuf[r] = y[r] - adt * fPert[r] - rhsBuf[r]
        _luSolve8x8(M, piv, resBuf, dxBuf)
        maxDx = 0.0
        for r in range(8):
            y[r] -= dxBuf[r]
            adx = abs(dxBuf[r])
            if adx > maxDx:
                maxDx = adx
        if maxDx < 1.0e-10:
            break
        if it == 2 and maxDx > 1.0e-5:
            if isSparseCmat:
                _larshNeuronRhsCachedNb(
                    y, s1, b1, w1, vb1, vd1, dvd1,
                    nmosP, pmosP, ci, cm, cVdd, True,
                    vt, gLeakDram, dynamicDram, fPert,
                    cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, False, mmRow, hasMm, gidlP, hasGidl,
                    True, mCur, fSig,
                )
                _larshNeuronSparseFdJacNb(
                    y, fPert, mCur, fSig, adt,
                    s1, b1, w1, vb1, vd1, dvd1,
                    nmosP, pmosP, ci, cm, cVdd,
                    vt, gLeakDram, dynamicDram, cRingOdCoeff,
                    cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, z8, False, mmRow, hasMm, gidlP, hasGidl,
                    M, resBuf,
                )
                _luFactor8x8(M, piv)
            else:
                _larshNeuronRhsCoreNb(
                    y, s1, b1, w1, vb1, vd1, dvd1, nmosP, pmosP, ci, cVdd,
                    vt, gLeakDram, dynamicDram, fPert,
                    cRingOdCoeff, cm, True, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, False, mmRow, hasMm, gidlP, hasGidl,
                )
                _buildAndFactorMNb(
                    y, fPert, adt, s1, b1, w1, vb1, vd1, dvd1, nmosP, pmosP, ci, cVdd,
                    vt, gLeakDram, dynamicDram, M, piv, yPert, resBuf,
                    cRingOdCoeff, cm, cTriodeP, cTriodeN, cInvP, cInvN,
                    z8, z8, False, mmRow, hasMm, gidlP, hasGidl, iExtP,
                )

    # Exact Sheu-Hu charge-conservation step for M11 wordline fall below pinch-off
    if dynamicDram and w1 < w0:
        vPinch = y[7] + nmosP[1]
        if vPinch < 0.36:
            vPinch = 0.36
        if 0.5 * (w0 + w1) < vPinch:
            qInj = 4.55e-17 - 3.25e-17 * y[7]
            if qInj < 1.0e-17:
                qInj = 1.0e-17
            y[7] += (qInj / (vPinch * cm[7, 7])) * (w1 - w0)


@njit(cache=True, error_model="numpy", inline="never")
def _trbdf2SingleWorkerNb(
    i: int,
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    yRec: np.ndarray,
    iRec: np.ndarray,
) -> None:
    """Integrate one independent TR-BDF2 neuron (called from parallel prange)."""
    nSteps = tGrid.shape[0]
    nRec = yRec.shape[0]

    y = y0[i].copy()
    fN = np.empty(numStates, dtype=np.float64)
    M = np.empty((numStates, numStates), dtype=np.float64)
    piv = np.empty(numStates, dtype=np.int64)
    yPert = np.empty(numStates, dtype=np.float64)
    fPert = np.empty(numStates, dtype=np.float64)
    yG = np.empty(numStates, dtype=np.float64)
    rhsBuf = np.empty(numStates, dtype=np.float64)
    resBuf = np.empty(numStates, dtype=np.float64)
    dxBuf = np.empty(numStates, dtype=np.float64)
    z8 = np.zeros(numStates, dtype=np.float64)
    iExtP = np.empty(numStates, dtype=np.float64)
    mCur = np.empty(13, dtype=np.float64)
    fSig = np.empty(7, dtype=np.float64)

    ci = cInvBatch[i]
    cm = cMatBatch[i]
    cv = cVddBatch[i]
    mmI = mismatch[i]
    isSparseI = _isLarshSparseCmatNb(cm)

    s0 = extStimT[0, i]; b0 = vBlT[0, i]; w0 = vWlT[0, i]
    vb0 = vBiasT[0, i]; vd0 = vddT[0, i]; dvd0 = dvddDtT[0, i]

    recIdx = 0
    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        s1 = extStimT[step + 1, i]; b1 = vBlT[step + 1, i]; w1 = vWlT[step + 1, i]
        vb1 = vBiasT[step + 1, i]; vd1 = vddT[step + 1, i]; dvd1 = dvddDtT[step + 1, i]

        s0C = s0 if s0 > 0.0 else 0.0
        if isSparseI:
            iv = _larshNeuronRhsCachedNb(
                y, s0C, b0, w0, vb0, vd0, dvd0,
                nmosP, pmosP, ci, cm, cv, True,
                vt, gLeakDram, dynamicDram, fN,
                cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                z8, False, mmI, hasMm, gidlP, hasGidl,
                True, mCur, fSig,
            )
        else:
            iv = _larshNeuronRhsCoreNb(
                y, s0C, b0, w0, vb0, vd0, dvd0, nmosP, pmosP, ci, cv,
                vt, gLeakDram, dynamicDram, fN,
                cRingOdCoeff, cm, True, cTriodeP, cTriodeN, cInvP, cInvN,
                z8, False, mmI, hasMm, gidlP, hasGidl,
            )
        if step % recordStride == 0:
            iRec[recIdx, i] = iv
            for s in range(numStates):
                yRec[recIdx, i, s] = y[s]
            recIdx += 1

        _trbdf2StepSingleNb(
            y, fN, dt, s0, b0, w0, vb0, vd0, dvd0, s1, b1, w1, vb1, vd1, dvd1,
            nmosP, pmosP, ci, cm, cv, isSparseI, vt, gLeakDram, dynamicDram,
            M, piv, yPert, fPert, yG, rhsBuf, resBuf, dxBuf, z8, iExtP,
            mCur, fSig, cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            mmI, hasMm, gidlP, hasGidl,
        )
        s0 = s1; b0 = b1; w0 = w1; vb0 = vb1; vd0 = vd1; dvd0 = dvd1

    if recIdx < nRec:
        s0C = s0 if s0 > 0.0 else 0.0
        iv = _larshNeuronRhsCoreNb(
            y, s0C, b0, w0, vb0, vd0, dvd0, nmosP, pmosP, ci, cv,
            vt, gLeakDram, dynamicDram, fN,
            cRingOdCoeff, cm, True, cTriodeP, cTriodeN, cInvP, cInvN,
            z8, False, mmI, hasMm, gidlP, hasGidl,
        )
        iRec[recIdx, i] = iv
        for s in range(numStates):
            yRec[recIdx, i, s] = y[s]


@njit(parallel=True, cache=True, error_model="numpy")
def solveTrbdf2BatchNumbaParallel(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
):
    """Multi-core parallel L-stable TR-BDF2 solver for N independent neurons."""
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1

    tRec = np.empty(nRec, dtype=np.float64)
    for r in range(nRec):
        idx = r * recordStride
        if idx >= nSteps:
            idx = nSteps - 1
        tRec[r] = tGrid[idx]

    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)

    for i in prange(nNeurons):
        _trbdf2SingleWorkerNb(
            i, y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            recordStride, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            cInvP, cInvN, mismatch, hasMm, gidlP, hasGidl, yRec, iRec,
        )

    return tRec, yRec, iRec


@njit(cache=True, error_model="numpy", inline="never")
def _solveTrbdf2CoreNb(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    acVc0: np.ndarray,
    acExtT: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcVrefT: np.ndarray,
    rcU0: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    rcExtT: np.ndarray,
    neuronRcIn: np.ndarray,
):
    """
    Core L-stable block-diagonal TR-BDF2 solver for one coupled multi-neuron circuit
    (with shared buses, synapses, AC couplers, RC summing nodes, mismatch, GIDL, dVDD/dt).
    Called by both ``solveTrbdf2Numba`` and ``solveTrbdf2ReplicasNumbaParallel``.
    """
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1
    hasSyn = synSrc.shape[0] > 0
    nBuses = busOffsets.shape[0] - 1
    hasBus = nBuses > 0
    mAc = acG.shape[0]
    mRc = rcCTot.shape[0]
    hasAc = mAc > 0
    hasRc = mRc > 0
    hasIExt = hasAc or hasRc
    nAcExt = acExtT.shape[1]
    nRcExt = rcExtT.shape[1]

    isSparseCmat = True
    for i in range(nNeurons):
        if not _isLarshSparseCmatNb(cMatBatch[i]):
            isSparseCmat = False
            break
    useSparseJac = (not hasBus) and isSparseCmat

    tRec = np.empty(nRec, dtype=np.float64)
    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)
    vrcRec = np.empty((nRec, mRc), dtype=np.float64)

    Y = y0.copy()
    yGCap = np.empty_like(Y)
    fN = np.empty_like(Y)
    fTmp = np.empty_like(Y)
    rhsAll = np.empty_like(Y)
    ivBuf = np.empty(nNeurons, dtype=np.float64)
    vStim0 = np.empty(nNeurons, dtype=np.float64)
    vStimCur = np.empty(nNeurons, dtype=np.float64)
    extG = np.empty(nNeurons, dtype=np.float64)
    blG = np.empty(nNeurons, dtype=np.float64)
    wlG = np.empty(nNeurons, dtype=np.float64)
    vbG = np.empty(nNeurons, dtype=np.float64)
    vdG = np.empty(nNeurons, dtype=np.float64)
    dvdG = np.empty(nNeurons, dtype=np.float64)

    # Passive state & self-conductance buffers
    vC = acVc0.copy()
    vCG = np.empty_like(vC)
    dvCN = np.empty_like(vC)
    dvCTmp = np.empty_like(vC)
    rhsC = np.empty_like(vC)
    acExtG = np.empty(nAcExt, dtype=np.float64)

    uRc = rcU0.copy()
    uRcG = np.empty_like(uRc)
    duRcN = np.empty_like(uRc)
    duRcTmp = np.empty_like(uRc)
    rhsRc = np.empty_like(uRc)
    vRcBuf = np.empty(mRc, dtype=np.float64)
    rcVrefG = np.empty(mRc, dtype=np.float64)
    rcExtG = np.empty(nRcExt, dtype=np.float64)

    iExt0 = np.zeros((nNeurons, numStates), dtype=np.float64)
    iExtTmp = np.zeros((nNeurons, numStates), dtype=np.float64)
    gSelf = np.zeros((nNeurons, numStates), dtype=np.float64)
    gRcTot = np.zeros(mRc, dtype=np.float64)

    if hasAc:
        for k in range(mAc):
            gk = acG[k]
            an = acAN[k]
            bn = acBN[k]
            if an >= 0:
                gSelf[an, acAS[k]] += gk
            if bn >= 0:
                gSelf[bn, acBS[k]] += gk
    if hasRc:
        for m in range(mRc):
            gRcTot[m] = rcGRef[m]
        for e in range(rcEDst.shape[0]):
            ge = rcEG[e]
            if ge > 0.0:
                dst = rcEDst[e]
                gRcTot[dst] += ge
                kd = rcEKind[e]
                sn = rcESrcN[e]
                if kd == 0:
                    gSelf[sn, rcESrcS[e]] += ge
                elif kd == 1:
                    gRcTot[sn] += ge

    mAll = np.empty((nNeurons, numStates, numStates), dtype=np.float64)
    pivAll = np.empty((nNeurons, numStates), dtype=np.int64)
    yPert = np.empty(numStates, dtype=np.float64)
    fPert = np.empty(numStates, dtype=np.float64)
    resBuf = np.empty(numStates, dtype=np.float64)
    dxBuf = np.empty(numStates, dtype=np.float64)
    iExtP = np.empty(numStates, dtype=np.float64)

    # Pre-allocated SIMD RHS, sparse FD Jacobian, and bus scratch
    pVg = np.empty(4 * nNeurons, dtype=np.float64)
    pVd = np.empty(4 * nNeurons, dtype=np.float64)
    pVdd = np.empty(4 * nNeurons, dtype=np.float64)
    pOut = np.empty(4 * nNeurons, dtype=np.float64)
    nVg = np.empty(9 * nNeurons, dtype=np.float64)
    nVd = np.empty(9 * nNeurons, dtype=np.float64)
    nVs = np.empty(9 * nNeurons, dtype=np.float64)
    nOut = np.empty(9 * nNeurons, dtype=np.float64)
    spVgs = np.empty(3 * nNeurons, dtype=np.float64)
    spOut = np.empty(3 * nNeurons, dtype=np.float64)
    snVgs = np.empty(4 * nNeurons, dtype=np.float64)
    snOut = np.empty(4 * nNeurons, dtype=np.float64)

    nbSz = nBuses if hasBus else 1
    sBus = np.empty((nbSz, nbSz), dtype=np.float64)
    rBus = np.empty(nbSz, dtype=np.float64)
    dvBus = np.empty(nbSz, dtype=np.float64)
    zAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    qoAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    qiAll = np.empty((nNeurons if hasBus else 1, 7), dtype=np.float64)
    yBusP = np.empty((nNeurons if hasBus else 1, numStates), dtype=np.float64)

    njSz = nNeurons if useSparseJac else 1
    mCurCache = np.empty((njSz, 13), dtype=np.float64)
    fSigCache = np.empty((njSz, 7), dtype=np.float64)

    busCnt = np.ones(nNeurons, dtype=np.float64)
    if hasBus:
        for b in range(nBuses):
            s0 = busOffsets[b]
            s1 = busOffsets[b + 1]
            cB = float(s1 - s0)
            for k in range(s0, s1):
                busCnt[busMembers[k]] = cB

    recIdx = 0
    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        adt = _trbdf2A * dt

        _evalNetworkRhsFastNb(
            Y, vC, uRc, extStimT[step], vBlT[step], vWlT[step],
            vBiasT[step], vddT[step], dvddDtT[step],
            acExtT[step], rcVrefT[step], rcExtT[step],
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            fN, ivBuf, vStim0, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExt0, vRcBuf, dvCN, duRcN,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            useSparseJac, mCurCache, fSigCache,
        )

        if step % recordStride == 0:
            tRec[recIdx] = tGrid[step]
            for i in range(nNeurons):
                iRec[recIdx, i] = ivBuf[i]
                for s in range(numStates):
                    yRec[recIdx, i, s] = Y[i, s]
            for m in range(mRc):
                vrcRec[recIdx, m] = vRcBuf[m]
            recIdx += 1

        if useSparseJac:
            for i in range(nNeurons):
                _larshNeuronSparseFdJacNb(
                    Y[i], fN[i], mCurCache[i], fSigCache[i], adt,
                    vStim0[i], vBlT[step, i], vWlT[step, i], vBiasT[step, i],
                    vddT[step, i], dvddDtT[step, i],
                    nmosP, pmosP, cInvBatch[i], cMatBatch[i], cVddBatch[i],
                    vt, gLeakDram, dynamicDram, cRingOdCoeff,
                    cTriodeP, cTriodeN, cInvP, cInvN,
                    iExt0[i], gSelf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                    mAll[i], fPert,
                )
                _luFactor8x8(mAll[i], pivAll[i])
                extG[i] = extStimT[step, i] + _trbdf2Gamma * (extStimT[step + 1, i] - extStimT[step, i])
                blG[i] = vBlT[step, i] + _trbdf2Gamma * (vBlT[step + 1, i] - vBlT[step, i])
                wlG[i] = vWlT[step, i] + _trbdf2Gamma * (vWlT[step + 1, i] - vWlT[step, i])
                vbG[i] = vBiasT[step, i] + _trbdf2Gamma * (vBiasT[step + 1, i] - vBiasT[step, i])
                vdG[i] = vddT[step, i] + _trbdf2Gamma * (vddT[step + 1, i] - vddT[step, i])
                dvdG[i] = dvddDtT[step, i] + _trbdf2Gamma * (dvddDtT[step + 1, i] - dvddDtT[step, i])
                for s in range(numStates):
                    rhsAll[i, s] = Y[i, s] + adt * fN[i, s]
                    yGCap[i, s] = Y[i, s]
        else:
            if hasBus:
                epsJ = 1.0e-6
                invEpsJ = 1.0 / epsJ
                for i in range(nNeurons):
                    for s in range(numStates):
                        yBusP[i, s] = Y[i, s]
                    if neuronOutBus[i] >= 0:
                        yBusP[i, idxVout] += epsJ
                _evalNetworkRhsFastNb(
                    yBusP, vC, uRc, vStim0, vBlT[step], vWlT[step],
                    vBiasT[step], vddT[step], dvddDtT[step],
                    acExtT[step], rcVrefT[step], rcExtT[step],
                    nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
                    synSrc, synDst, synW, busMembers, busOffsets, False, True, isSparseCmat,
                    fTmp, ivBuf, vStimCur, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
                    neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
                    mismatch, hasMm, gidlP, hasGidl,
                    acAN, acAS, acBN, acBS, acG, acInvC,
                    rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                    rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                    iExtTmp, vRcBuf, dvCTmp, duRcTmp,
                    pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
                    spVgs, spOut, snVgs, snOut,
                    sBus, rBus, dvBus, zAll, qoAll, qiAll,
                    False, mCurCache, fSigCache,
                )

            for i in range(nNeurons):
                vs0 = vStim0[i]
                if vs0 < 0.0:
                    vs0 = 0.0
                if neuronOutBus[i] >= 0:
                    epsJ = 1.0e-6
                    invEpsJ = 1.0 / epsJ
                    invCnt = 1.0 / busCnt[i]
                    _larshNeuronRhsCoreNb(
                        Y[i], vs0, vBlT[step, i], vWlT[step, i],
                        vBiasT[step, i], vddT[step, i], dvddDtT[step, i],
                        nmosP, pmosP, cInvBatch[i], cVddBatch[i],
                        vt, gLeakDram, dynamicDram, resBuf,
                        cRingOdCoeff, cMatBatch[i], True, cTriodeP, cTriodeN, cInvP, cInvN,
                        iExt0[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                    )
                    for r in range(8):
                        yPert[r] = Y[i, r]
                        iExtP[r] = iExt0[i, r]
                        for c in range(8):
                            mAll[i, r, c] = 1.0 if r == c else 0.0
                    nCols = 8 if dynamicDram else 7
                    for c in range(nCols):
                        if c == idxVout:
                            for r in range(8):
                                mAll[i, r, c] -= adt * (fTmp[i, r] - fN[i, r]) * invEpsJ
                        else:
                            orig = yPert[c]
                            yPert[c] = orig + epsJ
                            if hasIExt:
                                iExtP[c] = iExt0[i, c] - gSelf[i, c] * epsJ
                            _larshNeuronRhsCoreNb(
                                yPert, vs0, vBlT[step, i], vWlT[step, i],
                                vBiasT[step, i], vddT[step, i], dvddDtT[step, i],
                                nmosP, pmosP, cInvBatch[i], cVddBatch[i],
                                vt, gLeakDram, dynamicDram, fPert,
                                cRingOdCoeff, cMatBatch[i], True, cTriodeP, cTriodeN, cInvP, cInvN,
                                iExtP, hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                            )
                            yPert[c] = orig
                            if hasIExt:
                                iExtP[c] = iExt0[i, c]
                            for r in range(8):
                                scaleR = (adt * invCnt) if r == idxVout else adt
                                mAll[i, r, c] -= scaleR * (fPert[r] - resBuf[r]) * invEpsJ
                    _luFactor8x8(mAll[i], pivAll[i])
                else:
                    _buildAndFactorMNb(
                        Y[i], fN[i], adt, vs0, vBlT[step, i], vWlT[step, i],
                        vBiasT[step, i], vddT[step, i], dvddDtT[step, i],
                        nmosP, pmosP, cInvBatch[i], cVddBatch[i],
                        vt, gLeakDram, dynamicDram, mAll[i], pivAll[i], yPert, fPert,
                        cRingOdCoeff, cMatBatch[i], cTriodeP, cTriodeN, cInvP, cInvN,
                        iExt0[i], gSelf[i], hasIExt, mismatch[i], hasMm, gidlP, hasGidl,
                        iExtP,
                    )
                extG[i] = extStimT[step, i] + _trbdf2Gamma * (extStimT[step + 1, i] - extStimT[step, i])
                blG[i] = vBlT[step, i] + _trbdf2Gamma * (vBlT[step + 1, i] - vBlT[step, i])
                wlG[i] = vWlT[step, i] + _trbdf2Gamma * (vWlT[step + 1, i] - vWlT[step, i])
                vbG[i] = vBiasT[step, i] + _trbdf2Gamma * (vBiasT[step + 1, i] - vBiasT[step, i])
                vdG[i] = vddT[step, i] + _trbdf2Gamma * (vddT[step + 1, i] - vddT[step, i])
                dvdG[i] = dvddDtT[step, i] + _trbdf2Gamma * (dvddDtT[step + 1, i] - dvddDtT[step, i])
                for s in range(numStates):
                    rhsAll[i, s] = Y[i, s] + adt * fN[i, s]
                    yGCap[i, s] = Y[i, s]

        for j in range(nAcExt):
            acExtG[j] = acExtT[step, j] + _trbdf2Gamma * (acExtT[step + 1, j] - acExtT[step, j])
        for k in range(mAc):
            rhsC[k] = vC[k] + adt * dvCN[k]
            vCG[k] = vC[k]
        for m in range(mRc):
            rcVrefG[m] = rcVrefT[step, m] + _trbdf2Gamma * (rcVrefT[step + 1, m] - rcVrefT[step, m])
            rhsRc[m] = uRc[m] + adt * duRcN[m]
            uRcG[m] = uRc[m]
        for j in range(nRcExt):
            rcExtG[j] = rcExtT[step, j] + _trbdf2Gamma * (rcExtT[step + 1, j] - rcExtT[step, j])

        # Stage 1 Newton
        for _it in range(12):
            _evalNetworkRhsFastNb(
                yGCap, vCG, uRcG, extG, blG, wlG, vbG, vdG, dvdG,
                acExtG, rcVrefG, rcExtG,
                nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
                synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
                fTmp, ivBuf, vStimCur, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
                neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
                mismatch, hasMm, gidlP, hasGidl,
                acAN, acAS, acBN, acBS, acG, acInvC,
                rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                iExtTmp, vRcBuf, dvCTmp, duRcTmp,
                pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
                spVgs, spOut, snVgs, snOut,
                sBus, rBus, dvBus, zAll, qoAll, qiAll,
                False, mCurCache, fSigCache,
            )
            maxDx = 0.0
            for i in range(nNeurons):
                for s in range(numStates):
                    resBuf[s] = yGCap[i, s] - adt * fTmp[i, s] - rhsAll[i, s]
                _luSolve8x8(mAll[i], pivAll[i], resBuf, dxBuf)
                for s in range(numStates):
                    dStep = dxBuf[s]
                    if dStep > 0.25:
                        dStep = 0.25
                    elif dStep < -0.25:
                        dStep = -0.25
                    yGCap[i, s] -= dStep
                    adx = abs(dStep)
                    if adx > maxDx:
                        maxDx = adx
            for k in range(mAc):
                if acInvC[k] > 0.0:
                    rcK = vCG[k] - adt * dvCTmp[k] - rhsC[k]
                    dcK = rcK / (1.0 + adt * acG[k] * acInvC[k])
                    vCG[k] -= dcK
                    adx = abs(dcK)
                    if adx > maxDx:
                        maxDx = adx
            for m in range(mRc):
                ruM = uRcG[m] - adt * duRcTmp[m] - rhsRc[m]
                duM = ruM / (1.0 + adt * gRcTot[m] / rcCTot[m])
                uRcG[m] -= duM
                adx = abs(duM)
                if adx > maxDx:
                    maxDx = adx
            if hasBus:
                for b in range(nBuses):
                    s0 = busOffsets[b]
                    s1 = busOffsets[b + 1]
                    cnt = s1 - s0
                    if cnt > 1:
                        vAvg = 0.0
                        for k in range(s0, s1):
                            vAvg += yGCap[busMembers[k], idxVout]
                        vAvg /= cnt
                        for k in range(s0, s1):
                            yGCap[busMembers[k], idxVout] = vAvg
            if maxDx < 1.0e-10:
                break

        # Stage 2 BDF2
        for i in range(nNeurons):
            for s in range(numStates):
                rhsAll[i, s] = _trbdf2Cg * yGCap[i, s] + _trbdf2Cn * Y[i, s]
                Y[i, s] = yGCap[i, s]
        for k in range(mAc):
            rhsC[k] = _trbdf2Cg * vCG[k] + _trbdf2Cn * vC[k]
            vC[k] = vCG[k]
        for m in range(mRc):
            rhsRc[m] = _trbdf2Cg * uRcG[m] + _trbdf2Cn * uRc[m]
            uRc[m] = uRcG[m]

        for _it in range(12):
            _evalNetworkRhsFastNb(
                Y, vC, uRc, extStimT[step + 1], vBlT[step + 1], vWlT[step + 1],
                vBiasT[step + 1], vddT[step + 1], dvddDtT[step + 1],
                acExtT[step + 1], rcVrefT[step + 1], rcExtT[step + 1],
                nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
                synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
                fTmp, ivBuf, vStimCur, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
                neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
                mismatch, hasMm, gidlP, hasGidl,
                acAN, acAS, acBN, acBS, acG, acInvC,
                rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                iExtTmp, vRcBuf, dvCTmp, duRcTmp,
                pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
                spVgs, spOut, snVgs, snOut,
                sBus, rBus, dvBus, zAll, qoAll, qiAll,
                False, mCurCache, fSigCache,
            )
            maxDx = 0.0
            for i in range(nNeurons):
                for s in range(numStates):
                    resBuf[s] = Y[i, s] - adt * fTmp[i, s] - rhsAll[i, s]
                _luSolve8x8(mAll[i], pivAll[i], resBuf, dxBuf)
                for s in range(numStates):
                    dStep = dxBuf[s]
                    if dStep > 0.25:
                        dStep = 0.25
                    elif dStep < -0.25:
                        dStep = -0.25
                    Y[i, s] -= dStep
                    adx = abs(dStep)
                    if adx > maxDx:
                        maxDx = adx
            for k in range(mAc):
                if acInvC[k] > 0.0:
                    rcK = vC[k] - adt * dvCTmp[k] - rhsC[k]
                    dcK = rcK / (1.0 + adt * acG[k] * acInvC[k])
                    vC[k] -= dcK
                    adx = abs(dcK)
                    if adx > maxDx:
                        maxDx = adx
            for m in range(mRc):
                ruM = uRc[m] - adt * duRcTmp[m] - rhsRc[m]
                duM = ruM / (1.0 + adt * gRcTot[m] / rcCTot[m])
                uRc[m] -= duM
                adx = abs(duM)
                if adx > maxDx:
                    maxDx = adx
            if hasBus:
                for b in range(nBuses):
                    s0 = busOffsets[b]
                    s1 = busOffsets[b + 1]
                    cnt = s1 - s0
                    if cnt > 1:
                        vAvg = 0.0
                        for k in range(s0, s1):
                            vAvg += Y[busMembers[k], idxVout]
                        vAvg /= cnt
                        for k in range(s0, s1):
                            Y[busMembers[k], idxVout] = vAvg
            if maxDx < 1.0e-10:
                break

        # Exact Sheu-Hu charge-conservation step for M11 wordline fall below pinch-off
        if dynamicDram:
            for i in range(nNeurons):
                w0 = vWlT[step, i]
                w1 = vWlT[step + 1, i]
                if w1 < w0:
                    vPinch = Y[i, 7] + nmosP[1]
                    if vPinch < 0.36:
                        vPinch = 0.36
                    if 0.5 * (w0 + w1) < vPinch:
                        qInj = 4.55e-17 - 3.25e-17 * Y[i, 7]
                        if qInj < 1.0e-17:
                            qInj = 1.0e-17
                        Y[i, 7] += (qInj / (vPinch * cMatBatch[i, 7, 7])) * (w1 - w0)

    if recIdx < nRec:
        _evalNetworkRhsFastNb(
            Y, vC, uRc, extStimT[nSteps - 1], vBlT[nSteps - 1], vWlT[nSteps - 1],
            vBiasT[nSteps - 1], vddT[nSteps - 1], dvddDtT[nSteps - 1],
            acExtT[nSteps - 1], rcVrefT[nSteps - 1], rcExtT[nSteps - 1],
            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, hasSyn, hasBus, isSparseCmat,
            fN, ivBuf, vStim0, cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
            mismatch, hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
            iExt0, vRcBuf, dvCN, duRcN,
            pVg, pVd, pVdd, pOut, nVg, nVd, nVs, nOut,
            spVgs, spOut, snVgs, snOut,
            sBus, rBus, dvBus, zAll, qoAll, qiAll,
            False, mCurCache, fSigCache,
        )
        tRec[recIdx] = tGrid[nSteps - 1]
        for i in range(nNeurons):
            iRec[recIdx, i] = ivBuf[i]
            for s in range(numStates):
                yRec[recIdx, i, s] = Y[i, s]
        for m in range(mRc):
            vrcRec[recIdx, m] = vRcBuf[m]

    return tRec, yRec, iRec, vrcRec


@njit(cache=True, error_model="numpy", inline="never")
def _trbdf2LsInitWorkerNb(
    idx: int,
    K: int,
    step: int,
    doRec: bool,
    recIdx: int,
    adt: float,
    Y: np.ndarray,
    vStim0: np.ndarray,
    vStimCur: np.ndarray,
    vBlAll: np.ndarray,
    vWlAll: np.ndarray,
    vBiasAll: np.ndarray,
    vddAll: np.ndarray,
    dvddDtAll: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvAll: np.ndarray,
    cMatAll: np.ndarray,
    cVddAll: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExt0: np.ndarray,
    iExtTmp: np.ndarray,
    gSelf: np.ndarray,
    hasIExt: bool,
    mismatchAll: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    fN: np.ndarray,
    mAll: np.ndarray,
    pivAll: np.ndarray,
    blG: np.ndarray,
    wlG: np.ndarray,
    vbG: np.ndarray,
    vdG: np.ndarray,
    dvdG: np.ndarray,
    rhsAll: np.ndarray,
    yGCap: np.ndarray,
    yRecAll: np.ndarray,
    iRecAll: np.ndarray,
    mCurAll: np.ndarray,
    fSigAll: np.ndarray,
    fPertAll: np.ndarray,
    fTmpAll: np.ndarray,
    resAll: np.ndarray,
    dxAll: np.ndarray,
    maxDxN: np.ndarray,
) -> None:
    """Zero-allocation per-neuron initial RHS + recording + sparse FD Jacobian + LU + fused Stage-1 iter 0."""
    b = idx // K
    i = idx - b * K
    vs0 = vStim0[b, i]
    if vs0 < 0.0:
        vs0 = 0.0
    bl0 = vBlAll[b, step, i]
    wl0 = vWlAll[b, step, i]
    vb0 = vBiasAll[b, step, i]
    vd0 = vddAll[b, step, i]
    dvd0 = dvddDtAll[b, step, i]

    mCur = mCurAll[b, i]
    fSig = fSigAll[b, i]
    fPert = fPertAll[b, i]
    ciI = cInvAll[b, i]
    cmI = cMatAll[b, i]
    cvI = cVddAll[b, i]
    mmI = mismatchAll[b, i]

    iv = _larshNeuronRhsCachedNb(
        Y[b, i], vs0, bl0, wl0, vb0, vd0, dvd0,
        nmosP, pmosP, ciI, cmI, cvI,
        True, vt, gLeakDram, dynamicDram, fN[b, i],
        cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
        iExt0[b, i], hasIExt, mmI, hasMm, gidlP, hasGidl,
        True, mCur, fSig,
    )
    if doRec:
        iRecAll[b, recIdx, i] = iv
        for s in range(numStates):
            yRecAll[b, recIdx, i, s] = Y[b, i, s]

    _larshNeuronSparseFdJacNb(
        Y[b, i], fN[b, i], mCur, fSig, adt,
        vs0, bl0, wl0, vb0, vd0, dvd0,
        nmosP, pmosP, ciI, cmI, cvI,
        vt, gLeakDram, dynamicDram, cRingOdCoeff,
        cTriodeP, cTriodeN, cInvP, cInvN,
        iExt0[b, i], gSelf[b, i], hasIExt, mmI, hasMm, gidlP, hasGidl,
        mAll[b, i], fPert,
    )
    _luFactor8x8(mAll[b, i], pivAll[b, i])

    blg = bl0 + _trbdf2Gamma * (vBlAll[b, step + 1, i] - bl0)
    wlg = wl0 + _trbdf2Gamma * (vWlAll[b, step + 1, i] - wl0)
    vbg = vb0 + _trbdf2Gamma * (vBiasAll[b, step + 1, i] - vb0)
    vdg = vd0 + _trbdf2Gamma * (vddAll[b, step + 1, i] - vd0)
    dvdg = dvd0 + _trbdf2Gamma * (dvddDtAll[b, step + 1, i] - dvd0)
    blG[b, i] = blg
    wlG[b, i] = wlg
    vbG[b, i] = vbg
    vdG[b, i] = vdg
    dvdG[b, i] = dvdg
    for s in range(numStates):
        rhsAll[b, i, s] = Y[b, i, s] + adt * fN[b, i, s]
        yGCap[b, i, s] = Y[b, i, s]

    # Fused Stage-1 Newton iteration 0 while mAll/pivAll/cMat/cInv are L1-hot (0.0 ULP exact)
    vsG = vStimCur[b, i]
    if vsG < 0.0:
        vsG = 0.0
    fTmp = fTmpAll[b, i]
    resBuf = resAll[b, i]
    dxBuf = dxAll[b, i]
    _larshNeuronRhsCachedNb(
        yGCap[b, i], vsG, blg, wlg, vbg, vdg, dvdg,
        nmosP, pmosP, ciI, cmI, cvI, True,
        vt, gLeakDram, dynamicDram, fTmp,
        cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
        iExtTmp[b, i], hasIExt, mmI, hasMm, gidlP, hasGidl,
        False, fTmp, fTmp,
    )
    for s in range(numStates):
        resBuf[s] = yGCap[b, i, s] - adt * fTmp[s] - rhsAll[b, i, s]
    _luSolve8x8(mAll[b, i], pivAll[b, i], resBuf, dxBuf)
    mx = 0.0
    for s in range(numStates):
        dStep = dxBuf[s]
        if dStep > 0.25:
            dStep = 0.25
        elif dStep < -0.25:
            dStep = -0.25
        yGCap[b, i, s] -= dStep
        adx = abs(dStep)
        if adx > mx:
            mx = adx
    maxDxN[b, i] = mx


@njit(cache=True, error_model="numpy", inline="never")
def _trbdf2LsNewtonWorkerNb(
    idx: int,
    K: int,
    activeB: np.ndarray,
    isStage2: bool,
    stepP1: int,
    adt: float,
    yCur: np.ndarray,
    vStimCur: np.ndarray,
    blG: np.ndarray,
    wlG: np.ndarray,
    vbG: np.ndarray,
    vdG: np.ndarray,
    dvdG: np.ndarray,
    vBlAll: np.ndarray,
    vWlAll: np.ndarray,
    vBiasAll: np.ndarray,
    vddAll: np.ndarray,
    dvddDtAll: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvAll: np.ndarray,
    cMatAll: np.ndarray,
    cVddAll: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    cRingOdCoeff: float,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    iExtTmp: np.ndarray,
    hasIExt: bool,
    mismatchAll: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    mAll: np.ndarray,
    pivAll: np.ndarray,
    rhsAll: np.ndarray,
    maxDxN: np.ndarray,
    fTmpAll: np.ndarray,
    resAll: np.ndarray,
    dxAll: np.ndarray,
) -> None:
    """Zero-allocation per-neuron Newton RHS + LU solve + clamped update inside lockstep TR-BDF2."""
    b = idx // K
    i = idx - b * K
    if not activeB[b]:
        maxDxN[b, i] = 0.0
        return

    vsC = vStimCur[b, i]
    if vsC < 0.0:
        vsC = 0.0
    if isStage2:
        blC = vBlAll[b, stepP1, i]
        wlC = vWlAll[b, stepP1, i]
        vbC = vBiasAll[b, stepP1, i]
        vdC = vddAll[b, stepP1, i]
        dvdC = dvddDtAll[b, stepP1, i]
    else:
        blC = blG[b, i]
        wlC = wlG[b, i]
        vbC = vbG[b, i]
        vdC = vdG[b, i]
        dvdC = dvdG[b, i]

    fTmp = fTmpAll[b, i]
    resBuf = resAll[b, i]
    dxBuf = dxAll[b, i]

    _larshNeuronRhsCachedNb(
        yCur[b, i], vsC, blC, wlC, vbC, vdC, dvdC,
        nmosP, pmosP, cInvAll[b, i], cMatAll[b, i], cVddAll[b, i], True,
        vt, gLeakDram, dynamicDram, fTmp,
        cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
        iExtTmp[b, i], hasIExt, mismatchAll[b, i], hasMm, gidlP, hasGidl,
        False, fTmp, fTmp,
    )
    for s in range(numStates):
        resBuf[s] = yCur[b, i, s] - adt * fTmp[s] - rhsAll[b, i, s]
    _luSolve8x8(mAll[b, i], pivAll[b, i], resBuf, dxBuf)
    mx = 0.0
    for s in range(numStates):
        dStep = dxBuf[s]
        if dStep > 0.25:
            dStep = 0.25
        elif dStep < -0.25:
            dStep = -0.25
        yCur[b, i, s] -= dStep
        adx = abs(dStep)
        if adx > mx:
            mx = adx
    maxDxN[b, i] = mx


@njit(parallel=True, cache=True, error_model="numpy")
def _trbdf2LsDispatchInitNb(
    BK: int, K: int, step: int, doRec: bool, recIdx: int, adt: float,
    Y: np.ndarray, vStim0: np.ndarray, vStimCur: np.ndarray,
    vBlAll: np.ndarray, vWlAll: np.ndarray, vBiasAll: np.ndarray,
    vddAll: np.ndarray, dvddDtAll: np.ndarray, nmosP: np.ndarray, pmosP: np.ndarray,
    cInvAll: np.ndarray, cMatAll: np.ndarray, cVddAll: np.ndarray,
    vt: float, gLeakDram: float, dynamicDram: bool, cRingOdCoeff: float,
    cTriodeP: float, cTriodeN: float, cInvP: float, cInvN: float,
    iExt0: np.ndarray, iExtTmp: np.ndarray, gSelf: np.ndarray, hasIExt: bool,
    mismatchAll: np.ndarray, hasMm: bool, gidlP: np.ndarray, hasGidl: bool,
    fN: np.ndarray, mAll: np.ndarray, pivAll: np.ndarray,
    blG: np.ndarray, wlG: np.ndarray, vbG: np.ndarray,
    vdG: np.ndarray, dvdG: np.ndarray, rhsAll: np.ndarray, yGCap: np.ndarray,
    yRecAll: np.ndarray, iRecAll: np.ndarray,
    mCurAll: np.ndarray, fSigAll: np.ndarray, fPertAll: np.ndarray,
    fTmpAll: np.ndarray, resAll: np.ndarray, dxAll: np.ndarray, maxDxN: np.ndarray,
) -> None:
    for idx in prange(BK):
        _trbdf2LsInitWorkerNb(
            idx, K, step, doRec, recIdx, adt, Y, vStim0, vStimCur,
            vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll, nmosP, pmosP,
            cInvAll, cMatAll, cVddAll, vt, gLeakDram, dynamicDram,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            iExt0, iExtTmp, gSelf, hasIExt, mismatchAll, hasMm, gidlP, hasGidl,
            fN, mAll, pivAll, blG, wlG, vbG, vdG, dvdG,
            rhsAll, yGCap, yRecAll, iRecAll, mCurAll, fSigAll, fPertAll,
            fTmpAll, resAll, dxAll, maxDxN,
        )


@njit(parallel=True, cache=True, error_model="numpy")
def _trbdf2LsDispatchNewtonNb(
    BK: int, K: int, activeB: np.ndarray, isStage2: bool, stepP1: int, adt: float,
    yCur: np.ndarray, vStimCur: np.ndarray,
    blG: np.ndarray, wlG: np.ndarray, vbG: np.ndarray, vdG: np.ndarray, dvdG: np.ndarray,
    vBlAll: np.ndarray, vWlAll: np.ndarray, vBiasAll: np.ndarray,
    vddAll: np.ndarray, dvddDtAll: np.ndarray, nmosP: np.ndarray, pmosP: np.ndarray,
    cInvAll: np.ndarray, cMatAll: np.ndarray, cVddAll: np.ndarray,
    vt: float, gLeakDram: float, dynamicDram: bool, cRingOdCoeff: float,
    cTriodeP: float, cTriodeN: float, cInvP: float, cInvN: float,
    iExtTmp: np.ndarray, hasIExt: bool, mismatchAll: np.ndarray, hasMm: bool,
    gidlP: np.ndarray, hasGidl: bool, mAll: np.ndarray, pivAll: np.ndarray,
    rhsAll: np.ndarray, maxDxN: np.ndarray,
    fTmpAll: np.ndarray, resAll: np.ndarray, dxAll: np.ndarray,
) -> None:
    for idx in prange(BK):
        _trbdf2LsNewtonWorkerNb(
            idx, K, activeB, isStage2, stepP1, adt, yCur, vStimCur,
            blG, wlG, vbG, vdG, dvdG,
            vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll, nmosP, pmosP,
            cInvAll, cMatAll, cVddAll, vt, gLeakDram, dynamicDram,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            iExtTmp, hasIExt, mismatchAll, hasMm, gidlP, hasGidl,
            mAll, pivAll, rhsAll, maxDxN, fTmpAll, resAll, dxAll,
        )


@njit(cache=True, error_model="numpy", inline="never")
def _solveTrbdf2ReplicasLockstepNb(
    y0All: np.ndarray,
    tGrid: np.ndarray,
    extStimAll: np.ndarray,
    vBlAll: np.ndarray,
    vWlAll: np.ndarray,
    vBiasAll: np.ndarray,
    vddAll: np.ndarray,
    dvddDtAll: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvAll: np.ndarray,
    cVddAll: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatAll: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatchAll: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acGAll: np.ndarray,
    acInvC: np.ndarray,
    acVc0All: np.ndarray,
    acExtAll: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcVrefAll: np.ndarray,
    rcU0All: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    rcExtAll: np.ndarray,
    neuronRcIn: np.ndarray,
    tRec: np.ndarray,
    yRecAll: np.ndarray,
    iRecAll: np.ndarray,
    vrcRecAll: np.ndarray,
) -> None:
    """
    Bit-exact (0.0 ULP) lockstep neuron-parallel TR-BDF2 solver for B < 8 coupled
    non-bus circuits with large total neuron count B*K >= 32 (e.g. 64/144-spin Ising MRF).
    Saturates all 32 threads while preserving independent per-replica Newton early-exit.
    """
    B = y0All.shape[0]
    K = y0All.shape[1]
    BK = B * K
    nSteps = tGrid.shape[0]
    nRec = tRec.shape[0]
    hasSyn = synSrc.shape[0] > 0
    mAc = acGAll.shape[1]
    mRc = rcCTot.shape[0]
    hasAc = mAc > 0
    hasRc = mRc > 0
    hasIExt = hasAc or hasRc
    nAcExt = acExtAll.shape[2]
    nRcExt = rcExtAll.shape[2]

    Y = y0All.copy()
    yGCap = np.empty_like(Y)
    fN = np.empty_like(Y)
    rhsAll = np.empty_like(Y)
    vStim0 = np.empty((B, K), dtype=np.float64)
    vStimCur = np.empty((B, K), dtype=np.float64)
    extG = np.empty((B, K), dtype=np.float64)
    blG = np.empty((B, K), dtype=np.float64)
    wlG = np.empty((B, K), dtype=np.float64)
    vbG = np.empty((B, K), dtype=np.float64)
    vdG = np.empty((B, K), dtype=np.float64)
    dvdG = np.empty((B, K), dtype=np.float64)

    vC = acVc0All.copy()
    vCG = np.empty_like(vC)
    dvCN = np.empty_like(vC)
    dvCTmp = np.empty_like(vC)
    rhsC = np.empty_like(vC)
    acExtG = np.empty((B, nAcExt), dtype=np.float64)

    uRc = rcU0All.copy()
    uRcG = np.empty_like(uRc)
    duRcN = np.empty_like(uRc)
    duRcTmp = np.empty_like(uRc)
    rhsRc = np.empty_like(uRc)
    vRcBuf = np.empty((B, mRc), dtype=np.float64)
    rcVrefG = np.empty((B, mRc), dtype=np.float64)
    rcExtG = np.empty((B, nRcExt), dtype=np.float64)

    iExt0 = np.zeros((B, K, numStates), dtype=np.float64)
    iExtTmp = np.zeros((B, K, numStates), dtype=np.float64)
    gSelf = np.zeros((B, K, numStates), dtype=np.float64)
    gRcTot = np.zeros(mRc, dtype=np.float64)

    if hasAc:
        for b in range(B):
            for k in range(mAc):
                gk = acGAll[b, k]
                an = acAN[k]
                bn = acBN[k]
                if an >= 0:
                    gSelf[b, an, acAS[k]] += gk
                if bn >= 0:
                    gSelf[b, bn, acBS[k]] += gk
    if hasRc:
        for m in range(mRc):
            gRcTot[m] = rcGRef[m]
        for e in range(rcEDst.shape[0]):
            ge = rcEG[e]
            if ge > 0.0:
                dst = rcEDst[e]
                gRcTot[dst] += ge
                kd = rcEKind[e]
                sn = rcESrcN[e]
                if kd == 0:
                    for b in range(B):
                        gSelf[b, sn, rcESrcS[e]] += ge
                elif kd == 1:
                    gRcTot[sn] += ge

    mAll = np.empty((B, K, numStates, numStates), dtype=np.float64)
    pivAll = np.empty((B, K, numStates), dtype=np.int64)
    maxDxN = np.empty((B, K), dtype=np.float64)
    activeB = np.ones(B, dtype=np.bool_)
    mCurAll = np.empty((B, K, 13), dtype=np.float64)
    fSigAll = np.empty((B, K, 7), dtype=np.float64)
    fPertAll = np.empty((B, K, numStates), dtype=np.float64)
    fTmpAll = np.empty((B, K, numStates), dtype=np.float64)
    resAll = np.empty((B, K, numStates), dtype=np.float64)
    dxAll = np.empty((B, K, numStates), dtype=np.float64)

    recIdx = 0
    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        adt = _trbdf2A * dt
        doRec = (step % recordStride == 0)

        # Prep stimuli + passives at step
        for b in range(B):
            for i in range(K):
                vStim0[b, i] = extStimAll[b, step, i]
            if hasSyn:
                for e in range(synSrc.shape[0]):
                    vStim0[b, synDst[e]] += synW[e] * Y[b, synSrc[e], idxVout]
            if hasIExt:
                _evalPassivesNb(
                    Y[b], vC[b], uRc[b], acExtAll[b, step], rcVrefAll[b, step], rcExtAll[b, step],
                    acAN, acAS, acBN, acBS, acGAll[b], acInvC,
                    rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                    rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                    iExt0[b], vStim0[b], vRcBuf[b], dvCN[b], duRcN[b],
                )
            if doRec:
                for m in range(mRc):
                    vrcRecAll[b, recIdx, m] = vRcBuf[b, m]
            for j in range(nAcExt):
                acExtG[b, j] = acExtAll[b, step, j] + _trbdf2Gamma * (acExtAll[b, step + 1, j] - acExtAll[b, step, j])
            for k in range(mAc):
                rhsC[b, k] = vC[b, k] + adt * dvCN[b, k]
                vCG[b, k] = vC[b, k]
            for m in range(mRc):
                rcVrefG[b, m] = rcVrefAll[b, step, m] + _trbdf2Gamma * (rcVrefAll[b, step + 1, m] - rcVrefAll[b, step, m])
                rhsRc[b, m] = uRc[b, m] + adt * duRcN[b, m]
                uRcG[b, m] = uRc[b, m]
            for j in range(nRcExt):
                rcExtG[b, j] = rcExtAll[b, step, j] + _trbdf2Gamma * (rcExtAll[b, step + 1, j] - rcExtAll[b, step, j])
            # Precompute Stage-1 iter 0 stimuli & passives at (yGCap=Y, vCG=vC, uRcG=uRc)
            for i in range(K):
                egI = extStimAll[b, step, i] + _trbdf2Gamma * (extStimAll[b, step + 1, i] - extStimAll[b, step, i])
                extG[b, i] = egI
                vStimCur[b, i] = egI
            if hasSyn:
                for e in range(synSrc.shape[0]):
                    vStimCur[b, synDst[e]] += synW[e] * Y[b, synSrc[e], idxVout]
            if hasIExt:
                _evalPassivesNb(
                    Y[b], vCG[b], uRcG[b], acExtG[b], rcVrefG[b], rcExtG[b],
                    acAN, acAS, acBN, acBS, acGAll[b], acInvC,
                    rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                    rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                    iExtTmp[b], vStimCur[b], vRcBuf[b], dvCTmp[b], duRcTmp[b],
                )

        _trbdf2LsDispatchInitNb(
            BK, K, step, doRec, recIdx, adt, Y, vStim0, vStimCur,
            vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll, nmosP, pmosP,
            cInvAll, cMatAll, cVddAll, vt, gLeakDram, dynamicDram,
            cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
            iExt0, iExtTmp, gSelf, hasIExt, mismatchAll, hasMm, gidlP, hasGidl,
            fN, mAll, pivAll, blG, wlG, vbG, vdG, dvdG,
            rhsAll, yGCap, yRecAll, iRecAll, mCurAll, fSigAll, fPertAll,
            fTmpAll, resAll, dxAll, maxDxN,
        )
        if doRec:
            recIdx += 1

        # Complete Stage-1 Newton iter 0 (passives + convergence check)
        allDone = True
        for b in range(B):
            mx = 0.0
            for i in range(K):
                v = maxDxN[b, i]
                if v > mx:
                    mx = v
            for k in range(mAc):
                if acInvC[k] > 0.0:
                    rcK = vCG[b, k] - adt * dvCTmp[b, k] - rhsC[b, k]
                    dcK = rcK / (1.0 + adt * acGAll[b, k] * acInvC[k])
                    vCG[b, k] -= dcK
                    adx = abs(dcK)
                    if adx > mx:
                        mx = adx
            for m in range(mRc):
                ruM = uRcG[b, m] - adt * duRcTmp[b, m] - rhsRc[b, m]
                duM = ruM / (1.0 + adt * gRcTot[m] / rcCTot[m])
                uRcG[b, m] -= duM
                adx = abs(duM)
                if adx > mx:
                    mx = adx
            if mx < 1.0e-10:
                activeB[b] = False
            else:
                activeB[b] = True
                allDone = False

        # Stage 1 Newton iterations 1..11
        if not allDone:
            for _it in range(1, 12):
                anyAct = False
                for b in range(B):
                    if not activeB[b]:
                        continue
                    anyAct = True
                    for i in range(K):
                        vStimCur[b, i] = extG[b, i]
                    if hasSyn:
                        for e in range(synSrc.shape[0]):
                            vStimCur[b, synDst[e]] += synW[e] * yGCap[b, synSrc[e], idxVout]
                    if hasIExt:
                        _evalPassivesNb(
                            yGCap[b], vCG[b], uRcG[b], acExtG[b], rcVrefG[b], rcExtG[b],
                            acAN, acAS, acBN, acBS, acGAll[b], acInvC,
                            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                            rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                            iExtTmp[b], vStimCur[b], vRcBuf[b], dvCTmp[b], duRcTmp[b],
                        )
                if not anyAct:
                    break
                _trbdf2LsDispatchNewtonNb(
                    BK, K, activeB, False, step + 1, adt, yGCap, vStimCur,
                    blG, wlG, vbG, vdG, dvdG,
                    vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll, nmosP, pmosP,
                    cInvAll, cMatAll, cVddAll, vt, gLeakDram, dynamicDram,
                    cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                    iExtTmp, hasIExt, mismatchAll, hasMm, gidlP, hasGidl,
                    mAll, pivAll, rhsAll, maxDxN, fTmpAll, resAll, dxAll,
                )
                allDone = True
                for b in range(B):
                    if not activeB[b]:
                        continue
                    mx = 0.0
                    for i in range(K):
                        v = maxDxN[b, i]
                        if v > mx:
                            mx = v
                    for k in range(mAc):
                        if acInvC[k] > 0.0:
                            rcK = vCG[b, k] - adt * dvCTmp[b, k] - rhsC[b, k]
                            dcK = rcK / (1.0 + adt * acGAll[b, k] * acInvC[k])
                            vCG[b, k] -= dcK
                            adx = abs(dcK)
                            if adx > mx:
                                mx = adx
                    for m in range(mRc):
                        ruM = uRcG[b, m] - adt * duRcTmp[b, m] - rhsRc[b, m]
                        duM = ruM / (1.0 + adt * gRcTot[m] / rcCTot[m])
                        uRcG[b, m] -= duM
                        adx = abs(duM)
                        if adx > mx:
                            mx = adx
                    if mx < 1.0e-10:
                        activeB[b] = False
                    else:
                        allDone = False
                if allDone:
                    break

        # Stage 2 BDF2
        for b in range(B):
            activeB[b] = True
            for i in range(K):
                for s in range(numStates):
                    rhsAll[b, i, s] = _trbdf2Cg * yGCap[b, i, s] + _trbdf2Cn * Y[b, i, s]
                    Y[b, i, s] = yGCap[b, i, s]
            for k in range(mAc):
                rhsC[b, k] = _trbdf2Cg * vCG[b, k] + _trbdf2Cn * vC[b, k]
                vC[b, k] = vCG[b, k]
            for m in range(mRc):
                rhsRc[b, m] = _trbdf2Cg * uRcG[b, m] + _trbdf2Cn * uRc[b, m]
                uRc[b, m] = uRcG[b, m]

        for _it in range(12):
            anyAct = False
            for b in range(B):
                if not activeB[b]:
                    continue
                anyAct = True
                for i in range(K):
                    vStimCur[b, i] = extStimAll[b, step + 1, i]
                if hasSyn:
                    for e in range(synSrc.shape[0]):
                        vStimCur[b, synDst[e]] += synW[e] * Y[b, synSrc[e], idxVout]
                if hasIExt:
                    _evalPassivesNb(
                        Y[b], vC[b], uRc[b], acExtAll[b, step + 1], rcVrefAll[b, step + 1], rcExtAll[b, step + 1],
                        acAN, acAS, acBN, acBS, acGAll[b], acInvC,
                        rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                        rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                        iExtTmp[b], vStimCur[b], vRcBuf[b], dvCTmp[b], duRcTmp[b],
                    )
            if not anyAct:
                break
            _trbdf2LsDispatchNewtonNb(
                BK, K, activeB, True, step + 1, adt, Y, vStimCur,
                blG, wlG, vbG, vdG, dvdG,
                vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll, nmosP, pmosP,
                cInvAll, cMatAll, cVddAll, vt, gLeakDram, dynamicDram,
                cRingOdCoeff, cTriodeP, cTriodeN, cInvP, cInvN,
                iExtTmp, hasIExt, mismatchAll, hasMm, gidlP, hasGidl,
                mAll, pivAll, rhsAll, maxDxN, fTmpAll, resAll, dxAll,
            )
            allDone = True
            for b in range(B):
                if not activeB[b]:
                    continue
                mx = 0.0
                for i in range(K):
                    v = maxDxN[b, i]
                    if v > mx:
                        mx = v
                for k in range(mAc):
                    if acInvC[k] > 0.0:
                        rcK = vC[b, k] - adt * dvCTmp[b, k] - rhsC[b, k]
                        dcK = rcK / (1.0 + adt * acGAll[b, k] * acInvC[k])
                        vC[b, k] -= dcK
                        adx = abs(dcK)
                        if adx > mx:
                            mx = adx
                for m in range(mRc):
                    ruM = uRc[b, m] - adt * duRcTmp[b, m] - rhsRc[b, m]
                    duM = ruM / (1.0 + adt * gRcTot[m] / rcCTot[m])
                    uRc[b, m] -= duM
                    adx = abs(duM)
                    if adx > mx:
                        mx = adx
                if mx < 1.0e-10:
                    activeB[b] = False
                else:
                    allDone = False
            if allDone:
                break

        if dynamicDram:
            for b in range(B):
                for i in range(K):
                    w0 = vWlAll[b, step, i]
                    w1 = vWlAll[b, step + 1, i]
                    if w1 < w0:
                        vPinch = Y[b, i, 7] + nmosP[1]
                        if vPinch < 0.36:
                            vPinch = 0.36
                        if 0.5 * (w0 + w1) < vPinch:
                            qInj = 4.55e-17 - 3.25e-17 * Y[b, i, 7]
                            if qInj < 1.0e-17:
                                qInj = 1.0e-17
                            Y[b, i, 7] += (qInj / (vPinch * cMatAll[b, i, 7, 7])) * (w1 - w0)

    if recIdx < nRec:
        last = nSteps - 1
        for b in range(B):
            for i in range(K):
                vStim0[b, i] = extStimAll[b, last, i]
            if hasSyn:
                for e in range(synSrc.shape[0]):
                    vStim0[b, synDst[e]] += synW[e] * Y[b, synSrc[e], idxVout]
            if hasIExt:
                _evalPassivesNb(
                    Y[b], vC[b], uRc[b], acExtAll[b, last], rcVrefAll[b, last], rcExtAll[b, last],
                    acAN, acAS, acBN, acBS, acGAll[b], acInvC,
                    rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
                    rcEG, rcECRatio, neuronRcIn, hasAc, hasRc,
                    iExt0[b], vStim0[b], vRcBuf[b], dvCN[b], duRcN[b],
                )
            for i in range(K):
                vsL = vStim0[b, i]
                if vsL < 0.0:
                    vsL = 0.0
                iv = _larshNeuronRhsCoreNb(
                    Y[b, i], vsL, vBlAll[b, last, i], vWlAll[b, last, i],
                    vBiasAll[b, last, i], vddAll[b, last, i], dvddDtAll[b, last, i],
                    nmosP, pmosP, cInvAll[b, i], cVddAll[b, i],
                    vt, gLeakDram, dynamicDram, fN[b, i],
                    cRingOdCoeff, cMatAll[b, i], True, cTriodeP, cTriodeN, cInvP, cInvN,
                    iExt0[b, i], hasIExt, mismatchAll[b, i], hasMm, gidlP, hasGidl,
                )
                iRecAll[b, recIdx, i] = iv
                for s in range(numStates):
                    yRecAll[b, recIdx, i, s] = Y[b, i, s]
            for m in range(mRc):
                vrcRecAll[b, recIdx, m] = vRcBuf[b, m]


@njit(cache=True, error_model="numpy")
def solveTrbdf2Numba(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10Base: np.ndarray,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acG: np.ndarray,
    acInvC: np.ndarray,
    acVc0: np.ndarray,
    acExtT: np.ndarray,
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcVrefT: np.ndarray,
    rcU0: np.ndarray,
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    rcExtT: np.ndarray,
    neuronRcIn: np.ndarray,
):
    """L-stable TR-BDF2 solver for a coupled multi-neuron circuit in Numba."""
    return _solveTrbdf2CoreNb(
        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
        nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram,
        synSrc, synDst, synW, busMembers, busOffsets, recordStride,
        cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN,
        neuronOutBus, neuronInBus, cM10Base, cInvP, cInvN,
        mismatch, hasMm, gidlP, hasGidl,
        acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
        rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
        rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
    )


@njit(parallel=True, cache=True, error_model="numpy")
def _trbdf2OuterReplicasNb(
    B: int,
    y0All: np.ndarray, tGrid: np.ndarray, extStimAll: np.ndarray,
    vBlAll: np.ndarray, vWlAll: np.ndarray, vBiasAll: np.ndarray,
    vddAll: np.ndarray, dvddDtAll: np.ndarray, nmosP: np.ndarray, pmosP: np.ndarray,
    cInvAll: np.ndarray, cVddAll: np.ndarray, vt: float, gLeakDram: float,
    dynamicDram: bool, synSrc: np.ndarray, synDst: np.ndarray, synW: np.ndarray,
    busMembers: np.ndarray, busOffsets: np.ndarray, recordStride: int,
    cRingOdCoeff: float, cMatAll: np.ndarray, cTriodeP: float, cTriodeN: float,
    neuronOutBus: np.ndarray, neuronInBus: np.ndarray, cM10All: np.ndarray,
    cInvP: float, cInvN: float, mismatchAll: np.ndarray, hasMm: bool,
    gidlP: np.ndarray, hasGidl: bool,
    acAN: np.ndarray, acAS: np.ndarray, acBN: np.ndarray, acBS: np.ndarray,
    acGAll: np.ndarray, acInvC: np.ndarray, acVc0All: np.ndarray, acExtAll: np.ndarray,
    rcCTot: np.ndarray, rcGRef: np.ndarray, rcVrefAll: np.ndarray, rcU0All: np.ndarray,
    rcEDst: np.ndarray, rcEKind: np.ndarray, rcESrcN: np.ndarray, rcESrcS: np.ndarray,
    rcEG: np.ndarray, rcECRatio: np.ndarray, rcExtAll: np.ndarray, neuronRcIn: np.ndarray,
    yRecAll: np.ndarray, iRecAll: np.ndarray, vrcRecAll: np.ndarray,
) -> None:
    for b in prange(B):
        _, yB, iB, vrcB = _solveTrbdf2CoreNb(
            y0All[b], tGrid, extStimAll[b], vBlAll[b], vWlAll[b],
            vBiasAll[b], vddAll[b], dvddDtAll[b],
            nmosP, pmosP, cInvAll[b], cVddAll[b], vt, gLeakDram, dynamicDram,
            synSrc, synDst, synW, busMembers, busOffsets, recordStride,
            cRingOdCoeff, cMatAll[b], cTriodeP, cTriodeN,
            neuronOutBus, neuronInBus, cM10All[b], cInvP, cInvN,
            mismatchAll[b], hasMm, gidlP, hasGidl,
            acAN, acAS, acBN, acBS, acGAll[b], acInvC, acVc0All[b], acExtAll[b],
            rcCTot, rcGRef, rcVrefAll[b], rcU0All[b], rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtAll[b], neuronRcIn,
        )
        yRecAll[b] = yB
        iRecAll[b] = iB
        vrcRecAll[b] = vrcB


@njit(cache=True, error_model="numpy")
def solveTrbdf2ReplicasNumbaParallel(
    y0All: np.ndarray,           # [B, K, 8]
    tGrid: np.ndarray,           # [nSteps]
    extStimAll: np.ndarray,     # [B, nSteps, K]
    vBlAll: np.ndarray,         # [B, nSteps, K]
    vWlAll: np.ndarray,         # [B, nSteps, K]
    vBiasAll: np.ndarray,       # [B, nSteps, K]
    vddAll: np.ndarray,          # [B, nSteps, K]
    dvddDtAll: np.ndarray,      # [B, nSteps, K]
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvAll: np.ndarray,        # [B, K, 8, 8]
    cVddAll: np.ndarray,        # [B, K, 8]
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    busMembers: np.ndarray,
    busOffsets: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatAll: np.ndarray,        # [B, K, 8, 8]
    cTriodeP: float,
    cTriodeN: float,
    neuronOutBus: np.ndarray,
    neuronInBus: np.ndarray,
    cM10All: np.ndarray,        # [B, K, 2]
    cInvP: float,
    cInvN: float,
    mismatchAll: np.ndarray,     # [B, K, 8]
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acGAll: np.ndarray,         # [B, mAcCap]
    acInvC: np.ndarray,
    acVc0All: np.ndarray,       # [B, mAcCap]
    acExtAll: np.ndarray,       # [B, nSteps, nAcExtCap]
    rcCTot: np.ndarray,
    rcGRef: np.ndarray,
    rcVrefAll: np.ndarray,      # [B, nSteps, mRcCap]
    rcU0All: np.ndarray,        # [B, mRcCap]
    rcEDst: np.ndarray,
    rcEKind: np.ndarray,
    rcESrcN: np.ndarray,
    rcESrcS: np.ndarray,
    rcEG: np.ndarray,
    rcECRatio: np.ndarray,
    rcExtAll: np.ndarray,       # [B, nSteps, nRcExtCap]
    neuronRcIn: np.ndarray,
):
    """
    Multi-core parallel L-stable TR-BDF2 solver for B independent replicas of a
    coupled K-neuron circuit (e.g., 30 Monte Carlo chips, multi-seed Ising, or mini-batches).
    Uses replica-level ``prange(B)`` when B >= 8, and bit-exact lockstep neuron-level
    ``prange(B * K)`` when B < 8 and B * K >= 32 (non-bus) to saturate all 32 CPU threads.
    """
    B = y0All.shape[0]
    K = y0All.shape[1]
    nSteps = tGrid.shape[0]
    nRec = (nSteps - 1) // recordStride + 1
    mRc = rcCTot.shape[0]

    tRec = np.empty(nRec, dtype=np.float64)
    for r in range(nRec):
        idx = r * recordStride
        if idx >= nSteps:
            idx = nSteps - 1
        tRec[r] = tGrid[idx]

    yRecAll = np.empty((B, nRec, K, numStates), dtype=np.float64)
    iRecAll = np.empty((B, nRec, K), dtype=np.float64)
    vrcRecAll = np.empty((B, nRec, mRc), dtype=np.float64)

    hasBus = (busOffsets.shape[0] - 1) > 0
    if (not hasBus) and (B <= 4) and (B * K >= 32):
        allSparse = True
        for b in range(B):
            for i in range(K):
                if not _isLarshSparseCmatNb(cMatAll[b, i]):
                    allSparse = False
                    break
            if not allSparse:
                break
        if allSparse:
            _solveTrbdf2ReplicasLockstepNb(
                y0All, tGrid, extStimAll, vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll,
                nmosP, pmosP, cInvAll, cVddAll, vt, gLeakDram, dynamicDram,
                synSrc, synDst, synW, recordStride, cRingOdCoeff, cMatAll,
                cTriodeP, cTriodeN, cInvP, cInvN, mismatchAll, hasMm, gidlP, hasGidl,
                acAN, acAS, acBN, acBS, acGAll, acInvC, acVc0All, acExtAll,
                rcCTot, rcGRef, rcVrefAll, rcU0All, rcEDst, rcEKind,
                rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtAll, neuronRcIn,
                tRec, yRecAll, iRecAll, vrcRecAll,
            )
            return tRec, yRecAll, iRecAll, vrcRecAll

    _trbdf2OuterReplicasNb(
        B, y0All, tGrid, extStimAll, vBlAll, vWlAll, vBiasAll, vddAll, dvddDtAll,
        nmosP, pmosP, cInvAll, cVddAll, vt, gLeakDram, dynamicDram,
        synSrc, synDst, synW, busMembers, busOffsets, recordStride,
        cRingOdCoeff, cMatAll, cTriodeP, cTriodeN,
        neuronOutBus, neuronInBus, cM10All, cInvP, cInvN,
        mismatchAll, hasMm, gidlP, hasGidl,
        acAN, acAS, acBN, acBS, acGAll, acInvC, acVc0All, acExtAll,
        rcCTot, rcGRef, rcVrefAll, rcU0All, rcEDst, rcEKind,
        rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtAll, neuronRcIn,
        yRecAll, iRecAll, vrcRecAll,
    )

    return tRec, yRecAll, iRecAll, vrcRecAll


# NumPy vectorized RK4 and TR-BDF2 solvers

def solveRk4Numpy(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    wSyn: np.ndarray | None = None,
    busGroups: list[np.ndarray] | None = None,
    recordStride: int = 1,
    cRingOdCoeff: float = 0.0,
    cMatBatch: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus: np.ndarray | None = None,
    neuronInBus: np.ndarray | None = None,
    cM10Base: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
    passivePack: tuple | None = None,
):
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1

    if passivePack is not None:
        (
            acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
            rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
        ) = passivePack
    else:
        acAN = acAS = acBN = acBS = np.empty(0, dtype=np.int64)
        acG = acInvC = acVc0 = np.empty(0, dtype=np.float64)
        acExtT = np.empty((nSteps, 0), dtype=np.float64)
        rcCTot = rcGRef = rcU0 = np.empty(0, dtype=np.float64)
        rcVrefT = np.empty((nSteps, 0), dtype=np.float64)
        rcEDst = rcEKind = rcESrcN = rcESrcS = np.empty(0, dtype=np.int64)
        rcEG = rcECRatio = np.empty(0, dtype=np.float64)
        rcExtT = np.empty((nSteps, 0), dtype=np.float64)
        neuronRcIn = np.full(nNeurons, -1, dtype=np.int64)

    mRc = rcCTot.shape[0]
    tRec = np.empty(nRec, dtype=np.float64)
    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)
    vrcRec = np.empty((nRec, mRc), dtype=np.float64)

    def rhs(yCur, vcCur, urcCur, extS, blS, wlS, vbS, vdS, dvdS, acE, rcVr, rcE):
        vs = extS.copy() if wSyn is None else extS + wSyn @ yCur[:, idxVout]
        iExt, vsAdd, vRc, dvC, duRc = _evalPassivesNumpy(
            yCur, vcCur, urcCur, acE, rcVr, rcE,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn,
        )
        vs = np.maximum(vs + vsAdd, 0.0)
        dY, iv = larshOdeRhsNumpyBus(
            yCur, vs, blS, wlS, vbS, vdS, nmosP, pmosP,
            cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram, busGroups,
            cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN, cInvP, cInvN,
            neuronOutBus, neuronInBus, cM10Base, dvdS, iExt, mismatch, gidlP,
        )
        return dY, iv, vRc, dvC, duRc

    Y = y0.copy()
    vC = acVc0.copy()
    uRc = rcU0.copy()
    recIdx = 0

    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        k1, iv1, vrc1, kc1, kr1 = rhs(
            Y, vC, uRc, extStimT[step], vBlT[step], vWlT[step],
            vBiasT[step], vddT[step], dvddDtT[step],
            acExtT[step], rcVrefT[step], rcExtT[step],
        )
        if step % recordStride == 0:
            tRec[recIdx] = tGrid[step]
            yRec[recIdx] = Y
            iRec[recIdx] = iv1
            if mRc > 0:
                vrcRec[recIdx] = vrc1
            recIdx += 1

        extM = 0.5 * (extStimT[step] + extStimT[step + 1])
        blM = 0.5 * (vBlT[step] + vBlT[step + 1])
        wlM = 0.5 * (vWlT[step] + vWlT[step + 1])
        vbM = 0.5 * (vBiasT[step] + vBiasT[step + 1])
        vdM = 0.5 * (vddT[step] + vddT[step + 1])
        dvdM = 0.5 * (dvddDtT[step] + dvddDtT[step + 1])
        aceM = 0.5 * (acExtT[step] + acExtT[step + 1])
        rcvrM = 0.5 * (rcVrefT[step] + rcVrefT[step + 1])
        rceM = 0.5 * (rcExtT[step] + rcExtT[step + 1])

        k2, _, _, kc2, kr2 = rhs(Y + 0.5 * dt * k1, vC + 0.5 * dt * kc1, uRc + 0.5 * dt * kr1, extM, blM, wlM, vbM, vdM, dvdM, aceM, rcvrM, rceM)
        k3, _, _, kc3, kr3 = rhs(Y + 0.5 * dt * k2, vC + 0.5 * dt * kc2, uRc + 0.5 * dt * kr2, extM, blM, wlM, vbM, vdM, dvdM, aceM, rcvrM, rceM)
        k4, _, _, kc4, kr4 = rhs(
            Y + dt * k3, vC + dt * kc3, uRc + dt * kr3,
            extStimT[step + 1], vBlT[step + 1], vWlT[step + 1],
            vBiasT[step + 1], vddT[step + 1], dvddDtT[step + 1],
            acExtT[step + 1], rcVrefT[step + 1], rcExtT[step + 1],
        )
        Y = Y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        vC = vC + (dt / 6.0) * (kc1 + 2.0 * kc2 + 2.0 * kc3 + kc4)
        uRc = uRc + (dt / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)

    if recIdx < nRec:
        _, ivEnd, vrcEnd, _, _ = rhs(
            Y, vC, uRc, extStimT[-1], vBlT[-1], vWlT[-1],
            vBiasT[-1], vddT[-1], dvddDtT[-1],
            acExtT[-1], rcVrefT[-1], rcExtT[-1],
        )
        tRec[recIdx] = tGrid[-1]
        yRec[recIdx] = Y
        iRec[recIdx] = ivEnd
        if mRc > 0:
            vrcRec[recIdx] = vrcEnd

    return tRec, yRec, iRec, vrcRec


def solveTrbdf2Numpy(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    wSyn: np.ndarray | None = None,
    busGroups: list[np.ndarray] | None = None,
    recordStride: int = 1,
    cRingOdCoeff: float = 0.0,
    cMatBatch: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus: np.ndarray | None = None,
    neuronInBus: np.ndarray | None = None,
    cM10Base: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
    passivePack: tuple | None = None,
):
    """Vectorized NumPy L-stable TR-BDF2 reference solver (exact parity with Numba)."""
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1

    if passivePack is not None:
        (
            acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
            rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
        ) = passivePack
    else:
        acAN = acAS = acBN = acBS = np.empty(0, dtype=np.int64)
        acG = acInvC = acVc0 = np.empty(0, dtype=np.float64)
        acExtT = np.empty((nSteps, 0), dtype=np.float64)
        rcCTot = rcGRef = rcU0 = np.empty(0, dtype=np.float64)
        rcVrefT = np.empty((nSteps, 0), dtype=np.float64)
        rcEDst = rcEKind = rcESrcN = rcESrcS = np.empty(0, dtype=np.int64)
        rcEG = rcECRatio = np.empty(0, dtype=np.float64)
        rcExtT = np.empty((nSteps, 0), dtype=np.float64)
        neuronRcIn = np.full(nNeurons, -1, dtype=np.int64)

    mAc = acG.shape[0]
    mRc = rcCTot.shape[0]
    gRcTot = rcGRef.copy()
    for e in range(rcEDst.shape[0]):
        if rcEG[e] > 0.0:
            gRcTot[int(rcEDst[e])] += rcEG[e]
            if int(rcEKind[e]) == 1:
                gRcTot[int(rcESrcN[e])] += rcEG[e]

    tRec = np.empty(nRec, dtype=np.float64)
    yRec = np.empty((nRec, nNeurons, numStates), dtype=np.float64)
    iRec = np.empty((nRec, nNeurons), dtype=np.float64)
    vrcRec = np.empty((nRec, mRc), dtype=np.float64)
    eye8 = np.broadcast_to(np.eye(numStates, dtype=np.float64), (nNeurons, numStates, numStates)).copy()

    def rhs(yCur, vcCur, urcCur, extS, blS, wlS, vbS, vdS, dvdS, acE, rcVr, rcE):
        vs = extS.copy() if wSyn is None else extS + wSyn @ yCur[:, idxVout]
        iExt, vsAdd, vRc, dvC, duRc = _evalPassivesNumpy(
            yCur, vcCur, urcCur, acE, rcVr, rcE,
            acAN, acAS, acBN, acBS, acG, acInvC,
            rcCTot, rcGRef, rcEDst, rcEKind, rcESrcN, rcESrcS,
            rcEG, rcECRatio, neuronRcIn,
        )
        vs = np.maximum(vs + vsAdd, 0.0)
        dY, iv = larshOdeRhsNumpyBus(
            yCur, vs, blS, wlS, vbS, vdS, nmosP, pmosP,
            cInvBatch, cVddBatch, vt, gLeakDram, dynamicDram, busGroups,
            cRingOdCoeff, cMatBatch, cTriodeP, cTriodeN, cInvP, cInvN,
            neuronOutBus, neuronInBus, cM10Base, dvdS, iExt, mismatch, gidlP,
        )
        return dY, iv, vRc, dvC, duRc

    def syncBus(yCur):
        if busGroups:
            for grp in busGroups:
                if len(grp) > 1:
                    yCur[grp, idxVout] = np.mean(yCur[grp, idxVout])

    Y = y0.copy()
    vC = acVc0.copy()
    uRc = rcU0.copy()
    eps = 1.0e-6
    nCols = 8 if dynamicDram else 7
    recIdx = 0

    for step in range(nSteps - 1):
        dt = tGrid[step + 1] - tGrid[step]
        adt = _trbdf2A * dt
        f0, iv0, vrc0, dvc0, durc0 = rhs(
            Y, vC, uRc, extStimT[step], vBlT[step], vWlT[step],
            vBiasT[step], vddT[step], dvddDtT[step],
            acExtT[step], rcVrefT[step], rcExtT[step],
        )

        if step % recordStride == 0:
            tRec[recIdx] = tGrid[step]
            yRec[recIdx] = Y
            iRec[recIdx] = iv0
            if mRc > 0:
                vrcRec[recIdx] = vrc0
            recIdx += 1

        M = eye8.copy()
        for c in range(nCols):
            Yp = Y.copy()
            Yp[:, c] += eps
            fp, _, _, _, _ = rhs(
                Yp, vC, uRc, extStimT[step], vBlT[step], vWlT[step],
                vBiasT[step], vddT[step], dvddDtT[step],
                acExtT[step], rcVrefT[step], rcExtT[step],
            )
            M[:, :, c] -= adt * (fp - f0) / eps

        extG = extStimT[step] + _trbdf2Gamma * (extStimT[step + 1] - extStimT[step])
        blG = vBlT[step] + _trbdf2Gamma * (vBlT[step + 1] - vBlT[step])
        wlG = vWlT[step] + _trbdf2Gamma * (vWlT[step + 1] - vWlT[step])
        vbG = vBiasT[step] + _trbdf2Gamma * (vBiasT[step + 1] - vBiasT[step])
        vdG = vddT[step] + _trbdf2Gamma * (vddT[step + 1] - vddT[step])
        dvdG = dvddDtT[step] + _trbdf2Gamma * (dvddDtT[step + 1] - dvddDtT[step])
        aceG = acExtT[step] + _trbdf2Gamma * (acExtT[step + 1] - acExtT[step])
        rcvrG = rcVrefT[step] + _trbdf2Gamma * (rcVrefT[step + 1] - rcVrefT[step])
        rceG = rcExtT[step] + _trbdf2Gamma * (rcExtT[step + 1] - rcExtT[step])

        # Stage 1
        rhs1 = Y + adt * f0
        rhs1C = vC + adt * dvc0
        rhs1R = uRc + adt * durc0
        Yg = Y.copy()
        vcg = vC.copy()
        urcg = uRc.copy()
        for _ in range(12):
            fg, _, _, dvcg, durcg = rhs(Yg, vcg, urcg, extG, blG, wlG, vbG, vdG, dvdG, aceG, rcvrG, rceG)
            res = Yg - adt * fg - rhs1
            dx = np.linalg.solve(M, res[..., None])[..., 0]
            Yg -= np.clip(dx, -0.25, 0.25)
            maxErr = float(np.max(np.abs(dx)))
            if mAc > 0:
                maskC = acInvC > 0.0
                if np.any(maskC):
                    dc = (vcg[maskC] - adt * dvcg[maskC] - rhs1C[maskC]) / (1.0 + adt * acG[maskC] * acInvC[maskC])
                    vcg[maskC] -= dc
                    maxErr = max(maxErr, float(np.max(np.abs(dc))))
            if mRc > 0:
                du = (urcg - adt * durcg - rhs1R) / (1.0 + adt * gRcTot / rcCTot)
                urcg -= du
                maxErr = max(maxErr, float(np.max(np.abs(du))))
            syncBus(Yg)
            if maxErr < 1e-10:
                break

        # Stage 2
        rhs2 = _trbdf2Cg * Yg + _trbdf2Cn * Y
        rhs2C = _trbdf2Cg * vcg + _trbdf2Cn * vC
        rhs2R = _trbdf2Cg * urcg + _trbdf2Cn * uRc
        Yn = Yg.copy()
        vcn = vcg.copy()
        urcn = urcg.copy()
        for _ in range(12):
            fn, _, _, dvcn, durcn = rhs(
                Yn, vcn, urcn, extStimT[step + 1], vBlT[step + 1], vWlT[step + 1],
                vBiasT[step + 1], vddT[step + 1], dvddDtT[step + 1],
                acExtT[step + 1], rcVrefT[step + 1], rcExtT[step + 1],
            )
            res = Yn - adt * fn - rhs2
            dx = np.linalg.solve(M, res[..., None])[..., 0]
            Yn -= np.clip(dx, -0.25, 0.25)
            maxErr = float(np.max(np.abs(dx)))
            if mAc > 0:
                maskC = acInvC > 0.0
                if np.any(maskC):
                    dc = (vcn[maskC] - adt * dvcn[maskC] - rhs2C[maskC]) / (1.0 + adt * acG[maskC] * acInvC[maskC])
                    vcn[maskC] -= dc
                    maxErr = max(maxErr, float(np.max(np.abs(dc))))
            if mRc > 0:
                du = (urcn - adt * durcn - rhs2R) / (1.0 + adt * gRcTot / rcCTot)
                urcn -= du
                maxErr = max(maxErr, float(np.max(np.abs(du))))
            syncBus(Yn)
            if maxErr < 1e-10:
                break
        Y = Yn
        vC = vcn
        uRc = urcn

        if dynamicDram and cMatBatch is not None:
            dw = vWlT[step + 1] - vWlT[step]
            fall = dw < 0.0
            if np.any(fall):
                vPinch = np.maximum(Y[:, 7] + nmosP[1], 0.36)
                active = fall & (0.5 * (vWlT[step] + vWlT[step + 1]) < vPinch)
                if np.any(active):
                    qInj = np.maximum(4.55e-17 - 3.25e-17 * Y[active, 7], 1.0e-17)
                    Y[active, 7] += (qInj / (vPinch[active] * cMatBatch[active, 7, 7])) * dw[active]

    if recIdx < nRec:
        _, ivEnd, vrcEnd, _, _ = rhs(
            Y, vC, uRc, extStimT[-1], vBlT[-1], vWlT[-1],
            vBiasT[-1], vddT[-1], dvddDtT[-1],
            acExtT[-1], rcVrefT[-1], rcExtT[-1],
        )
        tRec[recIdx] = tGrid[-1]
        yRec[recIdx] = Y
        iRec[recIdx] = ivEnd
        if mRc > 0:
            vrcRec[recIdx] = vrcEnd

    return tRec, yRec, iRec, vrcRec


# PyTorch RK4 and L-stable TR-BDF2 solvers

def _unpackTorchSetup(
    y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
    nmosP, pmosP, cInvBatch, cVddBatch, cMatBatch, wSyn, busGroups,
    neuronOutBus, neuronInBus, cM10Base, mismatch, gidlP, passivePack,
    device, dtype,
):
    import torch

    tdtype = torch.float64 if dtype is None else dtype
    dev = torch.device(device)
    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]

    def toT(arr, dt=tdtype):
        return torch.as_tensor(arr, dtype=dt, device=dev)

    Y = toT(y0).clone()
    extT = toT(extStimT)
    blT = toT(vBlT)
    wlT = toT(vWlT)
    vbT = toT(vBiasT)
    vdT = toT(vddT)
    dvdT = toT(dvddDtT)
    npT = toT(nmosP)
    ppT = toT(pmosP)
    ciT = toT(cInvBatch)
    cvT = toT(cVddBatch)
    cmT = None if cMatBatch is None else toT(cMatBatch)
    wT = None if wSyn is None else toT(wSyn)
    busT = None if not busGroups else [toT(g, torch.long) for g in busGroups if len(g) > 1]
    nBuses = len(busGroups) if busGroups else 0
    nobT = None if neuronOutBus is None else toT(neuronOutBus, torch.long)
    nibT = None if neuronInBus is None else toT(neuronInBus, torch.long)
    cm10T = None if cM10Base is None else toT(cM10Base)
    mmT = None if (mismatch is None or not np.any(mismatch)) else toT(mismatch)
    gidlT = None if (gidlP is None or (gidlP[0] <= 0.0 and gidlP[2] <= 0.0)) else toT(gidlP)
    intIdxT = torch.tensor([0, 1, 2, 3, 4, 6, 7], dtype=torch.long, device=dev)

    if passivePack is not None:
        (
            acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
            rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
        ) = passivePack
    else:
        acAN = acAS = acBN = acBS = np.empty(0, dtype=np.int64)
        acG = acInvC = acVc0 = np.empty(0, dtype=np.float64)
        acExtT = np.empty((nSteps, 0), dtype=np.float64)
        rcCTot = rcGRef = rcU0 = np.empty(0, dtype=np.float64)
        rcVrefT = np.empty((nSteps, 0), dtype=np.float64)
        rcEDst = rcEKind = rcESrcN = rcESrcS = np.empty(0, dtype=np.int64)
        rcEG = rcECRatio = np.empty(0, dtype=np.float64)
        rcExtT = np.empty((nSteps, 0), dtype=np.float64)
        neuronRcIn = np.full(nNeurons, -1, dtype=np.int64)

    gRcTot = rcGRef.copy()
    for e in range(rcEDst.shape[0]):
        if rcEG[e] > 0.0:
            gRcTot[int(rcEDst[e])] += rcEG[e]
            if int(rcEKind[e]) == 1:
                gRcTot[int(rcESrcN[e])] += rcEG[e]

    passT = (
        toT(acAN, torch.long), toT(acAS, torch.long),
        toT(acBN, torch.long), toT(acBS, torch.long),
        toT(acG), toT(acInvC), toT(acVc0).clone(), toT(acExtT),
        toT(rcCTot), toT(rcGRef), toT(rcVrefT), toT(rcU0).clone(),
        toT(rcEDst, torch.long), toT(rcEKind, torch.long),
        toT(rcESrcN, torch.long), toT(rcESrcS, torch.long),
        toT(rcEG), toT(rcECRatio), toT(rcExtT),
        toT(neuronRcIn, torch.long), toT(gRcTot),
        acAN.tolist(), acAS.tolist(), acBN.tolist(), acBS.tolist(),
        rcEDst.tolist(), rcEKind.tolist(), rcESrcN.tolist(), rcESrcS.tolist(),
        [e for e in range(rcECRatio.shape[0]) if rcECRatio[e] != 0.0],
        [e for e in range(rcEG.shape[0]) if rcEG[e] > 0.0],
    )
    return (
        dev, tdtype, Y, extT, blT, wlT, vbT, vdT, dvdT,
        npT, ppT, ciT, cvT, cmT, wT, busT, nBuses,
        nobT, nibT, cm10T, mmT, gidlT, intIdxT, passT,
    )


def solveRk4Torch(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    wSyn: np.ndarray | None = None,
    busGroups: list[np.ndarray] | None = None,
    recordStride: int = 1,
    device: str = "cpu",
    dtype=None,
    cRingOdCoeff: float = 0.0,
    cMatBatch: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus: np.ndarray | None = None,
    neuronInBus: np.ndarray | None = None,
    cM10Base: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
    passivePack: tuple | None = None,
):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is not installed. Install torch or use backend='numba'/'numpy'.") from exc

    (
        dev, tdtype, Y, extT, blT, wlT, vbT, vdT, dvdT,
        npT, ppT, ciT, cvT, cmT, wT, busT, nBuses,
        nobT, nibT, cm10T, mmT, gidlT, intIdxT, passT,
    ) = _unpackTorchSetup(
        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
        nmosP, pmosP, cInvBatch, cVddBatch, cMatBatch, wSyn, busGroups,
        neuronOutBus, neuronInBus, cM10Base, mismatch, gidlP, passivePack,
        device, dtype,
    )
    (
        acAn, acAs, acBn, acBs, acG, acInvc, vC, aceT,
        rcCtot, rcGref, rcvrT, uRc, rceDst, rceKd, rceSn, rceSs,
        rceG, rceCr, rceT, nrcIn, _grcTot,
        acAnP, acAsP, acBnP, acBsP, rceDstP, rceKdP, rceSnP, rceSsP,
        rceHcP, rceHgP,
    ) = passT

    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1
    mRc = rcCtot.numel()

    tRec = np.empty(nRec, dtype=np.float64)
    yRec = torch.empty((nRec, nNeurons, numStates), dtype=tdtype, device=dev)
    iRec = torch.empty((nRec, nNeurons), dtype=tdtype, device=dev)
    vrcRec = torch.empty((nRec, mRc), dtype=tdtype, device=dev)

    def rhs(yCur, vcCur, urcCur, extS, blS, wlS, vbS, vdS, dvdS, acE, rcVr, rcE):
        vs = extS if wT is None else extS + torch.matmul(wT, yCur[:, idxVout])
        iExt, vsAdd, vRc, dvC, duRc = _evalPassivesTorch(
            yCur, vcCur, urcCur, acE, rcVr, rcE,
            acAn, acAs, acBn, acBs, acG, acInvc,
            rcCtot, rcGref, rceDst, rceKd, rceSn, rceSs, rceG, rceCr, nrcIn,
            acAnP, acAsP, acBnP, acBsP, rceDstP, rceKdP, rceSnP, rceSsP,
            rceHcP, rceHgP,
        )
        vs = torch.clamp(vs + vsAdd, min=0.0)
        dY, iv = larshOdeRhsTorchBus(
            yCur, vs, blS, wlS, vbS, vdS, npT, ppT, ciT, cvT, vt, gLeakDram,
            dynamicDram, nBuses, cRingOdCoeff, cmT, cTriodeP, cTriodeN, cInvP, cInvN,
            nobT, nibT, cm10T, dvdS, iExt, mmT, gidlT, intIdxT,
        )
        return dY, iv, vRc, dvC, duRc

    with torch.no_grad():
        recIdx = 0
        for step in range(nSteps - 1):
            dt = float(tGrid[step + 1] - tGrid[step])
            k1, iv1, vrc1, kc1, kr1 = rhs(
                Y, vC, uRc, extT[step], blT[step], wlT[step],
                vbT[step], vdT[step], dvdT[step], aceT[step], rcvrT[step], rceT[step],
            )
            if step % recordStride == 0:
                tRec[recIdx] = tGrid[step]
                yRec[recIdx] = Y
                iRec[recIdx] = iv1
                if mRc > 0:
                    vrcRec[recIdx] = vrc1
                recIdx += 1

            extM = 0.5 * (extT[step] + extT[step + 1])
            blM = 0.5 * (blT[step] + blT[step + 1])
            wlM = 0.5 * (wlT[step] + wlT[step + 1])
            vbM = 0.5 * (vbT[step] + vbT[step + 1])
            vdM = 0.5 * (vdT[step] + vdT[step + 1])
            dvdM = 0.5 * (dvdT[step] + dvdT[step + 1])
            aceM = 0.5 * (aceT[step] + aceT[step + 1])
            rcvrM = 0.5 * (rcvrT[step] + rcvrT[step + 1])
            rceM = 0.5 * (rceT[step] + rceT[step + 1])

            k2, _, _, kc2, kr2 = rhs(Y + 0.5 * dt * k1, vC + 0.5 * dt * kc1, uRc + 0.5 * dt * kr1, extM, blM, wlM, vbM, vdM, dvdM, aceM, rcvrM, rceM)
            k3, _, _, kc3, kr3 = rhs(Y + 0.5 * dt * k2, vC + 0.5 * dt * kc2, uRc + 0.5 * dt * kr2, extM, blM, wlM, vbM, vdM, dvdM, aceM, rcvrM, rceM)
            k4, _, _, kc4, kr4 = rhs(
                Y + dt * k3, vC + dt * kc3, uRc + dt * kr3,
                extT[step + 1], blT[step + 1], wlT[step + 1],
                vbT[step + 1], vdT[step + 1], dvdT[step + 1],
                aceT[step + 1], rcvrT[step + 1], rceT[step + 1],
            )
            Y = Y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            vC = vC + (dt / 6.0) * (kc1 + 2.0 * kc2 + 2.0 * kc3 + kc4)
            uRc = uRc + (dt / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)

        if recIdx < nRec:
            _, ivEnd, vrcEnd, _, _ = rhs(
                Y, vC, uRc, extT[-1], blT[-1], wlT[-1],
                vbT[-1], vdT[-1], dvdT[-1], aceT[-1], rcvrT[-1], rceT[-1],
            )
            tRec[recIdx] = tGrid[-1]
            yRec[recIdx] = Y
            iRec[recIdx] = ivEnd
            if mRc > 0:
                vrcRec[recIdx] = vrcEnd

    return tRec, yRec.cpu().numpy(), iRec.cpu().numpy(), vrcRec.cpu().numpy()


def solveTrbdf2Torch(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    wSyn: np.ndarray | None = None,
    busGroups: list[np.ndarray] | None = None,
    recordStride: int = 1,
    device: str = "cpu",
    dtype=None,
    cRingOdCoeff: float = 0.0,
    cMatBatch: np.ndarray | None = None,
    cTriodeP: float = 0.0,
    cTriodeN: float = 0.0,
    cInvP: float = 0.0,
    cInvN: float = 0.0,
    neuronOutBus: np.ndarray | None = None,
    neuronInBus: np.ndarray | None = None,
    cM10Base: np.ndarray | None = None,
    mismatch: np.ndarray | None = None,
    gidlP: np.ndarray | None = None,
    passivePack: tuple | None = None,
    newtonIters: int = 4,
):
    """
    Vectorized L-stable TR-BDF2 solver in PyTorch (CPU and CUDA GPU compatible).
    Uses batched ``torch.linalg.solve`` on [N, 8, 8] with zero host-device syncs
    inside the Newton loop on CUDA devices (early-exit convergence check on CPU).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is not installed. Install torch or use backend='numba'/'numpy'.") from exc

    (
        dev, tdtype, Y, extT, blT, wlT, vbT, vdT, dvdT,
        npT, ppT, ciT, cvT, cmT, wT, busT, nBuses,
        nobT, nibT, cm10T, mmT, gidlT, intIdxT, passT,
    ) = _unpackTorchSetup(
        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
        nmosP, pmosP, cInvBatch, cVddBatch, cMatBatch, wSyn, busGroups,
        neuronOutBus, neuronInBus, cM10Base, mismatch, gidlP, passivePack,
        device, dtype,
    )
    (
        acAn, acAs, acBn, acBs, acG, acInvc, vC, aceT,
        rcCtot, rcGref, rcvrT, uRc, rceDst, rceKd, rceSn, rceSs,
        rceG, rceCr, rceT, nrcIn, grcTot,
        acAnP, acAsP, acBnP, acBsP, rceDstP, rceKdP, rceSnP, rceSsP,
        rceHcP, rceHgP,
    ) = passT

    nSteps = tGrid.shape[0]
    nNeurons = y0.shape[0]
    nRec = (nSteps - 1) // recordStride + 1
    mAc = acG.numel()
    mRc = rcCtot.numel()
    isCuda = dev.type == "cuda"
    acHasCap = acInvc > 0.0 if mAc > 0 else None

    tRec = np.empty(nRec, dtype=np.float64)
    yRec = torch.empty((nRec, nNeurons, numStates), dtype=tdtype, device=dev)
    iRec = torch.empty((nRec, nNeurons), dtype=tdtype, device=dev)
    vrcRec = torch.empty((nRec, mRc), dtype=tdtype, device=dev)
    eye8 = torch.eye(numStates, dtype=tdtype, device=dev).unsqueeze(0).expand(nNeurons, 8, 8).clone()

    def rhs(yCur, vcCur, urcCur, extS, blS, wlS, vbS, vdS, dvdS, acE, rcVr, rcE):
        vs = extS if wT is None else extS + torch.matmul(wT, yCur[:, idxVout])
        iExt, vsAdd, vRc, dvC, duRc = _evalPassivesTorch(
            yCur, vcCur, urcCur, acE, rcVr, rcE,
            acAn, acAs, acBn, acBs, acG, acInvc,
            rcCtot, rcGref, rceDst, rceKd, rceSn, rceSs, rceG, rceCr, nrcIn,
            acAnP, acAsP, acBnP, acBsP, rceDstP, rceKdP, rceSnP, rceSsP,
            rceHcP, rceHgP,
        )
        vs = torch.clamp(vs + vsAdd, min=0.0)
        dY, iv = larshOdeRhsTorchBus(
            yCur, vs, blS, wlS, vbS, vdS, npT, ppT, ciT, cvT, vt, gLeakDram,
            dynamicDram, nBuses, cRingOdCoeff, cmT, cTriodeP, cTriodeN, cInvP, cInvN,
            nobT, nibT, cm10T, dvdS, iExt, mmT, gidlT, intIdxT,
        )
        return dY, iv, vRc, dvC, duRc

    def syncBus(yCur):
        if busT:
            for grp in busT:
                yCur[grp, idxVout] = torch.mean(yCur[grp, idxVout])

    eps = 1.0e-6
    nCols = 8 if dynamicDram else 7
    maxIt = newtonIters if isCuda else max(12, newtonIters)

    with torch.no_grad():
        recIdx = 0
        for step in range(nSteps - 1):
            dt = float(tGrid[step + 1] - tGrid[step])
            adt = _trbdf2A * dt
            f0, iv0, vrc0, dvc0, durc0 = rhs(
                Y, vC, uRc, extT[step], blT[step], wlT[step],
                vbT[step], vdT[step], dvdT[step], aceT[step], rcvrT[step], rceT[step],
            )
            if step % recordStride == 0:
                tRec[recIdx] = tGrid[step]
                yRec[recIdx] = Y
                iRec[recIdx] = iv0
                if mRc > 0:
                    vrcRec[recIdx] = vrc0
                recIdx += 1

            # Batched 8x8 Jacobian M = I - adt * J
            M = eye8.clone()
            for c in range(nCols):
                Yp = Y.clone()
                Yp[:, c] = Yp[:, c] + eps
                fp, _, _, _, _ = rhs(
                    Yp, vC, uRc, extT[step], blT[step], wlT[step],
                    vbT[step], vdT[step], dvdT[step], aceT[step], rcvrT[step], rceT[step],
                )
                M[:, :, c] = M[:, :, c] - adt * (fp - f0) / eps

            lu, pivots = torch.linalg.lu_factor(M)

            extG = extT[step] + _trbdf2Gamma * (extT[step + 1] - extT[step])
            blG = blT[step] + _trbdf2Gamma * (blT[step + 1] - blT[step])
            wlG = wlT[step] + _trbdf2Gamma * (wlT[step + 1] - wlT[step])
            vbG = vbT[step] + _trbdf2Gamma * (vbT[step + 1] - vbT[step])
            vdG = vdT[step] + _trbdf2Gamma * (vdT[step + 1] - vdT[step])
            dvdG = dvdT[step] + _trbdf2Gamma * (dvdT[step + 1] - dvdT[step])
            aceG = aceT[step] + _trbdf2Gamma * (aceT[step + 1] - aceT[step])
            rcvrG = rcvrT[step] + _trbdf2Gamma * (rcvrT[step + 1] - rcvrT[step])
            rcExtG = rceT[step] + _trbdf2Gamma * (rceT[step + 1] - rceT[step])

            # Stage 1
            rhs1 = Y + adt * f0
            rhs1C = vC + adt * dvc0
            rhs1R = uRc + adt * durc0
            Yg = Y.clone()
            vcg = vC.clone()
            urcg = uRc.clone()
            for _ in range(maxIt):
                fg, _, _, dvcg, durcg = rhs(Yg, vcg, urcg, extG, blG, wlG, vbG, vdG, dvdG, aceG, rcvrG, rcExtG)
                res = Yg - adt * fg - rhs1
                dx = torch.linalg.lu_solve(lu, pivots, res.unsqueeze(-1)).squeeze(-1)
                Yg = Yg - torch.clamp(dx, min=-0.25, max=0.25)
                if mAc > 0:
                    dc = torch.where(
                        acHasCap,
                        (vcg - adt * dvcg - rhs1C) / (1.0 + adt * acG * acInvc),
                        torch.zeros_like(vcg),
                    )
                    vcg = vcg - dc
                if mRc > 0:
                    du = (urcg - adt * durcg - rhs1R) / (1.0 + adt * grcTot / rcCtot)
                    urcg = urcg - du
                syncBus(Yg)
                if not isCuda:
                    err = float(torch.max(torch.abs(dx)))
                    if mAc > 0:
                        err = max(err, float(torch.max(torch.abs(dc))))
                    if mRc > 0:
                        err = max(err, float(torch.max(torch.abs(du))))
                    if err < 1e-10:
                        break

            # Stage 2
            rhs2 = _trbdf2Cg * Yg + _trbdf2Cn * Y
            rhs2C = _trbdf2Cg * vcg + _trbdf2Cn * vC
            rhs2R = _trbdf2Cg * urcg + _trbdf2Cn * uRc
            Yn = Yg.clone()
            vcn = vcg.clone()
            urcn = urcg.clone()
            for _ in range(maxIt):
                fn, _, _, dvcn, durcn = rhs(
                    Yn, vcn, urcn, extT[step + 1], blT[step + 1], wlT[step + 1],
                    vbT[step + 1], vdT[step + 1], dvdT[step + 1],
                    aceT[step + 1], rcvrT[step + 1], rceT[step + 1],
                )
                res = Yn - adt * fn - rhs2
                dx = torch.linalg.lu_solve(lu, pivots, res.unsqueeze(-1)).squeeze(-1)
                Yn = Yn - torch.clamp(dx, min=-0.25, max=0.25)
                if mAc > 0:
                    dc = torch.where(
                        acHasCap,
                        (vcn - adt * dvcn - rhs2C) / (1.0 + adt * acG * acInvc),
                        torch.zeros_like(vcn),
                    )
                    vcn = vcn - dc
                if mRc > 0:
                    du = (urcn - adt * durcn - rhs2R) / (1.0 + adt * grcTot / rcCtot)
                    urcn = urcn - du
                syncBus(Yn)
                if not isCuda:
                    err = float(torch.max(torch.abs(dx)))
                    if mAc > 0:
                        err = max(err, float(torch.max(torch.abs(dc))))
                    if mRc > 0:
                        err = max(err, float(torch.max(torch.abs(du))))
                    if err < 1e-10:
                        break
            Y = Yn
            vC = vcn
            uRc = urcn

            if dynamicDram and cmT is not None:
                dw = wlT[step + 1] - wlT[step]
                vPinch = torch.clamp(Y[:, 7] + npT[1], min=0.36)
                active = (dw < 0.0) & (0.5 * (wlT[step] + wlT[step + 1]) < vPinch)
                qInj = torch.clamp(4.55e-17 - 3.25e-17 * Y[:, 7], min=1.0e-17)
                Y[:, 7] = torch.where(
                    active,
                    Y[:, 7] + (qInj / (vPinch * cmT[:, 7, 7])) * dw,
                    Y[:, 7],
                )

        if recIdx < nRec:
            _, ivEnd, vrcEnd, _, _ = rhs(
                Y, vC, uRc, extT[-1], blT[-1], wlT[-1],
                vbT[-1], vdT[-1], dvdT[-1], aceT[-1], rcvrT[-1], rceT[-1],
            )
            tRec[recIdx] = tGrid[-1]
            yRec[recIdx] = Y
            iRec[recIdx] = ivEnd
            if mRc > 0:
                vrcRec[recIdx] = vrcEnd

    return tRec, yRec.cpu().numpy(), iRec.cpu().numpy(), vrcRec.cpu().numpy()
