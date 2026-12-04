# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
Process model definitions and registry for larshNeuron.

Provides technology-node compact transistor and parasitic parameter sets
selectable via ``getProcess("16nmFINFET")``, along with utilities for custom
process creation and parameter overrides.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import Dict, List, Tuple

import numpy as np

# State vector indices for the 8 non-power/ground/body logical nets
idxV1 = 0      # net1  : Ring stage 3 output / stage 1 input (gates M0, M1, M7)
idxV2 = 1      # net2  : Ring stage 1 output / stage 2 input (gates M3, M2)
idxV3 = 2      # net9  : Ring stage 2 output / stage 3 input (gates M4, M5, M6)
idxVvgnd = 3   # net8  : Ring virtual ground (sources M1, M2, M5; drain M10)
idxVtail = 4   # net10 : Series-stacked tail mid-node (source M10; drain M12)
idxVout = 5    # net26 : Output buffer spike node (drains M6, M7)
idxVsrc = 6    # net15 : Output pull-down mid-node (source M7; diode M8; drain M9)
idxVcap = 7    # net4  : eDRAM weight storage capacitor C0 (gate M12; drain/source M11)
numStates = 8

netNames = ("v1", "v2", "v3", "vVgnd", "vTail", "vOut", "vSrc", "vCap")
schematicNetNames = ("net1", "net2", "net9", "net8", "net10", "net26", "net15", "net4")


@dataclass
class TransistorParams:
    """Smooth generalized EKV / virtual-source compact FinFET parameters."""

    i0: float            # Characteristic current prefactor (A)
    vth0: float          # Zero-bias threshold voltage (V)
    nSub: float          # Subthreshold ideality factor (> 1.0)
    sigmaD: float        # DIBL coefficient (V/V)
    gammaB: float        # Linearized body-effect coefficient (V/V)
    alpha: float         # Strong-inversion velocity-saturation exponent
    theta: float         # Series-resistance / mobility degradation factor
    vdsat0: float        # Minimum saturation voltage (V)
    mDsat: float         # Overdrive-to-Vdsat slope
    beta: float          # Saturation knee sharpness exponent
    lambdaClm: float     # Channel-length modulation (1/V)
    kappa: float = 1.0   # Moderate-to-strong inversion knee decoupling factor
    # Small-signal lumped capacitances per unit 2-fin device (F)
    cGate: float = 1.6e-16    # Intrinsic gate-to-channel capacitance (F)
    cGd: float = 0.45e-16     # Gate-drain overlap/fringe capacitance (F)
    cGs: float = 0.45e-16     # Gate-source overlap/fringe capacitance (F)
    cJd: float = 0.35e-16     # Drain junction/fringe capacitance to body (F)
    cJs: float = 0.35e-16     # Source junction/fringe capacitance to body (F)
    lNm: float = 16.0
    wNm: float = 58.0
    nfin: int = 2

    def toIvArray(self) -> np.ndarray:
        return np.array(
            [
                self.i0,
                self.vth0,
                self.nSub,
                self.sigmaD,
                self.gammaB,
                self.alpha,
                self.theta,
                self.vdsat0,
                self.mDsat,
                self.beta,
                self.lambdaClm,
                self.kappa,
            ],
            dtype=np.float64,
        )


@dataclass
class CircuitParasitics:
    """Node-level parasitic capacitances and default circuit biases."""

    c0Dram: float = 10.0e-15        # Explicit eDRAM weight storage capacitor C0 (F)
    cRingNode: float = 0.0          # Extra stray capacitance on each ring node (F)
    cVgndExtra: float = 0.0         # Extra stray capacitance on net8 (F)
    cTailExtra: float = 0.0         # Extra stray capacitance on net10 (F)
    cOutExtra: float = 0.0          # Extra stray capacitance on net26 (F)
    cSrcExtra: float = 0.0          # Extra stray capacitance on net15 (F)
    cVddScale: float = 0.0          # Linear VDD capacitance modulation slope (1/V)
    cVddQuad: float = 0.0           # Quadratic VDD capacitance curvature (1/V^2)
    cVddRef: float = 0.70           # Reference VDD for capacitance modulation (V)
    cOutVddScale: float = 0.0       # Optional output-node VDD capacitance slope (1/V)
    cRingOdCoeff: float = 0.0       # Ring gate inversion capacitance overdrive slope vs (VDD - vVgnd)
    cTriodeP: float = 0.0           # PMOS triode channel-to-drain Meyer capacitance (F)
    cTriodeN: float = 0.0           # NMOS triode channel-to-drain Meyer capacitance (F)
    cInvP: float = 0.0              # PMOS dynamic gate-to-source inversion C-V capacitance (F)
    cInvN: float = 0.0              # NMOS dynamic gate-to-source inversion C-V capacitance (F)
    gLeakDram: float = 1.0e-15      # Sub-fA eDRAM node leakage conductance (S)
    vbiasRatio: float = 0.50 / 0.90 # Default proportional Vbias / VDD ratio
    # Temperature scaling and 16 nm FinFET M11/M12 GIDL + gate-tunneling eDRAM leakage
    vthTcN: float = -0.00042        # NMOS Vth temperature shift (V/K, ref 27 C)
    vthTcP: float = -0.00042        # PMOS Vth temperature shift (V/K, ref 27 C)
    gidlIg0: float = 3.65e-14       # M12 gate + off-state floor prefactor at 27 C (A)
    gidlVCap: float = 0.135         # Exponential Vcap scale for M12/drain leakage (V)
    gidlId0: float = 1.60e-12       # M11 drain-to-gate GIDL prefactor at Vdg=0.90 V, 27 C (A)
    gidlVDg: float = 0.125          # M11 GIDL Vdg exponential scale (V)
    gidlTc: float = 0.0155          # Thermal coefficient of GIDL/tunneling floor (1/K)
    # Pelgrom local mismatch standard deviations (f0 CV 3.36%, Kvco CV 8.88% against Monte Carlo)
    pelgromSigmaVth: float = 0.0130 # Per-transistor Vth mismatch sigma (V) for l=16 nm, nfin=2
    pelgromSigmaBeta: float = 0.037 # Per-transistor fractional beta/i0 mismatch sigma


@dataclass
class ProcessModel:
    """Complete process technology model for the 8-node Larsh Neuron ODE engine."""

    name: str
    nodeNm: float
    vddNominal: float
    tempC: float
    description: str
    nmos: TransistorParams
    pmos: TransistorParams
    parasitics: CircuitParasitics = field(default_factory=CircuitParasitics)

    def thermalVoltage(self) -> float:
        return 8.617333262e-5 * (self.tempC + 273.15)

    def nmosIvArray(self) -> np.ndarray:
        """NMOS I-V parameter array adjusted for ``self.tempC`` (exact at 27 C)."""
        arr = self.nmos.toIvArray()
        dtK = self.tempC - 27.0
        if dtK != 0.0:
            arr[1] += self.parasitics.vthTcN * dtK
        return arr

    def pmosIvArray(self) -> np.ndarray:
        """PMOS I-V parameter array adjusted for ``self.tempC`` (exact at 27 C)."""
        arr = self.pmos.toIvArray()
        dtK = self.tempC - 27.0
        if dtK != 0.0:
            arr[1] += self.parasitics.vthTcP * dtK
        return arr

    def gidlParams(self) -> np.ndarray:
        """Return 5-element float64 GIDL/tunneling leakage array evaluated at ``self.tempC``."""
        par = self.parasitics
        tFac = max(0.2, 1.0 + par.gidlTc * (self.tempC - 27.0))
        return np.array(
            [par.gidlIg0 * tFac, par.gidlVCap, par.gidlId0 * tFac, par.gidlVDg, 0.90],
            dtype=np.float64,
        )

    def buildCapacitanceMatrices(
        self, vdd: float | None = None, fanoutLoadF: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Assemble the 8x8 symmetric nodal capacitance matrix ``cMat``, its inverse ``cInv``,
        the vector of node-to-VDD capacitances ``cVdd`` (for exact displacement current),
        and the single-gate input load capacitance ``cInM10`` for fan-out coupling.
        """
        vddEff = self.vddNominal if vdd is None else float(vdd)
        par = self.parasitics
        dv = vddEff - par.cVddRef
        cScale = max(0.30, 1.0 + par.cVddScale * dv + par.cVddQuad * dv * dv)
        cOutScale = max(0.30, 1.0 + par.cOutVddScale * dv)

        n = self.nmos
        p = self.pmos

        nCg = n.cGate * cScale
        nCgd = n.cGd * cScale
        nCgs = n.cGs * cScale
        nCjd = n.cJd * cScale
        nCjs = n.cJs * cScale

        pCg = p.cGate * cScale
        pCgd = p.cGd * cScale
        pCgs = p.cGs * cScale
        pCjd = p.cJd * cScale

        cMat = np.zeros((numStates, numStates), dtype=np.float64)
        cVdd = np.zeros(numStates, dtype=np.float64)

        def addToGnd(i: int, val: float) -> None:
            cMat[i, i] += val

        def addToVdd(i: int, val: float) -> None:
            cMat[i, i] += val
            cVdd[i] += val

        def addCoupling(i: int, j: int, val: float) -> None:
            cMat[i, i] += val
            cMat[j, j] += val
            cMat[i, j] -= val
            cMat[j, i] -= val

        # Ring Stage 1: M0 (PMOS: d=v2, g=v1, s=vdd), M1 (NMOS: d=v2, g=v1, s=vVgnd)
        addToVdd(idxV1, pCg + pCgs)
        addToVdd(idxV2, pCjd)
        addCoupling(idxV1, idxV2, pCgd + nCgd)
        addCoupling(idxV1, idxVvgnd, nCg + nCgs)
        addToGnd(idxV2, nCjd)
        addToGnd(idxVvgnd, nCjs)

        # Ring Stage 2: M3 (PMOS: d=v3, g=v2, s=vdd), M2 (NMOS: d=v3, g=v2, s=vVgnd)
        addToVdd(idxV2, pCg + pCgs)
        addToVdd(idxV3, pCjd)
        addCoupling(idxV2, idxV3, pCgd + nCgd)
        addCoupling(idxV2, idxVvgnd, nCg + nCgs)
        addToGnd(idxV3, nCjd)
        addToGnd(idxVvgnd, nCjs)

        # Ring Stage 3: M4 (PMOS: d=v1, g=v3, s=vdd), M5 (NMOS: d=v1, g=v3, s=vVgnd)
        addToVdd(idxV3, pCg + pCgs)
        addToVdd(idxV1, pCjd)
        addCoupling(idxV3, idxV1, pCgd + nCgd)
        addCoupling(idxV3, idxVvgnd, nCg + nCgs)
        addToGnd(idxV1, nCjd)
        addToGnd(idxVvgnd, nCjs)

        # Output Buffer: M6 (PMOS: d=vOut, g=v3, s=vdd), M7 (NMOS: d=vOut, g=v1, s=vSrc)
        addToVdd(idxV3, pCg + pCgs)
        addToVdd(idxVout, pCjd * cOutScale)
        addCoupling(idxV3, idxVout, pCgd * cOutScale)
        addCoupling(idxV1, idxVout, nCgd * cOutScale)
        addCoupling(idxV1, idxVsrc, nCg + nCgs)
        addToGnd(idxVout, nCjd * cOutScale + par.cOutExtra + fanoutLoadF)
        addToGnd(idxVsrc, nCjs)

        # Output Pull-Down: M8 (diode: d=vSrc, g=vSrc, s=0), M9 (d=vSrc, g=vbias, s=0)
        addToGnd(idxVsrc, nCg + nCgs + nCjd)                # M8
        addToGnd(idxVsrc, nCjd + nCgd + par.cSrcExtra)      # M9

        # Series-Stacked Tail Shunt: M10 (d=vVgnd, g=vStim, s=vTail), M12 (d=vTail, g=vCap, s=0)
        addToGnd(idxVvgnd, nCjd + nCgd + par.cVgndExtra)            # M10 drain
        addToGnd(idxVtail, nCjs + nCgs + nCjd + par.cTailExtra)     # M10 source + M12 drain
        addCoupling(idxVcap, idxVtail, nCgd)                        # M12 Miller coupling to eDRAM capacitor
        addToGnd(idxVcap, nCg + nCgs)                               # M12 gate

        # eDRAM Write Cell: M11 (d=vCap, g=vWl, s=vBl) + C0
        addToGnd(idxVcap, par.c0Dram + nCjd + nCgd)

        if par.cRingNode > 0.0:
            addToGnd(idxV1, par.cRingNode)
            addToGnd(idxV2, par.cRingNode)
            addToGnd(idxV3, par.cRingNode)

        # 0.05% layout asymmetry prevents exact saddle-point stall after quiescent idle periods
        # without perturbing oscillation frequency or energy.
        cMat[idxV1, idxV1] *= 1.0005
        cMat[idxV2, idxV2] *= 0.9995

        cInv = np.linalg.inv(cMat)
        # Cutoff/overlap gate capacitance of M10 (dynamic inversion excess added by coupled solver)
        cInM10 = 33.0e-18
        return cMat, cInv, cVdd, cInM10

    def packKernelParams(
        self, vdd: float | None = None, fanoutLoadF: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Return flat float64 arrays ready for Numba, NumPy, or PyTorch kernels."""
        _, cInv, cVdd, _ = self.buildCapacitanceMatrices(vdd=vdd, fanoutLoadF=fanoutLoadF)
        return (
            self.nmosIvArray(),
            self.pmosIvArray(),
            cInv,
            cVdd,
            self.thermalVoltage(),
            self.parasitics.gLeakDram,
        )

    def withOverrides(self, name: str | None = None, **kwargs) -> "ProcessModel":
        """
        Clone this process model with keyword overrides, e.g.:
            proc.withOverrides(nmosVthShift=+0.02, pmosI0Scale=0.9, c0Dram=20e-15)
        """
        clone = deepcopy(self)
        if name is not None:
            clone.name = name

        nFields = {f.name for f in fields(TransistorParams)}
        pFields = {f.name for f in fields(CircuitParasitics)}

        for key, val in kwargs.items():
            if key == "vddNominal":
                clone.vddNominal = float(val)
            elif key == "tempC":
                clone.tempC = float(val)
            elif key == "nmosVthShift":
                clone.nmos.vth0 += float(val)
            elif key == "pmosVthShift":
                clone.pmos.vth0 += float(val)
            elif key == "nmosI0Scale":
                clone.nmos.i0 *= float(val)
            elif key == "pmosI0Scale":
                clone.pmos.i0 *= float(val)
            elif key.startswith("nmos") and len(key) > 4 and key[4].isupper():
                subKey = key[4].lower() + key[5:]
                if subKey in nFields:
                    setattr(clone.nmos, subKey, float(val))
                else:
                    raise KeyError(f"Unknown process override key: {key!r}")
            elif key.startswith("pmos") and len(key) > 4 and key[4].isupper():
                subKey = key[4].lower() + key[5:]
                if subKey in nFields:
                    setattr(clone.pmos, subKey, float(val))
                else:
                    raise KeyError(f"Unknown process override key: {key!r}")
            elif key in pFields:
                setattr(clone.parasitics, key, float(val))
            else:
                raise KeyError(f"Unknown process override key: {key!r}")
        return clone


# Calibrated 16nmFINFET typical-typical (TT) process model (TR-BDF2 joint waveform and 3D sweep fit)
# I-V fit: NMOS R^2=0.999773 (nSub=1.230), PMOS R^2=0.999877 (nSub=1.189)
_process16nmFinfet = ProcessModel(
    name="16nmFINFET",
    nodeNm=16.0,
    vddNominal=0.90,
    tempC=27.0,
    description="16 nm FinFET typical-typical (TT) compact model calibrated for Larsh Neuron circuits.",
    nmos=TransistorParams(
        i0=1.2914594267069375e-06,
        vth0=0.36104711121020777,
        nSub=1.2303623851621872,
        sigmaD=0.048865985619159134,
        gammaB=0.005899025754616655,
        alpha=2.230314363289127,
        theta=0.0423900241357536,
        vdsat0=0.038407347497940156,
        mDsat=0.2991893550269369,
        beta=2.5775809704336825,
        lambdaClm=0.002120031307875255,
        kappa=0.3253062127899558,
        cGate=4.178874461486899e-17,
        cGd=1.0755517826983672e-17,
        cGs=1.524942363975979e-17,
        cJd=3.917230723777519e-18,
        cJs=3.917230723777519e-18,
        lNm=16.0,
        wNm=58.0,
        nfin=2,
    ),
    pmos=TransistorParams(
        i0=9.765861147055343e-07,
        vth0=0.3639011592121321,
        nSub=1.1887155526378828,
        sigmaD=0.03628766422903721,
        gammaB=4.975124378109319e-05,
        alpha=1.9959138016037983,
        theta=0.021260032861457015,
        vdsat0=0.0388550880470223,
        mDsat=0.3245934680688486,
        beta=2.661486504944209,
        lambdaClm=0.059081280750849716,
        kappa=0.4661326148612372,
        cGate=1.9984458569272658e-17,
        cGd=1.6281477578990887e-17,
        cGs=1.8388893373736703e-17,
        cJd=1.0660377917024699e-17,
        cJs=1.0660377917024699e-17,
        lNm=16.0,
        wNm=58.0,
        nfin=2,
    ),
    parasitics=CircuitParasitics(
        c0Dram=10.0e-15,
        cRingNode=5.1721983901674894e-18,
        cVgndExtra=8.816052247127572e-18,
        cTailExtra=2.0e-17,
        cOutExtra=3.937697499703454e-18,
        cSrcExtra=1.8859476854300508e-18,
        cVddScale=0.29125990014619907,
        cVddQuad=-0.802921173993427,
        cVddRef=0.70,
        cOutVddScale=-0.21785278891137771,
        cRingOdCoeff=0.25201115701380933,
        cTriodeP=4.383859553647134e-17,
        cTriodeN=1.4216889451026305e-17,
        cInvP=0.0,
        cInvN=0.0,
        gLeakDram=1.0e-15,
        vbiasRatio=0.50 / 0.90,
    ),
)

_processRegistry: Dict[str, ProcessModel] = {
    "16nmfinfet": _process16nmFinfet,
}


def getProcess(name: str = "16nmFINFET") -> ProcessModel:
    """Retrieve a deep copy of a registered process model by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in _processRegistry:
        avail = ", ".join(listProcesses())
        raise KeyError(f"Unknown process model {name!r}. Available processes: {avail}")
    return deepcopy(_processRegistry[key])


def listProcesses() -> List[str]:
    """Return canonical names of all registered process models."""
    return [proc.name for proc in _processRegistry.values()]


def registerProcess(proc: ProcessModel, overwrite: bool = False) -> None:
    """Register a custom ProcessModel for selection via ``getProcess(name)``."""
    key = proc.name.strip().lower()
    if key in _processRegistry and not overwrite:
        raise ValueError(f"Process {proc.name!r} already registered. Pass overwrite=True to replace.")
    _processRegistry[key] = deepcopy(proc)
