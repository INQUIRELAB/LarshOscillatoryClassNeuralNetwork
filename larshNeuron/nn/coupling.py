# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Circuit-level exterior coupling helpers linking LayerHandles inside a Circuit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..families.baseFamily import WiringFamily
from ..families.family2RcSynapse import (
    defaultVb0BiasV,
    maxRcSynapseCapF,
    maxRcSynapseOhm,
    minRcSynapseCapF,
    minRcSynapseOhm,
)
from ..families.family3RingCoupled import (
    defaultGBudgetUs,
    defaultRingCapF,
    validZ3Geometries,
)
from ..families.family4TemporalT import (
    defaultInjectCapF,
    defaultInjectFreqGhz,
    defaultInjectOhm,
    defaultLegCapF,
    defaultLegOhm,
    defaultShuntOhm,
    defaultVth1V,
    defaultVth2V,
    defaultZIsoOhm,
)


def _layerNeuronNames(layer: Any) -> List[str]:
    names = getattr(layer, "neuronNames", None)
    if names is None:
        names = getattr(layer, "neuron_names", None)
    if names is None:
        raise AttributeError(f"Expected a LayerHandle with neuronNames, got {type(layer).__name__}.")
    return list(names)


@dataclass
class SharedBusCoupler:
    """Family 1 zero-passive coupler shorting source outputs onto destination M10 gates."""

    connectivity: str = "dense"
    wiringFamily: WiringFamily = WiringFamily.family1SharedBus

    def wireLayers(
        self,
        circuit: Any,
        srcLayer: Any,
        dstLayer: Any,
        weights: Optional[np.ndarray] = None,
    ) -> None:
        """Wire ``srcLayer`` directly to ``dstLayer`` over a shared metal node."""
        circuit.connectLayers(
            srcLayer,
            dstLayer,
            connectivity=self.connectivity,
            mode="directBus",
            weights=weights,
        )

    def extraPassives(self, numSrc: int = 0, numDst: int = 0) -> Dict[str, Any]:
        return {"resistors": 0, "capacitors": 0, "numSrc": int(numSrc), "numDst": int(numDst)}


@dataclass
class RcSynapseCoupler:
    """Family 2 low-pass passive RC coupler for forward-FM / backward-AM links."""

    rSynOhm: float = 50.0e3
    cSynF: float = 6.0e-15
    vB0: float = defaultVb0BiasV
    rBiasOhm: float = 100.0e3
    useCapacitiveEdges: bool = True
    srcNet: str = "vOut"
    wiringFamily: WiringFamily = WiringFamily.family2RcSynapse

    def __post_init__(self) -> None:
        self.rSynOhm = float(self.rSynOhm)
        self.cSynF = float(self.cSynF)
        if not (minRcSynapseOhm <= self.rSynOhm <= maxRcSynapseOhm):
            raise ValueError(
                f"rSynOhm={self.rSynOhm} Ohm outside [{minRcSynapseOhm}, {maxRcSynapseOhm}] Ohm."
            )
        if not (minRcSynapseCapF <= self.cSynF <= maxRcSynapseCapF):
            raise ValueError(
                f"cSynF={self.cSynF} F outside [{minRcSynapseCapF}, {maxRcSynapseCapF}] F."
            )

    @property
    def tauPs(self) -> float:
        return self.rSynOhm * self.cSynF * 1.0e12

    @property
    def cutoffGhz(self) -> float:
        return 1.0 / (2.0 * math.pi * self.rSynOhm * self.cSynF) * 1.0e-9

    def wireLayers(
        self,
        circuit: Any,
        srcLayer: Any,
        dstLayer: Any,
        nodePrefix: str = "rcBus",
        mask: Optional[np.ndarray] = None,
    ) -> List[str]:
        """Connect ``srcLayer`` to ``dstLayer`` through one passive RC node per target."""
        srcNames = _layerNeuronNames(srcLayer)
        dstNames = _layerNeuronNames(dstLayer)
        if mask is not None:
            maskArr = np.asarray(mask, dtype=bool)
            if maskArr.shape != (len(srcNames), len(dstNames)):
                raise ValueError(
                    f"mask shape {maskArr.shape} does not match ({len(srcNames)}, {len(dstNames)})."
                )
        else:
            maskArr = None

        created: List[str] = []
        for j, dstName in enumerate(dstNames):
            rcName = f"{nodePrefix}_{j}"
            circuit.addRcNode(
                rcName,
                rBiasOhm=self.rBiasOhm if self.useCapacitiveEdges else self.rSynOhm,
                vRef=self.vB0,
                cGndF=0.0 if self.useCapacitiveEdges else self.cSynF,
                v0=self.vB0,
            )
            for i, srcName in enumerate(srcNames):
                if maskArr is not None and not maskArr[i, j]:
                    continue
                if self.useCapacitiveEdges:
                    circuit.connectToRc(srcName, rcName, cF=self.cSynF, srcNet=self.srcNet)
                else:
                    circuit.connectToRc(srcName, rcName, rOhm=self.rSynOhm, srcNet=self.srcNet)
            circuit.bindRcToNeuron(rcName, dstName)
            created.append(rcName)
        return created

    def extraPassives(self, numSrc: int, numDst: int) -> Dict[str, Any]:
        return {
            "resistors": int(numDst),
            "capacitors": int(numSrc * numDst),
            "tauPs": self.tauPs,
            "cutoffGhz": self.cutoffGhz,
        }


@dataclass
class RingAcCoupler:
    """Family 3 reciprocal ``v1``/``v2`` AC coupler with constant-``gBudgetUs`` shunting."""

    cCoupF: float = defaultRingCapF
    gBudgetUs: float = defaultGBudgetUs
    gBiasUs: float = 20.0
    z3PhaseGeometry: str = "signed"
    shilLock2To1: bool = False
    aShilV: float = 0.055
    minShuntUs: float = 1.0
    wiringFamily: WiringFamily = WiringFamily.family3RingCoupled

    def __post_init__(self) -> None:
        if self.z3PhaseGeometry not in validZ3Geometries:
            raise ValueError(
                f"z3PhaseGeometry={self.z3PhaseGeometry!r} must be one of {validZ3Geometries}."
            )
        self.cCoupF = float(self.cCoupF)
        self.gBudgetUs = float(self.gBudgetUs)
        self.gBiasUs = float(self.gBiasUs)

    def _netsForSign(self, sign: float) -> Tuple[str, str]:
        if self.z3PhaseGeometry == "ferromagnetic":
            return ("v1", "v1")
        if self.z3PhaseGeometry == "antiferromagnetic":
            return ("v1", "v2")
        return ("v1", "v1") if sign >= 0.0 else ("v1", "v2")

    def wireLayers(
        self,
        circuit: Any,
        srcLayer: Any,
        dstLayer: Any,
        weightsUs: np.ndarray,
        equalize: bool = True,
        vRefShunt: float = 0.0,
    ) -> Dict[str, float]:
        """Connect ``srcLayer`` and ``dstLayer`` with signed AC conductances ``[dst, src]`` (uS).

        Positive conductances wire ``v1 <-> v1`` (ferromagnetic); negative conductances
        wire ``v1 <-> v2`` (antiferromagnetic cross-stage ``Z3`` phase inversion).
        """
        srcNames = _layerNeuronNames(srcLayer)
        dstNames = _layerNeuronNames(dstLayer)
        gMat = np.asarray(weightsUs, dtype=np.float64)
        if gMat.shape != (len(dstNames), len(srcNames)):
            raise ValueError(
                f"weightsUs shape {gMat.shape} must match ({len(dstNames)}, {len(srcNames)})."
            )
        loads: Dict[str, float] = {nm: 0.0 for nm in srcNames + dstNames}
        for j, dstName in enumerate(dstNames):
            for i, srcName in enumerate(srcNames):
                gVal = float(gMat[j, i])
                mag = abs(gVal)
                if mag <= 1.0e-6:
                    continue
                netA, netB = self._netsForSign(gVal)
                circuit.addAcCoupler(srcName, netA, dstName, netB, rOhm=1.0e6 / mag, cF=self.cCoupF)
                loads[srcName] += mag
                loads[dstName] += mag

        if equalize:
            for nm, load in loads.items():
                if load > self.gBudgetUs + 1.0e-6:
                    raise ValueError(
                        f"Oscillator {nm!r} total load {load:.2f} uS exceeds gBudgetUs={self.gBudgetUs:.2f} uS."
                    )
                gSh = max(self.minShuntUs, self.gBudgetUs - load)
                circuit.addAcShunt(nm, "v1", rOhm=1.0e6 / gSh, vRef=vRefShunt, cF=self.cCoupF)
        return loads

    def wireGrid4Neighbor(
        self,
        circuit: Any,
        layer: Any,
        rows: int,
        cols: int,
        rFerroOhm: float = 36.0e3,
        equalize: bool = True,
        vRefShunt: float = 0.0,
    ) -> int:
        """Wire a 2D ``rows x cols`` oscillator lattice with matched border dummy shunts."""
        names = _layerNeuronNames(layer)
        if len(names) != int(rows) * int(cols):
            raise ValueError(
                f"Layer has {len(names)} neurons, expected {int(rows) * int(cols)} for {rows}x{cols}."
            )
        edges = 0
        deg = [0] * len(names)
        for r in range(int(rows)):
            for c in range(int(cols)):
                idx = r * int(cols) + c
                if c + 1 < int(cols):
                    nbr = idx + 1
                    circuit.addAcCoupler(names[idx], "v1", names[nbr], "v1", rOhm=float(rFerroOhm), cF=self.cCoupF)
                    deg[idx] += 1
                    deg[nbr] += 1
                    edges += 1
                if r + 1 < int(rows):
                    nbr = idx + int(cols)
                    circuit.addAcCoupler(names[idx], "v1", names[nbr], "v1", rOhm=float(rFerroOhm), cF=self.cCoupF)
                    deg[idx] += 1
                    deg[nbr] += 1
                    edges += 1
        if equalize:
            for idx, nm in enumerate(names):
                missing = 4 - deg[idx]
                for _ in range(missing):
                    circuit.addAcShunt(nm, "v1", rOhm=float(rFerroOhm), vRef=vRefShunt, cF=self.cCoupF)
        return edges


@dataclass
class TemporalTSummerCoupler:
    """Family 4 3-leg passive resistive T-summer coupler (200.4 kOhm port isolation)."""

    fInGhz: float = defaultInjectFreqGhz
    cInjF: float = defaultInjectCapF
    rInjOhm: float = defaultInjectOhm
    cLegF: float = defaultLegCapF
    rLegOhm: float = defaultLegOhm
    rShuntOhm: float = defaultShuntOhm
    vTh1: float = defaultVth1V
    vTh2: float = defaultVth2V
    cOutF: float = 6.0e-15
    rOutOhm: float = 100.0e3
    zIsoOhm: float = defaultZIsoOhm
    wiringFamily: WiringFamily = WiringFamily.family4TemporalT

    def wireLayers(
        self,
        circuit: Any,
        delayLayer: Any,
        coincLayer: Any,
        outLayer: Optional[Any] = None,
        nodePrefix: str = "tSum",
    ) -> List[str]:
        """Connect pairs of delay cells in ``delayLayer`` into ``coincLayer`` via T-summers.

        ``delayLayer`` must contain ``2 * coincLayer.size`` neurons ordered as
        ``(XD0_k, XD1_k)`` for each coincidence bin ``k``.
        """
        dNames = _layerNeuronNames(delayLayer)
        cNames = _layerNeuronNames(coincLayer)
        if len(dNames) != 2 * len(cNames):
            raise ValueError(
                f"delayLayer must have 2x neurons of coincLayer, got {len(dNames)} vs {len(cNames)}."
            )
        oNames: Sequence[str] = _layerNeuronNames(outLayer) if outLayer is not None else ()
        if outLayer is not None and len(oNames) != len(cNames):
            raise ValueError(
                f"outLayer size {len(oNames)} must match coincLayer size {len(cNames)}."
            )

        busNodes: List[str] = []
        for k, cName in enumerate(cNames):
            ms0 = f"{nodePrefix}_{k}_ms0"
            ms1 = f"{nodePrefix}_{k}_ms1"
            bus1 = f"{nodePrefix}_{k}_bus1"
            circuit.addRcNode(ms0, cGndF=0.05e-15, rBiasOhm=1.0e12, vRef=0.0, v0=0.0)
            circuit.addRcNode(ms1, cGndF=0.05e-15, rBiasOhm=1.0e12, vRef=0.0, v0=0.0)
            circuit.addRcNode(bus1, cGndF=0.08e-15, rBiasOhm=self.rShuntOhm, vRef=self.vTh1, v0=self.vTh1)
            circuit.connectToRc(dNames[2 * k], ms0, cF=self.cLegF)
            circuit.connectToRc(dNames[2 * k + 1], ms1, cF=self.cLegF)
            circuit.connectToRc(ms0, bus1, rOhm=self.rLegOhm)
            circuit.connectToRc(ms1, bus1, rOhm=self.rLegOhm)
            circuit.bindRcToNeuron(bus1, cName)
            busNodes.append(bus1)

            if outLayer is not None:
                stOut = f"{nodePrefix}_{k}_stOut"
                circuit.addRcNode(stOut, cGndF=0.10e-15, rBiasOhm=self.rOutOhm, vRef=self.vTh2, v0=self.vTh2)
                circuit.connectToRc(cName, stOut, cF=self.cOutF)
                circuit.bindRcToNeuron(stOut, oNames[k])
        return busNodes

    def attachDelayInjection(
        self,
        circuit: Any,
        neuronA: Union[str, int],
        neuronB: Union[str, int],
        lagPs: float,
        tDelay0S: float = 0.30e-9,
        ampV: float = 0.30,
    ) -> None:
        """Inject weak 25 GHz AC bursts with inter-tap lag ``lagPs`` into ring node ``v1``."""
        fHz = self.fInGhz * 1.0e9
        dly0 = float(tDelay0S)
        dly1 = dly0 + float(lagPs) * 1.0e-12
        amp = float(ampV)
        circuit.addAcInjection(
            neuronA,
            "v1",
            lambda t, d=dly0: np.where(t >= d, amp * np.cos(2.0 * np.pi * fHz * (t - d)), 0.0),
            rOhm=self.rInjOhm,
            cF=self.cInjF,
        )
        circuit.addAcInjection(
            neuronB,
            "v1",
            lambda t, d=dly1: np.where(t >= d, amp * np.cos(2.0 * np.pi * fHz * (t - d)), 0.0),
            rOhm=self.rInjOhm,
            cF=self.cInjF,
        )


__all__ = [
    "SharedBusCoupler",
    "RcSynapseCoupler",
    "RingAcCoupler",
    "TemporalTSummerCoupler",
]
