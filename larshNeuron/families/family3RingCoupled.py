# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Family 3 (Ring-Core v1/v2 AC-Coupled Tile): reciprocal phase coupling under G_budget."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np

from .baseFamily import (
    CellOperatingConfig,
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    transistorsPerCell,
)

defaultRingCapF: float = 20.0e-15
defaultGBudgetUs: float = 180.0
validZ3Geometries = ("ferromagnetic", "antiferromagnetic", "signed")


class RingAcCoupledTile(LarshFamilyModule):
    """Family 3 tile placing reciprocal top-metal RC couplers on ring nodes ``v1``/``v2``.

    Because the M6-M9 output buffer is unidirectional, bidirectional Kuramoto relaxation,
    annealed 2:1 SHIL Ising denoising, and Equilibrium Propagation couple directly onto
    internal ring nodes under a constant nodal-loading conductance budget (nominal
    ``gBudgetUs = 180.0 uS``) so edge and interior oscillators share the same loaded
    frequency. Cross-stage ``v1 <-> v2`` wiring exploits the ring's ``Z3`` +/-120 deg
    phase geometry for zero-transistor antiferromagnetic sign inversion.
    """

    def __init__(
        self,
        numOscillators: int,
        *,
        cCoupF: float = defaultRingCapF,
        rCoupOhm: float = 36.0e3,
        gBudgetUs: float = defaultGBudgetUs,
        gBiasUs: float = 20.0,
        shilLock2To1: bool = False,
        aShilV: float = 0.055,
        z3PhaseGeometry: str = "ferromagnetic",
        numEdges: Optional[int] = None,
        vdd: float = 0.90,
        vbias: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
        config: Optional[CellOperatingConfig] = None,
    ) -> None:
        super().__init__(
            wiringFamily=WiringFamily.family3RingCoupled,
            config=config,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            vbias=vbias,
            differential26t=False,
        )
        if int(numOscillators) <= 0:
            raise ValueError(f"numOscillators must be positive, got {numOscillators}.")
        if z3PhaseGeometry not in validZ3Geometries:
            raise ValueError(
                f"z3PhaseGeometry={z3PhaseGeometry!r} must be one of {validZ3Geometries}."
            )
        if float(gBudgetUs) <= 0.0:
            raise ValueError(f"gBudgetUs must be positive, got {gBudgetUs}.")
        if float(rCoupOhm) <= 0.0 or float(cCoupF) < 0.0:
            raise ValueError("rCoupOhm must be positive and cCoupF must be non-negative.")

        self.numOscillators = int(numOscillators)
        self.cCoupF = float(cCoupF)
        self.rCoupOhm = float(rCoupOhm)
        self.gBudgetUs = float(gBudgetUs)
        self.gBiasUs = float(gBiasUs)
        self.shilLock2To1 = bool(shilLock2To1)
        self.aShilV = float(aShilV)
        self.z3PhaseGeometry = str(z3PhaseGeometry)
        self.numEdges = int(numEdges) if numEdges is not None else 0

    @property
    def edgeConductanceUs(self) -> float:
        """Nominal single-coupler conductance in microsiemens."""
        return 1.0e6 / self.rCoupOhm

    def shuntConductanceUs(self, connectedConductanceUs: float, minShuntUs: float = 1.0) -> float:
        """Compute the dummy AC shunt conductance (uS) equalizing nodal load to ``gBudgetUs``."""
        remaining = self.gBudgetUs - float(connectedConductanceUs)
        return max(float(minShuntUs), remaining)

    def projectConductanceMatrix(
        self,
        gMatrixUs: np.ndarray,
        gMaxPerEdgeUs: Optional[float] = None,
    ) -> np.ndarray:
        """Project a signed conductance matrix [out, in] (uS) onto the ``gBudgetUs`` L1 ball."""
        g = np.array(gMatrixUs, dtype=np.float64, copy=True)
        lim = max(self.gBudgetUs - self.gBiasUs, 1.0)
        if gMaxPerEdgeUs is not None:
            g = np.clip(g, -float(gMaxPerEdgeUs), float(gMaxPerEdgeUs))
        rowSum = np.sum(np.abs(g), axis=1, keepdims=True)
        scale = np.minimum(1.0, lim / np.maximum(rowSum, 1.0e-12))
        return g * scale

    def pairNets(self, sign: float = 1.0) -> Tuple[str, str]:
        """Return the ring-core net pair ``(srcNet, dstNet)`` for the requested sign."""
        if self.z3PhaseGeometry == "ferromagnetic":
            return ("v1", "v1")
        if self.z3PhaseGeometry == "antiferromagnetic":
            return ("v1", "v2")
        return ("v1", "v1") if sign >= 0.0 else ("v1", "v2")

    def extraPassives(self) -> Dict[str, Any]:
        return {
            "resistors": self.numEdges + self.numOscillators,
            "capacitors": self.numEdges + self.numOscillators if self.cCoupF > 0.0 else 0,
            "cCoupF": self.cCoupF,
            "rCoupOhm": self.rCoupOhm,
            "gBudgetUs": self.gBudgetUs,
            "shilLock2To1": self.shilLock2To1,
            "z3PhaseGeometry": self.z3PhaseGeometry,
        }

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        coreT = self.numOscillators * transistorsPerCell
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": self.numEdges,
            "numCapacitors": self.numOscillators,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "extraPassives": self.extraPassives(),
            "perLayer": [],
        }

    def wireEdgesIntoCircuit(
        self,
        circuit: Any,
        edges: Iterable[Tuple[Union[str, int], Union[str, int], float]],
        equalizeNodes: Optional[Iterable[Union[str, int]]] = None,
        vRefShunt: float = 0.0,
    ) -> Dict[Union[str, int], float]:
        """Add reciprocal ``v1``/``v2`` AC couplers and constant-``gBudgetUs`` dummy shunts.

        Each tuple in ``edges`` is ``(nodeA, nodeB, conductanceUs)`` where negative
        conductance maps to cross-stage ``v1 <-> v2`` wiring under ``Z3`` symmetry.
        """
        nodeLoad: Dict[Union[str, int], float] = {}
        edgeCount = 0
        for a, b, gUs in edges:
            mag = abs(float(gUs))
            if mag <= 1.0e-9:
                continue
            netA, netB = self.pairNets(sign=gUs)
            circuit.addAcCoupler(a, netA, b, netB, rOhm=1.0e6 / mag, cF=self.cCoupF)
            nodeLoad[a] = nodeLoad.get(a, 0.0) + mag
            nodeLoad[b] = nodeLoad.get(b, 0.0) + mag
            edgeCount += 1

        if equalizeNodes is not None:
            for nid in equalizeNodes:
                load = nodeLoad.get(nid, 0.0)
                if load > self.gBudgetUs + 1.0e-6:
                    raise ValueError(
                        f"Node {nid!r} load {load:.2f} uS exceeds gBudgetUs={self.gBudgetUs:.2f} uS."
                    )
                gSh = self.shuntConductanceUs(load)
                circuit.addAcShunt(nid, "v1", rOhm=1.0e6 / gSh, vRef=vRefShunt, cF=self.cCoupF)
        self.numEdges = edgeCount
        return nodeLoad

    def toSpec(self) -> Dict[str, Any]:
        spec = super().toSpec()
        spec.update({
            "numOscillators": self.numOscillators,
            "numEdges": self.numEdges,
            "cCoupF": self.cCoupF,
            "rCoupOhm": self.rCoupOhm,
            "gBudgetUs": self.gBudgetUs,
            "gBiasUs": self.gBiasUs,
            "shilLock2To1": self.shilLock2To1,
            "aShilV": self.aShilV,
            "z3PhaseGeometry": self.z3PhaseGeometry,
            "extraPassives": self.extraPassives(),
        })
        return spec


__all__ = [
    "defaultRingCapF",
    "defaultGBudgetUs",
    "validZ3Geometries",
    "RingAcCoupledTile",
]
