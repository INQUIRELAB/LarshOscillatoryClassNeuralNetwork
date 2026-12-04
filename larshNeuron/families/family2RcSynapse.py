# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Family 2 (Passive RC Synapse Tile): concurrent forward-FM and backward-AM links."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Union

from .baseFamily import (
    CellOperatingConfig,
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    mod6TileDim,
)

minRcSynapseOhm: float = 24.0e3
maxRcSynapseOhm: float = 100.0e3
minRcSynapseCapF: float = 2.5e-15
maxRcSynapseCapF: float = 14.0e-15
defaultVb0BiasV: float = 0.52


class RcSynapseTile(LarshFamilyModule):
    """Family 2 passive RC inter-layer tile preventing anti-phase locking across layers.

    Low-pass RC links (``24`` to ``100 kOhm``, ``2.5`` to ``14 fF``, bias ``vB0 = 0.52 V``)
    integrate forward FM spike rates onto downstream M10 stimulus gates while carrying
    orthogonal backward AM error signals on ``vbias`` (M9 pull-down).
    """

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        rSynOhm: float = 50.0e3,
        cSynF: float = 6.0e-15,
        vB0: float = defaultVb0BiasV,
        rBiasOhm: float = 100.0e3,
        duplexAmFeedback: bool = True,
        amErrorFreqGhz: float = 1.9,
        memoryMode: Union[str, MemoryMode] = MemoryMode.modeAHold,
        differential26t: bool = True,
        vdd: float = 0.75,
        vbias: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
        tWinScale: float = 0.50,
        tileDim: int = mod6TileDim,
        config: Optional[CellOperatingConfig] = None,
    ) -> None:
        super().__init__(
            wiringFamily=WiringFamily.family2RcSynapse,
            config=config,
            memoryMode=memoryMode,
            evalTier=evalTier,
            vdd=vdd,
            vbias=vbias,
            differential26t=differential26t,
            tWinScale=tWinScale,
        )
        if int(inFeatures) <= 0 or int(outFeatures) <= 0:
            raise ValueError(
                f"inFeatures and outFeatures must be positive, got ({inFeatures}, {outFeatures})."
            )
        self.rSynOhm = float(rSynOhm)
        self.cSynF = float(cSynF)
        if not (minRcSynapseOhm <= self.rSynOhm <= maxRcSynapseOhm):
            raise ValueError(
                f"rSynOhm={self.rSynOhm} Ohm outside Family 2 range "
                f"[{minRcSynapseOhm}, {maxRcSynapseOhm}] Ohm."
            )
        if not (minRcSynapseCapF <= self.cSynF <= maxRcSynapseCapF):
            raise ValueError(
                f"cSynF={self.cSynF} F outside Family 2 range "
                f"[{minRcSynapseCapF}, {maxRcSynapseCapF}] F."
            )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.vB0 = float(vB0)
        self.rBiasOhm = float(rBiasOhm)
        self.duplexAmFeedback = bool(duplexAmFeedback)
        self.amErrorFreqGhz = float(amErrorFreqGhz)
        self.tileDim = int(tileDim)

    @property
    def tauPs(self) -> float:
        """Low-pass RC time constant ``R * C`` in picoseconds."""
        return self.rSynOhm * self.cSynF * 1.0e12

    @property
    def cutoffGhz(self) -> float:
        """Single-pole -3 dB low-pass cutoff frequency in GHz."""
        return 1.0 / (2.0 * math.pi * self.rSynOhm * self.cSynF) * 1.0e-9

    @property
    def numTilesTotal(self) -> int:
        return ((self.inFeatures + self.tileDim - 1) // self.tileDim) * self.outFeatures

    def extraPassives(self) -> Dict[str, Any]:
        """Count passive exterior synapse capacitors and bias/summing resistors."""
        return {
            "resistors": self.outFeatures,
            "capacitors": self.inFeatures * self.outFeatures,
            "rSynOhm": self.rSynOhm,
            "cSynF": self.cSynF,
            "vB0": self.vB0,
            "tauPs": self.tauPs,
            "cutoffGhz": self.cutoffGhz,
        }

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        tiles = self.numTilesTotal
        coreT = tiles * self.operatingConfig.transistorsPerUnit
        caps = tiles * self.operatingConfig.capacitorsPerUnit
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": self.inFeatures * self.outFeatures,
            "numCapacitors": caps,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "extraPassives": self.extraPassives(),
            "perLayer": [],
        }

    def wireIntoCircuit(
        self,
        circuit: Any,
        srcLayer: Any,
        dstLayer: Any,
        nodePrefix: str = "rcSyn",
        useCapacitiveEdges: bool = True,
    ) -> List[str]:
        """Insert one passive RC summing node per destination neuron and bind to M10."""
        srcNames = list(getattr(srcLayer, "neuronNames", getattr(srcLayer, "neuron_names", ())))
        dstNames = list(getattr(dstLayer, "neuronNames", getattr(dstLayer, "neuron_names", ())))
        rcNodes: List[str] = []
        for j, dstName in enumerate(dstNames):
            rcName = f"{nodePrefix}_{j}"
            circuit.addRcNode(
                rcName,
                rBiasOhm=self.rBiasOhm if useCapacitiveEdges else self.rSynOhm,
                vRef=self.vB0,
                cGndF=0.0 if useCapacitiveEdges else self.cSynF,
                v0=self.vB0,
            )
            for srcName in srcNames:
                if useCapacitiveEdges:
                    circuit.connectToRc(srcName, rcName, cF=self.cSynF)
                else:
                    circuit.connectToRc(srcName, rcName, rOhm=self.rSynOhm)
            circuit.bindRcToNeuron(rcName, dstName)
            rcNodes.append(rcName)
        return rcNodes

    def toSpec(self) -> Dict[str, Any]:
        spec = super().toSpec()
        spec.update({
            "inFeatures": self.inFeatures,
            "outFeatures": self.outFeatures,
            "rSynOhm": self.rSynOhm,
            "cSynF": self.cSynF,
            "vB0": self.vB0,
            "rBiasOhm": self.rBiasOhm,
            "duplexAmFeedback": self.duplexAmFeedback,
            "amErrorFreqGhz": self.amErrorFreqGhz,
            "extraPassives": self.extraPassives(),
        })
        return spec


__all__ = [
    "minRcSynapseOhm",
    "maxRcSynapseOhm",
    "minRcSynapseCapF",
    "maxRcSynapseCapF",
    "defaultVb0BiasV",
    "RcSynapseTile",
]
