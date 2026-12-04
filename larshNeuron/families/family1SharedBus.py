# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Family 1 (Shared-Bus Crossbar): zero extra exterior passives."""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from .baseFamily import (
    CellOperatingConfig,
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    mod6TileDim,
)


class SharedBusCrossbar(LarshFamilyModule):
    """Family 1 passive exterior wiring tile shorting M6-M9 outputs onto a shared bus.

    Supports both Mode A (``vWl = 0.0 V`` hold) and Mode B (``vWl = 1.25 V`` live AC
    bitline streaming into M12), Mod-6 ``D = 16`` I/Q frequency-multiplexed tiling,
    zero-transistor silent-shunt divisive normalization (``DivNorm``), and anti-phase
    predictive cancellation (``XERR``) with zero added exterior resistors or capacitors.
    """

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        memoryMode: Union[str, MemoryMode] = MemoryMode.modeBLiveAc,
        differential26t: bool = True,
        useDivNorm: bool = True,
        useAntiPhaseError: bool = False,
        vdd: float = 0.75,
        vbias: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
        tWinScale: float = 0.50,
        tileDim: int = mod6TileDim,
        config: Optional[CellOperatingConfig] = None,
    ) -> None:
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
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
        if int(tileDim) <= 0:
            raise ValueError(f"tileDim must be positive, got {tileDim}.")
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.tileDim = int(tileDim)
        self.useDivNorm = bool(useDivNorm)
        self.useAntiPhaseError = bool(useAntiPhaseError)

    @property
    def numTilesPerOutput(self) -> int:
        """Number of Mod-6 D=16 tiles required to span ``inFeatures``."""
        return (self.inFeatures + self.tileDim - 1) // self.tileDim

    @property
    def numTilesTotal(self) -> int:
        """Total number of D=16 crossbar tiles across all output channels."""
        return self.numTilesPerOutput * self.outFeatures

    def extraPassives(self) -> Dict[str, Any]:
        """Family 1 adds strictly zero exterior resistors or capacitors."""
        return {"resistors": 0, "capacitors": 0, "divNormBridgeT": 0, "xerrBridgeT": 0}

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        """Compute exact active transistor, capacitor, and MAC counts for this crossbar."""
        tiles = self.numTilesTotal
        coreT = tiles * self.operatingConfig.transistorsPerUnit
        caps = tiles * self.operatingConfig.capacitorsPerUnit
        macs = self.inFeatures * self.outFeatures
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": tiles,
            "numMacs": macs,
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
        connectivity: str = "dense",
    ) -> None:
        """Short ``srcLayer`` outputs directly onto ``dstLayer`` M10 gates via shared metal."""
        circuit.connectLayers(
            srcLayer,
            dstLayer,
            connectivity=connectivity,
            mode="directBus",
        )

    def toSpec(self) -> Dict[str, Any]:
        spec = super().toSpec()
        spec.update({
            "inFeatures": self.inFeatures,
            "outFeatures": self.outFeatures,
            "tileDim": self.tileDim,
            "useDivNorm": self.useDivNorm,
            "useAntiPhaseError": self.useAntiPhaseError,
            "extraPassives": self.extraPassives(),
        })
        return spec


__all__ = ["SharedBusCrossbar"]
