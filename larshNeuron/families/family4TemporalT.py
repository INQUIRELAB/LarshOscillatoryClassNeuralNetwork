# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Family 4 (Temporal T-Summer Tile): 52T picosecond coincidence detector."""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np

from .baseFamily import (
    CellOperatingConfig,
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    transistorsPerCell,
)

cellsPerJeffressUnit: int = 4
transistorsPerJeffressUnit: int = cellsPerJeffressUnit * transistorsPerCell
defaultInjectFreqGhz: float = 25.0
defaultInjectCapF: float = 20.0e-15
defaultInjectOhm: float = 30.0e3
defaultLegCapF: float = 10.0e-15
defaultLegOhm: float = 65.0e3
defaultShuntOhm: float = 60.0e3
defaultVth1V: float = 0.34
defaultVth2V: float = 0.21
defaultZIsoOhm: float = 200.4e3


class TemporalTSummerTile(LarshFamilyModule):
    """Family 4 exterior wiring tile for picosecond Jeffress coincidence detection.

    Weak 25 GHz AC injection (``20 fF`` + ``30 kOhm``) into internal ring node ``v1``
    breaks ``Z3`` latch symmetry on two delay cells (``XD0``, ``XD1``). A three-leg
    passive T-summer (``10 fF`` + ``65 kOhm`` series legs, ``60 kOhm`` shunt to
    ``vTh1 = 0.34 V``, port-to-port isolation ``zIso = 200.4 kOhm``) feeds coincidence
    cell ``XCOINC`` and output shaping cell ``XOUT`` for 52 active transistors per unit.
    """

    def __init__(
        self,
        numUnits: int = 1,
        *,
        fInGhz: float = defaultInjectFreqGhz,
        cInjF: float = defaultInjectCapF,
        rInjOhm: float = defaultInjectOhm,
        cLegF: float = defaultLegCapF,
        rLegOhm: float = defaultLegOhm,
        rShuntOhm: float = defaultShuntOhm,
        vTh1: float = defaultVth1V,
        vTh2: float = defaultVth2V,
        cOutF: float = 6.0e-15,
        rOutOhm: float = 100.0e3,
        zIsoOhm: float = defaultZIsoOhm,
        vdd: float = 0.90,
        vbias: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
        config: Optional[CellOperatingConfig] = None,
    ) -> None:
        super().__init__(
            wiringFamily=WiringFamily.family4TemporalT,
            config=config,
            memoryMode=MemoryMode.modeAHold,
            evalTier=evalTier,
            vdd=vdd,
            vbias=vbias,
            differential26t=False,
        )
        if int(numUnits) <= 0:
            raise ValueError(f"numUnits must be positive, got {numUnits}.")
        self.numUnits = int(numUnits)
        self.fInGhz = float(fInGhz)
        self.cInjF = float(cInjF)
        self.rInjOhm = float(rInjOhm)
        self.cLegF = float(cLegF)
        self.rLegOhm = float(rLegOhm)
        self.rShuntOhm = float(rShuntOhm)
        self.vTh1 = float(vTh1)
        self.vTh2 = float(vTh2)
        self.cOutF = float(cOutF)
        self.rOutOhm = float(rOutOhm)
        self.zIsoOhm = float(zIsoOhm)

    @property
    def analyticTNetworkTransferOhm(self) -> float:
        """DC trans-impedance ``2*R_leg + R_leg^2 / R_shunt`` between the two T-summer ports."""
        return 2.0 * self.rLegOhm + (self.rLegOhm ** 2) / max(self.rShuntOhm, 1.0)

    def extraPassives(self) -> Dict[str, Any]:
        # Per unit: 2 injection RC taps, 2 T-summer legs, 1 shunt R, 1 output coupling RC.
        return {
            "resistors": 6 * self.numUnits,
            "capacitors": 5 * self.numUnits,
            "fInGhz": self.fInGhz,
            "cInjF": self.cInjF,
            "rInjOhm": self.rInjOhm,
            "cLegF": self.cLegF,
            "rLegOhm": self.rLegOhm,
            "rShuntOhm": self.rShuntOhm,
            "vTh1": self.vTh1,
            "vTh2": self.vTh2,
            "zIsoOhm": self.zIsoOhm,
        }

    def coreTransistorBreakdown(self) -> Dict[str, Any]:
        coreT = self.numUnits * transistorsPerJeffressUnit
        caps = self.numUnits * cellsPerJeffressUnit
        return {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": 0,
            "numMacs": 0,
            "numCapacitors": caps,
            "family": self.wiringFamily.value,
            "memoryMode": self.memoryMode.value,
            "extraPassives": self.extraPassives(),
            "perLayer": [],
        }

    def buildUnitCircuit(
        self,
        w0: float,
        w1: float,
        lagPs: float,
        mismatch: Optional[np.ndarray] = None,
    ) -> Any:
        """Construct the 52T 4-cell physical Circuit for one coincidence detector bin."""
        from ..core.primitives import build52tJeffressCircuit

        return build52tJeffressCircuit(
            float(w0),
            float(w1),
            float(lagPs),
            vTh1=self.vTh1,
            vTh2=self.vTh2,
            fInGhz=self.fInGhz,
            mismatch=mismatch,
        )

    def toSpec(self) -> Dict[str, Any]:
        spec = super().toSpec()
        spec.update({
            "numUnits": self.numUnits,
            "transistorsPerUnit": transistorsPerJeffressUnit,
            "fInGhz": self.fInGhz,
            "cInjF": self.cInjF,
            "rInjOhm": self.rInjOhm,
            "cLegF": self.cLegF,
            "rLegOhm": self.rLegOhm,
            "rShuntOhm": self.rShuntOhm,
            "vTh1": self.vTh1,
            "vTh2": self.vTh2,
            "zIsoOhm": self.zIsoOhm,
            "extraPassives": self.extraPassives(),
        })
        return spec


__all__ = [
    "cellsPerJeffressUnit",
    "transistorsPerJeffressUnit",
    "defaultInjectFreqGhz",
    "defaultInjectCapF",
    "defaultInjectOhm",
    "defaultLegCapF",
    "defaultLegOhm",
    "defaultShuntOhm",
    "defaultVth1V",
    "defaultVth2V",
    "defaultZIsoOhm",
    "TemporalTSummerTile",
]
