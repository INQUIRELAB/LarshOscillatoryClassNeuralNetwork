# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Diagnostic and publication-grade dynamical-systems plotting utilities for ``larshNeuron``.
"""

from .dynamicsPlots import (
    applyPublicationStyle,
    plotCat3ClarkeAndCylindrical,
    plotCat3DrivingCurrents,
    plotCat3PhasePortraits,
    plotCat4_1dContinuationAndExcitability,
    plotCat4_2dVstimVdd,
    plotCat4_2dVstimVdram,
    plotCat4FloquetIprcNullclines,
    plotCat4SpectreVsOdeParity,
)
from .fhnStylePlots import (
    plotFhnAtlas01GlobalBifurcation,
    plotFhnAtlas02Nullclines2dAndWaveformMorph,
    plotFhnAtlas03ReviewerRobustness,
)
from .plotting import plotNetworkOutputs, plotNeuron

__all__ = [
    "plotNeuron",
    "plotNetworkOutputs",
    "applyPublicationStyle",
    "plotCat3DrivingCurrents",
    "plotCat3PhasePortraits",
    "plotCat3ClarkeAndCylindrical",
    "plotCat4_1dContinuationAndExcitability",
    "plotCat4_2dVstimVdram",
    "plotCat4_2dVstimVdd",
    "plotCat4FloquetIprcNullclines",
    "plotCat4SpectreVsOdeParity",
    "plotFhnAtlas01GlobalBifurcation",
    "plotFhnAtlas02Nullclines2dAndWaveformMorph",
    "plotFhnAtlas03ReviewerRobustness",
]
