# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Pure (M1-M10, M2C) and cross-family hybrid (H1-H5, LarshOmni) model zoo."""

from .hybridModels import (
    ChronoSpaceNet,
    ContinualHealNet,
    IsingSpecNet,
    LarshOmniNet,
    SpectralEpNet,
    VsaDuplexNet,
)
from .pureModels import (
    LarshConvSpecNet,
    LarshDuplexNet,
    LarshEquilibNet,
    LarshJeffressNet,
    LarshPhaseNet,
    LarshRateNet,
    LarshReward3fNet,
    LarshSpecNet,
    LarshSpectralFfNet,
    LarshVsaNet,
    LarshWalshMgdNet,
)
from .registry import (
    ModelSpec,
    buildModel,
    complexityPresets,
    getModelSpec,
    listModels,
)

__all__ = [
    "ModelSpec",
    "complexityPresets",
    "listModels",
    "getModelSpec",
    "buildModel",
    "LarshRateNet",
    "LarshSpecNet",
    "LarshConvSpecNet",
    "LarshDuplexNet",
    "LarshWalshMgdNet",
    "LarshEquilibNet",
    "LarshSpectralFfNet",
    "LarshPhaseNet",
    "LarshVsaNet",
    "LarshReward3fNet",
    "LarshJeffressNet",
    "VsaDuplexNet",
    "SpectralEpNet",
    "IsingSpecNet",
    "ContinualHealNet",
    "ChronoSpaceNet",
    "LarshOmniNet",
]
