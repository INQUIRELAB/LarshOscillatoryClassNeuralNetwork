#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Unit tests for the larshNeuron composable API surface:
  - Process registry and 8-state index constants (including idxVtail == 4)
  - Graceful GPU discovery / CPU fallback and backend info dictionary
  - Model registry (all 17 models, family/kind filtering, case-insensitive aliases)
  - Core transistor counting math (13T vs 26T, zero-transistor passive pooling)
  - estimateTransistorCount on Family 1-4 modules, composeNetwork stacks, and presets
  - Optional PyTorch forward-pass shape checks (skipped cleanly when torch is absent)
  - NumPy encoders (Dct2Encoder, Fft2ComplexEncoder, Patch4x4Encoder, standardizeSplit)
  - Short single-neuron transient ODE sanity check
"""

from __future__ import annotations

import os
import sys

import numpy as np

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import larshNeuron as ln
from larshNeuron.families import (
    RcSynapseTile,
    RingAcCoupledTile,
    SharedBusCrossbar,
    TemporalTSummerTile,
    WiringFamily,
)
from larshNeuron.models import buildModel, getModelSpec, listModels
from larshNeuron.nn import (
    Dct2Encoder,
    Fft2ComplexEncoder,
    LarshMod6Linear,
    LarshPassiveAvgPool2d,
    LarshSpecBlock,
    Patch4x4Encoder,
    composeNetwork,
    countConvCoreTransistors,
    countDenseCoreTransistors,
    estimateTransistorCount,
    standardizeSplit,
)


def _requireTorchOrSkip():
    """Import torch or skip cleanly under pytest (returns None in standalone mode)."""
    try:
        import pytest
        return pytest.importorskip("torch")
    except ImportError:
        try:
            import torch
            return torch
        except ImportError:
            return None


def testProcessRegistryAndStateConstants() -> None:
    procs = ln.listProcesses()
    assert isinstance(procs, list) and "16nmFINFET" in procs

    proc = ln.getProcess("16nmFINFET")
    assert proc.name == "16nmFINFET"
    assert proc.thermalVoltage() > 0.0

    # 8-node continuous physical ODE state indices
    assert ln.numStates == 8
    assert ln.idxV1 == 0
    assert ln.idxV2 == 1
    assert ln.idxV3 == 2
    assert ln.idxVvgnd == 3
    assert ln.idxVtail == 4
    assert ln.idxVout == 5
    assert ln.idxVsrc == 6
    assert ln.idxVcap == 7

    indices = [
        ln.idxV1,
        ln.idxV2,
        ln.idxV3,
        ln.idxVvgnd,
        ln.idxVtail,
        ln.idxVout,
        ln.idxVsrc,
        ln.idxVcap,
    ]
    assert indices == list(range(8))
    assert len(ln.netNames) == 8
    assert len(ln.schematicNetNames) == 8
    assert ln.netNames[ln.idxVtail] == "vTail"
    assert ln.schematicNetNames[ln.idxVtail] == "net10"


def testGracefulGpuDiscoveryAndBackendInfo() -> None:
    active = ln.getActiveBackend()
    assert active in ("cpu", "gpu")
    avail = ln.isGpuAvailable()
    assert isinstance(avail, bool)
    if not avail:
        assert active == "cpu"

    info = ln.getBackendInfo()
    assert isinstance(info, dict)
    expectedKeys = {
        "deviceMode",
        "activeBackend",
        "lastRunBackend",
        "gpuAvailable",
        "gpuRuntime",
        "precMode",
        "thresholds",
    }
    assert expectedKeys.issubset(info.keys())
    assert info["activeBackend"] in ("cpu", "gpu")
    assert isinstance(info["gpuAvailable"], bool)
    assert isinstance(info["thresholds"], dict)


def testListModelsAndFiltering() -> None:
    allSpecs = listModels()
    assert len(allSpecs) == 17

    expectedCodes = {
        "M1", "M2", "M2C", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10",
        "H1", "H2", "H3", "H4", "H5", "LarshOmni",
    }
    assert {s.code for s in allSpecs} == expectedCodes

    pureSpecs = listModels(kind="pure")
    hybridSpecs = listModels(kind="hybrid")
    assert len(pureSpecs) == 11
    assert len(hybridSpecs) == 6
    assert {s.code for s in pureSpecs} | {s.code for s in hybridSpecs} == expectedCodes

    f1 = listModels(family=WiringFamily.family1SharedBus)
    f2 = listModels(family=WiringFamily.family2RcSynapse)
    f3 = listModels(family=WiringFamily.family3RingCoupled)
    f4 = listModels(family=WiringFamily.family4TemporalT)
    assert "M2" in {s.code for s in f1} and "M2C" in {s.code for s in f1}
    assert "M3" in {s.code for s in f2} and "M4" in {s.code for s in f2}
    assert "M5" in {s.code for s in f3} and "H3" in {s.code for s in f3}
    assert {s.code for s in f4} == {"M10", "H5"}

    f1Pure = listModels(family=WiringFamily.family1SharedBus, kind="pure")
    assert all(s.kind == "pure" for s in f1Pure)
    assert "M2" in {s.code for s in f1Pure}
    assert "H1" not in {s.code for s in f1Pure}


def testGetModelSpecAliasesAndCaseInsensitivity() -> None:
    assert getModelSpec("m1").code == "M1"
    assert getModelSpec("LarshRateNet").code == "M1"
    assert getModelSpec("M2").className == "LarshSpecNet"
    assert getModelSpec("specnet").code == "M2"
    assert getModelSpec("m2c").code == "M2C"
    assert getModelSpec("larshconvspecnet").code == "M2C"
    assert getModelSpec("Larsh-Omni").code == "LarshOmni"
    assert getModelSpec("larshomninet").code == "LarshOmni"
    assert getModelSpec("h5").className == "ChronoSpaceNet"
    assert getModelSpec("chronospace").code == "H5"

    for spec in listModels():
        assert getModelSpec(spec.code.lower()).code == spec.code
        assert getModelSpec(spec.className).code == spec.code
        assert getModelSpec(spec.displayName).code == spec.code

    raised = False
    try:
        getModelSpec("NonExistentModel999")
    except KeyError:
        raised = True
    assert raised, "Expected KeyError for unregistered model name."


def testTransistorCountingMath() -> None:
    # 32 -> 16 -> 10: ceil(32/16)*16 + ceil(16/16)*10 = 32 + 10 = 42 D=16 tiles
    d13 = countDenseCoreTransistors([32, 16, 10], differential26t=False)
    d26 = countDenseCoreTransistors([32, 16, 10], differential26t=True)
    assert d13["numD16Tiles"] == 42
    assert d26["numD16Tiles"] == 42
    assert d13["coreTransistors"] == 42 * 13
    assert d26["coreTransistors"] == 42 * 26
    assert d26["coreTransistors"] == 2 * d13["coreTransistors"]
    assert d13["numCapacitors"] == 42
    assert d26["numCapacitors"] == 84

    # Non-multiple of 16 rounds up cleanly: ceil(17/16) = 2 tiles per output
    dPad = countDenseCoreTransistors([17, 5], differential26t=False)
    assert dPad["numD16Tiles"] == 10
    assert dPad["coreTransistors"] == 130

    # Conv descriptor with passive 0-T avgpool2x2, divnorm, and antiphase stages
    baseLayers = [
        {"kind": "conv", "cIn": 1, "cOut": 8, "k": 4, "hOut": 9, "wOut": 9},
        {"kind": "dw", "c": 8, "k": 3, "hOut": 4, "wOut": 4},
        {"kind": "pw", "cIn": 8, "cOut": 16, "hOut": 4, "wOut": 4},
        {"kind": "fc", "dIn": 64, "dOut": 10},
    ]
    withPassive = [
        baseLayers[0],
        {"kind": "avgpool2x2"},
        {"kind": "divnorm"},
        baseLayers[1],
        baseLayers[2],
        {"kind": "avgpool2x2"},
        {"kind": "antiphase"},
        baseLayers[3],
    ]
    cBase26 = countConvCoreTransistors(baseLayers, differential26t=True)
    cPass26 = countConvCoreTransistors(withPassive, differential26t=True)
    cBase13 = countConvCoreTransistors(baseLayers, differential26t=False)

    assert cPass26["avgPoolExtraActiveTransistors"] == 0
    assert cPass26["timeMuxTransistors"] == cBase26["timeMuxTransistors"]
    assert cPass26["unrolledTransistors"] == cBase26["unrolledTransistors"]
    assert cPass26["numMacs"] == cBase26["numMacs"]
    assert cBase26["timeMuxTransistors"] == 2 * cBase13["timeMuxTransistors"]
    assert cBase26["unrolledTransistors"] > cBase26["timeMuxTransistors"]


def testEstimateTransistorCountOnFamilyModules() -> None:
    f1 = SharedBusCrossbar(32, 10, differential26t=False)
    f1Diff = SharedBusCrossbar(32, 10, differential26t=True)
    assert estimateTransistorCount(f1) == 2 * 10 * 13
    assert estimateTransistorCount(f1Diff) == 2 * 10 * 26

    f2 = RcSynapseTile(64, 16, differential26t=True)
    assert estimateTransistorCount(f2) == 4 * 16 * 26

    f3 = RingAcCoupledTile(numOscillators=34)
    assert estimateTransistorCount(f3) == 34 * 13

    f4 = TemporalTSummerTile(numUnits=7)
    assert estimateTransistorCount(f4) == 7 * 52

    bd = estimateTransistorCount([f1, f3, f4], includeBreakdown=True)
    assert isinstance(bd, dict)
    assert bd["coreTransistors"] == (2 * 10 * 13) + (34 * 13) + (7 * 52)


def testNumpyEncodersShapeAndDeterminism() -> None:
    rng = np.random.default_rng(123)
    imgsTrain = rng.uniform(0.0, 1.0, size=(12, 28, 28))
    imgsTest = rng.uniform(0.0, 1.0, size=(5, 28, 28))

    dct = Dct2Encoder(height=28, width=28, kDim=64, clipSigma=3.0)
    zTr1 = dct.fitTransform(imgsTrain)
    zTe1 = dct.transform(imgsTest)
    zTe2 = dct(imgsTest)
    assert zTr1.shape == (12, 64) and zTr1.dtype == np.float32
    assert zTe1.shape == (5, 64) and np.array_equal(zTe1, zTe2)
    assert float(np.max(np.abs(zTr1))) <= 1.0 + 1e-6

    fft = Fft2ComplexEncoder(height=28, width=28, kComplex=32)
    fTr = fft.fitTransform(imgsTrain)
    fTe1 = fft.transform(imgsTest)
    fTe2 = fft(imgsTest)
    assert fTr.shape == (12, 32) and np.iscomplexobj(fTr)
    assert fTe1.shape == (5, 32) and np.array_equal(fTe1, fTe2)

    patchEnc = Patch4x4Encoder(stride=3, pad=1, flattenSpatial=False)
    p4d = patchEnc(imgsTest)
    assert p4d.shape == (5, 9, 9, 16)
    patchFlat = Patch4x4Encoder(stride=3, pad=1, flattenSpatial=True)
    p3d = patchFlat(imgsTest)
    assert p3d.shape == (5, 81, 16)
    assert np.array_equal(p4d.reshape(5, 81, 16), p3d)

    split = standardizeSplit(zTr1, xVal=zTe1[:2], xTest=zTe1[2:], clipSigma=3.0)
    assert split["xTrain"].shape == (12, 64)
    assert split["xVal"].shape == (2, 64)
    assert split["xTest"].shape == (3, 64)
    assert float(np.max(np.abs(split["xTrain"]))) <= 1.0 + 1e-6
    assert float(np.max(np.abs(split["xTest"]))) <= 1.0 + 1e-6


def testTorchComposeNetworkAndComplexityScaling() -> None:
    torch = _requireTorchOrSkip()
    if torch is None:
        return

    stack = composeNetwork(
        layers=[
            LarshSpecBlock(32, 16, vdd=0.75, differential26t=True, useDivNorm=True),
            LarshMod6Linear(16, 4, vdd=0.75, differential26t=True),
        ],
        name="testStack",
    )
    # 32->16 (2*16*26 = 832T) + 16->4 (1*4*26 = 104T) = 936T
    assert estimateTransistorCount(stack) == (2 * 16 + 4) * 26

    # Passive average pooling layer contributes 0 active transistors
    poolLayer = LarshPassiveAvgPool2d()
    assert estimateTransistorCount(poolLayer) == 0

    x = torch.randn(3, 32)
    with torch.no_grad():
        y = stack(x)
    assert y.shape == (3, 4)
    assert torch.isfinite(y).all()

    presets = ("micro", "compact", "standard", "wide")
    for code in ("M2", "M3", "M4", "H4", "LarshOmni"):
        counts = [
            estimateTransistorCount(buildModel(code, inputDim=64, numClasses=10, complexity=p))
            for p in presets
        ]
        assert all(counts[i] < counts[i + 1] for i in range(len(presets) - 1)), (
            f"Expected strictly increasing transistor counts for {code}: {dict(zip(presets, counts))}"
        )

    m2cCounts = [
        estimateTransistorCount(buildModel("M2C", numClasses=10, complexity=p))
        for p in presets
    ]
    assert all(m2cCounts[i] <= m2cCounts[i + 1] for i in range(len(presets) - 1))
    assert m2cCounts[0] < m2cCounts[-1]


def testTorchModelForwardShapes() -> None:
    torch = _requireTorchOrSkip()
    if torch is None:
        return

    torch.manual_seed(0)
    batchSize = 2
    xVec = torch.randn(batchSize, 32)

    with torch.no_grad():
        for code in ("M1", "M2", "M3", "M4", "M6", "M8", "M9", "H1", "H2", "H4", "LarshOmni"):
            model = buildModel(code, inputDim=32, numClasses=6, complexity="micro")
            model.eval()
            out = model(xVec)
            assert out.shape == (batchSize, 6), f"{code} expected {(batchSize, 6)}, got {tuple(out.shape)}"
            assert torch.isfinite(out).all(), f"{code} emitted non-finite outputs."

        m2c = buildModel("M2C", numClasses=6, complexity="micro")
        m2c.eval()
        outImg = m2c(torch.randn(batchSize, 1, 28, 28))
        assert outImg.shape == (batchSize, 6)
        assert torch.isfinite(outImg).all()

        m10 = buildModel("M10", complexity="micro")
        m10.eval()
        outLag = m10(torch.tensor([-6.0, 6.0], dtype=torch.float32))
        assert outLag.shape[0] == batchSize
        assert torch.isfinite(outLag).all()


def testSingleNeuronShortTransientOde() -> None:
    net = ln.Circuit(process="16nmFINFET", vdd=0.90, vbias=0.50)
    net.addStimulus("stim", ln.dc(0.90))
    net.addNeuron("N0", inp="stim", out="out", vDram=0.80)
    res = net.simulate(tStop=0.8e-9, dt=0.25e-12, backend="numba", recordStride=4)

    assert res.y.ndim == 3 and res.y.shape[1:] == (1, ln.numStates)
    assert np.all(np.isfinite(res.y))

    tr = res.neuronTraces("N0")
    assert set(ln.netNames).issubset(tr.keys())
    assert "vTail" in tr and "vOut" in tr and "vCap" in tr

    m = ln.analyzeNeuronWaveform(
        t=tr["t"],
        vOut=tr["vOut"],
        iVdd=tr["iVdd"],
        vStim=tr["vStim"],
        vdd=0.90,
        vCap=tr["vCap"],
    )
    assert m["spikeCount"] > 10
    assert 30.0 < m["freqGhz"] < 80.0
    assert np.isfinite(m["epsFj"]) and m["epsFj"] > 0.0
    assert m["vOutSwingV"] > 0.40


def main() -> None:
    tests = [
        testProcessRegistryAndStateConstants,
        testGracefulGpuDiscoveryAndBackendInfo,
        testListModelsAndFiltering,
        testGetModelSpecAliasesAndCaseInsensitivity,
        testTransistorCountingMath,
        testEstimateTransistorCountOnFamilyModules,
        testNumpyEncodersShapeAndDeterminism,
        testTorchComposeNetworkAndComplexityScaling,
        testTorchModelForwardShapes,
        testSingleNeuronShortTransientOde,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} composable API checks passed.")


if __name__ == "__main__":
    main()
