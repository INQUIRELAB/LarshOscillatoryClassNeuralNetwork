# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Unit verification suite for spike detection in larshNeuron.core.metrics.

Covers four 16 nm FinFET waveform edge cases plus live ODE checks:
  1. Uniform 0.90 V full-rail spike train with 20-50 mV double-hump plateau,
     0.18 V diode shoulder, and sub-5 ps multi-driver shoulder wiggle (no double-count).
  2. Silent 0.30 V cell with 24 mV ripple and -50 mV / -100 mV M10 C_gd startup kick (0 spikes).
  3. Deep FO=1 AM variable-amplitude spike train (synthetic and live 16 nm ODE;
     0 dropped cycles and separate fullSwingSpikeCount vs spikeCount).
  4. Trace starting at 0.00 V then oscillating in top 20% of VDD (0.72 -> 0.90 V)
     alongside a 1.12 V overshoot spike (startup and mid-train overshoot).
  5. Live 16 nm FinFET ODE verification of res.metrics(..., detectOn="v1"),
     silent vs active operating points, and option validation.
"""

from __future__ import annotations

import os
import sys

import numpy as np

repoRoot = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import larshNeuron as ln


def _makeBaseSignals(t: np.ndarray, vdd: float = 0.90):
    vStim = np.where((t >= 0.05e-9) & (t <= t[-1] - 0.05e-9), vdd, 0.0)
    iVdd = np.full_like(t, 20e-6)
    return vStim, iVdd


def testCase1FullRailDoubleHumpAndDiodeShoulder() -> None:
    """Full-rail 0.90 V spikes with plateau dip, diode shoulder, and fast wiggle must not double-count."""
    vdd = 0.90
    dt = 0.25e-12
    t = np.arange(0.0, 0.40e-9, dt)
    vStim, iVdd = _makeBaseSignals(t, vdd)

    nExpected = 10
    period = 20e-12
    vOut = np.zeros_like(t)
    t0 = 0.08e-9
    for k in range(nExpected):
        tc = t0 + k * period
        tau = t - tc
        main = 0.90 * np.exp(-0.5 * ((tau - 6e-12) / 3.2e-12) ** 4)
        dip = -0.045 * np.exp(-0.5 * ((tau - 6e-12) / 0.8e-12) ** 2)
        shoulder = 0.18 * np.exp(-0.5 * ((tau - 12.0e-12) / 1.4e-12) ** 2)
        wiggle = (
            -0.095 * np.exp(-0.5 * ((tau - 7.2e-12) / 0.45e-12) ** 2)
            if k == 3
            else 0.0
        )
        vOut = np.maximum(vOut, np.clip(main + dip + wiggle, 0.0, 1.0))
        vOut = np.maximum(vOut, shoulder)

    m = ln.analyzeNeuronWaveform(t, vOut, iVdd, vStim, vdd=vdd)
    assert int(m["spikeCount"]) == nExpected, f"Expected {nExpected}, got {m['spikeCount']}"
    assert int(m["fullSwingSpikeCount"]) == nExpected, (
        f"Expected {nExpected} full-swing, got {m['fullSwingSpikeCount']}"
    )
    assert abs(m["freqGhz"] - 50.0) < 0.5, f"Expected ~50 GHz, got {m['freqGhz']:.3f}"

    tS = np.arange(0.0, 0.16e-9, dt)
    vsS, ivS = _makeBaseSignals(tS, vdd)
    tauS = tS - 0.07e-9
    vSingle = np.maximum(
        np.clip(
            0.90 * np.exp(-0.5 * ((tauS - 6e-12) / 3.2e-12) ** 4)
            - 0.045 * np.exp(-0.5 * ((tauS - 6e-12) / 0.8e-12) ** 2),
            0.0,
            1.0,
        ),
        0.18 * np.exp(-0.5 * ((tauS - 12.0e-12) / 1.4e-12) ** 2),
    )
    ms = ln.analyzeNeuronWaveform(tS, vSingle, ivS, vsS, vdd=vdd)
    assert int(ms["spikeCount"]) == 1, f"Single spike expected 1, got {ms['spikeCount']}"
    assert int(ms["fullSwingSpikeCount"]) == 1
    assert np.isfinite(ms["firstSpikeLatencyPs"]) and ms["firstSpikeLatencyPs"] > 0.0
    print(
        f"[PASS] Case 1: {int(m['spikeCount'])}/{nExpected} spikes "
        f"(full={int(m['fullSwingSpikeCount'])}, f={m['freqGhz']:.2f} GHz), single={int(ms['spikeCount'])}"
    )


def testCase2SilentCellRippleAndCgdKick() -> None:
    """Silent 0.30 V cell with 24 mV ripple and -50/-100 mV C_gd startup kick must report 0 spikes."""
    vdd = 0.90
    dt = 0.25e-12
    t = np.arange(0.0, 0.50e-9, dt)
    vStim, iVdd = _makeBaseSignals(t, vdd)

    tOn = 0.05e-9
    kick50 = -0.050 * np.exp(-0.5 * ((t - (tOn + 2.0e-12)) / 1.5e-12) ** 2)
    ripple = 0.012 * np.sin(2.0 * np.pi * 55e9 * t)
    vOut = 0.30 + kick50 + ripple

    m = ln.analyzeNeuronWaveform(t, vOut, iVdd, vStim, vdd=vdd)
    assert int(m["spikeCount"]) == 0, f"Expected 0 spikes, got {m['spikeCount']}"
    assert int(m["fullSwingSpikeCount"]) == 0
    assert m["freqGhz"] == 0.0

    kick100 = -0.100 * np.exp(-0.5 * ((t - (tOn + 2.0e-12)) / 1.5e-12) ** 2)
    vOutHarsh = 0.30 + kick100 + ripple
    mH = ln.analyzeNeuronWaveform(t, vOutHarsh, iVdd, vStim, vdd=vdd)
    assert int(mH["spikeCount"]) == 0, f"Harsh kick expected 0 spikes, got {mH['spikeCount']}"
    assert int(mH["fullSwingSpikeCount"]) == 0
    print(
        f"[PASS] Case 2: silent 0.30 V (-50 mV kick + 24 mV ripple -> {int(m['spikeCount'])} spikes; "
        f"-100 mV kick -> {int(mH['spikeCount'])} spikes)"
    )


def testCase3DeepFo1AmVariableAmplitude() -> None:
    """Deep FO=1 AM variable-amplitude spike train (synthetic and live 16 nm ODE) must drop 0 cycles."""
    vdd = 0.90
    dt = 0.25e-12
    nExpected = 20
    period = 20e-12
    t = np.arange(0.0, 0.52e-9, dt)
    vStim, iVdd = _makeBaseSignals(t, vdd)

    # Start and end on valleys inside [0.06, 0.46] ns so all 20 peaks are bracketed
    tWin = t - 0.06e-9
    inTrain = (tWin >= 0.0) & (tWin <= nExpected * period)
    phase = 2.0 * np.pi * (tWin / period)
    # Envelope dips to 0.11 V (12.2% VDD) mid-train, 0.90 V at both ends (top-anchored AM)
    env = 0.11 + 0.79 * 0.5 * (1.0 + np.cos(2.0 * np.pi * tWin / (nExpected * period)))
    vTrain = 0.90 - env * 0.5 * (1.0 + np.cos(phase))
    vOut = np.where(inTrain, vTrain, 0.90 - env[np.argmax(inTrain)])
    vOut[~inTrain] = 0.0

    m = ln.analyzeNeuronWaveform(t, vOut, iVdd, vStim, vdd=vdd)
    assert int(m["spikeCount"]) == nExpected, f"Synthetic deep-AM expected {nExpected}, got {m['spikeCount']}"
    assert 0 < int(m["fullSwingSpikeCount"]) < nExpected, (
        f"Expected partial fullSwingSpikeCount (0 < k < {nExpected}), got {m['fullSwingSpikeCount']}"
    )
    assert abs(m["freqGhz"] - 50.0) < 0.5, f"Expected ~50 GHz, got {m['freqGhz']:.3f}"

    net = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=False)
    net.addStimulus("stim0", ln.pulse(0.90, delay=0.20e-9, width=1.60e-9))
    vbFn = lambda tArr: 0.40 + 0.22 * np.sin(2.0 * np.pi * 1.25e9 * tArr)
    net.addNeuron("N0", inp="stim0", out="bus", vDram=0.80, vdd=0.90, vbias=vbFn)
    net.addNeuron("N1", inp="bus", out="out1", vDram=0.70, vdd=0.90, vbias=0.50)
    res = net.simulate(tStop=2.0e-9, dt=0.25e-12, backend="numba", recordStride=2)

    mVout = res.metrics("N0", detectOn="vOut")
    mV1 = res.metrics("N0", detectOn="v1")
    assert abs(mVout["spikeCount"] - mV1["spikeCount"]) <= 1, (
        f"FO=1 AM dropped cycles: vOut={mVout['spikeCount']}, v1={mV1['spikeCount']}"
    )
    assert abs(mVout["freqGhz"] - mV1["freqGhz"]) / mV1["freqGhz"] < 0.01, (
        f"FO=1 AM freq mismatch: vOut={mVout['freqGhz']:.3f} vs v1={mV1['freqGhz']:.3f} GHz"
    )
    print(
        f"[PASS] Case 3: synthetic deep-AM {int(m['spikeCount'])}/{nExpected} "
        f"(full={int(m['fullSwingSpikeCount'])}); live 16nm FO=1 AM "
        f"vOut={int(mVout['spikeCount'])} vs v1={int(mV1['spikeCount'])} spikes "
        f"({mVout['freqGhz']:.2f} vs {mV1['freqGhz']:.2f} GHz, full={int(mVout['fullSwingSpikeCount'])})"
    )


def testCase4ZeroStartTop20AndOvershoot() -> None:
    """Trace starting at 0 V then oscillating in top 20% of VDD alongside 1.12 V overshoot."""
    vdd = 0.90
    dt = 0.25e-12
    period = 20e-12
    nTop20 = 12

    t = np.arange(0.0, 0.42e-9, dt)
    vStim, iVdd = _makeBaseSignals(t, vdd)
    tRel = t - 0.06e-9
    vOut = np.zeros_like(t)

    # First cycle: 0.00 V -> 1.12 V peak -> 0.72 V trough
    m0 = (tRel >= 0.0) & (tRel < period)
    phi0 = tRel[m0] / period
    vFirst = np.where(
        phi0 <= 0.5,
        1.12 * 0.5 * (1.0 - np.cos(2.0 * np.pi * phi0)),
        0.72 + (1.12 - 0.72) * 0.5 * (1.0 + np.cos(2.0 * np.pi * (phi0 - 0.5))),
    )
    vOut[m0] = vFirst

    # Next 12 cycles strictly inside [0.72, 0.90] V
    mRest = (tRel >= period) & (tRel <= (1 + nTop20) * period)
    vOut[mRest] = 0.81 - 0.09 * np.cos(2.0 * np.pi * (tRel[mRest] - period) / period)
    vOut[tRel > (1 + nTop20) * period] = 0.72

    mA = ln.analyzeNeuronWaveform(t, vOut, iVdd, vStim, vdd=vdd)
    assert int(mA["spikeCount"]) == 1 + nTop20, (
        f"Case 4a expected {1 + nTop20} spikes, got {mA['spikeCount']}"
    )
    assert int(mA["fullSwingSpikeCount"]) == 1, (
        f"Case 4a expected 1 full-swing overshoot spike, got {mA['fullSwingSpikeCount']}"
    )
    assert abs(mA["freqGhz"] - 50.0) < 0.5, f"Case 4a freq expected ~50 GHz, got {mA['freqGhz']:.3f}"
    assert abs(mA["vOutSwingV"] - 0.18) < 0.01, f"Case 4a steady swing expected ~0.18 V, got {mA['vOutSwingV']:.3f}"

    # Mid-train 1.12 V overshoot flanked by 6 top-20% cycles on each side
    vMid = np.zeros_like(t)
    mr = (tRel >= 0.0) & (tRel < 0.5 * period)
    vMid[mr] = 0.72 * (tRel[mr] / (0.5 * period))
    tOsc = tRel - 0.5 * period
    mOsc = (tOsc >= 0.0) & (tOsc <= (nTop20 + 1) * period)
    cycIdx = np.floor(tOsc[mOsc] / period).astype(int)
    localPh = (tOsc[mOsc] / period) - cycIdx
    ampCyc = np.where(cycIdx == 6, 1.12 - 0.72, 0.90 - 0.72)
    vMid[mOsc] = 0.72 + ampCyc * 0.5 * (1.0 - np.cos(2.0 * np.pi * localPh))
    vMid[tOsc > (nTop20 + 1) * period] = 0.72

    mB = ln.analyzeNeuronWaveform(t, vMid, iVdd, vStim, vdd=vdd)
    assert int(mB["spikeCount"]) == 1 + nTop20, (
        f"Case 4b expected {1 + nTop20} spikes, got {mB['spikeCount']}"
    )
    assert int(mB["fullSwingSpikeCount"]) == 1, (
        f"Case 4b expected 1 full-swing spike, got {mB['fullSwingSpikeCount']}"
    )
    assert abs(mB["freqGhz"] - 50.0) < 0.5, f"Case 4b freq expected ~50 GHz, got {mB['freqGhz']:.3f}"
    print(
        f"[PASS] Case 4: startup-overshoot={int(mA['spikeCount'])} (full={int(mA['fullSwingSpikeCount'])}, "
        f"steadySw={mA['vOutSwingV']:.3f} V); mid-overshoot={int(mB['spikeCount'])} "
        f"(full={int(mB['fullSwingSpikeCount'])}, f={mB['freqGhz']:.2f} GHz)"
    )


def testCase5DetectOnV1AndApiOptions() -> None:
    """Verify res.metrics(..., detectOn='v1'), silent 0.30 V ODE, and option validation."""
    # Vbias = 0.05 V starves M7 pull-down under FO=1 load while internal ring node v1 swings full rail
    net = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=False)
    net.addStimulus("s0", ln.pulse(0.90, delay=0.20e-9, width=1.20e-9))
    net.addNeuron("N_ext", inp="s0", out="o_ext", vDram=0.80, vdd=0.90, vbias=0.05)
    net.addNeuron("N_ext_load", inp="o_ext", out="o_ext_l", vDram=0.70, vdd=0.90, vbias=0.50)
    net.addNeuron("N_nom", inp="s0", out="o_nom", vDram=0.90, vdd=0.90, vbias=0.50)
    net.addNeuron("N_sil", inp="s0", out="o_sil", vDram=0.30, vdd=0.90, vbias=0.50)
    res = net.simulate(tStop=1.6e-9, dt=0.25e-12, backend="numba", recordStride=2)

    mExtV1 = res.metrics("N_ext", detectOn="v1")
    assert mExtV1["spikeCount"] > 40, f"Expected >40 v1 cycles, got {mExtV1['spikeCount']}"
    assert mExtV1["freqGhz"] > 40.0, f"Expected >40 GHz on v1, got {mExtV1['freqGhz']:.2f}"
    assert np.isfinite(mExtV1["epsFj"]) and mExtV1["epsFj"] > 0.0
    assert mExtV1["vOutSwingV"] < 0.36, (
        f"Expected attenuated vOut swing < 0.36 V, got {mExtV1['vOutSwingV']:.3f}"
    )
    assert int(mExtV1["fullSwingSpikeCount"]) == 0, (
        f"Expected 0 full-rail vOut spikes, got {mExtV1['fullSwingSpikeCount']}"
    )

    mNom = res.metrics("N_nom")
    mNomV1 = res.metrics("N_nom", detectOn="v1")
    assert mNom["spikeCount"] > 60
    assert int(mNom["fullSwingSpikeCount"]) == int(mNom["spikeCount"])
    assert int(mNomV1["fullSwingSpikeCount"]) >= int(mNomV1["spikeCount"]) - 1
    assert 62.0 < mNom["freqGhz"] < 69.0
    assert abs(mNom["freqGhz"] - mNomV1["freqGhz"]) < 0.2

    mSil = res.metrics("N_sil")
    assert int(mSil["spikeCount"]) == 0
    assert int(mSil["fullSwingSpikeCount"]) == 0

    raised = False
    try:
        res.metrics("N_nom", detectOn="invalid_node")
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for invalid detectOn"

    summ = res.summary(detectOn="v1")
    assert set(summ.keys()) == {"N_ext", "N_ext_load", "N_nom", "N_sil"}
    assert summ["N_ext"]["freqGhz"] == mExtV1["freqGhz"]

    print(
        f"[PASS] Case 5: detectOn='v1' (N_ext f={mExtV1['freqGhz']:.2f} GHz, "
        f"vOutSw={mExtV1['vOutSwingV'] * 1e3:.1f} mV, full={int(mExtV1['fullSwingSpikeCount'])}); "
        f"N_nom={mNom['freqGhz']:.2f} GHz ({int(mNom['fullSwingSpikeCount'])}/{int(mNom['spikeCount'])}); "
        f"N_sil={int(mSil['spikeCount'])} spikes"
    )


if __name__ == "__main__":
    testCase1FullRailDoubleHumpAndDiodeShoulder()
    testCase2SilentCellRippleAndCgdKick()
    testCase3DeepFo1AmVariableAmplitude()
    testCase4ZeroStartTop20AndOvershoot()
    testCase5DetectOnV1AndApiOptions()
    print("\nAll 5 metrics unit suites passed.")
