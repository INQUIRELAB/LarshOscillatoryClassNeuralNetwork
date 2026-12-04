# Validation & Spectre-vs-ODE Parity Suite

This directory contains the 66-gate P0-P6 Spectre-vs-ODE parity suite, standalone core unit tests, composable API tests, and backend throughput benchmarks for `larshNeuron` (8-node 16 nm FinFET continuous physical ODE model of the 13T+1C Larsh Neuron).

Proprietary 16 nm PDK files and Spectre reference waveforms are **not** bundled. All 66 parity gates, unit tests, and composable API tests run standalone against the calibrated Python ODE engine. When external Spectre reference reports or waveforms are available locally, pass `--spectreDataDir <path>` or set `LARSH_SPECTRE_DATA_DIR` to enable overlay plots and optional waveform comparisons.

---

## 1. 66-Gate P0-P6 Parity Summary

Frozen parity outputs from the 16 nm FinFET reference run are stored in `validation/results/`. All **66 / 66** checks pass (`all_pass: true` across P0-P6):

| Stage | Script | Result JSON | Gates Passed | Reference Wall Time | Headline Verified Metrics |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **P0** | `testP0RegressionBackends.py` | `results/p0RegressionBackends.json` | 9 / 9 | < 5 s | NumPy == Numba == PyTorch fp64 lockstep (TR-BDF2 < 1e-8 V, RK4 < 1e-10 V), parallel ensemble diff = 0.0 V |
| **P1** | `testP1Wave12Primitives.py` | `results/p1Wave12Primitives.json` | 11 / 11 | 38.3 s | FO=1 Vbias AM 91.08% (0.112% par. FM), M11+C0 f_3dB = 4.98 GHz, 1:1 PM span = 120.9 deg, 2:1 SHIL sep = 179.96 deg, 4-quad stacked-tail mix R^2 = 0.99981 |
| **P2** | `testP2G1OperatorsPrecision.py` | `results/p2G1OperatorsPrecision.json` | 10 / 10 | 15.9 s | Mod-6 het. dot R^2 = 0.99957 (K=4) / 0.99541 (K=8), |x|^2 rej = 46.8 dB vs homodyne, 16-ch I/Q iso = 44.1 dB, complex dot Re R^2 = 0.99595, bit-slicing 25/25 int8 (9.89 ENOB), 26T K=2 SINAD = 44.08 dB |
| **P3** | `testP3G2SimultaneousLearning.py` | `results/p3G2SimultaneousLearning.json` | 9 / 9 | 166.3 s | 52T FDM-MGD 16-comp grad R^2 = 0.99986 (16/16 signs, 98.91% loss drop), 65T DuplexProp XOR 100% (0.612% max FM bleed), 26T Stacked-Tail-3F joint R^2 = 0.99716 |
| **P4** | `testP4G3ShilEpPhasePc.py` | `results/p4G3ShilEpPhasePc.json` | 9 / 9 | 60.0 s | 0-T `ring_af_R` Max-Cut 31/32 (96.9%), 52T OIM-EP cos = 0.9735 & hEP cos = 0.9714 (10/10 signs), PhaseProp Adler Jacobian med err = 7.86%, 0-T anti-phase null = 73.4 dB (XERR = 0 GHz), K=3 cancel = 51.4 dB |
| **P5** | `testP5G4TemporalVsaNormFfCfc.py` | `results/p5G4TemporalVsaNormFfCfc.json` | 9 / 9 | 38.3 s | 52T Jeffress-STDP delay span = 8.94 ps, D=16 I/Q VSA 26T 4/4 (25.7 dB worst margin), D=8 KV R^2 = 0.99992, dual Carandini-Heeger R^2 = 0.99972 / 0.99492, Spectral-FF 4/4, Theta-Gamma CFC 4.4 ns R^2 = 0.99991 |
| **P6** | `testP6G5NanoscaleAndScaling.py` | `results/p6G5NanoscaleAndScaling.json` | 9 / 9 | 720.9 s | N=30 Pelgrom MC (f0 CV = 3.38%, K=2 trim = 50.97 dB, VSA 30/30, C4 SHIL 30/30, MGD heal 99.33% drop), 10 fF eDRAM auto-cutoff = 4,888x, 0.90 -> 0.60 V 13T power drop = 4.74x |
| **Total** | | | **66 / 66** | | All P0-P6 parity gates passing |

---

## 2. Core Unit Tests & Benchmarks

| File | Scope | External Data Required? |
| :--- | :--- | :--- |
| `testComposableApi.py` | Process registry, 8-state index constants (`idxVtail == 4`), GPU/CPU fallback metadata, all 17 registered models & aliases, 13T/26T & 0-T passive pooling transistor counting, Family 1-4 modules, `composeNetwork` & complexity presets, NumPy encoders, optional PyTorch forward shapes, short single-neuron ODE check | No (`torch` checks auto-skip if absent) |
| `testMetricsEdgeCases.py` | Hardened spike-detection checks (double-hump plateau, diode shoulder, silent C_gd kick, deep FO=1 AM, top-20% overshoot, `detectOn="v1"`) | No |
| `testCat3Cat4Dynamics.py` | Equilibrium Z_3 symmetry, Hungarian continuation & Hopf bracket, Floquet/iPRC dual polarity, Clarke orthonormality, Frenet-Serret helix exactness, VTC Barkhausen criterion | Optional (`d1a_2d_vstim_vdram_vdd0p90.csv` skips if absent) |
| `testCircuitTopologies.py` | Process override API, 3-neuron cascade, 2-to-1 shared-bus fan-in, 3-layer SNN (`addInputLayer` / `addLayer` / `connectLayers`) | No |
| `testSingleNeuronAccuracy.py` | Dynamic DRAM write/hold ODE test + optional 100-pt 3D Spectre cube and phase-aligned waveform overlay | Optional (external comparisons skip if absent) |
| `compareSpectreWeightSweep.py` | 10-step 0.1 V DRAM weight sweep comparison against Spectre nutascii `.raw` file | Optional (skips cleanly if `.raw` absent) |
| `verifyGpuSuite.py` | Optional GPU backend verification (silent lazy import, FP64 kernel parity, VRAM teardown, auto-dispatch routing; set `LARSH_CPU_PYTHON` for separate CPU-only interpreter check) | No (GPU gates auto-skip on CPU-only hosts) |
| `benchmarkBackends.py` | NumPy vs Numba single-thread / parallel throughput scaling (`N = 1..256`) | No |
| `benchGpuStrategies.py` | FP64 and mixed-precision GPU strategy benchmark vs Numba CPU (`Circuit.simulate`, Mod-6, FM-rate, 64-spin Ising MRF) | No (skips cleanly without compiled GPU backend) |
| `parityUtils.py` | Shared hysteresis cycle extractor, uniform I/Q and OLS multi-tone demodulators, phase-lead compensation, JSON I/O | No |

---

## 3. Running Tests

Install `larshNeuron` in editable mode from the repository root first:

```bash
pip install -e .
# Optional extras for PyTorch models, plotting, and pytest:
pip install -e ".[torch,plot,dev]"
```

Run the fast unit test suite with `pytest`:

```bash
pytest validation/testComposableApi.py validation/testMetricsEdgeCases.py validation/testCat3Cat4Dynamics.py
```

Run topology and dynamic DRAM checks:

```bash
pytest validation/testCircuitTopologies.py validation/testSingleNeuronAccuracy.py
```

Run individual P0-P6 parity stages directly (note that P3 and P6 execute multi-minute Monte Carlo / training sweeps):

```bash
python validation/testP0RegressionBackends.py
python validation/testP1Wave12Primitives.py
python validation/testP2G1OperatorsPrecision.py
python validation/testP3G2SimultaneousLearning.py
python validation/testP4G3ShilEpPhasePc.py
python validation/testP5G4TemporalVsaNormFfCfc.py
python validation/testP6G5NanoscaleAndScaling.py
```

### Optional External Spectre Reference Data

If you have exported Spectre reference JSON/CSV/RAW files under your own PDK license, point the scripts at that directory without editing any source file:

```bash
export LARSH_SPECTRE_DATA_DIR=/path/to/spectre_reference_data
python validation/testP1Wave12Primitives.py
# or pass directly via CLI flag:
python validation/testP1Wave12Primitives.py --spectreDataDir /path/to/spectre_reference_data
python validation/compareSpectreWeightSweep.py --rawPath /path/to/dram_weight_sweep.raw
```

Generated figures are written to `validation/plots/` and updated JSON reports to `validation/results/`.
