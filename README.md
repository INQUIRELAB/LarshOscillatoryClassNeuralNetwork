# larshNeuron

`BSD-3-Clause (Software Copyright Only) | Patent Pending (OU 2026-050) | Python >= 3.9 | 66/66 Parity Gates`

![Larsh Neuron 8-node continuous ODE dynamics](assets/larshNeuronHero.gif)

*Authentic pre-tapeout 16 nm FinFET 8-node continuous ODE animation rendered directly by [assets/generateHeroGif.py](assets/generateHeroGif.py) (zero synthetic curves). A single unmodified 13T+1C Larsh Neuron (`VDD = 0.90 V`, `Vbias = 0.50 V`, `Vdram = 0.85 V`) sweeps seamlessly across its supercritical Class-2 Andronov-Hopf transition (`Vstim = 0.22` to `0.90 V` and back): **(a)** orthonormal Clarke 3-phase ring portrait (`uAlpha` vs. `uBeta`), **(b)** sliding `250 ps` steady-state waveforms (`vOut`, `v1`, `v3`) with live frequency and energy-per-spike readouts, and **(c)** FM frequency-tuning curves (`Vdram = 0.65 V` and `0.85 V`) paired with the live Hann-windowed FFT amplitude spectrum of `vOut`. Regenerate locally with `python assets/generateHeroGif.py`.*

---

## Overview

`larshNeuron` is the companion software package for the manuscript *"A 13-Transistor Multi-Domain CMOS Neuron for Gigahertz Computing and Online Learning"* (submitted to *npj Unconventional Computing*). It implements an open-source, parity-verified **8-node continuous physical ODE solver**, an optional unified **AMD ROCm HIP / NVIDIA CUDA** GPU acceleration extension (with automatic CPU fallback), a composable PyTorch neural-layer and model-zoo framework, Spectre netlist templates, and the full 66-gate validation suite for the unmodified **13T+1C CMOS Larsh Neuron**.

### Unmodified 13T+1C Unit Cell

Every architecture and benchmark in this repository instantiates the identical minimum-sized 13-transistor, 1-capacitor CMOS cell (`l = 16 nm`, `nfin = 2`, `W = 58 nm`, single finger `nf = 1`, `C0 = 10.0 fF` placed outside the oscillator timing loop):

- **Capacitor-free 3-stage current-starved ring core (`M0`-`M5`):** Three CMOS inverters sharing a floating virtual ground (`vVgnd`), eliminating explicit area-heavy membrane integration capacitors from the feedback loop.
- **Series-stacked tail and 1T1C eDRAM weight cell (`M10`-`M12`, `C0 = 10 fF`):** Stimulus transistor `M10` stacks above weight transistor `M12` with an intermediate shield node (`vTail`, schematic `net10`), isolating stored weight `vCap` written through pass-gate `M11` (`< 0.41 mV` peak-to-peak ripple; `0.18 mV` transparent).
- **Phase-offset output buffer (`M6`-`M9`):** PMOS pull-up `M6` taps `v3` and NMOS pull-down `M7` taps `v1` at a `120 deg` phase offset, returning through parallel diode-connected `M8` and analog bias transistor `M9` (`Vbias`). Keeping `Vbias <= 0.54 V` maintains orthogonal AM/FM operation (`<= 0.53%` carrier pull), avoiding `M6`/`M7` overlap shoot-through compression.

Without changing a single core transistor, biasing external ports configures the unit cell across four operating domains:

- **Domain 1:** Rate-coded spiking, soft-minimum stacked-tail self-gating cutoff (`min(Vstim, vCap) <= 0.30 V`), and 10 fF eDRAM retention.
- **Domain 2:** Orthogonal simultaneous AM (`Vbias`) and wideband linear FM (`Vstim`, `117.9 GHz/V`, `< 20 ps` settling).
- **Domain 3:** 1:1 injection-locked continuous phase computing and 2:1 subharmonic injection-locked (SHIL) binary Ising spins.
- **Domain 4:** Single-cell bilinear multi-wave inner products and matrix-vector multiplication on a modulo-6 `IMD_{2,3}`-free frequency lattice.

### Headline Verified Metrics

| Platform / Scope | Key Verified Metrics | Verification Status |
|---|---|---|
| **16 nm FinFET Unit Cell (`VDD = 0.60-0.90 V`)** | Up to `65.7 GHz` unloaded (`8.3` to `24.0 GHz` under `0.5` to `2.0 fF` parasitic proxies); `0.26` to `0.72 fJ/spike`; `7.2 nW` standby (`5.56 nW` unrefreshed passive sleep) | Pre-tapeout commercial PDK schematic simulation |
| **16 nm FinFET Wave-Domain MAC (Core-Only)** | `7.7` to `30.7 fJ/MAC` at `0.90 V` schematic; `6.73 fJ/MAC` (`26T` diff., `0.75 V`) and `3.33 fJ/MAC` (`13T`, `0.60 V`) ODE-calibrated, excluding off-array LO/DAC/ADC periphery | Pre-tapeout PDK / ODE simulation |
| **8-Node Physical ODE Solver (`larshNeuron`)** | `66/66` P0-P6 parity gates passing vs. 16 nm FinFET Spectre (`R^2 = 0.9995` freq., `0.75%` median error; `R^2 = 0.9968` EPS, `1.54%` median error on 100 unseen 3D points); up to `73.2x` mixed-precision GPU speedup vs. 32T CPU | Parity-verified software solver (`validation/`) |
| **Discrete Macro-Model (*Larsh Neuron Mk1*)** | Unweighted `11T` SOT-23 FR-4 PCB (`VDD = 1.5 V`): `0 Hz` cutoff for `Vread <= 0.3 V`, monotonic analog tuning across `5.70` decades (`20 Hz` to `9.92 MHz`), `184x` active-to-idle supply-current gating | Benchtop hardware prototype |

> **Pre-tapeout scientific transparency note:** All 16 nm FinFET circuit metrics, parity gates, and neural network benchmarks reported here are **pre-tapeout PDK and continuous 8-node ODE simulations**, not measurements from a fabricated monolithic 16 nm ASIC. The discrete *Larsh Neuron Mk1* FR-4 board validates physical self-oscillation, silent cutoff, asymmetric spike morphology, and wide analog rate tuning ahead of monolithic silicon tapeout; 1T1C eDRAM weighting, multi-wave mixing, inter-cell coupling, and nanoscale online learning await silicon verification.

---

## Visual Overview

### Figure 1: 13T+1C Architecture, Biological Context, and 16 nm FinFET Waveforms

![Figure 1: 13T+1C Larsh Neuron overview](assets/fig1CircuitOverview.png)

*Conceptual Layer-5 pyramidal neuron analogy (**a**), full 13T+1C 16 nm FinFET schematic with series-stacked tail `M10`-`M12` (**b**), unloaded `65.7 GHz` (`7.2 nW` idle) 16 nm Spectre transient response and single-cycle `Cgd` shoulder morphology (**c**), and zero-transistor shared-bus anti-phase locking (`Delta phi = -180.0 deg`, `PLV = 0.9998`, **d**).*

### Figure 2: Four Passive Exterior Wiring Families

![Figure 2: Four passive exterior wiring families](assets/fig2FourFamilies.png)

*The identical 13T+1C unit cell differentiated solely by passive exterior routing: Family 1 Shared-Bus Crossbar (**a**), Family 2 Passive RC Synapse Tile (**b**), Family 3 Ring-Core `v1`/`v2` AC-Coupled Tile (**c**), and Family 4 Temporal T-Summer Tile (**d**). Note on panel **d**: the annotated `M10 nfin >= 6` inside `XCOINC` indicates the recommended 3-sigma local-mismatch yield-mitigation sizing relative to the nominal `nfin = 2` cell.*

### Figure 3: Multi-Species AI Benchmark Suite

![Figure 3: Multi-species AI benchmark suite](assets/fig3AiBenchmarks.png)

*Static vision scaling on Fashion-MNIST and MNIST (**a**-**c**), `65 GHz` SHIL `8x8` Ising denoising and zero-transistor `XERR` anomaly detection (**d**), `10x` contrast invariance via zero-transistor divisive normalization (**e**), 2-task (`5+5`) continual learning and 16 nm Pelgrom local-mismatch online healing (**f**), speaker-disjoint 7-vowel classification with `0.25x` whisper rescue (**g**-**h**), and Family-4 Jeffress-STDP angle-of-arrival localization (**i**).*

*Scaling-plot inset note:* Panels **b** and **c** plot width-scaling curves whose legend boxes quote width-sweep points (`M3` width ODE `87.6%`, `M6` width Tier-1 `83.47%` on FMNIST and `92.57%` on MNIST), whereas the Model Zoo table below lists peak reported rungs including depth sweeps (`M3` depth ODE `88.2%`, `M6` depth Tier-1 `84.45%` on FMNIST and `93.71%` on MNIST). Panel **i** labels each `52T` delay-coincidence channel; the full 7-bin array spans `364T` (`7 x 52T`).

---

## Installation

`larshNeuron` requires **Python >= 3.9**. Clone the repository and install in editable mode with the optional extras matching your workflow:

```bash
# Core CPU solver (NumPy + SciPy only)
pip install -e .

# Recommended: multi-threaded Numba JIT CPU acceleration
pip install -e ".[numba]"

# Composable PyTorch neural layers, trainers, and model zoo
pip install -e ".[torch]"

# Matplotlib + Pillow plotting and hero GIF rendering
pip install -e ".[plot]"

# Development / test runner (pytest)
pip install -e ".[dev]"

# Full stack (numba + torch + plot + pytest)
pip install -e ".[all]"
```

### Optional GPU Acceleration (AMD ROCm HIP / NVIDIA CUDA)

An optional, self-contained PyTorch C++ extension (`_larshGpuExt`) compiles from a single unified source (`larshGpuKernels.hip` + `larshDeviceMath.cuh`) for both **AMD ROCm (HIP)** and **NVIDIA CUDA** on Linux and Windows. If no compiled binary or compatible GPU is present, `larshNeuron` silently falls back to the multi-threaded Numba CPU engine (or NumPy) without importing `torch`.

```bash
# Linux (ROCm or CUDA)
cd larshNeuron/gpuExt && chmod +x buildLinux.sh && ./buildLinux.sh

# Windows (ROCm or CUDA)
cd larshNeuron\gpuExt && buildWindows.bat
```

Runtime routing and precision are controlled via `larshNeuron.gpuExt` or environment variables:
- `LARSH_DEVICE=auto|cpu|gpu` (default `auto` with precision-aware batch thresholds)
- `LARSH_GPU_PREC=0|1|2` (`0`: strict IEEE-754 FP64; `2`: default unit-scaled FP32-SFU I-V/C-V with FP64 state accumulation, `R^2 = 1.0000000`, `0` spike/spin errors)

See [larshNeuron/gpuExt/README.md](larshNeuron/gpuExt/README.md) for build details and [docs/gpuOptimization.md](docs/gpuOptimization.md) for measured speedups and numerical architecture notes.

---

## Quickstart

All public functions, methods, arguments, and module names follow canonical `lowerCamelCase` (`UpperCamelCase` for classes).

### 1. Simulate a Single 13T+1C Larsh Neuron (8-Node ODE)

```python
from larshNeuron.core.circuit import Circuit, dc

ckt = Circuit(process="16nmFINFET", vdd=0.90, vbias=0.50)
ckt.addStimulus("stim", dc(0.90))
ckt.addNeuron(name="N0", inp="stim", out="out", vDram=0.85)

# TR-BDF2 is unconditionally L-stable across deep-triode switching transients
result = ckt.simulate(
    tStop=2.0e-9,
    dt=0.25e-12,
    backend="numba",
    method="trbdf2",
    recordStride=2,
)

m = result.metrics("N0")
print(f"f0 = {m['freqGhz']:.2f} GHz | EPS = {m['epsFj']:.3f} fJ | swing = {m['vOutSwingV']:.3f} V")
```

For a pulsed-stimulus walkthrough comparing `result.metrics("N0")` and `analyzeNeuronWaveform`, see [examples/quickstartSingleNeuron.py](examples/quickstartSingleNeuron.py).

### 2. Compose a Custom Mixed-Layer Network

```python
import torch
from larshNeuron.nn import (
    LarshDiff26tAct,
    LarshDivNorm,
    LarshMod6Linear,
    composeNetwork,
    estimateTransistorCount,
)

net = composeNetwork(
    [
        LarshMod6Linear(64, 32, vdd=0.75, differential26t=True),
        LarshDiff26tAct(vdd=0.75),
        LarshDivNorm(targetRms=0.55, vdd=0.75),
        LarshMod6Linear(32, 10, vdd=0.75, differential26t=True),
    ],
    name="demoMixedSpecNet",
)
net.eval()

with torch.no_grad():
    logits = net(torch.randn(8, 64) * 0.4)

breakdown = estimateTransistorCount(net, includeBreakdown=True)
print(tuple(logits.shape), breakdown["coreTransistors"], breakdown["numCapacitors"])
```

Runnable script (with graceful no-PyTorch analytical fallback): [examples/quickstartCustomNetwork.py](examples/quickstartCustomNetwork.py).

### 3. Instantiate Model Zoo Architectures and Switch Evaluation Tiers

```python
from larshNeuron.models import buildModel, listModels
from larshNeuron.nn import estimateTransistorCount

print(f"Registered architectures: {len(listModels())}")  # 11 pure + 6 hybrid

model = buildModel(
    "M2C",
    numClasses=10,
    complexity="compact",         # micro | compact | standard | wide | deep
    evalTier="tier1Surrogate",
)
print(estimateTransistorCount(model, includeBreakdown=True)["coreTransistors"])

# Switch between Tier-1 calibrated surrogate and Tier-2 continuous 8-node ODE
model.setEvalTier("tier2Ode")
print(model.evalTier.value)
```

Additional runnable scripts: [examples/quickstartModelZoo.py](examples/quickstartModelZoo.py), [examples/quickstartFourFamilies.py](examples/quickstartFourFamilies.py), [examples/runArray4x4.py](examples/runArray4x4.py), [examples/runDynamicsSuite.py](examples/runDynamicsSuite.py), and [examples/runFhnStyleAtlas.py](examples/runFhnStyleAtlas.py).

---

## Four Passive Wiring Families and Model Zoo

Architectural diversity arises along two exterior axes around the identical 13T+1C core:

- **Memory Access Modes (`MemoryMode`):**
  - `modeAHold` (Mode A -- Write-then-Hold): Pulsed wordline write (`VWL = 1.20 V`) followed by `VWL = 0 V` hold. Mid-rail idle bitline parking (`VBL = 0.45 V`) cuts `85 C` `M11` leakage by `8.18x`, yielding `203.8 us` retention at `85 C` (`394.6 us` at `27 C`).
  - `modeBLiveAc` (Mode B -- Transparent Live AC Bitline): Continuous transparent write (`VWL = 1.25 V`) streaming live AC bitline waves directly into `M12` for Mod-6/12 wave mixing. *(Reliability note: continuous `VWL = 1.25 V` on a thin-oxide core FinFET is a schematic simplification; monolithic silicon requires a thick-oxide I/O pass device or reduced swing `VWL <= 1.0 V`.)*
- **Four Passive Exterior Wiring Families (`WiringFamily`):**

| Family | Enum / Class | Passive Exterior Elements | Representative Models |
|---|---|---|---|
| **F1** | `family1SharedBus` (`SharedBusCrossbar`) | Zero extra passives; `M6`-`M9` outputs short directly onto common wire `busL` driving downstream `M10` | `M1`, `M2`, `M2C`, `M6`, `M7`, `M8`, `M9`, 0-T `DivNorm`, 0-T `XERR` |
| **F2** | `family2RcSynapse` (`RcSynapseTile`) | Low-pass RC links (`R = 24-100 kOhm`, `Csyn = 2.5-14 fF`, `Vb0 = 0.52 V`) smoothing spikes into rates without anti-phase locking | `M3` (DuplexProp), `M4` (FDM-MGD) |
| **F3** | `family3RingCoupled` (`RingAcCoupledTile`) | Top-metal AC couplers (`C + R`) directly on ring nodes `v1`/`v2` (`20 fF`, `G_budget = 180 uS` for 4-cell/`H3`; `1.2 fF`, `G_budget = 400 uS` for v2 EP heads) | `M5` (OIM-EP), `H2`, `H3` (SHIL Ising) |
| **F4** | `family4TemporalT` (`TemporalTSummerTile`) | Weak `25 GHz` AC taps (`20 fF`, `30 kOhm`) into `v1` feeding a resistive T-summer (`10 fF`, `65 kOhm`, `Rth1 = 60 kOhm`, `Ziso = 200.4 kOhm`) | `M10`, `H5` (ChronoSpace) |

### Pure Models (11 Architectures)

All static vision evaluations use a strict zero-leakage split (`55,000` train / `5,000` validation / `10,000` official test). Entries marked `Pending` report completed full `n = 10,000` Tier-1 surrogate results while sibling secondary-species Tier-2 transient ODE sweeps remain pending rather than extrapolated.

| ID | Class Name | Family | Mode | Learning Rule | FMNIST Tier-1 (`n=10,000`) | FMNIST Tier-2 ODE | MNIST Tier-1 (`n=10,000`) | MNIST Tier-2 ODE | Core `N_T` [1] | Key Finding / Trade-Off |
|---|---|---|---|---|---|---|---|---|---:|---|
| `M1` | `LarshRateNet` | F1 | A | Rate readout (0-BP) | -- | `77.3%` (v1 ODE) | -- | `84.0%` (v1 ODE) | `260` | Ultra-tiny baseline; limited spatial capacity |
| `M2` | `LarshSpecNet` | F1 | B | Calibrated surrogate (26T) | `88.77%` | `89.6%` (`r >= 0.994`) | `98.72%` | `99.4%` (`r >= 0.994`) | `80.9k` | Dense DCT-64 baseline |
| `M2C` | `LarshConvSpecNet` | F1 | B | DW/PW + 0-T pooling | **`90.74%`** [2] | **`92.7%`** peak [3] (`89.60%` mean) | **`99.23%`** [2] | **`100%`** peak [3] (`98.93%` mean) | `98.6k-198k` | Top vision accuracy via `4x4` patch locality |
| `M3` | `LarshDuplexNet` | F2 | A | Duplex DFA (0-BP) | `87.58%` | `88.2%` [4] | `97.46%` | `97.8%` | `15.4k` | Within `1.2 pp` of `M2`; no backward chain |
| `M4` | `LarshWalshMgdNet` | F2 | B | FDM-MGD (0-BP) | `83.00%` | Pending [6] | `93.63%` | Pending [6] | `3.8k-7.7k` | Model-free perturbation; slower at scale |
| `M5` | `LarshEquilibNet` | F3 | A | OIM-EP (0-BP) | `71.36%` (1L) | Pending [6] | `77.58%` (1L) | Pending [6] | `442` | All-to-all fan-in saturates `G_budget` |
| `M6` | `LarshSpectralFfNet` | F1 | A | `3f0` local FF | `84.45%` (`85.5%` 1-pass) | `84.8%` [5] | `93.71%` (`95.7%` 1-pass) | Pending [6] | `56.6k-66.6k` | Strictly local goodness; strong single-pass accuracy |
| `M7` | `LarshPhaseNet` | F1 | A | Adler PhaseProp | `86.89%` (depth; `82.13%` shallow) | Pending [6] | `97.79%` (depth; `91.12%` shallow) | Pending [6] | `92.4k` | Strong depth gain over shallow phase nets |
| `M8` | `LarshVsaNet` | F1 | B | RFF + OnlineHD | `82.34%` (`73.8%` 1-pass) | Pending [6] | `90.93%` (`82.5%` 1-pass) | Pending [6] | `16.6k-33.3k` | Fast single-pass associative bundling |
| `M9` | `LarshReward3fNet` | F1 | B | 3-Factor Hebbian | `80.15%` | Pending [6] | `91.81%` | Pending [6] | `1.0k-7.7k` | Scalar reward-only rule; compact footprint |
| `M10` | `LarshJeffressNet` | F4 | A | `v1`-Adler STDP | `47.5%` static binary symmetry | N/A (temporal) | `47.5%` static binary symmetry | N/A (temporal) | `52` | Chance on static vision; excels in picosecond AoA |

### Multi-Family Hybrid Models (6 Architectures)

| ID | Class Name | Families | Mode | Learning Rule | Verified Benchmark Metrics | Core `N_T` [1] | Notes / Trade-Off |
|---|---|---|---|---|---|---:|---|
| `H1` | `VsaDuplexNet` | F1+F2 | A/B | 1-/100-shot hybrid | FMNIST `64.0% / 73.3%` (v1); MNIST `67.3% / 88.7%` (v1) | `1,092` | Rapid low-shot adaptation from VSA initialization |
| `H2` | `SpectralEpNet` | F1+F3 | A/B | F1 encoder + F3 EP | FMNIST `84.68%` T1 / **`88.0%`** ODE [5] (`77.0%` unlock); MNIST `94.93%` T1 (`91.4%` unlock), MNIST ODE Pending [6] | `3,874` | `+13.3` to `+17.4 pp` over `M5`; unlocks at `N_lat = 48` (`PLV = 0.22`) |
| `H3` | `IsingSpecNet` | F3+F1 | A/B | SHIL + 0-T `XERR` | `8x8` pixel denoising (`p=25%`, `3.8 ns`, v1 ODE): `74.6% -> 79.3%` (FMNIST), `77.0%` (MNIST); corruption AUROC `0.936 / 0.963`; cross-OOD AUROC `0.880` (`FM->MN`) / `0.885` (`MN->FM`) | `13` / spin | Sub-4 ns Ising anneal + zero-transistor anomaly trigger |
| `H4` | `ContinualHealNet` | F1+F2 | A/B | eDRAM EWC + MGD | Pelgrom local-mismatch healing (`n = 5` dies, 5 `FDM-MGD` steps, v1 ODE): `66.8% -> 70.6%` (FMNIST), `70.2% -> 74.0%` (MNIST) | -- | Live online recovery on mismatched 16 nm dies |
| `H5` | `ChronoSpaceNet` | F1+F4 | A/B | Multi-domain temporal | Deterding 7-vowel: `94.57%` T1 (`M2`, `1,014T`; `87.78%` v1 ODE; `M6` `92.31%` at `3,328T`; `0.25x` whisper rescue `15.84% -> 77.38%`); equal-RMS pulse morphology: `100.0%` (`52T`); 7-bin AoA: `85.7%` (`364T`, `2.86 deg` MAE, `0.8 fs` residual, v1 ODE) | `52-1,014` | Native continuous-time processing with zero front-end FFT |
| `LarshOmni` | `LarshOmniNet` | F1-F3 | A/B | Unified vault + EWC | FMNIST `87.03%` (`0.25x` contrast: `86.3%`); MNIST `98.34%` (`0.25x` contrast: `98.2%`); 2-task (`5+5`) CIL `75.57% / 87.27%`, TIL `92.11% / 98.89%` | `30.8k` | Shared weight vault with contrast invariance and continual memory |

**Footnotes:**
1. **Core `N_T`:** Time-multiplexed core transistor count at the peak reported rung, excluding shared off-array LO, DAC, and ADC periphery.
2. **Multi-seed `M2C` checks (`n = 3`, sample s.d.):** FMNIST `90.39 +/- 0.33%` (`98,592T`, `363,264` MACs); MNIST lighter two-stage `99.12 +/- 0.06%` (`95,680T`; peak `99.23%` at `198,432T`, `364,864` MACs).
3. **`M2C` Tier-2 ODE plateau (`n = 150` per rung, `~+/- 2.4 pp` binomial s.e.m.):** Individual runs show finite-sample spread (`87.33%` at `98.6kT`, `92.67%` at `198.4kT` with `r = 0.986` on FMNIST; peaking at `100.0%` on MNIST subsets). Across five plateau rungs (`N_T >= 95k`), mean Tier-2 ODE closely tracks Tier-1: `89.60%` vs. `90.27%` (FMNIST, mean `r = 0.975`) and `98.93%` vs. `99.18%` (MNIST, mean `r = 0.992`).
4. **`M3` Tier-2 ODE:** Width ODE `87.60%` (`3,848T`); depth ODE `88.20%` (`81,952T`) on FMNIST; `97.80%` on MNIST.
5. **Completed FMNIST Tier-2 ODE width checks:** `M6` reached `84.8%` at `66,560T` (`n = 250`, `r = 0.985` vs. `83.47%` width Tier-1); `H2` reached `88.0%` at `1,066T` (`n = 150`, `r = 0.995`).
6. **Pending Tier-2 ODE sweeps:** Sibling secondary-species Tier-2 transient ODE sweeps (MNIST `M6`/`H2` and `M4`/`M5`/`M7`/`M8`/`M9`) have not yet been finalized and are intentionally left as `Pending`.

First-order analytical periphery amortization (shared LO, DAC bus, and per-tile `45 fJ` SAR ADC) transitions total energy from `48.6 fJ/MAC` at `N = 16` tiles toward `9.7 fJ/MAC` (`206 TOPS/W`) for `0.75 V` `26T` at `N = 4,096` tiles (`6.3 fJ/MAC`, `317 TOPS/W` for `0.60 V` `13T`). Full breakdowns and API documentation are in [docs/modelZoo.md](docs/modelZoo.md) and [docs/architectureApi.md](docs/architectureApi.md).

---

## Repository Structure

```text
LarshNeuronGitHub/
|-- README.md
|-- LICENSE
|-- PATENT_NOTICE.md
|-- CITATION.cff
|-- pyproject.toml
|-- MANIFEST.in
|-- assets/
|   |-- generateHeroGif.py
|   |-- fig1CircuitOverview.png
|   |-- fig2FourFamilies.png
|   `-- fig3AiBenchmarks.png
|-- larshNeuron/
|   |-- core/               # 8-node processes, devices, ODE RHS, RK4/TR-BDF2 solvers, Circuit, dynamics, metrics, primitives
|   |-- families/           # WiringFamily (F1-F4), MemoryMode (Mode A/B), EvalTier, base & tile modules
|   |-- nn/                 # Composable PyTorch layers, blocks, encoders, readouts, coupling, transistorCount
|   |-- models/             # Canonical registry (11 pure + 6 hybrid architectures, 5 complexity presets)
|   |-- training/           # Calibration, surrogate, local/0-BP, EP, continual/healing trainers, Tier-2 ODE evaluator
|   |-- plotting/           # Publication plotting helpers and dynamical-systems atlas renderers
|   `-- gpuExt/             # Optional unified AMD ROCm HIP / NVIDIA CUDA C++ extension (_larshGpuExt)
|-- examples/               # Standalone quickstart, 4x4 array, and dynamical-systems scripts
|-- benchmarks/             # Reproducible dataset loaders, CLI drivers, and frozen v1 reference results
|-- calibration/            # Analytical compact EKV/VS JSON parameter sets and calibration scripts
|-- validation/             # 66-gate P0-P6 parity suite, unit tests, composable API tests, frozen results
|-- spectre/                # Scrubbed Cadence Spectre netlist templates, Verilog-A analyzers, campaign runners
`-- docs/
    |-- architectureApi.md
    |-- gpuOptimization.md
    `-- modelZoo.md
```

---

## Spectre Reproduction (`spectre/`)

**No proprietary foundry collateral is redistributed in this repository.** All commercial TSMC 16 nm FinFET (`N16ADFP`) PDK model cards, encrypted/unencrypted SPICE transistor decks, raw `.raw` PSF simulation archives, GDSII layouts, and foundry device I-V characterization tables are strictly excluded.

Researchers holding an independent TSMC N16ADFP PDK license and a local Cadence Spectre installation can execute the scrubbed schematic templates and sharded Python campaign runners in `spectre/` by pointing the `TSMC_N16_PDK_MODEL` environment variable (and `TSMC_N16_PDK_INCLUDE` for `calibration/` extraction scripts) to their licensed model usage deck:

```bash
export TSMC_N16_PDK_MODEL="<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs"
export TSMC_N16_PDK_INCLUDE="$TSMC_N16_PDK_MODEL"
```

Static `.scs` template files (such as `spectre/singleNeuronTesting/larshCell13t1c.scs`) replace foundry include lines with the explicit placeholder `<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs`. See [spectre/README.md](spectre/README.md) and [calibration/README.md](calibration/README.md) for deck organization and Verilog-A spike analyzer usage.

---

## Parity Validation and Tests (`validation/`)

All **66 / 66** cross-domain parity checks (`P0`-`P6`) pass with frozen reference JSON outputs stored in `validation/results/`:

- **P0 (`9/9`):** NumPy, Numba, and PyTorch FP64 backend lockstep (`TR-BDF2 < 1e-8 V`, `RK4 < 1e-10 V`).
- **P1 (`11/11`):** Wave 1-2 AM, FM, `M11+C0` bandwidth (`4.98 GHz`), 1:1 PM (`120.9 deg`), 2:1 SHIL (`179.96 deg`), and stacked-tail bilinear mixing (`R^2 = 0.99981`).
- **P2 (`10/10`):** Mod-6 heterodyne dot products (`R^2 = 0.99957` at `K=4`, `46.8 dB` `|x|^2` rejection), 16-ch I/Q isolation, complex dot products, int8 bit-slicing (`9.89 ENOB`), and `26T` SINAD (`44.08 dB`).
- **P3 (`9/9`):** `52T` FDM-MGD gradient recovery (`R^2 = 0.99986`), `65T` DuplexProp XOR (`100%`), and `26T` stacked-tail 3-factor mixing (`R^2 = 0.99716`).
- **P4 (`9/9`):** `0-T` ring-coupled Max-Cut (`31/32`), `52T` OIM-EP / hEP cosine alignment (`0.9735` / `0.9714`), Adler PhaseProp Jacobian, and `0-T` anti-phase cancellation (`73.4 dB`).
- **P5 (`9/9`):** `52T` Jeffress-STDP delay span (`8.94 ps`), `D=16` I/Q VSA, `D=8` KV lookup, dual Carandini-Heeger normalization, Spectral-FF, and Theta-Gamma CFC.
- **P6 (`9/9`):** `N=30` Pelgrom Monte Carlo mismatch (`f0` CV `3.38%`), online MGD healing, `10 fF` eDRAM auto-cutoff (`4,888x`), and `0.90 -> 0.60 V` power scaling (`4.74x`).

Run the standalone unit tests and composable API suite without any external PDK data:

```bash
pytest validation/testComposableApi.py validation/testMetricsEdgeCases.py validation/testCat3Cat4Dynamics.py
pytest validation/testCircuitTopologies.py validation/testSingleNeuronAccuracy.py
```

See [validation/README.md](validation/README.md) for running individual P0-P6 parity stages and optional external Spectre reference overlays, and [docs/gpuOptimization.md](docs/gpuOptimization.md) for GPU verification (`verifyGpuSuite.py`) and throughput benchmarks.

---

## License and Patent Notice

- **Software Copyright License (`BSD-3-Clause`):** Source code, simulation scripts, Verilog-A analysis helpers, schematic netlist templates, examples, and documentation in this repository are distributed under the verbatim 3-Clause BSD License ([LICENSE](LICENSE)), including Clause 3 non-endorsement. **That license governs software copyright only.**
- **Patent Rights Reserved (No Patent License Granted):** Nothing in [LICENSE](LICENSE), this repository, or the distribution or use of the software grants, transfers, or implies any express or implied license under any patent or patent application owned or controlled by the Board of Regents of the University of Oklahoma or the authors, including **U.S. Provisional Patent Application No. 63/984,485** (**University of Oklahoma Docket No. OU 2026-050**) and any related non-provisional, PCT, continuation, divisional, or foreign counterpart filings. Making, fabricating, taping out (ASIC/monolithic IC), selling, or commercially practicing any patented circuit topology or computing mechanism requires a separate written patent license from the University of Oklahoma prior to such activity. See [PATENT_NOTICE.md](PATENT_NOTICE.md) for the full reservation notice.
  - **Patent Licensing Inquiries:** University of Oklahoma Office of Technology Commercialization (OTC), Docket Reference `OU 2026-050`, Five Partners Place, 201 Stephenson Pkwy., Ste. 4500, Norman, OK 73019 (`otc@ou.edu`, `(405) 325-3800`), or corresponding author Prof. Yaser Mike Banad (`bana@ou.edu`).
- **Third-Party Foundry IP:** No proprietary foundry PDK files, transistor model cards, GDSII libraries, or raw foundry characterization data are redistributed in this repository.

---

## Citation and Acknowledgements

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). If you use this software in academic research, please cite:

```bibtex
@article{larsh2026larshneuron,
  author  = {Larsh, Logan and Sharif, Sarah and Banad, Yaser Mike},
  title   = {A 13-Transistor Multi-Domain {CMOS} Neuron for Gigahertz Computing and Online Learning},
  journal = {npj Unconventional Computing},
  year    = {2026},
  note    = {Manuscript submitted to npj Unconventional Computing}
}
```

### Acknowledgements

This study was funded in part by the U.S. National Science Foundation (NSF) under Award No. `2432082`. The funder played no role in study design, data collection, analysis and interpretation of data, or the writing of the accompanying manuscript. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation. The authors also thank the Taiwan Semiconductor Manufacturing Company (TSMC) for providing access to the 16 nm FinFET process design kit used in pre-tapeout circuit simulations, and acknowledge the School of Electrical and Computer Engineering at the University of Oklahoma for computational and laboratory support.
