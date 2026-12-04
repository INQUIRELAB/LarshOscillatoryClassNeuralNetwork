# Larsh Oscillatory-Class Neural Network (`larshNeuron`)

**Oscillatory neural networks in Python with a real 13-transistor CMOS hardware option.**

`INQUIRE Lab | University of Oklahoma | Python >= 3.9 | 66/66 Spectre Parity | BSD-3-Clause (Code Only) | Patent Pending (OU 2026-050)`

![Larsh Neuron live 8-node continuous ODE dynamics](assets/larshNeuronHero.gif)

*Live 8-node 16 nm FinFET ODE simulation of a single unmodified 13T+1C Larsh Neuron sweeping from quiet standby through `65.8 GHz` firing ([assets/generateHeroGif.py](assets/generateHeroGif.py)).*

---

## Why Oscillatory Neural Networks?

Most modern AI runs on static scalar activations shuffled back and forth across clocked digital memory. It works remarkably well, yet it runs straight into energy, cooling, and memory-bandwidth walls. Even conventional silicon spiking neurons hit a stubborn bottleneck: they rely on bulky membrane integration capacitors that eat chip area, leak power, drag speed down into the kilohertz-to-megahertz range, and carry only one channel of information per wire.

`larshNeuron` takes a completely different bet. Instead of static activations or capacitor-heavy integrators, it builds neural networks out of **tiny, capacitor-free oscillating CMOS neurons** that speak **frequency, amplitude, and phase at the same time**. You can install it like any Python neural-network library, compose and train 17 pure and hybrid architectures on PyTorch in minutes, and then flip a single switch to drop straight down to a **circuit-accurate 8-node continuous ODE solver** matched across **66/66 validation gates** to commercial 16 nm FinFET Cadence Spectre simulations.

Not a single core transistor changes from task to task. One unmodified **13-transistor, 1-capacitor (`13T+1C`)** unit cell acts like a silicon stem cell: wire it four passive ways on the outside and it becomes a dense wave-mixing MLP, a convolutional vision network, a backpropagation-free full-duplex learner, a sub-4-nanosecond Ising annealer, a spoken-vowel processor, an equal-power RF pulse classifier, or a sub-picosecond sound/wavefront localizer.

---

## What One Unmodified Cell Can Do

Every layer in `larshNeuron` reduces to the same minimum-sized 16 nm FinFET cell (`l = 16 nm`, `nfin = 2`, `W = 58 nm`) combining a capacitor-free three-stage ring oscillator (`M0`-`M5`), a series-stacked stimulus and external `10 fF` eDRAM weight tail (`M10`-`M12`, `C0`), and a phase-offset output stage (`M6`-`M9`). In 16 nm FinFET Spectre and continuous ODE simulations, that tiny footprint punches far above its weight:

- **Blistering speed with near-zero idle waste:** Up to **`65.7 GHz`** unloaded (`8.3` to `24.0 GHz` with `0.5` to `2.0 fF` wiring parasitic proxies) at **`0.26` to `0.72 fJ/spike`**, shutting itself off cleanly to **`7.2 nW` standby** (`5.56 nW` passive sleep) whenever the input drops below threshold.
- **Four physical domains on one wire:** Runs rate spiking (**Domain 1**), simultaneous orthogonal AM and wideband `117.9 GHz/V` linear FM with `< 20 ps` settling (**Domain 2**), 1:1 phase locking and 2:1 subharmonic Ising spins (**Domain 3**), and single-cell multi-wave linear algebra on an intermodulation-free modulo-6 frequency lattice (**Domain 4**).
- **Single-cell wave-domain MACs:** Multiple carriers mix right inside the series-stacked tail to compute 16-dimensional dot products in parallel, reaching **`3.33` to `6.73 fJ/MAC`** core-only in ODE-calibrated tiles (`7.7` to `30.7 fJ/MAC` at `0.90 V` in Spectre; amortizing toward **`206` to `317 TOPS/W`** at large `4,096`-tile arrays once shared LO, DAC, and ADC periphery are accounted for).
- **Free computation from bare wire physics:** Shorting two outputs onto a common metal wire gives anti-phase synchronization (`-180.0 deg`, `PLV = 0.9998`), zero-transistor predictive error cancellation (`XERR`), zero-transistor `2x2` average pooling, and zero-transistor Carandini-Heeger divisive normalization (`DivNorm`) holding accuracy rock-steady across a `10x` contrast swing.
- **Real physical proof already on the bench:** Ahead of monolithic 16 nm silicon fabrication, our in-house discrete 11-transistor FR-4 prototype (*Larsh Neuron Mk1*) confirms physical self-oscillation, clean `0 Hz` cutoff, the exact asymmetric spike shape, `184x` active-to-idle current gating, and continuous analog frequency tuning across **`5.70` decades (`20 Hz` to `9.92 MHz`)**.

![13T+1C Larsh Neuron schematic, waveforms, and shared-bus locking](assets/fig1CircuitOverview.png)

*Biophysical inspiration, the complete `13T+1C` 16 nm FinFET schematic, `65.7 GHz` transient response, and zero-transistor shared-bus anti-phase locking.*

---

## One Core, Four Wiring Families

Just as biological cortex differentiates a shared ion-channel toolkit through dendritic routing, gap junctions, and axonal delay, `larshNeuron` shapes the exact same `13T+1C` cell using **four passive exterior wiring families** paired with two memory modes (`modeAHold` write-then-hold at `203.8 us` retention at `85 C`, or `modeBLiveAc` transparent live AC bitline streaming):

- **Family 1 -- Shared-Bus Crossbar (`SharedBusCrossbar`):** Zero extra passive parts. Outputs tie straight onto a shared wire for rate spiking (`M1`), dense and convolutional multi-tone wave mixing (`M2`, `M2C`), local `3f0` Forward-Forward learning (`M6`), phase networks (`M7`), vector-symbolic memory (`M8`), three-factor reward learning (`M9`), plus zero-transistor `DivNorm` and `XERR`.
- **Family 2 -- Passive RC Synapse Tile (`RcSynapseTile`):** Simple low-pass RC inter-layer links smooth spike bursts without locking, unlocking simultaneous forward-FM inference and backward-AM error transport (`M3` DuplexProp) and live perturbation gradient descent (`M4` FDM-MGD).
- **Family 3 -- Ring-Core AC-Coupled Tile (`RingAcCoupledTile`):** Top-metal AC couplers attach directly to internal ring nodes `v1`/`v2` for reciprocal Kuramoto relaxation, driving sub-4-nanosecond Ising denoising (`H3`) and physically local Equilibrium Propagation (`M5`, `H2`).
- **Family 4 -- Temporal T-Summer Tile (`TemporalTSummerTile`):** Weak `25 GHz` injection into `v1` and a passive resistive T-summer isolate two delay oscillators driving a single readout (`M10`, `H5`) for picosecond wavefront and timing localization.

![Four passive exterior wiring families around the unmodified 13T+1C cell](assets/fig2FourFamilies.png)

*Four passive exterior routing patterns turning one unmodified `13T+1C` core into distinct neuronal species.*

---

## Start in 60 Seconds

Requires **Python >= 3.9**. Install just the lightweight NumPy/SciPy ODE core, or grab the full stack (`numba` + `torch` + `matplotlib` + `pytest`):

```bash
git clone https://github.com/INQUIRELAB/LarshOscillatoryClassNeuralNetwork.git
cd LarshOscillatoryClassNeuralNetwork

# Full stack (recommended)
pip install -e ".[all]"

# Or pick only what you need
pip install -e .              # Core CPU ODE solver (NumPy + SciPy only)
pip install -e ".[numba]"     # Multi-threaded Numba JIT CPU acceleration
pip install -e ".[torch]"     # Composable PyTorch layers, trainers, and 17-model zoo
pip install -e ".[plot]"      # Plotting helpers and hero GIF renderer
```

Need serious ODE throughput? Build the optional unified **AMD ROCm HIP / NVIDIA CUDA** C++ extension (`_larshGpuExt`) from one shared source file. On a desktop GPU it delivers up to **`73.2x` speedup** on FM-rate sweeps and **`58x`-`60x` on Mod-6 wave mixing** over an already-optimized 32-thread Numba CPU backend, with **`R^2 = 1.0000000`** and zero spike/spin errors -- and falls back silently to CPU whenever no GPU is present (`LARSH_DEVICE=auto|cpu|gpu`, `LARSH_GPU_PREC=0|1|2`):

```bash
# Linux (ROCm or CUDA)
cd larshNeuron/gpuExt && chmod +x buildLinux.sh && ./buildLinux.sh

# Windows (ROCm or CUDA)
cd larshNeuron\gpuExt && buildWindows.bat
```

See [larshNeuron/gpuExt/README.md](larshNeuron/gpuExt/README.md) and [docs/gpuOptimization.md](docs/gpuOptimization.md) for compiler details and throughput benchmarks.

### 1. Load a Model from the Zoo (with a One-Line Hardware Mode Switch)

```python
from larshNeuron.models import buildModel, listModels
from larshNeuron.nn import estimateTransistorCount

print(f"Registered architectures: {len(listModels())}")  # 11 pure + 6 hybrid

model = buildModel(
    "M2C",
    numClasses=10,
    complexity="compact",         # micro | compact | standard | wide | deep
    evalTier="tier1Surrogate",    # fast ODE-calibrated PyTorch surrogate
)
print(estimateTransistorCount(model, includeBreakdown=True)["coreTransistors"])

# Flip directly to full 8-node continuous transistor-level ODE evaluation
model.setEvalTier("tier2Ode")
print(model.evalTier.value)
```

### 2. Compose Your Own Oscillatory Network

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

### 3. Drop Down to the Raw 13T+1C Transistor-Level Circuit

```python
from larshNeuron.core.circuit import Circuit, dc

ckt = Circuit(process="16nmFINFET", vdd=0.90, vbias=0.50)
ckt.addStimulus("stim", dc(0.90))
ckt.addNeuron(name="N0", inp="stim", out="out", vDram=0.85)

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

Ready-to-run demos live in [examples/](examples/), including `quickstartModelZoo.py`, `quickstartCustomNetwork.py`, `quickstartFourFamilies.py`, `quickstartSingleNeuron.py`, `runArray4x4.py`, `runDynamicsSuite.py`, and `runFhnStyleAtlas.py`.

---

## Capabilities & Benchmark Highlights

Even with deliberately compact **one-to-three-stage** networks, lightweight augmentation, and zero architecture search, Larsh oscillatory models hold their own against classic digital and physical-hardware benchmarks while dominating native continuous-time tasks:

- **Competitive vision in tiny footprints:** Three-stage convolutional **`M2C`** hits **`99.23%` MNIST** (matching iso-MAC LeNet-5 and edging past fabricated 130 nm NeuRRAM at `99.02%`) and **`90.74%` Fashion-MNIST** (`~363k` MACs, using zero-transistor passive `2x2` pooling). Full 8-node ODE plateau checks closely mirror surrogate accuracy (`98.93%` MNIST, `89.60%` Fashion-MNIST; peaking at `100%` and `92.7%` on `n = 150` verification subsets).
- **Strong learning with zero backpropagation:** Full-duplex **`M3` (DuplexProp)** sends FM features forward and AM error backward on the same links to reach **`97.46%` MNIST** (`97.8%` ODE) and **`87.58%` Fashion-MNIST** (`88.2%` ODE) -- staying within `1.2` percentage points of dense `M2` with no backward weight chain. Strictly local `3f0` Forward-Forward (`M6`) reaches `93.71%` (`95.7%` single-pass) on MNIST and `84.45%` (`84.8%` ODE) on Fashion-MNIST.
- **Sub-4-nanosecond Ising optimization:** Ramped `65 GHz` 2:1 SHIL anneals `8x8` binary spin grids in **`3.8 ns`** -- roughly **`26,000x` faster** than megahertz CMOS oscillator Ising chips -- boosting corrupted pixel accuracy from `74.6%` to `79.3%`.
- **Zero-transistor anomaly & OOD awareness:** Directly shorting sensory and predicted buses yields **`0.936` / `0.963`** corruption AUROC and **`0.880` / `0.885`** cross-dataset out-of-distribution AUROC (`FMNIST <-> MNIST`, beating predictive-coding MLP at `0.826`) without adding a single comparator transistor.
- **Native temporal & RF intelligence (no FFT required):** Hits **`94.57%`** on speaker-disjoint 7-vowel recognition with **`+61.5 pp` whisper rescue** (`0.25x` input volume lifted from `15.84%` to `77.38%`), **`100.0%`** accuracy separating four equal-power gigahertz pulse shapes in just `52` transistors (where a scalar power detector scores random `25%`), and **`2.86 deg` MAE** (`0.8 fs` residual timing error) on picosecond angle-of-arrival beamforming.
- **Contrast invariance, continual memory & live self-healing:** `LarshOmni` holds steady from `0.25x` to `2.50x` contrast (`98.2%`-`98.3%` MNIST, `86.3%`-`87.0%` FMNIST), jumps two-task (`5+5`) class-incremental accuracy from `52.9%` to **`75.6%`** (FMNIST) and `81.2%` to **`87.3%`** (MNIST) with eDRAM EWC + VSA, and live online perturbation steps actively heal mismatched 16 nm Monte Carlo dies (`+3.8 pp` mean recovery in 5 steps).

![Multi-species AI benchmark suite across vision, Ising, continual learning, vowels, and AoA](assets/fig3AiBenchmarks.png)

*Performance across vision scaling, `3.8 ns` Ising denoising, `10x` contrast stability, continual learning, live die healing, spoken vowels, and sub-picosecond angle-of-arrival localization.*

### The 17-Model Zoo at a Glance

Every model is tunable across five presets (`micro`, `compact`, `standard`, `wide`, `deep`) or custom `width` and `depth`. All static vision numbers use a strict zero-leakage `55,000 / 5,000 / 10,000` split (`N_T` lists core transistors excluding off-array LO/DAC/ADC periphery). Entries marked `Pending` have completed full `10,000`-image Tier-1 surrogate results while secondary Tier-2 ODE verification runs finish.

| ID | Class | Family | Learning Rule | FMNIST (T1 / ODE) | MNIST (T1 / ODE) | Core `N_T` | Role |
|---|---|---|---|---|---|---:|---|
| `M1` | `LarshRateNet` | F1 | Rate readout (0-BP) | `--` / `77.3%` | `--` / `84.0%` | `260` | Ultra-tiny rate baseline |
| `M2` | `LarshSpecNet` | F1 | Calibrated surrogate | `88.77%` / `89.6%` | `98.72%` / `99.4%` | `80.9k` | Dense DCT-64 wave mixer |
| `M2C` | `LarshConvSpecNet` | F1 | DW/PW + 0-T pooling | `90.74%` / `89.6%` avg | `99.23%` / `98.9%` avg | `98.6k-198k` | Flagship vision accuracy |
| `M3` | `LarshDuplexNet` | F2 | Duplex DFA (0-BP) | `87.58%` / `88.2%` | `97.46%` / `97.8%` | `15.4k` | Full-duplex FM/AM learner |
| `M4` | `LarshWalshMgdNet` | F2 | FDM-MGD (0-BP) | `83.00%` / Pending | `93.63%` / Pending | `3.8k-7.7k` | Model-free live perturbation |
| `M5` | `LarshEquilibNet` | F3 | OIM-EP (0-BP) | `71.36%` / Pending | `77.58%` / Pending | `442` | Pure oscillator EP head |
| `M6` | `LarshSpectralFfNet` | F1 | `3f0` local FF | `84.45%` / `84.8%` | `93.71%` / Pending | `56.6k-66.6k` | Strictly local goodness |
| `M7` | `LarshPhaseNet` | F1 | Adler PhaseProp | `86.89%` / Pending | `97.79%` / Pending | `92.4k` | Deep continuous-phase net |
| `M8` | `LarshVsaNet` | F1 | RFF + OnlineHD | `82.34%` / Pending | `90.93%` / Pending | `16.6k-33.3k` | Fast associative bundling |
| `M9` | `LarshReward3fNet` | F1 | 3-Factor Hebbian | `80.15%` / Pending | `91.81%` / Pending | `1.0k-7.7k` | Scalar reward-only learning |
| `M10` | `LarshJeffressNet` | F4 | `v1`-Adler STDP | Temporal (`47.5%` static) | Temporal | `52` | Picosecond coincidence unit |
| `H1` | `VsaDuplexNet` | F1+F2 | 1-/100-shot hybrid | `64.0%` (1s) / `73.3%` (100s) | `67.3%` (1s) / `88.7%` (100s) | `1,092` | Fast few-shot adaptation |
| `H2` | `SpectralEpNet` | F1+F3 | F1 enc. + F3 EP | `84.68%` / `88.0%` | `94.93%` / Pending | `3,874` | `+13` to `+17 pp` over `M5` |
| `H3` | `IsingSpecNet` | F3+F1 | SHIL + 0-T `XERR` | Denoise `79.3%`; OOD `0.880` | Denoise `77.0%`; OOD `0.885` | `13`/spin | `3.8 ns` anneal + anomaly |
| `H4` | `ContinualHealNet` | F1+F2 | eDRAM EWC + MGD | Die heal `66.8 -> 70.6%` | Die heal `70.2 -> 74.0%` | `--` | Online mismatch recovery |
| `H5` | `ChronoSpaceNet` | F1+F4 | Multi-domain temporal | Vowel `94.57%`; AoA `85.7%` | Pulse shape `100.0%` | `52-1,014` | Zero-FFT native time/RF |
| `LarshOmni` | `LarshOmniNet` | F1-F3 | Unified vault + EWC | `87.03%` (CIL `75.57%`) | `98.34%` (CIL `87.27%`) | `30.8k` | Shared-vault multitask hub |

For full multi-seed statistics, plateau averages, width-vs-depth notes, and core-plus-periphery energy amortization equations, see [docs/modelZoo.md](docs/modelZoo.md) and [docs/architectureApi.md](docs/architectureApi.md).

---

## Where This Is Headed

The models here are only the first chapter -- compact, shallow baselines meant to prove that a single 13-transistor oscillator can act as a general neural primitive. Because `larshNeuron` exposes both fast differentiable surrogates and physics-faithful circuit ODEs, several big frontiers are wide open:

- **Scaling up the AI side:** Swapping shallow 1-3 stage probes for deeper residual blocks, wave-domain attention, learned multi-tone carrier allocation, and hybrid sparse-ring `Family 3` arrays (bypassing the all-to-all conductance ceiling discovered in `M5`/`H2`).
- **From standard CMOS to nonvolatile upgrades:** The `10 fF` eDRAM capacitor sits completely outside the ring loop, making it straightforward to drop in back-end-of-line (BEOL) memristors, FeFETs, or MRAM/RRAM weight elements without rewriting the oscillator dynamics.
- **Monolithic silicon & smart edge systems:** Moving beyond our discrete FR-4 *Mk1* prototype toward taped-out CMOS arrays paired with shared LO synthesizers, buffered long-wire FM trunks, and thick-oxide write gates for direct-to-waveform RF sensing, ultra-low-power speech/acoustic wake-up, radar localization, and autonomous real-time control with zero FFT front end.

Note: all 16 nm FinFET metrics and neural network results in this repository come from commercial 16 nm FinFET PDK simulations in Cadence Spectre and our parity-verified 8-node continuous ODE solver; our *Larsh Neuron Mk1* PCB is an unweighted discrete 11-transistor benchtop hardware prototype validating the core self-oscillation principle ahead of monolithic ASIC fabrication.

---

## Built at INQUIRE Lab (University of Oklahoma)

This project was developed at the **INQUIRE Lab** (*Intelligent Neuromorphic and Quantum Understanding for Innovative Research and Engineering*) inside the School of Electrical and Computer Engineering, Gallogly College of Engineering, at **The University of Oklahoma** (Norman, OK).

Led by **Dr. Yaser Mike Banad** (Neuromorphic Intelligent Computing Systems Group) and **Dr. Sarah S. Sharif** (Director of QNETS), INQUIRE Lab pushes at the intersection of artificial intelligence, neuromorphic computing, next-generation semiconductor devices, photonics, quantum technologies, and smart hardware systems. Across [inquirelab.ai](https://inquirelab.ai/) and [github.com/INQUIRELAB](https://github.com/INQUIRELAB), our group spans the full stack -- from FinFET spiking neurons and memristor/RRAM device physics to spiking neural network formation control for autonomous UAVs and multi-agent systems. `larshNeuron` sits right at the center of that mission, connecting compact transistor-level hardware physics directly to open, composable neural network software anyone can explore.

---

## Under the Hood: Layout, Validation & Spectre

```text
LarshOscillatoryClassNeuralNetwork/
|-- larshNeuron/
|   |-- core/          # 8-node processes, compact FinFET models, ODE RHS, RK4/TR-BDF2 solvers, Circuit, dynamics
|   |-- families/      # Four passive wiring families (F1-F4) and memory modes (Mode A / Mode B)
|   |-- nn/            # Composable PyTorch layers, blocks, encoders, readouts, couplers, transistor counter
|   |-- models/        # Registry & adjustable-complexity zoo (11 pure + 6 hybrid architectures)
|   |-- training/      # Surrogate, Duplex DFA, MGD, Forward-Forward, PhaseProp, VSA, EP, EWC, ODE evaluator
|   |-- plotting/      # Waveform, phase-portrait, and bifurcation atlas plotting utilities
|   `-- gpuExt/        # Optional unified AMD ROCm HIP / NVIDIA CUDA extension (_larshGpuExt)
|-- examples/          # Quickstarts, 4x4 array demo, and dynamical-systems atlas scripts
|-- benchmarks/        # Dataset loaders, CLI runners, and frozen v1 JSON baselines
|-- calibration/       # Compact EKV/Virtual-Source calibration JSONs and fitting scripts
|-- validation/        # 66-gate P0-P6 Spectre parity suite + API and solver unit tests
|-- spectre/           # NDA-scrubbed Cadence Spectre decks, Verilog-A spike analyzers, campaign runners
|-- docs/              # architectureApi.md, gpuOptimization.md, modelZoo.md
`-- assets/            # README figures, larshNeuronHero.gif, and generateHeroGif.py
```

### Verification (`66/66` Parity Gates)

Run the core unit tests and composable API suite right out of the box (no external PDK files required):

```bash
pytest validation/testComposableApi.py validation/testMetricsEdgeCases.py validation/testCat3Cat4Dynamics.py
pytest validation/testCircuitTopologies.py validation/testSingleNeuronAccuracy.py
```

All **66/66** cross-domain parity checks (`P0`-`P6`) pass against 16 nm FinFET Spectre with frozen reference outputs in `validation/results/` (`R^2 = 0.9995` frequency parity, `0.75%` median error; `R^2 = 0.9968` energy-per-spike parity on 100 unseen 3D operating points). See [validation/README.md](validation/README.md) for the full stage breakdown.

### Cadence Spectre Decks (`spectre/`)

**No proprietary foundry files are included in this repository.** All TSMC 16 nm FinFET (`N16ADFP`) PDK model cards, raw `.raw` PSF archives, GDSII layouts, and foundry device I-V tables are excluded. If you hold an independent TSMC N16ADFP license and a local Cadence Spectre installation, point `TSMC_N16_PDK_MODEL` to your own model usage file and check [spectre/README.md](spectre/README.md) for standalone `.scs` decks and campaign runners:

```bash
export TSMC_N16_PDK_MODEL="<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs"
export TSMC_N16_PDK_INCLUDE="$TSMC_N16_PDK_MODEL"
```

---

## License and Patent Notice

- **Software Copyright License (`BSD-3-Clause`):** Source code, simulation scripts, Verilog-A analysis helpers, schematic netlist templates, examples, and documentation in this repository are licensed under the verbatim 3-Clause BSD License ([LICENSE](LICENSE)), including Clause 3 non-endorsement. **This license covers software copyright only.**
- **Patent Rights Reserved:** Nothing in [LICENSE](LICENSE), this repository, or use of the software grants any express or implied license under any patent or patent application owned or controlled by the Board of Regents of the University of Oklahoma or the authors, including **U.S. Provisional Patent Application No. 63/984,485** (**University of Oklahoma Docket No. OU 2026-050**) and any related non-provisional, PCT, continuation, divisional, or foreign counterpart filings. Fabricating hardware, taping out integrated circuits (ASICs), selling, or commercially practicing any claimed circuit topology or method requires a separate written patent license from the University of Oklahoma. See [PATENT_NOTICE.md](PATENT_NOTICE.md) for complete terms.
  - **Licensing Inquiries:** University of Oklahoma Office of Technology Commercialization (OTC), Docket Reference `OU 2026-050`, Five Partners Place, 201 Stephenson Pkwy., Ste. 4500, Norman, OK 73019 (`otc@ou.edu`, `(405) 325-3800`), or corresponding author Prof. Yaser Mike Banad (`bana@ou.edu`).
- **Third-Party Foundry IP:** No proprietary foundry PDK files, transistor model cards, GDSII libraries, or raw foundry characterization data are redistributed here.

---

## Citation and Acknowledgements

Machine-readable metadata lives in [CITATION.cff](CITATION.cff). If this library helps your research, please cite:

```bibtex
@article{larsh2026larshneuron,
  author  = {Larsh, Logan and Sharif, Sarah and Banad, Yaser Mike},
  title   = {A 13-Transistor Multi-Domain {CMOS} Neuron for Gigahertz Computing and Online Learning},
  journal = {npj Unconventional Computing},
  year    = {2026},
  note    = {Manuscript submitted to npj Unconventional Computing}
}
```

This work was funded in part by the U.S. National Science Foundation (NSF) under Award No. `2432082`. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation. We also thank TSMC for access to the 16 nm FinFET process design kit used in our circuit simulations, and the School of Electrical and Computer Engineering at the University of Oklahoma for computational and laboratory support.
