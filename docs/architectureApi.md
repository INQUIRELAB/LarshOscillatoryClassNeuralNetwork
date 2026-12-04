# Architecture and Python API Reference (`larshNeuron`)

This document describes the unmodified 13T+1C CMOS Larsh Neuron circuit abstraction, the 8-node continuous physical ordinary differential equation (ODE) solver, the four passive exterior wiring families, memory-port modes, evaluation tiers, and the canonical `lowerCamelCase` Python API surface.

---

## 1. Unmodified 13T+1C Unit Cell and 8-Node ODE Core

All nominal 16 nm FinFET pre-tapeout simulations use uniform minimum transistor sizing (`l = 16 nm`, `nfin = 2`, `W = 58 nm`, single finger `nf = 1`, `multi = 1`, `sa = sb = 90 nm`) paired with one isolated linear capacitor `C0 = 10.0 fF` outside the oscillator timing loop:

1. **Three-stage current-starved ring core (M0-M5):** Closed loop of three CMOS inverters sharing floating virtual ground `vVgnd`. Unloaded nominal oscillation reaches `65.72 GHz` (`VDD = 0.90 V`, `27 C`, dynamic pulsed write; `65.8 GHz` / `T0 = 15.17 ps` transient/PSS; `8.3-24.0 GHz` under `0.5-2.0 fF` interstage parasitic proxies).
2. **Phase-offset output buffer (M6-M9):** PMOS pull-up M6 taps stage `v3` and NMOS pull-down M7 taps stage `v1` at a `120 deg` phase offset, returning to ground through parallel diode-connected M8 and analog bias transistor M9 (`Vbias`). At `Vbias = 0.500 V`, output stays orthogonal to oscillation rate (`<= 0.53%` frequency shift for `Vbias <= 0.54 V`, above which M6/M7 overlap shoot-through compresses peaks).
3. **Series-stacked tail and 1T1C eDRAM weight cell (M10-M12, `C0 = 10.0 fF`):** Lower transistor M12 is gated by stored weight voltage `vCap` on `C0` (written through pass-gate M11). Upper stimulus transistor M10 stacks above M12 with intermediate electrostatic shield node `vTail`, gating the core into `7.2 nW` standby whenever `min(Vstim, vCap) <= 0.30 V` (`5.56 nW` unrefreshed passive sleep) while keeping `vCap` ripple below `0.41 mV` peak-to-peak (`0.22 mV` dynamic hold; `0.18 mV` transparent).

### Physical 8-Node State Vector (`numStates = 8`)

`larshNeuron` integrates the continuous nodal potential vector:

```text
V = [v1, v2, v3, vVgnd, vTail, vOut, vSrc, vCap]^T  (in R^8)
```

driven by external control ports `u(t) = [Vstim, VBL, VWL, Vbias, VDD]^T`:

| Index | Constant | State Name | Schematic Net | Manuscript Symbol | Physical Role and Connected Elements | Dominant Capacitances |
|---:|---|---|---|---|---|---|
| 0 | `idxV1` | `v1` | `net1` | `v_1` | Ring stage 3 output / stage 1 input; drives M7 pull-down | Ring gate/drain junctions, triode `Cgd` |
| 1 | `idxV2` | `v2` | `net2` | `v_2` | Ring stage 1 output / stage 2 input | Ring gate/drain junctions, triode `Cgd` |
| 2 | `idxV3` | `v3` | `net9` | `v_3` | Ring stage 2 output / stage 3 input; drives M6 pull-up | Ring gate/drain junctions, triode `Cgd` |
| 3 | `idxVvgnd` | `vVgnd` | `net8` | `v_vgnd` | Shared ring virtual ground above M10 | Three NMOS sources, M10 drain, `Cgd` |
| 4 | `idxVtail` | `vTail` | `net10` | `v_mid` | Series-stacked tail mid-node between M10 and M12 (shields `vCap`) | M10 source and M12 drain |
| 5 | `idxVout` | `vOut` | `net26` | `V_out` | Phase-offset spike output driving fan-out | M6/M7 drains, triode `Cgd`, `Cload` |
| 6 | `idxVsrc` | `vSrc` | `net15` | `v_src` | Pull-down return above diode M8 and bias M9 | M7 source, M8 gate/drain, M9 drain |
| 7 | `idxVcap` | `vCap` | `net4` | `V_cap` | 1T1C eDRAM weight storage node (M11, M12 gate, `C0`) | `C0 = 10.0 fF`, M12 gate, M11 drain, `Cgd` |

### Kirchhoff Current-Law Formulation and Integrators

The explicit ODE reduces the symmetric positive-definite capacitance matrix `C(V)`:

```text
C(V) * dV/dt = I_net(V, u(t)) + c_DD * dVDD/dt
```

with net branch currents:
- `v1`: `I_M4 - I_M5`
- `v2`: `I_M0 - I_M1`
- `v3`: `I_M3 - I_M2`
- `vVgnd`: `I_M1 + I_M2 + I_M5 - I_M10`
- `vTail`: `I_M10 - I_M12`
- `vOut`: `I_M6 - I_M7`
- `vSrc`: `I_M7 - I_M8 - I_M9`
- `vCap`: `I_M11 - I_leak(vCap, VWL)`

Device compact model highlights:
- Smooth, branchless, drain-source reversible EKV / Virtual-Source-inspired current kernel (`nsub = 1.230` NMOS, `1.189` PMOS; fit `R^2 = 0.99977` NMOS, `0.99988` PMOS vs. 16 nm BSIM-CMG sweeps).
- Phenomenological triode gate-to-drain capacitance stamping (`c_triode = 43.8 aF` PMOS, `14.2 aF` NMOS) reproducing both the upper-right crest shoulder and the `-0.12 V` Miller undershoot dip at `VBL = 0.60 V`.
- Sheu-Hu switch charge injection (`1.56-4.53 mV`) on wordline turn-off (`1.20 -> 0 V`).
- **Parity verification:** Passes `66/66` cross-domain parity gates against commercial 16 nm FinFET Spectre with a single unified parameter set (`T0 = 15.10` vs. `15.17 ps`, per-node NRMSE `2.4%-4.3%`; 100 unseen 3D `(VDD, Vstim, Vdram)` points: `R^2 = 0.9995` in frequency with `0.75%` median error, `R^2 = 0.9968` in energy per spike with `1.54%` median error).
- **Solvers:**
  - **TR-BDF2** (L-stable two-stage implicit scheme, default `dt = 0.25 ps`) fused with exact block-eliminated shared-bus KCL solves for stiff coupled circuits (`~23 fs` M7 discharge RC constant).
  - **RK4** (explicit fourth-order Runge-Kutta, default `dt = 0.20 ps`) for non-stiff uncoupled neuron sweeps and batch wave-mixing runs.
  - All `N` neurons pack into contiguous `[N, 8]` arrays across Numba CPU, NumPy, PyTorch, and optional ROCm HIP / CUDA (`_larshGpuExt`) backends (`<= 5.6e-15 V` cross-backend lockstep on CPU).

---

## 2. Four Programmable Operating Domains

Biasing external ports configures the unmodified cell across four domains:

- **Domain 1 (Rate-coded spiking, self-gating cutoff, and eDRAM retention):** Soft-minimum harmonic conductance `G_eff` across series-stacked tail M10/M12 (`r = 0.948` correlation with `min(Vstim, vCap)` on the 226,981-point 3D Spectre cube); silent cutoff below `0.30 V` (`7.2 nW` standby).
- **Domain 2 (Orthogonal AM and FM signaling):** Concurrent wideband linear FM on `Vstim` (`117.9 GHz/V`, settling within `20 ps`) and amplitude/trough modulation on `Vbias` (`<= 0.53%` carrier pull for `Vbias <= 0.54 V`, `FO = 1-2`).
- **Domain 3 (Injection-locked phase computing and Ising spins):** 1:1 injection locking provides continuous monotonic phase control (`138.3 deg` span at `61.01 GHz`, analytical Adler `1/cos(phi*)` Jacobian within `4.53%` median error); 2:1 subharmonic injection locking (SHIL) forms a symmetric binary spin double-well (`s_i in {-1, +1}`).
- **Domain 4 (Single-cell multi-wave inner products and MVM):** Bilinear mixing of frequency-multiplexed cosine vectors on a modulo-6 `IMD_{2,3}`-free lattice (`f_s,k = 2`, `f_BL,k = 5`, `f_IF = f_BL,k - f_s,k = 3 (mod 6)`; `1.2 GHz`-spaced modulo-12 subset preventing reverse-difference beats; `59.94 dB` baseband offset suppression). Unloaded schematic core efficiency reaches `7.67-30.7 fJ/MAC` at `0.90 V` (`6.73 fJ/MAC` ODE-calibrated at `0.75 V` 26T; `3.33 fJ/MAC` at `0.60 V` 13T), excluding off-array LO, DAC, and ADC periphery.

---

## 3. Four Passive Exterior Wiring Families

Every architecture in `larshNeuron` instantiates the identical 13T+1C core and differs only in passive exterior interconnect (`larshNeuron.families.WiringFamily`):

| Family | Enum Value | Module Class | Passive Exterior Elements | Key Capabilities / Models |
|---|---|---|---|---|
| **Family 1** | `family1SharedBus` | `SharedBusCrossbar` | Zero extra passives; M6-M9 outputs short directly onto common metal wire `busL` driving downstream M10 | Bare rate spiking (`M1`), dense/conv Mod-6 wave mixing (`M2`, `M2C`), `3f0` Forward-Forward (`M6`), phase nets (`M7`), VSA bundling (`M8`), 3-factor reward (`M9`), zero-transistor `DivNorm` & anti-phase `XERR` |
| **Family 2** | `family2RcSynapse` | `RcSynapseTile` | Low-pass inter-layer RC links (`R = 24-100 kOhm`, `Csyn = 2.5-14 fF`, bias `Vb0 = 0.52 V`) | Smooths spike bursts into rate potentials without anti-phase locking; concurrent forward-FM and backward-AM learning (`M3` DuplexProp) and live perturbation descent (`M4` FDM-MGD) |
| **Family 3** | `family3RingCoupled` | `RingAcCoupledTile` | Top-metal AC couplers (`C + R`) directly on internal ring nodes `v1`/`v2` (`AF: v1 <-> v2`; `OIM-EP: v1 <-> v1`); constant nodal-loading budget (`20 fF`, `G_budget = 180 uS` for 4-cell G3b/`H3`; `1.2 fF`, `G_budget = 400 uS` for v2 EP heads `M5`/`H2`) | Reciprocal Kuramoto relaxation (bypassing unidirectional M6-M9); 2:1 SHIL Ising denoising (`H3`) and local Equilibrium Propagation (`M5`, `H2`) |
| **Family 4** | `family4TemporalT` | `TemporalTSummerTile` | Weak `25 GHz` AC taps (`20 fF`, `30 kOhm`) into `v1` of delay cells feeding a three-leg resistive T-summer (`Cs = 10 fF`, `Rs = 65 kOhm`, shunt `Rth1 = 60 kOhm` to `Vth1 = 0.34 V`, `Ziso = 200.4 kOhm`), plus `6 fF / 100 kOhm` to `XOUT` (`52T` total) | Breaks `Z3` latch symmetry for monotonic picosecond delay steering and coincidence localization (`M10`, `H5`) |

---

## 4. Memory Access Modes and Evaluation Tiers

### Memory Access Modes (`MemoryMode`)

- **`modeAHold` (Mode A -- Write-then-Hold):** Pulsed wordline write (`VWL = 1.20 V`) followed by `VWL = 0 V` hold. Parking idle bitlines at mid-rail (`VBL = 0.45 V`) cuts `85 C` M11 leakage by `8.18x` (`457.6` to `56.0 pA`) vs. grounded bitlines, extending retention `10.95x` to `203.8 us` at `85 C` (`394.6 us` at `27 C`), or `1.60 us` (`~160` consecutive `10 ns` passes) per `1%` (`9 mV`) droop.
- **`modeBLiveAc` (Mode B -- Transparent Live AC Bitline):** Continuous transparent write (`VWL = 1.25 V`) streaming live AC bitline waveforms directly into M12 for Mod-6/12 bilinear wave mixing. *Reliability note:* Continuous `VWL = 1.25 V` on a thin-oxide core FinFET is a schematic simplification; monolithic silicon tapeouts require a thick-oxide I/O pass device or reduced swing (`VWL <= 1.0 V`).

### Evaluation Tiers (`EvalTier`)

- **`tier1Surrogate` (Tier-1):** Full `n = 10,000` official test-set evaluation using the ODE-calibrated differentiable surrogate model (zero-leakage `55,000 / 5,000 / 10,000` train/val/test split).
- **`tier2Ode` (Tier-2):** Genuine 8-state continuous transient ODE verification on fixed subsets (`n = 150` to `500` images per rung) with constant-L2 RF peak-to-average-power-ratio (PAPR) back-off so high-crest patches do not compress the M10-M12 mixer. Across `n = 102` tethered checkpoints, Tier-1 vs. Tier-2 correlation reaches `r = 0.9859` (`MAE = 1.08 pp`).

---

## 5. Subpackage API Reference

Naming convention: classes use `UpperCamelCase`; functions, methods, modules, arguments, and attributes use `lowerCamelCase`.

### `larshNeuron.core`

- **`larshNeuron.core.processes`**
  - Constants: `idxV1`, `idxV2`, `idxV3`, `idxVvgnd`, `idxVtail`, `idxVout`, `idxVsrc`, `idxVcap`, `numStates` (`8`)
  - Tuples: `netNames`, `schematicNetNames`
  - Classes: `TransistorParams` (`toIvArray()`), `CircuitParasitics`, `ProcessModel` (`withOverrides(...)`, `thermalVoltage()`, `packKernelParams()`)
  - Functions: `getProcess(name="16nmFINFET")`, `listProcesses()`, `registerProcess(proc, overwrite=False)`
- **`larshNeuron.core.devices`**
  - `nmosIdsNumpy`, `pmosIsdNumpy`, `nmosIdsNb`, `pmosIsdNb`, `nmosIdsBatchNb`, `pmosIsdBatchNb`, `invWeightBatchNb`, `nmosIdsTorch`, `pmosIsdTorch`
- **`larshNeuron.core.ode`**
  - `larshOdeRhsNumpy`, `larshOdeRhsNumpyBus`, `larshNeuronRhsNb`, `larshNeuronBusSchur3Nb`, `larshOdeRhsTorch`, `larshOdeRhsTorchBus`
- **`larshNeuron.core.solvers`**
  - `solveRk4Numba`, `solveIndependentBatchNumbaParallel`, `solveTrbdf2BatchNumbaParallel`, `solveTrbdf2Numba`, `solveTrbdf2ReplicasNumbaParallel`, `solveRk4Numpy`, `solveTrbdf2Numpy`, `solveRk4Torch`, `solveTrbdf2Torch`
- **`larshNeuron.core.circuit`**
  - Classes: `Circuit`, `LayerHandle`, `SimulationResult`
  - Waveform builders: `dc`, `pulse`, `ramp`, `sine`
  - Batch runners: `simulateEnsemble`, `simulateBatch`
  - `Circuit` methods: `addNode`, `addStimulus`, `addNeuron`, `setVddWaveform`, `setVbiasWaveform`, `addAcCoupler`, `addAcInjection`, `addAcShunt`, `addRcNode`, `connectToRc`, `bindRcToNeuron`, `applyPelgromMismatch`, `setMismatch`, `addInputLayer`, `addLayer`, `connectLayers`, `simulate`
  - `SimulationResult` methods: `neuronIndex`, `neuronTraces`, `nodeVoltage`, `metrics`, `summary`
- **`larshNeuron.core.metrics`**
  - `analyzeNeuronWaveform`
- **`larshNeuron.core.dynamics`**
  - `evalSingleOdeRhs`, `findEquilibrium`, `computeJacobian`, `matchEigenvaluesHungarian`, `classifySpectrumHz`, `continue1dEquilibria`, `scan2dStabilityGrid`, `computeLimitCycleFloquetAndIprc`, `extractOdeBranchCurrents`, `computeOdeVtcAndPotential`, `regularizedDerivative`, `computeClarke3Phase`, `computeCylindricalEmbedding`, `computeFrenetSerretGeometry`, `extractPhysicalCycleLandmarks`
- **`larshNeuron.core.primitives`**
  - `fastCycleSeries`, `fastOlsIfExtract`, `samplePelgromChip`, `getMod6Calibration`, `larshMod6DotBatchOde`, `larshTiledMatvecOde`, `larshFmRateActivationOde`, `larshDivNormOde`, `larshPredictiveAnomalyOde`, `measureFreeSpinF0`, `larshIsingMrfDenoiseOde`, `makeHadamard16`, `larshVsaQueryOde`, `larshCfcStream4x4Ode`, `measureEdramLeakageAndSleepOde`, `getPhasePropCalibration`, `larshPhasePropEvalWeightsOde`, `build52tJeffressCircuit`, `parseJeffressResult`, `exactRmsShapeWf`

### `larshNeuron.gpuExt`

- **`larshNeuron.gpuExt.gpuBackend`**
  - Control/query: `isGpuAvailable`, `getActiveBackend`, `getLastRunBackend`, `recordBackendUsed`, `setComputeDevice`, `getBackendInfo`, `shouldUseGpu`, `clearGpuCache`, `verifyGpuIdle`
  - Dispatchers: `runMod6Gpu`, `runFmRateGpu`, `solveIndependentBatchGpu`, `solveTrbdf2BatchGpu`, `solveTrbdf2ReplicasGpu`
  - See [gpuOptimization.md](gpuOptimization.md) for compilation, precision modes, and measured speedups.

### `larshNeuron.plotting`

- `plotNeuron`, `plotNetworkOutputs`, `applyPublicationStyle`
- Dynamical suite plots: `plotCat3DrivingCurrents`, `plotCat3PhasePortraits`, `plotCat3ClarkeAndCylindrical`, `plotCat4_1dContinuationAndExcitability`, `plotCat4_2dVstimVdram`, `plotCat4_2dVstimVdd`, `plotCat4FloquetIprcNullclines`, `plotCat4SpectreVsOdeParity`
- FitzHugh-Nagumo-style atlas plots: `plotFhnAtlas01GlobalBifurcation`, `plotFhnAtlas02Nullclines2dAndWaveformMorph`, `plotFhnAtlas03ReviewerRobustness`

### `larshNeuron.families`

- Enums: `WiringFamily`, `MemoryMode`, `EvalTier`
- Base types: `CellOperatingConfig`, `LarshFamilyModule`
- Family modules: `SharedBusCrossbar`, `RcSynapseTile`, `RingAcCoupledTile`, `TemporalTSummerTile`

### `larshNeuron.nn`

- **Layers:** `LarshMod6Linear`, `LarshMod6Conv2d`, `LarshDepthwiseConv2d`, `LarshPointwiseConv2d`, `LarshPassiveAvgPool2d`, `LarshFmHopfAct`, `LarshDiff26tAct`, `LarshDivNorm`, `LarshAntiPhaseError`, `LarshPhaseLinear`, `LarshVsaBundle`, `LarshDuplexLinear`, `LarshIsingGrid`, `LarshKuramotoEpLayer`, `LarshJeffressDelayBank`
- **Blocks:** `LarshSpecBlock`, `LarshConvSpecBlock`, `LarshHybridStack`, `composeNetwork`
- **Encoders:** `Dct2Encoder`, `Fft2ComplexEncoder`, `Patch4x4Encoder`, `SharedPatchFrontend`, `BipolarNoiseEncoder`, `standardizeSplit`
- **Readouts:** `RateReadout`, `SpectralIfReadout`, `CosinePrototypeReadout`, `PhaseCoherenceReadout`, `CoincidenceReadout`
- **Coupling:** `SharedBusCoupler`, `RcSynapseCoupler`, `RingAcCoupler`, `TemporalTSummerCoupler`
- **Transistor accounting:** `estimateTransistorCount`, `countDenseCoreTransistors`, `countConvCoreTransistors`, `buildPeripheryAmortization`

### `larshNeuron.training`

- **Calibration:** `getDefault16nmCalibration`, `runLiveOdeCalibration`, `loadOrComputeCalibration`
- **Surrogate trainers:** `trainSpecNet`, `trainConvSpecNet`, `clampD16TilesInplace`, `injectMod6Noise`, `augmentImages28`
- **Local / backprop-free trainers:** `trainDuplexDfa`, `trainWalshMgd`, `trainSpectralFf`, `trainPhaseNet`, `trainVsaOnlineHd`, `trainReward3f`
- **Equilibrium trainers:** `trainOimEpSingleLayer`, `trainDeepEp`, `trainSpectralEp`
- **Continual & mismatch healing:** `trainLarshOmni`, `runSplitContinual`, `healPelgromDieOde`
- **Tier-2 ODE evaluators:** `evalSpecNetOde`, `evalConvSpecNetOde`, `evalDuplexDfaOde`, `evalSpectralFfOde`, `evalPhaseNetOde`, `evalVsaOde`, `evalOimEpLayerOde`, `evalIsingMrfOde`, `evalSharedPatchFrontendOde`

### `larshNeuron.models`

- Registry functions: `buildModel`, `listModels`, `getModelSpec`, `ModelSpec`
- Complexity presets: `"micro"`, `"compact"`, `"standard"`, `"wide"`, `"deep"`
- See [modelZoo.md](modelZoo.md) for all 11 pure models, 6 hybrids, verified benchmark results, and usage snippets.

---

## 6. Minimal End-to-End Circuit Example

```python
from larshNeuron.core.circuit import Circuit, dc
from larshNeuron.core.processes import getProcess

proc = getProcess("16nmFINFET")
ckt = Circuit(process=proc, dynamicDram=True)

stimNode = ckt.addStimulus("stim", dc(0.90))
outNode = ckt.addNode("out")

ckt.addNeuron("n0", inp=stimNode, out=outNode, vBl=dc(0.90), vWl=dc(1.25))
ckt.setVddWaveform(dc(0.90))
ckt.setVbiasWaveform(dc(0.50))

result = ckt.simulate(tStop=2.0e-9, dt=0.25e-12)
print(result.summary())
```
