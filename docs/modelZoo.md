# Larsh Neuron Model Zoo (`larshNeuron.models`)

Every model in `larshNeuron.models` instantiates the identical, unmodified 13T+1C CMOS unit cell (`l = 16 nm`, `nfin = 2`, `W = 58 nm`, `C0 = 10.0 fF`) differentiated solely by passive exterior wiring (`WiringFamily`), memory-port mode (`MemoryMode`), and training rule.

All static vision benchmarks use a strict zero-leakage partition (`55,000` train / `5,000` validation / `10,000` official test) with lightweight augmentation (`+/- 1 px` translation on MNIST; `+/- 1 px` translation plus horizontal flip on Fashion-MNIST).

---

## 1. Pure Models (11 Architectures)

| ID | Class Name | Family | Mode | Learning Rule | FMNIST Tier-1 (`n=10,000`) | FMNIST Tier-2 ODE | MNIST Tier-1 (`n=10,000`) | MNIST Tier-2 ODE | Core `N_T` [1] | Key Finding / Trade-Off |
|---|---|---|---|---|---|---|---|---|---:|---|
| `M1` | `LarshRateNet` | F1 | A | Rate readout (0-BP) | -- | `77.3%` (v1 ODE) | -- | `84.0%` (v1 ODE) | `260` | Ultra-tiny baseline; limited spatial capacity |
| `M2` | `LarshSpecNet` | F1 | B | Calibrated surrogate (26T) | `88.77%` | `89.6%` (`r >= 0.994`) | `98.72%` | `99.4%` (`r >= 0.994`) | `80.9k` | Dense DCT-64 baseline |
| `M2C` | `LarshConvSpecNet` | F1 | B | DW/PW + 0-T pooling | **`90.74%`** [2] | **`92.7%`** peak [3] (`89.60%` mean) | **`99.23%`** [2] | **`100%`** peak [3] (`98.93%` mean) | `98.6k-198k` | Top vision accuracy via `4x4` patch locality |
| `M3` | `LarshDuplexNet` | F2 | A | Duplex DFA (0-BP) | `87.58%` | `88.2%` [4] | `97.46%` | `97.8%` | `15.4k` | Within `1.2 pp` of `M2`; no backward chain |
| `M4` | `LarshWalshMgdNet` | F2 | B | FDM-MGD (0-BP) | `83.00%` | Pending [6] | `93.63%` | Pending [6] | `3.8k-7.7k` | Model-free perturbation; slower at scale |
| `M5` | `LarshEquilibNet` | F3 | A | OIM-EP (0-BP) | `71.36%` (1L) | Pending [6] | `77.58%` (1L) | Pending [6] | `442` | All-to-all fan-in saturates `G_budget` (`400 uS`, `1.2 fF` v2 head; `180 uS`, `20 fF` in 4-cell G3b) |
| `M6` | `LarshSpectralFfNet` | F1 | A | `3f0` local FF | `84.45%` (`85.5%` 1-pass) | `84.8%` [5] | `93.71%` (`95.7%` 1-pass) | Pending [6] | `56.6k-66.6k` | Strictly local goodness; strong single-pass accuracy |
| `M7` | `LarshPhaseNet` | F1 | A | Adler PhaseProp | `86.89%` (depth; `82.13%` shallow) | Pending [6] | `97.79%` (depth; `91.12%` shallow) | Pending [6] | `92.4k` | Strong depth gain over shallow phase nets |
| `M8` | `LarshVsaNet` | F1 | B | RFF + OnlineHD | `82.34%` (`73.8%` 1-pass) | Pending [6] | `90.93%` (`82.5%` 1-pass) | Pending [6] | `16.6k-33.3k` | Fast single-pass associative bundling |
| `M9` | `LarshReward3fNet` | F1 | B | 3-Factor Hebbian | `80.15%` | Pending [6] | `91.81%` | Pending [6] | `1.0k-7.7k` | Scalar reward-only rule; compact footprint |
| `M10` | `LarshJeffressNet` | F4 | A | `v1`-Adler STDP | `47.5%` static binary symmetry | N/A (temporal) | `47.5%` static binary symmetry | N/A (temporal) | `52` | Chance on static vision; excels in picosecond AoA |

---

## 2. Multi-Family Hybrid Models (6 Architectures)

| ID | Class Name | Families | Mode | Learning Rule | Verified Benchmark Metrics | Core `N_T` [1] | Notes / Trade-Off |
|---|---|---|---|---|---|---:|---|
| `H1` | `VsaDuplexNet` | F1+F2 | A/B | 1-/100-shot hybrid | FMNIST `64.0% / 73.3%` (v1); MNIST `67.3% / 88.7%` (v1) | `1,092` | Rapid low-shot adaptation from VSA initialization |
| `H2` | `SpectralEpNet` | F1+F3 | A/B | F1 encoder + F3 EP | FMNIST `84.68%` T1 / **`88.0%`** ODE [5] (`77.0%` unlock); MNIST `94.93%` T1 (`91.4%` unlock), MNIST ODE Pending [6] | `3,874` | `+13.3` to `+17.4 pp` over `M5`; unlocks at `N_lat = 48` (`PLV = 0.22`) |
| `H3` | `IsingSpecNet` | F3+F1 | A/B | SHIL + 0-T `XERR` | `8x8` pixel denoising (`p=25%`, `3.8 ns`, v1 ODE): `74.6% -> 79.3%` (FMNIST), `77.0%` (MNIST); corruption AUROC `0.936 / 0.963`; cross-OOD AUROC `0.880` (`FM->MN`) / `0.885` (`MN->FM`) | `13` / spin | Sub-4 ns Ising anneal + zero-transistor anomaly trigger |
| `H4` | `ContinualHealNet` | F1+F2 | A/B | eDRAM EWC + MGD | Pelgrom local-mismatch healing (`n = 5` dies, 5 `FDM-MGD` steps, v1 ODE): `66.8% -> 70.6%` (FMNIST), `70.2% -> 74.0%` (MNIST) | -- | Live online recovery on mismatched 16 nm dies |
| `H5` | `ChronoSpaceNet` | F1+F4 | A/B | Multi-domain temporal | Deterding 7-vowel: `94.57%` T1 (`M2`, `1,014T`; `87.78%` v1 ODE; `M6` `92.31%` at `3,328T`; `0.25x` whisper rescue `15.84% -> 77.38%`); equal-RMS pulse morphology: `100.0%` (`52T`); 7-bin AoA: `85.7%` (`364T`, `2.86 deg` MAE, `0.8 fs` residual, v1 ODE) | `52-1,014` | Native continuous-time processing with zero front-end FFT |
| `LarshOmni` | `LarshOmniNet` | F1-F3 | A/B | Unified vault + EWC | FMNIST `87.03%` (`0.25x` contrast: `86.3%`); MNIST `98.34%` (`0.25x` contrast: `98.2%`); 2-task (`5+5`) CIL `75.57% / 87.27%`, TIL `92.11% / 98.89%` | `30.8k` | Shared weight vault with contrast invariance and continual memory |

### Table Footnotes

1. **Core `N_T`:** Time-multiplexed core transistor count at the peak reported rung, excluding shared off-array LO, DAC, and ADC periphery.
2. **Multi-seed `M2C` checks (`n = 3`, sample s.d.):** FMNIST `90.39 +/- 0.33%` (`98,592T`, `363,264` MACs); MNIST lighter two-stage `99.12 +/- 0.06%` (`95,680T`; peak `99.23%` at `198,432T`, `364,864` MACs).
3. **`M2C` Tier-2 ODE plateau (`n = 150` per rung, `~+/- 2.4 pp` binomial s.e.m.):** Individual runs show expected finite-sample spread (`87.33%` at `98.6kT`, `92.67%` at `198.4kT` with `r = 0.986` on FMNIST; peaking at `100.0%` on MNIST subsets). Across five plateau rungs (`N_T >= 95k`), mean Tier-2 ODE matches Tier-1 closely: `89.60%` vs. `90.27%` (FMNIST, mean `r = 0.975`) and `98.93%` vs. `99.18%` (MNIST, mean `r = 0.992`).
4. **`M3` Tier-2 ODE:** Width ODE `87.60%` (`3,848T`); depth ODE `88.20%` (`81,952T`) on FMNIST; `97.80%` on MNIST.
5. **Completed FMNIST Tier-2 ODE width checks:** `M6` reached `84.8%` at `66,560T` (`n = 250`, `r = 0.985` vs. `83.47%` width Tier-1); `H2` reached `88.0%` at `1,066T` (`n = 150`, `r = 0.995`).
6. **Pending Tier-2 ODE sweeps:** Entries marked `Pending` currently report completed full `n = 10,000` Tier-1 surrogate results; sibling secondary-species Tier-2 transient ODE sweeps (MNIST `M6`/`H2` and `M4`/`M5`/`M7`/`M8`/`M9`) have not yet been finalized and are intentionally left unpopulated rather than extrapolated.

---

## 3. Core Energy and Periphery Amortization Context

ODE-calibrated differential `26T` tiles at `0.75 V` operate at `6.73 fJ/MAC` (`3.33 fJ/MAC` for `0.60 V` single-ended `13T`), excluding off-array LO, DAC, and ADC periphery:
- Compact `M3`: `15.9-31.9 pJ/image` (core-only)
- `M2` (`H = 128`): `63.8 pJ/image` at `0.75 V` (`42.1 pJ/image` at `0.60 V`, `-34%` power with unchanged `87.8% / 98.8%` ODE accuracy)
- Wide `M2`: `335.3 pJ/image` (core-only)
- `M2C`: `0.62-2.48 nJ/image` (core-only)

First-order analytical periphery amortization (`T_win = 4.44 ns`, `16` MACs/tile, shared `1.8 mW` LO, shared `0.45 mW` DAC bus, per-tile `45 fJ` SAR ADC = `2.81 fJ/MAC`) places total energy at `48.6 fJ/MAC` for small `N = 16` arrays before amortizing toward `9.7 fJ/MAC` (`206 TOPS/W`) for `0.75 V` `26T` at `N = 4,096` tiles (`6.3 fJ/MAC`, `317 TOPS/W` for `0.60 V` `13T`). Use `larshNeuron.nn.buildPeripheryAmortization` to inspect array-size trade-offs directly.

---

## 4. Complexity Presets

`buildModel(...)` accepts five standardized `complexity` presets that scale layer width, channel counts, or block depth along the transistor-budget Pareto frontier:

| Preset | Intended Role |
|---|---|
| `"micro"` | Minimal transistor footprint near or just above the sub-viable cliff (`N_T ~ 10^2-10^3`) for fast unit checks and ODE prototyping |
| `"compact"` | Edge-oriented low-energy configuration targeting compact core budgets |
| `"standard"` | **Default:** Balanced width and depth representing the primary manuscript reference scale |
| `"wide"` | Increased hidden width / channel fan-out for high-capacity shallow layers |
| `"deep"` | Multi-stage depth expansion (e.g., testing depth scaling on `M2C`, `M3`, `M6`, or `M7`) |

Explicit `width` and `depth` keyword arguments override preset defaults whenever fine-grained sizing is required. Call `getModelSpec(modelName)` to inspect the exact default metadata for any registered architecture.

---

## 5. Registry and Transistor-Counting Usage

```python
from larshNeuron.models import buildModel, getModelSpec, listModels
from larshNeuron.nn import buildPeripheryAmortization, estimateTransistorCount
from larshNeuron.training import getDefault16nmCalibration

# Enumerate registered pure and hybrid models
print(listModels())                      # All 17 models (11 pure + 6 hybrid)
print(listModels(family="F1"))           # Filter by passive wiring family
print(listModels(kind="hybrid"))         # Filter pure vs. hybrid species

# Inspect specification metadata
spec = getModelSpec("M2C")
print(spec)

# Instantiate a model by short ID or canonical class alias
model = buildModel(
    "M2",
    inputDim=64,
    numClasses=10,
    complexity="standard",
    evalTier="tier1Surrogate",
)

# Override width/depth or request Tier-2 ODE evaluation mode
convModel = buildModel(
    "M2C",
    numClasses=10,
    complexity="compact",
    evalTier="tier2Ode",
)

# Estimate core transistor count and array-amortized energy
txReport = estimateTransistorCount(model)
print(txReport)

cal = getDefault16nmCalibration()
amort = buildPeripheryAmortization(cal, arrayWidths=(16, 64, 256, 1024, 4096))
print(amort)
```
