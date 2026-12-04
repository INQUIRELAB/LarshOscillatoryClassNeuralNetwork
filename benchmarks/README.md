# Larsh Neuron Benchmarks

Reproducible dataset loaders, CLI runners, and bundled baseline JSON summaries for the 13T+1C 16 nm FinFET Larsh Neuron platform (`8-node` continuous physical ODE model).

## Datasets and Zero-Leakage Splits

Raw datasets are not committed to the repository. Loaders in `benchmarks/datasets.py` download them on demand into `benchmarks/data/` (gitignored):

- **MNIST & Fashion-MNIST** (`loadVisionDataset`): The official 60,000-sample training split is partitioned via deterministic stratified sampling (`seed=42`) into **55,000 training** and **5,000 validation** samples. All feature normalization statistics (orthonormal 2D-DCT-128 mean/std and 2D-FFT-64 complex RMS) are fit strictly on the 55,000 training subset. The official **10,000-sample test split** is left untouched until final evaluation; a deterministic stratified `odeTestIdx` subset (default `N=500`, 50/class) supports Tier-2 continuous 8-node ODE verification.
- **UCI 8x8 Handwritten Digits** (`loadVisionDataset("uciDigits")`): Loaded from `scikit-learn` (`load_digits`, 1,797 samples) with a stratified train/validation/test split.
- **Spoken Vowel Formants** (`loadSpokenVowels`): Attempts Hillenbrand et al. (1995) `vowdata.dat` first and falls back to the speaker-disjoint 7-vowel subset of UCI / Deterding (1989) via OpenML v2 (`409` train / `221` test), with an internal stratified validation split carved strictly from the training speakers.
- **Equal-RMS Pulse Morphologies** (`generateEqualRmsPulses`): Four zero-FFT asymmetric waveforms (`saw_fall`, `saw_rise`, `square50`, `spike15`) normalized to identical AC RMS amplitude.
- **Spatial Angle-of-Arrival (AoA)** (`generateAoaWaveforms`): Planar-wavefront differential delays spanning `[-6.0 ps, +6.0 ps]` over `[-60 deg, +60 deg]` with configurable timing jitter.
- **2D Diagnostic Manifolds** (`load2dManifolds`): Standardized Two Moons and Concentric Circles splits.

## CLI Drivers

Run from the repository root with `larshNeuron` installed (for example `pip install -e .`):

### 1. Tier-1 Calibrated Surrogate Vision Benchmark
```bash
python -m benchmarks.runVisionBenchmark --model M2 --dataset fashionMnist --complexity standard --epochs 120 --seed 42
python -m benchmarks.runVisionBenchmark --model all --dataset mnist --complexity compact --epochs 100
```
Supported `--model` options: `M1`, `M2`, `M2C`, `M3`, `M4`, `M5`, `M6`, `M7`, `M8`, `M9`, `H2`, `LarshOmni`, or `all`.
Pass `--liveCal` to run live 8-node ODE calibration instead of `getDefault16nmCalibration()`.

### 2. Tier-2 Continuous 8-Node ODE Verification
```bash
python -m benchmarks.runTier2OdeEval --checkpoint benchmarks/outputs/vision/fashionMnist_M2_standard_s42.npz --model M2 --dataset fashionMnist --numSamples 100 --vdd 0.75
```

### 3. Temporal & Continuous-Time Suite (H5 ChronoSpace)
```bash
python -m benchmarks.runTemporalSuite --tasks all --seed 42
python -m benchmarks.runTemporalSuite --tasks vowels morph aoa cfc --quick
```
Covers speaker-disjoint 7-vowel classification + `0.25x` whisper `DivNorm` rescue, 4-class equal-RMS pulse morphology (zero FFT) with live `XERR` alarm trace, Family-4 52T Jeffress-STDP AoA bin scaling, and 13T VSA Kanerva + 26T Theta-Gamma CFC working memory transport.

### 4. Ising MRF Denoising and XERR OOD Anomaly AUROC
```bash
python -m benchmarks.runIsingAndOod --dataset fashionMnist --gridSizes 8 --flipProb 0.25 --numIsing 16 --numOod 200
```
Runs annealed versus static 2:1 SHIL Family-3 Ising MRF denoising (with constant-conductance corner/edge dummy shunts) and evaluates the zero-transistor `XERR` predictive-coding bank against spectral corruption and cross-dataset OOD inputs.

### 5. Split Continual Learning and Pelgrom Die Self-Healing
```bash
python -m benchmarks.runContinualAndHeal --dataset fashionMnist --hidden 32 --ewcLambda 180 --numDies 3 --mismatchScale 1.6 --healSteps 15
```
Compares naive sequential fine-tuning against 10 fF eDRAM Fisher-EWC and eDRAM Fisher-EWC + 13T VSA cosine prototypes on symmetric 2-task (`0..4` then `5..9`) Class-IL and Task-IL splits, then runs 2-stage live ODE recovery (Stage-1 single-point `V_BL` trim + Stage-2 orthogonal Walsh-Hadamard FDM-MGD) on Pelgrom-mismatched 16 nm dies.

## Bundled Finalized v1 Summaries (`benchmarks/results/`)

Precomputed, finalized v1 baseline summaries and trained weights are bundled in `benchmarks/results/` for reference and plotting without re-running long ODE sweeps:

| File | Size | Contents |
| --- | ---: | --- |
| `a0SmokeAndDatasets.json` | 7.7 KB | Dataset metadata, FP64 ceilings, and 8-node ODE smoke gates (Mod-6 D=16, DivNorm, XERR, 64-spin Ising, 26T CFC, 85 C eDRAM retention, PhaseProp, 52T Jeffress) |
| `a1PureModelsZoo.json` | 188.5 KB | Pure model zoo (M1-M10) 2D manifold boundaries and vision benchmarks |
| `a1bTuningPatch.json` | 6.9 KB | Loaded-frequency Family-3 M5 OIM-EP update and M2 high-precision check |
| `a2CreativeHybridsAndOmni.json` | 576.6 KB | Hybrid architectures (H1-H4) and unified LarshOmni stress sweeps |
| `a2cFixEwcVsa.json` | 5.0 KB | Split 5+5 eDRAM EWC continual learning and 13T VSA unbinding checkpoints |
| `a3LayeringAblationsPareto.json` | 17.1 KB | Multi-VDD Pareto frontiers (0.60/0.75/0.90 V), wiring arrangements, and incremental ablation ladder |
| `a4TemporalChronospace.json` | 64.5 KB | Spoken 7-vowel classification (`87.8%` SpecNet ODE, `70.1%` reservoir), `100.0%` equal-RMS 4-morphology, 7-bin AoA (`85.7%` TT, `2.86 deg` MAE), and CFC link |
| `a5SotaLiteratureComparison.json` | 11.2 KB | Reference literature comparison entries |
| `allLarshTrainedWeights.npz` | 158.1 KB | 105 archived float64 weight and template arrays from the v1 suite |
| `allLarshTrainedWeightsManifest.json` | 11.4 KB | Array name, shape, and dtype manifest for `allLarshTrainedWeights.npz` |

*Note:* New CLI runs write outputs under `benchmarks/outputs/` by default so the bundled baseline files in `benchmarks/results/` remain unmodified.
