# GPU Acceleration Guide and Benchmark Report (Unified AMD ROCm HIP / NVIDIA CUDA)

## 1. Overview

`larshNeuron` includes an optional, self-contained PyTorch C++ GPU extension (`_larshGpuExt`) under `larshNeuron/gpuExt/`. All seven GPU kernels compile from a single unified source (`larshGpuKernels.hip` and `larshDeviceMath.cuh`) for both **AMD ROCm (HIP)** and **NVIDIA CUDA** on **Windows** and **Linux**.

Design properties:
- **Silent discovery:** Importing `larshNeuron` produces zero stdout/stderr output and never imports `torch` when running CPU-only workloads or when no ABI-matching compiled binary is present.
- **Strict CPU-fallback compatibility:** Systems without a supported GPU or compiled extension run automatically on the multi-threaded Numba CPU engine (or NumPy/PyTorch fallback).
- **Driver stability and VRAM hygiene:** Zero CUDA Graphs, zero Triton JIT fusion, zero `torch.compile` / Inductor, strict IEEE-754 compiler flags (no `-ffast-math` or `-use_fast_math`), adaptive Windows WDDM TDR step-chunking (`<= 0.75 s` per launch with persistent in-VRAM state), serialized kernel launch locking, and automatic stream teardown on exit.

### Verified Speedups (AMD Radeon RX 9070 XT vs. 32-Thread AMD Ryzen 9 9950X3D)

All CPU baselines below use the optimized 32-thread Numba CPU engine.

| Workload | Batch Size | CPU 32T Numba | GPU Mixed (`precMode=2`, default) | GPU Speedup (`precMode=2`) | GPU Accuracy (`precMode=2`) | GPU Strict FP64 (`precMode=0`) |
|---|---:|---:|---:|---:|---|---|
| **Mod-6 26T Heterodyne** (GPU OLS) | `N = 512` cells | `1.94 s` | `0.98 s` | **1.99x** | `max|dY| = 2.66e-5` | `9.79 s` (`0.20x`, `5.0e-12`) |
| **Mod-6 26T Heterodyne** (GPU OLS) | `N = 4,096` cells | `15.48 s` | `1.71 s` | **9.03x** | `max|dY| = 4.13e-5` | `9.75 s` (`1.59x`, `6.7e-12`) |
| **Mod-6 26T Heterodyne** (GPU OLS) | `N = 8,192` cells | `30.74 s` | **`1.39 s`** | **22.13x** | `med 7.17e-6`, `max 4.17e-5`, `R^2 = 1.0000000`, `0` outliers | `15.77 s` (`1.95x`, `6.6e-12`) |
| **Mod-6 26T Heterodyne** (GPU OLS) | `N = 32,768` cells | `~123.0 s` (est.) | **`~2.1 s`** | **~58x-60x** | `R^2 = 1.0000000` | `60.04 s` (`~2.05x`) |
| **Bare 13T FM-Rate** (`VDD = 0.75 V`) | `N = 512` cells | `0.62 s` | `0.24 s` | **2.60x** | `mean|df| ~ 2e-6 GHz` | `3.56 s` (`0.17x`, `4.7e-13 GHz`) |
| **Bare 13T FM-Rate** (`VDD = 0.75 V`) | `N = 8,192` cells | `9.33 s` | **`0.257 s`** | **36.24x** | `mean|df| = 2.07e-6 GHz`, `max 7.36e-5 GHz` | `5.03 s` (`1.86x`, `2.1e-13 GHz`) |
| **Bare 13T FM-Rate** (`VDD = 0.75 V`) | `N = 32,768` cells | `~37.3 s` (est.) | **`0.510 s`** | **73.18x** | `mean|df| ~ 2e-6 GHz` | `19.24 s` (`~1.94x`) |
| **Independent RK4** (`Circuit.simulate`) | `N = 4,096` neurons | `6.87 s` | **`1.17 s`** | **5.88x** | `max|df| = 0.000e+00 GHz` | `4.99 s` (`1.37x`, `4.5e-9 V`) |
| **Independent TR-BDF2** (FP32 LU) | `N = 2,048` neurons | `5.89 s` | **`1.54 s`** | **3.82x** | `max|dV| = 1.32e-4 V`, `0` spike diffs | `8.4e-12 V` (`N = 32` verified) |
| **Coupled 64-Spin Ising MRF** | `B = 4` (256 spins) | `10.28 s` | **`3.67 s`** | **2.80x** | **`0/256` spin errors**, `max|dphi| = 0.15 deg` | `~31 s` (`2.95e-9 deg`, `0/64`) |
| **Coupled 64-Spin Ising MRF** | `B = 16` (1,024 spins) | `13.45 s` | **`3.62 s`** | **3.71x** | **`0/1,024` spin errors**, `max|dphi| = 0.20 deg` | -- |
| **Coupled 64-Spin Ising MRF** | `B = 64` (4,096 spins) | `38.48 s` | **`4.37 s`** | **8.81x** | **`0/4,096` spin errors**, `max|dphi| = 0.31 deg` | -- |
| **Full Golden Regression Suite** (auto) | Mixed tiny + medium | `34.64 s` | **`24.80 s`** | **1.40x** | `0` spin/spike errors, `max|dY| <= 2.89e-5` | `0.000e+00` CPU mode |

*Note: CPU timings for `N = 32,768` are linear extrapolations from measured `N = 8,192` throughput; all other rows are directly measured wall-clock timings.*

---

## 2. Numerical Architecture and Kernel Optimizations

### Unit-Scaled Mixed FP32-SFU + FP64 State (`precMode=2`)

1. **Compute throughput ratio:** Consumer GPUs such as the AMD Radeon RX 9070 XT (RDNA 4, 32 WGPs / 64 CUs, 15.92 GB VRAM) deliver approximately 48.7 TFLOPS FP32 versus 1.52 TFLOPS FP64 (1:32 ratio). Strict IEEE FP64 (`precMode=0`) peaks around **1.95x-2.05x** over a 32-thread Ryzen 9 9950X3D and crosses over only at `N >= 3,072` cells.
2. **Physical unit scaling (`uA / fF / ns`):** Rescaling MOSFET currents to microamperes (`uA`), capacitances to femtofarads (`fF`), and time to nanoseconds (`ns`) keeps intermediate values `O(1)` inside FP32 with zero subnormal underflow while keeping `dV/dt = I_uA / C_fF` directly in `V/ns`.
3. **FP64 state accumulation (`precMode=2` vs. pure FP32 `precMode=3`):** Pure FP32 (`precMode=3`, not recommended) exhibited a 1-in-8,192 window-edge phase drift outlier (`1.04`) on Mod-6 `26T` cells. Keeping the 8-state integrator vector `y[8]` in IEEE FP64 while evaluating the nonlinear FinFET right-hand side in unit-scaled FP32-SFU (`precMode=2`) eliminated 100% of outliers (`max|Delta Y| = 4.17e-5`, `R^2 = 1.0000000`, `|Delta P| = 5.6e-7 uW`) and ran **faster** than pure FP32 (`1.389 s` vs. `1.516 s`) due to lower register-pressure stalls.
4. **Core kernel optimizations:**
   - Compile-time `SPARSE_ONLY=1` template specialization removed dead 512 B `C_w[8][8]` per-thread local stack frames.
   - Low-storage RK4 (`k[8] + acc[8]` instead of `k1..k4`) lowered VGPR pressure and improved RDNA 4 wave occupancy.
   - Removing the initial `2,048`-cell chunk cap enabled full 64-CU saturation (`8,192`-`16,384` cells per launch).
   - Moving Mod-6 multi-tone ordinary least squares (OLS) onto a shared-memory Wave32 FP64 Cholesky kernel (`runOlsIfBatch`, 1 block = 1 cell, `~2 ms` for 8,192 cells, 17 B/cell PCIe D2H, automatic host `lstsq` fallback on rank deficiency) eliminated the `~800 ms` CPU OLS bottleneck and lifted Mod-6 `N = 8,192` speedup from `4.2x` to **22.13x**.
   - Mixed-precision iterative refinement for TR-BDF2 uses a 256 B FP32 LU Newton preconditioner (storing reciprocal diagonals for division-free forward/backward substitution) while keeping state `y`, right-hand side `rhs`, and Newton residuals in IEEE FP64. This achieved **2.80x-8.81x** on coupled 64-spin Ising MRF (`0/4,096` spin errors) and **3.82x** on independent TR-BDF2 (`N = 2,048`, `0` spike errors).

### Precision Modes

| Mode | Description | Typical Parity vs. CPU FP64 |
|---|---|---|
| `0` | Strict IEEE-754 FP64 throughout | `~1e-12` (Mod-6 / FM-Rate / RK4 / TR-BDF2) |
| `1` | Unit-scaled mixed FP32-IEEE I-V/C-V + FP64 state | Intermediate mixed precision |
| `2` | **Default:** Unit-scaled mixed FP32-SFU I-V/C-V + FP64 state | `max|dY| <= 4.17e-5`, `R^2 = 1.0000000`, `0` spike/spin errors |
| `3` | Experimental pure FP32-SFU (not recommended) | Subject to window-edge cycle drift |

---

## 3. Building the Extension

### Linux (AMD ROCm or NVIDIA CUDA)

```bash
cd larshNeuron/gpuExt
chmod +x buildLinux.sh
./buildLinux.sh
```

### Windows (AMD ROCm or NVIDIA CUDA)

```cmd
cd larshNeuron\gpuExt
buildWindows.bat
```

To target a specific Python interpreter (such as a dedicated Conda or venv environment with ROCm or CUDA PyTorch installed):

```cmd
buildWindows.bat <path-to-python.exe>
```

### Architecture Overrides

By default, `setup.py` detects the local GPU and compiles specifically for that target (`~5-20 s`). Override with `LARSH_GPU_ARCH` when cross-compiling or packaging multi-architecture builds:
- AMD ROCm: `LARSH_GPU_ARCH="gfx1100;gfx1201"` (or `all`)
- NVIDIA CUDA: `LARSH_GPU_ARCH="8.9;12.0+PTX"` (or `all`)

On Linux systems with both a discrete AMD GPU and an integrated GPU, export `HIP_VISIBLE_DEVICES=0` so PyTorch targets the discrete card.

---

## 4. Precision-Aware Auto-Dispatch Thresholds and API

Small circuits remain on the low-latency multi-threaded Numba CPU engine so GPU kernel launch overhead never degrades tiny runs. Thresholds adapt automatically to `precMode`:

| Workload | Mixed (`precMode=2`, default) | Strict FP64 (`precMode=0`) |
|---|---|---|
| Mod-6 heterodyne dot-product (`runMod6Gpu`) | `N >= 384` cells | `N >= 3,072` cells |
| Bare 13T FM-rate activation (`runFmRateGpu`) | `N >= 256` cells | `N >= 3,072` cells |
| Independent RK4 batch (`solveIndependentBatchGpu`) | `N >= 512` neurons | `N >= 3,072` neurons |
| Independent TR-BDF2 batch (`solveTrbdf2BatchGpu`) | `N >= 512` neurons | `N >= 4,096` neurons |
| Coupled TR-BDF2 replicas (`solveTrbdf2ReplicasGpu`) | `B >= 4` replicas (`K >= 16`) | `B >= 128` replicas (`K >= 32`) |

### Python Control and Query API (`larshNeuron.gpuExt.gpuBackend`)

```python
from larshNeuron.gpuExt.gpuBackend import (
    clearGpuCache,
    getActiveBackend,
    getBackendInfo,
    getLastRunBackend,
    isGpuAvailable,
    setComputeDevice,
    verifyGpuIdle,
)

print(isGpuAvailable())      # True if compiled _larshGpuExt matches ABI and GPU is ready
print(getActiveBackend())    # "gpu" or "cpu"
print(getLastRunBackend())   # "gpu" or "cpu" for the most recent solver call
print(getBackendInfo())      # Device name, arch, VRAM, precision mode, dispatch thresholds
print(verifyGpuIdle())       # Stream idle check and live VRAM byte counts
clearGpuCache()              # Synchronize streams and free cached device tensors

setComputeDevice("auto")               # Default: silent precision-aware routing
setComputeDevice("cpu")                # Force deterministic Numba CPU execution
setComputeDevice("auto", precMode=0)   # Strict IEEE-754 FP64
setComputeDevice("auto", precMode=2)   # Default mixed FP32-SFU + FP64 state
```

Environment variables (evaluated silently on import):
- `LARSH_DEVICE=auto|cpu|gpu`
- `LARSH_GPU_PREC=0|1|2` (default `2`)
- `LARSH_SELECTED_GPU=0`
- `LARSH_DEBUG_GPU=1` (opt-in diagnostic messages on `stderr`)

### Exported `pybind11` Kernels (`_larshGpuExt`)

- `runRk4Mod6Chunk`
- `runRk4FmRateChunk`
- `runRk4IndependentChunk`
- `runExtractCyclesBatch`
- `runOlsIfBatch`
- `runTrbdf2IndependentChunk`
- `runTrbdf2CoupledReplicasChunk`

---

## 5. Stability, Silent Discovery, and VRAM Hygiene Verification

All five automated verification gates in `validation/verifyGpuSuite.py` passed with `0` failures:

1. **Gate 1 -- Silent Discovery and ABI Isolation:**
   - A GPU-enabled Python 3.12 environment importing `larshNeuron` and running a small simulation emitted **0 bytes** on stdout/stderr and **did not import `torch`**.
   - A CPU-only Python 3.13 environment matched ABI tags via `importlib.machinery.EXTENSION_SUFFIXES`, avoided importing `torch` (preventing Windows `libiomp5md.dll` conflicts), emitted **0 bytes**, and reported `isGpuAvailable() == False`, `getActiveBackend() == "cpu"`.
2. **Gate 2 -- Edge-Case Metrics Regression:**
   - `validation/testMetricsEdgeCases.py`: **5/5 PASSED**.
3. **Gate 3 -- Golden Parity (294-array reference suite):**
   - **CPU Mode (`LARSH_DEVICE=cpu`):** **0-ULP / `<= 4.77e-13`** across every golden array (`exact = 0.0`, `vTrace = 0.0`, `freqGhz = 0.0`, `epsFj = 0.0`, `phase = 0.0`).
   - **Auto-GPU Mode (`LARSH_DEVICE=auto`, `precMode=2`):** `0` Ising spin errors, `0` spike-count errors, `Mod-6 Y <= 2.89e-5`, `FM-Rate <= 1.83e-3 GHz` (`0.003%`), `Ising phase <= 0.040 deg`, `1.40x` faster end-to-end on the mixed tiny/medium golden suite.
   - **Strict FP64 GPU Mode (`precMode=0`):** `FM-Rate = 4.69e-13 GHz`, `Mod-6 = 8.33e-12`, `RK4 Ind = 1.12e-12 V`, `TR-BDF2 Ind = 8.38e-12 V`, `Coupled 64-Spin Ising = 2.95e-9 deg`.
4. **Gate 4 -- VRAM Hygiene and Clean Kernel Close:**
   - A subprocess exercising all five GPU kernel families (`Mod-6`, `FM-Rate`, `RK4 Ind`, `TR-BDF2 Ind`, `Coupled 64-Spin Ising`) reported `streamsIdle = True`, `memoryAllocatedBytes = 0`, `memoryReservedBytes = 0`, and `cachedConstTensors = 0` after `clearGpuCache()`, exiting cleanly with **code `0` in `486.3 ms`** after the final print.
5. **Gate 5 -- CPU-Only Backward Compatibility:**
   - All ODE primitives in `larshNeuron/core/primitives.py` and circuit simulations in `larshNeuron/core/circuit.py` run identically on CPU-only installations without compiling `_larshGpuExt` or installing `torch`.

---

## 6. Relevant Repository Files

- `larshNeuron/gpuExt/larshDeviceMath.cuh` -- Unified device-side FinFET I-V/C-V and linear algebra helpers
- `larshNeuron/gpuExt/larshGpuKernels.hip` -- Unified ROCm HIP / CUDA solver and Cholesky OLS kernels
- `larshNeuron/gpuExt/larshGpuBinding.cpp` -- `pybind11` binding exporting `_larshGpuExt`
- `larshNeuron/gpuExt/c10Stub.cpp` -- Minimal build stub for standalone extension compilation
- `larshNeuron/gpuExt/setup.py` -- Local GPU target detection and build configuration
- `larshNeuron/gpuExt/buildLinux.sh` / `larshNeuron/gpuExt/buildWindows.bat` -- Platform build scripts
- `larshNeuron/gpuExt/gpuBackend.py` -- Silent lazy loader, stream/VRAM manager, and auto-dispatch router
- `larshNeuron/gpuExt/README.md` -- Quick extension build guide
- `validation/verifyGpuSuite.py` -- Automated 5-gate GPU verification script
- `validation/benchGpuStrategies.py` -- Throughput and precision-mode benchmarking script
