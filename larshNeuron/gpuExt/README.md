# Unified HIP / CUDA GPU Extension (`larshNeuron.gpuExt`)

This directory contains an optional, self-contained PyTorch C++ GPU extension (`_larshGpuExt`) that compiles from a single unified source (`larshGpuKernels.hip` + `larshDeviceMath.cuh`) for both **AMD ROCm (HIP)** and **NVIDIA CUDA** on **Windows** and **Linux**.

## Building

### Windows (AMD ROCm or NVIDIA CUDA)
```cmd
cd larshNeuron\gpuExt
buildWindows.bat
```
Optional Python interpreter override (for example, a dedicated Conda ROCm/CUDA environment):
```cmd
buildWindows.bat <PATH_TO_CONDA_OR_VENV>\python.exe
```

### Linux (AMD ROCm or NVIDIA CUDA)
```bash
cd larshNeuron/gpuExt
chmod +x buildLinux.sh
./buildLinux.sh
```
Optional Python interpreter override:
```bash
./buildLinux.sh <PATH_TO_VENV_OR_CONDA>/bin/python
```

### Target Architecture Overrides
By default, `setup.py` detects the local GPU and compiles specifically for that architecture (~5-20 s). To build for custom or multiple architectures:
- ROCm: `set LARSH_GPU_ARCH=gfx1100;gfx1201` (or `LARSH_GPU_ARCH=all`)
- CUDA: `export LARSH_GPU_ARCH="8.9;12.0+PTX"` (or `LARSH_GPU_ARCH=all`)

## Silent Discovery, Precision Modes, and Query API

`larshNeuron` silently checks for an ABI-matching compiled `_larshGpuExt` binary on first eligible GPU dispatch and produces **zero console output or warnings**. If no matching binary exists for the active Python interpreter (or no compatible GPU is present), execution stays on the multi-threaded Numba CPU engine without importing `torch`.

Scripts can explicitly query or control the active backend and VRAM state:

```python
from larshNeuron import gpuExt

print(gpuExt.isGpuAvailable())       # True / False
print(gpuExt.getActiveBackend())     # "gpu" or "cpu"
print(gpuExt.getLastRunBackend())    # "gpu" or "cpu"
print(gpuExt.getBackendInfo())       # GPU name, arch, VRAM, precision mode, thresholds
print(gpuExt.verifyGpuIdle())        # Confirm streams idle and inspect live VRAM bytes
gpuExt.clearGpuCache()               # Synchronize streams and release cached VRAM

# Explicit routing and precision control:
gpuExt.setComputeDevice("auto")               # Default: silent precision-aware CPU/GPU routing
gpuExt.setComputeDevice("cpu")                # Force 0-ULP Numba CPU execution
gpuExt.setComputeDevice("auto", precMode=0)   # Strict IEEE-754 FP64 (~1e-12 parity)
gpuExt.setComputeDevice("auto", precMode=2)   # Default: unit-scaled (uA/fF/ns) FP32-SFU I-V/C-V + FP64 state
```

Environment variable overrides (applied silently on import):
- `LARSH_DEVICE=auto|cpu|gpu`
- `LARSH_GPU_PREC=0|1|2` (default `2`)
- `LARSH_SELECTED_GPU=0`
- `LARSH_DEBUG_GPU=1` (opt-in stderr diagnostic tracing only)

## Precision-Aware Auto-Dispatch Thresholds

Auto-dispatch thresholds adapt to the active precision mode so small workloads avoid GPU launch overhead:

| Workload | Mixed (`precMode=2`, default) | Strict FP64 (`precMode=0`) |
|---|---|---|
| Mod-6 Heterodyne Dot-Product (`gpuOls`) | `N >= 384` cells | `N >= 3072` cells |
| Bare 13T FM-Rate Activation | `N >= 256` cells | `N >= 3072` cells |
| Independent RK4 Batch (`Circuit.simulate`) | `N >= 512` neurons | `N >= 3072` neurons |
| Independent TR-BDF2 Batch (`Circuit.simulate`) | `N >= 512` neurons | `N >= 4096` neurons |
| Coupled TR-BDF2 Replicas (`simulateEnsemble`) | `B >= 4` replicas (`K >= 16`) | `B >= 128` replicas (`K >= 32`) |

## GPU Stability and VRAM Hygiene Guardrails

- Zero CUDA Graphs, zero Triton JIT fusion, zero `torch.compile` / Inductor.
- Strict IEEE-754 compiler flags (no `-ffast-math` or `-use_fast_math`).
- Adaptive Windows WDDM TDR step-chunking (`<= 0.75 s` per launch with persistent in-VRAM state) to prevent 2.0 s Windows driver timeouts.
- Serialized kernel launch mutex (`_gpuKernelLaunchLock`), pooled compute and copy streams with hardware event fences, pinned async H2D/D2H, double-buffered ping-pong DMA overlap, and dynamic free-VRAM budget slicing (`vramFraction=0.80`; never calls `set_per_process_memory_fraction` on AMD ROCm).
- Automatic post-run temporary cleanup, `_trimReservedVram`, explicit `clearGpuCache()`, and `atexit` full stream synchronization and teardown so processes exit without dangling allocations or active kernels.
