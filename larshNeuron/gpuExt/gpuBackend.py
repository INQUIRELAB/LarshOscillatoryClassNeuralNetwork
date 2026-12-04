# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Silent, lazy AMD ROCm (HIP) / NVIDIA CUDA GPU backend for ``larshNeuron``.

Design guarantees:
  - Silent during import and simulation (zero prints or warnings unless a
    script explicitly calls the query API or sets LARSH_DEBUG_GPU=1).
  - Zero-cost CPU-only path: if no compiled ``_larshGpuExt`` binary exists in
    ``gpuExt/``, caches unavailable without importing ``torch``.
  - Zero CUDA Graphs, zero Triton, zero ``torch.compile`` / Inductor.
  - Adaptive Windows WDDM TDR step-chunking (<= 0.75 s per launch) with
    persistent in-VRAM state to prevent Windows 2.0 s driver timeouts.
  - Serialized kernel launch mutex (``_gpuKernelLaunchLock``), pooled compute
    and copy streams with hardware event fences, pinned async H2D/D2H,
    double-buffered ping-pong DMA overlap, and dynamic free-VRAM budget slicing.
  - Never calls ``torch.cuda.set_per_process_memory_fraction()`` on AMD ROCm.
  - Explicit temporary tensor cleanup, synchronized stream completion checks,
    ``clearGpuCache()``, and ``atexit`` teardown.
"""

from __future__ import annotations

import atexit
import gc
import importlib.machinery
import importlib.util
import os
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_extDir = os.path.dirname(os.path.abspath(__file__))
_initLock = threading.Lock()
_gpuKernelLaunchLock = threading.Lock()

_probed = False
_extMod: Any = None
_torchMod: Any = None
_gpuAvailable = False
_gpuUsed = False
_gpuRuntime: Optional[str] = None
_gpuName: Optional[str] = None
_gpuArch: Optional[str] = None
_compiledArchs: Optional[str] = None
_cuCount: int = 0
_disabledReason: Optional[str] = None
_atexitRegistered = False

_deviceMode: str = os.environ.get("LARSH_DEVICE", "auto").strip().lower()
if _deviceMode not in ("auto", "cpu", "gpu"):
    _deviceMode = "auto"

_selectedGpu: int = 0
try:
    _selectedGpu = max(0, int(os.environ.get("LARSH_selectedGpu", "0")))
except Exception:
    _selectedGpu = 0

_vramFraction: float = 0.80
# Precision modes:
#   0 = Strict IEEE-754 FP64
#   1 = Unit-Scaled Mixed FP32-IEEE I-V/C-V + FP64 state
#   2 = Unit-Scaled Mixed FP32-SFU  I-V/C-V + FP64 state (default: 22x-73x speedup, zero outliers)
#   3 = Pure Unit-Scaled FP32-SFU (experimental; not recommended due to edge-cycle drift)
_defaultPrecMode: int = 2
try:
    _defaultPrecMode = int(os.environ.get("LARSH_GPU_PREC", "2"))
    if _defaultPrecMode not in (0, 1, 2, 3):
        _defaultPrecMode = 2
except Exception:
    _defaultPrecMode = 2

_lastRunBackend: str = "cpu"
_dllHandles: List[Any] = []

# Empirically calibrated desktop GPU vs multi-threaded CPU crossover thresholds
defaultThresholdsMixed: Dict[str, int] = {
    "rk4IndependentMinN": 512,
    "trbdf2IndependentMinN": 512,
    "trbdf2CoupledMinB": 4,
    "trbdf2CoupledMinK": 16,
    "mod6MinCells": 384,
    "fmRateMinCells": 256,
}

defaultThresholdsFp64: Dict[str, int] = {
    "rk4IndependentMinN": 3072,
    "trbdf2IndependentMinN": 4096,
    "trbdf2CoupledMinB": 128,
    "trbdf2CoupledMinK": 32,
    "mod6MinCells": 3072,
    "fmRateMinCells": 3072,
}

defaultThresholds: Dict[str, int] = defaultThresholdsMixed

_workloadKeyAliases: Dict[str, str] = {
    "rk4_independent_min_n": "rk4IndependentMinN",
    "trbdf2_independent_min_n": "trbdf2IndependentMinN",
    "trbdf2_coupled_min_b": "trbdf2CoupledMinB",
    "trbdf2_coupled_min_k": "trbdf2CoupledMinK",
    "mod6_min_cells": "mod6MinCells",
    "fm_rate_min_cells": "fmRateMinCells",
}

_streamBundles: Dict[int, Dict[str, Any]] = {}
_devConstCache: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()
_devConstCacheMax = 24
_tdrRateCache: Dict[Tuple[Any, ...], float] = {}


def _debugLog(msg: str) -> None:
    if os.environ.get("LARSH_DEBUG_GPU", "") == "1":
        sys.stderr.write(f"[LarshGPU] {msg}\n")


def _findCompiledBinary() -> Optional[str]:
    """Return the compiled _larshGpuExt binary matching the current Python ABI, or None."""
    if not os.path.isdir(_extDir):
        return None
    for suf in importlib.machinery.EXTENSION_SUFFIXES:
        cand = os.path.join(_extDir, f"_larshGpuExt{suf}")
        if os.path.isfile(cand):
            return cand
    return None


def _parseArchMetadata() -> Tuple[Optional[str], Optional[str]]:
    meta_p = os.path.join(_extDir, ".larsh_gpu_arch")
    if not os.path.isfile(meta_p):
        return None, None
    rt = None
    archs = None
    try:
        with open(meta_p, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("runtime="):
                    rt = s.split("=", 1)[1].strip().lower()
                elif s.startswith("archs="):
                    archs = s.split("=", 1)[1].strip()
    except Exception:
        pass
    return rt, archs


def _archMatches(runtime: str, activeArch: str, compiledArchs: Optional[str]) -> bool:
    if not compiledArchs or not activeArch:
        return True
    tokens = [t.strip().lower() for t in compiledArchs.replace(",", ";").split(";") if t.strip()]
    if not tokens:
        return True
    act = activeArch.strip().lower()
    if runtime == "rocm":
        actBase = act.split(":")[0]
        return any(t.split(":")[0] == actBase for t in tokens)
    try:
        actMaj, actMin = [int(x) for x in act.split(".")[:2]]
        actVer = (actMaj, actMin)
    except Exception:
        return True
    for tok in tokens:
        hasPtx = tok.endswith("+ptx")
        clean = tok.replace("+ptx", "")
        try:
            tmaj, tmin = [int(x) for x in clean.split(".")[:2]]
            tver = (tmaj, tmin)
        except Exception:
            continue
        if tver == actVer or (hasPtx and tver <= actVer):
            return True
    return False


def _registerWindowsDllDirs(torchMod: Any, runtime: str) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    dirs: List[str] = []
    try:
        torchLib = os.path.join(os.path.dirname(os.path.abspath(torchMod.__file__)), "lib")
        if os.path.isdir(torchLib):
            dirs.append(torchLib)
    except Exception:
        pass
    if runtime == "rocm":
        for ev in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            p = os.environ.get(ev)
            if p and os.path.isdir(os.path.join(p, "bin")):
                dirs.append(os.path.join(p, "bin"))
        for root in (r"C:\PROGRA~1\AMD\ROCm", r"C:\Program Files\AMD\ROCm"):
            if os.path.isdir(root):
                for sd in sorted(os.listdir(root), reverse=True):
                    bdir = os.path.join(root, sd, "bin")
                    if os.path.isdir(bdir):
                        dirs.append(bdir)
                        break
    else:
        for ev in ("CUDA_HOME", "CUDA_PATH"):
            p = os.environ.get(ev)
            if p and os.path.isdir(os.path.join(p, "bin")):
                dirs.append(os.path.join(p, "bin"))
    seen = set()
    for d in dirs:
        nd = os.path.normcase(os.path.abspath(d))
        if nd in seen:
            continue
        seen.add(nd)
        try:
            _dllHandles.append(os.add_dll_directory(d))
        except Exception:
            pass


def clearGpuCache(fullTeardown: bool = False) -> None:
    """
    Synchronize all active GPU streams, release all cached device tensors, and
    return unused blocks to the OS/driver via empty_cache() so nothing sticks in VRAM.
    """
    global _gpuUsed
    torch = _torchMod
    if torch is None or not _gpuAvailable:
        return
    try:
        with _gpuKernelLaunchLock:
            for bundle in list(_streamBundles.values()):
                try:
                    bundle["computeStream"].synchronize()
                except Exception:
                    pass
                try:
                    bundle["copyStream"].synchronize()
                except Exception:
                    pass
            if _gpuUsed:
                try:
                    torch.cuda.synchronize(_selectedGpu)
                except Exception:
                    pass
            _devConstCache.clear()
            if fullTeardown:
                _streamBundles.clear()
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
    except Exception:
        pass


def verifyGpuIdle() -> Dict[str, Any]:
    """
    Diagnostic helper confirming all GPU streams have completed and reporting
    live VRAM allocation and reservation bytes.
    """
    if not _probed or not _gpuAvailable or _torchMod is None:
        return {
            "gpuInitialized": False,
            "streamsIdle": True,
            "memoryAllocatedBytes": 0,
            "memoryReservedBytes": 0,
            "cachedConstTensors": 0,
        }
    torch = _torchMod
    streamsIdle = True
    for bundle in _streamBundles.values():
        try:
            if not bundle["computeStream"].query():
                streamsIdle = False
            if not bundle["copyStream"].query():
                streamsIdle = False
        except Exception:
            streamsIdle = False
    return {
        "gpuInitialized": bool(_gpuUsed),
        "streamsIdle": streamsIdle,
        "memoryAllocatedBytes": int(torch.cuda.memory_allocated(_selectedGpu)),
        "memoryReservedBytes": int(torch.cuda.memory_reserved(_selectedGpu)),
        "cachedConstTensors": len(_devConstCache),
    }


def _atexitSync() -> None:
    if _gpuUsed and _torchMod is not None:
        clearGpuCache(fullTeardown=True)


def _probeGpuOnce() -> bool:
    global _probed, _extMod, _torchMod, _gpuAvailable, _gpuRuntime
    global _gpuName, _gpuArch, _compiledArchs, _cuCount, _disabledReason
    global _atexitRegistered, _selectedGpu

    if _probed:
        return _gpuAvailable

    with _initLock:
        if _probed:
            return _gpuAvailable
        _probed = True

        bin_path = _findCompiledBinary()
        if bin_path is None:
            _disabledReason = "extension_not_built"
            return False

        try:
            import torch
        except Exception as exc:
            _disabledReason = f"torch_import_failed:{type(exc).__name__}"
            return False

        _torchMod = torch

        try:
            if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
                _disabledReason = "no_gpu_device"
                return False
        except Exception as exc:
            _disabledReason = f"cuda_probe_failed:{type(exc).__name__}"
            return False

        is_rocm = bool(getattr(torch.version, "hip", None))
        runtime = "rocm" if is_rocm else "cuda"
        _gpuRuntime = runtime

        dev_count = torch.cuda.device_count()
        if _selectedGpu >= dev_count:
            _selectedGpu = 0

        try:
            props = torch.cuda.get_device_properties(_selectedGpu)
            _gpuName = str(getattr(props, "name", f"GPU:{_selectedGpu}"))
            _cuCount = int(getattr(props, "multi_processor_count", 0))
            if is_rocm:
                gcn = str(getattr(props, "gcnArchName", "") or "")
                _gpuArch = gcn.split(":")[0].strip().lower() or None
            else:
                maj, min_v = torch.cuda.get_device_capability(_selectedGpu)
                _gpuArch = f"{maj}.{min_v}"
        except Exception as exc:
            _disabledReason = f"device_props_failed:{type(exc).__name__}"
            return False

        meta_rt, meta_archs = _parseArchMetadata()
        _compiledArchs = meta_archs
        if meta_rt is not None and meta_rt != runtime:
            _disabledReason = f"runtime_mismatch:built={meta_rt},active={runtime}"
            return False
        if _gpuArch and not _archMatches(runtime, _gpuArch, meta_archs):
            _disabledReason = f"arch_mismatch:active={_gpuArch},built={meta_archs}"
            return False

        try:
            dev = torch.device(f"cuda:{_selectedGpu}")
            probe_t = torch.zeros(1, dtype=torch.float64, device=dev)
            del probe_t
            torch.cuda.empty_cache()
        except Exception as exc:
            _disabledReason = f"dry_run_alloc_failed:{type(exc).__name__}"
            return False

        _registerWindowsDllDirs(torch, runtime)

        try:
            spec = importlib.util.spec_from_file_location("_larshGpuExt", bin_path)
            if spec is None or spec.loader is None:
                _disabledReason = "extension_spec_failed"
                return False
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _extMod = mod
        except Exception as exc:
            _disabledReason = f"extension_load_failed:{type(exc).__name__}:{exc}"
            return False

        if not _atexitRegistered:
            atexit.register(_atexitSync)
            _atexitRegistered = True

        _gpuAvailable = True
        _disabledReason = None
        _debugLog(
            f"Loaded _larshGpuExt ({runtime}) on {_gpuName} "
            f"(arch={_gpuArch}, WGPs/SMs={_cuCount})."
        )
        return True


# Public query and control API (silent unless explicitly called)

def isGpuAvailable() -> bool:
    return bool(_probeGpuOnce())


def getActiveBackend() -> str:
    if _deviceMode == "cpu":
        return "cpu"
    return "gpu" if _probeGpuOnce() else "cpu"


def getLastRunBackend() -> str:
    return _lastRunBackend


def recordBackendUsed(name: str) -> None:
    global _lastRunBackend
    _lastRunBackend = "gpu" if name == "gpu" else "cpu"


def setComputeDevice(
    mode: str = "auto",
    deviceIdx: Optional[int] = None,
    vramFraction: Optional[float] = None,
    precMode: Optional[int] = None,
) -> None:
    """
    Configure ``larshNeuron`` compute routing.

    Parameters
    ----------
    mode : {"auto", "cpu", "gpu"}
    deviceIdx : int, optional
    vramFraction : float, optional (default 0.80)
    precMode : {0, 1, 2, 3}, optional
        0 = Strict IEEE-754 FP64
        1 = Unit-scaled mixed FP32-IEEE I-V/C-V + FP64 state
        2 = Unit-scaled mixed FP32-SFU  I-V/C-V + FP64 state
        3 = Pure unit-scaled FP32-SFU (zero FP64 ops inside RK4 loop)
    """
    global _deviceMode, _selectedGpu, _vramFraction, _defaultPrecMode, _probed
    m = str(mode).strip().lower()
    if m not in ("auto", "cpu", "gpu"):
        raise ValueError(f"Unknown compute mode {mode!r}; expected 'auto', 'cpu', or 'gpu'.")
    _deviceMode = m
    if deviceIdx is not None:
        idx = int(deviceIdx)
        if idx < 0:
            raise ValueError("deviceIdx must be >= 0")
        if idx != _selectedGpu:
            clearGpuCache(fullTeardown=True)
            _selectedGpu = idx
            _probed = False
    if vramFraction is not None:
        vf = float(vramFraction)
        if not (0.1 <= vf <= 0.95):
            raise ValueError("vramFraction must lie in [0.10, 0.95].")
        _vramFraction = vf
    if precMode is not None:
        pm = int(precMode)
        if pm not in (0, 1, 2, 3):
            raise ValueError("precMode must be 0, 1, 2, or 3.")
        _defaultPrecMode = pm


def _activeThresholds(precMode: Optional[int] = None) -> Dict[str, int]:
    pm = _defaultPrecMode if precMode is None else int(precMode)
    return defaultThresholdsFp64 if pm == 0 else defaultThresholdsMixed


def getBackendInfo() -> Dict[str, Any]:
    avail = _probeGpuOnce()
    vramFreeGb: Optional[float] = None
    vramTotalGb: Optional[float] = None
    if avail and _torchMod is not None:
        try:
            freeB, totalB = _torchMod.cuda.mem_get_info(_selectedGpu)
            vramFreeGb = round(freeB / (1024.0 ** 3), 3)
            vramTotalGb = round(totalB / (1024.0 ** 3), 3)
        except Exception:
            pass
    return {
        "deviceMode": _deviceMode,
        "activeBackend": "gpu" if (_deviceMode != "cpu" and avail) else "cpu",
        "lastRunBackend": _lastRunBackend,
        "gpuAvailable": avail,
        "gpuRuntime": _gpuRuntime,
        "gpuIndex": _selectedGpu if avail else None,
        "gpuName": _gpuName,
        "gpuArch": _gpuArch,
        "compiledArchs": _compiledArchs,
        "cuCount": _cuCount,
        "vramFreeGb": vramFreeGb,
        "vramTotalGb": vramTotalGb,
        "vramFraction": _vramFraction,
        "precMode": _defaultPrecMode,
        "disabledReason": _disabledReason,
        "thresholds": dict(_activeThresholds()),
    }


def shouldUseGpu(
    workload: str,
    nItems: int,
    *,
    kNeurons: Optional[int] = None,
    precMode: Optional[int] = None,
) -> bool:
    if _deviceMode == "cpu":
        return False
    if not _probeGpuOnce():
        return False
    if _deviceMode == "gpu":
        return int(nItems) > 0
    canonKey = _workloadKeyAliases.get(workload, workload)
    th = _activeThresholds(precMode)
    if canonKey == "trbdf2CoupledMinB" and kNeurons is not None:
        if int(kNeurons) < int(th.get("trbdf2CoupledMinK", 16)):
            return False
    minN = th.get(canonKey, 512)
    return int(nItems) >= int(minN)


# Internal GPU pipeline helpers

def _getStreamBundle(devIdx: int) -> Dict[str, Any]:
    bundle = _streamBundles.get(devIdx)
    if bundle is not None:
        return bundle
    torch = _torchMod
    dev = torch.device(f"cuda:{devIdx}")
    bundle = {
        "device": dev,
        "computeStream": torch.cuda.Stream(device=dev),
        "copyStream": torch.cuda.Stream(device=dev),
        "chunkEvent": torch.cuda.Event(),
        "copyDone": [torch.cuda.Event(), torch.cuda.Event()],
    }
    _streamBundles[devIdx] = bundle
    return bundle


def _toDeviceAsync(arr: np.ndarray, dev: Any, stream: Any) -> Any:
    torch = _torchMod
    cArr = np.ascontiguousarray(arr)
    tCpu = torch.from_numpy(cArr)
    if tCpu.numel() >= 1024:
        try:
            tCpu = tCpu.pin_memory()
        except Exception:
            pass
    with torch.cuda.stream(stream):
        return tCpu.to(dev, non_blocking=True)


def _getCachedConstTensor(key: Tuple[Any, ...], arr: np.ndarray, dev: Any, stream: Any, dtype: Any = np.float64) -> Any:
    cached = _devConstCache.get(key)
    if cached is not None:
        _devConstCache.move_to_end(key)
        return cached
    tDev = _toDeviceAsync(np.ascontiguousarray(arr, dtype=dtype), dev, stream)
    _devConstCache[key] = tDev
    while len(_devConstCache) > _devConstCacheMax:
        _devConstCache.popitem(last=False)
    return tDev


def _computeVramChunkCells(
    totalCells: int,
    bytesPerCell: int,
    fixedBytes: int,
    devIdx: int,
    vramFraction: float,
    minChunk: int = 64,
) -> int:
    torch = _torchMod
    try:
        freeB, _ = torch.cuda.mem_get_info(devIdx)
    except Exception:
        freeB = 2 * (1024 ** 3)
    budget = max(64 * 1024 * 1024, int(freeB * vramFraction) - int(fixedBytes))
    maxCells = max(minChunk, int(budget // max(int(bytesPerCell), 1)))
    if maxCells >= totalCells:
        return totalCells
    aligned = (maxCells // 64) * 64
    return max(minChunk, min(totalCells, aligned))


def _isOomError(exc: BaseException) -> bool:
    torch = _torchMod
    if torch is not None and hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("hipoutofmemory" in msg)


def _runTdrChunked(
    totalSteps: int,
    launchSliceFn: Callable[[int, int], None],
    dev: Any,
    computeStream: Any,
    rateKey: Tuple[Any, ...],
    targetSliceS: float = 0.75,
) -> None:
    global _gpuUsed
    torch = _torchMod
    _gpuUsed = True

    if totalSteps <= 0:
        return

    if sys.platform != "win32" or totalSteps <= 256:
        with _gpuKernelLaunchLock:
            with torch.cuda.device(dev):
                with torch.cuda.stream(computeStream):
                    launchSliceFn(0, totalSteps)
        return

    cachedSps = _tdrRateCache.get(rateKey)
    step = 0
    if cachedSps is None:
        probe = min(256, totalSteps)
        t0 = time.perf_counter()
        with _gpuKernelLaunchLock:
            with torch.cuda.device(dev):
                with torch.cuda.stream(computeStream):
                    launchSliceFn(0, probe)
        computeStream.synchronize()
        dtProbe = max(time.perf_counter() - t0, 1.0e-4)
        cachedSps = float(probe) / dtProbe
        _tdrRateCache[rateKey] = cachedSps
        step = probe
        if step >= totalSteps:
            return

    stepsPerChunk = max(256, min(totalSteps, int(cachedSps * targetSliceS)))

    while step < totalSteps:
        stepEnd = min(totalSteps, step + stepsPerChunk)
        t0 = time.perf_counter()
        with _gpuKernelLaunchLock:
            with torch.cuda.device(dev):
                with torch.cuda.stream(computeStream):
                    launchSliceFn(step, stepEnd)
        if stepEnd < totalSteps:
            computeStream.synchronize()
            dtS = max(time.perf_counter() - t0, 1.0e-4)
            newSps = float(stepEnd - step) / dtS
            cachedSps = 0.5 * cachedSps + 0.5 * newSps
            _tdrRateCache[rateKey] = cachedSps
            if dtS > 0.90:
                stepsPerChunk = max(256, int(stepsPerChunk * (targetSliceS / dtS)))
            elif dtS < 0.35:
                stepsPerChunk = min(totalSteps, max(256, int(cachedSps * targetSliceS)))
        step = stepEnd


def _allocPinnedHost(shape: Tuple[int, ...], dtype: Any) -> Any:
    torch = _torchMod
    t = torch.empty(shape, dtype=dtype, device="cpu")
    try:
        return t.pin_memory()
    except Exception:
        return t


# Fused Mod-6 GPU executor (supports gpu_ols, gpu, and cpu_pingpong)

def runMod6Gpu(
    totalPairs: int,
    bSize: int,
    mCount: int,
    nSgn: int,
    differential26t: bool,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    nRec: int,
    stride: int,
    stDeltaStepMajor: np.ndarray,
    blMatStepMajor: np.ndarray,
    vDc: float,
    vWl: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    *,
    freqsAll: Optional[np.ndarray] = None,
    precMode: Optional[int] = None,
    cycleMode: str = "gpuOls",
    blockSize: int = 0,
    chunkCellsOverride: Optional[int] = None,
    onCyclesChunk: Optional[Callable[[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]] = None,
    onWaveChunk: Optional[Callable[[int, int, np.ndarray, np.ndarray], None]] = None,
) -> Dict[str, Any]:
    """
    Execute Mod-6 RK4 batch on GPU with deterministic VRAM cleanup.

    ``cycleMode``:
      - ``"gpuOls"`` (or ``"gpu_ols"``; 17 B/cell PCIe D2H): GPU RK4 -> GPU
        streaming cycles -> GPU shared-memory Wave32 FP64 Cholesky OLS (falls
        back per-cell to CPU ``lstsq`` if any cell is rank-deficient). Requires
        ``freqsAll``.
      - ``"gpu"``: GPU RK4 -> GPU streaming cycles -> host OLS via ``onCyclesChunk``.
      - ``"cpuPingpong"`` (or ``"cpu_pingpong"``): GPU RK4 -> ping-pong pinned
        D2H of ``vOutWin`` -> host cycles and OLS.
    """
    if not _probeGpuOnce():
        raise RuntimeError(f"GPU backend unavailable ({_disabledReason})")

    normCycleMode = {
        "gpu_ols": "gpuOls",
        "gpuOls": "gpuOls",
        "gpu": "gpu",
        "cpu_pingpong": "cpuPingpong",
        "cpuPingpong": "cpuPingpong",
    }.get(cycleMode, cycleMode)
    if normCycleMode == "gpuOls" and (freqsAll is None or len(freqsAll) > 20):
        normCycleMode = "gpu"

    torch = _torchMod
    ext = _extMod
    devIdx = _selectedGpu
    bundle = _getStreamBundle(devIdx)
    dev = bundle["device"]
    computeS = bundle["computeStream"]
    copyS = bundle["copyStream"]
    chunkEv = bundle["chunkEvent"]
    copyDone = bundle["copyDone"]

    pm = _defaultPrecMode if precMode is None else int(precMode)
    nSteps = int(tGrid.shape[0])
    nWin = max(0, int(winI1 - winI0))
    maxCyc = (nWin // 2 + 2) if nWin > 0 else 1

    nmosCpu = torch.from_numpy(np.ascontiguousarray(nmosP, dtype=np.float64))
    pmosCpu = torch.from_numpy(np.ascontiguousarray(pmosP, dtype=np.float64))
    cmatCpu = torch.from_numpy(np.ascontiguousarray(cMat, dtype=np.float64))
    cvddCpu = torch.from_numpy(np.ascontiguousarray(cVdd, dtype=np.float64))
    gidlCpu = torch.from_numpy(np.ascontiguousarray(gidlP, dtype=np.float64))

    tGridDev = _getCachedConstTensor(("mod6_tgrid", devIdx, nSteps, float(tGrid[-1])), tGrid, dev, computeS)
    dtNsArr = np.diff(tGrid) * 1.0e9
    dtNsDev = _getCachedConstTensor(
        ("mod6_dtns_f32", devIdx, nSteps, float(tGrid[-1])), dtNsArr, dev, computeS, dtype=np.float32
    )
    tWinDev = _getCachedConstTensor(
        ("mod6_twin", devIdx, nWin, float(tWin[0]) if nWin > 0 else 0.0, float(tWin[-1]) if nWin > 0 else 0.0),
        tWin if nWin > 0 else np.zeros(1, dtype=np.float64), dev, computeS,
    )
    cmatDev = _getCachedConstTensor(("mod6_cmat", devIdx, round(float(vdd), 4), float(cMat[0, 0])), cMat, dev, computeS)
    cinvDev = _getCachedConstTensor(("mod6_cinv", devIdx, round(float(vdd), 4), float(cInv[0, 0])), cInv, dev, computeS)
    freqsDev = None
    if normCycleMode == "gpuOls" and freqsAll is not None:
        fArr = np.ascontiguousarray(freqsAll, dtype=np.float64)
        freqsDev = _getCachedConstTensor(
            ("mod6_freqs", devIdx, len(fArr), float(fArr[0]), float(fArr[-1])), fArr, dev, computeS
        )

    stF64Dev = blF64Dev = stF32Dev = blF32Dev = mmDev = None
    try:
        dummyF64 = torch.empty((1,), dtype=torch.float64, device=dev)
        dummyF32 = torch.empty((1,), dtype=torch.float32, device=dev)
        if pm == 0:
            stF64Dev = _toDeviceAsync(np.ascontiguousarray(stDeltaStepMajor, dtype=np.float64), dev, computeS)
            blF64Dev = _toDeviceAsync(np.ascontiguousarray(blMatStepMajor, dtype=np.float64), dev, computeS)
            stF32Dev = dummyF32
            blF32Dev = dummyF32
            wfBytes = int(stF64Dev.nbytes + blF64Dev.nbytes)
        else:
            stF32Dev = _toDeviceAsync(np.ascontiguousarray(stDeltaStepMajor, dtype=np.float32), dev, computeS)
            blF32Dev = _toDeviceAsync(np.ascontiguousarray(blMatStepMajor, dtype=np.float32), dev, computeS)
            stF64Dev = dummyF64
            blF64Dev = dummyF64
            wfBytes = int(stF32Dev.nbytes + blF32Dev.nbytes)

        mmDev = _toDeviceAsync(np.ascontiguousarray(mmArr, dtype=np.float64), dev, computeS)
        fixedBytes = wfBytes + int(tGridDev.nbytes + mmDev.nbytes + 48 * 1024 * 1024)
        bytesPerCell = 96 + max(nWin, 1) * 8 + (2 * maxCyc * 8 + 24 if normCycleMode in ("gpu", "gpuOls") else 0)
        vramChunk = _computeVramChunkCells(totalPairs, bytesPerCell, fixedBytes, devIdx, _vramFraction)
        if chunkCellsOverride is not None and int(chunkCellsOverride) > 0:
            chunkSz = min(totalPairs, vramChunk, int(chunkCellsOverride))
        else:
            chunkSz = min(totalPairs, vramChunk, 16384)

        def _execWithChunk(cSz: int) -> Dict[str, Any]:
            yStateDev = ivSumDev = vOutWinDev = ivMeanDev = None
            tMidDev = fInstDev = nCycDev = fMeanDev = None
            rawIfDev = okDev = None
            try:
                with torch.cuda.device(dev):
                    yStateDev = torch.empty((8, cSz), dtype=torch.float64, device=dev)
                    ivSumDev = torch.empty((cSz,), dtype=torch.float64, device=dev)
                    vOutWinDev = torch.empty((max(nWin, 1), cSz), dtype=torch.float64, device=dev)
                    ivMeanDev = torch.empty((cSz,), dtype=torch.float64, device=dev)

                    if normCycleMode in ("gpu", "gpuOls"):
                        tMidDev = torch.empty((cSz, maxCyc), dtype=torch.float64, device=dev)
                        fInstDev = torch.empty((cSz, maxCyc), dtype=torch.float64, device=dev)
                        nCycDev = torch.empty((cSz,), dtype=torch.int64, device=dev)
                        fMeanDev = torch.empty((cSz,), dtype=torch.float64, device=dev)
                    if normCycleMode == "gpuOls":
                        rawIfDev = torch.empty((cSz,), dtype=torch.float64, device=dev)
                        okDev = torch.empty((cSz,), dtype=torch.uint8, device=dev)
                        hostSlots = [
                            (
                                _allocPinnedHost((cSz,), torch.float64),
                                _allocPinnedHost((cSz,), torch.uint8),
                                _allocPinnedHost((cSz,), torch.float64),
                            )
                            for _ in range(2)
                        ]
                    elif normCycleMode == "gpu":
                        hostSlots = [
                            (
                                _allocPinnedHost((cSz, maxCyc), torch.float64),
                                _allocPinnedHost((cSz, maxCyc), torch.float64),
                                _allocPinnedHost((cSz,), torch.int64),
                                _allocPinnedHost((cSz,), torch.float64),
                            )
                            for _ in range(2)
                        ]
                    else:
                        hostSlots = [
                            (
                                _allocPinnedHost((max(nWin, 1), cSz), torch.float64),
                                _allocPinnedHost((cSz,), torch.float64),
                            )
                            for _ in range(2)
                        ]

                allRawIf = np.zeros((totalPairs,), dtype=np.float64) if normCycleMode == "gpuOls" else None
                allTMid = None if (onCyclesChunk is not None or normCycleMode != "gpu") else np.empty((totalPairs, maxCyc), dtype=np.float64)
                allFInst = None if (onCyclesChunk is not None or normCycleMode != "gpu") else np.empty((totalPairs, maxCyc), dtype=np.float64)
                allNCyc = None if (onCyclesChunk is not None or normCycleMode != "gpu") else np.empty((totalPairs,), dtype=np.int64)
                allIvMean = np.empty((totalPairs,), dtype=np.float64)

                pending: Optional[Tuple[int, int, int]] = None
                chunkIdx = 0
                nTones = int(len(freqsAll)) if freqsAll is not None else 0

                def _consumeSlot(slotId: int, s0I: int, s1I: int) -> None:
                    copyDone[slotId].synchronize()
                    cnt = s1I - s0I
                    if normCycleMode == "gpuOls":
                        rifH, okH, ivH = hostSlots[slotId]
                        allRawIf[s0I:s1I] = rifH[:cnt].numpy()
                        allIvMean[s0I:s1I] = ivH[:cnt].numpy()
                        okNp = okH[:cnt].numpy()
                        if not np.all(okNp):
                            # Rank-deficient cell fallback to exact host lstsq
                            badIdx = np.flatnonzero(okNp == 0)
                            tmBad = tMidDev[badIdx].cpu().numpy()
                            fiBad = fInstDev[badIdx].cpu().numpy()
                            ncBad = nCycDev[badIdx].cpu().numpy()
                            twoPi = 2.0 * np.pi
                            for kLoc, cellLoc in enumerate(badIdx):
                                ncK = int(ncBad[kLoc])
                                if ncK >= 2 * nTones + 2:
                                    ang = twoPi * np.outer(tmBad[kLoc, :ncK], freqsAll)
                                    xMat = np.empty((ncK, 1 + 2 * nTones), dtype=np.float64)
                                    xMat[:, 0] = 1.0
                                    xMat[:, 1::2] = np.cos(ang)
                                    xMat[:, 2::2] = np.sin(ang)
                                    beta, _, _, _ = np.linalg.lstsq(xMat, fiBad[kLoc, :ncK], rcond=None)
                                    allRawIf[s0I + int(cellLoc)] = float(beta[1])
                    elif normCycleMode == "gpu":
                        tmH, fiH, ncH, ivH = hostSlots[slotId]
                        tmNp = tmH[:cnt].numpy()
                        fiNp = fiH[:cnt].numpy()
                        ncNp = ncH[:cnt].numpy()
                        ivNp = ivH[:cnt].numpy()
                        allIvMean[s0I:s1I] = ivNp
                        if onCyclesChunk is not None:
                            onCyclesChunk(s0I, s1I, tmNp, fiNp, ncNp, ivNp)
                        else:
                            allTMid[s0I:s1I] = tmNp
                            allFInst[s0I:s1I] = fiNp
                            allNCyc[s0I:s1I] = ncNp
                    else:
                        vwH, ivH = hostSlots[slotId]
                        vwNp = vwH[:, :cnt].numpy()
                        ivNp = ivH[:cnt].numpy()
                        allIvMean[s0I:s1I] = ivNp
                        if onWaveChunk is not None:
                            onWaveChunk(s0I, s1I, vwNp, ivNp)

                for s0 in range(0, totalPairs, cSz):
                    s1 = min(s0 + cSz, totalPairs)
                    cnt = s1 - s0
                    slot = chunkIdx & 1

                    if chunkIdx >= 2:
                        copyDone[slot].synchronize()
                    if chunkIdx >= 1:
                        computeS.wait_event(copyDone[(chunkIdx - 1) & 1])

                    rateKey = ("mod6_v2", devIdx, pm, blockSize, (cnt + 511) // 512)

                    def _launchSlice(stA: int, stB: int, s0Cur: int = s0, cntCur: int = cnt) -> None:
                        ext.runRk4Mod6Chunk(
                            pm, int(blockSize), s0Cur, cntCur, int(bSize), int(mCount), int(nSgn),
                            bool(differential26t), int(stA), int(stB), nSteps, int(nRec),
                            int(stride), int(winI0), int(winI1),
                            tGridDev, dtNsDev, stF64Dev, blF64Dev, stF32Dev, blF32Dev,
                            float(vDc), float(vWl), float(vbias), float(vdd),
                            nmosCpu, pmosCpu, cmatCpu, cvddCpu, gidlCpu,
                            float(vt), float(gLeak), float(cOd), float(cTp), float(cTn),
                            float(cIp), float(cIn), bool(isSparse), bool(hasGidl),
                            cmatDev, cinvDev, mmDev, bool(hasMm),
                            yStateDev, ivSumDev, vOutWinDev, ivMeanDev,
                            int(computeS.cuda_stream),
                        )

                    _runTdrChunked(nSteps - 1, _launchSlice, dev, computeS, rateKey)

                    if normCycleMode in ("gpu", "gpuOls"):
                        with _gpuKernelLaunchLock:
                            with torch.cuda.device(dev):
                                with torch.cuda.stream(computeS):
                                    ext.runExtractCyclesBatch(
                                        cnt, nWin, maxCyc, False, 0.15, 0.04,
                                        tWinDev, vOutWinDev,
                                        tMidDev, fInstDev, nCycDev, fMeanDev,
                                        int(computeS.cuda_stream),
                                    )
                                    if normCycleMode == "gpuOls":
                                        ext.runOlsIfBatch(
                                            cnt, maxCyc, nTones,
                                            freqsDev, tMidDev, fInstDev, nCycDev,
                                            rawIfDev, okDev,
                                            int(computeS.cuda_stream),
                                        )

                    chunkEv.record(computeS)

                    with torch.cuda.device(dev):
                        with torch.cuda.stream(copyS):
                            copyS.wait_event(chunkEv)
                            if normCycleMode == "gpuOls":
                                rifH, okH, ivH = hostSlots[slot]
                                rifH[:cnt].copy_(rawIfDev[:cnt], non_blocking=True)
                                okH[:cnt].copy_(okDev[:cnt], non_blocking=True)
                                ivH[:cnt].copy_(ivMeanDev[:cnt], non_blocking=True)
                            elif normCycleMode == "gpu":
                                tmH, fiH, ncH, ivH = hostSlots[slot]
                                tmH[:cnt].copy_(tMidDev[:cnt], non_blocking=True)
                                fiH[:cnt].copy_(fInstDev[:cnt], non_blocking=True)
                                ncH[:cnt].copy_(nCycDev[:cnt], non_blocking=True)
                                ivH[:cnt].copy_(ivMeanDev[:cnt], non_blocking=True)
                            else:
                                vwH, ivH = hostSlots[slot]
                                vwH[:, :cnt].copy_(vOutWinDev[:, :cnt], non_blocking=True)
                                ivH[:cnt].copy_(ivMeanDev[:cnt], non_blocking=True)
                            copyDone[slot].record(copyS)

                    if pending is not None:
                        _consumeSlot(*pending)

                    pending = (slot, s0, s1)
                    chunkIdx += 1

                if pending is not None:
                    _consumeSlot(*pending)

                computeS.synchronize()
                copyS.synchronize()
                recordBackendUsed("gpu")
                return {
                    "rawIf": allRawIf,
                    "tMid": allTMid,
                    "fInst": allFInst,
                    "nCyc": allNCyc,
                    "ivMeans": allIvMean,
                    "chunkSizeUsed": cSz,
                }
            finally:
                try:
                    computeS.synchronize()
                    copyS.synchronize()
                except Exception:
                    pass
                del yStateDev, ivSumDev, vOutWinDev, ivMeanDev
                del tMidDev, fInstDev, nCycDev, fMeanDev, rawIfDev, okDev

        try:
            return _execWithChunk(chunkSz)
        except Exception as exc:
            if _isOomError(exc) and chunkSz > 64:
                torch.cuda.empty_cache()
                return _execWithChunk(max(64, chunkSz // 2))
            raise
    finally:
        del stF64Dev, blF64Dev, stF32Dev, blF32Dev, mmDev
        _trimReservedVram(devIdx)


# Fused FM-rate constant-DC GPU executor

def runFmRateGpu(
    vsFlat: np.ndarray,
    nCols: int,
    tGrid: np.ndarray,
    tWin: np.ndarray,
    winI0: int,
    winI1: int,
    powI0: int,
    powI1: int,
    nRec: int,
    stride: int,
    vDram: float,
    vbias: float,
    vdd: float,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInv: np.ndarray,
    cMat: np.ndarray,
    cVdd: np.ndarray,
    isSparse: bool,
    vt: float,
    gLeak: float,
    cOd: float,
    cTp: float,
    cTn: float,
    cIp: float,
    cIn: float,
    mmArr: np.ndarray,
    hasMm: bool,
    *,
    precMode: Optional[int] = None,
    blockSize: int = 0,
    hystFrac: float = 0.15,
    minSwing: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    if not _probeGpuOnce():
        raise RuntimeError(f"GPU backend unavailable ({_disabledReason})")

    torch = _torchMod
    ext = _extMod
    devIdx = _selectedGpu
    bundle = _getStreamBundle(devIdx)
    dev = bundle["device"]
    computeS = bundle["computeStream"]
    pm = _defaultPrecMode if precMode is None else int(precMode)

    totalN = int(vsFlat.shape[0])
    nSteps = int(tGrid.shape[0])
    nWin = max(0, int(winI1 - winI0))

    nmosCpu = torch.from_numpy(np.ascontiguousarray(nmosP, dtype=np.float64))
    pmosCpu = torch.from_numpy(np.ascontiguousarray(pmosP, dtype=np.float64))
    cmatCpu = torch.from_numpy(np.ascontiguousarray(cMat, dtype=np.float64))
    cvddCpu = torch.from_numpy(np.ascontiguousarray(cVdd, dtype=np.float64))

    tGridDev = _getCachedConstTensor(("fm_tgrid", devIdx, nSteps, float(tGrid[-1])), tGrid, dev, computeS)
    dtNsDev = _getCachedConstTensor(
        ("fm_dtns_f32", devIdx, nSteps, float(tGrid[-1])), np.diff(tGrid) * 1.0e9, dev, computeS, dtype=np.float32
    )
    tWinDev = _getCachedConstTensor(
        ("fm_twin", devIdx, nWin, float(tWin[0]) if nWin > 0 else 0.0, float(tWin[-1]) if nWin > 0 else 0.0),
        tWin if nWin > 0 else np.zeros(1, dtype=np.float64), dev, computeS,
    )
    cmatDev = _getCachedConstTensor(("fm_cmat", devIdx, round(float(vdd), 4), float(cMat[0, 0])), cMat, dev, computeS)
    cinvDev = _getCachedConstTensor(("fm_cinv", devIdx, round(float(vdd), 4), float(cInv[0, 0])), cInv, dev, computeS)

    mmDev = yStateDev = ivSumDev = vOutWinDev = ivMeanDev = nCycDev = fMeanDev = dummyEmpty = None
    try:
        mmDev = _toDeviceAsync(np.ascontiguousarray(mmArr, dtype=np.float64), dev, computeS)
        bytesPerCell = 96 + max(nWin, 1) * 8
        chunkSz = _computeVramChunkCells(totalN, bytesPerCell, 32 * 1024 * 1024, devIdx, _vramFraction)

        ratesOut = np.empty((totalN,), dtype=np.float64)
        ivOut = np.empty((totalN,), dtype=np.float64)

        with torch.cuda.device(dev):
            yStateDev = torch.empty((8, chunkSz), dtype=torch.float64, device=dev)
            ivSumDev = torch.empty((chunkSz,), dtype=torch.float64, device=dev)
            vOutWinDev = torch.empty((max(nWin, 1), chunkSz), dtype=torch.float64, device=dev)
            ivMeanDev = torch.empty((chunkSz,), dtype=torch.float64, device=dev)
            nCycDev = torch.empty((chunkSz,), dtype=torch.int64, device=dev)
            fMeanDev = torch.empty((chunkSz,), dtype=torch.float64, device=dev)
            dummyEmpty = torch.empty((1,), dtype=torch.float64, device=dev)

        for s0 in range(0, totalN, chunkSz):
            s1 = min(s0 + chunkSz, totalN)
            cnt = s1 - s0
            vsDev = _toDeviceAsync(np.ascontiguousarray(vsFlat[s0:s1], dtype=np.float64), dev, computeS)
            rateKey = ("fm_rate_v2", devIdx, pm, blockSize, (cnt + 511) // 512)

            def _launchSlice(stA: int, stB: int, s0Cur: int = s0, cntCur: int = cnt, vsCur: Any = vsDev) -> None:
                ext.runRk4FmRateChunk(
                    pm, int(blockSize), s0Cur, cntCur, int(nCols),
                    int(stA), int(stB), nSteps, int(nRec), int(stride),
                    int(winI0), int(winI1), int(powI0), int(powI1),
                    tGridDev, dtNsDev, vsCur, float(vDram), float(vbias), float(vdd),
                    nmosCpu, pmosCpu, cmatCpu, cvddCpu,
                    float(vt), float(gLeak), float(cOd), float(cTp), float(cTn),
                    float(cIp), float(cIn), bool(isSparse),
                    cmatDev, cinvDev, mmDev, bool(hasMm),
                    yStateDev, ivSumDev, vOutWinDev, ivMeanDev,
                    int(computeS.cuda_stream),
                )

            _runTdrChunked(nSteps - 1, _launchSlice, dev, computeS, rateKey)

            with _gpuKernelLaunchLock:
                with torch.cuda.device(dev):
                    with torch.cuda.stream(computeS):
                        ext.runExtractCyclesBatch(
                            cnt, nWin, 1, True, float(hystFrac), float(minSwing),
                            tWinDev, vOutWinDev,
                            dummyEmpty, dummyEmpty, nCycDev, fMeanDev,
                            int(computeS.cuda_stream),
                        )
            computeS.synchronize()
            ratesOut[s0:s1] = fMeanDev[:cnt].cpu().numpy()
            ivOut[s0:s1] = ivMeanDev[:cnt].cpu().numpy()
            del vsDev

        recordBackendUsed("gpu")
        return ratesOut, ivOut
    finally:
        try:
            computeS.synchronize()
        except Exception:
            pass
        del mmDev, yStateDev, ivSumDev, vOutWinDev, ivMeanDev, nCycDev, fMeanDev, dummyEmpty
        _trimReservedVram(devIdx)


# General independent-batch RK4 executor (Circuit.simulate / simulateBatch)

def solveIndependentBatchGpu(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    *,
    precMode: Optional[int] = None,
    blockSize: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _probeGpuOnce():
        raise RuntimeError(f"GPU backend unavailable ({_disabledReason})")

    from ..core.ode import _isLarshSparseCmatNb

    torch = _torchMod
    ext = _extMod
    devIdx = _selectedGpu
    bundle = _getStreamBundle(devIdx)
    dev = bundle["device"]
    computeS = bundle["computeStream"]
    pm = _defaultPrecMode if precMode is None else int(precMode)

    nSteps = int(tGrid.shape[0])
    nNeurons = int(y0.shape[0])
    stride = int(recordStride)
    nRec = (nSteps - 1) // stride + 1

    recIdxArr = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
    tRec = np.ascontiguousarray(tGrid[recIdxArr], dtype=np.float64)

    uniformCmat = bool(
        nNeurons == 1
        or (np.all(cMatBatch == cMatBatch[0:1]) and np.all(cVddBatch == cVddBatch[0:1]))
    )
    if uniformCmat:
        sp0 = bool(_isLarshSparseCmatNb(cMatBatch[0]))
        isSparseB = np.full(nNeurons, 1 if sp0 else 0, dtype=np.uint8)
    else:
        isSparseB = np.array(
            [1 if _isLarshSparseCmatNb(cMatBatch[i]) else 0 for i in range(nNeurons)],
            dtype=np.uint8,
        )
        sp0 = bool(isSparseB[0])

    nmosCpu = torch.from_numpy(np.ascontiguousarray(nmosP, dtype=np.float64))
    pmosCpu = torch.from_numpy(np.ascontiguousarray(pmosP, dtype=np.float64))
    cmat0Cpu = torch.from_numpy(np.ascontiguousarray(cMatBatch[0], dtype=np.float64))
    cvdd0Cpu = torch.from_numpy(np.ascontiguousarray(cVddBatch[0], dtype=np.float64))
    gidlCpu = torch.from_numpy(np.ascontiguousarray(gidlP, dtype=np.float64))

    tGridDev = None
    try:
        tGridDev = _toDeviceAsync(np.ascontiguousarray(tGrid, dtype=np.float64), dev, computeS)
        bytesPerNeuron = 6 * nSteps * 8 + 9 * nRec * 8 + 2048
        chunkSz = _computeVramChunkCells(nNeurons, bytesPerNeuron, 32 * 1024 * 1024, devIdx, _vramFraction, minChunk=1)

        yRec = np.empty((nRec, nNeurons, 8), dtype=np.float64)
        iRec = np.empty((nRec, nNeurons), dtype=np.float64)

        for s0 in range(0, nNeurons, chunkSz):
            s1 = min(s0 + chunkSz, nNeurons)
            cnt = s1 - s0

            y0SoaDev = extDev = blDev = wlDev = vbDev = vdDev = dvdDev = None
            cmDev = ciDev = cvDev = spDev = mmDev = None
            yStateDev = yRecSoaDev = iRecDev = yChunkDev = None
            try:
                y0SoaDev = _toDeviceAsync(np.ascontiguousarray(y0[s0:s1].T, dtype=np.float64), dev, computeS)
                extDev = _toDeviceAsync(np.ascontiguousarray(extStimT[:, s0:s1], dtype=np.float64), dev, computeS)
                blDev = _toDeviceAsync(np.ascontiguousarray(vBlT[:, s0:s1], dtype=np.float64), dev, computeS)
                wlDev = _toDeviceAsync(np.ascontiguousarray(vWlT[:, s0:s1], dtype=np.float64), dev, computeS)
                vbDev = _toDeviceAsync(np.ascontiguousarray(vBiasT[:, s0:s1], dtype=np.float64), dev, computeS)
                vdDev = _toDeviceAsync(np.ascontiguousarray(vddT[:, s0:s1], dtype=np.float64), dev, computeS)
                dvdDev = _toDeviceAsync(np.ascontiguousarray(dvddDtT[:, s0:s1], dtype=np.float64), dev, computeS)
                cmDev = _toDeviceAsync(np.ascontiguousarray(cMatBatch[s0:s1], dtype=np.float64), dev, computeS)
                ciDev = _toDeviceAsync(np.ascontiguousarray(cInvBatch[s0:s1], dtype=np.float64), dev, computeS)
                cvDev = _toDeviceAsync(np.ascontiguousarray(cVddBatch[s0:s1], dtype=np.float64), dev, computeS)
                spDev = _toDeviceAsync(np.ascontiguousarray(isSparseB[s0:s1], dtype=np.uint8), dev, computeS)
                mmDev = _toDeviceAsync(np.ascontiguousarray(mismatch[s0:s1], dtype=np.float64), dev, computeS)

                with torch.cuda.device(dev):
                    yStateDev = torch.empty((8, cnt), dtype=torch.float64, device=dev)
                    yRecSoaDev = torch.empty((nRec, 8, cnt), dtype=torch.float64, device=dev)
                    iRecDev = torch.empty((nRec, cnt), dtype=torch.float64, device=dev)

                rateKey = ("rk4_ind_v2", devIdx, pm, blockSize, (cnt + 511) // 512)

                def _launchSlice(stA: int, stB: int, cntCur: int = cnt) -> None:
                    ext.runRk4IndependentChunk(
                        pm, int(blockSize), cntCur,
                        int(stA), int(stB), nSteps, nRec, stride,
                        bool(dynamicDram), bool(uniformCmat),
                        y0SoaDev, tGridDev, extDev, blDev, wlDev, vbDev, vdDev, dvdDev,
                        nmosCpu, pmosCpu, cmat0Cpu, cvdd0Cpu, gidlCpu,
                        float(vt), float(gLeakDram), float(cRingOdCoeff),
                        float(cTriodeP), float(cTriodeN), float(cInvP), float(cInvN),
                        bool(sp0), bool(hasGidl),
                        cmDev, ciDev, cvDev, spDev, mmDev, bool(hasMm),
                        yStateDev, yRecSoaDev, iRecDev,
                        int(computeS.cuda_stream),
                    )

                _runTdrChunked(nSteps - 1, _launchSlice, dev, computeS, rateKey)

                with torch.cuda.device(dev):
                    with torch.cuda.stream(computeS):
                        yChunkDev = yRecSoaDev.permute(0, 2, 1).contiguous()
                computeS.synchronize()

                yNp = yChunkDev.cpu().numpy()
                iNp = iRecDev.cpu().numpy()
                if not (np.all(np.isfinite(yNp)) and np.all(np.isfinite(iNp))):
                    raise FloatingPointError("Non-finite value encountered in GPU RK4 output.")
                yRec[:, s0:s1, :] = yNp
                iRec[:, s0:s1] = iNp
            finally:
                try:
                    computeS.synchronize()
                except Exception:
                    pass
                del y0SoaDev, extDev, blDev, wlDev, vbDev, vdDev, dvdDev
                del cmDev, ciDev, cvDev, spDev, mmDev
                del yStateDev, yRecSoaDev, iRecDev, yChunkDev

        recordBackendUsed("gpu")
        return tRec, yRec, iRec
    finally:
        del tGridDev
        _trimReservedVram(devIdx)


def _trimReservedVram(devIdx: int, thresholdBytes: int = 512 * 1024 * 1024) -> None:
    """Release excess PyTorch caching-allocator blocks when reserved VRAM exceeds threshold."""
    torch = _torchMod
    if torch is None or not _gpuAvailable:
        return
    try:
        if torch.cuda.memory_reserved(devIdx) > thresholdBytes:
            torch.cuda.empty_cache()
    except Exception:
        pass


# General independent-batch TR-BDF2 executor

def solveTrbdf2BatchGpu(
    y0: np.ndarray,
    tGrid: np.ndarray,
    extStimT: np.ndarray,
    vBlT: np.ndarray,
    vWlT: np.ndarray,
    vBiasT: np.ndarray,
    vddT: np.ndarray,
    dvddDtT: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvBatch: np.ndarray,
    cVddBatch: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    recordStride: int,
    cRingOdCoeff: float,
    cMatBatch: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatch: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    *,
    precMode: Optional[int] = None,
    blockSize: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _probeGpuOnce():
        raise RuntimeError(f"GPU backend unavailable ({_disabledReason})")

    from ..core.ode import _isLarshSparseCmatNb

    torch = _torchMod
    ext = _extMod
    devIdx = _selectedGpu
    bundle = _getStreamBundle(devIdx)
    dev = bundle["device"]
    computeS = bundle["computeStream"]
    pm = _defaultPrecMode if precMode is None else int(precMode)

    nSteps = int(tGrid.shape[0])
    nNeurons = int(y0.shape[0])
    stride = int(recordStride)
    nRec = (nSteps - 1) // stride + 1

    recIdxArr = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
    tRec = np.ascontiguousarray(tGrid[recIdxArr], dtype=np.float64)

    uniformCmat = bool(
        nNeurons == 1
        or (np.all(cMatBatch == cMatBatch[0:1]) and np.all(cVddBatch == cVddBatch[0:1]))
    )
    if uniformCmat:
        sp0 = bool(_isLarshSparseCmatNb(cMatBatch[0]))
        isSparseB = np.full(nNeurons, 1 if sp0 else 0, dtype=np.uint8)
    else:
        isSparseB = np.array(
            [1 if _isLarshSparseCmatNb(cMatBatch[i]) else 0 for i in range(nNeurons)],
            dtype=np.uint8,
        )
        sp0 = bool(isSparseB[0])

    nmosCpu = torch.from_numpy(np.ascontiguousarray(nmosP, dtype=np.float64))
    pmosCpu = torch.from_numpy(np.ascontiguousarray(pmosP, dtype=np.float64))
    cmat0Cpu = torch.from_numpy(np.ascontiguousarray(cMatBatch[0], dtype=np.float64))
    cvdd0Cpu = torch.from_numpy(np.ascontiguousarray(cVddBatch[0], dtype=np.float64))
    gidlCpu = torch.from_numpy(np.ascontiguousarray(gidlP, dtype=np.float64))

    tGridDev = None
    try:
        tGridDev = _toDeviceAsync(np.ascontiguousarray(tGrid, dtype=np.float64), dev, computeS)
        bytesPerNeuron = 6 * nSteps * 8 + 9 * nRec * 8 + 2048
        chunkSz = _computeVramChunkCells(nNeurons, bytesPerNeuron, 32 * 1024 * 1024, devIdx, _vramFraction, minChunk=1)

        yRec = np.empty((nRec, nNeurons, 8), dtype=np.float64)
        iRec = np.empty((nRec, nNeurons), dtype=np.float64)

        for s0 in range(0, nNeurons, chunkSz):
            s1 = min(s0 + chunkSz, nNeurons)
            cnt = s1 - s0

            y0SoaDev = extDev = blDev = wlDev = vbDev = vdDev = dvdDev = None
            cmDev = ciDev = cvDev = spDev = mmDev = None
            yStateDev = yRecSoaDev = iRecDev = yChunkDev = None
            try:
                y0SoaDev = _toDeviceAsync(np.ascontiguousarray(y0[s0:s1].T, dtype=np.float64), dev, computeS)
                extDev = _toDeviceAsync(np.ascontiguousarray(extStimT[:, s0:s1], dtype=np.float64), dev, computeS)
                blDev = _toDeviceAsync(np.ascontiguousarray(vBlT[:, s0:s1], dtype=np.float64), dev, computeS)
                wlDev = _toDeviceAsync(np.ascontiguousarray(vWlT[:, s0:s1], dtype=np.float64), dev, computeS)
                vbDev = _toDeviceAsync(np.ascontiguousarray(vBiasT[:, s0:s1], dtype=np.float64), dev, computeS)
                vdDev = _toDeviceAsync(np.ascontiguousarray(vddT[:, s0:s1], dtype=np.float64), dev, computeS)
                dvdDev = _toDeviceAsync(np.ascontiguousarray(dvddDtT[:, s0:s1], dtype=np.float64), dev, computeS)
                cmDev = _toDeviceAsync(np.ascontiguousarray(cMatBatch[s0:s1], dtype=np.float64), dev, computeS)
                ciDev = _toDeviceAsync(np.ascontiguousarray(cInvBatch[s0:s1], dtype=np.float64), dev, computeS)
                cvDev = _toDeviceAsync(np.ascontiguousarray(cVddBatch[s0:s1], dtype=np.float64), dev, computeS)
                spDev = _toDeviceAsync(np.ascontiguousarray(isSparseB[s0:s1], dtype=np.uint8), dev, computeS)
                mmDev = _toDeviceAsync(np.ascontiguousarray(mismatch[s0:s1], dtype=np.float64), dev, computeS)

                with torch.cuda.device(dev):
                    yStateDev = torch.empty((8, cnt), dtype=torch.float64, device=dev)
                    yRecSoaDev = torch.empty((nRec, 8, cnt), dtype=torch.float64, device=dev)
                    iRecDev = torch.empty((nRec, cnt), dtype=torch.float64, device=dev)

                rateKey = ("trbdf2_ind", devIdx, pm, blockSize, (cnt + 511) // 512)

                def _launchSlice(stA: int, stB: int, cntCur: int = cnt) -> None:
                    ext.runTrbdf2IndependentChunk(
                        pm, int(blockSize), cntCur,
                        int(stA), int(stB), nSteps, nRec, stride,
                        bool(dynamicDram), bool(uniformCmat),
                        y0SoaDev, tGridDev, extDev, blDev, wlDev, vbDev, vdDev, dvdDev,
                        nmosCpu, pmosCpu, cmat0Cpu, cvdd0Cpu, gidlCpu,
                        float(vt), float(gLeakDram), float(cRingOdCoeff),
                        float(cTriodeP), float(cTriodeN), float(cInvP), float(cInvN),
                        bool(sp0), bool(hasGidl),
                        cmDev, ciDev, cvDev, spDev, mmDev, bool(hasMm),
                        yStateDev, yRecSoaDev, iRecDev,
                        int(computeS.cuda_stream),
                    )

                _runTdrChunked(nSteps - 1, _launchSlice, dev, computeS, rateKey)

                with torch.cuda.device(dev):
                    with torch.cuda.stream(computeS):
                        yChunkDev = yRecSoaDev.permute(0, 2, 1).contiguous()
                computeS.synchronize()

                yNp = yChunkDev.cpu().numpy()
                iNp = iRecDev.cpu().numpy()
                if not (np.all(np.isfinite(yNp)) and np.all(np.isfinite(iNp))):
                    raise FloatingPointError("Non-finite value encountered in GPU TR-BDF2 output.")
                yRec[:, s0:s1, :] = yNp
                iRec[:, s0:s1] = iNp
            finally:
                try:
                    computeS.synchronize()
                except Exception:
                    pass
                del y0SoaDev, extDev, blDev, wlDev, vbDev, vdDev, dvdDev
                del cmDev, ciDev, cvDev, spDev, mmDev
                del yStateDev, yRecSoaDev, iRecDev, yChunkDev

        recordBackendUsed("gpu")
        return tRec, yRec, iRec
    finally:
        del tGridDev
        _trimReservedVram(devIdx)


# Coupled multi-neuron replicas TR-BDF2 executor (1 block = 1 replica)

def solveTrbdf2ReplicasGpu(
    y0All: np.ndarray,
    tGrid: np.ndarray,
    extStimAll: np.ndarray,
    vBlAll: np.ndarray,
    vWlAll: np.ndarray,
    vBiasAll: np.ndarray,
    vddAll: np.ndarray,
    dvddDtAll: np.ndarray,
    nmosP: np.ndarray,
    pmosP: np.ndarray,
    cInvAll: np.ndarray,
    cVddAll: np.ndarray,
    vt: float,
    gLeakDram: float,
    dynamicDram: bool,
    synSrc: np.ndarray,
    synDst: np.ndarray,
    synW: np.ndarray,
    recordStride: int,
    cRingOdCoeff: float,
    cMatAll: np.ndarray,
    cTriodeP: float,
    cTriodeN: float,
    cInvP: float,
    cInvN: float,
    mismatchAll: np.ndarray,
    hasMm: bool,
    gidlP: np.ndarray,
    hasGidl: bool,
    acAN: np.ndarray,
    acAS: np.ndarray,
    acBN: np.ndarray,
    acBS: np.ndarray,
    acGAll: np.ndarray,
    acInvC: np.ndarray,
    acVc0All: np.ndarray,
    acExtAll: np.ndarray,
    *,
    precMode: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Execute B coupled non-bus replicas (mRc == 0, K <= 256, mAc <= 1024)
    in parallel on GPU (1 threadblock = 1 replica in __shared__ memory).
    """
    if not _probeGpuOnce():
        raise RuntimeError(f"GPU backend unavailable ({_disabledReason})")

    from ..core.ode import _isLarshSparseCmatNb

    bCount = int(y0All.shape[0])
    kCount = int(y0All.shape[1])
    mAc = int(acInvC.shape[0])
    nAcExt = int(acExtAll.shape[2])
    if kCount > 256 or mAc > 1024:
        raise ValueError(f"Coupled replica size (K={kCount}, mAc={mAc}) exceeds GPU shared-memory cap.")

    torch = _torchMod
    ext = _extMod
    devIdx = _selectedGpu
    bundle = _getStreamBundle(devIdx)
    dev = bundle["device"]
    computeS = bundle["computeStream"]
    pm = _defaultPrecMode if precMode is None else int(precMode)

    nSteps = int(tGrid.shape[0])
    stride = int(recordStride)
    nRec = (nSteps - 1) // stride + 1
    recIdxArr = np.minimum(np.arange(nRec, dtype=np.int64) * stride, nSteps - 1)
    tRec = np.ascontiguousarray(tGrid[recIdxArr], dtype=np.float64)

    # Deterministic per-neuron incident AC coupler CSR
    incLists: List[List[Tuple[int, int, int]]] = [[] for _ in range(kCount)]
    for k in range(mAc):
        an = int(acAN[k])
        bn = int(acBN[k])
        if an >= 0:
            incLists[an].append((k, int(acAS[k]), -1))
        if bn >= 0:
            incLists[bn].append((k, int(acBS[k]), +1))
    acIncOff = np.zeros(kCount + 1, dtype=np.int32)
    acIncKL: List[int] = []
    acIncNetL: List[int] = []
    acIncSgnL: List[int] = []
    for i in range(kCount):
        for k, netS, sgn in incLists[i]:
            acIncKL.append(k)
            acIncNetL.append(netS)
            acIncSgnL.append(sgn)
        acIncOff[i + 1] = len(acIncKL)
    acIncK = np.array(acIncKL if acIncKL else [0], dtype=np.int32)
    acIncNet = np.array(acIncNetL if acIncNetL else [0], dtype=np.int32)
    acIncSgn = np.array(acIncSgnL if acIncSgnL else [0], dtype=np.int32)

    # Self-conductance array [bCount, kCount, 8]
    gSelfAll = np.zeros((bCount, kCount, 8), dtype=np.float64)
    if mAc > 0:
        for k in range(mAc):
            an = int(acAN[k])
            bn = int(acBN[k])
            if an >= 0:
                gSelfAll[:, an, int(acAS[k])] += acGAll[:, k]
            if bn >= 0:
                gSelfAll[:, bn, int(acBS[k])] += acGAll[:, k]

    # Incoming synapse CSR
    hasSyn = int(synSrc.shape[0]) > 0
    synInLists: List[List[Tuple[int, float]]] = [[] for _ in range(kCount)]
    if hasSyn:
        for e in range(synSrc.shape[0]):
            synInLists[int(synDst[e])].append((int(synSrc[e]), float(synW[e])))
    synInOff = np.zeros(kCount + 1, dtype=np.int32)
    synSrcL: List[int] = []
    synWL: List[float] = []
    for i in range(kCount):
        for sN, wV in synInLists[i]:
            synSrcL.append(sN)
            synWL.append(wV)
        synInOff[i + 1] = len(synSrcL)
    synInSrc = np.array(synSrcL if synSrcL else [0], dtype=np.int32)
    synInW = np.array(synWL if synWL else [0.0], dtype=np.float64)

    uniformCmat = bool(
        np.all(cMatAll == cMatAll[0:1, 0:1]) and np.all(cVddAll == cVddAll[0:1, 0:1])
    )
    sp0 = bool(_isLarshSparseCmatNb(cMatAll[0, 0]))

    nmosCpu = torch.from_numpy(np.ascontiguousarray(nmosP, dtype=np.float64))
    pmosCpu = torch.from_numpy(np.ascontiguousarray(pmosP, dtype=np.float64))
    cmat0Cpu = torch.from_numpy(np.ascontiguousarray(cMatAll[0, 0], dtype=np.float64))
    cvdd0Cpu = torch.from_numpy(np.ascontiguousarray(cVddAll[0, 0], dtype=np.float64))
    gidlCpu = torch.from_numpy(np.ascontiguousarray(gidlP, dtype=np.float64))

    tGridDev = acAnD = acAsD = acBnD = acBsD = acIcD = None
    incOffD = incKD = incNetD = incSgnD = synOffD = synSrcD = synWD = None
    try:
        tGridDev = _toDeviceAsync(np.ascontiguousarray(tGrid, dtype=np.float64), dev, computeS)
        acAnD = _toDeviceAsync(np.ascontiguousarray(acAN if mAc > 0 else np.zeros(1), dtype=np.int32), dev, computeS)
        acAsD = _toDeviceAsync(np.ascontiguousarray(acAS if mAc > 0 else np.zeros(1), dtype=np.int32), dev, computeS)
        acBnD = _toDeviceAsync(np.ascontiguousarray(acBN if mAc > 0 else np.zeros(1), dtype=np.int32), dev, computeS)
        acBsD = _toDeviceAsync(np.ascontiguousarray(acBS if mAc > 0 else np.zeros(1), dtype=np.int32), dev, computeS)
        acIcD = _toDeviceAsync(np.ascontiguousarray(acInvC if mAc > 0 else np.zeros(1), dtype=np.float64), dev, computeS)
        incOffD = _toDeviceAsync(acIncOff, dev, computeS)
        incKD = _toDeviceAsync(acIncK, dev, computeS)
        incNetD = _toDeviceAsync(acIncNet, dev, computeS)
        incSgnD = _toDeviceAsync(acIncSgn, dev, computeS)
        synOffD = _toDeviceAsync(synInOff, dev, computeS)
        synSrcD = _toDeviceAsync(synInSrc, dev, computeS)
        synWD = _toDeviceAsync(synInW, dev, computeS)

        bytesPerRep = (6 * nSteps * kCount + nSteps * max(nAcExt, 1) + 9 * nRec * kCount + 200 * kCount) * 8
        bChunk = _computeVramChunkCells(bCount, bytesPerRep, 64 * 1024 * 1024, devIdx, _vramFraction, minChunk=1)

        yRec = np.empty((bCount, nRec, kCount, 8), dtype=np.float64)
        iRec = np.empty((bCount, nRec, kCount), dtype=np.float64)
        vrcRec = np.empty((bCount, nRec, 0), dtype=np.float64)

        for b0 in range(0, bCount, bChunk):
            b1 = min(b0 + bChunk, bCount)
            bc = b1 - b0
            y0D = extD = blD = wlD = vbD = vdD = dvdD = None
            cmD = ciD = cvD = mmD = acgD = acvc0D = acextD = gsD = None
            yStD = vcStD = yRecD = iRecD = None
            try:
                y0D = _toDeviceAsync(np.ascontiguousarray(y0All[b0:b1], dtype=np.float64), dev, computeS)
                extD = _toDeviceAsync(np.ascontiguousarray(extStimAll[b0:b1], dtype=np.float64), dev, computeS)
                blD = _toDeviceAsync(np.ascontiguousarray(vBlAll[b0:b1], dtype=np.float64), dev, computeS)
                wlD = _toDeviceAsync(np.ascontiguousarray(vWlAll[b0:b1], dtype=np.float64), dev, computeS)
                vbD = _toDeviceAsync(np.ascontiguousarray(vBiasAll[b0:b1], dtype=np.float64), dev, computeS)
                vdD = _toDeviceAsync(np.ascontiguousarray(vddAll[b0:b1], dtype=np.float64), dev, computeS)
                dvdD = _toDeviceAsync(np.ascontiguousarray(dvddDtAll[b0:b1], dtype=np.float64), dev, computeS)
                cmD = _toDeviceAsync(np.ascontiguousarray(cMatAll[b0:b1], dtype=np.float64), dev, computeS)
                ciD = _toDeviceAsync(np.ascontiguousarray(cInvAll[b0:b1], dtype=np.float64), dev, computeS)
                cvD = _toDeviceAsync(np.ascontiguousarray(cVddAll[b0:b1], dtype=np.float64), dev, computeS)
                mmD = _toDeviceAsync(np.ascontiguousarray(mismatchAll[b0:b1], dtype=np.float64), dev, computeS)
                acgD = _toDeviceAsync(np.ascontiguousarray(acGAll[b0:b1] if mAc > 0 else np.zeros((bc, 1)), dtype=np.float64), dev, computeS)
                acvc0D = _toDeviceAsync(np.ascontiguousarray(acVc0All[b0:b1] if mAc > 0 else np.zeros((bc, 1)), dtype=np.float64), dev, computeS)
                acextD = _toDeviceAsync(
                    np.ascontiguousarray(acExtAll[b0:b1] if nAcExt > 0 else np.zeros((bc, 1, 1)), dtype=np.float64),
                    dev, computeS,
                )
                gsD = _toDeviceAsync(np.ascontiguousarray(gSelfAll[b0:b1], dtype=np.float64), dev, computeS)

                with torch.cuda.device(dev):
                    yStD = torch.empty((bc, kCount, 8), dtype=torch.float64, device=dev)
                    vcStD = torch.empty((bc, max(mAc, 1)), dtype=torch.float64, device=dev)
                    yRecD = torch.empty((bc, nRec, kCount, 8), dtype=torch.float64, device=dev)
                    iRecD = torch.empty((bc, nRec, kCount), dtype=torch.float64, device=dev)

                rateKey = ("trbdf2_cpl", devIdx, pm, kCount, (bc + 7) // 8)

                def _launchSlice(stA: int, stB: int, bcCur: int = bc) -> None:
                    ext.runTrbdf2CoupledReplicasChunk(
                        pm, bcCur, kCount, mAc, nAcExt,
                        int(stA), int(stB), nSteps, nRec, stride,
                        bool(dynamicDram), bool(uniformCmat),
                        y0D, tGridDev, extD, blD, wlD, vbD, vdD, dvdD,
                        nmosCpu, pmosCpu, cmat0Cpu, cvdd0Cpu, gidlCpu,
                        float(vt), float(gLeakDram), float(cRingOdCoeff),
                        float(cTriodeP), float(cTriodeN), float(cInvP), float(cInvN),
                        bool(sp0), bool(hasGidl),
                        cmD, ciD, cvD, mmD, bool(hasMm),
                        acAnD, acAsD, acBnD, acBsD, acgD, acIcD, acvc0D, acextD,
                        incOffD, incKD, incNetD, incSgnD, gsD,
                        synOffD, synSrcD, synWD, bool(hasSyn),
                        yStD, vcStD, yRecD, iRecD,
                        int(computeS.cuda_stream),
                    )

                _runTdrChunked(nSteps - 1, _launchSlice, dev, computeS, rateKey)
                computeS.synchronize()

                yNp = yRecD.cpu().numpy()
                iNp = iRecD.cpu().numpy()
                if not (np.all(np.isfinite(yNp)) and np.all(np.isfinite(iNp))):
                    raise FloatingPointError("Non-finite value encountered in GPU coupled TR-BDF2 output.")
                yRec[b0:b1] = yNp
                iRec[b0:b1] = iNp
            finally:
                try:
                    computeS.synchronize()
                except Exception:
                    pass
                del y0D, extD, blD, wlD, vbD, vdD, dvdD
                del cmD, ciD, cvD, mmD, acgD, acvc0D, acextD, gsD
                del yStD, vcStD, yRecD, iRecD

        recordBackendUsed("gpu")
        return tRec, yRec, iRec, vrcRec
    finally:
        del tGridDev, acAnD, acAsD, acBnD, acBsD, acIcD
        del incOffD, incKD, incNetD, incSgnD, synOffD, synSrcD, synWD
        _trimReservedVram(devIdx)
