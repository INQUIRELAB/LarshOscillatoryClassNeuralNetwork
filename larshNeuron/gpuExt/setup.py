# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Unified AMD ROCm (HIP) / NVIDIA CUDA PyTorch C++ extension build script
for ``larshNeuron`` (``_larshGpuExt``).

Usage (from inside ``larshNeuron/gpuExt/``):
    python setup.py build_ext --inplace

Environment overrides:
    LARSH_GPU_ARCH   Override target architecture(s), e.g.:
                       - ROCm:  "gfx1201" or "gfx1100;gfx1201" or "all"
                       - CUDA:  "8.9" or "8.9;12.0+PTX" or "all"
                     Default: auto-detects the local GPU architecture.
    MAX_JOBS         Parallel compiler jobs (default: min(cpu_count, 32)).
"""

from __future__ import annotations

import glob
import hashlib
import multiprocessing
import os
import re
import shutil
import subprocess

from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch.utils.cpp_extension


# Permit forward-compatible CUDA toolkits (e.g. CUDA 13.x with PyTorch built on CUDA 12.x)
try:
    _origCheckCudaVersion = torch.utils.cpp_extension._check_cuda_version

    def _lenientCheckCudaVersion(*args, **kwargs):
        try:
            _origCheckCudaVersion(*args, **kwargs)
        except RuntimeError as exc:
            print(f"[_larshGpuExt] Note: permitting CUDA forward compatibility ({str(exc).strip()})")

    torch.utils.cpp_extension._check_cuda_version = _lenientCheckCudaVersion
except Exception:
    pass


if "MAX_JOBS" not in os.environ:
    os.environ["MAX_JOBS"] = str(min(multiprocessing.cpu_count(), 32))

thisDir = os.path.dirname(os.path.abspath(__file__))

isRocm = bool(hasattr(torch, "version") and torch.version.hip is not None)
isCuda = bool(hasattr(torch, "version") and torch.version.cuda is not None and not isRocm)

if not isRocm and not isCuda:
    raise RuntimeError(
        "Installed PyTorch has neither ROCm (HIP) nor CUDA support "
        f"(torch=={torch.__version__}). Install a ROCm or CUDA PyTorch wheel first."
    )


def _getShortPath(path: str | None) -> str | None:
    """Convert Windows paths containing spaces to 8.3 short paths (required by hipcc on Windows)."""
    if not path or os.name != "nt":
        return path
    try:
        import ctypes
        from ctypes import wintypes

        fn = ctypes.windll.kernel32.GetShortPathNameW
        fn.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        fn.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(1024)
        length = fn(path, buf, 1024)
        if length > 0 and os.path.exists(buf.value):
            return buf.value
    except Exception:
        pass
    if "Program Files (x86)" in path:
        cand = path.replace("Program Files (x86)", "PROGRA~2")
        if os.path.exists(cand):
            return cand
    if "Program Files" in path:
        cand = path.replace("Program Files", "PROGRA~1")
        if os.path.exists(cand):
            return cand
    return path


def _detectLocalRocmArchs() -> list[str]:
    found: list[str] = []
    try:
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gcn = getattr(props, "gcnArchName", "") or ""
                base = gcn.split(":")[0].strip().lower()
                if base.startswith("gfx") and base not in found:
                    found.append(base)
    except Exception:
        pass
    if not found and os.name != "nt":
        try:
            infoBin = shutil.which("rocm_agent_enumerator") or shutil.which("rocminfo")
            if infoBin:
                out = subprocess.check_output([infoBin], stderr=subprocess.DEVNULL, text=True, timeout=4)
                for tok in re.findall(r"\bgfx[0-9a-f]{3,4}\b", out.lower()):
                    if tok != "gfx000" and tok not in found:
                        found.append(tok)
        except Exception:
            pass
    return found


def _detectLocalCudaArchs() -> list[str]:
    found: list[str] = []
    try:
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                maj, minV = torch.cuda.get_device_capability(idx)
                tag = f"{maj}.{minV}"
                if tag not in found:
                    found.append(tag)
    except Exception:
        pass
    return found


def _filterSupportedCudaArchs(candidates: list[str]) -> list[str]:
    supported: list[str] = []
    try:
        from torch.utils.cpp_extension import _get_cuda_arch_flags

        for arch in candidates:
            oldVal = os.environ.get("TORCH_CUDA_ARCH_LIST")
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch
            try:
                _get_cuda_arch_flags()
                supported.append(arch)
            except ValueError:
                pass
            finally:
                if oldVal is not None:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = oldVal
                else:
                    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    except Exception:
        return candidates
    return supported


def _findRocmPath() -> str | None:
    for envVar in ("HIP_PATH", "ROCM_PATH", "HIP_DIR", "ROCM_HOME"):
        p = os.environ.get(envVar)
        if p and os.path.exists(p):
            return _getShortPath(os.path.abspath(p))
    if os.name != "nt":
        cands = ["/opt/rocm"]
        if os.path.isdir("/opt"):
            for d in sorted(os.listdir("/opt"), reverse=True):
                if d.startswith("rocm") and os.path.isdir(os.path.join("/opt", d)):
                    p = os.path.join("/opt", d)
                    if p not in cands:
                        cands.append(p)
        for p in cands:
            if os.path.exists(os.path.join(p, "bin", "hipcc")) or os.path.exists(os.path.join(p, "include")):
                return os.path.abspath(p)
        hipccP = shutil.which("hipcc")
        if hipccP:
            prefix = os.path.dirname(os.path.dirname(os.path.abspath(hipccP)))
            if os.path.exists(prefix) and prefix != "/":
                return prefix
        return None
    root = r"C:\PROGRA~1\AMD\ROCm" if os.path.exists(r"C:\PROGRA~1\AMD\ROCm") else r"C:\Program Files\AMD\ROCm"
    if os.path.isdir(root):
        subdirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        subdirs.sort(key=lambda s: [int(x) if x.isdigit() else x for x in s.split(".")], reverse=True)
        for sd in subdirs:
            p = os.path.join(root, sd)
            if os.path.exists(os.path.join(p, "bin", "hipcc.exe")) or os.path.exists(os.path.join(p, "bin", "hipcc")):
                return _getShortPath(p)
    return None


def _findRocmDeviceLibPath(rocmPath: str | None) -> str | None:
    for ev in ("ROCM_DEVICE_LIB_PATH", "DEVICE_LIB_PATH", "HIP_DEVICE_LIB_PATH"):
        p = os.environ.get(ev)
        if p and os.path.exists(os.path.join(p, "ockl.bc")):
            return _getShortPath(os.path.abspath(p))
    if os.name == "nt":
        if rocmPath:
            for c in (
                os.path.join(rocmPath, "lib", "bitcode"),
                os.path.join(rocmPath, "amdgcn", "bitcode"),
                os.path.join(rocmPath, "lib", "amdgcn", "bitcode"),
            ):
                if os.path.exists(os.path.join(c, "ockl.bc")):
                    return _getShortPath(os.path.abspath(c))
        return None
    cands: list[str] = []
    if rocmPath:
        cands.extend([
            os.path.join(rocmPath, "lib", "amdgcn", "bitcode"),
            os.path.join(rocmPath, "amdgcn", "bitcode"),
            os.path.join(rocmPath, "lib", "bitcode"),
        ])
        cands.extend(glob.glob(os.path.join(rocmPath, "lib*", "llvm*", "lib", "clang", "*", "amdgcn", "bitcode")))
        cands.extend(glob.glob(os.path.join(rocmPath, "lib*", "clang", "*", "amdgcn", "bitcode")))
    cands.extend(sorted(glob.glob("/opt/rocm*/lib/amdgcn/bitcode"), reverse=True))
    cands.extend(sorted(glob.glob("/opt/rocm*/amdgcn/bitcode"), reverse=True))
    cands.extend([
        "/usr/lib/x86_64-linux-gnu/amdgcn/bitcode",
        "/usr/lib/amdgcn/bitcode",
        "/usr/lib64/amdgcn/bitcode",
    ])
    for c in cands:
        if os.path.exists(os.path.join(c, "ockl.bc")):
            return os.path.abspath(c)
    return None


def _findCudaHome() -> str | None:
    for ev in ("CUDA_HOME", "CUDA_PATH", "CUDA_DIR"):
        p = os.environ.get(ev)
        if p and os.path.exists(p):
            nv = os.path.join(p, "bin", "nvcc.exe" if os.name == "nt" else "nvcc")
            if os.path.exists(nv) or os.path.exists(os.path.join(p, "include")):
                return _getShortPath(os.path.abspath(p))
    nvccP = shutil.which("nvcc")
    if nvccP:
        prefix = os.path.dirname(os.path.dirname(os.path.abspath(nvccP)))
        if os.path.isdir(prefix):
            return _getShortPath(prefix)
    if os.name == "nt":
        for ev in sorted([k for k in os.environ if k.startswith("CUDA_PATH_V")], reverse=True):
            cand = os.environ[ev]
            if os.path.exists(os.path.join(cand, "bin", "nvcc.exe")):
                return _getShortPath(os.path.abspath(cand))
        for drv in ("C:", "D:", "E:"):
            root = os.path.join(drv, os.sep, "Program Files", "NVIDIA GPU Computing Toolkit", "CUDA")
            if os.path.isdir(root):
                for sd in sorted(os.listdir(root), reverse=True):
                    cand = os.path.join(root, sd)
                    if os.path.exists(os.path.join(cand, "bin", "nvcc.exe")):
                        return _getShortPath(os.path.abspath(cand))
    else:
        for cand in sorted(glob.glob("/usr/local/cuda*") + glob.glob("/opt/cuda*"), reverse=True):
            if os.path.exists(os.path.join(cand, "bin", "nvcc")):
                return os.path.abspath(cand)
    return None


# Configure target GPU architecture(s)
archOverride = os.environ.get("LARSH_GPU_ARCH", "").strip()

if isRocm:
    if archOverride.lower() == "all":
        if os.name == "nt":
            targetArchs = "gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"
        else:
            targetArchs = (
                "gfx906;gfx908;gfx90a;gfx942;gfx1030;gfx1031;gfx1032;"
                "gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"
            )
    elif archOverride:
        targetArchs = archOverride
    elif os.environ.get("PYTORCH_ROCM_ARCH", "").strip():
        targetArchs = os.environ["PYTORCH_ROCM_ARCH"].strip()
    else:
        localRocm = _detectLocalRocmArchs()
        if localRocm:
            targetArchs = ";".join(localRocm)
        else:
            targetArchs = "gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"
    os.environ["PYTORCH_ROCM_ARCH"] = targetArchs
else:
    if archOverride.lower() == "all":
        cands = _filterSupportedCudaArchs(["7.5", "8.0", "8.6", "8.7", "8.9", "9.0", "10.0", "12.0"])
        if cands:
            cands[-1] = cands[-1] + "+PTX"
            targetArchs = ";".join(cands)
        else:
            targetArchs = "8.0;8.6;8.9;9.0+PTX"
    elif archOverride:
        targetArchs = archOverride
    elif os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip():
        targetArchs = os.environ["TORCH_CUDA_ARCH_LIST"].strip()
    else:
        localCuda = _detectLocalCudaArchs()
        if localCuda:
            supported = _filterSupportedCudaArchs(localCuda)
            if supported:
                targetArchs = ";".join(supported)
            else:
                fallback = _filterSupportedCudaArchs(["8.0", "8.6", "8.9", "9.0", "10.0", "12.0"])
                targetArchs = (fallback[-1] + "+PTX") if fallback else "9.0+PTX"
        else:
            cands = _filterSupportedCudaArchs(["7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"])
            if cands:
                cands[-1] = cands[-1] + "+PTX"
                targetArchs = ";".join(cands)
            else:
                targetArchs = "8.0;8.6;8.9;9.0+PTX"
    os.environ["TORCH_CUDA_ARCH_LIST"] = targetArchs

print(
    f"[_larshGpuExt] Runtime={'ROCm/HIP' if isRocm else 'CUDA'} | "
    f"OS={os.name} | Torch={torch.__version__} | TargetArch={targetArchs}"
)

# Configure compiler flags (strict IEEE-754 FP64, no fast-math overrides)
includeDirs: list[str] = [thisDir]
generatedCuPath: str | None = None

if isRocm:
    rocmPath = _findRocmPath()
    if rocmPath and os.path.exists(rocmPath):
        for ev in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH", "HIP_DIR"):
            os.environ[ev] = rocmPath
        for incSub in ("include", os.path.join("include", "hip")):
            incP = os.path.join(rocmPath, incSub).replace("\\", "/")
            if os.path.isdir(incP) and incP not in includeDirs:
                includeDirs.append(incP)
    deviceArgs = [
        "-O3",
        "-std=c++17",
        "-gline-tables-only",
    ]
    if os.name == "nt":
        deviceArgs.extend(["-nohipwrapperinc", "-D_HAS_CMATH_INTRINSICS=0"])
    devLibPath = _findRocmDeviceLibPath(rocmPath)
    if devLibPath:
        deviceArgs.append(f"--rocm-device-lib-path={devLibPath}")
        os.environ["ROCM_DEVICE_LIB_PATH"] = devLibPath
    kernelSrc = "larshGpuKernels.hip"
else:
    # PyTorch BuildExtension routes .cu (not .hip) to nvcc
    kernelSrc = "larshGpuKernels.cu"
    hipP = os.path.join(thisDir, "larshGpuKernels.hip")
    cuP = os.path.join(thisDir, "larshGpuKernels.cu")
    shutil.copyfile(hipP, cuP)
    generatedCuPath = cuP

    cudaHome = _findCudaHome()
    if cudaHome:
        os.environ["CUDA_HOME"] = cudaHome
        os.environ["CUDA_PATH"] = cudaHome
        cudaBin = os.path.join(cudaHome, "bin")
        if os.path.isdir(cudaBin) and cudaBin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cudaBin + os.pathsep + os.environ.get("PATH", "")
        cudaInc = os.path.join(cudaHome, "include").replace("\\", "/")
        if os.path.isdir(cudaInc) and cudaInc not in includeDirs:
            includeDirs.append(cudaInc)

    deviceArgs = [
        "-O3",
        "-std=c++17",
        "-lineinfo",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-diag-suppress",
        "177",
    ]

cxxArgs = ["/O2", "/std:c++17", "/MP"] if os.name == "nt" else ["-O3", "-std=c++17"]

extSources = ["larshGpuBinding.cpp", kernelSrc]
if isRocm and os.name == "nt":
    extSources.append("c10Stub.cpp")

try:
    setup(
        name="_larshGpuExt",
        ext_modules=[
            CUDAExtension(
                name="_larshGpuExt",
                sources=extSources,
                include_dirs=includeDirs,
                extra_compile_args={
                    "cxx": cxxArgs,
                    "nvcc": deviceArgs,
                },
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )

    hasBinary = any(
        f.startswith("_larshGpuExt") and (f.endswith(".pyd") or f.endswith(".so"))
        for f in os.listdir(thisDir)
    )
    if hasBinary:
        archFile = os.path.join(thisDir, ".larsh_gpu_arch")
        with open(archFile, "w", encoding="utf-8") as fh:
            fh.write(f"runtime={'rocm' if isRocm else 'cuda'}\n")
            fh.write(f"archs={targetArchs}\n")
            fh.write(f"torch={torch.__version__}\n")

        hasher = hashlib.sha256()
        for srcName in (
            "larshDeviceMath.cuh",
            "larshGpuKernels.hip",
            "larshGpuBinding.cpp",
            "c10Stub.cpp",
            "setup.py",
        ):
            srcP = os.path.join(thisDir, srcName)
            if os.path.isfile(srcP):
                with open(srcP, "rb") as sf:
                    hasher.update(sf.read())
        hasher.update(str(torch.__version__).encode("utf-8"))
        hasher.update(targetArchs.encode("utf-8"))
        with open(os.path.join(thisDir, ".larsh_gpu_hash"), "w", encoding="utf-8") as fh:
            fh.write(hasher.hexdigest() + "\n")

        for sub in ("build", "_larshGpuExt.egg-info"):
            targetSub = os.path.join(thisDir, sub)
            if os.path.isdir(targetSub):
                shutil.rmtree(targetSub, ignore_errors=True)
        print("[_larshGpuExt] Build succeeded and metadata updated.")
finally:
    if generatedCuPath and os.path.isfile(generatedCuPath):
        try:
            os.remove(generatedCuPath)
        except Exception:
            pass
