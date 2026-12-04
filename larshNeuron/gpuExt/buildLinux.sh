#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
set -euo pipefail

# Linux auto-detect build script for _larshGpuExt.
# Detects PyTorch GPU runtime (ROCm vs CUDA), locates the matching SDK,
# selects the active Python interpreter, and builds in-place inside gpuExt/.

scriptDir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$scriptDir"

# Select active Python interpreter (arg1 > LARSH_PYTHON > VIRTUAL_ENV > CONDA_PREFIX > .venv > PATH)
pythonExec=""
if [[ -n "${1:-}" ]]; then
    pythonExec="$1"
elif [[ -n "${LARSH_PYTHON:-}" ]]; then
    pythonExec="$LARSH_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    pythonExec="${VIRTUAL_ENV}/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    pythonExec="${CONDA_PREFIX}/bin/python"
elif [[ -x "$scriptDir/../../.venv/bin/python" ]]; then
    pythonExec="$scriptDir/../../.venv/bin/python"
elif [[ -x "$scriptDir/../../../.venv/bin/python" ]]; then
    pythonExec="$scriptDir/../../../.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    pythonExec="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    pythonExec="$(command -v python)"
else
    echo "[ERROR] No Python interpreter found." >&2
    exit 1
fi

# Probe whether active PyTorch is ROCm or CUDA
torchRuntime="$("$pythonExec" -c "import torch; print('rocm' if getattr(torch.version, 'hip', None) else ('cuda' if getattr(torch.version, 'cuda', None) else 'cpu'))")"

if [[ "$torchRuntime" == "cpu" ]]; then
    echo "[ERROR] Active Python ($pythonExec) has CPU-only PyTorch. Install ROCm or CUDA PyTorch first." >&2
    exit 1
fi

# Configure matching GPU SDK environment
if [[ "$torchRuntime" == "rocm" ]]; then
    if [[ -z "${HIP_PATH:-}" && -z "${ROCM_PATH:-}" ]]; then
        for cand in /opt/rocm /opt/rocm-* /usr/local/rocm*; do
            if [[ -d "$cand" ]] && { [[ -x "$cand/bin/hipcc" ]] || [[ -d "$cand/include" ]]; }; then
                export ROCM_PATH="$cand"
                export HIP_PATH="$cand"
                export ROCM_HOME="$cand"
                export PATH="$cand/bin:$PATH"
                break
            fi
        done
    fi
else
    if [[ -z "${CUDA_HOME:-}" ]]; then
        for cand in /usr/local/cuda /usr/local/cuda-* /opt/cuda; do
            if [[ -d "$cand" && -x "$cand/bin/nvcc" ]]; then
                export CUDA_HOME="$cand"
                export CUDA_PATH="$cand"
                export PATH="$cand/bin:$PATH"
                break
            fi
        done
    fi
fi

echo "larshNeuron: Building _larshGpuExt ($torchRuntime) via $pythonExec"
"$pythonExec" setup.py build_ext --inplace
echo "[OK] _larshGpuExt built in-place inside $scriptDir"
