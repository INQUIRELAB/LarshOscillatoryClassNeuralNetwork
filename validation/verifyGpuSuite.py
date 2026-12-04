#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Verification suite for the larshNeuron optional GPU backend:
  Gate 1: Silent import and lazy discovery (no eager torch import on small CPU run;
          optional separate CPU-only interpreter check via LARSH_CPU_PYTHON).
  Gate 2: Edge-case metrics regression (testMetricsEdgeCases.py, 5/5).
  Gate 3: Strict FP64 GPU (precMode=0) parity across Mod-6, FM-rate, RK4, and TR-BDF2.
  Gate 4: VRAM cleanup and subprocess exit latency across all GPU kernel families.
  Gate 5: Default auto-dispatch threshold routing (CPU for tiny, GPU for large batches).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Dict, Optional

validationDir = os.path.dirname(os.path.abspath(__file__))
repoRoot = os.path.dirname(validationDir)

pyGpu = sys.executable
pyCpuFallback = os.environ.get("LARSH_CPU_PYTHON", "")


def _runSub(
    pyExe: str,
    code: str,
    envExtra: Optional[Dict[str, str]] = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if envExtra:
        env.update(envExtra)
    return subprocess.run(
        [pyExe, "-u", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def _gpuReadyInSubprocess() -> bool:
    code = (
        f"import sys; sys.path.insert(0, {repoRoot!r}); "
        "import larshNeuron as ln; print('1' if ln.isGpuAvailable() else '0')"
    )
    p = _runSub(pyGpu, code, timeout=60)
    return p.returncode == 0 and p.stdout.strip().endswith("1")


def gate1SilentImport() -> None:
    print("GATE 1: Silent Import & Lazy Discovery", flush=True)

    codeSilent = f"""
import sys
sys.path.insert(0, {repoRoot!r})
import larshNeuron as ln
assert "torch" not in sys.modules, "torch imported eagerly on library import"
c = ln.Circuit(process="16nmFINFET", vdd=0.90)
c.addStimulus("s0", 0.70)
c.addNeuron("N0", inp="s0", out="o0", vDram=0.72, vbias=0.50)
_ = c.simulate(tStop=0.2e-9, dt=0.25e-12, method="trbdf2", backend="numba", parallel=False)
assert "torch" not in sys.modules, "torch imported on small non-GPU simulation"
assert ln.getLastRunBackend() == "cpu"
"""
    p = _runSub(pyGpu, codeSilent)
    assert p.returncode == 0, f"Gate 1A failed (rc={p.returncode}):\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}"
    assert len(p.stdout) == 0 and len(p.stderr) == 0, (
        f"Gate 1A emitted output: stdout={p.stdout!r}, stderr={p.stderr!r}"
    )
    print("  [PASS] 1A: Silent import + small CPU run emitted 0 bytes and no eager torch import.", flush=True)

    if pyCpuFallback and os.path.isfile(pyCpuFallback) and os.path.normcase(pyCpuFallback) != os.path.normcase(pyGpu):
        codeCpuEnv = f"""
import sys
sys.path.insert(0, {repoRoot!r})
import larshNeuron as ln
assert ln.isGpuAvailable() is False
assert ln.getActiveBackend() == "cpu"
c = ln.Circuit(process="16nmFINFET", vdd=0.90)
c.addStimulus("s0", 0.70)
c.addNeuron("N0", inp="s0", out="o0", vDram=0.72, vbias=0.50)
_ = c.simulate(tStop=0.2e-9, dt=0.25e-12, method="trbdf2", backend="numba", parallel=False)
assert ln.getLastRunBackend() == "cpu"
"""
        p2 = _runSub(pyCpuFallback, codeCpuEnv)
        assert p2.returncode == 0, f"Gate 1B failed (rc={p2.returncode}):\nSTDOUT:{p2.stdout}\nSTDERR:{p2.stderr}"
        assert len(p2.stdout) == 0 and len(p2.stderr) == 0, (
            f"Gate 1B emitted output: stdout={p2.stdout!r}, stderr={p2.stderr!r}"
        )
        print("  [PASS] 1B: Optional CPU-only interpreter silently selected cpu with 0 bytes output.", flush=True)


def gate2MetricsEdgeCases() -> None:
    print("\nGATE 2: Metrics Edge Cases (5/5)", flush=True)
    testScript = os.path.join(validationDir, "testMetricsEdgeCases.py")
    p = subprocess.run([pyGpu, testScript], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, f"Gate 2 failed:\n{p.stdout}\n{p.stderr}"
    lines = [lnStr.strip() for lnStr in p.stdout.splitlines() if lnStr.strip()]
    print(f"  [PASS] {lines[-1] if lines else 'OK'}", flush=True)


def gate3Fp64GpuParity() -> None:
    print("\nGATE 3: Strict FP64 GPU Parity (precMode=0)", flush=True)
    codeFp64 = f"""
import sys, json, numpy as np
sys.path.insert(0, {repoRoot!r})
import larshNeuron as ln
from larshNeuron.core import primitives as lp

rng = np.random.default_rng(123)
diffs = {{}}

# FM-rate FP64 including subthreshold cells (minSwing=0.10 V)
zMat = rng.uniform(-2.2, 2.2, size=(16, 16))
ln.setComputeDevice("cpu")
rFmC = lp.larshFmRateActivationOde(zMat, vdd=0.90)
ln.setComputeDevice("gpu", precMode=0)
rFmG = lp.larshFmRateActivationOde(zMat, vdd=0.90)
assert ln.getLastRunBackend() == "gpu"
diffs["fmRateFp64Ghz"] = float(np.max(np.abs(rFmC["ratesGhz"] - rFmG["ratesGhz"])))
assert diffs["fmRateFp64Ghz"] < 1.0e-10, f"FM-rate FP64 drift: {{diffs['fmRateFp64Ghz']}}"

# Mod-6 26T differential FP64
xMat = rng.uniform(-0.8, 0.8, size=(8, 16))
wMat = rng.uniform(-0.8, 0.8, size=(8, 16))
ln.setComputeDevice("cpu")
rM6C = lp.larshMod6DotBatchOde(xMat, wMat, vdd=0.90, differential26t=True, tWinScale=0.5)
ln.setComputeDevice("gpu", precMode=0)
rM6G = lp.larshMod6DotBatchOde(xMat, wMat, vdd=0.90, differential26t=True, tWinScale=0.5)
assert ln.getLastRunBackend() == "gpu"
diffs["mod6Fp64Y"] = float(np.max(np.abs(rM6C["y"] - rM6G["y"])))
assert diffs["mod6Fp64Y"] < 1.0e-10, f"Mod-6 FP64 drift: {{diffs['mod6Fp64Y']}}"

# Independent RK4 and TR-BDF2 FP64
for meth, dtS in (("rk4", 0.20e-12), ("trbdf2", 0.50e-12)):
    c = ln.Circuit(process="16nmFINFET", vdd=0.90, dynamicDram=True)
    for i, vs in enumerate(np.linspace(0.35, 0.85, 32)):
        c.addStimulus(f"s{{i}}", float(vs))
        c.addNeuron(f"N{{i}}", inp=f"s{{i}}", out=f"o{{i}}", vDram=0.72, vbias=0.50, vWl=1.15, vBl=0.72)
    ln.setComputeDevice("cpu")
    rc = c.simulate(tStop=1.2e-9, dt=dtS, method=meth, parallel=True, recordStride=4)
    ln.setComputeDevice("gpu", precMode=0)
    rg = c.simulate(tStop=1.2e-9, dt=dtS, method=meth, parallel=True, recordStride=4)
    assert ln.getLastRunBackend() == "gpu"
    dv = float(np.max(np.abs(rc.y - rg.y)))
    diffs[f"{{meth}}IndFp64V"] = dv
    assert dv < 1.0e-9, f"{{meth}} FP64 drift: {{dv}}"

ln.clearGpuCache()
print("JSON_RESULT:" + json.dumps(diffs))
"""
    pFp64 = _runSub(pyGpu, codeFp64)
    assert pFp64.returncode == 0, f"Gate 3 (FP64 GPU) failed:\n{pFp64.stdout}\n{pFp64.stderr}"
    resFp64 = json.loads([s for s in pFp64.stdout.splitlines() if s.startswith("JSON_RESULT:")][-1][12:])
    print(f"  [PASS] Strict FP64 GPU parity: {resFp64}", flush=True)


def gate4VramHygieneAndCleanExit() -> None:
    print("\nGATE 4: VRAM Cleanup & Subprocess Kernel Teardown", flush=True)
    codeTeardown = f"""
import sys, time, numpy as np
sys.path.insert(0, {repoRoot!r})
import larshNeuron as ln
from larshNeuron.core import primitives as lp

rng = np.random.default_rng(7)
ln.setComputeDevice("gpu", precMode=2)

_ = lp.larshMod6DotBatchOde(
    rng.uniform(-0.7, 0.7, (16, 16)),
    rng.uniform(-0.7, 0.7, (16, 16)),
    vdd=0.90,
    differential26t=True,
    tWinScale=0.5,
)
assert ln.getLastRunBackend() == "gpu"

_ = lp.larshFmRateActivationOde(rng.uniform(-1.5, 1.5, (16, 16)), vdd=0.75)
assert ln.getLastRunBackend() == "gpu"

c = ln.Circuit(process="16nmFINFET", vdd=0.90)
for i in range(64):
    c.addStimulus(f"s{{i}}", float(0.4 + 0.006 * i))
    c.addNeuron(f"N{{i}}", inp=f"s{{i}}", out=f"o{{i}}", vDram=0.72, vbias=0.50)
_ = c.simulate(tStop=0.6e-9, dt=0.20e-12, method="rk4", parallel=True, recordStride=4)
assert ln.getLastRunBackend() == "gpu"
_ = c.simulate(tStop=0.6e-9, dt=0.50e-12, method="trbdf2", parallel=True, recordStride=4)
assert ln.getLastRunBackend() == "gpu"

_ = lp.larshIsingMrfDenoiseOde(rng.choice([-1.0, 1.0], size=(2, 8, 8)), mode="annealed", tStopNs=2.2)
assert ln.getLastRunBackend() == "gpu"

ln.clearGpuCache()
idle = ln.verifyGpuIdle()
assert idle["streamsIdle"] is True, f"Streams still busy: {{idle}}"
assert idle["memoryAllocatedBytes"] == 0, f"VRAM leak (allocated): {{idle}}"
assert idle["memoryReservedBytes"] == 0, f"VRAM leak (reserved): {{idle}}"
assert idle["cachedConstTensors"] == 0, f"Cached const tensors remain: {{idle}}"
print(f"DONE_MARKER:{{time.perf_counter():.6f}}", flush=True)
"""
    proc = subprocess.Popen(
        [pyGpu, "-u", "-c", codeTeardown],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    tMarker = None
    outLines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        outLines.append(line.strip())
        if line.startswith("DONE_MARKER:"):
            tMarker = time.perf_counter()
    rc = proc.wait(timeout=30)
    tExited = time.perf_counter()
    errTxt = proc.stderr.read() if proc.stderr else ""
    assert rc == 0, f"Gate 4 subprocess failed (rc={rc}):\nSTDOUT:{outLines}\nSTDERR:{errTxt}"
    assert tMarker is not None, f"Gate 4 missing DONE_MARKER:\nSTDOUT:{outLines}\nSTDERR:{errTxt}"
    teardownS = tExited - tMarker
    assert teardownS < 5.0, f"Subprocess hung on GPU teardown: {teardownS:.2f}s"
    print(
        f"  [PASS] Gate 4: All 5 GPU kernels released cleanly | allocated=0B, reserved=0B, "
        f"streamsIdle=True | exit latency={teardownS * 1000:.1f} ms (rc=0).",
        flush=True,
    )


def gate5DefaultAutoDispatch() -> None:
    print("\nGATE 5: Default Auto-GPU Dispatch Routing", flush=True)
    codeDefault = f"""
import sys, numpy as np
sys.path.insert(0, {repoRoot!r})
import larshNeuron as ln
from larshNeuron.core import primitives as lp

assert ln.isGpuAvailable() is True
assert ln.getActiveBackend() == "gpu"

rng = np.random.default_rng(9)
rSm = lp.larshMod6DotBatchOde(
    rng.uniform(-0.5, 0.5, (2, 16)),
    rng.uniform(-0.5, 0.5, (2, 16)),
    vdd=0.90,
    tWinScale=0.5,
)
assert ln.getLastRunBackend() == "cpu" and rSm["y"].shape == (2, 2)

# Eligible Mod-6 batch (512 cells >= 384) routes to GPU
rM6 = lp.larshMod6DotBatchOde(
    rng.uniform(-0.5, 0.5, (16, 16)),
    rng.uniform(-0.5, 0.5, (16, 16)),
    vdd=0.90,
    differential26t=True,
    tWinScale=0.5,
)
assert ln.getLastRunBackend() == "gpu" and rM6["y"].shape == (16, 16)

# Eligible FM-rate batch (512 cells >= 256) routes to GPU
rFm = lp.larshFmRateActivationOde(rng.uniform(-1.0, 1.0, (32, 16)), vdd=0.75)
assert ln.getLastRunBackend() == "gpu" and rFm["ratesGhz"].shape == (32, 16)

ln.clearGpuCache()
idle = ln.verifyGpuIdle()
assert idle["streamsIdle"] and idle["memoryAllocatedBytes"] == 0 and idle["memoryReservedBytes"] == 0
print("DEFAULT_AUTO_DISPATCH_OK")
"""
    p = _runSub(pyGpu, codeDefault)
    assert p.returncode == 0 and "DEFAULT_AUTO_DISPATCH_OK" in p.stdout, (
        f"Gate 5 failed:\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}"
    )
    print("  [PASS] Gate 5: Tiny batches routed to CPU, eligible batches routed to GPU, 0B VRAM after cleanup.", flush=True)


def main() -> int:
    t0 = time.perf_counter()
    gate1SilentImport()
    gate2MetricsEdgeCases()
    if _gpuReadyInSubprocess():
        gate3Fp64GpuParity()
        gate4VramHygieneAndCleanExit()
        gate5DefaultAutoDispatch()
        print(f"\nAll 5 GPU verification gates passed in {time.perf_counter() - t0:.1f}s.", flush=True)
    else:
        print("\n[SKIP] Gates 3-5 skipped because no compatible compiled GPU backend is available.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
