#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Backend agreement and performance scaling benchmark for larshNeuron:
  - Verifies numerical agreement between NumPy and Numba backends
  - Measures throughput scaling for N = 1, 16, 64, 256 neurons (2 ns at dt = 0.25 ps)
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import larshNeuron as ln


def runCase(
    nNeurons: int,
    backend: str,
    parallel: bool = False,
    tStop: float = 2.0e-9,
    dt: float = 0.25e-12,
):
    net = ln.Circuit(process="16nmFINFET", vdd=0.90)
    for i in range(nNeurons):
        nd = f"in_{i}"
        net.addStimulus(nd, ln.pulse(0.90, delay=0.2e-9, width=1.6e-9))
        net.addNeuron(
            f"N{i}",
            inp=nd,
            out=f"o_{i}",
            vDram=0.55 + 0.35 * (i / max(1, nNeurons - 1)),
        )
    t0 = time.perf_counter()
    res = net.simulate(tStop=tStop, dt=dt, backend=backend, parallel=parallel, recordStride=4)
    elapsed = time.perf_counter() - t0
    return res, elapsed


def main() -> None:
    runCase(2, "numba", parallel=False, tStop=0.2e-9)
    runCase(2, "numba", parallel=True, tStop=0.2e-9)

    rNp, _ = runCase(4, "numpy", tStop=1.0e-9)
    rNb, _ = runCase(4, "numba", tStop=1.0e-9)
    diffNpNb = float(np.max(np.abs(rNp.y - rNb.y)))
    print(f"[Parity] Max |NumPy - Numba| across all 8 nets = {diffNpNb:.3e} V")
    assert diffNpNb < 1e-10, f"NumPy vs Numba mismatch: {diffNpNb}"

    print("\n[Throughput Benchmark: 2.0 ns transient, dt=0.25 ps (8,000 RK4 steps)]")
    print(
        f"{'nNeurons':>10} | {'NumPy (ms)':>11} | {'Numba 1T (ms)':>13} | "
        f"{'Numba Par (ms)':>14} | {'Speedup vs NP':>13}"
    )
    for n in [1, 16, 64, 256]:
        _, tNp = runCase(n, "numpy")
        _, tNb = runCase(n, "numba", parallel=False)
        _, tNbp = runCase(n, "numba", parallel=True)
        best = min(tNb, tNbp)
        print(
            f"{n:10d} | {tNp * 1e3:11.1f} | {tNb * 1e3:13.1f} | "
            f"{tNbp * 1e3:14.1f} | {tNp / best:12.1f}x"
        )


if __name__ == "__main__":
    main()
