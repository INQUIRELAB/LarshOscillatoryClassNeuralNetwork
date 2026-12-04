# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""
Node-based Circuit and neural-layer API for larshNeuron.

Constructs SPICE-like electrical node topologies (single neuron, cascades,
feedback loops, fan-out, shared-bus KCL fan-in, AC/resistive couplers,
passive RC summing nodes, time-varying VDD/Vbias rails, Pelgrom mismatch) and
multi-layer spiking neural networks, compiling into a single contiguous
vectorized ODE system across Numba, NumPy, and PyTorch (CPU / GPU).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .devices import hasNumba, hasTorch
from .metrics import analyzeNeuronWaveform
from .processes import (
    idxV1,
    idxV2,
    idxV3,
    idxVcap,
    idxVtail,
    idxVout,
    idxVsrc,
    idxVvgnd,
    netNames,
    numStates,
    ProcessModel,
    getProcess,
)
from .solvers import (
    solveIndependentBatchNumbaParallel,
    solveRk4Numba,
    solveRk4Numpy,
    solveRk4Torch,
    solveTrbdf2BatchNumbaParallel,
    solveTrbdf2Numba,
    solveTrbdf2Numpy,
    solveTrbdf2ReplicasNumbaParallel,
    solveTrbdf2Torch,
)

WaveformFn = Callable[[np.ndarray], np.ndarray]
StimSpec = Union[float, int, WaveformFn]

def _getGpuBackend():
    """Import optional GPU backend module, returning None when unavailable."""
    try:
        from ..gpuExt import gpuBackend as gb
        return gb
    except ImportError:
        return None


_netNameToIdx: Dict[str, int] = {
    "v1": idxV1, "net1": idxV1, "n1": idxV1,
    "v2": idxV2, "net2": idxV2, "n2": idxV2,
    "v3": idxV3, "net9": idxV3, "n3": idxV3,
    "vvgnd": idxVvgnd, "vgnd": idxVvgnd, "net8": idxVvgnd,
    "vtail": idxVtail, "tail": idxVtail, "net10": idxVtail,
    "vout": idxVout, "out": idxVout, "net26": idxVout,
    "vsrc": idxVsrc, "net15": idxVsrc,
    "vcap": idxVcap, "net4": idxVcap,
}


def _resolveNetIndex(net: Union[str, int]) -> int:
    if isinstance(net, (int, np.integer)):
        idx = int(net)
        if not (0 <= idx < numStates):
            raise ValueError(f"State index must be in 0..{numStates - 1}, got {idx}.")
        return idx
    key = str(net).strip().lower()
    if key not in _netNameToIdx:
        raise KeyError(f"Unknown neuron net {net!r}. Valid names: {list(netNames)}")
    return _netNameToIdx[key]


# Built-in vectorized stimulus waveform generators

def dc(voltage: float) -> WaveformFn:
    """Constant DC voltage source."""
    v = float(voltage)

    def _fn(t: np.ndarray) -> np.ndarray:
        return np.full_like(t, v, dtype=np.float64)

    _fn._dcVal = v  # type: ignore[attr-defined]
    return _fn


def pulse(
    vHigh: float,
    delay: float = 0.0,
    width: float = 10e-9,
    vLow: float = 0.0,
    rise: float = 10e-12,
    fall: float = 10e-12,
    period: Optional[float] = None,
) -> WaveformFn:
    """Trapezoidal voltage pulse matching Spectre ``vsource type=pulse``."""
    vh = float(vHigh)
    vl = float(vLow)
    dly = float(delay)
    w = float(width)
    tr = max(float(rise), 1e-18)
    tf = max(float(fall), 1e-18)
    per = None if period is None else float(period)

    def _fn(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        tau = t - dly
        if per is not None:
            tau = np.where(tau >= 0.0, np.mod(tau, per), tau)
        out = np.full_like(t, vl, dtype=np.float64)
        mR = (tau >= 0.0) & (tau < tr)
        out[mR] = vl + (vh - vl) * (tau[mR] / tr)
        mH = (tau >= tr) & (tau < tr + w)
        out[mH] = vh
        mF = (tau >= tr + w) & (tau < tr + w + tf)
        out[mF] = vh - (vh - vl) * ((tau[mF] - (tr + w)) / tf)
        return out

    return _fn


def ramp(vStart: float, vEnd: float, tStart: float, tEnd: float) -> WaveformFn:
    """Linear voltage ramp clamped at endpoints."""
    vs, ve, ts, te = float(vStart), float(vEnd), float(tStart), float(tEnd)
    dur = max(te - ts, 1e-18)

    def _fn(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        frac = np.clip((t - ts) / dur, 0.0, 1.0)
        return vs + (ve - vs) * frac

    return _fn


def sine(
    vOffset: float,
    vAmp: float,
    freqHz: float,
    delay: float = 0.0,
    phaseRad: float = 0.0,
) -> WaveformFn:
    """Sinusoidal voltage source starting after ``delay``."""
    vo, va, f, dly, ph = float(vOffset), float(vAmp), float(freqHz), float(delay), float(phaseRad)

    def _fn(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return np.where(t >= dly, vo + va * np.sin(2.0 * np.pi * f * (t - dly) + ph), vo)

    return _fn


def _toWaveform(spec: Optional[StimSpec], defaultV: float = 0.0) -> WaveformFn:
    if spec is None:
        return dc(defaultV)
    if callable(spec):
        return spec
    return dc(float(spec))


def _nominalVoltage(spec: StimSpec) -> float:
    if callable(spec):
        return float(np.asarray(spec(np.array([0.0], dtype=np.float64)), dtype=np.float64)[0])
    return float(spec)


# Internal specs and handles

@dataclass
class _NeuronSpec:
    name: str
    inpNode: Optional[str]
    outNode: Optional[str]
    vDram: float
    vdd: float
    vddFn: Optional[WaveformFn]
    vbias: float
    vbiasFn: Optional[WaveformFn]
    vWl: Optional[WaveformFn]
    vBl: Optional[WaveformFn]
    ic: Optional[np.ndarray]


@dataclass
class _AcCouplerSpec:
    aNeuron: Optional[int]    # None => external waveform aWf
    aNet: int
    aWf: Optional[WaveformFn]
    bNeuron: Optional[int]    # None => external waveform bWf
    bNet: int
    bWf: Optional[WaveformFn]
    rOhm: float
    cF: float                 # <= 0 => pure resistor (no blocking cap)
    vc0: Optional[float]


@dataclass
class _RcNodeSpec:
    name: str
    rBiasOhm: Optional[float]
    vRefFn: WaveformFn
    cGndF: float
    v0: Optional[float]


@dataclass
class _RcEdgeSpec:
    dstRc: int
    kind: int                  # 0=neuron, 1=rcNode, 2=external waveform
    srcIdx: int               # neuron idx / rc idx / ext wf idx
    srcNet: int
    cF: float
    rOhm: float


@dataclass
class LayerHandle:
    """Reference handle returned by ``Circuit.addInputLayer`` or ``Circuit.addLayer``."""

    name: str
    size: int
    isInput: bool
    inputNodes: List[str] = field(default_factory=list)
    outputNodes: List[str] = field(default_factory=list)
    neuronNames: List[str] = field(default_factory=list)


# Simulation result container

class SimulationResult:
    """Structured container for transient traces and circuit metrics."""

    def __init__(
        self,
        t: np.ndarray,
        y: np.ndarray,
        iVdd: np.ndarray,
        vStimEff: np.ndarray,
        neuronNames: List[str],
        neuronVdds: np.ndarray,
        nodeToDrivers: Dict[str, List[int]],
        nodeStimTraces: Dict[str, np.ndarray],
        processName: str,
        backend: str,
        vRc: Optional[np.ndarray] = None,
        rcNodeNames: Optional[List[str]] = None,
    ):
        self.t = t
        self.y = y                        # shape (nRec, N, 8)
        self.iVdd = iVdd                  # shape (nRec, N)
        self.vStimEff = vStimEff          # shape (nRec, N)
        self.neuronNames = list(neuronNames)
        self._nameToIdx = {nm: i for i, nm in enumerate(neuronNames)}
        self._neuronVdds = neuronVdds
        self._nodeToDrivers = nodeToDrivers
        self._nodeStimTraces = nodeStimTraces
        self.processName = processName
        self.backend = backend
        self.vRc = vRc if vRc is not None else np.empty((len(t), 0), dtype=np.float64)
        self.rcNodeNames = list(rcNodeNames) if rcNodeNames else []
        self._rcNameToIdx = {nm: i for i, nm in enumerate(self.rcNodeNames)}

    def neuronIndex(self, name: Union[str, int]) -> int:
        if isinstance(name, int):
            return name
        if name not in self._nameToIdx:
            raise KeyError(f"Unknown neuron {name!r}. Available: {self.neuronNames}")
        return self._nameToIdx[name]

    def neuronTraces(self, name: Union[str, int]) -> Dict[str, np.ndarray]:
        """Return dict of all 8 internal net waveforms plus ``t``, ``vStim``, and ``iVdd``."""
        idx = self.neuronIndex(name)
        tr = {"t": self.t, "vStim": self.vStimEff[:, idx], "iVdd": self.iVdd[:, idx]}
        for sIdx, netName in enumerate(netNames):
            tr[netName] = self.y[:, idx, sIdx]
        return tr

    def nodeVoltage(self, nodeName: str) -> np.ndarray:
        """Return the voltage waveform of a named electrical circuit or RC summing node."""
        if nodeName in self._rcNameToIdx:
            return self.vRc[:, self._rcNameToIdx[nodeName]]
        base = self._nodeStimTraces.get(nodeName)
        drivers = self._nodeToDrivers.get(nodeName, [])
        if drivers:
            drvV = np.mean(self.y[:, drivers, idxVout], axis=1)
            return drvV if base is None else (base + drvV)
        if base is not None:
            return base
        raise KeyError(f"Node {nodeName!r} has neither stimulus, RC state, nor driving neurons.")

    def metrics(
        self,
        name: Union[str, int],
        stimGateV: float = 0.05,
        detectOn: str = "vOut",
        hystV: Optional[float] = None,
        minPeriodS: float = 5e-12,
    ) -> Dict[str, float]:
        """Compute min-to-min frequency, EPS, swing, latency, and standby power."""
        idx = self.neuronIndex(name)
        node = detectOn.lower()
        if node in ("vout", "out", "net26"):
            vDetect = None
        elif node in ("v1", "n1", "net1"):
            vDetect = self.y[:, idx, idxV1]
        else:
            raise ValueError(f"detectOn must be 'vOut' or 'v1', got {detectOn!r}.")
        return analyzeNeuronWaveform(
            t=self.t,
            vOut=self.y[:, idx, idxVout],
            iVdd=self.iVdd[:, idx],
            vStim=self.vStimEff[:, idx],
            vdd=float(self._neuronVdds[idx]),
            vCap=self.y[:, idx, idxVcap],
            stimGateV=stimGateV,
            vDetect=vDetect,
            hystV=hystV,
            minPeriodS=minPeriodS,
        )

    def summary(
        self,
        stimGateV: float = 0.05,
        detectOn: str = "vOut",
        hystV: Optional[float] = None,
        minPeriodS: float = 5e-12,
    ) -> Dict[str, Dict[str, float]]:
        """Return metrics dictionary for all neurons in the circuit."""
        return {
            nm: self.metrics(
                nm,
                stimGateV=stimGateV,
                detectOn=detectOn,
                hystV=hystV,
                minPeriodS=minPeriodS,
            )
            for nm in self.neuronNames
        }


# Circuit and neural-layer builder

class Circuit:
    """
    Unified node-level circuit & neural-layer builder for Larsh Neurons.
    """

    def __init__(
        self,
        process: Union[str, ProcessModel] = "16nmFINFET",
        vdd: Optional[StimSpec] = None,
        vbias: Optional[StimSpec] = None,
        dynamicDram: bool = False,
        quiescentIc: bool = True,
        enableGidl: bool = True,
    ):
        self.process: ProcessModel = getProcess(process) if isinstance(process, str) else process
        if vdd is None:
            self.vddDefault: float = self.process.vddNominal
            self.vddDefaultFn: Optional[WaveformFn] = None
        elif callable(vdd):
            self.vddDefault = _nominalVoltage(vdd)
            self.vddDefaultFn = vdd
        else:
            self.vddDefault = float(vdd)
            self.vddDefaultFn = None

        if vbias is None:
            self.vbiasDefault: Optional[float] = None
            self.vbiasDefaultFn: Optional[WaveformFn] = None
        elif callable(vbias):
            self.vbiasDefault = _nominalVoltage(vbias)
            self.vbiasDefaultFn = vbias
        else:
            self.vbiasDefault = float(vbias)
            self.vbiasDefaultFn = None

        self.dynamicDram: bool = bool(dynamicDram)
        self.quiescentIc: bool = bool(quiescentIc)
        self.enableGidl: bool = bool(enableGidl)

        self._nodes: set[str] = set()
        self._nodeStimuli: Dict[str, WaveformFn] = {}
        self._neurons: List[_NeuronSpec] = []
        self._neuronNameToIdx: Dict[str, int] = {}
        self._extraSynapses: List[Tuple[int, int, float]] = []
        self._layers: Dict[str, LayerHandle] = {}

        # Passive network specs & Pelgrom mismatch
        self._acCouplers: List[_AcCouplerSpec] = []
        self._rcNodes: List[_RcNodeSpec] = []
        self._rcNameToIdx: Dict[str, int] = {}
        self._rcEdges: List[_RcEdgeSpec] = []
        self._rcExtWfs: List[WaveformFn] = []
        self._neuronRcBinds: Dict[int, int] = {}
        self._mismatch: Optional[np.ndarray] = None

    def addNode(self, name: str) -> str:
        """Declare a named electrical circuit node."""
        self._nodes.add(name)
        return name

    def addStimulus(self, node: str, waveform: StimSpec) -> str:
        """Attach an external voltage source (DC float or waveform callable) to a node."""
        self._nodes.add(node)
        self._nodeStimuli[node] = _toWaveform(waveform)
        return node

    def addNeuron(
        self,
        name: Optional[str] = None,
        inp: Optional[str] = None,
        out: Optional[str] = None,
        vDram: float = 0.80,
        vdd: Optional[StimSpec] = None,
        vbias: Optional[StimSpec] = None,
        vWl: Optional[StimSpec] = None,
        vBl: Optional[StimSpec] = None,
        ic: Optional[Sequence[float]] = None,
    ) -> str:
        """Add a single 13T+1C DRAM-weighted Larsh Neuron between ``inp`` and ``out`` nodes."""
        if name is None:
            name = f"N{len(self._neurons)}"
        if name in self._neuronNameToIdx:
            raise ValueError(f"Duplicate neuron name: {name!r}")

        if vdd is None:
            vddVal = self.vddDefault
            vddFn = self.vddDefaultFn
        elif callable(vdd):
            vddVal = _nominalVoltage(vdd)
            vddFn = vdd
        else:
            vddVal = float(vdd)
            vddFn = None

        if vbias is not None:
            if callable(vbias):
                vbVal = _nominalVoltage(vbias)
                vbFn = vbias
            else:
                vbVal = float(vbias)
                vbFn = None
        elif self.vbiasDefault is not None:
            vbVal = self.vbiasDefault
            vbFn = self.vbiasDefaultFn
        else:
            vbVal = self.process.parasitics.vbiasRatio * vddVal
            vbFn = None

        if inp is not None:
            self._nodes.add(inp)
        if out is not None:
            self._nodes.add(out)

        wlFn = None if vWl is None else _toWaveform(vWl)
        blFn = None if vBl is None else _toWaveform(vBl)
        icArr = None if ic is None else np.asarray(ic, dtype=np.float64)

        spec = _NeuronSpec(
            name=name,
            inpNode=inp,
            outNode=out,
            vDram=float(vDram),
            vdd=vddVal,
            vddFn=vddFn,
            vbias=vbVal,
            vbiasFn=vbFn,
            vWl=wlFn,
            vBl=blFn,
            ic=icArr,
        )
        self._neuronNameToIdx[name] = len(self._neurons)
        self._neurons.append(spec)
        return name

    def _resolveNeuron(self, neuron: Union[str, int]) -> int:
        if isinstance(neuron, (int, np.integer)):
            idx = int(neuron)
            if not (0 <= idx < len(self._neurons)):
                raise IndexError(f"Neuron index {idx} out of range (N={len(self._neurons)}).")
            return idx
        if neuron not in self._neuronNameToIdx:
            raise KeyError(f"Unknown neuron {neuron!r}.")
        return self._neuronNameToIdx[neuron]

    def setVddWaveform(self, waveform: StimSpec, neuron: Optional[Union[str, int]] = None) -> None:
        """Assign a scalar or time-varying VDD(t) waveform to one neuron or all neurons."""
        wf = waveform if callable(waveform) else None
        nom = _nominalVoltage(waveform)
        if neuron is None:
            self.vddDefault = nom
            self.vddDefaultFn = wf
            for n in self._neurons:
                n.vdd = nom
                n.vddFn = wf
        else:
            n = self._neurons[self._resolveNeuron(neuron)]
            n.vdd = nom
            n.vddFn = wf

    def setVbiasWaveform(self, waveform: StimSpec, neuron: Optional[Union[str, int]] = None) -> None:
        """Assign a scalar or time-varying Vbias(t) waveform to one neuron or all neurons."""
        wf = waveform if callable(waveform) else None
        nom = _nominalVoltage(waveform)
        if neuron is None:
            self.vbiasDefault = nom
            self.vbiasDefaultFn = wf
            for n in self._neurons:
                n.vbias = nom
                n.vbiasFn = wf
        else:
            n = self._neurons[self._resolveNeuron(neuron)]
            n.vbias = nom
            n.vbiasFn = wf

    # Passive AC/resistive couplers and RC summing nodes

    def addAcCoupler(
        self,
        aNeuron: Union[str, int],
        aNet: Union[str, int],
        bNeuron: Union[str, int],
        bNet: Union[str, int],
        rOhm: float,
        cF: float = 0.0,
        vc0: Optional[float] = None,
    ) -> int:
        """
        Connect two internal neuron nets through a passive series (R, C) branch.
        If ``cF <= 0``, acts as a pure resistor ``rOhm`` (e.g., ring resistive coupling on ``v1``).
        If ``cF > 0``, blocks DC with initial cap voltage ``vc0`` (defaults to DC-blocked ``Va(0)-Vb(0)``).
        """
        an = self._resolveNeuron(aNeuron)
        bn = self._resolveNeuron(bNeuron)
        asI = _resolveNetIndex(aNet)
        bsI = _resolveNetIndex(bNet)
        self._acCouplers.append(
            _AcCouplerSpec(an, asI, None, bn, bsI, None, float(rOhm), float(cF), vc0)
        )
        return len(self._acCouplers) - 1

    def addAcInjection(
        self,
        neuron: Union[str, int],
        net: Union[str, int],
        waveform: StimSpec,
        rOhm: float,
        cF: float = 0.0,
        vc0: Optional[float] = None,
    ) -> int:
        """Inject an external voltage source into a neuron net through series ``(rOhm, cF)``."""
        bn = self._resolveNeuron(neuron)
        bsI = _resolveNetIndex(net)
        self._acCouplers.append(
            _AcCouplerSpec(None, -1, _toWaveform(waveform), bn, bsI, None, float(rOhm), float(cF), vc0)
        )
        return len(self._acCouplers) - 1

    def addAcShunt(
        self,
        neuron: Union[str, int],
        net: Union[str, int],
        rOhm: float,
        vRef: StimSpec = 0.0,
        cF: float = 0.0,
        vc0: Optional[float] = None,
    ) -> int:
        """Shunt a neuron net to reference voltage ``vRef`` through ``(rOhm, cF)``."""
        an = self._resolveNeuron(neuron)
        asI = _resolveNetIndex(net)
        self._acCouplers.append(
            _AcCouplerSpec(an, asI, None, None, -1, _toWaveform(vRef), float(rOhm), float(cF), vc0)
        )
        return len(self._acCouplers) - 1

    def addRcNode(
        self,
        name: str,
        rBiasOhm: Optional[float] = 100e3,
        vRef: StimSpec = 0.0,
        cGndF: float = 0.0,
        v0: Optional[float] = None,
    ) -> str:
        """Declare a passive RC summing node (e.g., capacitive synapse bus or resistive T-summer)."""
        if name in self._rcNameToIdx:
            raise ValueError(f"Duplicate RC node name: {name!r}")
        self._nodes.add(name)
        idx = len(self._rcNodes)
        self._rcNameToIdx[name] = idx
        rb = None if (rBiasOhm is None or not np.isfinite(rBiasOhm) or rBiasOhm <= 0.0) else float(rBiasOhm)
        self._rcNodes.append(_RcNodeSpec(name, rb, _toWaveform(vRef), float(cGndF), v0))
        return name

    def connectToRc(
        self,
        src: Union[str, int, StimSpec],
        rcNode: str,
        cF: float = 0.0,
        rOhm: float = 0.0,
        srcNet: Union[str, int] = "vOut",
    ) -> None:
        """
        Connect a neuron net, another RC node, or an external waveform into ``rcNode``.
        Pass ``cF > 0`` (with ``rOhm = 0``) for exact pure-capacitive coupling (e.g., 2.5 fF / 14 fF),
        or ``rOhm > 0`` (with ``cF = 0``) for resistive summing with exact driver back-loading.
        """
        if rcNode not in self._rcNameToIdx:
            raise KeyError(f"Unknown RC node {rcNode!r}. Call addRcNode first.")
        dstRc = self._rcNameToIdx[rcNode]
        if cF > 0.0 and rOhm > 0.0:
            raise ValueError("Specify either pure capacitive (cF > 0) or resistive (rOhm > 0) edge on an RC node.")
        if cF <= 0.0 and rOhm <= 0.0:
            raise ValueError("Either cF > 0 or rOhm > 0 must be provided.")

        if isinstance(src, str) and src in self._rcNameToIdx:
            srcRc = self._rcNameToIdx[src]
            if cF > 0.0 and srcRc >= dstRc:
                raise ValueError(
                    f"Pure-C RC edge {src!r} -> {rcNode!r} requires upstream RC node to be declared before downstream."
                )
            self._rcEdges.append(_RcEdgeSpec(dstRc, 1, srcRc, 0, float(cF), float(rOhm)))
        elif (isinstance(src, str) and src in self._neuronNameToIdx) or isinstance(src, (int, np.integer)):
            sn = self._resolveNeuron(src)
            ss = _resolveNetIndex(srcNet)
            self._rcEdges.append(_RcEdgeSpec(dstRc, 0, sn, ss, float(cF), float(rOhm)))
        else:
            extIdx = len(self._rcExtWfs)
            self._rcExtWfs.append(_toWaveform(src))
            self._rcEdges.append(_RcEdgeSpec(dstRc, 2, extIdx, 0, float(cF), float(rOhm)))

    def bindRcToNeuron(self, rcNode: str, neuron: Union[str, int]) -> None:
        """Deliver passive RC node voltage onto ``neuron``'s M10 stimulus gate."""
        if rcNode not in self._rcNameToIdx:
            raise KeyError(f"Unknown RC node {rcNode!r}.")
        self._neuronRcBinds[self._resolveNeuron(neuron)] = self._rcNameToIdx[rcNode]

    # Per-neuron Pelgrom local process mismatch

    def applyPelgromMismatch(
        self,
        seed: Optional[int] = None,
        sigmaVth: Optional[float] = None,
        sigmaBeta: Optional[float] = None,
        neurons: Optional[Sequence[Union[str, int]]] = None,
    ) -> np.ndarray:
        """
        Sample physically scaled 16nm FinFET Pelgrom local device mismatch per neuron:
          [dvthRn, dvthRp, dvthM10, dvthM12, dvthBuf, dvthM11, dbetaM10, dbetaM12].
        Returns the [N, 8] mismatch array attached to this circuit.
        """
        N = len(self._neurons)
        if N == 0:
            raise ValueError("Add neurons before applying Pelgrom mismatch.")
        sv = self.process.parasitics.pelgromSigmaVth if sigmaVth is None else float(sigmaVth)
        sb = self.process.parasitics.pelgromSigmaBeta if sigmaBeta is None else float(sigmaBeta)
        rng = np.random.default_rng(seed)

        mm = np.zeros((N, 8), dtype=np.float64) if self._mismatch is None else self._mismatch.copy()
        if mm.shape[0] != N:
            mm = np.zeros((N, 8), dtype=np.float64)

        targets = list(range(N)) if neurons is None else [self._resolveNeuron(x) for x in neurons]
        m = len(targets)
        invS3 = 1.0 / np.sqrt(3.0)
        invS2 = 1.0 / np.sqrt(2.0)

        mm[targets, 0] = rng.normal(0.0, sv * invS3, size=m)   # ring NMOS 3-stage avg
        mm[targets, 1] = rng.normal(0.0, sv * invS3, size=m)   # ring PMOS 3-stage avg
        mm[targets, 2] = rng.normal(0.0, sv, size=m)            # M10 stimulus stacked tail
        mm[targets, 3] = rng.normal(0.0, sv, size=m)            # M12 weight stacked tail
        mm[targets, 4] = rng.normal(0.0, sv * invS2, size=m)   # output buffer
        mm[targets, 5] = rng.normal(0.0, sv, size=m)            # M11 DRAM write
        mm[targets, 6] = np.clip(rng.normal(0.0, sb, size=m), -0.45, 0.45)  # M10 beta
        mm[targets, 7] = np.clip(rng.normal(0.0, sb, size=m), -0.45, 0.45)  # M12 beta

        self._mismatch = mm
        return mm.copy()

    def setMismatch(self, mismatch: Optional[np.ndarray]) -> None:
        """Attach an explicit [N, 8] Pelgrom mismatch array (or None to clear)."""
        if mismatch is None:
            self._mismatch = None
        else:
            arr = np.asarray(mismatch, dtype=np.float64)
            if arr.shape != (len(self._neurons), 8):
                raise ValueError(f"Expected mismatch shape ({len(self._neurons)}, 8), got {arr.shape}.")
            self._mismatch = arr.copy()

    # Neural-layer high-level API

    def addInputLayer(
        self,
        name: str,
        size: int,
        stimuli: Optional[Sequence[StimSpec]] = None,
    ) -> LayerHandle:
        """Create a layer of external input stimulus nodes."""
        nodes = [self.addNode(f"{name}_{i}") for i in range(size)]
        if stimuli is not None:
            if len(stimuli) != size:
                raise ValueError(f"Expected {size} stimuli for input layer {name!r}, got {len(stimuli)}.")
            for nd, st in zip(nodes, stimuli):
                self.addStimulus(nd, st)
        handle = LayerHandle(name=name, size=size, isInput=True, inputNodes=nodes, outputNodes=nodes)
        self._layers[name] = handle
        return handle

    def addLayer(
        self,
        name: str,
        size: int,
        vDram: Union[float, Sequence[float]] = 0.80,
        vdd: Optional[StimSpec] = None,
        vbias: Optional[StimSpec] = None,
    ) -> LayerHandle:
        """Create a layer of ``size`` Larsh Neurons with dedicated input and output nodes."""
        if np.ndim(vDram) == 0:
            vdList = [float(vDram)] * size
        else:
            vdList = [float(x) for x in vDram]
            if len(vdList) != size:
                raise ValueError(f"Expected {size} vDram values for layer {name!r}, got {len(vdList)}.")

        inNodes, outNodes, nNames = [], [], []
        for i in range(size):
            ndIn = self.addNode(f"{name}_in_{i}")
            ndOut = self.addNode(f"{name}_out_{i}")
            nm = self.addNeuron(
                name=f"{name}_{i}",
                inp=ndIn,
                out=ndOut,
                vDram=vdList[i],
                vdd=vdd,
                vbias=vbias,
            )
            inNodes.append(ndIn)
            outNodes.append(ndOut)
            nNames.append(nm)

        handle = LayerHandle(
            name=name,
            size=size,
            isInput=False,
            inputNodes=inNodes,
            outputNodes=outNodes,
            neuronNames=nNames,
        )
        self._layers[name] = handle
        return handle

    def connectLayers(
        self,
        src: Union[str, LayerHandle],
        dst: Union[str, LayerHandle],
        connectivity: str = "oneToOne",
        mode: str = "weightedSynapse",
        weights: Optional[np.ndarray] = None,
    ) -> None:
        """Connect two layers created via ``addInputLayer`` / ``addLayer``."""
        srcH = self._layers[src] if isinstance(src, str) else src
        dstH = self._layers[dst] if isinstance(dst, str) else dst
        if dstH.isInput:
            raise ValueError("Cannot connect into an input layer.")

        M, K = srcH.size, dstH.size
        if weights is not None:
            W = np.asarray(weights, dtype=np.float64)
            if W.shape != (M, K):
                raise ValueError(f"Weight matrix shape {W.shape} does not match ({M}, {K}).")
        elif connectivity == "oneToOne":
            if M != K:
                raise ValueError(f"oneToOne requires equal sizes, got {M} -> {K}.")
            W = np.eye(M, dtype=np.float64)
        elif connectivity == "dense":
            W = np.full((M, K), 1.0 / M, dtype=np.float64)
        else:
            raise ValueError(f"Unknown connectivity {connectivity!r}. Use 'oneToOne', 'dense', or pass weights.")

        for j in range(K):
            dstIdx = self._neuronNameToIdx[dstH.neuronNames[j]]
            for i in range(M):
                wIj = float(W[i, j])
                if abs(wIj) < 1e-15:
                    continue
                if srcH.isInput:
                    srcNode = srcH.outputNodes[i]
                    if mode == "directBus" or (connectivity == "oneToOne" and abs(wIj - 1.0) < 1e-12):
                        self._neurons[dstIdx].inpNode = srcNode
                    else:
                        dstNode = self._neurons[dstIdx].inpNode
                        srcFn = self._nodeStimuli.get(srcNode)
                        if srcFn is not None and dstNode is not None:
                            prevFn = self._nodeStimuli.get(dstNode)
                            if prevFn is None:
                                self._nodeStimuli[dstNode] = lambda t, f=srcFn, w=wIj: w * f(t)
                            else:
                                self._nodeStimuli[dstNode] = lambda t, f1=prevFn, f2=srcFn, w=wIj: f1(t) + w * f2(t)
                else:
                    srcIdx = self._neuronNameToIdx[srcH.neuronNames[i]]
                    if mode == "directBus":
                        dstNode = self._neurons[dstIdx].inpNode
                        self._neurons[srcIdx].outNode = dstNode
                    else:
                        self._extraSynapses.append((srcIdx, dstIdx, wIj))

    # Compilation and simulation

    def _compile(
        self,
        tGrid: np.ndarray,
        _capCache: Optional[Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = None,
        _wfCache: Optional[Dict[int, np.ndarray]] = None,
        _gradCache: Optional[Dict[int, np.ndarray]] = None,
    ):
        N = len(self._neurons)
        if N == 0:
            raise ValueError("Circuit has no neurons.")

        nSteps = len(tGrid)
        vddArr = np.array([n.vdd for n in self._neurons], dtype=np.float64)

        capCache = {} if _capCache is None else _capCache
        wfCache = {} if _wfCache is None else _wfCache
        gradCache = {} if _gradCache is None else _gradCache

        def _evalWf(fn: WaveformFn) -> np.ndarray:
            fid = id(fn)
            arr = wfCache.get(fid)
            if arr is None:
                arr = np.asarray(fn(tGrid), dtype=np.float64)
                wfCache[fid] = arr
            return arr

        # Map nodes -> driving neurons and receiving neurons
        nodeDrivers: Dict[str, List[int]] = {nd: [] for nd in self._nodes}
        nodeReceivers: Dict[str, List[int]] = {nd: [] for nd in self._nodes}
        for idx, n in enumerate(self._neurons):
            if n.outNode is not None:
                nodeDrivers[n.outNode].append(idx)
            if n.inpNode is not None:
                nodeReceivers[n.inpNode].append(idx)

        # Identify electrically coupled bus nodes (exclude passive RC nodes)
        rcSet = set(self._rcNameToIdx.keys())
        coupledNodes: List[str] = []
        coupledSet: set[str] = set()
        for nd, drvs in nodeDrivers.items():
            if nd in rcSet:
                continue
            if len(drvs) > 1 or (len(drvs) >= 1 and len(nodeReceivers.get(nd, [])) > 0):
                coupledNodes.append(nd)
                coupledSet.add(nd)
        for idx, n in enumerate(self._neurons):
            if (
                n.inpNode is not None
                and n.inpNode in coupledSet
                and n.inpNode not in self._nodeStimuli
                and n.outNode is not None
                and n.outNode not in coupledSet
                and n.outNode not in rcSet
            ):
                coupledNodes.append(n.outNode)
                coupledSet.add(n.outNode)

        nodeToBus: Dict[str, int] = {nd: bi for bi, nd in enumerate(coupledNodes)}
        neuronOutBus = np.full(N, -1, dtype=np.int64)
        neuronInBus = np.full(N, -1, dtype=np.int64)
        for idx, n in enumerate(self._neurons):
            if n.outNode is not None and n.outNode in nodeToBus:
                neuronOutBus[idx] = nodeToBus[n.outNode]
            if (
                n.inpNode is not None
                and n.inpNode in nodeToBus
                and n.inpNode not in self._nodeStimuli
            ):
                neuronInBus[idx] = nodeToBus[n.inpNode]

        # Temperature-aware process arrays + GIDL leakage array
        def _getCapMats(vddVal: float, loadF: float):
            key = (vddVal, loadF)
            cached = capCache.get(key)
            if cached is None:
                cached = self.process.buildCapacitanceMatrices(vdd=vddVal, fanoutLoadF=loadF)
                capCache[key] = cached
            return cached

        _, _, _, cInM10 = _getCapMats(self.vddDefault, 0.0)
        nmosP = self.process.nmosIvArray()
        pmosP = self.process.pmosIvArray()
        vt = self.process.thermalVoltage()
        gLeak = self.process.parasitics.gLeakDram
        gidlP = self.process.gidlParams() if self.enableGidl else np.zeros(5, dtype=np.float64)
        hasGidl = bool(self.enableGidl and (gidlP[0] > 0.0 or gidlP[2] > 0.0))

        # Bind neurons to RC summing nodes (explicit bind OR inpNode matching an RC node name)
        neuronRcIn = np.full(N, -1, dtype=np.int64)
        for idx, n in enumerate(self._neurons):
            if idx in self._neuronRcBinds:
                neuronRcIn[idx] = self._neuronRcBinds[idx]
            elif n.inpNode is not None and n.inpNode in self._rcNameToIdx:
                neuronRcIn[idx] = self._rcNameToIdx[n.inpNode]

        # Assemble passive RC nodes first so pure-C capacitive loading on drivers is known
        mRc = len(self._rcNodes)
        eRc = len(self._rcEdges)
        rcCTot = np.zeros(mRc, dtype=np.float64)
        rcGRef = np.zeros(mRc, dtype=np.float64)
        rcVrefT = np.zeros((nSteps, mRc), dtype=np.float64)

        rcFanout = np.zeros(mRc, dtype=np.int64)
        for idx in range(N):
            if neuronRcIn[idx] >= 0:
                rcFanout[neuronRcIn[idx]] += 1

        for m, spec in enumerate(self._rcNodes):
            rcCTot[m] = spec.cGndF + rcFanout[m] * cInM10
            rcGRef[m] = 0.0 if spec.rBiasOhm is None else (1.0 / spec.rBiasOhm)
            rcVrefT[:, m] = _evalWf(spec.vRefFn)

        # Sort RC edges by destination node for clean topological pure-C evaluation
        edgesSorted = sorted(self._rcEdges, key=lambda ed: ed.dstRc)
        for ed in edgesSorted:
            if ed.cF > 0.0:
                rcCTot[ed.dstRc] += ed.cF
        for m in range(mRc):
            if rcCTot[m] < 1e-18:
                rcCTot[m] = 1e-18

        # Compute exact series capacitive back-loading from pure-C RC edges onto driver nodes
        driverCapExtra = np.zeros((N, numStates), dtype=np.float64)
        hasAnyDriverExtra = False
        for ed in edgesSorted:
            if ed.cF > 0.0:
                cTotD = rcCTot[ed.dstRc]
                cEq = ed.cF * max(cTotD - ed.cF, 0.0) / cTotD
                if ed.kind == 0:
                    driverCapExtra[ed.srcIdx, ed.srcNet] += cEq
                    hasAnyDriverExtra = True
                elif ed.kind == 1:
                    rcCTot[ed.srcIdx] += cEq

        # Per-neuron capacitance matrices (including fan-out & pure-C RC loading)
        par = self.process.parasitics
        cMatBatch = np.empty((N, numStates, numStates), dtype=np.float64)
        cInvBatch = np.empty((N, numStates, numStates), dtype=np.float64)
        cVddBatch = np.empty((N, numStates), dtype=np.float64)
        cM10Base = np.empty((N, 2), dtype=np.float64)
        nCgd0 = self.process.nmos.cGd
        nCgs0 = self.process.nmos.cGs
        for idx, n in enumerate(self._neurons):
            dv = n.vdd - par.cVddRef
            cSc = max(0.30, 1.0 + par.cVddScale * dv + par.cVddQuad * dv * dv)
            cM10Base[idx, 0] = nCgd0 * cSc
            cM10Base[idx, 1] = nCgs0 * cSc

            rcvs = nodeReceivers.get(n.outNode, []) if n.outNode is not None else []
            nUncoupledFanout = sum(1 for rI in rcvs if neuronInBus[rI] < 0 and neuronRcIn[rI] < 0)
            nDrivers = max(1, len(nodeDrivers.get(n.outNode, []))) if n.outNode is not None else 1
            loadF = (nUncoupledFanout * cInM10) / nDrivers
            cMatI, cInvI, cVddI, _ = _getCapMats(n.vdd, loadF)
            if hasAnyDriverExtra and np.any(driverCapExtra[idx] > 0.0):
                cMatI = cMatI.copy()
                for s in range(numStates):
                    cMatI[s, s] += driverCapExtra[idx, s]
                cInvI = np.linalg.inv(cMatI)
            cMatBatch[idx] = cMatI
            cInvBatch[idx] = cInvI
            cVddBatch[idx] = cVddI

        # External stimuli, BL, WL, Vbias, VDD, dVDD/dt waveforms (shape [nSteps, N])
        nodeStimTraces: Dict[str, np.ndarray] = {}
        nodeStimDc: Dict[str, float] = {}
        for nd, fn in self._nodeStimuli.items():
            dcV = getattr(fn, "_dcVal", None)
            if dcV is not None:
                nodeStimDc[nd] = dcV
            else:
                nodeStimTraces[nd] = _evalWf(fn)

        # Fast contiguous allocation for extStimT
        if not nodeStimTraces and nodeStimDc:
            rowStim = np.array(
                [nodeStimDc.get(n.inpNode, 0.0) if n.inpNode is not None else 0.0 for n in self._neurons],
                dtype=np.float64,
            )
            extStimT = np.broadcast_to(rowStim, (nSteps, N)).copy()
        else:
            extStimT = np.zeros((nSteps, N), dtype=np.float64)
            for idx, n in enumerate(self._neurons):
                nd = n.inpNode
                if nd is not None:
                    tr = nodeStimTraces.get(nd)
                    if tr is not None:
                        extStimT[:, idx] = tr
                    elif nd in nodeStimDc:
                        extStimT[:, idx] = nodeStimDc[nd]

        # Fast contiguous allocation for vBlT
        if all(n.vBl is None for n in self._neurons):
            vd0 = self._neurons[0].vDram
            if all(n.vDram == vd0 for n in self._neurons):
                vBlT = np.full((nSteps, N), vd0, dtype=np.float64)
            else:
                rowBl = np.array([n.vDram for n in self._neurons], dtype=np.float64)
                vBlT = np.broadcast_to(rowBl, (nSteps, N)).copy()
        else:
            vBlT = np.empty((nSteps, N), dtype=np.float64)
            for idx, n in enumerate(self._neurons):
                if n.vBl is not None:
                    dcV = getattr(n.vBl, "_dcVal", None)
                    vBlT[:, idx] = dcV if dcV is not None else _evalWf(n.vBl)
                else:
                    vBlT[:, idx] = n.vDram

        # Fast contiguous allocation for vWlT
        vWlT = np.zeros((nSteps, N), dtype=np.float64)
        if any(n.vWl is not None for n in self._neurons):
            for idx, n in enumerate(self._neurons):
                if n.vWl is not None:
                    dcV = getattr(n.vWl, "_dcVal", None)
                    vWlT[:, idx] = dcV if dcV is not None else _evalWf(n.vWl)

        # Fast contiguous allocation for vBiasT
        if all(n.vbiasFn is None for n in self._neurons):
            vb0 = self._neurons[0].vbias
            if all(n.vbias == vb0 for n in self._neurons):
                vBiasT = np.full((nSteps, N), vb0, dtype=np.float64)
            else:
                rowVb = np.array([n.vbias for n in self._neurons], dtype=np.float64)
                vBiasT = np.broadcast_to(rowVb, (nSteps, N)).copy()
        else:
            vBiasT = np.empty((nSteps, N), dtype=np.float64)
            for idx, n in enumerate(self._neurons):
                if n.vbiasFn is not None:
                    dcV = getattr(n.vbiasFn, "_dcVal", None)
                    vBiasT[:, idx] = dcV if dcV is not None else _evalWf(n.vbiasFn)
                else:
                    vBiasT[:, idx] = n.vbias

        # Contiguous allocation for vddT and dvddDtT (with cached np.gradient)
        if all(n.vddFn is None for n in self._neurons):
            vd0 = self._neurons[0].vdd
            if all(n.vdd == vd0 for n in self._neurons):
                vddT = np.full((nSteps, N), vd0, dtype=np.float64)
            else:
                vddT = np.broadcast_to(vddArr, (nSteps, N)).copy()
            dvddDtT = np.zeros((nSteps, N), dtype=np.float64)
        else:
            vddT = np.empty((nSteps, N), dtype=np.float64)
            dvddDtT = np.zeros((nSteps, N), dtype=np.float64)
            for idx, n in enumerate(self._neurons):
                if n.vddFn is not None:
                    vtArr = _evalWf(n.vddFn)
                    vddT[:, idx] = vtArr
                    if nSteps >= 2:
                        fid = id(n.vddFn)
                        gr = gradCache.get(fid)
                        if gr is None:
                            gr = np.gradient(vtArr, tGrid)
                            gradCache[fid] = gr
                        dvddDtT[:, idx] = gr
                else:
                    vddT[:, idx] = n.vdd

        # Attach DC stimuli placeholders for lazy SimulationResult recording
        for nd, dcV in nodeStimDc.items():
            nodeStimTraces[nd] = dcV  # type: ignore[assignment]

        # Build synaptic / wire-connection coupling graph
        synEdges: Dict[Tuple[int, int], float] = {}
        for nd, rcvs in nodeReceivers.items():
            if nd in rcSet:
                continue
            drvs = nodeDrivers.get(nd, [])
            if not drvs or not rcvs:
                continue
            wBus = 1.0 / len(drvs)
            for dstI in rcvs:
                for srcJ in drvs:
                    synEdges[(srcJ, dstI)] = synEdges.get((srcJ, dstI), 0.0) + wBus

        for srcJ, dstI, wVal in self._extraSynapses:
            synEdges[(srcJ, dstI)] = synEdges.get((srcJ, dstI), 0.0) + wVal

        if synEdges:
            synSrc = np.array([k[0] for k in synEdges], dtype=np.int64)
            synDst = np.array([k[1] for k in synEdges], dtype=np.int64)
            synW = np.array(list(synEdges.values()), dtype=np.float64)
            wSyn = np.zeros((N, N), dtype=np.float64)
            for (srcJ, dstI), wVal in synEdges.items():
                wSyn[dstI, srcJ] = wVal
        else:
            synSrc = np.empty(0, dtype=np.int64)
            synDst = np.empty(0, dtype=np.int64)
            synW = np.empty(0, dtype=np.float64)
            wSyn = None

        # Coupled bus groups
        busGroups = [np.array(nodeDrivers[nd], dtype=np.int64) for nd in coupledNodes]
        if busGroups:
            busMembers = np.concatenate(busGroups)
            offsets = [0]
            for grp in busGroups:
                offsets.append(offsets[-1] + len(grp))
            busOffsets = np.array(offsets, dtype=np.int64)
        else:
            busMembers = np.empty(0, dtype=np.int64)
            busOffsets = np.array([0], dtype=np.int64)

        # Initial conditions [N, 8]
        y0 = np.zeros((N, numStates), dtype=np.float64)
        for idx, n in enumerate(self._neurons):
            if n.ic is not None:
                y0[idx] = n.ic
            elif self.quiescentIc:
                y0[idx, idxV1] = n.vdd
                y0[idx, idxV2] = n.vdd
                y0[idx, idxV3] = max(0.0, n.vdd - 0.28)
                y0[idx, idxVvgnd] = 0.84 * n.vdd
                y0[idx, idxVcap] = 0.0 if (self.dynamicDram and n.vWl is not None) else n.vDram
            else:
                y0[idx, idxV1] = 0.0
                y0[idx, idxV2] = 0.001
                y0[idx, idxV3] = 0.002
                y0[idx, idxVcap] = 0.0 if (self.dynamicDram and n.vWl is not None) else n.vDram

        # Finalize AC coupler arrays
        mAc = len(self._acCouplers)
        acAN = np.empty(mAc, dtype=np.int64)
        acAS = np.empty(mAc, dtype=np.int64)
        acBN = np.empty(mAc, dtype=np.int64)
        acBS = np.empty(mAc, dtype=np.int64)
        acG = np.empty(mAc, dtype=np.float64)
        acInvC = np.empty(mAc, dtype=np.float64)
        acVc0 = np.zeros(mAc, dtype=np.float64)
        acExtCols: List[np.ndarray] = []

        for k, cp in enumerate(self._acCouplers):
            if cp.aNeuron is not None:
                acAN[k] = cp.aNeuron
                acAS[k] = cp.aNet
                va0 = float(y0[cp.aNeuron, cp.aNet])
            else:
                colIdx = len(acExtCols)
                arr = _evalWf(cp.aWf)
                acExtCols.append(arr)
                acAN[k] = -1
                acAS[k] = colIdx
                va0 = float(arr[0])

            if cp.bNeuron is not None:
                acBN[k] = cp.bNeuron
                acBS[k] = cp.bNet
                vb0 = float(y0[cp.bNeuron, cp.bNet])
            else:
                colIdx = len(acExtCols)
                arr = _evalWf(cp.bWf)
                acExtCols.append(arr)
                acBN[k] = -1
                acBS[k] = colIdx
                vb0 = float(arr[0])

            acG[k] = 1.0 / cp.rOhm
            if cp.cF > 0.0:
                acInvC[k] = 1.0 / cp.cF
                acVc0[k] = (va0 - vb0) if cp.vc0 is None else float(cp.vc0)
            else:
                acInvC[k] = 0.0
                acVc0[k] = 0.0

        if acExtCols:
            acExtT = np.ascontiguousarray(np.column_stack(acExtCols), dtype=np.float64)
        else:
            acExtT = np.empty((nSteps, 0), dtype=np.float64)

        # Finalize RC edge arrays & exact charge-variable initial conditions uRc(0)
        rcEDst = np.empty(eRc, dtype=np.int64)
        rcEKind = np.empty(eRc, dtype=np.int64)
        rcESrcN = np.empty(eRc, dtype=np.int64)
        rcESrcS = np.empty(eRc, dtype=np.int64)
        rcEG = np.zeros(eRc, dtype=np.float64)
        rcECRatio = np.zeros(eRc, dtype=np.float64)

        if self._rcExtWfs:
            rcExtT = np.ascontiguousarray(
                np.column_stack([_evalWf(fn) for fn in self._rcExtWfs]),
                dtype=np.float64,
            )
        else:
            rcExtT = np.empty((nSteps, 0), dtype=np.float64)

        for e, ed in enumerate(edgesSorted):
            rcEDst[e] = ed.dstRc
            rcEKind[e] = ed.kind
            rcESrcN[e] = ed.srcIdx
            rcESrcS[e] = ed.srcNet
            if ed.rOhm > 0.0:
                rcEG[e] = 1.0 / ed.rOhm
            if ed.cF > 0.0:
                rcECRatio[e] = ed.cF / rcCTot[ed.dstRc]

        vRcInit = np.zeros(mRc, dtype=np.float64)
        for m, spec in enumerate(self._rcNodes):
            if spec.v0 is not None:
                vRcInit[m] = float(spec.v0)
            else:
                vRcInit[m] = float(rcVrefT[0, m]) if rcGRef[m] > 0.0 else 0.0

        rcU0 = vRcInit.copy()
        for e in range(eRc):
            cr = rcECRatio[e]
            if cr != 0.0:
                dst = int(rcEDst[e])
                kd = int(rcEKind[e])
                sn = int(rcESrcN[e])
                if kd == 0:
                    vSrc0 = float(y0[sn, int(rcESrcS[e])])
                elif kd == 1:
                    vSrc0 = float(vRcInit[sn])
                else:
                    vSrc0 = float(rcExtT[0, sn])
                rcU0[dst] -= cr * vSrc0

        # Mismatch array
        if self._mismatch is not None and self._mismatch.shape == (N, 8) and np.any(self._mismatch):
            mismatch = np.ascontiguousarray(self._mismatch, dtype=np.float64)
            hasMm = True
        else:
            mismatch = np.zeros((N, 8), dtype=np.float64)
            hasMm = False

        passivePack = (
            acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
            rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
        )

        return (
            y0, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT, vddArr,
            nmosP, pmosP, cMatBatch, cInvBatch, cVddBatch, vt, gLeak,
            synSrc, synDst, synW, wSyn, busMembers, busOffsets, busGroups,
            neuronOutBus, neuronInBus, cM10Base,
            mismatch, hasMm, gidlP, hasGidl, passivePack,
            nodeDrivers, nodeStimTraces,
        )

    def simulate(
        self,
        tStop: float = 20e-9,
        dt: float = 0.25e-12,
        backend: str = "numba",
        method: str = "trbdf2",
        parallel: bool = False,
        device: str = "cpu",
        recordStride: int = 1,
    ) -> SimulationResult:
        """
        Simulate the circuit from t=0 to tStop.

        Parameters
        ----------
        tStop : float
            Total simulation duration in seconds (default 20 ns).
        dt : float
            Integration time step in seconds (default 0.25 ps).
        backend : {"numba", "numpy", "torch"}
            Compute backend. ``numba`` is fastest on CPU; ``torch`` supports CUDA GPUs.
        method : {"trbdf2", "rk4"}
            ``trbdf2`` (default) is an L-stable implicit circuit integrator immune to
            deep-triode stiffness. ``rk4`` is explicit 4th-order Runge-Kutta.
        parallel : bool
            If True (and network has no inter-neuron coupling), uses multi-core Numba ``prange``.
        device : str
            PyTorch device (e.g., ``"cpu"`` or ``"cuda"``) when ``backend="torch"``.
        recordStride : int
            Record every k-th timestep to reduce RAM footprint on long runs.
        """
        nSteps = int(round(tStop / dt)) + 1
        tGrid = np.linspace(0.0, float(tStop), nSteps, dtype=np.float64)

        (
            y0, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT, vddArr,
            nmosP, pmosP, cMatBatch, cInvBatch, cVddBatch, vt, gLeak,
            synSrc, synDst, synW, wSyn, busMembers, busOffsets, busGroups,
            neuronOutBus, neuronInBus, cM10Base,
            mismatch, hasMm, gidlP, hasGidl, passivePack,
            nodeDrivers, nodeStimTraces,
        ) = self._compile(tGrid)

        (
            acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
            rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
        ) = passivePack

        bk = backend.strip().lower()
        meth = method.strip().lower()
        if meth not in ("trbdf2", "rk4"):
            raise ValueError(f"Unknown method {method!r}. Choose 'trbdf2' or 'rk4'.")

        cOd = float(self.process.parasitics.cRingOdCoeff)
        cTp = float(self.process.parasitics.cTriodeP)
        cTn = float(self.process.parasitics.cTriodeN)
        cIp = float(self.process.parasitics.cInvP)
        cIn = float(self.process.parasitics.cInvN)

        isUncoupled = (
            len(synSrc) == 0
            and len(busGroups) == 0
            and len(acG) == 0
            and len(rcCTot) == 0
        )

        vrcRec = np.empty((0, 0), dtype=np.float64)
        if bk == "numba":
            gb = _getGpuBackend()
            if not hasNumba:
                bk = "numpy"
            elif meth == "trbdf2":
                if parallel and isUncoupled:
                    ranGpu = False
                    if gb is not None and gb.shouldUseGpu("trbdf2IndependentMinN", y0.shape[0]):
                        try:
                            tRec, yRec, iRec = gb.solveTrbdf2BatchGpu(
                                y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                                nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                                int(recordStride), cOd, cMatBatch, cTp, cTn, cIp, cIn,
                                mismatch, hasMm, gidlP, hasGidl,
                            )
                            ranGpu = True
                        except Exception as gpuExc:
                            dbg = getattr(gb, "_debugLog", None)
                            if dbg is not None:
                                dbg(f"GPU trbdf2 batch fallback to CPU: {type(gpuExc).__name__}: {gpuExc}")
                            ranGpu = False
                    if not ranGpu:
                        if gb is not None:
                            gb.recordBackendUsed("cpu")
                        tRec, yRec, iRec = solveTrbdf2BatchNumbaParallel(
                            y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                            int(recordStride), cOd, cMatBatch, cTp, cTn, cIp, cIn,
                            mismatch, hasMm, gidlP, hasGidl,
                        )
                    vrcRec = np.empty((len(tRec), 0), dtype=np.float64)
                elif parallel and len(busGroups) == 0 and y0.shape[0] >= 32:
                    if gb is not None:
                        gb.recordBackendUsed("cpu")
                    import numba as nb
                    curNt = nb.get_num_threads()
                    targetNt = min(curNt, 8 if y0.shape[0] <= 384 else 16)
                    prevNt = curNt if targetNt != curNt else None
                    if prevNt is not None:
                        nb.set_num_threads(targetNt)
                    try:
                        tRec, yA, iA, vrcA = solveTrbdf2ReplicasNumbaParallel(
                            y0[None], tGrid, extStimT[None], vBlT[None], vWlT[None],
                            vBiasT[None], vddT[None], dvddDtT[None],
                            nmosP, pmosP, cInvBatch[None], cVddBatch[None], vt, gLeak,
                            self.dynamicDram, synSrc, synDst, synW, busMembers, busOffsets,
                            int(recordStride), cOd, cMatBatch[None], cTp, cTn,
                            neuronOutBus, neuronInBus, cM10Base[None], cIp, cIn,
                            mismatch[None], hasMm, gidlP, hasGidl,
                            acAN, acAS, acBN, acBS, acG[None], acInvC, acVc0[None], acExtT[None],
                            rcCTot, rcGRef, rcVrefT[None], rcU0[None], rcEDst, rcEKind,
                            rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT[None], neuronRcIn,
                        )
                    finally:
                        if prevNt is not None:
                            nb.set_num_threads(prevNt)
                    yRec, iRec, vrcRec = yA[0], iA[0], vrcA[0]
                else:
                    if gb is not None:
                        gb.recordBackendUsed("cpu")
                    tRec, yRec, iRec, vrcRec = solveTrbdf2Numba(
                        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                        nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                        synSrc, synDst, synW, busMembers, busOffsets, int(recordStride),
                        cOd, cMatBatch, cTp, cTn,
                        neuronOutBus, neuronInBus, cM10Base, cIp, cIn,
                        mismatch, hasMm, gidlP, hasGidl,
                        acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
                        rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
                        rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
                    )
            else:
                if parallel and isUncoupled:
                    ranGpu = False
                    if gb is not None and gb.shouldUseGpu("rk4IndependentMinN", y0.shape[0]):
                        try:
                            tRec, yRec, iRec = gb.solveIndependentBatchGpu(
                                y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                                nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                                int(recordStride), cOd, cMatBatch, cTp, cTn, cIp, cIn,
                                mismatch, hasMm, gidlP, hasGidl,
                            )
                            ranGpu = True
                        except Exception as gpuExc:
                            dbg = getattr(gb, "_debugLog", None)
                            if dbg is not None:
                                dbg(f"GPU rk4 fallback to CPU: {type(gpuExc).__name__}: {gpuExc}")
                            ranGpu = False
                    if not ranGpu:
                        if gb is not None:
                            gb.recordBackendUsed("cpu")
                        tRec, yRec, iRec = solveIndependentBatchNumbaParallel(
                            y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                            nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                            int(recordStride), cOd, cMatBatch, cTp, cTn, cIp, cIn,
                            mismatch, hasMm, gidlP, hasGidl,
                        )
                    vrcRec = np.empty((len(tRec), 0), dtype=np.float64)
                else:
                    if gb is not None:
                        gb.recordBackendUsed("cpu")
                    tRec, yRec, iRec, vrcRec = solveRk4Numba(
                        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                        nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                        synSrc, synDst, synW, busMembers, busOffsets, int(recordStride),
                        cOd, cMatBatch, cTp, cTn,
                        neuronOutBus, neuronInBus, cM10Base, cIp, cIn,
                        mismatch, hasMm, gidlP, hasGidl,
                        acAN, acAS, acBN, acBS, acG, acInvC, acVc0, acExtT,
                        rcCTot, rcGRef, rcVrefT, rcU0, rcEDst, rcEKind,
                        rcESrcN, rcESrcS, rcEG, rcECRatio, rcExtT, neuronRcIn,
                    )

        mmOpt = mismatch if hasMm else None
        gidlOpt = gidlP if hasGidl else None
        if bk == "numpy":
            if meth == "trbdf2":
                tRec, yRec, iRec, vrcRec = solveTrbdf2Numpy(
                    y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                    nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                    wSyn=wSyn, busGroups=busGroups, recordStride=int(recordStride),
                    cRingOdCoeff=cOd, cMatBatch=cMatBatch, cTriodeP=cTp, cTriodeN=cTn,
                    cInvP=cIp, cInvN=cIn, neuronOutBus=neuronOutBus,
                    neuronInBus=neuronInBus, cM10Base=cM10Base,
                    mismatch=mmOpt, gidlP=gidlOpt, passivePack=passivePack,
                )
            else:
                tRec, yRec, iRec, vrcRec = solveRk4Numpy(
                    y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                    nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                    wSyn=wSyn, busGroups=busGroups, recordStride=int(recordStride),
                    cRingOdCoeff=cOd, cMatBatch=cMatBatch, cTriodeP=cTp, cTriodeN=cTn,
                    cInvP=cIp, cInvN=cIn, neuronOutBus=neuronOutBus,
                    neuronInBus=neuronInBus, cM10Base=cM10Base,
                    mismatch=mmOpt, gidlP=gidlOpt, passivePack=passivePack,
                )
        elif bk == "torch":
            import torch as _torch
            prevThreads = _torch.get_num_threads()
            use1t = (str(device).lower().startswith("cpu") and len(self._neurons) < 64)
            if use1t:
                _torch.set_num_threads(1)
            try:
                if meth == "trbdf2":
                    tRec, yRec, iRec, vrcRec = solveTrbdf2Torch(
                        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                        nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                        wSyn=wSyn, busGroups=busGroups, recordStride=int(recordStride),
                        device=device, cRingOdCoeff=cOd, cMatBatch=cMatBatch,
                        cTriodeP=cTp, cTriodeN=cTn, cInvP=cIp, cInvN=cIn,
                        neuronOutBus=neuronOutBus, neuronInBus=neuronInBus,
                        cM10Base=cM10Base, mismatch=mmOpt, gidlP=gidlOpt,
                        passivePack=passivePack,
                    )
                else:
                    tRec, yRec, iRec, vrcRec = solveRk4Torch(
                        y0, tGrid, extStimT, vBlT, vWlT, vBiasT, vddT, dvddDtT,
                        nmosP, pmosP, cInvBatch, cVddBatch, vt, gLeak, self.dynamicDram,
                        wSyn=wSyn, busGroups=busGroups, recordStride=int(recordStride),
                        device=device, cRingOdCoeff=cOd, cMatBatch=cMatBatch,
                        cTriodeP=cTp, cTriodeN=cTn, cInvP=cIp, cInvN=cIn,
                        neuronOutBus=neuronOutBus, neuronInBus=neuronInBus,
                        cM10Base=cM10Base, mismatch=mmOpt, gidlP=gidlOpt,
                        passivePack=passivePack,
                    )
            finally:
                if use1t:
                    _torch.set_num_threads(prevThreads)
        elif bk != "numba":
            raise ValueError(f"Unknown backend {backend!r}. Choose 'numba', 'numpy', or 'torch'.")

        recIndices = np.arange(0, nSteps, int(recordStride))
        if recIndices[-1] != nSteps - 1 and len(recIndices) < len(tRec):
            recIndices = np.append(recIndices, nSteps - 1)
        recIndices = recIndices[: len(tRec)]

        vStimEff = extStimT[recIndices].copy()
        if wSyn is not None:
            vStimEff += np.einsum("ij,tj->ti", wSyn, yRec[:, :, idxVout])
        if vrcRec.shape[1] > 0:
            for idx in range(len(self._neurons)):
                rm = int(neuronRcIn[idx])
                if rm >= 0:
                    vStimEff[:, idx] += vrcRec[:, rm]

        nRecLen = len(recIndices)
        nodeStimRec = {
            nd: (np.full(nRecLen, tr, dtype=np.float64) if isinstance(tr, float) else tr[recIndices])
            for nd, tr in nodeStimTraces.items()
        }
        return SimulationResult(
            t=tRec,
            y=yRec,
            iVdd=iRec,
            vStimEff=vStimEff,
            neuronNames=[n.name for n in self._neurons],
            neuronVdds=vddArr,
            nodeToDrivers=nodeDrivers,
            nodeStimTraces=nodeStimRec,
            processName=self.process.name,
            backend=bk,
            vRc=vrcRec,
            rcNodeNames=[spec.name for spec in self._rcNodes],
        )


def simulateEnsemble(
    circuits: Sequence[Circuit],
    tStop: float = 20e-9,
    dt: float = 0.25e-12,
    recordStride: int = 1,
    backend: str = "numba",
    method: str = "trbdf2",
    device: str = "cpu",
) -> List[SimulationResult]:
    """
    Simulate B identical-topology coupled Circuit instances in parallel across all
    CPU cores via Numba ``prange`` (ideal for N=30 Monte Carlo chips, multi-seed
    Ising/SHIL runs, or coupled SNN mini-batches). Falls back seamlessly to per-circuit
    execution for non-Numba backends or non-uniform topologies.
    """
    if not circuits:
        return []
    bk = backend.strip().lower()
    meth = method.strip().lower()
    if bk != "numba" or meth != "trbdf2" or not hasNumba or (len(circuits) == 1 and len(circuits[0]._neurons) < 32):
        return [
            c.simulate(tStop=tStop, dt=dt, backend=bk, method=meth, parallel=False, device=device, recordStride=recordStride)
            for c in circuits
        ]

    nSteps = int(round(tStop / dt)) + 1
    tGrid = np.linspace(0.0, float(tStop), nSteps, dtype=np.float64)
    c0 = circuits[0]
    sharedWfCache: Dict[int, np.ndarray] = {}
    sharedGradCache: Dict[int, np.ndarray] = {}
    sharedCapCache: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    compiled = [
        c._compile(
            tGrid,
            _capCache=sharedCapCache if (c.process is c0.process) else None,
            _wfCache=sharedWfCache,
            _gradCache=sharedGradCache,
        )
        for c in circuits
    ]
    p0 = compiled[0]
    B = len(circuits)
    y0All = np.stack([cp[0] for cp in compiled], axis=0)
    extAll = np.stack([cp[1] for cp in compiled], axis=0)
    blAll = np.stack([cp[2] for cp in compiled], axis=0)
    wlAll = np.stack([cp[3] for cp in compiled], axis=0)
    vbAll = np.stack([cp[4] for cp in compiled], axis=0)
    vdAll = np.stack([cp[5] for cp in compiled], axis=0)
    dvdAll = np.stack([cp[6] for cp in compiled], axis=0)
    cMatAll = np.stack([cp[10] for cp in compiled], axis=0)
    cInvAll = np.stack([cp[11] for cp in compiled], axis=0)
    cVddAll = np.stack([cp[12] for cp in compiled], axis=0)
    cM10All = np.stack([cp[24] for cp in compiled], axis=0)
    mmAll = np.stack([cp[25] for cp in compiled], axis=0)
    hasMm = any(cp[26] for cp in compiled)

    acGAll = np.stack([cp[29][4] for cp in compiled], axis=0)
    acVc0All = np.stack([cp[29][6] for cp in compiled], axis=0)
    acExtAll = np.stack([cp[29][7] for cp in compiled], axis=0)
    rcVrefAll = np.stack([cp[29][10] for cp in compiled], axis=0)
    rcU0All = np.stack([cp[29][11] for cp in compiled], axis=0)
    rcExtAll = np.stack([cp[29][18] for cp in compiled], axis=0)

    pp0 = p0[29]
    par = c0.process.parasitics
    hasBusEns = (len(p0[20]) - 1) > 0
    hasRcEns = int(pp0[8].shape[0]) > 0
    mAcEns = int(pp0[5].shape[0])
    kEns = y0All.shape[1]

    gb = _getGpuBackend()
    ranGpuEns = False
    if (
        gb is not None
        and (not hasBusEns)
        and (not hasRcEns)
        and (1 <= kEns <= 256)
        and (mAcEns <= 1024)
        and gb.shouldUseGpu("trbdf2CoupledMinB", B, kNeurons=kEns)
    ):
        try:
            tRec, yAll, iAll, vrcAll = gb.solveTrbdf2ReplicasGpu(
                y0All, tGrid, extAll, blAll, wlAll, vbAll, vdAll, dvdAll,
                p0[8], p0[9], cInvAll, cVddAll, p0[13], p0[14], c0.dynamicDram,
                p0[15], p0[16], p0[17], int(recordStride),
                float(par.cRingOdCoeff), cMatAll, float(par.cTriodeP), float(par.cTriodeN),
                float(par.cInvP), float(par.cInvN),
                mmAll, hasMm, p0[27], p0[28],
                pp0[0], pp0[1], pp0[2], pp0[3], acGAll, pp0[5], acVc0All, acExtAll,
            )
            ranGpuEns = True
        except Exception as gpuExc:
            dbg = getattr(gb, "_debugLog", None)
            if dbg is not None:
                dbg(f"GPU coupled trbdf2 ensemble fallback to CPU: {type(gpuExc).__name__}: {gpuExc}")
            ranGpuEns = False

    if not ranGpuEns:
        if gb is not None:
            gb.recordBackendUsed("cpu")
        prevNt = None
        if (not hasBusEns) and (B <= 4) and (B * kEns >= 32) and hasNumba:
            import numba as nb
            curNt = nb.get_num_threads()
            targetNt = min(curNt, 8 if (B * kEns <= 384) else 16)
            if targetNt != curNt:
                prevNt = curNt
                nb.set_num_threads(targetNt)
        try:
            tRec, yAll, iAll, vrcAll = solveTrbdf2ReplicasNumbaParallel(
                y0All, tGrid, extAll, blAll, wlAll, vbAll, vdAll, dvdAll,
                p0[8], p0[9], cInvAll, cVddAll, p0[13], p0[14], c0.dynamicDram,
                p0[15], p0[16], p0[17], p0[19], p0[20], int(recordStride),
                float(par.cRingOdCoeff), cMatAll, float(par.cTriodeP), float(par.cTriodeN),
                p0[22], p0[23], cM10All, float(par.cInvP), float(par.cInvN),
                mmAll, hasMm, p0[27], p0[28],
                pp0[0], pp0[1], pp0[2], pp0[3], acGAll, pp0[5], acVc0All, acExtAll,
                pp0[8], pp0[9], rcVrefAll, rcU0All, pp0[12], pp0[13],
                pp0[14], pp0[15], pp0[16], pp0[17], rcExtAll, pp0[19],
            )
        finally:
            if prevNt is not None:
                import numba as nb
                nb.set_num_threads(prevNt)

    recIndices = np.arange(0, nSteps, int(recordStride))
    if recIndices[-1] != nSteps - 1 and len(recIndices) < len(tRec):
        recIndices = np.append(recIndices, nSteps - 1)
    recIndices = recIndices[: len(tRec)]

    results: List[SimulationResult] = []
    neuronRcIn = pp0[19]
    for b in range(B):
        cb = circuits[b]
        cpb = compiled[b]
        wSynB = cpb[18]
        vStimEff = cpb[1][recIndices].copy()
        if wSynB is not None:
            vStimEff += np.einsum("ij,tj->ti", wSynB, yAll[b, :, :, idxVout])
        if vrcAll.shape[2] > 0:
            for idx in range(len(cb._neurons)):
                rm = int(neuronRcIn[idx])
                if rm >= 0:
                    vStimEff[:, idx] += vrcAll[b, :, rm]
        nRecLen = len(recIndices)
        nodeStimRec = {
            nd: (np.full(nRecLen, tr, dtype=np.float64) if isinstance(tr, float) else tr[recIndices])
            for nd, tr in cpb[31].items()
        }
        results.append(
            SimulationResult(
                t=tRec,
                y=yAll[b],
                iVdd=iAll[b],
                vStimEff=vStimEff,
                neuronNames=[n.name for n in cb._neurons],
                neuronVdds=cpb[7],
                nodeToDrivers=cpb[30],
                nodeStimTraces=nodeStimRec,
                processName=cb.process.name,
                backend="numba",
                vRc=vrcAll[b],
                rcNodeNames=[spec.name for spec in cb._rcNodes],
            )
        )
    return results


def simulateBatch(
    vddList: Sequence[float],
    vstimList: Sequence[float],
    vdramList: Sequence[float],
    vbiasList: Optional[Sequence[float]] = None,
    process: Union[str, ProcessModel] = "16nmFINFET",
    tStop: float = 10e-9,
    stimDelay: float = 2e-9,
    stimWidth: float = 6e-9,
    dt: float = 0.25e-12,
    backend: str = "numba",
    method: str = "trbdf2",
    parallel: bool = True,
    recordStride: int = 4,
    detectOn: str = "vOut",
    hystV: Optional[float] = None,
    minPeriodS: float = 5e-12,
) -> Tuple[SimulationResult, List[Dict[str, float]]]:
    """
    Convenience helper to simulate a batch of N independent single-neuron
    operating points in parallel and return both raw traces and extracted metrics.
    """
    proc = getProcess(process) if isinstance(process, str) else process
    N = len(vddList)
    net = Circuit(process=proc, dynamicDram=False)
    # Share exact trapezoidal pulse masks across all N batch neurons (0.0 ULP vs N separate pulse() calls)
    _pulseCache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    dly = float(stimDelay)
    wP = float(stimWidth)
    trP = 10e-12
    tfP = 10e-12

    def _makeBatchPulse(vh: float) -> WaveformFn:
        def _fn(t: np.ndarray) -> np.ndarray:
            tid = id(t)
            cached = _pulseCache.get(tid)
            if cached is None:
                ta = np.asarray(t, dtype=np.float64)
                tau = ta - dly
                mR = (tau >= 0.0) & (tau < trP)
                mH = (tau >= trP) & (tau < trP + wP)
                mF = (tau >= trP + wP) & (tau < trP + wP + tfP)
                fR = tau[mR] / trP
                fF = (tau[mF] - (trP + wP)) / tfP
                cached = (mR, mH, mF, fR, fF)
                _pulseCache[tid] = cached
            mR, mH, mF, fR, fF = cached
            out = np.zeros(t.shape, dtype=np.float64)
            out[mR] = vh * fR
            out[mH] = vh
            out[mF] = vh - vh * fF
            return out
        return _fn

    for i in range(N):
        vd = float(vddList[i])
        vs = float(vstimList[i])
        vw = float(vdramList[i])
        vb = None if vbiasList is None else float(vbiasList[i])
        ndIn = f"in_{i}"
        net.addStimulus(ndIn, _makeBatchPulse(vs))
        net.addNeuron(f"N{i}", inp=ndIn, out=f"out_{i}", vDram=vw, vdd=vd, vbias=vb)
    res = net.simulate(
        tStop=tStop,
        dt=dt,
        backend=backend,
        method=method,
        parallel=parallel,
        recordStride=recordStride,
    )
    mets = [
        res.metrics(i, detectOn=detectOn, hystV=hystV, minPeriodS=minPeriodS)
        for i in range(N)
    ]
    return res, mets
