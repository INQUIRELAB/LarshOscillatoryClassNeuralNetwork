# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Composable multi-layer blocks and hybrid cross-family network stacks."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..families.baseFamily import (
    EvalTier,
    LarshFamilyModule,
    MemoryMode,
    WiringFamily,
    nn,
    requireTorch,
    torch,
)
from .layers import (
    LarshDepthwiseConv2d,
    LarshDiff26tAct,
    LarshDivNorm,
    LarshFmHopfAct,
    LarshMod6Conv2d,
    LarshMod6Linear,
    LarshPassiveAvgPool2d,
    LarshPointwiseConv2d,
    clampD16TilesInplace,
)


class LarshSpecBlock(LarshFamilyModule):
    """Family 1 dense spectral block: ``Mod6Linear -> Act -> [0-T skip] -> [0-T DivNorm]``."""

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        *,
        fmCal: Optional[Mapping[str, Any]] = None,
        vdd: float = 0.75,
        differential26t: bool = True,
        useDivNorm: bool = True,
        useSkip: bool = False,
        useDiffAct: bool = False,
        sigmaRel: float = 0.006,
        targetRms: float = 0.55,
        dropout: float = 0.0,
        tWinScale: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshSpecBlock")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=(0.50 if differential26t else 0.75) if tWinScale is None else tWinScale,
        )
        self.inFeatures = int(inFeatures)
        self.outFeatures = int(outFeatures)
        self.useSkip = bool(useSkip) and (self.inFeatures == self.outFeatures)
        self.useDivNorm = bool(useDivNorm)
        self.linear = LarshMod6Linear(
            self.inFeatures,
            self.outFeatures,
            vdd=vdd,
            differential26t=differential26t,
            sigmaRel=sigmaRel,
            tWinScale=tWinScale,
            evalTier=evalTier,
        )
        self.act: LarshFamilyModule = (
            LarshDiff26tAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
            if useDiffAct
            else LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        )
        self.divNorm = LarshDivNorm(targetRms=targetRms, vdd=vdd, evalTier=evalTier) if useDivNorm else None
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    def clampTiles(self, nSigma: float = 3.0) -> None:
        self.linear.clampTiles(nSigma=nSigma)

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        z = self.linear(x)
        a = self.act(z)
        if self.useSkip:
            # Passive zero-transistor linear skip averaging wire.
            a = 0.5 * (a + x)
        if self.divNorm is not None:
            a = self.divNorm(a)
        return self.drop(a) if self.training else a

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        x = np.asarray(xNumpy, dtype=np.float64)
        z = self.linear.forwardOde(x, **kwargs)
        a = self.act.forwardOde(z, **kwargs)
        if self.useSkip:
            a = 0.5 * (a + x)
        if self.divNorm is not None:
            a = self.divNorm.forwardOde(a, **kwargs)
        return a


class LarshConvSpecBlock(LarshFamilyModule):
    """Family 1 D=16 convolutional stage with optional DW/PW split, 0-T pool, and DivNorm."""

    def __init__(
        self,
        inChannels: int,
        outChannels: int,
        *,
        kernelSize: Union[int, Tuple[int, int]] = 4,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 1,
        depthwiseSeparable: bool = True,
        pool2x2: bool = True,
        useDivNorm: bool = True,
        inputSize: Optional[Union[int, Tuple[int, int]]] = None,
        fmCal: Optional[Mapping[str, Any]] = None,
        vdd: float = 0.75,
        differential26t: bool = True,
        sigmaRel: float = 0.006,
        targetRms: float = 0.55,
        tWinScale: Optional[float] = None,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshConvSpecBlock")
        super().__init__(
            wiringFamily=WiringFamily.family1SharedBus,
            memoryMode=MemoryMode.modeBLiveAc,
            evalTier=evalTier,
            vdd=vdd,
            differential26t=differential26t,
            tWinScale=(0.50 if differential26t else 0.75) if tWinScale is None else tWinScale,
        )
        self.depthwiseSeparable = bool(depthwiseSeparable)
        self.conv: Optional[LarshMod6Conv2d] = None
        self.dw: Optional[LarshDepthwiseConv2d] = None
        self.pw: Optional[LarshPointwiseConv2d] = None

        if self.depthwiseSeparable:
            self.dw = LarshDepthwiseConv2d(
                inChannels,
                kernelSize=kernelSize,
                stride=stride,
                padding=padding,
                inputSize=inputSize,
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                tWinScale=tWinScale,
                evalTier=evalTier,
            )
            self.pw = LarshPointwiseConv2d(
                inChannels,
                outChannels,
                inputSize=self.dw.spatialOut,
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                tWinScale=tWinScale,
                evalTier=evalTier,
            )
            curSize = self.pw.spatialOut
        else:
            self.conv = LarshMod6Conv2d(
                inChannels,
                outChannels,
                kernelSize=kernelSize,
                stride=stride,
                padding=padding,
                inputSize=inputSize,
                vdd=vdd,
                differential26t=differential26t,
                sigmaRel=sigmaRel,
                tWinScale=tWinScale,
                evalTier=evalTier,
            )
            curSize = self.conv.spatialOut

        self.act = LarshFmHopfAct(fmCal=fmCal, vdd=vdd, evalTier=evalTier)
        self.pool = LarshPassiveAvgPool2d(kernelSize=2, stride=2, evalTier=evalTier) if pool2x2 else None
        self.divNorm = LarshDivNorm(targetRms=targetRms, vdd=vdd, evalTier=evalTier) if useDivNorm else None
        if curSize is not None and self.pool is not None:
            self.outputSize: Optional[Tuple[int, int]] = (curSize[0] // 2, curSize[1] // 2)
        else:
            self.outputSize = curSize

    def clampTiles(self, nSigma: float = 3.0) -> None:
        if self.conv is not None:
            self.conv.clampTiles(nSigma=nSigma)
        if self.dw is not None:
            self.dw.clampTiles(nSigma=nSigma)
        if self.pw is not None:
            self.pw.clampTiles(nSigma=nSigma)

    def forward(self, x: Any) -> Any:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            outNp = self.forwardOde(x.detach().cpu().numpy())
            return torch.as_tensor(outNp, dtype=x.dtype, device=x.device)
        if self.depthwiseSeparable:
            assert self.dw is not None and self.pw is not None
            h = self.pw(self.dw(x))
        else:
            assert self.conv is not None
            h = self.conv(x)
        h = self.act(h)
        if self.pool is not None:
            h = self.pool(h)
        if self.divNorm is not None:
            h = self.divNorm(h)
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(xNumpy, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        if self.depthwiseSeparable:
            assert self.dw is not None and self.pw is not None
            h = self.pw.forwardOde(self.dw.forwardOde(arr, **kwargs), **kwargs)
        else:
            assert self.conv is not None
            h = self.conv.forwardOde(arr, **kwargs)
        h = self.act.forwardOde(h, **kwargs)
        if self.pool is not None:
            h = self.pool.forwardOde(h, **kwargs)
        if self.divNorm is not None:
            h = self.divNorm.forwardOde(h, **kwargs)
        return h


class LarshHybridStack(LarshFamilyModule):
    """Composable sequential container mixing Family 1-4 layers, encoders, and readouts."""

    def __init__(
        self,
        layers: Sequence[Any],
        *,
        encoder: Optional[Callable[[Any], Any]] = None,
        readout: Optional[Any] = None,
        name: str = "customLarshNet",
        autoFlatten: bool = False,
        evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
    ) -> None:
        requireTorch("LarshHybridStack")
        if len(layers) == 0:
            raise ValueError("LarshHybridStack requires at least one layer.")
        firstFamily = (
            layers[0].wiringFamily
            if isinstance(layers[0], LarshFamilyModule)
            else WiringFamily.family1SharedBus
        )
        super().__init__(wiringFamily=firstFamily, evalTier=evalTier)
        self.name = str(name)
        self.encoder = encoder
        self.autoFlatten = bool(autoFlatten)
        self.layers = nn.ModuleList(list(layers))
        self.readout = readout if isinstance(readout, nn.Module) else None
        self._callableReadout = None if isinstance(readout, nn.Module) else readout
        self.setEvalTier(evalTier)

    def familiesUsed(self) -> List[str]:
        """Return deduplicated ordered list of wiring families present in this stack."""
        seen: List[str] = []
        for mod in self.modules():
            if mod is not self and isinstance(mod, LarshFamilyModule):
                val = mod.wiringFamily.value
                if val not in seen:
                    seen.append(val)
        return seen

    def clampAllTiles(self, nSigma: float = 3.0) -> None:
        """Apply per-tile D=16 weight-rail clamping across every layer in the stack."""
        for mod in self.modules():
            if mod is not self and hasattr(mod, "clampTiles") and callable(mod.clampTiles):
                mod.clampTiles(nSigma=nSigma)
            elif isinstance(mod, (nn.Linear, nn.Conv2d)):
                clampD16TilesInplace(mod.weight, nSigma=nSigma)

    def _applyEncoder(self, x: Any) -> Any:
        if self.encoder is None:
            return x
        if isinstance(self.encoder, nn.Module):
            return self.encoder(x)
        if isinstance(x, torch.Tensor):
            encNp = self.encoder(x.detach().cpu().numpy())
            if np.iscomplexobj(encNp):
                return torch.as_tensor(encNp, device=x.device)
            return torch.as_tensor(encNp, dtype=x.dtype, device=x.device)
        return torch.as_tensor(self.encoder(x), dtype=torch.float32)

    def _maybeFlatten(self, h: Any, layer: Any) -> Any:
        if (
            self.autoFlatten
            and isinstance(h, torch.Tensor)
            and h.ndim > 2
            and hasattr(layer, "inFeatures")
        ):
            return h.flatten(1)
        return h

    def forward(self, x: Any) -> Any:
        if self.evalTier == EvalTier.tier2Ode and not self.training:
            xNp = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
            outNp = self.forwardOde(xNp)
            if isinstance(x, torch.Tensor):
                return torch.as_tensor(outNp, dtype=torch.float32, device=x.device)
            return torch.as_tensor(outNp, dtype=torch.float32)

        h = self._applyEncoder(x)
        for layer in self.layers:
            h = self._maybeFlatten(h, layer)
            h = layer(h)
        if self.readout is not None:
            h = self._maybeFlatten(h, self.readout)
            h = self.readout(h)
        elif self._callableReadout is not None:
            h = self._callableReadout(h)
        return h

    def forwardOde(self, xNumpy: np.ndarray, **kwargs: Any) -> np.ndarray:
        h: Any = np.asarray(xNumpy)
        if self.encoder is not None:
            if isinstance(self.encoder, LarshFamilyModule):
                h = self.encoder.forwardOde(h, **kwargs)
            elif isinstance(self.encoder, nn.Module):
                with torch.no_grad():
                    h = self.encoder(torch.as_tensor(h, dtype=torch.float32)).cpu().numpy()
            else:
                h = self.encoder(h)

        for layer in self.layers:
            if self.autoFlatten and isinstance(h, np.ndarray) and h.ndim > 2 and hasattr(layer, "inFeatures"):
                h = h.reshape(h.shape[0], -1)
            if isinstance(layer, LarshFamilyModule):
                h = layer.forwardOde(h, **kwargs)
            else:
                with torch.no_grad():
                    h = layer(torch.as_tensor(h, dtype=torch.float32)).cpu().numpy()

        if self.readout is not None:
            if self.autoFlatten and isinstance(h, np.ndarray) and h.ndim > 2 and hasattr(self.readout, "inFeatures"):
                h = h.reshape(h.shape[0], -1)
            if isinstance(self.readout, LarshFamilyModule):
                h = self.readout.forwardOde(h, **kwargs)
            else:
                with torch.no_grad():
                    h = self.readout(torch.as_tensor(h, dtype=torch.float32)).cpu().numpy()
        elif self._callableReadout is not None:
            h = self._callableReadout(h)
        return np.asarray(h)

    def toSpec(self) -> Dict[str, Any]:
        spec = super().toSpec()
        spec["name"] = self.name
        spec["familiesUsed"] = self.familiesUsed()
        spec["numLayers"] = len(self.layers)
        return spec


def composeNetwork(
    layers: Sequence[Any],
    encoder: Optional[Callable[[Any], Any]] = None,
    readout: Optional[Any] = None,
    name: str = "customLarshNet",
    *,
    autoFlatten: bool = False,
    evalTier: Union[str, EvalTier] = EvalTier.tier1Surrogate,
) -> LarshHybridStack:
    """Compose an arbitrary sequence of Family 1-4 layers into a ``LarshHybridStack``."""
    return LarshHybridStack(
        layers=layers,
        encoder=encoder,
        readout=readout,
        name=name,
        autoFlatten=autoFlatten,
        evalTier=evalTier,
    )


__all__ = [
    "LarshSpecBlock",
    "LarshConvSpecBlock",
    "LarshHybridStack",
    "composeNetwork",
]
