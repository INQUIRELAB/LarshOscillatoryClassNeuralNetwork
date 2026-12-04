# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

"""Exact core transistor, tile, capacitor, MAC, and periphery-amortization accounting."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..families.baseFamily import (
    LarshFamilyModule,
    hasTorch,
    mod6TileDim,
    nn,
    transistorsPerCell,
    transistorsPerDiffPair,
)


def _lookup(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def countDenseCoreTransistors(
    dims: Sequence[int],
    differential26t: bool = True,
    tileDim: int = mod6TileDim,
) -> Dict[str, Any]:
    """Count exact D=16 Mod-6 core tiles and active transistors for a dense cascade.

    Parameters
    ----------
    dims : sequence of int
        Layer widths ``[d0, d1, ..., dL]`` including input and output dimensions.
    differential26t : bool
        When True each tile uses a 26T+2C differential pair; otherwise 13T+1C.
    tileDim : int
        Input tones packed into one Mod-6 I/Q tile (default 16).
    """
    dimsList = [int(d) for d in dims]
    if len(dimsList) < 2:
        raise ValueError(f"dims must contain at least 2 entries, got {dimsList}.")
    if any(d <= 0 for d in dimsList):
        raise ValueError(f"All layer widths must be positive, got {dimsList}.")
    td = int(tileDim)
    if td <= 0:
        raise ValueError(f"tileDim must be positive, got {tileDim}.")

    tPerTile = transistorsPerDiffPair if differential26t else transistorsPerCell
    cPerTile = 2 if differential26t else 1
    tilesTotal = 0
    macsTotal = 0
    perLayerT: List[int] = []
    perLayer: List[Dict[str, Any]] = []

    for idx, (dIn, dOut) in enumerate(zip(dimsList[:-1], dimsList[1:])):
        nTilesIn = (dIn + td - 1) // td
        layerTiles = nTilesIn * dOut
        layerT = layerTiles * tPerTile
        layerMacs = dIn * dOut
        layerCaps = layerTiles * cPerTile
        tilesTotal += layerTiles
        macsTotal += layerMacs
        perLayerT.append(layerT)
        perLayer.append({
            "name": f"dense{idx + 1}",
            "kind": "fc",
            "dIn": dIn,
            "dOut": dOut,
            "coreTransistors": layerT,
            "timeMuxTransistors": layerT,
            "unrolledTransistors": layerT,
            "numD16Tiles": layerTiles,
            "numMacs": layerMacs,
            "numCapacitors": layerCaps,
        })

    coreT = int(tilesTotal * tPerTile)
    return {
        "numD16Tiles": int(tilesTotal),
        "coreTransistors": coreT,
        "timeMuxTransistors": coreT,
        "unrolledTransistors": coreT,
        "numMacs": int(macsTotal),
        "numCapacitors": int(tilesTotal * cPerTile),
        "perLayerTransistors": perLayerT,
        "perLayer": perLayer,
    }


def countConvCoreTransistors(
    layers: Sequence[Mapping[str, Any]],
    differential26t: bool = True,
    tileDim: int = mod6TileDim,
) -> Dict[str, Any]:
    """Count time-multiplexed and spatially unrolled core transistors for CNN layers.

    All 2x2 average-pooling stages represent 4-wire passive resistive or current
    averaging and contribute strictly 0 extra active transistors. Divisive
    normalization (``divnorm``) and anti-phase error summing (``antiphase``) also
    contribute 0 extra active transistors.
    """
    td = int(tileDim)
    if td <= 0:
        raise ValueError(f"tileDim must be positive, got {tileDim}.")
    tPerTile = transistorsPerDiffPair if differential26t else transistorsPerCell
    cPerTile = 2 if differential26t else 1
    muxTiles = 0
    unrollTiles = 0
    macsTotal = 0
    perLayer: List[Dict[str, Any]] = []

    for idx, layer in enumerate(layers):
        kind = str(layer["kind"]).strip().lower()
        if kind == "conv":
            cIn = int(_lookup(layer, "cIn", "c_in"))
            cOut = int(_lookup(layer, "cOut", "c_out"))
            k = int(_lookup(layer, "k", "kernelSize", "kernel_size"))
            hOut = int(_lookup(layer, "hOut", "h_out", default=1))
            wOut = int(_lookup(layer, "wOut", "w_out", default=hOut))
            dIn = cIn * k * k
            nPos = hOut * wOut
            tIn = (dIn + td - 1) // td
            lMux = tIn * cOut
            lUnroll = lMux * nPos
            lMacs = dIn * cOut * nPos
        elif kind == "dw":
            c = int(_lookup(layer, "c", "channels", "cIn", "c_in"))
            k = int(_lookup(layer, "k", "kernelSize", "kernel_size"))
            hOut = int(_lookup(layer, "hOut", "h_out", default=1))
            wOut = int(_lookup(layer, "wOut", "w_out", default=hOut))
            dIn = k * k
            nPos = hOut * wOut
            tIn = (dIn + td - 1) // td
            lMux = tIn * c
            lUnroll = lMux * nPos
            lMacs = dIn * c * nPos
        elif kind == "pw":
            cIn = int(_lookup(layer, "cIn", "c_in"))
            cOut = int(_lookup(layer, "cOut", "c_out"))
            hOut = int(_lookup(layer, "hOut", "h_out", default=1))
            wOut = int(_lookup(layer, "wOut", "w_out", default=hOut))
            nPos = hOut * wOut
            tIn = (cIn + td - 1) // td
            lMux = tIn * cOut
            lUnroll = lMux * nPos
            lMacs = cIn * cOut * nPos
        elif kind == "fc":
            dIn = int(_lookup(layer, "dIn", "d_in"))
            dOut = int(_lookup(layer, "dOut", "d_out"))
            tIn = (dIn + td - 1) // td
            lMux = tIn * dOut
            lUnroll = lMux
            lMacs = dIn * dOut
        elif kind in ("avgpool2x2", "avgpool", "divnorm", "antiphase", "xerr"):
            lMux = 0
            lUnroll = 0
            lMacs = 0
        else:
            raise ValueError(f"Unsupported conv descriptor kind {kind!r} at index {idx}.")

        muxTiles += lMux
        unrollTiles += lUnroll
        macsTotal += lMacs
        perLayer.append({
            "name": str(layer.get("name", f"{kind}{idx + 1}")),
            "kind": kind,
            "coreTransistors": int(lMux * tPerTile),
            "timeMuxTransistors": int(lMux * tPerTile),
            "unrolledTransistors": int(lUnroll * tPerTile),
            "numD16Tiles": int(lMux),
            "numTilesUnrolled": int(lUnroll),
            "numMacs": int(lMacs),
            "numCapacitors": int(lMux * cPerTile),
        })

    return {
        "numTilesTimeMux": int(muxTiles),
        "numTilesUnrolled": int(unrollTiles),
        "numD16Tiles": int(muxTiles),
        "timeMuxTransistors": int(muxTiles * tPerTile),
        "unrolledTransistors": int(unrollTiles * tPerTile),
        "coreTransistors": int(muxTiles * tPerTile),
        "numMacs": int(macsTotal),
        "numCapacitors": int(muxTiles * cPerTile),
        "unrolledCapacitors": int(unrollTiles * cPerTile),
        "avgPoolExtraActiveTransistors": 0,
        "perLayer": perLayer,
    }


def buildPeripheryAmortization(
    cal: Mapping[str, Any],
    arrayWidths: Sequence[int] = (16, 64, 256, 1024, 4096),
    pLoSharedUw: float = 1800.0,
    pDacSharedUw: float = 450.0,
    eAdcPerTileFj: float = 45.0,
) -> Dict[str, Any]:
    """Build core-versus-periphery energy amortization table across array widths.

    Core tile energy comes from the 8-node 16 nm FinFET ODE calibration dictionary.
    Shared 8-tone RF LO synthesizer (1.8 mW), DAC bus driver (0.45 mW), and 6-7 bit
    16 nm SAR ADC IF readout (45 fJ per tile) are first-order analytical bounds.
    """
    m75 = _lookup(cal, "mod6_0p75_26t_tw050", "mod60p7526tTw050")
    m60 = _lookup(cal, "mod6_0p60_13t_tw075", "mod60p6013tTw075")
    if m75 is None or m60 is None:
        raise KeyError(
            "Calibration dict must include 0.75 V 26T (tw=0.50) and 0.60 V 13T (tw=0.75) entries."
        )
    tWinNs = float(_lookup(m75, "tWinNs", "t_win_ns"))
    eCore26 = float(_lookup(m75, "energyFjPerD16Tile", "energy_fj_per_d16_tile"))
    eCore13 = float(_lookup(m60, "energyFjPerD16Tile", "energy_fj_per_d16_tile"))

    rows: List[Dict[str, Any]] = []
    for nArrRaw in arrayWidths:
        nArr = int(nArrRaw)
        if nArr <= 0:
            raise ValueError(f"Array width must be positive, got {nArr}.")
        eLoPerTile = (float(pLoSharedUw) * tWinNs) / float(nArr)
        eDacPerTile = (float(pDacSharedUw) * tWinNs) / float(nArr)
        eTot26 = eCore26 + eLoPerTile + eDacPerTile + float(eAdcPerTileFj)
        eTot13 = eCore13 + eLoPerTile + eDacPerTile + float(eAdcPerTileFj)
        rows.append({
            "arrayTilesN": nArr,
            "totalMacsPerWindow": nArr * mod6TileDim,
            "coreFjPerMac0p75v26t": eCore26 / 16.0,
            "sysFjPerMac0p75v26t": eTot26 / 16.0,
            "coreTopsPerW0p75v26t": 2000.0 / max(eCore26 / 16.0, 1.0e-9),
            "sysTopsPerW0p75v26t": 2000.0 / max(eTot26 / 16.0, 1.0e-9),
            "coreSharePct0p75v26t": 100.0 * eCore26 / max(eTot26, 1.0e-9),
            "coreFjPerMac0p60v13t": eCore13 / 16.0,
            "sysFjPerMac0p60v13t": eTot13 / 16.0,
            "sysTopsPerW0p60v13t": 2000.0 / max(eTot13 / 16.0, 1.0e-9),
            "periphLoFjPerMac": eLoPerTile / 16.0,
            "periphDacFjPerMac": eDacPerTile / 16.0,
            "periphAdcFjPerMac": float(eAdcPerTileFj) / 16.0,
        })

    return {
        "note": (
            "Core tile energies come from the 16 nm FinFET 8-node continuous ODE model. "
            "Shared LO (1.8 mW), DAC bus (0.45 mW), and 16 nm SAR ADC (45 fJ/tile readout) "
            "are first-order analytical amortization estimates."
        ),
        "tWinNs0p75v": tWinNs,
        "rows": rows,
    }


def _rescaleBreakdownForDiff(
    breakdown: Dict[str, Any], differential26t: bool
) -> Dict[str, Any]:
    """Recompute D=16 tile-based transistor counts if caller explicitly overrides pairing."""
    out = dict(breakdown)
    tPerTile = transistorsPerDiffPair if differential26t else transistorsPerCell
    cPerTile = 2 if differential26t else 1
    tiles = int(out.get("numD16Tiles", 0))
    if tiles > 0 and out.get("coreTransistors", 0) in (tiles * 13, tiles * 26):
        out["coreTransistors"] = tiles * tPerTile
        out["timeMuxTransistors"] = tiles * tPerTile
        unrollBase = int(out.get("unrolledTransistors", tiles * tPerTile))
        oldUnit = 26 if breakdown["coreTransistors"] == tiles * 26 else 13
        unrollTiles = unrollBase // max(oldUnit, 1)
        out["unrolledTransistors"] = unrollTiles * tPerTile
        out["numCapacitors"] = tiles * cPerTile
    return out


def _estimateTorchModule(mod: Any, differential26t: Optional[bool]) -> Dict[str, Any]:
    """Sum active transistor breakdowns recursively over a plain torch.nn.Module."""
    useDiff = True if differential26t is None else bool(differential26t)
    tPerTile = transistorsPerDiffPair if useDiff else transistorsPerCell
    cPerTile = 2 if useDiff else 1
    coreT = 0
    muxT = 0
    unrollT = 0
    tiles = 0
    macs = 0
    caps = 0
    perLayer: List[Dict[str, Any]] = []

    def _walk(prefix: str, node: Any) -> None:
        nonlocal coreT, muxT, unrollT, tiles, macs, caps
        if isinstance(node, LarshFamilyModule):
            sub = node.coreTransistorBreakdown()
            if differential26t is not None:
                sub = _rescaleBreakdownForDiff(sub, bool(differential26t))
            coreT += int(sub["coreTransistors"])
            muxT += int(sub["timeMuxTransistors"])
            unrollT += int(sub["unrolledTransistors"])
            tiles += int(sub["numD16Tiles"])
            macs += int(sub["numMacs"])
            caps += int(sub["numCapacitors"])
            subLayers = sub.get("perLayer") or []
            if subLayers:
                for entry in subLayers:
                    labeled = dict(entry)
                    labeled["name"] = f"{prefix}.{entry['name']}" if (prefix and entry.get("name")) else (prefix or entry.get("name", ""))
                    perLayer.append(labeled)
            else:
                perLayer.append({
                    "name": prefix or type(node).__name__,
                    "type": type(node).__name__,
                    "coreTransistors": int(sub["coreTransistors"]),
                    "timeMuxTransistors": int(sub["timeMuxTransistors"]),
                    "unrolledTransistors": int(sub["unrolledTransistors"]),
                    "numD16Tiles": int(sub["numD16Tiles"]),
                    "numMacs": int(sub["numMacs"]),
                    "numCapacitors": int(sub["numCapacitors"]),
                })
            return

        if nn is not None and isinstance(node, nn.Linear):
            lTiles = ((node.in_features + mod6TileDim - 1) // mod6TileDim) * node.out_features
            lT = lTiles * tPerTile
            lMacs = node.in_features * node.out_features
            lCaps = lTiles * cPerTile
            coreT += lT
            muxT += lT
            unrollT += lT
            tiles += lTiles
            macs += lMacs
            caps += lCaps
            perLayer.append({
                "name": prefix or "linear",
                "type": "Linear",
                "coreTransistors": lT,
                "timeMuxTransistors": lT,
                "unrolledTransistors": lT,
                "numD16Tiles": lTiles,
                "numMacs": lMacs,
                "numCapacitors": lCaps,
            })
            return

        if nn is not None and isinstance(node, nn.Conv2d):
            kh, kw = node.kernel_size
            fanIn = (node.in_channels // node.groups) * kh * kw
            lTiles = ((fanIn + mod6TileDim - 1) // mod6TileDim) * node.out_channels
            lT = lTiles * tPerTile
            lMacs = fanIn * node.out_channels
            lCaps = lTiles * cPerTile
            coreT += lT
            muxT += lT
            unrollT += lT
            tiles += lTiles
            macs += lMacs
            caps += lCaps
            perLayer.append({
                "name": prefix or "conv2d",
                "type": "Conv2d",
                "coreTransistors": lT,
                "timeMuxTransistors": lT,
                "unrolledTransistors": lT,
                "numD16Tiles": lTiles,
                "numMacs": lMacs,
                "numCapacitors": lCaps,
            })
            return

        if nn is not None and isinstance(node, (nn.AvgPool2d, nn.Dropout, nn.Identity, nn.Flatten)):
            return

        for cname, child in node.named_children():
            _walk(f"{prefix}.{cname}" if prefix else cname, child)

    _walk("", mod)
    return {
        "coreTransistors": coreT,
        "timeMuxTransistors": muxT,
        "unrolledTransistors": unrollT,
        "numD16Tiles": tiles,
        "numMacs": macs,
        "numCapacitors": caps,
        "perLayer": perLayer,
    }


def estimateTransistorCount(
    target: Any,
    differential26t: Optional[bool] = None,
    includeBreakdown: bool = False,
) -> Union[int, Dict[str, Any]]:
    """Estimate active core transistor count for a module, stack, ModelSpec, or dict.

    Parameters
    ----------
    target : LarshFamilyModule, torch.nn.Module, ModelSpec, dict, or sequence
        Object describing a Larsh Neuron circuit, layer, network, or layer spec.
    differential26t : bool, optional
        Explicitly override differential 26T (True) vs single-ended 13T (False)
        for dense/conv specifications or tile-based modules.
    includeBreakdown : bool
        When True return a dictionary containing ``coreTransistors``,
        ``timeMuxTransistors``, ``unrolledTransistors``, ``numD16Tiles``,
        ``numMacs``, ``numCapacitors``, and ``perLayer``.
    """
    useDiff = True if differential26t is None else bool(differential26t)

    if isinstance(target, LarshFamilyModule):
        res = target.coreTransistorBreakdown()
        if differential26t is not None:
            res = _rescaleBreakdownForDiff(res, bool(differential26t))
    elif hasTorch and nn is not None and isinstance(target, nn.Module):
        res = _estimateTorchModule(target, differential26t)
    elif hasattr(target, "coreTransistorBreakdown") and callable(target.coreTransistorBreakdown):
        res = dict(target.coreTransistorBreakdown())
        if differential26t is not None:
            res = _rescaleBreakdownForDiff(res, bool(differential26t))
    elif hasattr(target, "standardTransistors") and hasattr(target, "code"):
        coreT = int(target.standardTransistors)
        res = {
            "coreTransistors": coreT,
            "timeMuxTransistors": coreT,
            "unrolledTransistors": coreT,
            "numD16Tiles": int(getattr(target, "standardTiles", 0)),
            "numMacs": int(getattr(target, "standardMacs", 0)),
            "numCapacitors": int(coreT // transistorsPerCell),
            "perLayer": [],
            "modelCode": str(target.code),
        }
    elif isinstance(target, Mapping):
        if "coreTransistors" in target:
            coreT = int(target["coreTransistors"])
            res = {
                "coreTransistors": coreT,
                "timeMuxTransistors": int(target.get("timeMuxTransistors", coreT)),
                "unrolledTransistors": int(target.get("unrolledTransistors", coreT)),
                "numD16Tiles": int(target.get("numD16Tiles", 0)),
                "numMacs": int(target.get("numMacs", 0)),
                "numCapacitors": int(target.get("numCapacitors", coreT // transistorsPerCell)),
                "perLayer": list(target.get("perLayer", [])),
            }
        elif "layers" in target:
            diffFlag = bool(target.get("differential26t", useDiff)) if differential26t is None else useDiff
            res = countConvCoreTransistors(target["layers"], differential26t=diffFlag)
        elif "dims" in target:
            diffFlag = bool(target.get("differential26t", useDiff)) if differential26t is None else useDiff
            res = countDenseCoreTransistors(target["dims"], differential26t=diffFlag)
        elif "kind" in target:
            res = countConvCoreTransistors([target], differential26t=useDiff)
        else:
            raise ValueError(
                "Dictionary target must contain 'dims', 'layers', 'kind', or 'coreTransistors'."
            )
    elif isinstance(target, (list, tuple)) and len(target) > 0:
        if all(isinstance(x, int) for x in target):
            res = countDenseCoreTransistors(target, differential26t=useDiff)
        elif all(isinstance(x, Mapping) for x in target):
            res = countConvCoreTransistors(target, differential26t=useDiff)
        else:
            coreT = muxT = unrollT = tiles = macs = caps = 0
            perLayer: List[Dict[str, Any]] = []
            for idx, item in enumerate(target):
                sub = estimateTransistorCount(item, differential26t=differential26t, includeBreakdown=True)
                assert isinstance(sub, dict)
                coreT += int(sub["coreTransistors"])
                muxT += int(sub["timeMuxTransistors"])
                unrollT += int(sub["unrolledTransistors"])
                tiles += int(sub["numD16Tiles"])
                macs += int(sub["numMacs"])
                caps += int(sub["numCapacitors"])
                perLayer.append({"name": f"item{idx}", **sub})
            res = {
                "coreTransistors": coreT,
                "timeMuxTransistors": muxT,
                "unrolledTransistors": unrollT,
                "numD16Tiles": tiles,
                "numMacs": macs,
                "numCapacitors": caps,
                "perLayer": perLayer,
            }
    else:
        raise TypeError(
            f"Unsupported target type {type(target).__name__} for estimateTransistorCount."
        )

    if includeBreakdown:
        return res
    return int(res["coreTransistors"])


__all__ = [
    "countDenseCoreTransistors",
    "countConvCoreTransistors",
    "buildPeripheryAmortization",
    "estimateTransistorCount",
]
