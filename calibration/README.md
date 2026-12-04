# 16 nm FinFET Compact-Model Calibration

This directory contains the compact generalized EKV / Virtual-Source parameter sets and calibration scripts used to parameterize the `16nmFINFET` 8-node continuous physical ODE model in `larshNeuron.core.processes`.

## NDA and Redistribution Notice

No proprietary TSMC BSIM-CMG model cards, foundry PDK decks, or raw foundry device I-V and transient waveform CSV tables are redistributed in this repository. Only the compact analytical surrogate parameters below (fitted to typical-typical 27 C behavior of minimum-length 2-fin devices) are committed.

## Included Compact Parameter Files

- `fitted16nmFinfet.json`: Stage-1 isolated NMOS and PMOS 12-parameter decoupled EKV/Virtual-Source DC I-V fits (`nmos`, `pmos`) plus Stage-2 joint multi-VDD scalar and phase-aligned waveform capacitance fits (`parasitics`), alongside aggregate Stage-1 and Stage-2 error summaries (`stage1Nmos`, `stage1Pmos`, `stage2Circuit`).
- `fineTuned16nmFinfet.json`: Stage-3 warm-started fine-tuning parameter set across the 0.3 V to 0.9 V eDRAM weight sweep and multi-VDD cube anchors, including overdrive-dependent ring inversion capacitance (`cRingOdCoeff`) and PMOS/NMOS triode Meyer capacitances (`cTriodeP`, `cTriodeN`).
- `joint4x4Finfet16nm.json`: Joint single-neuron and 4x4 shared-bus array pure-capacitance calibration with Stage-1 I-V parameters held locked.

All JSON keys use `lowerCamelCase` matching the `TransistorParams` and `CircuitParasitics` dataclasses in `larshNeuron.core.processes` (including `cTailExtra` for the shared diffusion capacitance on the series-stacked tail mid-node `net10` between M10 and M12).

## Regenerating Reference Data and Re-Running Calibration

Researchers holding a valid TSMC N16ADFP PDK license and a local Cadence Spectre installation can regenerate `calibration/referenceData/` and re-run the fitting pipeline:

1. Point `TSMC_N16_PDK_INCLUDE` to your licensed model usage deck:
   ```bash
   export TSMC_N16_PDK_INCLUDE="<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs"
   ```
2. Run local Spectre extraction (requires `spectre` on `PATH`):
   ```bash
   python calibration/extractReferenceData.py
   ```
   This populates `calibration/referenceData/` with `nmos_iv_tt.csv`, `pmos_iv_tt.csv`, and seven 8-node transient waveform CSVs spanning `VDD = 0.40..0.90 V`.
3. Optionally supply the 3D characterization cube (`LARSH_3D_CUBE_PATH`, default `calibration/referenceData/full3dCube.npz`) and eDRAM weight sweep raw file (`LARSH_WEIGHT_SWEEP_RAW`, default `calibration/referenceData/dramWeightSweep.raw`), then run the fitting scripts:
   ```bash
   python calibration/fit16nmProcess.py
   python calibration/fineTune16nmProcess.py
   python calibration/jointCalibrate4x4.py
   ```
