# Spectre 16 nm FinFET Circuit Simulations

This directory contains Cadence Spectre netlists, Verilog-A spike analyzers, Python campaign runners, and post-processing scripts for the 13T+1C Larsh Neuron across single-cell characterization, 4x4 coupled arrays, dynamical-systems probes, behavioral discovery waves, and the Domain 4 compute suite.

## PDK Redistribution Notice

No TSMC 16 nm FinFET PDK files, BSIM-CMG model cards, encrypted libraries, raw Spectre `.raw` PSF waveform directories, or proprietary foundry device I-V tables are redistributed in this repository. All foundry transistor models are governed by vendor non-disclosure agreements and require an independent TSMC N16ADFP license and a local Cadence Spectre installation to execute.

Standalone `.scs` decks contain explicit `<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>` include placeholders, and Python runner scripts resolve the model file path from an environment variable at runtime. Aggregate non-proprietary summary metrics (such as `array4x4Characterization/array4x4SummaryStats.json`) are included so analysis and comparison workflows remain documented without exposing foundry model data.

## Directory Layout

| Directory | Contents |
| :--- | :--- |
| `verilogA/` | Verilog-A spike frequency and energy analyzers (`spikeAnalyzerV2.va`, `spikeAnalyzerV3.va`). |
| `singleNeuronTesting/` | Canonical 13T+1C subcircuit template (`larshCell13t1c.scs`), standalone sweep decks (`dramWeightSweep.scs`, `dram2dStimWeightSweep.scs`, `vbiasThresholdSweep.scs`), and analysis scripts (`processDramSweep.py`, `process2dStimWeight.py`, `findVbiasThreshold.py`, `plotSpikeVerification.py`). |
| `weightFreqSweep10mV/` | Plotting script (`plotWeightFreq10mV.py`) for 10 mV fine-resolution DRAM weight-to-frequency sweeps. |
| `full3dCharacterization10mV/` | Merge and plotting script (`mergeAndPlot3d.py`) for 3D (`vdd`, `stim`, `vDram`) 10 mV characterization sweeps. |
| `array4x4Characterization/` | Coupled 4x4 array post-processing (`mergeAndPlot4x4.py`), waveform comparison against the 8-node continuous ODE library `larshNeuron` (`compare4x4Waveforms.py`), and aggregate summary statistics (`array4x4SummaryStats.json`). |
| `dynamicalSystems/` | Operating-point and transient probe decks (`d0Probe.scs`, `d0TranProbe.scs`) plus parallel Spectre runners (`runD0Probe.py`, `runD1Cat4.py`, `runD1FhnSupplement.py`, `runD1ReviewerAudit.py`, `runD2Cat3.py`). |
| `behaviorDiscovery/wave1Modulation/` | Wave 1 frequency, amplitude, and phase-modulation campaign runners and analysis (`runWave1.py`, `runWave1Supp.py`, `analyzeWave1.py`). |
| `behaviorDiscovery/wave2MultiplexSyncResonance/` | Wave 2 FDM multiplexing, series-stacked tail mixing, mutual synchronization, SHIL routing, and temporal resonance runners and analysis (`runWave2.py`, `runWave2Supp.py`, `analyzeWave2.py`, `analyzeWave2Supp.py`). |
| `behaviorDiscovery/domain4ComputeSuite/` | Domain 4 active mixing calibration, 9x9 four-quadrant signed multiplication, coupled 4-cell real/complex MVM tiles, K-scaling frontier, and waveform capture (`runDomain4Compute.py`, `captureMultWaveforms.py`). |
| `behaviorDiscovery/gauntletG1OperatorsPrecision/` | Gauntlet G1 analog operator linearity and precision verification scripts. |
| `behaviorDiscovery/gauntletG2SimultaneousLearning/` | Gauntlet G2 simultaneous inference and weight-update scripts. |
| `behaviorDiscovery/gauntletG3ShilEpPhase/` | Gauntlet G3 subharmonic injection locking (SHIL), equilibrium propagation, and phase computing scripts. |
| `behaviorDiscovery/gauntletG4TemporalVsaCfc/` | Gauntlet G4 temporal vector symbolic architecture and cross-frequency coupling scripts. |
| `behaviorDiscovery/gauntletG5NanoscaleReality/` | Gauntlet G5 nanoscale PVT corners, Monte Carlo mismatch, and interconnect/non-ideality stress scripts. |

### Canonical Subcircuit (`singleNeuronTesting/larshCell13t1c.scs`)

`larshCell13t1c.scs` defines the standalone 13T+1C subcircuit:

```spectre
subckt larshCell13t1c (vddRail gnd stim bl wl vbias out cap vgnd n1)
```

It contains the three-stage starved ring core (`M0`-`M5`), gated output shaper with diode-connected and bias-controlled footer (`M6`-`M9`), series-stacked tail modulator (`M10` driven by `stim`, `M12` driven by stored DRAM node `cap`), write-access transistor (`M11` gated by `wl` from bitline `bl`), and 10 fF storage capacitor (`C0`). All campaign runner scripts embed this exact 13T+1C topology (`l=16n nfin=2 w=58n multi=1 nf=1 sa=90n sb=90n`, `c=10f`).

## Prerequisites and PDK Configuration

1. Confirm `spectre` is available on your `PATH` and your Cadence license environment is configured on your simulation host.
2. Obtain access to the TSMC N16ADFP SPICE model usage file (`n16adfp_spice_model_v1d0_usage.scs`) under your own institutional or commercial license.
3. For Python campaign runners, export the model file path via `TSMC_N16_PDK_MODEL` (all runners also accept `TSMC_N16_PDK_INCLUDE` as a fallback):

```bash
export TSMC_N16_PDK_MODEL="/path/to/N16ADFP_SPICE_MODEL/n16adfp_spice_model_v1d0_usage.scs"
```

On Windows PowerShell:

```powershell
$env:TSMC_N16_PDK_MODEL = "\path\to\N16ADFP_SPICE_MODEL\n16adfp_spice_model_v1d0_usage.scs"
```

4. For standalone `.scs` decks (`singleNeuronTesting/*.scs`, `dynamicalSystems/*.scs`), replace the placeholder prefix `<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>` in the `include` line with the absolute directory containing `n16adfp_spice_model_v1d0_usage.scs`:

```spectre
include "<PATH_TO_TSMC_N16ADFP_SPICE_MODEL>/n16adfp_spice_model_v1d0_usage.scs" section=TTMacro_MOS_MOSCAP
```

### Documented Model Corner Sections

Scripts reference the following section names from `n16adfp_spice_model_v1d0_usage.scs`:

- `TTMacro_MOS_MOSCAP` -- Nominal typical-typical corner (default across decks and runners).
- `SSMacro_MOS_MOSCAP` -- Slow-slow corner (PVT audits).
- `FFMacro_MOS_MOSCAP` -- Fast-fast corner (PVT audits).
- `LocalMCOnly_MOS_MOSCAP` -- Local Monte Carlo mismatch section (statistical audits).

## Running Simulations Locally

### Standalone Spectre Decks

Run standalone `.scs` decks directly with Cadence Spectre. When feeding output waveforms into the `parseNutascii` post-processing scripts, request `-format nutascii`:

```bash
cd dynamicalSystems
spectre d0Probe.scs =log d0Probe.log
```

```bash
cd singleNeuronTesting
spectre -format nutascii dramWeightSweep.scs =log dramWeightSweep.log
```

### Python Campaign Runners

Campaign runners use only the Python 3.9+ standard library so they can run directly on headless EDA servers without NumPy or SciPy. Parallelism and output directories are configurable via CLI flags (`--workers`, `--outDir`, `--workRoot`):

```bash
# Quick Wave 1 sanity check
cd behaviorDiscovery/wave1Modulation
python3 runWave1.py --mode sanity --outDir ./results --workRoot ./tmpWork

# Full Wave 2 supplemental sweep (sharded across 16 workers)
cd ../wave2MultiplexSyncResonance
python3 runWave2Supp.py --mode all --workers 16 --outDir ./results --workRoot ./tmpWork

# Domain 4 compute suite and 4-quadrant multiplication waveform capture
cd ../domain4ComputeSuite
python3 runDomain4Compute.py --workers 16 --outDir ./results --workRoot ./tmpWork
python3 captureMultWaveforms.py --workers 4 --outDir ./wfOut --workRoot ./tmpWfCap

# Dynamical systems probes
cd ../../dynamicalSystems
python3 runD0Probe.py --workDir ./workD0Probe
python3 runD1Cat4.py --workers 16 --outDir ./resultsD1
```

### Post-Processing and Plotting Scripts

Analysis and plotting scripts default to paths relative to the script directory and accept `--dataDir` and `--outDir` arguments (plus `--rawFile` or `--csvFile` where applicable). These scripts require standard scientific Python packages (`numpy`, `pandas`, `matplotlib`, `scipy`) as listed in the repository root.

```bash
cd singleNeuronTesting
python3 processDramSweep.py --dataDir . --rawFile dramWeightSweep.raw --outDir ./plots

cd ../behaviorDiscovery/wave1Modulation
python3 analyzeWave1.py --dataDir ./results --outDir ./plots
```

## License and Patent Notice

All software, netlist templates, Verilog-A modules, and scripts in this directory are licensed under the BSD 3-Clause License; see [LICENSE](../LICENSE).

The BSD 3-Clause license grants software copyright rights only and does not grant any express or implied patent rights. See [PATENT_NOTICE.md](../PATENT_NOTICE.md) (University of Oklahoma Docket No. OU 2026-050).
