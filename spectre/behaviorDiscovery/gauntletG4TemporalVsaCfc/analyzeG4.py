#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Gauntlet Stage G4 falsification audit and plotting suite.
Reads CSVs from ./data/ and generates:
  - g4_summary_report.json
  - plots/fig_g4_a_jeffress_stdp.png
  - plots/fig_g4_b_vsa_binding.png
  - plots/fig_g4_c_divnorm_specff.png
  - plots/fig_g4_d_theta_gamma_cfc.png
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

baseDir = Path(__file__).resolve().parent
dataDir = baseDir / "data"
wfDir = dataDir / "waveforms"
plotDir = baseDir / "plots"
plotDir.mkdir(parents=True, exist_ok=True)


def loadCsv(name: str) -> list[dict]:
    path = dataDir / name
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def loadWf(name: str) -> dict[str, np.ndarray]:
    path = wfDir / name
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = {k: [] for k in reader.fieldnames}
        for row in reader:
            for k in reader.fieldnames:
                cols[k].append(float(row[k]))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def pearsonR2(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-18 or np.std(b) < 1e-18:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return float(c * c)


def fitCarandiniHeeger1d(sVals: np.ndarray, yVals: np.ndarray):
    """
    Fit Carandini-Heeger divisive suppression curve y(s) = y_floor + (y0 - y_floor) / (1 + (s / s50)^n)
    via deterministic grid search and linear least squares on (y_floor, y_span).
    Returns (bestR2, yPred, paramsDict).
    """
    bestR2 = -1.0
    bestPred = np.zeros_like(yVals)
    bestP = {}
    sMax = max(float(np.max(sVals)), 1e-3)
    for nExp in np.linspace(0.6, 5.0, 45):
        for s50 in np.linspace(0.05 * sMax, 1.5 * sMax, 80):
            basis = 1.0 / (1.0 + (np.maximum(sVals, 0.0) / s50) ** nExp)
            designX = np.column_stack([np.ones_like(basis), basis])
            coef, _, _, _ = np.linalg.lstsq(designX, yVals, rcond=None)
            a, b = float(coef[0]), float(coef[1])
            if b < 0:
                continue
            yHat = a + b * basis
            ssRes = float(np.sum((yVals - yHat) ** 2))
            ssTot = float(np.sum((yVals - np.mean(yVals)) ** 2))
            r2 = 1.0 - ssRes / max(ssTot, 1e-24)
            if r2 > bestR2:
                bestR2 = r2
                bestPred = yHat
                bestP = {"y_floor": round(a, 5), "y_span": round(b, 5), "s50": round(float(s50), 4), "n": round(float(nExp), 2)}
    return float(bestR2), bestPred, bestP


def auditG4a():
    cal = loadCsv("g4a_jeffress_delay_cal.csv")
    tr = loadCsv("g4a_jeffress_stdp_train.csv")
    tn = loadCsv("g4a_jeffress_tuning_before_after.csv")
    out = {}

    if cal:
        ws = [float(r["w1_V"]) for r in cal]
        dts = [float(r["dt_arr_ps"]) for r in cal]
        out["delay_cal"] = {
            "w_min_V": min(ws),
            "w_max_V": max(ws),
            "dt_at_wmax_ps": round(dts[-1], 2),
            "dt_at_wmin_ps": round(dts[0], 2),
            "tau_span_ps": round(dts[0] - dts[-1], 2),
            "monotonic": all(dts[i] >= dts[i + 1] - 0.15 for i in range(len(dts) - 1)),
        }

    if tr:
        byT = {}
        for tid in sorted(set(r["target_id"] for r in tr)):
            sub = sorted([r for r in tr if r["target_id"] == tid], key=lambda r: int(r["epoch"]))
            r0, rf = sub[0], sub[-1]
            epConv = next((int(r["epoch"]) for r in sub if float(r["sw_bus2_target_V"]) >= 0.60 and float(r["contrast_dB"]) >= 15.0), -1)
            byT[tid] = {
                "lag_target_ps": float(r0["lag_target_ps"]),
                "init_sw_target_V": float(r0["sw_bus2_target_V"]),
                "final_sw_target_V": float(rf["sw_bus2_target_V"]),
                "final_sw_distract_V": float(rf["sw_bus2_distract_V"]),
                "final_contrast_dB": float(rf["contrast_dB"]),
                "init_dt_arr_ps": float(r0["dt_arr_target_ps"]),
                "final_dt_arr_ps": float(rf["dt_arr_target_ps"]),
                "final_w0_V": float(rf["w0_V"]),
                "final_w1_V": float(rf["w1_V"]),
                "converged_epoch": epConv,
                "mean_p_52T_uW": round(statistics.mean(float(r["p_total_uW"]) for r in sub), 2),
            }
        out["stdp_training"] = byT

    if tn:
        peaks = {}
        for key in sorted(set((r["target_id"], r["stage"]) for r in tn)):
            sub = [r for r in tn if (r["target_id"], r["stage"]) == key]
            best = max(sub, key=lambda r: float(r["sw_bus2_V"]))
            minOff = min(float(r["sw_bus2_V"]) for r in sub)
            peaks[f"{key[0]}_{key[1]}"] = {
                "peak_lag_ps": float(best["lag_ps"]),
                "peak_sw_bus2_V": float(best["sw_bus2_V"]),
                "min_off_sw_V": round(minOff, 4),
                "peak_to_floor_dB": round(20.0 * math.log10(max(float(best["sw_bus2_V"]), 1e-4) / max(minOff, 1e-4)), 2),
            }
        out["tuning_curves"] = peaks

    st = out.get("stdp_training", {})
    tNegKey = next((k for k in st if "neg" in k), "T_neg6")
    tPosKey = next((k for k in st if "pos" in k), "T_pos6")
    gNeg = (
        st.get(tNegKey, {}).get("final_sw_target_V", 0.0) >= 0.60
        and st.get(tNegKey, {}).get("final_contrast_dB", 0.0) >= 15.0
        and abs(st.get(tNegKey, {}).get("final_dt_arr_ps", 99.0)) <= 2.0
    )
    gPos = (
        st.get(tPosKey, {}).get("final_sw_target_V", 0.0) >= 0.60
        and st.get(tPosKey, {}).get("final_contrast_dB", 0.0) >= 15.0
        and abs(st.get(tPosKey, {}).get("final_dt_arr_ps", 99.0)) <= 2.0
    )
    out["gates"] = {
        "T_neg_learned_pass": gNeg,
        "T_pos_learned_pass": gPos,
        "status": "PASS" if (gNeg and gPos) else "FAIL",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle("Stage G4a: Closed-Loop n1-Adler-Jeffress STDP Delay-Line Learning (52T, 16 nm FinFET)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    if cal:
        ws = [float(r["w1_V"]) * 1e3 for r in cal]
        ts = [float(r["dt_arr_ps"]) - float(cal[-1]["dt_arr_ps"]) for r in cal]
        ax.plot(ws, ts, "o-", color="#1f77b4", lw=2.2, ms=6, label="n1-Injected 1:1 Adler Δτ(w₁) (25 GHz)")
        ax.set_title(f"A. Monotonic 1:1 Adler eDRAM Delay Curve (Span={out['delay_cal']['tau_span_ps']:.1f} ps)")
        ax.set_xlabel("eDRAM Weight w₁ (mV)")
        ax.set_ylabel("Added Spike Arrival Delay Δτ (ps)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[0, 1]
    if tr:
        for tid, col, mk in ((tNegKey, "#1f77b4", "o"), (tPosKey, "#2ca02c", "s")):
            sub = sorted([r for r in tr if r["target_id"] == tid], key=lambda r: int(r["epoch"]))
            if not sub:
                continue
            eps = [int(r["epoch"]) for r in sub]
            ax.plot(eps, [float(r["sw_bus2_target_V"]) for r in sub], f"{mk}-", color=col, lw=2.0, label=f"{tid} Target (bus₂)")
            ax.plot(eps, [float(r["sw_bus2_distract_V"]) for r in sub], f"{mk}--", color=col, lw=1.3, alpha=0.65, label=f"{tid} Distractor")
        ax.axhline(0.60, color="gray", ls=":", lw=1.2, label="Full-Rail Gate (0.60 V)")
        ax.set_title("B. Closed-Loop Local Jeffress-STDP Convergence")
        ax.set_xlabel("Spectre STDP Update Step")
        ax.set_ylabel("L2 Coincidence Output Swing (V)")
        ax.set_ylim(-0.05, 1.32)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, ncol=2, loc="upper center")

    ax = axes[1, 0]
    if tn:
        lagN = st.get(tNegKey, {}).get("lag_target_ps", -6.0)
        lagP = st.get(tPosKey, {}).get("lag_target_ps", +6.0)
        specs = [
            (("baseline", "before"), "Initial w=(w_mid,w_mid) [0 ps]", "#7f7f7f", "--"),
            ((tNegKey, "after"),     f"Learned {tNegKey} [{lagN:+.0f} ps]", "#1f77b4", "-"),
            ((tPosKey, "after"),     f"Learned {tPosKey} [{lagP:+.0f} ps]", "#2ca02c", "-"),
        ]
        for key, lbl, col, ls in specs:
            sub = sorted([r for r in tn if (r["target_id"], r["stage"]) == key], key=lambda r: float(r["lag_ps"]))
            if sub:
                ax.plot([float(r["lag_ps"]) for r in sub], [float(r["sw_bus2_V"]) for r in sub], ls, marker="o", ms=4, lw=2.0, color=col, label=lbl)
        ax.axvline(lagN, color="#1f77b4", ls=":", alpha=0.6)
        ax.axvline(lagP, color="#2ca02c", ls=":", alpha=0.6)
        ax.set_title("C. Picosecond Delay-Line Receptive Fields (Before vs After)")
        ax.set_xlabel("Input Inter-Channel Lag Δt_in (ps)")
        ax.set_ylabel("L2 Coincidence Output Swing (V)")
        ax.set_ylim(-0.05, 1.35)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, ncol=2, loc="upper center")

    ax = axes[1, 1]
    w9T = loadWf(f"wf_g4a_{tNegKey}_ep9.csv")
    w9D = loadWf(f"wf_g4a_{tNegKey}_ep9_dist.csv")
    if w9T and w9D:
        tNs = (w9T["time_s"] - w9T["time_s"][0]) * 1e9
        lagN = st.get(tNegKey, {}).get("lag_target_ps", -7.0)
        cdbN = st.get(tNegKey, {}).get("final_contrast_dB", 0.0)
        ax.plot(tNs, w9T["bus2_V"], "-", color="#1f77b4", lw=1.8, label=f"Learned Target ({lagN:+.0f} ps: Full-Rail)")
        ax.plot(tNs, w9D["bus2_V"], "--", color="#d62728", lw=1.8, label=f"Distractor ({-lagN:+.0f} ps: Silent Floor)")
        ax.set_title(f"D. Post-STDP Live bus₂ Readout ({cdbN:+.1f} dB Discrimination)")
        ax.set_xlabel("Steady-State Time Window (ns)")
        ax.set_ylabel("L2 Coincidence Output bus₂ (V)")
        ax.set_ylim(-0.12, 1.25)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plotDir / "fig_g4_a_jeffress_stdp.png")
    plt.close(fig)
    return out


def auditG4b():
    vsa = loadCsv("g4b_vsa16_role_filler.csv")
    kv = loadCsv("g4b_kv8_bundled_memory.csv")
    out = {}

    if vsa:
        for topo in ("13T", "26T"):
            sub = [r for r in vsa if r["topo"] == topo and int(r["role_idx"]) >= 0]
            ctrls = [r for r in vsa if r["topo"] == topo and int(r["role_idx"]) < 0]
            if not sub:
                continue
            mat = np.zeros((4, 4))
            for r in sub:
                mat[int(r["role_idx"]), int(r["cand_filler_idx"])] = float(r["if_cos_GHz"])
            sgn = 1.0 if np.mean(np.diag(mat)) >= 0 else -1.0
            matS = mat * sgn
            diag = np.diag(matS)
            off = np.array([matS[i, j] for i in range(4) for j in range(4) if i != j])
            recallOk = sum(1 for i in range(4) if int(np.argmax(matS[i])) == i)
            worstMarginDb = 20.0 * math.log10(max(float(np.min(diag)), 1e-9) / max(float(np.max(np.abs(off))), 1e-9))
            rmsMarginDb = 20.0 * math.log10(max(float(np.mean(diag)), 1e-9) / max(float(np.sqrt(np.mean(off ** 2))), 1e-9))
            ctrlMax = max(abs(float(r["if_cos_GHz"])) for r in ctrls) if ctrls else 0.0
            out[f"vsa16_{topo}"] = {
                "recall_accuracy": f"{recallOk}/4",
                "recall_pct": round(100.0 * recallOk / 4.0, 1),
                "min_match_GHz": round(float(np.min(diag)), 6),
                "max_distract_GHz": round(float(np.max(np.abs(off))), 6),
                "worst_margin_dB": round(worstMarginDb, 2),
                "rms_snr_dB": round(rmsMarginDb, 2),
                "zero_ctrl_max_GHz": round(ctrlMax, 6),
                "mean_p_uW": round(statistics.mean(float(r["p_total_uW"]) for r in sub), 2),
                "matrix_GHz": [[round(float(matS[i, j]), 5) for j in range(4)] for i in range(4)],
            }

    if kv:
        for topo in ("13T", "26T"):
            sub = sorted([r for r in kv if r["topo"] == topo], key=lambda r: int(r["query_idx"]))
            if not sub:
                continue
            trV = np.array([float(r["true_val"]) for r in sub])
            msV = np.array([float(r["if_cos_GHz"]) for r in sub])
            scale = float(np.dot(trV, msV) / max(np.dot(trV, trV), 1e-18))
            pred = msV / scale if abs(scale) > 1e-12 else np.zeros_like(msV)
            absentErr = abs(float(pred[-1]))
            out[f"kv8_{topo}"] = {
                "r2": round(pearsonR2(trV, pred), 5),
                "rmse_val": round(float(np.sqrt(np.mean((pred - trV) ** 2))), 4),
                "absent_key_leak_pct_FS": round(absentErr / 2.0 * 100.0, 3),
                "mean_p_uW": round(statistics.mean(float(r["p_total_uW"]) for r in sub), 2),
            }

    v13 = out.get("vsa16_13T", {})
    v26 = out.get("vsa16_26T", {})
    g13 = v13.get("recall_pct", 0.0) == 100.0 and v13.get("worst_margin_dB", 0.0) >= 15.0
    g26 = v26.get("recall_pct", 0.0) == 100.0 and v26.get("worst_margin_dB", 0.0) >= 20.0
    out["gates"] = {
        "vsa16_13T_pass": g13,
        "vsa16_26T_pass": g26,
        "status": "PASS" if (g13 and g26) else "FAIL",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160)
    fig.suptitle("Stage G4b: 13T & 26T Differential Holographic / VSA Role-Filler Binding (D=16 I/Q & D=8 KV)", fontsize=13, fontweight="bold")

    for ai, topo in enumerate(("13T", "26T")):
        ax = axes[ai]
        info = out.get(f"vsa16_{topo}")
        if info:
            mat = np.array(info["matrix_GHz"]) * 1e3  # MHz
            vmax = max(float(np.max(np.abs(mat))), 1.0)
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            for i in range(4):
                for j in range(4):
                    val = mat[i, j]
                    col = "white" if abs(val) > 0.55 * vmax else "black"
                    ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=8.5, fontweight="bold" if i == j else "normal", color=col)
            ax.set_xticks(range(4))
            ax.set_yticks(range(4))
            ax.set_xticklabels([f"v{j}" for j in range(4)])
            ax.set_yticklabels([f"r{i}" for i in range(4)])
            ax.set_xlabel("Candidate Filler Key v_c")
            ax.set_ylabel("Query Role Key r_m")
            ax.set_title(f"{'A' if ai == 0 else 'B'}. {topo} D=16 VSA Matrix (MHz)\nRecall {info['recall_accuracy']}, Worst Margin={info['worst_margin_dB']:.1f} dB")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    if kv:
        x = np.arange(5)
        w = 0.25
        sub13 = sorted([r for r in kv if r["topo"] == "13T"], key=lambda r: int(r["query_idx"]))
        sub26 = sorted([r for r in kv if r["topo"] == "26T"], key=lambda r: int(r["query_idx"]))
        trV = np.array([float(r["true_val"]) for r in sub13])
        ms13 = np.array([float(r["if_cos_GHz"]) for r in sub13])
        ms26 = np.array([float(r["if_cos_GHz"]) for r in sub26])
        p13 = ms13 / float(np.dot(trV, ms13) / max(np.dot(trV, trV), 1e-18))
        p26 = ms26 / float(np.dot(trV, ms26) / max(np.dot(trV, trV), 1e-18))
        ax.bar(x - w, trV, w, label="True Stored Value", color="#333333")
        ax.bar(x,     p13, w, label=f"13T (R²={out['kv8_13T']['r2']:.4f})", color="#1f77b4")
        ax.bar(x + w, p26, w, label=f"26T (R²={out['kv8_26T']['r2']:.4f})", color="#2ca02c")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["k0\n(+1.0)", "k1\n(−0.75)", "k2\n(+0.5)", "k3\n(−0.25)", "Absent\n(0.0)"], fontsize=8.5)
        ax.set_ylabel("Retrieved Signed Value")
        ax.set_title("C. D=8 Superposed Key-Value Recall")
        ax.set_ylim(-1.2, 1.35)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(plotDir / "fig_g4_b_vsa_binding.png")
    plt.close(fig)
    return out


def auditG4c():
    div = loadCsv("g4c1_divisive_norm.csv")
    dmt = loadCsv("g4c1_divisive_multitone.csv")
    ffr = loadCsv("g4c2_spectral_ff_resonance.csv")
    ffm = loadCsv("g4c2_spectral_ff_morphology.csv")
    out = {}

    if div:
        for mech in ("bus_shunt_0T", "stacked_tail_M10_M12"):
            subM = [r for r in div if r["mech"] == mech]
            if not subM:
                continue
            r2s, ratiosEnd = [], []
            fitMid = {}
            for cVal in sorted(set(float(r["contrast_V"]) for r in subM)):
                sc = sorted([r for r in subM if abs(float(r["contrast_V"]) - cVal) < 1e-6], key=lambda r: float(r["pool_ctrl_V"]))
                if mech == "bus_shunt_0T":
                    # Fit active shunting region above M9 turn-on knee (v_shunt >= 0.42 V)
                    scAct = [r for r in sc if float(r["pool_ctrl_V"]) >= 0.419]
                    sArr = np.array([float(r["pool_ctrl_V"]) - 0.42 for r in scAct])
                    yArr = np.array([float(r["env_pp_V"]) for r in scAct])
                else:
                    sArr = np.array([float(r["pool_ctrl_V"]) for r in sc])
                    yArr = np.array([float(r["target_resp"]) for r in sc])
                r2, _, pdict = fitCarandiniHeeger1d(sArr, yArr)
                r2s.append(r2)
                ratiosEnd.append(float(yArr[-1] / max(yArr[0], 1e-9)))
                if abs(cVal - 0.040) < 1e-4:
                    fitMid = pdict
            out[f"div_{mech}"] = {
                "mean_ch_r2": round(float(np.mean(r2s)), 5),
                "min_ch_r2": round(float(np.min(r2s)), 5),
                "max_suppression_ratio": round(float(np.mean(ratiosEnd)), 4),
                "mid_contrast_fit": fitMid,
            }

    if dmt:
        r1 = [float(r["ratio_t1_t0"]) for r in dmt]
        r2 = [float(r["ratio_t2_t0"]) for r in dmt]
        envs = [float(r["env_pp_V"]) for r in dmt]
        out["div_multitone_invariance"] = {
            "env_gain_range_x": round(max(envs) / max(min(envs), 1e-6), 3),
            "ratio_t1_t0_cv_pct": round(float(np.std(r1) / max(np.mean(r1), 1e-9) * 100.0), 2),
            "ratio_t2_t0_cv_pct": round(float(np.std(r2) / max(np.mean(r2), 1e-9) * 100.0), 2),
        }

    if ffr:
        maxEp = max(int(r["epoch"]) for r in ffr)
        ep0 = [r for r in ffr if int(r["epoch"]) == 0]
        epf = [r for r in ffr if int(r["epoch"]) == maxEp]
        mat0 = np.zeros((4, 4))
        matf = np.zeros((4, 4))
        for r in ep0:
            mat0[int(r["class_idx"]), int(r["neuron_idx"])] = float(r["goodness_mV2"])
        for r in epf:
            matf[int(r["class_idx"]), int(r["neuron_idx"])] = float(r["goodness_mV2"])
        acc0 = sum(1 for c in range(4) if int(np.argmax(mat0[c])) == c)
        accf = sum(1 for c in range(4) if int(np.argmax(matf[c])) == c)
        margins = [float(matf[c, c] / max(max(matf[c, j] for j in range(4) if j != c), 1.0)) for c in range(4)]
        wFin = [float(next(r["w_dram_V"] for r in epf if int(r["neuron_idx"]) == i)) for i in range(4)]
        out["spectral_ff_resonance"] = {
            "init_one_hot_acc": f"{acc0}/4",
            "final_one_hot_acc": f"{accf}/4",
            "final_weights_V": [round(w, 4) for w in wFin],
            "per_class_goodness_margin_x": [round(m, 2) for m in margins],
            "min_class_margin_x": round(min(margins), 2),
            "mean_p_52T_uW": round(4.0 * statistics.mean(float(r["p_avg_uW"]) for r in epf), 2),
        }

    if ffm:
        shapes = ["saw_fall", "saw_rise", "square50", "spike15"]
        rmsVals = [float(r["v_in_rms_ac_V"]) for r in ffm]
        rmsSpreadPct = (max(rmsVals) - min(rmsVals)) / max(statistics.mean(rmsVals), 1e-9) * 100.0
        morphSum = {"input_rms_spread_pct": round(rmsSpreadPct, 3)}
        for fi in (48.0, 64.0):
            sub = [r for r in ffm if abs(float(r["f_in_GHz"]) - fi) < 0.5]
            if not sub:
                continue
            rateMat = np.zeros((4, 4))
            for r in sub:
                si = shapes.index(r["shape"])
                ni = int(r["neuron_idx"])
                rateMat[si, ni] = float(r["true_rate_GHz"])
            dists = []
            for a in range(4):
                for b in range(a + 1, 4):
                    dists.append(float(np.linalg.norm(rateMat[a] - rateMat[b])))
            gMat = np.zeros((4, 4))
            for r in sub:
                gMat[shapes.index(r["shape"]), int(r["neuron_idx"])] = float(r["goodness_mV2"])
            trRatio = float(rateMat[0, 1] / max(rateMat[1, 1], 1e-6))
            trGoodRatio = float(max(gMat[0, 1], gMat[1, 1]) / max(min(gMat[0, 1], gMat[1, 1]), 1.0))
            rank4 = int(np.linalg.matrix_rank(rateMat, tol=1.0))
            morphSum[f"f_{int(fi)}G"] = {
                "rate_matrix_GHz": [[round(float(rateMat[a, b]), 2) for b in range(4)] for a in range(4)],
                "min_pairwise_dist_GHz": round(min(dists), 2),
                "saw_fall_vs_rise_ratio_N1": round(trRatio, 3),
                "saw_goodness_asym_N1": round(trGoodRatio, 3),
                "feature_rank": rank4,
            }
        out["spectral_ff_morphology"] = morphSum

    d0 = out.get("div_bus_shunt_0T", {})
    dc = out.get("div_stacked_tail_M10_M12", {})
    fr = out.get("spectral_ff_resonance", {})
    fm = out.get("spectral_ff_morphology", {})
    gDiv = d0.get("mean_ch_r2", 0.0) >= 0.95 and dc.get("mean_ch_r2", 0.0) >= 0.95
    gFfRes = fr.get("final_one_hot_acc", "") == "4/4" and fr.get("min_class_margin_x", 0.0) >= 2.0
    gFfMorph = (
        fm.get("f_64G", {}).get("feature_rank", 0) == 4
        and fm.get("f_64G", {}).get("min_pairwise_dist_GHz", 0.0) >= 5.0
        and max(fm.get("f_64G", {}).get("saw_fall_vs_rise_ratio_N1", 0.0), fm.get("f_64G", {}).get("saw_goodness_asym_N1", 0.0)) >= 1.25
    )
    out["gates"] = {
        "divisive_norm_r2_ge_0p95": gDiv,
        "spectral_ff_resonance_pass": gFfRes,
        "spectral_ff_morphology_pass": gFfMorph,
        "status": "PASS" if (gDiv and gFfRes and gFfMorph) else "FAIL",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.5), dpi=160)
    fig.suptitle("Stage G4c: Carandini-Heeger Divisive Normalization & 52T Spectral-FF Classification (16 nm FinFET)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    if div:
        subM = [r for r in div if r["mech"] == "bus_shunt_0T"]
        cols = ["#1f77b4", "#2ca02c", "#d62728"]
        for ci, cVal in enumerate(sorted(set(float(r["contrast_V"]) for r in subM))):
            sc = sorted([r for r in subM if abs(float(r["contrast_V"]) - cVal) < 1e-6], key=lambda r: float(r["pool_ctrl_V"]))
            scAct = [r for r in sc if float(r["pool_ctrl_V"]) >= 0.419]
            sAll = np.array([float(r["pool_ctrl_V"]) for r in sc])
            yAll = np.array([float(r["env_pp_V"]) for r in sc])
            sAct = np.array([float(r["pool_ctrl_V"]) - 0.42 for r in scAct])
            yAct = np.array([float(r["env_pp_V"]) for r in scAct])
            r2, yHat, _ = fitCarandiniHeeger1d(sAct, yAct)
            ax.plot(sAll, yAll, "o", color=cols[ci % 3], ms=6, label=f"c={cVal*1e3:.0f} mV (active R²={r2:.4f})")
            ax.plot(sAct + 0.42, yHat, "-", color=cols[ci % 3], lw=1.8, alpha=0.85)
        ax.axvline(0.42, color="gray", ls=":", lw=1.0, label="M9 Shunt Threshold (0.42 V)")
        ax.set_title(f"A. 0-T Shared-Bus Divisive Shunting (Active R²={d0.get('mean_ch_r2', 0):.4f})")
        ax.set_xlabel("Pooled Activity Shunt Control v_bias,shunt (V)")
        ax.set_ylabel("Normalized Bus Output Envelope E_pp (V)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, loc="lower left")

    ax = axes[0, 1]
    if div:
        subM = [r for r in div if r["mech"] == "stacked_tail_M10_M12"]
        cols = ["#1f77b4", "#2ca02c", "#d62728"]
        for ci, cVal in enumerate(sorted(set(float(r["contrast_V"]) for r in subM))):
            sc = sorted([r for r in subM if abs(float(r["contrast_V"]) - cVal) < 1e-6], key=lambda r: float(r["pool_ctrl_V"]))
            sArr = np.array([float(r["pool_ctrl_V"]) for r in sc])
            yArr = np.array([float(r["target_resp"]) for r in sc])
            r2, yHat, _ = fitCarandiniHeeger1d(sArr, yArr)
            ax.plot(sArr, yArr, "s", color=cols[ci % 3], ms=6, label=f"c={cVal*1e3:.0f} mV (CH R²={r2:.4f})")
            ax.plot(sArr, yHat, "--", color=cols[ci % 3], lw=1.6, alpha=0.8)
        ax.set_title(f"B. In-Cell Series-Stacked Tail M10–M12 Divisive Gain (Mean R²={dc.get('mean_ch_r2', 0):.4f})")
        ax.set_xlabel("Suppression Index s = 0.90 − w_pool (V)")
        ax.set_ylabel("Target FM Tone Amplitude Δf (GHz)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1, 0]
    if ffr:
        maxEp = max(int(r["epoch"]) for r in ffr)
        epf = [r for r in ffr if int(r["epoch"]) == maxEp]
        matf = np.zeros((4, 4))
        for r in epf:
            matf[int(r["class_idx"]), int(r["neuron_idx"])] = float(r["goodness_mV2"]) / 1e3
        im = ax.imshow(matf, cmap="viridis", aspect="auto")
        vmax = float(np.max(matf))
        for i in range(4):
            for j in range(4):
                v = matf[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9, fontweight="bold" if i == j else "normal", color="black" if v > 0.6 * vmax else "white")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([f"N{j}\n({fr['final_weights_V'][j]:.2f}V)" for j in range(4)], fontsize=8.5)
        ax.set_yticklabels(["21.5 GHz", "24.0 GHz", "25.0 GHz", "26.0 GHz"], fontsize=8.5)
        ax.set_xlabel("Trained 52T Layer Neurons (eDRAM Weight w_i)")
        ax.set_ylabel("Input RF Class Frequency")
        ax.set_title(f"C. 52T Spectral-FF 3*f₀ Goodness (×10³ mV²)\nOne-Hot {fr['final_one_hot_acc']}, Min Margin={fr['min_class_margin_x']:.2f}×")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    if ffm and "f_64G" in fm:
        f64 = np.array(fm["f_64G"]["rate_matrix_GHz"])
        shapes = ["saw_fall", "saw_rise", "square50", "spike15"]
        cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        x = np.arange(4)
        w = 0.19
        for si, (sh, col) in enumerate(zip(shapes, cols)):
            ax.bar(x + (si - 1.5) * w, f64[si], w, label=sh, color=col, edgecolor="black", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["N0\n(0.36V/0.70)", "N1\n(0.44V/0.70)", "N2\n(0.44V/0.55)", "N3\n(0.48V/0.85)"], fontsize=8)
        ax.set_ylabel("True Firing Rate (GHz)")
        ax.set_ylim(0, max(float(np.max(f64)) * 1.25, 62.0))
        ax.set_title(f"D. 52T Exact-RMS 4-Shape Signatures @ 64 GHz\n(RMS spread={fm['input_rms_spread_pct']:.2f}%, fall/rise={fm['f_64G']['saw_fall_vs_rise_ratio_N1']:.2f}×)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=2, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plotDir / "fig_g4_c_divnorm_specff.png")
    plt.close(fig)
    return out


def auditG4d():
    its = loadCsv("g4d_cfc_items_16.csv")
    sm = loadCsv("g4d_cfc_summary.csv")
    out = {}

    if sm:
        sinCases = [r for r in sm if r["case_id"].startswith("sin_")]
        stepCases = [r for r in sm if r["case_id"].startswith("step_")]
        fastCases = [r for r in sm if r["case_id"].startswith("fast_")]
        flatC = next((r for r in sm if r["case_id"] == "ctrl_flat_m0"), None)
        sin0 = next((r for r in sm if r["case_id"] == "sin_m0"), None)
        zCtrl = next((r for r in sm if r["case_id"] == "ctrl_zero_g"), None)

        bleedPct = 0.0
        if its and sin0 and flatC:
            rSin = np.array([float(r["meas_raw_GHz"]) for r in its if r["case_id"] == "sin_m0"])
            rFlt = np.array([float(r["meas_raw_GHz"]) for r in its if r["case_id"] == "ctrl_flat_m0"])
            if len(rSin) == 16 and len(rFlt) == 16:
                bleedPct = float(np.linalg.norm(rSin - rFlt) / max(np.linalg.norm(rFlt), 1e-9) * 100.0)

        zRmsGhz = 0.0
        if its and zCtrl:
            rz = np.array([float(r["meas_raw_GHz"]) for r in its if r["case_id"] == "ctrl_zero_g"])
            zRmsGhz = float(np.sqrt(np.mean(rz ** 2)))

        out["sin_theta_4p4ns"] = {
            "n_matrices": len(sinCases),
            "mean_item_r2": round(statistics.mean(float(r["item_r2"]) for r in sinCases), 5) if sinCases else 0.0,
            "min_item_r2": round(min(float(r["item_r2"]) for r in sinCases), 5) if sinCases else 0.0,
            "max_item_nrmse_pct": round(max(float(r["item_nrmse_pct"]) for r in sinCases), 3) if sinCases else 99.0,
            "mean_theta_r2": round(statistics.mean(float(r["theta_env_r2"]) for r in sinCases), 5) if sinCases else 0.0,
            "mean_theta_pp_V": round(statistics.mean(float(r["theta_env_pp_V"]) for r in sinCases), 4) if sinCases else 0.0,
            "theta_to_gamma_bleed_pct": round(bleedPct, 3),
            "zero_gamma_noise_rms_GHz": round(zRmsGhz, 5),
            "mean_p_2cell_uW": round(statistics.mean(float(r["p_2cell_uW"]) for r in sinCases), 2) if sinCases else 0.0,
        }
        if stepCases:
            out["step_theta_4p4ns"] = {
                "mean_item_r2": round(statistics.mean(float(r["item_r2"]) for r in stepCases), 5),
                "max_item_nrmse_pct": round(max(float(r["item_nrmse_pct"]) for r in stepCases), 3),
                "mean_theta_r2": round(statistics.mean(float(r["theta_env_r2"]) for r in stepCases), 5),
            }
        if fastCases:
            out["fast_theta_2p4ns"] = {
                "mean_item_r2": round(statistics.mean(float(r["item_r2"]) for r in fastCases), 5),
                "max_item_nrmse_pct": round(max(float(r["item_nrmse_pct"]) for r in fastCases), 3),
                "mean_theta_r2": round(statistics.mean(float(r["theta_env_r2"]) for r in fastCases), 5),
                "throughput_Gitems_per_s": round(16.0 / 2.4, 2),
            }

    st = out.get("sin_theta_4p4ns", {})
    gR2 = st.get("min_item_r2", 0.0) >= 0.97 and st.get("max_item_nrmse_pct", 99.0) < 6.0
    gTh = st.get("mean_theta_r2", 0.0) >= 0.95 and st.get("theta_to_gamma_bleed_pct", 99.0) < 3.0
    out["gates"] = {
        "cfc_16item_r2_ge_0p97_nrmse_lt_6pct": gR2,
        "theta_clock_and_isolation_pass": gTh,
        "status": "PASS" if (gR2 and gTh) else "FAIL",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.suptitle("Stage G4d: Theta-Gamma CFC 4×4 = 16-Item Working Memory on One Wire (FO=1, 16 nm FinFET)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    wf = loadWf("wf_g4d_sin_m0.csv")
    if wf:
        tNs = wf["time_s"] * 1e9
        ax.plot(tNs, wf["f_inst_GHz"], "-", color="#1f77b4", lw=1.0, alpha=0.85, label="Gamma FM f_inst(t) (GHz)")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Gamma Instantaneous Freq (GHz)", color="#1f77b4")
        for s in range(5):
            ax.axvline(3.0 + s * 1.10, color="gray", ls=":", lw=1.0, alpha=0.7)
        ax2 = ax.twinx()
        ax2.plot(tNs, wf["env_pp_V"], "-", color="#d62728", lw=2.0, label="Theta Envelope E_pp(t) (V)")
        ax2.set_ylabel("Theta AM Envelope (V)", color="#d62728")
        ax2.set_ylim(0.15, 0.72)
        ax.set_title("A. Simultaneous Theta (0.227 GHz AM) × Gamma (1–7 GHz FM)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        ax2.legend(fontsize=8, loc="upper right")

    ax = axes[0, 1]
    if its:
        sub = [r for r in its if r["case_id"].startswith("sin_")]
        tv = np.array([float(r["true_val"]) for r in sub])
        pv = np.array([float(r["pred_val"]) for r in sub])
        ax.scatter(tv, pv, s=45, color="#2ca02c", alpha=0.85, edgecolor="black", lw=0.4, label=f"64 Items (4×16, min R²={st.get('min_item_r2', 0):.4f})")
        ax.plot([-1.1, 1.1], [-1.1, 1.1], "k--", lw=1.2)
        ax.set_xlabel("True Encoded Matrix Entry X[s, k]")
        ax.set_ylabel("Demodulated Working-Memory Entry")
        ax.set_title(f"B. 16-Item Recovery Fidelity (Max NRMSE={st.get('max_item_nrmse_pct', 0):.2f}%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")

    ax = axes[1, 0]
    if its:
        sub0 = [r for r in its if r["case_id"] == "sin_m0"]
        mRec = np.zeros((4, 4))
        mTru = np.zeros((4, 4))
        for r in sub0:
            mRec[int(r["slot_idx"]), int(r["tone_idx"])] = float(r["pred_val"])
            mTru[int(r["slot_idx"]), int(r["tone_idx"])] = float(r["true_val"])
        im = ax.imshow(mRec, cmap="coolwarm", vmin=-1.1, vmax=1.1, aspect="auto")
        for s in range(4):
            for k in range(4):
                ax.text(k, s, f"{mRec[s, k]:+.2f}\n({mTru[s, k]:+.2f})", ha="center", va="center", fontsize=8, color="black")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["1 GHz", "3 GHz", "5 GHz", "7 GHz"])
        ax.set_yticklabels(["Slot 0\n(θ=0°)", "Slot 1\n(θ=90°)", "Slot 2\n(θ=180°)", "Slot 3\n(θ=270°)"], fontsize=8.5)
        ax.set_xlabel("Gamma FDM Feature Carrier")
        ax.set_ylabel("Theta Temporal Slot")
        ax.set_title("C. Recovered 4×4 Working-Memory Tensor (Pred / True)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    if sm:
        cats, r2s, nrmses = [], [], []
        for nm, key in (("Sin-Theta\n(4.4ns)", "sin_theta_4p4ns"), ("Step-Theta\n(4.4ns)", "step_theta_4p4ns"), ("Fast-Theta\n(2.4ns)", "fast_theta_2p4ns")):
            if key in out:
                cats.append(nm)
                r2s.append(out[key]["mean_item_r2"] * 100.0)
                nrmses.append(out[key]["max_item_nrmse_pct"])
        x = np.arange(len(cats))
        b = ax.bar(x, nrmses, width=0.45, color=["#1f77b4", "#2ca02c", "#ff7f0e"][:len(cats)], edgecolor="black")
        for bar, v, r2v in zip(b, nrmses, r2s):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.18, f"{v:.2f}%\n(R²={r2v / 100:.4f})", ha="center", fontsize=8.5, fontweight="bold")
        ax.axhline(6.0, color="#d62728", ls="--", lw=1.2, label="6% NRMSE Gate")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.5)
        ax.set_ylabel("Worst-Case 16-Item NRMSE (%)")
        ax.set_ylim(0, max(max(nrmses) * 1.45, 7.5))
        ax.set_title(f"D. CFC Mode Comparison (Theta→Gamma Bleed={st.get('theta_to_gamma_bleed_pct', 0):.2f}%)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plotDir / "fig_g4_d_theta_gamma_cfc.png")
    plt.close(fig)
    return out


def main():
    rep = {
        "stage": "G4_Temporal_VSA_CFC",
        "G4a_jeffress_stdp": auditG4a(),
        "G4b_vsa_binding": auditG4b(),
        "G4c_divnorm_specff": auditG4c(),
        "G4d_theta_gamma_cfc": auditG4d(),
    }
    statuses = [
        rep["G4a_jeffress_stdp"]["gates"]["status"],
        rep["G4b_vsa_binding"]["gates"]["status"],
        rep["G4c_divnorm_specff"]["gates"]["status"],
        rep["G4d_theta_gamma_cfc"]["gates"]["status"],
    ]
    rep["overall_status"] = "ALL_PASS" if all(s == "PASS" for s in statuses) else "PARTIAL_OR_FAIL"
    outPath = baseDir / "g4_summary_report.json"
    with open(outPath, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
