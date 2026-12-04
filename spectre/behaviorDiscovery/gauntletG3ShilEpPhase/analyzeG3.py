#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The Board of Regents of the University of Oklahoma
# Software copyright license only; no express or implied patent rights granted.
# See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).
"""
Gauntlet Stage G3 falsification audit and plotting suite.
Reads CSVs from ./data/ and generates:
  - g3_summary_report.json
  - plots/fig_g3_a_shil_ising.png
  - plots/fig_g3_b_ep_hep.png
  - plots/fig_g3_c_phaseprop_predcancel.png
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


def cosSim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if (na > 1e-18 and nb > 1e-18) else 0.0


def pearsonR2(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-18 or np.std(b) < 1e-18:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return float(c * c)


def auditG3a():
    a1 = loadCsv("g3a1_shil_disjoint_routing.csv")
    a2 = loadCsv("g3a2_shil_maxcut.csv")
    m8Bin = loadCsv("g3a2_m8_binarized.csv")
    m8Probe = loadCsv("g3a2_m8_phase_transition_probe.csv")
    if a2 and m8Bin:
        a2 = [r for r in a2 if r["graph"] != "M8_mobius"] + m8Bin
    out = {}

    if a1:
        annDir = [r for r in a1 if r["shil_mode"] == "annealed" and r["expected_target"] != "neutral"]
        staDir = [r for r in a1 if r["shil_mode"] == "static" and r["expected_target"] != "neutral"]
        annOk = sum(int(r["routing_correct"]) for r in annDir)
        staOk = sum(int(r["routing_correct"]) for r in staDir)
        annMain = [r for r in annDir if abs(float(r["t_ramp_ns"]) - 4.0) < 0.2]
        annMainOk = sum(int(r["routing_correct"]) for r in annMain)

        # Phase alignment error and PLV on 2-hop -180 deg inverting relay (4 ns ramp)
        plvs, errs = [], []
        for r in annMain:
            if r["expected_target"] == "A_bound":
                plvs.append(float(r["plv_AC"]))
                errs.append(abs(180.0 - abs(float(r["dphi_AC_deg"]))))
            else:
                plvs.append(float(r["plv_BC"]))
                errs.append(abs(180.0 - abs(float(r["dphi_BC_deg"]))))

        out["disjoint_routing"] = {
            "annealed_all_correct": f"{annOk}/{len(annDir)}",
            "annealed_all_pct": round(100.0 * annOk / max(1, len(annDir)), 2),
            "annealed_4ns_correct": f"{annMainOk}/{len(annMain)}",
            "static_ctrl_correct": f"{staOk}/{len(staDir)}",
            "static_ctrl_pct": round(100.0 * staOk / max(1, len(staDir)), 2),
            "annealed_min_plv": round(min(plvs), 4) if plvs else 0.0,
            "annealed_max_dphi_err_deg": round(max(errs), 2) if errs else 999.0,
            "mean_p_5cell_uW": round(statistics.mean(float(r["p_total_uW"]) for r in annMain), 2) if annMain else 0.0,
        }

    if a2:
        byG = {}
        annAllHits, annAllN = 0, 0
        staAllHits, staAllN = 0, 0
        for gname in ("C4_square", "K4_frust", "C6_ring", "M8_mobius"):
            ra = [r for r in a2 if r["graph"] == gname and r["shil_mode"] == "annealed"]
            rs = [r for r in a2 if r["graph"] == gname and r["shil_mode"] == "static"]
            if not ra:
                continue
            ah = sum(int(r["is_ground_state"]) for r in ra)
            sh = sum(int(r["is_ground_state"]) for r in rs)
            annAllHits += ah
            annAllN += len(ra)
            staAllHits += sh
            staAllN += len(rs)
            byG[gname] = {
                "n_spins": int(ra[0]["n_spins"]),
                "cut_opt": int(ra[0]["cut_opt"]),
                "annealed_gs_hits": f"{ah}/{len(ra)}",
                "annealed_gs_pct": round(100.0 * ah / len(ra), 1),
                "annealed_mean_cut_ratio": round(statistics.mean(float(r["cut_ratio"]) for r in ra), 4),
                "annealed_min_plv": round(min(float(r["min_spin_plv"]) for r in ra), 4),
                "annealed_max_bin_err_deg": round(max(float(r["max_bin_phase_err_deg"]) for r in ra), 2),
                "static_gs_hits": f"{sh}/{len(rs)}",
                "static_gs_pct": round(100.0 * sh / max(1, len(rs)), 1),
                "static_mean_cut_ratio": round(statistics.mean(float(r["cut_ratio"]) for r in rs), 4) if rs else 0.0,
                "mean_p_uW": round(statistics.mean(float(r["p_total_uW"]) for r in ra), 2),
            }
        out["maxcut"] = {
            "per_graph": byG,
            "annealed_total_gs": f"{annAllHits}/{annAllN}",
            "annealed_total_gs_pct": round(100.0 * annAllHits / max(1, annAllN), 2),
            "static_total_gs": f"{staAllHits}/{staAllN}",
            "static_total_gs_pct": round(100.0 * staAllHits / max(1, staAllN), 2),
        }
        if m8Probe:
            out["maxcut"]["m8_xy_to_ising_probe"] = [
                {
                    "R": r["coupler_val"],
                    "a_shil_mV": round(float(r["a_shil_V"]) * 1e3, 1),
                    "cut": f"{r['cut_value']}/{r['cut_opt']}",
                    "max_bin_err_deg": float(r["max_bin_phase_err_deg"]),
                    "min_plv": float(r["min_spin_plv"]),
                }
                for r in m8Probe
            ]

    dr = out.get("disjoint_routing", {})
    mc = out.get("maxcut", {})
    gRoute = (
        dr.get("annealed_all_pct", 0.0) >= 95.0
        and dr.get("annealed_min_plv", 0.0) >= 0.95
        and dr.get("annealed_max_dphi_err_deg", 999.0) < 15.0
    )
    gMaxcut = mc.get("annealed_total_gs_pct", 0.0) >= 80.0
    out["gates"] = {
        "disjoint_routing_pass": gRoute,
        "maxcut_gs_ge_80pct": gMaxcut,
        "status": "PASS" if (gRoute and gMaxcut) else "FAIL",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle("Stage G3a: Annealed 2:1 SHIL Disjoint Routing & 4-/6-/8-Spin Max-Cut (16 nm FinFET)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    wfSpecs = [
        ("wf_g3a1_annealed_routeA_init180.csv", "Annealed Route->A (bound ~180°)", "#1f77b4", "-"),
        ("wf_g3a1_annealed_routeB_init180.csv", "Annealed Route->B (bound ~0°)",   "#2ca02c", "-"),
        ("wf_g3a1_static_routeA_init180.csv",   "Static SHIL Ctrl (stuck ~13°)",   "#d62728", "--"),
    ]
    for fn, lbl, col, ls in wfSpecs:
        w = loadWf(fn)
        if w:
            ax.plot(w["time_s"] * 1e9, np.abs(w["dphi_AC_deg"]), label=lbl, color=col, linestyle=ls, lw=1.9)
    ax.axhline(180.0, color="#1f77b4", ls=":", lw=1.0, alpha=0.6)
    ax.axhline(0.0, color="#2ca02c", ls=":", lw=1.0, alpha=0.6)
    ax.set_title("A. Disjoint Routing |Δφ(A, C)| vs Static-SHIL Barrier")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("|Δφ(A, C)| (deg)")
    ax.set_ylim(-10, 195)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="center right")

    ax = axes[0, 1]
    if dr:
        cats = ["Annealed\n(All Ramps)", "Static SHIL\n(Control)"]
        vals = [dr["annealed_all_pct"], dr["static_ctrl_pct"]]
        bars = ax.bar(cats, vals, color=["#2ca02c", "#d62728"], width=0.5, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold")
        ax.set_ylim(0, 115)
        ax.set_ylabel("Correct Disjoint Binding (%)")
        ax.set_title(f"B. Disjoint A/B→Relay→C Accuracy (PLV≥{dr['annealed_min_plv']:.3f})")
        ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 0]
    if mc:
        gnames = list(mc["per_graph"].keys())
        x = np.arange(len(gnames))
        w = 0.35
        aPcts = [mc["per_graph"][g]["annealed_gs_pct"] for g in gnames]
        sPcts = [mc["per_graph"][g]["static_gs_pct"] for g in gnames]
        b1 = ax.bar(x - w / 2, aPcts, w, label="Annealed 2:1 SHIL (10 seeds)", color="#1f77b4", edgecolor="black")
        b2 = ax.bar(x + w / 2, sPcts, w, label="Static 2:1 SHIL (5 seeds)", color="#ff7f0e", edgecolor="black")
        for b, v in zip(b1, aPcts):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
        for b, v in zip(b2, sPcts):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5)
        ax.axhline(80.0, color="green", ls="--", lw=1.0, label="80% Gate")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(opt={mc['per_graph'][g]['cut_opt']})" for g in gnames], fontsize=8.5)
        ax.set_ylim(0, 128)
        ax.set_ylabel("Exact Ground-State Hit Rate (%)")
        ax.set_title("C. Max-Cut Ground-State Recovery (52T–104T)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=True)

    ax = axes[1, 1]
    wm8 = loadWf("wf_g3a2_M8_mobius_anneal_s0.csv")
    if wm8:
        tNs = wm8["time_s"] * 1e9
        for i in range(1, 8):
            k = f"dphi_0_{i}_deg"
            if k in wm8:
                ax.plot(tNs, np.abs(wm8[k]), lw=1.4, label=f"Spin {i}")
        ax2 = ax.twinx()
        ax2.plot(tNs, wm8["a_shil_V"] * 1e3, "k--", lw=1.6, alpha=0.75, label="A_SHIL (mV)")
        ax2.set_ylabel("A_SHIL (mV)", color="black")
        ax.set_ylim(-10, 195)
        ax.set_title("D. 8-Spin Frustrated Möbius Ladder (104T) Annealing")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Spin Phase |Δφ(0, i)| (deg)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2, ncol=2, loc="center left")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plotDir / "fig_g3_a_shil_ising.png")
    plt.close(fig)
    return out


def auditG3b():
    gr = loadCsv("g3b_ep_hep_grad_audit.csv")
    tr = loadCsv("g3b_ep_closed_loop_train.csv")
    out = {}

    if gr:
        fd = np.array([float(r["fd_grad"]) for r in gr])
        ep = np.array([float(r["ep_grad"]) for r in gr])
        hep = np.array([float(r["hep_grad"]) for r in gr])
        h0 = np.array([float(r["hep_ctrl_beta0"]) for r in gr])
        smEp = sum(int(r["sign_match_ep"]) for r in gr)
        smHep = sum(int(r["sign_match_hep"]) for r in gr)
        out["grad_audit"] = {
            "n_edges_tested": len(gr),
            "ep_cos_sim": round(cosSim(fd, ep), 5),
            "ep_r2": round(pearsonR2(fd, ep), 5),
            "ep_sign_match": f"{smEp}/{len(gr)}",
            "hep_cos_sim": round(cosSim(fd, hep), 5),
            "hep_r2": round(pearsonR2(fd, hep), 5),
            "hep_sign_match": f"{smHep}/{len(gr)}",
            "hep_beta0_rms_ratio": round(float(np.linalg.norm(h0) / max(np.linalg.norm(hep), 1e-18)), 5),
            "mean_p_52T_uW": round(statistics.mean(float(r["p_52T_uW"]) for r in gr), 2),
        }

    if tr:
        err0 = abs(float(tr[0]["phase_err_deg"]))
        errf = abs(float(tr[-1]["phase_err_deg"]))
        l0 = float(tr[0]["loss_cos"])
        lf = float(tr[-1]["loss_cos"])
        dropPct = (1.0 - lf / max(l0, 1e-12)) * 100.0
        out["closed_loop_train"] = {
            "n_epochs": len(tr) - 1,
            "phi_init_deg": float(tr[0]["phi_out_deg"]),
            "phi_final_deg": float(tr[-1]["phi_out_deg"]),
            "phi_target_deg": float(tr[0]["phi_target_deg"]),
            "err_init_deg": round(err0, 2),
            "err_final_deg": round(errf, 2),
            "loss_drop_pct": round(dropPct, 2),
        }

    ga = out.get("grad_audit", {})
    cl = out.get("closed_loop_train", {})
    gEp = ga.get("ep_cos_sim", 0.0) >= 0.90 and ga.get("ep_sign_match", "") == f"{ga.get('n_edges_tested', -1)}/{ga.get('n_edges_tested', -2)}"
    gHep = ga.get("hep_cos_sim", 0.0) >= 0.90 and ga.get("hep_sign_match", "") == f"{ga.get('n_edges_tested', -1)}/{ga.get('n_edges_tested', -2)}"
    gTr = cl.get("loss_drop_pct", 0.0) >= 80.0
    out["gates"] = {
        "ep_cos_ge_0p90_and_100pct_sign": gEp,
        "hep_cos_ge_0p90_and_100pct_sign": gHep,
        "closed_loop_loss_drop_ge_80pct": gTr,
        "status": "PASS" if (gEp and gHep and gTr) else "FAIL",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)
    fig.suptitle("Stage G3b: Symmetric 52T Larsh-OIM-EP & Single-Pass Lock-In hEP (16 nm FinFET)", fontsize=13, fontweight="bold")

    if gr:
        fd = np.array([float(r["fd_grad"]) for r in gr])
        ep = np.array([float(r["ep_grad"]) for r in gr])
        hep = np.array([float(r["hep_grad"]) for r in gr])
        # Zero-intercept linear scale for visual overlay preserving sign and origin
        sEp = float(np.dot(fd, ep) / max(np.dot(ep, ep), 1e-18))
        sHep = float(np.dot(fd, hep) / max(np.dot(hep, hep), 1e-18))

        ax = axes[0]
        ax.scatter(fd, ep * sEp, s=60, marker="o", color="#1f77b4", label=f"Sym EP (cos={ga['ep_cos_sim']:.4f})")
        ax.scatter(fd, hep * sHep, s=55, marker="^", color="#2ca02c", label=f"1-Pass hEP (cos={ga['hep_cos_sim']:.4f})")
        lim = max(np.max(np.abs(fd)), 1e-6) * 1.15
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1.0, alpha=0.6)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_title("A. EP & hEP vs Exact Spectre FD")
        ax.set_xlabel("Exact Spectre Central FD ∂L/∂G")
        ax.set_ylabel("Scaled Local EP / hEP Gradient")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        ax = axes[1]
        idx = np.arange(len(gr))
        w = 0.26
        lbls = [f"S{r['state_id']}:{r['edge_name']}" for r in gr]
        ax.bar(idx - w, fd, w, label="Exact FD", color="#333333")
        ax.bar(idx, ep * sEp, w, label="Sym EP", color="#1f77b4")
        ax.bar(idx + w, hep * sHep, w, label="1-Pass hEP", color="#2ca02c")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(idx)
        ax.set_xticklabels(lbls, rotation=45, ha="right", fontsize=8)
        ax.set_title("B. Per-Edge Gradient Match (10 Edges)")
        ax.set_ylabel("Gradient (scaled to FD)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    if tr:
        ax = axes[2]
        eps = [int(r["epoch"]) for r in tr]
        phis = [float(r["phi_out_deg"]) for r in tr]
        targ = float(tr[0]["phi_target_deg"])
        ax.plot(eps, phis, "o-", color="#1f77b4", lw=2.0, label="Output Phase φ₃(t)")
        ax.axhline(targ, color="#d62728", ls="--", lw=1.5, label=f"Target φ* = {targ:+.1f}°")
        ax.set_title(f"C. Closed-Loop EP Training ({cl['loss_drop_pct']:.1f}% Loss Drop)")
        ax.set_xlabel("Spectre Training Epoch")
        ax.set_ylabel("Output Phase φ₃ (deg)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(plotDir / "fig_g3_b_ep_hep.png")
    plt.close(fig)
    return out


def auditG3c():
    sw = loadCsv("g3c1_phaseprop_adler_sweep.csv")
    rg = loadCsv("g3c1_phaseprop_regression.csv")
    po = loadCsv("g3c1_polar_complex_vbias.csv")
    nl = loadCsv("g3c2_antiphase_null_sweep.csv")
    mt = loadCsv("g3c2_multitone_predictive_cancel.csv")
    out = {}

    if sw:
        lk = [r for r in sw if float(r["plv"]) >= 0.99 and float(r["lock_err_pct"]) < 0.05]
        intr = [r for r in lk if abs(float(r["dphi_dw_fd_deg_per_V"])) > 1.0]
        phis = [float(r["phi_deg"]) for r in lk]
        relErrs = [float(r["adler_rel_err_pct"]) for r in intr]
        fdJ = np.array([float(r["dphi_dw_fd_deg_per_V"]) for r in intr])
        adJ = np.array([float(r["dphi_dw_adler_deg_per_V"]) for r in intr])
        out["phaseprop_adler"] = {
            "n_locked_pts": len(lk),
            "phase_span_deg": round(max(phis) - min(phis), 2) if phis else 0.0,
            "max_lock_err_pct": round(max(float(r["lock_err_pct"]) for r in lk), 5) if lk else 99.0,
            "jacobian_median_rel_err_pct": round(statistics.median(relErrs), 2) if relErrs else 999.0,
            "jacobian_r2": round(pearsonR2(fdJ, adJ), 5) if len(intr) >= 2 else 0.0,
        }

    if rg:
        tids = sorted(set(r["target_id"] for r in rg))
        finErrs, minPlvs = [], []
        for tid in tids:
            sub = [r for r in rg if r["target_id"] == tid]
            sub.sort(key=lambda r: int(r["step"]))
            finErrs.append(abs(float(sub[-1]["phase_err_deg"])))
            minPlvs.append(min(float(r["plv"]) for r in sub))
        out["phaseprop_regression"] = {
            "n_targets": len(tids),
            "max_final_err_deg": round(max(finErrs), 3),
            "min_plv_all_steps": round(min(minPlvs), 5),
        }

    if po:
        envs = [float(r["env_pp_V"]) for r in po if float(r["vbias_V"]) <= 0.521]
        drifts = [abs(float(r["phi_drift_deg"])) for r in po if float(r["vbias_V"]) <= 0.521]
        out["polar_complex"] = {
            "env_min_V": round(min(envs), 4) if envs else 0.0,
            "env_max_V": round(max(envs), 4) if envs else 0.0,
            "env_ratio": round(max(envs) / max(min(envs), 1e-6), 3) if envs else 0.0,
            "max_phi_drift_deg": round(max(drifts), 2) if drifts else 999.0,
        }

    if nl:
        sb = [r for r in nl if r["topo"] == "shared_bus"]
        mRow = min(sb, key=lambda r: abs(float(r["dw_mV"])))
        misRows = [r for r in sb if abs(float(r["dw_mV"])) >= 30.0]
        misMaxF0 = max(float(r["bus_A_f0_V"]) for r in misRows) if misRows else 0.25
        suppVsMis = 20.0 * math.log10(max(misMaxF0, 1e-9) / max(float(mRow["bus_A_f0_V"]), 1e-9))
        out["antiphase_null"] = {
            "matched_dphi_deg": float(mRow["dphi_AB_deg"]),
            "matched_plv": float(mRow["plv_AB"]),
            "matched_A_f0_mV": round(float(mRow["bus_A_f0_V"]) * 1e3, 4),
            "matched_A_2f0_mV": round(float(mRow["bus_A_2f0_V"]) * 1e3, 4),
            "supp_vs_single_ref_dB": float(mRow["f0_supp_dB"]),
            "supp_vs_mismatched_dB": round(suppVsMis, 2),
            "xerr_rate_matched_GHz": float(mRow["xerr_rate_GHz"]),
            "xerr_rate_mismatched_max_GHz": round(max(float(r["xerr_rate_GHz"]) for r in misRows), 2) if misRows else 0.0,
        }

    if mt:
        em = next((r for r in mt if r["case_name"] == "exact_match"), None)
        zp = next((r for r in mt if r["case_name"] == "zero_pred"), None)
        errsTrue, dpMeas, sbMeas = [], [], []
        for r in mt:
            for k in range(3):
                errsTrue.append(abs(float(r[f"m{k}_err"])))
                dpMeas.append(float(r[f"dphi_amp_t{k}_deg"]))
                sbMeas.append(float(r[f"bus_sb_t{k}_mV"]))
        if em and zp:
            emDp = math.hypot(float(em["dphi_amp_t0_deg"]), float(em["dphi_amp_t1_deg"]), float(em["dphi_amp_t2_deg"]))
            zpDp = math.hypot(float(zp["dphi_amp_t0_deg"]), float(zp["dphi_amp_t1_deg"]), float(zp["dphi_amp_t2_deg"]))
            emSb = math.hypot(float(em["bus_sb_t0_mV"]), float(em["bus_sb_t1_mV"]), float(em["bus_sb_t2_mV"]))
            zpSb = math.hypot(float(zp["bus_sb_t0_mV"]), float(zp["bus_sb_t1_mV"]), float(zp["bus_sb_t2_mV"]))
            mtDpSupp = 20.0 * math.log10(max(zpDp, 1e-9) / max(emDp, 1e-9))
            mtSbSupp = 20.0 * math.log10(max(zpSb, 1e-9) / max(emSb, 1e-9))
        else:
            mtDpSupp, mtSbSupp = 0.0, 0.0
        out["multitone_pred_cancel"] = {
            "dphi_cancel_dB": round(mtDpSupp, 2),
            "bus_sb_cancel_dB": round(mtSbSupp, 2),
            "dphi_err_r2": round(pearsonR2(np.array(errsTrue), np.array(dpMeas)), 5),
            "bus_sb_err_r2": round(pearsonR2(np.array(errsTrue), np.array(sbMeas)), 5),
        }

    pa = out.get("phaseprop_adler", {})
    pr = out.get("phaseprop_regression", {})
    an = out.get("antiphase_null", {})
    mcP = out.get("multitone_pred_cancel", {})
    gAdl = pa.get("jacobian_median_rel_err_pct", 999.0) < 10.0 and pa.get("phase_span_deg", 0.0) >= 100.0
    gReg = pr.get("max_final_err_deg", 999.0) < 2.0 and pr.get("min_plv_all_steps", 0.0) >= 0.99
    gCan = an.get("supp_vs_mismatched_dB", 0.0) >= 15.0 and mcP.get("dphi_cancel_dB", 0.0) >= 15.0
    out["gates"] = {
        "adler_jacobian_lt_10pct": gAdl,
        "phaseprop_regression_pass": gReg,
        "antiphase_cancel_ge_15dB": gCan,
        "status": "PASS" if (gAdl and gReg and gCan) else "FAIL",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle("Stage G3c: PhaseProp Adler Jacobian & 0-T Shared-Bus Anti-Phase Predictive Cancellation", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    if sw:
        lk = [r for r in sw if float(r["plv"]) >= 0.99 and float(r["lock_err_pct"]) < 0.05]
        ws = [float(r["w_dram_V"]) * 1e3 for r in lk]
        ps = [float(r["phi_deg"]) for r in lk]
        ax.plot(ws, ps, "o-", color="#1f77b4", lw=2.0, label=f"1:1 Locked φ(w) ({pa['phase_span_deg']:.1f}°)")
        ax.set_xlabel("eDRAM Weight w (mV)")
        ax.set_ylabel("Locked Phase φ (deg)", color="#1f77b4")
        ax.set_title("A. PhaseProp 1:1 Pure PM & Adler Jacobian Check")
        ax.grid(True, alpha=0.3)
        intr = [r for r in lk if abs(float(r["dphi_dw_fd_deg_per_V"])) > 1.0]
        if intr:
            ax2 = ax.twinx()
            wi = [float(r["w_dram_V"]) * 1e3 for r in intr]
            jFd = [abs(float(r["dphi_dw_fd_deg_per_V"])) / 1e3 for r in intr]
            jAd = [abs(float(r["dphi_dw_adler_deg_per_V"])) / 1e3 for r in intr]
            ax2.plot(wi, jFd, "s", color="#d62728", ms=6, label="Spectre FD |dφ/dw|")
            ax2.plot(wi, jAd, "--", color="#2ca02c", lw=2.0, label=f"Adler |dφ/dw| (med err={pa['jacobian_median_rel_err_pct']:.1f}%)")
            ax2.set_ylabel("|dφ/dw| (deg/mV)", color="#2ca02c")
            ax2.legend(fontsize=8, loc="upper right")
        ax.legend(fontsize=8, loc="lower left")

    ax = axes[0, 1]
    if rg:
        cols = ["#1f77b4", "#2ca02c", "#d62728"]
        for ci, tid in enumerate(sorted(set(r["target_id"] for r in rg))):
            sub = sorted([r for r in rg if r["target_id"] == tid], key=lambda r: int(r["step"]))
            ax.plot([int(r["step"]) for r in sub], [float(r["phi_deg"]) for r in sub], "o-", color=cols[ci % 3], lw=1.8, label=f"{tid} → {sub[0]['phi_target_deg']}°")
            ax.axhline(float(sub[0]["phi_target_deg"]), color=cols[ci % 3], ls=":", lw=1.0)
        ax.set_title(f"B. Closed-Loop PhaseProp (max err={pr['max_final_err_deg']:.2f}°, PLV≥{pr['min_plv_all_steps']:.4f})")
        ax.set_xlabel("Spectre Update Step")
        ax.set_ylabel("Locked Phase φ (deg)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    if nl:
        sb = sorted([r for r in nl if r["topo"] == "shared_bus"], key=lambda r: float(r["dw_mV"]))
        dws = [float(r["dw_mV"]) for r in sb]
        af0 = [float(r["bus_A_f0_V"]) * 1e3 for r in sb]
        a2f = [float(r["bus_A_2f0_V"]) * 1e3 for r in sb]
        ax.plot(dws, af0, "o-", color="#1f77b4", lw=2.0, label="Bus Fundamental A(f₀) (mV)")
        ax.plot(dws, a2f, "s--", color="#ff7f0e", lw=1.6, label="Bus 2nd Harmonic A(2f₀) (mV)")
        ax.set_title(f"C. 0-T Shared-Bus Cancellation ({an['supp_vs_mismatched_dB']:.1f} dB Null)")
        ax.set_xlabel("Prediction Weight Mismatch Δw = w_B − w_A (mV)")
        ax.set_ylabel("Bus Spectral Amplitude (mV)")
        ax.set_ylim(-1.0, 44.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper left", frameon=True)
        ax2 = ax.twinx()
        ax2.plot(dws, [float(r["xerr_rate_GHz"]) for r in sb], "^:", color="#d62728", lw=1.4, label="Downstream XERR Rate (GHz)")
        ax2.set_ylabel("XERR Firing Rate (GHz)", color="#d62728")
        ax2.set_ylim(-0.6, 13.5)
        ax2.legend(fontsize=8.2, loc="upper right", frameon=True)

    ax = axes[1, 1]
    if mt:
        pick = ["exact_match", "err_tone0_only", "err_tone1_only", "err_tone2_only", "zero_pred"]
        sub = [next(r for r in mt if r["case_name"] == p) for p in pick if any(r["case_name"] == p for r in mt)]
        x = np.arange(len(sub))
        w = 0.25
        for k, col, lbl in ((0, "#1f77b4", "0.7 GHz"), (1, "#2ca02c", "1.3 GHz"), (2, "#d62728", "2.3 GHz")):
            ax.bar(x + (k - 1) * w, [float(r[f"dphi_amp_t{k}_deg"]) for r in sub], w, label=lbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(["Match\n(All 3)", "Unpred\n0.7G", "Unpred\n1.3G", "Unpred\n2.3G", "No Pred\n(All 3)"], fontsize=8.5)
        ax.set_title(f"D. K=3 Selective Error Cancellation ({mcP['dphi_cancel_dB']:.1f} dB, R²={mcP['dphi_err_r2']:.4f})")
        ax.set_ylabel("Residual Phase Error |Δφ(f_k)| (deg)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plotDir / "fig_g3_c_phaseprop_predcancel.png")
    plt.close(fig)
    return out


def main():
    rep = {
        "stage": "G3_SHIL_EP_Phase",
        "G3a_shil_ising": auditG3a(),
        "G3b_ep_hep": auditG3b(),
        "G3c_phaseprop_predcancel": auditG3c(),
    }
    statuses = [
        rep["G3a_shil_ising"]["gates"]["status"],
        rep["G3b_ep_hep"]["gates"]["status"],
        rep["G3c_phaseprop_predcancel"]["gates"]["status"],
    ]
    rep["overall_status"] = "ALL_PASS" if all(s == "PASS" for s in statuses) else "PARTIAL_OR_FAIL"
    outPath = baseDir / "g3_summary_report.json"
    with open(outPath, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
