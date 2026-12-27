"""Generate 3 publication-grade 4-panel PNG charts for UCI #2 Adult Census platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

BLUE, TEAL, AMBER, RED, SLATE, PURPLE = "#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#475569", "#6D28D9"


def generate_charts(metrics: dict[str, Any], assets_dir: Path) -> list[str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    bm, ec, eq, ex = metrics["benchmark"], metrics["economics"], metrics["fairness"], metrics["explainability"]
    pa = bm["proxy_audit"]

    # ── Chart 1: Proxy-Discrimination Trap & Illustrative Screening P&L ──
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=160)
    fig.suptitle(
        "UCI #2 Adult Census (48,842 Real Rows, 0 Synthetic): Proxy-Discrimination Trap & Illustrative P&L",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    ax = axes[0, 0]
    cats = ["Edu+Hrs\nHeuristic", "Clean 22\nIRLS+Platt", "Clean 22\nGBT+Platt", "fnlwgt\nTrap (23)", "Proxy Leak\n(25)*"]
    keys = ["edu_hours_heuristic", "clean_22_irls_platt", "clean_22_gbt_platt", "fnlwgt_trap_gbt_platt", "proxy_25_gbt_platt"]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w / 2, [bm["models"][k]["roc_auc"] for k in keys], w, color=[BLUE, BLUE, BLUE, AMBER, RED], label="ROC-AUC")
    b2 = ax.bar(x + w / 2, [bm["models"][k]["pr_auc"] for k in keys], w, color=[TEAL, TEAL, TEAL, SLATE, PURPLE], label="PR-AUC")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, 1.09); ax.set_title("A. Clean vs fnlwgt vs Proxy (*Married/Husband/Wife)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.5); ax.grid(axis="y")

    ax = axes[0, 1]
    cs, ps = pa["clean_sex_disparity"], pa["proxy_sex_disparity"]
    gcats = ["ΔFPR\n(Error Gap)", "ΔTPR\n(Recall Gap)", "ΔSelection\n(Rate Gap)"]
    xg = np.arange(3)
    b1 = ax.bar(xg - 0.19, [cs["delta_fpr_pp"], cs["delta_tpr_pp"], cs["delta_selection_pp"]], 0.36, color=TEAL, label="Clean 22 (PASS)")
    b2 = ax.bar(xg + 0.19, [ps["delta_fpr_pp"], ps["delta_tpr_pp"], ps["delta_selection_pp"]], 0.36, color=RED, label="Proxy 25 (FAIL)")
    ax.axhline(5.0, color=SLATE, linestyle="--", linewidth=1.1, label="5 pp PASS limit")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}pp", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xg); ax.set_xticklabels(gcats, fontsize=8.2)
    ax.set_ylim(0, max(ps["delta_selection_pp"], ps["delta_fpr_pp"]) + 9.0)
    ax.set_ylabel("Gender Gap (percentage points)")
    ax.set_title(f"B. Proxy Gender Disparity Cost (ΔFPR {pa['dfpr_multiplier']}× Worse!)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[1, 0]
    pkeys = ["qualify_all", "edu_hours_rule", "gbt_thr_050", "irls_bayes", "gbt_bayes", "mondrian_hitl"]
    plabs = ["Qualify All", "Edu≥13 & Hrs≥40", "GBT @0.50", "IRLS Bayes", "GBT Bayes", "Mondrian+HITL"]
    profs = [ec["policies"][k]["net_profit_eur"] / 1000.0 for k in pkeys]
    pcols = [RED if v < 0 else (TEAL if k == "mondrian_hitl" else BLUE) for k, v in zip(pkeys, profs)]
    bars = ax.barh(plabs, profs, color=pcols, height=0.62)
    mn, mx = min(0.0, min(profs)), max(0.0, max(profs))
    span = max(120.0, mx - mn)
    for bar, v in zip(bars, profs):
        off = span * 0.022 if v >= 0 else -span * 0.022
        ax.text(v + off, bar.get_y() + bar.get_height() / 2, f"€{v:,.1f}k", va="center", ha="left" if v >= 0 else "right", fontsize=7.6, fontweight="bold")
    ax.axvline(0, color="#334155", linewidth=1.0); ax.invert_yaxis()
    ax.set_xlim(mn - span * 0.25, mx + span * 0.25)
    ax.set_xlabel("Illustrative Net Screening Value (€k, n=16,253)")
    ax.set_title("C. Pedagogical Screening P&L (+€260 TP / −€140 FP / €18 HITL)")
    ax.grid(axis="x")

    ax = axes[1, 1]
    sw = ec["threshold_sweep"]
    thrs = [r["threshold"] for r in sw]
    sp = [r["net_profit_eur"] / 1000.0 for r in sw]
    sq = [r["qualified_pct"] for r in sw]
    l1 = ax.plot(thrs, sp, color=BLUE, marker="o", markersize=4, linewidth=2, label="Net Value (€k)")
    lv = ax.axvline(ec["assumptions"]["bayes_threshold"], color=PURPLE, linestyle="--", linewidth=1.3, label=f"Bayes p*={ec['assumptions']['bayes_threshold']:.2f}")
    ax.set_xlabel("Probability Cutoff"); ax.set_ylabel("Net Value (€k)", color=BLUE)
    ax.set_ylim(min(sp) - 35, max(sp) + 60)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(thrs, sq, color=TEAL, marker="s", markersize=4, linewidth=2, label="Qualified %")
    ax2.set_ylabel("Qualified Profiles (%)", color=TEAL); ax2.set_ylim(0, 105)
    ax.legend(l1 + l2 + [lv], [l.get_label() for l in l1 + l2] + [lv.get_label()], loc="lower center", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax.set_title("D. Value vs Qualification Rate Sweep")
    ax.grid(True)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c1 = "census_proxy_trap_and_pnl.png"
    fig.savefig(assets_dir / c1, dpi=160); plt.close(fig)

    # ── Chart 2: Calibration, Mondrian 90%, Sector Shift & 5-Fold CV ──
    champ_base = bm["champion_model"].replace("_platt", "")
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=160)
    fig.suptitle(
        "Clean 22-Feature Reliability: Calibration, Mondrian (90%), Sector Shift & 5-Fold CV",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.1, label="Perfect")
    for suffix, name, col, lbl in [("_raw", "raw", RED, "Raw"), ("_platt", "platt", BLUE, "Platt"), ("_pava", "pava", TEAL, "PAVA")]:
        bins = bm["calibration_curves"][name]
        if bins:
            ece = bm["models"][champ_base + suffix]["ece"]
            ax.plot([b["mean_pred"] for b in bins], [b["empirical_rate"] for b in bins], marker="o", linewidth=1.8, color=col, label=f"{lbl} (ECE {ece:.4f})")
    ax.set_xlabel("Predicted Probability (>50K)"); ax.set_ylabel("Empirical Rate (>50K)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.set_title(f"A. Reliability Diagram ({bm['champion_model'].upper()})")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white"); ax.grid(True)

    ax = axes[0, 1]
    cm, cd = bm["conformal"]["marginal"], bm["conformal"]["mondrian"]
    xc = np.arange(3)
    b1 = ax.bar(xc - 0.18, [cm["coverage_y0"] * 100, cm["coverage_y1"] * 100, cm["abstain_hitl_pct"]], 0.36, color=AMBER, label="Marginal (90%)")
    b2 = ax.bar(xc + 0.18, [cd["coverage_y0"] * 100, cd["coverage_y1"] * 100, cd["abstain_hitl_pct"]], 0.36, color=TEAL, label="Mondrian (90%)")
    ax.axhline(90.0, color=RED, linestyle="--", linewidth=1.2, label="90% Target")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=7.4, fontweight="bold", bbox={"boxstyle": "round,pad=0.1", "facecolor": "#F8FAFC", "edgecolor": "none", "alpha": 0.85})
    ax.set_xticks(xc); ax.set_xticklabels(["Coverage y=0\n(<=50K)", "Coverage y=1\n(>50K)", "HITL Review\n(% Profiles)"])
    ax.set_ylim(0, 122); ax.set_title("B. Split Conformal Uncertainty Gate (α=0.10)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[1, 0]
    sh = bm["sector_shift"]
    ecv = [sh["target_raw"]["ece"], sh["target_platt_local"]["ece"]]
    mpv = [sh["raw_mean_pred"] * 100.0, sh["platt_local_mean_pred"] * 100.0]
    xs = np.arange(2)
    b = ax.bar(xs, ecv, color=[RED, TEAL], width=0.50)
    for i, bar in enumerate(b):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0025, f"ECE {ecv[i]:.4f}\nmean {mpv[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels([f"Raw GBT\n(Private→Gov/Self)", f"Local Platt\n(n_cal={sh['target_cal_rows']:,})"], fontsize=8.3)
    ax.set_ylim(0, max(ecv) * 1.50 + 0.01)
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title(f"C. Sector Shift (true {sh['target_gt50k_pct']:.1f}% >50K, ECE −{sh['ece_reduction_pct']:.1f}%)")
    ax.grid(axis="y")

    ax = axes[1, 1]
    cv = bm["cv_5fold"]
    cv_cats = ["IRLS ROC\n(5-Fold CV)", "GBT ROC\n(5-Fold CV)", "IRLS PR\n(5-Fold CV)", "GBT PR\n(5-Fold CV)"]
    cv_vals = [cv["irls_roc_mean"], cv["gbt_roc_mean"], cv["irls_pr_mean"], cv["gbt_pr_mean"]]
    cv_errs = [cv["irls_roc_std"], cv["gbt_roc_std"], 0.0, 0.0]
    b = ax.bar(np.arange(4), cv_vals, yerr=cv_errs, capsize=5, color=[BLUE, TEAL, BLUE, TEAL], width=0.54)
    for bar, v, e in zip(b, cv_vals, cv_errs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.025, f"{v:.4f}", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(cv_cats, fontsize=8.0)
    ax.set_ylim(0, 1.04); ax.set_title(f"D. 5-Fold CV (Official Train, n={cv['rows_used']:,})")
    ax.grid(axis="y")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c2 = "census_conformal_and_sector_shift.png"
    fig.savefig(assets_dir / c2, dpi=160); plt.close(fig)

    # ── Chart 3: 3-Axis EU AI Act Fairness & Explainability ──
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=160)
    fig.suptitle(
        "EU AI Act Annex III: Clean 22-Feature Fairness Audit (3 Axes) & Explainability",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    ax = axes[0, 0]
    ax_keys = ["by_sex", "by_age_band", "by_race"]
    ax_labs = ["SEX\n(excl. from X)", "AGE_BAND\n(excl. from X)", "RACE\n(excl. from X)"]
    xa = np.arange(3)
    raw_d = [eq[k]["raw_delta_fpr_pp"] for k in ax_keys]
    mit_d = [eq[k]["mit_delta_fpr_pp"] for k in ax_keys]
    b1 = ax.bar(xa - 0.19, raw_d, 0.36, color=RED, label="Global Bayes (p*=0.35)")
    b2 = ax.bar(xa + 0.19, mit_d, 0.36, color=TEAL, label="Equal-FPR Post-Proc.")
    ax.axhline(5.0, color=SLATE, linestyle="--", linewidth=1.1, label="5 pp PASS limit")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if 4.0 <= h <= 5.6:
            ax.text(bar.get_x() + bar.get_width() / 2, h - 0.95, f"{h:.1f}", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xa); ax.set_xticklabels(ax_labs, fontsize=8.2)
    ax.set_ylim(0, max(max(raw_d), max(mit_d)) + 5.5)
    ax.set_ylabel("FPR Gap ΔFPR (pp)")
    ax.set_title("A. 3-Axis ΔFPR Before vs After Equal-FPR")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[0, 1]
    rg = eq["by_race"]["groups"]
    xr = np.arange(len(rg))
    b1 = ax.bar(xr - 0.19, [r["raw_fpr_pct"] for r in rg], 0.36, color=RED, label=f"Global (Δ{eq['by_race']['raw_delta_fpr_pp']}pp {eq['by_race']['raw_verdict']})")
    b2 = ax.bar(xr + 0.19, [r["mit_fpr_pct"] for r in rg], 0.36, color=TEAL, label=f"Equal-FPR (Δ{eq['by_race']['mit_delta_fpr_pp']}pp {eq['by_race']['mit_verdict']})")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.1f}%", ha="center", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xr); ax.set_xticklabels([r["group"] for r in rg], fontsize=8.3)
    ax.set_ylim(0, max(max(r["raw_fpr_pct"] for r in rg), max(r["mit_fpr_pct"] for r in rg)) + 8.0)
    ax.set_ylabel("False Positive Rate (%)"); ax.set_title("B. RACE Subgroup FPR (Honest Residual Gap)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[1, 0]
    top = ex["permutation_ranking"][:10]
    t_vals = [r["roc_auc_drop"] for r in top]
    bars = ax.barh([r["feature"] for r in top], t_vals, color=BLUE, height=0.62)
    mx_t = max(0.01, max(t_vals))
    for bar, v in zip(bars, t_vals):
        ax.text(v + mx_t * 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.3, fontweight="bold")
    ax.set_xlim(0, mx_t * 1.28); ax.invert_yaxis()
    ax.set_xlabel("Holdout ROC-AUC Drop (Permutation)")
    ax.set_title("C. Top-10 Global Importance (Clean 22 Features)")
    ax.grid(axis="x")

    ax = axes[1, 1]
    cs_row = ex["case_study"]
    wf = cs_row["waterfall_top10"][:8]
    wv = [r["log_odds"] for r in wf]
    bars = ax.barh([r["feature"] for r in wf], wv, color=[TEAL if v >= 0 else RED for v in wv], height=0.62)
    lim = max(0.5, max(abs(v) for v in wv) * 1.34)
    for bar, v in zip(bars, wv):
        off = lim * 0.022 if v >= 0 else -lim * 0.022
        ax.text(v + off, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.3, fontweight="bold")
    ax.axvline(0, color="#334155", linewidth=1.0); ax.invert_yaxis()
    ax.set_xlim(-lim, lim); ax.set_xlabel("IRLS Log-Odds Contribution (+ favours >50K)")
    ax.set_title(f"D. Real Case {cs_row['record_id']} ({cs_row['sex_group']}, {cs_row['age_band']}, P={cs_row['champ_prob']*100:.1f}%)")
    ax.grid(axis="x")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c3 = "census_fairness_and_explain.png"
    fig.savefig(assets_dir / c3, dpi=160); plt.close(fig)
    return [c1, c2, c3]
