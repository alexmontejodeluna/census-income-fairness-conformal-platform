"""Illustrative pedagogical screening economics (€260 TP, −€140 FP, €18 HITL, p*=0.35)."""

from __future__ import annotations

from typing import Any

import numpy as np

from census_fairness_ai.config import (
    BAYES_THRESHOLD,
    FALSE_QUALIFY_COST_EUR,
    HITL_REVIEW_EUR,
    QUALIFY_MARGIN_EUR,
)


def _eval_pol(name: str, y: np.ndarray, mask: np.ndarray, hitl_mask: np.ndarray | None = None) -> dict[str, Any]:
    if hitl_mask is None:
        hitl_mask = np.zeros(len(y), dtype=bool)
    auto = mask & (~hitl_mask)
    tp = float(np.sum(auto & (y == 1))) + 0.80 * float(np.sum(hitl_mask & (y == 1)))
    fp = float(np.sum(auto & (y == 0))) + 0.20 * float(np.sum(hitl_mask & (y == 0)))
    nh = int(np.sum(hitl_mask))
    margin = tp * QUALIFY_MARGIN_EUR
    cost_fp = fp * FALSE_QUALIFY_COST_EUR
    cost_h = nh * HITL_REVIEW_EUR
    net = margin - cost_fp - cost_h
    n_pos = max(1.0, float(np.sum(y == 1)))
    return {
        "policy": name,
        "qualified_pct": round((tp + fp) / max(1, len(y)) * 100.0, 2),
        "gt50k_capture_pct": round(tp / n_pos * 100.0, 2),
        "false_positives": round(fp, 1),
        "hitl_reviewed": nh,
        "gross_margin_eur": round(margin, 2),
        "fp_cost_eur": round(cost_fp, 2),
        "hitl_cost_eur": round(cost_h, 2),
        "net_profit_eur": round(net, 2),
    }


def evaluate_economics(
    y_te: np.ndarray,
    p_heur: np.ndarray,
    p_irls: np.ndarray,
    p_gbt: np.ndarray,
    p_ch: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
) -> dict[str, Any]:
    pols = {
        "qualify_all": _eval_pol("qualify_all", y_te, np.ones(len(y_te), dtype=bool)),
        "edu_hours_rule": _eval_pol("edu_hours_rule", y_te, p_heur >= 0.50),
        "gbt_thr_050": _eval_pol("gbt_thr_050", y_te, p_gbt >= 0.50),
        "irls_bayes": _eval_pol("irls_bayes", y_te, p_irls >= BAYES_THRESHOLD),
        "gbt_bayes": _eval_pol("gbt_bayes", y_te, p_gbt >= BAYES_THRESHOLD),
        "mondrian_hitl": _eval_pol("mondrian_hitl", y_te, p_ch >= BAYES_THRESHOLD, i0 & i1),
    }
    sweep = []
    for thr in np.linspace(0.10, 0.65, 14):
        r = _eval_pol("sweep", y_te, p_ch >= float(thr))
        sweep.append({"threshold": round(float(thr), 4), "net_profit_eur": r["net_profit_eur"], "qualified_pct": r["qualified_pct"]})

    return {
        "disclaimer": (
            f"Tarifas 100 % pedagógicas e ilustrativas (NO es asesoramiento RRHH, selección ni crédito): "
            f"+€{int(QUALIFY_MARGIN_EUR)} TP, −€{int(FALSE_QUALIFY_COST_EUR)} FP (Bayes p*={BAYES_THRESHOLD:.4f}), "
            f"revisión humana HITL €{int(HITL_REVIEW_EUR)} (80% TP retenidos, 80% FP frenados)."
        ),
        "assumptions": {
            "qualify_margin_eur": QUALIFY_MARGIN_EUR,
            "false_qualify_cost_eur": FALSE_QUALIFY_COST_EUR,
            "hitl_review_eur": HITL_REVIEW_EUR,
            "bayes_threshold": round(BAYES_THRESHOLD, 4),
            "test_rows": int(len(y_te)),
            "test_gt50k": int(np.sum(y_te == 1)),
        },
        "policies": pols,
        "threshold_sweep": sweep,
    }
