"""Global permutation importance & local log-odds waterfall on clean 22-feature model."""

from __future__ import annotations

from typing import Any

import numpy as np

from census_fairness_ai.config import CLEAN_FEATURE_NAMES
from census_fairness_ai.evaluation.benchmark import roc_auc_score


def compute_explainability(
    X_te: np.ndarray, y_te: np.ndarray, sx_te: np.ndarray, ab_te: np.ndarray, rec_ids_te: list[str],
    champ_name: str, gbt: Any, platt_gbt: Any, scaler: Any, irls: Any, platt_irls: Any,
    p_ch_te: np.ndarray, p_gbt_te: np.ndarray, p_irls_te: np.ndarray, seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_roc = roc_auc_score(y_te, p_ch_te)
    ranking = []
    for j, name in enumerate(CLEAN_FEATURE_NAMES):
        Xp = X_te.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        if champ_name == "clean_22_gbt_platt":
            pp = platt_gbt.predict_proba(gbt.predict_proba(Xp))
        else:
            pp = platt_irls.predict_proba(irls.predict_proba(scaler.transform(Xp)))
        ranking.append({"feature": name, "roc_auc_drop": round(float(max(0.0, base_roc - roc_auc_score(y_te, pp))), 5)})
    ranking.sort(key=lambda r: r["roc_auc_drop"], reverse=True)

    pos = np.where((y_te == 1) & (p_ch_te >= 0.40) & (p_ch_te <= 0.85))[0]
    idx = int(pos[0]) if pos.size else int(np.where(y_te == 1)[0][0])
    z_row = scaler.transform(X_te[idx : idx + 1])[0]
    contrib = irls.explain_row(z_row)
    wf = [
        {"feature": CLEAN_FEATURE_NAMES[j], "raw_value": round(float(X_te[idx, j]), 4), "log_odds": round(float(contrib[j]), 4)}
        for j in range(len(CLEAN_FEATURE_NAMES))
    ]
    wf.sort(key=lambda r: abs(r["log_odds"]), reverse=True)

    return {
        "champion_model": champ_name,
        "sample_size": int(len(y_te)),
        "baseline_roc_auc": round(float(base_roc), 4),
        "permutation_ranking": ranking,
        "case_study": {
            "record_id": rec_ids_te[idx],
            "sex_group": str(sx_te[idx]),
            "age_band": str(ab_te[idx]),
            "actual_gt50k": int(y_te[idx]),
            "champ_prob": round(float(p_ch_te[idx]), 4),
            "gbt_platt_prob": round(float(p_gbt_te[idx]), 4),
            "irls_prob": round(float(p_irls_te[idx]), 4),
            "waterfall_top10": wf[:10],
            "features": {CLEAN_FEATURE_NAMES[j]: round(float(X_te[idx, j]), 4) for j in range(len(CLEAN_FEATURE_NAMES))},
        },
    }
