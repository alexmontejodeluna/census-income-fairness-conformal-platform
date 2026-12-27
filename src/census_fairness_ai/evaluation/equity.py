"""3-axis EU AI Act Annex III fairness audit (SEX, AGE_BAND, RACE) & Equal-FPR calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from census_fairness_ai.config import AGE_BANDS, BAYES_THRESHOLD, RACE_GROUPS, SEX_GROUPS
from census_fairness_ai.evaluation.benchmark import roc_auc_score


def _audit(
    groups: tuple[str, ...],
    y_cal: np.ndarray, p_cal: np.ndarray, g_cal: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, g_te: np.ndarray,
    thr: float,
) -> dict[str, Any]:
    target_fpr = float(np.mean(p_cal[y_cal == 0] >= thr)) if np.any(y_cal == 0) else 0.12
    rows, rfs, mfs = [], [], []
    for gv in groups:
        mc, mt = g_cal == gv, g_te == gv
        if not np.any(mt):
            continue
        neg_cal = p_cal[mc & (y_cal == 0)]
        tg = float(np.quantile(neg_cal, np.clip(1.0 - target_fpr, 0.01, 0.99))) if neg_cal.size else thr
        pr, pm, yt = p_te[mt] >= thr, p_te[mt] >= tg, y_te[mt]
        rf = float(np.mean(pr[yt == 0]) * 100.0) if np.any(yt == 0) else 0.0
        rt = float(np.mean(pr[yt == 1]) * 100.0) if np.any(yt == 1) else 0.0
        mf = float(np.mean(pm[yt == 0]) * 100.0) if np.any(yt == 0) else 0.0
        mtpr = float(np.mean(pm[yt == 1]) * 100.0) if np.any(yt == 1) else 0.0
        rfs.append(rf); mfs.append(mf)
        rows.append({
            "group": gv,
            "test_rows": int(np.sum(mt)),
            "gt50k_pct": round(float(np.mean(yt) * 100.0), 2),
            "roc_auc": round(roc_auc_score(yt, p_te[mt]), 4),
            "raw_fpr_pct": round(rf, 2), "raw_tpr_pct": round(rt, 2),
            "mit_fpr_pct": round(mf, 2), "mit_tpr_pct": round(mtpr, 2),
            "equal_fpr_threshold": round(tg, 4),
        })
    rd = round(max(rfs) - min(rfs), 2) if rfs else 0.0
    md = round(max(mfs) - min(mfs), 2) if mfs else 0.0
    return {
        "target_cal_fpr_pct": round(target_fpr * 100.0, 2),
        "raw_delta_fpr_pp": rd,
        "raw_verdict": "PASS" if rd <= 5.0 else "REVIEW_REQUIRED" if rd <= 10.0 else "FAIL",
        "mit_delta_fpr_pp": md,
        "mit_verdict": "PASS" if md <= 5.0 else "REVIEW_REQUIRED" if md <= 10.0 else "FAIL",
        "groups": rows,
    }


def evaluate_fairness(
    y_cal: np.ndarray, p_cal: np.ndarray, sx_c: np.ndarray, ab_c: np.ndarray, rc_c: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, sx_t: np.ndarray, ab_t: np.ndarray, rc_t: np.ndarray,
    proxy_comparison: dict[str, Any],
) -> dict[str, Any]:
    return {
        "bayes_threshold": round(BAYES_THRESHOLD, 4),
        "note": "sex, race, age, native_country, fnlwgt, marital_status y relationship excluidos de X_clean.",
        "by_sex": _audit(SEX_GROUPS, y_cal, p_cal, sx_c, y_te, p_te, sx_t, BAYES_THRESHOLD),
        "by_age_band": _audit(AGE_BANDS, y_cal, p_cal, ab_c, y_te, p_te, ab_t, BAYES_THRESHOLD),
        "by_race": _audit(RACE_GROUPS, y_cal, p_cal, rc_c, y_te, p_te, rc_t, BAYES_THRESHOLD),
        "proxy_comparison": proxy_comparison,
    }
