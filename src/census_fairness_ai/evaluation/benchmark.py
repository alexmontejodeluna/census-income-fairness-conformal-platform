"""Benchmarking, proxy-discrimination trap, fnlwgt audit, 5-fold CV, Mondrian 90% & sector shift."""

from __future__ import annotations

from typing import Any

import numpy as np

from census_fairness_ai.config import BAYES_THRESHOLD, CONFORMAL_ALPHA, SEED
from census_fairness_ai.models.calibration import (
    IsotonicPAVACalibrator,
    PlattCalibrator,
    expected_calibration_error,
    reliability_bins,
)
from census_fairness_ai.models.conformal import SplitConformalClassifier
from census_fairness_ai.models.gbt import FastBinnedGBTClassifier
from census_fairness_ai.models.logistic import IRLSLogisticRegression
from census_fairness_ai.models.preprocessing import SignedLogRobustScaler


def roc_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def eval_binary(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    pred = (p >= thr).astype(np.int32)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * tpr / max(1e-9, prec + tpr)
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(pr_auc_score(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "tpr": round(float(tpr), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _sex_disparity(y: np.ndarray, p: np.ndarray, sex: np.ndarray, thr: float = BAYES_THRESHOLD) -> dict[str, Any]:
    rows = {}
    fprs, tprs, sels = [], [], []
    for sx in ("Female", "Male"):
        m = sex == sx
        yt = y[m]
        pred = p[m] >= thr
        fpr = float(np.mean(pred[yt == 0]) * 100.0) if np.any(yt == 0) else 0.0
        tpr = float(np.mean(pred[yt == 1]) * 100.0) if np.any(yt == 1) else 0.0
        sel = float(np.mean(pred) * 100.0)
        fprs.append(fpr); tprs.append(tpr); sels.append(sel)
        rows[sx] = {"rows": int(np.sum(m)), "gt50k_pct": round(float(np.mean(yt) * 100.0), 2), "fpr_pct": round(fpr, 2), "tpr_pct": round(tpr, 2), "selection_pct": round(sel, 2)}
    dfpr = round(abs(fprs[1] - fprs[0]), 2)
    dtpr = round(abs(tprs[1] - tprs[0]), 2)
    dsel = round(abs(sels[1] - sels[0]), 2)
    return {
        "threshold": thr,
        "delta_fpr_pp": dfpr,
        "delta_tpr_pp": dtpr,
        "delta_selection_pp": dsel,
        "verdict": "PASS" if dfpr <= 5.0 else "REVIEW_REQUIRED" if dfpr <= 10.0 else "FAIL",
        "groups": rows,
    }


def _stratified_kfold_cv(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int32)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            folds[i] = pos % n_splits
    ir_r, ir_p, gb_r, gb_p = [], [], [], []
    for k in range(n_splits):
        va = folds == k; tr = ~va
        sc = SignedLogRobustScaler().fit(X[tr])
        mi = IRLSLogisticRegression(l2=10.0).fit(sc.transform(X[tr]), y[tr])
        pi = mi.predict_proba(sc.transform(X[va]))
        mg = FastBinnedGBTClassifier(n_estimators=55, max_depth=3, learning_rate=0.08, min_leaf=30, n_bins=32, l2_leaf=2.5).fit(X[tr], y[tr])
        pg = mg.predict_proba(X[va])
        ir_r.append(roc_auc_score(y[va], pi)); ir_p.append(pr_auc_score(y[va], pi))
        gb_r.append(roc_auc_score(y[va], pg)); gb_p.append(pr_auc_score(y[va], pg))
    return {
        "n_splits": n_splits,
        "rows_used": int(len(y)),
        "irls_roc_mean": round(float(np.mean(ir_r)), 4),
        "irls_roc_std": round(float(np.std(ir_r)), 4),
        "irls_pr_mean": round(float(np.mean(ir_p)), 4),
        "gbt_roc_mean": round(float(np.mean(gb_r)), 4),
        "gbt_roc_std": round(float(np.std(gb_r)), 4),
        "gbt_pr_mean": round(float(np.mean(gb_p)), 4),
    }


def run_benchmark(ds: dict[str, Any]) -> dict[str, Any]:
    Xc, Xp, Xf, Xs = ds["X_clean"], ds["X_proxy"], ds["X_fnlwgt"], ds["X_shift"]
    y, splits, off_sp = ds["y"], ds["splits"], ds["official_splits"]
    sex, sectors = ds["sex"], ds["sectors"]
    tr, ca, te = splits == "train", splits == "cal", splits == "test"

    # 1. Simple heuristic: Bachelor+ AND >=40 hrs/week
    p_heur_te = np.where((Xc[te, 0] >= 13.0) & (Xc[te, 1] >= 40.0), 0.52, 0.14)

    # 2. Clean 22-feature IRLS + Platt + PAVA
    sc = SignedLogRobustScaler().fit(Xc[tr])
    Z_tr, Z_ca, Z_te = sc.transform(Xc[tr]), sc.transform(Xc[ca]), sc.transform(Xc[te])
    irls = IRLSLogisticRegression(l2=10.0).fit(Z_tr, y[tr])
    p_irls_ca_raw = irls.predict_proba(Z_ca)
    p_irls_te_raw = irls.predict_proba(Z_te)
    platt_irls = PlattCalibrator().fit(p_irls_ca_raw, y[ca])
    pava_irls = IsotonicPAVACalibrator().fit(p_irls_ca_raw, y[ca])
    p_irls_ca = platt_irls.predict_proba(p_irls_ca_raw)
    p_irls_te = platt_irls.predict_proba(p_irls_te_raw)
    p_irls_pava_te = pava_irls.predict_proba(p_irls_te_raw)

    # 3. Clean 22-feature GBT + Platt + PAVA
    gbt = FastBinnedGBTClassifier(n_estimators=70, max_depth=3, learning_rate=0.08, min_leaf=30, n_bins=32, l2_leaf=2.5).fit(Xc[tr], y[tr])
    p_gbt_ca_raw = gbt.predict_proba(Xc[ca])
    p_gbt_te_raw = gbt.predict_proba(Xc[te])
    platt_gbt = PlattCalibrator().fit(p_gbt_ca_raw, y[ca])
    pava_gbt = IsotonicPAVACalibrator().fit(p_gbt_ca_raw, y[ca])
    p_gbt_ca = platt_gbt.predict_proba(p_gbt_ca_raw)
    p_gbt_te = platt_gbt.predict_proba(p_gbt_te_raw)
    p_gbt_pava_te = pava_gbt.predict_proba(p_gbt_te_raw)

    # 4. fnlwgt sampling-weight trap (23 features)
    gbt_f = FastBinnedGBTClassifier(n_estimators=70, max_depth=3, learning_rate=0.08, min_leaf=30, n_bins=32, l2_leaf=2.5).fit(Xf[tr], y[tr])
    pl_f = PlattCalibrator().fit(gbt_f.predict_proba(Xf[ca]), y[ca])
    p_fnl_te = pl_f.predict_proba(gbt_f.predict_proba(Xf[te]))

    # 5. Proxy-discrimination trap (25 features: adds Married-civ-spouse, Husband, Wife — NO sex/race/age!)
    gbt_p = FastBinnedGBTClassifier(n_estimators=70, max_depth=3, learning_rate=0.08, min_leaf=30, n_bins=32, l2_leaf=2.5).fit(Xp[tr], y[tr])
    pl_p = PlattCalibrator().fit(gbt_p.predict_proba(Xp[ca]), y[ca])
    p_prx_te = pl_p.predict_proba(gbt_p.predict_proba(Xp[te]))

    irls_ev = eval_binary(y[te], p_irls_te, 0.5)
    gbt_ev = eval_binary(y[te], p_gbt_te, 0.5)
    fnl_ev = eval_binary(y[te], p_fnl_te, 0.5)
    prx_ev = eval_binary(y[te], p_prx_te, 0.5)

    # Champion chosen strictly among CLEAN non-proxy models!
    champ_name = "clean_22_gbt_platt" if gbt_ev["pr_auc"] >= irls_ev["pr_auc"] else "clean_22_irls_platt"
    if champ_name == "clean_22_gbt_platt":
        p_ch_ca, p_ch_te = p_gbt_ca, p_gbt_te
        cal_raw, cal_platt, cal_pava = p_gbt_te_raw, p_gbt_te, p_gbt_pava_te
    else:
        p_ch_ca, p_ch_te = p_irls_ca, p_irls_te
        cal_raw, cal_platt, cal_pava = p_irls_te_raw, p_irls_te, p_irls_pava_te

    models_out = {
        "edu_hours_heuristic": eval_binary(y[te], p_heur_te, 0.5),
        "clean_22_irls_raw": eval_binary(y[te], p_irls_te_raw, 0.5),
        "clean_22_irls_platt": irls_ev,
        "clean_22_irls_pava": eval_binary(y[te], p_irls_pava_te, 0.5),
        "clean_22_gbt_raw": eval_binary(y[te], p_gbt_te_raw, 0.5),
        "clean_22_gbt_platt": gbt_ev,
        "clean_22_gbt_pava": eval_binary(y[te], p_gbt_pava_te, 0.5),
        "fnlwgt_trap_gbt_platt": fnl_ev,
        "proxy_25_gbt_platt": prx_ev,
    }

    clean_sex = _sex_disparity(y[te], p_ch_te, sex[te], BAYES_THRESHOLD)
    proxy_sex = _sex_disparity(y[te], p_prx_te, sex[te], BAYES_THRESHOLD)
    proxy_audit = {
        "proxy_features_added": ["proxy_married_civ", "proxy_rel_husband", "proxy_rel_wife"],
        "clean_roc_auc": gbt_ev["roc_auc"],
        "proxy_roc_auc": prx_ev["roc_auc"],
        "roc_gain_from_proxy": round(prx_ev["roc_auc"] - gbt_ev["roc_auc"], 4),
        "pr_gain_from_proxy": round(prx_ev["pr_auc"] - gbt_ev["pr_auc"], 4),
        "fnlwgt_roc_delta": round(fnl_ev["roc_auc"] - gbt_ev["roc_auc"], 4),
        "fnlwgt_ece_delta": round(fnl_ev["ece"] - gbt_ev["ece"], 4),
        "clean_sex_disparity": clean_sex,
        "proxy_sex_disparity": proxy_sex,
        "dfpr_multiplier": round(proxy_sex["delta_fpr_pp"] / max(0.01, clean_sex["delta_fpr_pp"]), 2),
    }

    # 5-fold stratified CV on official train+cal (32,537 rows)
    tr_all = off_sp == "train"
    cv5 = _stratified_kfold_cv(Xc[tr_all], y[tr_all], n_splits=5)

    # Conformal 90% (Marginal vs Mondrian) on clean champion
    cf_marg = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=False).fit(p_ch_ca, y[ca])
    cf_mond = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=True).fit(p_ch_ca, y[ca])
    conformal_out = {
        "model": champ_name,
        "marginal": cf_marg.evaluate(p_ch_te, y[te]),
        "mondrian": cf_mond.evaluate(p_ch_te, y[te]),
    }

    # Real Sector Shift: Private -> Government + Self-Employed (19 sector-free features)
    priv_tr = (sectors == "Private") & (off_sp == "train")
    nonp_cal = np.isin(sectors, ["Government", "Self-Employed"]) & (off_sp == "train")
    nonp_te = np.isin(sectors, ["Government", "Self-Employed"]) & (off_sp == "test")
    gbt_sh = FastBinnedGBTClassifier(n_estimators=70, max_depth=3, learning_rate=0.08, min_leaf=30, n_bins=32, l2_leaf=2.5).fit(Xs[priv_tr], y[priv_tr])
    p_np_cal = gbt_sh.predict_proba(Xs[nonp_cal])
    p_np_raw = gbt_sh.predict_proba(Xs[nonp_te])
    pl_np = PlattCalibrator(l2=0.5).fit(p_np_cal, y[nonp_cal])
    p_np_loc = pl_np.predict_proba(p_np_raw)
    np_raw_ev = eval_binary(y[nonp_te], p_np_raw, 0.5)
    np_loc_ev = eval_binary(y[nonp_te], p_np_loc, 0.5)
    ece_red = round((np_raw_ev["ece"] - np_loc_ev["ece"]) / max(1e-9, np_raw_ev["ece"]) * 100.0, 1)

    sector_shift = {
        "source_sector": "Private",
        "target_sector": "Government + Self-Employed",
        "features_used": int(Xs.shape[1]),
        "private_train_rows": int(np.sum(priv_tr)),
        "private_gt50k_pct": round(float(np.mean(y[priv_tr]) * 100.0), 2),
        "target_cal_rows": int(np.sum(nonp_cal)),
        "target_test_rows": int(np.sum(nonp_te)),
        "target_gt50k_pct": round(float(np.mean(y[nonp_te]) * 100.0), 2),
        "raw_mean_pred": round(float(np.mean(p_np_raw)), 4),
        "platt_local_mean_pred": round(float(np.mean(p_np_loc)), 4),
        "target_raw": np_raw_ev,
        "target_platt_local": np_loc_ev,
        "ece_reduction_pct": ece_red,
    }

    return {
        "champion_model": champ_name,
        "models": models_out,
        "proxy_audit": proxy_audit,
        "cv_5fold": cv5,
        "calibration_curves": {
            "raw": reliability_bins(y[te], cal_raw, n_bins=10, min_count=20),
            "platt": reliability_bins(y[te], cal_platt, n_bins=10, min_count=20),
            "pava": reliability_bins(y[te], cal_pava, n_bins=10, min_count=20),
        },
        "conformal": conformal_out,
        "sector_shift": sector_shift,
        "_artifacts": {
            "scaler": sc, "irls": irls, "platt_irls": platt_irls,
            "gbt": gbt, "platt_gbt": platt_gbt, "cf_mond": cf_mond,
            "p_heur_te": p_heur_te,
            "p_irls_ca": p_irls_ca, "p_irls_te": p_irls_te,
            "p_gbt_ca": p_gbt_ca, "p_gbt_te": p_gbt_te,
            "p_ch_ca": p_ch_ca, "p_ch_te": p_ch_te,
            "train_medians": np.median(Xc[tr], axis=0).tolist(),
        },
    }
