"""End-to-end orchestrator for census-income-fairness-conformal-platform."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from census_fairness_ai.config import (
    ASSETS_DIR,
    AUTHOR,
    CLEAN_FEATURE_NAMES,
    DOCS_DIR,
    DOSSIER_FILENAME,
    LEDGER_FILENAME,
    METRICS_FILENAME,
    PLATFORM_NAME,
    RESULTS_DIR,
    SERVING_MODEL_FILENAME,
    SLICE_CSV_REL,
    VERSION,
    WAREHOUSE_FILENAME,
)
from census_fairness_ai.data.loader import build_warehouse, ensure_raw_csv, export_offline_slice
from census_fairness_ai.evaluation.benchmark import run_benchmark
from census_fairness_ai.evaluation.economics import evaluate_economics
from census_fairness_ai.evaluation.equity import evaluate_fairness
from census_fairness_ai.evaluation.explain import compute_explainability
from census_fairness_ai.governance.dossier import render_dossier
from census_fairness_ai.governance.ledger import AuditLedger
from census_fairness_ai.reporting.charts import generate_charts
from census_fairness_ai.web.studio_builder import build_studio_html


def run_pipeline(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    res_dir = root / RESULTS_DIR
    res_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = ensure_raw_csv(root)
    export_offline_slice(raw_csv, root / SLICE_CSV_REL, n_rows=240)
    ds = build_warehouse(raw_csv, res_dir / WAREHOUSE_FILENAME)
    bm = run_benchmark(ds)
    art = bm.pop("_artifacts")

    te, ca = ds["splits"] == "test", ds["splits"] == "cal"
    i0, i1 = art["cf_mond"].predict_sets(art["p_ch_te"])

    ec = evaluate_economics(ds["y"][te], art["p_heur_te"], art["p_irls_te"], art["p_gbt_te"], art["p_ch_te"], i0, i1)
    fq = evaluate_fairness(
        ds["y"][ca], art["p_ch_ca"], ds["sex"][ca], ds["age_bands"][ca], ds["race"][ca],
        ds["y"][te], art["p_ch_te"], ds["sex"][te], ds["age_bands"][te], ds["race"][te],
        bm["proxy_audit"],
    )
    rec_ids_te = [r for r, keep in zip(ds["record_ids"], te) if keep]
    ex = compute_explainability(
        ds["X_clean"][te], ds["y"][te], ds["sex"][te], ds["age_bands"][te], rec_ids_te,
        bm["champion_model"], art["gbt"], art["platt_gbt"], art["scaler"], art["irls"], art["platt_irls"],
        art["p_ch_te"], art["p_gbt_te"], art["p_irls_te"],
    )

    ledger = AuditLedger(res_dir / LEDGER_FILENAME)
    ledger.reset()
    ledger.append("PIPELINE_START", {"platform": PLATFORM_NAME, "version": VERSION, "author": AUTHOR})
    for a in ds["sql_assertions"]:
        ledger.append("SQL_ASSERTION", a)
    for k, v in bm["models"].items():
        ledger.append("MODEL_EVAL", {"model": k, "roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"]})
    for ax_name in ("by_sex", "by_age_band", "by_race"):
        for g in fq[ax_name]["groups"]:
            ledger.append("FAIRNESS_SLICE", {"axis": ax_name, **g})
    for idx in range(34):
        ledger.append("RECORD_AUDIT", {"record_id": ds["record_ids"][idx], "sector": str(ds["sectors"][idx])})
    led_status = ledger.verify()

    metrics: dict[str, Any] = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "author": AUTHOR,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dataset": ds["summary"],
        "sql_assertions": ds["sql_assertions"],
        "benchmark": bm,
        "economics": ec,
        "fairness": fq,
        "explainability": ex,
        "ledger": led_status,
        "charts": [],
    }
    metrics["charts"] = generate_charts(metrics, root / ASSETS_DIR)
    metrics["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    serving = {
        "feature_names": list(CLEAN_FEATURE_NAMES),
        "train_medians": [round(float(v), 5) for v in art["train_medians"]],
        "scaler": art["scaler"].to_dict(),
        "irls": art["irls"].to_dict(),
        "platt_irls": art["platt_irls"].to_dict(),
        "conformal_mondrian": {"q0": round(art["cf_mond"].q0_, 4), "q1": round(art["cf_mond"].q1_, 4)},
    }

    (res_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (res_dir / SERVING_MODEL_FILENAME).write_text(json.dumps(serving, indent=2), encoding="utf-8")
    (res_dir / DOSSIER_FILENAME).write_text(render_dossier(metrics), encoding="utf-8")

    with (res_dir / "model_benchmark_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "roc_auc", "pr_auc", "brier", "ece", "tpr", "fpr", "f1"])
        for k, v in bm["models"].items():
            w.writerow([k, v["roc_auc"], v["pr_auc"], v["brier"], v["ece"], v["tpr"], v["fpr"], v["f1"]])

    with (res_dir / "fairness_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["axis", "group", "test_rows", "gt50k_pct", "roc_auc", "raw_fpr_pct", "mit_fpr_pct", "raw_tpr_pct", "mit_tpr_pct"])
        for ax_name in ("by_sex", "by_age_band", "by_race"):
            for r in fq[ax_name]["groups"]:
                w.writerow([ax_name, r["group"], r["test_rows"], r["gt50k_pct"], r["roc_auc"], r["raw_fpr_pct"], r["mit_fpr_pct"], r["raw_tpr_pct"], r["mit_tpr_pct"]])

    build_studio_html(metrics, serving, root / DOCS_DIR)

    ex_dir = root / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    (ex_dir / "sample_profile.json").write_text(
        json.dumps({"record_id": ex["case_study"]["record_id"], "features": ex["case_study"]["features"]}, indent=2),
        encoding="utf-8",
    )
    return metrics
