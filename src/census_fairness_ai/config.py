"""Configuration constants for census-income-fairness-conformal-platform."""

from __future__ import annotations

PLATFORM_NAME = "census-income-fairness-conformal-platform"
VERSION = "1.0.0"
AUTHOR = "Alejandro Montejo de Luna"
SEED = 2026

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
RAW_CSV_REL = "data/raw/uci2_adult_census.csv"
SLICE_CSV_REL = "examples/sample_uci2_slice.csv"

SEX_GROUPS = ("Female", "Male")
RACE_GROUPS = ("White", "Black", "Asian-Pac", "Other")
AGE_BANDS = ("<30", "30-44", "45-59", "60+")

# 22 strictly non-demographic, non-proxy work/education/capital features
CLEAN_FEATURE_NAMES = [
    "education_num",
    "hours_per_week",
    "capital_gain_log",
    "capital_loss_log",
    "has_cap_gain",
    "has_cap_loss",
    "cap_gain_capped_99999",
    "workclass_missing",
    "occ_missing",
    "work_private",
    "work_gov",
    "work_self_emp",
    "occ_exec_mgr",
    "occ_prof_spec",
    "occ_sales_tech",
    "occ_craft_trans",
    "occ_service_clean",
    "occ_admin_clerical",
    "edu_bachelors_plus",
    "edu_grad_prof",
    "overtime_gt40",
    "part_time_lt35",
]

PROXY_EXTRA_NAMES = ["proxy_married_civ", "proxy_rel_husband", "proxy_rel_wife"]
FNLWGT_EXTRA_NAME = "fnlwgt_log"
SHIFT_DROP_INDICES = (9, 10, 11)  # work_private, work_gov, work_self_emp -> 19 sector-free features

# Illustrative pedagogical screening tariffs (NOT real HR/hiring/credit values)
QUALIFY_MARGIN_EUR = 260.0       # TP: true >50K prospect qualified
FALSE_QUALIFY_COST_EUR = 140.0   # FP: <=50K prospect misqualified
HITL_REVIEW_EUR = 18.0           # Human analyst review (80% TP kept, 80% FP blocked)
BAYES_THRESHOLD = FALSE_QUALIFY_COST_EUR / (QUALIFY_MARGIN_EUR + FALSE_QUALIFY_COST_EUR)  # 0.3500
CONFORMAL_ALPHA = 0.10           # 90% split conformal target

RESULTS_DIR = "results"
ASSETS_DIR = "assets"
DOCS_DIR = "docs"
WAREHOUSE_FILENAME = "census_warehouse.sqlite"
LEDGER_FILENAME = "audit_ledger.sqlite"
METRICS_FILENAME = "metrics.json"
SERVING_MODEL_FILENAME = "serving_model.json"
DOSSIER_FILENAME = "census_eu_ai_act_annex3_dossier.md"
