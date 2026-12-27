"""Real-data ETL for UCI #2 Adult Census Income (48,842 real rows, CC BY 4.0).

Zero synthetic rows! Downloads adult.zip once, skips spurious line 1 of adult.test,
preserves raw trailing-dot labels so the Medallion warehouse explicitly audits and
repairs all 16,281 defects, quarantines exact duplicates, and exports a 240-row real
offline slice for CI tests. Educational only — NOT hiring, HR, or credit advice.
"""

from __future__ import annotations

import csv
import io
import sqlite3
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from census_fairness_ai.config import (
    AGE_BANDS,
    CLEAN_FEATURE_NAMES,
    RACE_GROUPS,
    RAW_CSV_REL,
    SEED,
    SEX_GROUPS,
    SHIFT_DROP_INDICES,
    UCI_ZIP_URL,
)

RAW_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income_raw",
]


def _age_band(age: int) -> str:
    if age < 30:
        return "<30"
    if age < 45:
        return "30-44"
    if age < 60:
        return "45-59"
    return "60+"


def _race_group(race: str) -> str:
    if race == "White":
        return "White"
    if race == "Black":
        return "Black"
    if race == "Asian-Pac-Islander":
        return "Asian-Pac"
    return "Other"


def _sector_group(wc: str) -> str:
    if wc == "Private":
        return "Private"
    if wc in ("Federal-gov", "Local-gov", "State-gov"):
        return "Government"
    if wc in ("Self-emp-not-inc", "Self-emp-inc"):
        return "Self-Employed"
    return "Other_Missing"


def _row_to_clean_features(r: dict[str, str]) -> list[float]:
    wc = r["workclass"]
    edu_n = float(r["education_num"])
    occ = r["occupation"]
    cg = float(r["capital_gain"])
    cl = float(r["capital_loss"])
    hrs = float(r["hours_per_week"])
    return [
        edu_n, hrs, float(np.log1p(cg)), float(np.log1p(cl)),
        1.0 if cg > 0.0 else 0.0,
        1.0 if cl > 0.0 else 0.0,
        1.0 if cg >= 99999.0 else 0.0,
        1.0 if wc == "?" else 0.0,
        1.0 if occ == "?" else 0.0,
        1.0 if wc == "Private" else 0.0,
        1.0 if wc in ("Federal-gov", "Local-gov", "State-gov") else 0.0,
        1.0 if wc in ("Self-emp-not-inc", "Self-emp-inc") else 0.0,
        1.0 if occ == "Exec-managerial" else 0.0,
        1.0 if occ == "Prof-specialty" else 0.0,
        1.0 if occ in ("Sales", "Tech-support", "Protective-serv") else 0.0,
        1.0 if occ in ("Craft-repair", "Transport-moving", "Machine-op-inspct") else 0.0,
        1.0 if occ in ("Other-service", "Handlers-cleaners", "Farming-fishing", "Priv-house-serv") else 0.0,
        1.0 if occ == "Adm-clerical" else 0.0,
        1.0 if edu_n >= 13.0 else 0.0,
        1.0 if edu_n >= 14.0 else 0.0,
        1.0 if hrs > 40.0 else 0.0,
        1.0 if hrs < 35.0 else 0.0,
    ]


def ensure_raw_csv(root: Path, url: str = UCI_ZIP_URL) -> Path:
    dest = root / RAW_CSV_REL
    if dest.exists() and dest.stat().st_size > 2_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=45).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        headers = ["record_id", "official_split"] + RAW_COLS
        idx = 1
        with dest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for split_name, fname, skip_first in (("train", "adult.data", False), ("test", "adult.test", True)):
                lines = zf.read(fname).decode("utf-8").splitlines()
                if skip_first:
                    lines = lines[1:]
                for ln in lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) != 15:
                        continue
                    # Preserve income_raw WITH trailing dots on adult.test for explicit ETL repair audit!
                    w.writerow([f"CEN-{idx:05d}", split_name] + parts)
                    idx += 1
    return dest


def export_offline_slice(raw_csv: Path, slice_csv: Path, n_rows: int = 240, seed: int = SEED) -> Path:
    """Export 240 verbatim real rows (160 train + 80 test with trailing dots, dupes, ? and 99999)."""
    slice_csv.parent.mkdir(parents=True, exist_ok=True)
    with raw_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        headers = list(rows[0].keys())

    # Identify exact duplicates across all 15 raw attributes (ignoring trailing dot)
    sig_groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        sig = tuple([r[c] for c in RAW_COLS[:-1]] + [r["income_raw"].rstrip(".")])
        sig_groups[sig].append(i)

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    chosen: set[int] = set()

    # 1. Include 5 genuine exact-duplicate pairs (10 rows)
    dupe_sigs = [s for s, idxs in sig_groups.items() if len(idxs) >= 2]
    for k in rng.permutation(len(dupe_sigs))[:5]:
        for idx in sig_groups[dupe_sigs[int(k)]][:2]:
            if idx not in chosen:
                selected.append(idx); chosen.add(idx)

    # 2. Ensure >= 3 capital_gain == 99999 rows and >= 10 '?' missing rows
    cap_idx = [i for i, r in enumerate(rows) if int(r["capital_gain"]) >= 99999 and i not in chosen]
    for idx in rng.choice(cap_idx, size=min(3, len(cap_idx)), replace=False):
        selected.append(int(idx)); chosen.add(int(idx))

    q_idx = [i for i, r in enumerate(rows) if ("?" in (r["workclass"], r["occupation"], r["native_country"])) and i not in chosen]
    for idx in rng.choice(q_idx, size=min(10, len(q_idx)), replace=False):
        selected.append(int(idx)); chosen.add(int(idx))

    # 3. Guarantee coverage of all sex, race, and age bands
    seen_s, seen_r, seen_a = set(), set(), set()
    for i in selected:
        r = rows[i]
        seen_s.add(r["sex"]); seen_r.add(_race_group(r["race"])); seen_a.add(_age_band(int(r["age"])))
    for i, r in enumerate(rows):
        if i in chosen:
            continue
        sg, rg, ag = r["sex"], _race_group(r["race"]), _age_band(int(r["age"]))
        if sg not in seen_s or rg not in seen_r or ag not in seen_a:
            selected.append(i); chosen.add(i)
            seen_s.add(sg); seen_r.add(rg); seen_a.add(ag)

    # 4. Fill remaining targeting 160 train + 80 test total
    tr_cur = sum(1 for i in selected if rows[i]["official_split"] == "train")
    te_cur = sum(1 for i in selected if rows[i]["official_split"] == "test")
    tr_pool = [i for i, r in enumerate(rows) if r["official_split"] == "train" and i not in chosen]
    te_pool = [i for i, r in enumerate(rows) if r["official_split"] == "test" and i not in chosen]
    need_tr = max(0, 160 - tr_cur)
    need_te = max(0, n_rows - len(selected) - need_tr)
    if te_cur + need_te < 60:
        need_te = 60 - te_cur
        need_tr = max(0, n_rows - len(selected) - need_te)
    for idx in rng.choice(tr_pool, size=min(need_tr, len(tr_pool)), replace=False):
        selected.append(int(idx)); chosen.add(int(idx))
    for idx in rng.choice(te_pool, size=min(need_te, len(te_pool)), replace=False):
        selected.append(int(idx)); chosen.add(int(idx))

    selected = sorted(selected[:n_rows])
    with slice_csv.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=headers)
        w.writeheader()
        for i in selected:
            w.writerow(rows[i])
    return slice_csv


def build_warehouse(csv_path: Path, warehouse_path: Path, seed: int = SEED) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))

    n_raw = len(raw_rows)
    trailing_dots = 0
    q_work = q_occ = q_nat = q_any = cap99999 = 0
    seen_exact: set[tuple[str, ...]] = set()

    bronze_rows: list[tuple[Any, ...]] = []
    etl_rows: list[tuple[Any, ...]] = []
    dupe_rows: list[tuple[Any, ...]] = []
    silver_rows: list[tuple[Any, ...]] = []

    rec_ids: list[str] = []
    off_splits: list[str] = []
    X_clean_l: list[list[float]] = []
    X_proxy_l: list[list[float]] = []
    X_fnl_l: list[list[float]] = []
    y_l: list[int] = []
    sex_l: list[str] = []
    race_l: list[str] = []
    age_l: list[str] = []
    sector_l: list[str] = []

    for r in raw_rows:
        rid = r["record_id"]
        osp = r["official_split"]
        inc_raw = r["income_raw"]
        has_dot = inc_raw.endswith(".")
        inc_clean = inc_raw.rstrip(".")
        if has_dot:
            trailing_dots += 1
            etl_rows.append((rid, "TRAILING_DOT_LABEL", inc_raw))

        wc, occ, nat = r["workclass"], r["occupation"], r["native_country"]
        miss_flags = []
        if wc == "?":
            q_work += 1; miss_flags.append("workclass")
        if occ == "?":
            q_occ += 1; miss_flags.append("occupation")
        if nat == "?":
            q_nat += 1; miss_flags.append("native_country")
        if miss_flags or ("?" in r.values()):
            q_any += 1
            etl_rows.append((rid, "QUESTION_MARK_MISSING", ",".join(miss_flags) if miss_flags else "other"))

        cg = int(r["capital_gain"])
        if cg >= 99999:
            cap99999 += 1
            etl_rows.append((rid, "CAPITAL_GAIN_TOPCODED_99999", str(cg)))

        bronze_rows.append((rid, osp, wc, occ, nat, int(r["hours_per_week"]), inc_raw))

        exact_sig = tuple([r[c] for c in RAW_COLS[:-1]] + [inc_clean])
        if exact_sig in seen_exact:
            dupe_rows.append((rid, osp, inc_clean, "EXACT_DUPLICATE_RECORD"))
            continue
        seen_exact.add(exact_sig)

        tgt = 1 if inc_clean == ">50K" else 0
        age_i = int(r["age"])
        sx = r["sex"]
        rc = _race_group(r["race"])
        ab = _age_band(age_i)
        sec = _sector_group(wc)
        base = _row_to_clean_features(r)
        mar, rel = r["marital_status"], r["relationship"]
        fnl = float(r["fnlwgt"])

        rec_ids.append(rid)
        off_splits.append(osp)
        X_clean_l.append(base)
        X_proxy_l.append(base + [
            1.0 if mar == "Married-civ-spouse" else 0.0,
            1.0 if rel == "Husband" else 0.0,
            1.0 if rel == "Wife" else 0.0,
        ])
        X_fnl_l.append(base + [float(np.log1p(fnl))])
        y_l.append(tgt)
        sex_l.append(sx)
        race_l.append(rc)
        age_l.append(ab)
        sector_l.append(sec)

        silver_rows.append((
            rid, osp, sec, sx, rc, ab, int(r["education_num"]), int(r["hours_per_week"]),
            cg, int(r["capital_loss"]), int(wc == "?" or occ == "?"), tgt,
        ))

    X_clean = np.asarray(X_clean_l, dtype=np.float64)
    X_proxy = np.asarray(X_proxy_l, dtype=np.float64)
    X_fnlwgt = np.asarray(X_fnl_l, dtype=np.float64)
    keep_shift = [j for j in range(X_clean.shape[1]) if j not in SHIFT_DROP_INDICES]
    X_shift = X_clean[:, keep_shift].copy()
    y = np.asarray(y_l, dtype=np.int32)
    off_arr = np.asarray(off_splits, dtype=object)
    sex_arr = np.asarray(sex_l, dtype=object)
    race_arr = np.asarray(race_l, dtype=object)
    age_arr = np.asarray(age_l, dtype=object)
    sec_arr = np.asarray(sector_l, dtype=object)

    # Preserve official adult.test as holdout 'test'; split official adult.data 75/25 -> train/cal
    rng = np.random.default_rng(seed)
    splits = np.where(off_arr == "test", "test", "train")
    for cls in (0, 1):
        idx = np.where((off_arr == "train") & (y == cls))[0]
        rng.shuffle(idx)
        n_cal = max(1, int(0.25 * len(idx)))
        splits[idx[:n_cal]] = "cal"

    if warehouse_path.exists():
        warehouse_path.unlink()
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(warehouse_path))
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE bronze_raw_census (
            record_id TEXT PRIMARY KEY,
            official_split TEXT,
            workclass TEXT,
            occupation TEXT,
            native_country TEXT,
            hours_per_week INTEGER,
            income_raw TEXT
        );
        CREATE TABLE bronze_etl_audit (
            record_id TEXT,
            issue_type TEXT,
            raw_value TEXT
        );
        CREATE TABLE bronze_duplicate_quarantine (
            record_id TEXT PRIMARY KEY,
            official_split TEXT,
            income_clean TEXT,
            reason TEXT
        );
        CREATE TABLE silver_clean_census (
            record_id TEXT PRIMARY KEY,
            official_split TEXT,
            sector_group TEXT,
            sex_group TEXT,
            race_group TEXT,
            age_band TEXT,
            education_num INTEGER,
            hours_per_week INTEGER,
            capital_gain INTEGER,
            capital_loss INTEGER,
            missing_work_flag INTEGER,
            income_gt50k INTEGER
        );
        CREATE TABLE gold_splits (
            record_id TEXT PRIMARY KEY,
            split TEXT,
            income_gt50k INTEGER
        );
        """
    )
    cur.executemany("INSERT INTO bronze_raw_census VALUES (?,?,?,?,?,?,?)", bronze_rows)
    cur.executemany("INSERT INTO bronze_etl_audit VALUES (?,?,?)", etl_rows)
    cur.executemany("INSERT INTO bronze_duplicate_quarantine VALUES (?,?,?,?)", dupe_rows)
    cur.executemany("INSERT INTO silver_clean_census VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", silver_rows)
    cur.executemany("INSERT INTO gold_splits VALUES (?,?,?)", [(rec_ids[i], str(splits[i]), int(y[i])) for i in range(len(y))])
    con.commit()

    bronze_n = cur.execute("SELECT COUNT(*) FROM bronze_raw_census").fetchone()[0]
    quar_n = cur.execute("SELECT COUNT(*) FROM bronze_duplicate_quarantine").fetchone()[0]
    sil_n = cur.execute("SELECT COUNT(*) FROM silver_clean_census").fetchone()[0]
    sp_n = cur.execute("SELECT COUNT(DISTINCT split) FROM gold_splits").fetchone()[0]
    null_n = cur.execute("SELECT COUNT(*) FROM silver_clean_census WHERE income_gt50k IS NULL OR hours_per_week IS NULL OR hours_per_week <= 0").fetchone()[0]
    con.close()

    forbidden = {"sex", "race", "age", "native_country", "fnlwgt", "relationship", "marital_status"}
    clean_bad = sum(1 for n in CLEAN_FEATURE_NAMES if n.lower() in forbidden or "proxy" in n.lower())
    is_full = n_raw > 1000
    assertions = [
        {"name": "bronze_rows_ingested", "value": int(bronze_n), "passed": (bronze_n == 48842 if is_full else bronze_n >= 200)},
        {"name": "trailing_dot_labels_repaired", "value": int(trailing_dots), "passed": (trailing_dots == 16281 if is_full else trailing_dots >= 20)},
        {"name": "exact_duplicates_quarantined", "value": int(quar_n), "passed": (quar_n == 52 if is_full else quar_n >= 1)},
        {"name": "silver_unique_records_clean", "value": int(sil_n), "passed": (sil_n == 48790 if is_full else sil_n >= 180)},
        {"name": "zero_protected_or_proxy_in_clean_X", "value": int(clean_bad), "passed": clean_bad == 0},
        {"name": "three_disjoint_splits", "value": int(sp_n), "passed": sp_n == 3},
        {"name": "missing_qmark_audited", "value": int(q_any), "passed": (q_any > 3000 if is_full else q_any >= 1)},
        {"name": "zero_null_target_or_hours", "value": int(null_n), "passed": null_n == 0},
    ]

    return {
        "X_clean": X_clean,
        "X_proxy": X_proxy,
        "X_fnlwgt": X_fnlwgt,
        "X_shift": X_shift,
        "y": y,
        "official_splits": off_arr,
        "splits": splits,
        "sex": sex_arr,
        "race": race_arr,
        "age_bands": age_arr,
        "sectors": sec_arr,
        "record_ids": rec_ids,
        "sql_assertions": assertions,
        "summary": {
            "source": "UCI ML Repository #2 — Adult Census Income (Becker & Kohavi 1996, CC BY 4.0). Historical 1994 US Census; educational fairness & proxy-audit demo only (NOT hiring, HR, or credit advice).",
            "synthetic_rows": 0,
            "total_raw_rows": int(n_raw),
            "unique_records": int(len(y)),
            "exact_duplicates_quarantined": int(quar_n),
            "trailing_dots_repaired": int(trailing_dots),
            "missing_qmark_any_rows": int(q_any),
            "missing_qmark_workclass": int(q_work),
            "missing_qmark_occupation": int(q_occ),
            "missing_qmark_native_country": int(q_nat),
            "capital_gain_topcoded_99999": int(cap99999),
            "gt50k_count": int(np.sum(y)),
            "gt50k_pct": round(float(np.mean(y) * 100.0), 2),
            "protected_excluded": ["sex", "race", "age", "native_country", "fnlwgt", "marital_status", "relationship"],
            "sex_groups": list(SEX_GROUPS),
            "race_groups": list(RACE_GROUPS),
            "age_bands": list(AGE_BANDS),
            "splits": {
                sp: {"rows": int(np.sum(splits == sp)), "gt50k": int(np.sum(y[splits == sp])), "gt50k_pct": round(float(np.mean(y[splits == sp]) * 100.0), 2)}
                for sp in ("train", "cal", "test")
            },
            "sectors": {
                sv: {"rows": int(np.sum(sec_arr == sv)), "gt50k_pct": round(float(np.mean(y[sec_arr == sv]) * 100.0), 2)}
                for sv in ("Private", "Government", "Self-Employed", "Other_Missing")
                if np.any(sec_arr == sv)
            },
        },
    }
