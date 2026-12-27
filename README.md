# `census-income-fairness-conformal-platform` v1.0.0

**Educational EU AI Act Annex III proxy-discrimination, Conformal uncertainty & fairness-audit platform** on **UCI ML Repository #2 — Adult Census Income** (*Becker & Kohavi 1996*, CC BY 4.0): **48,842 real 1994 US Census records (`32,561` `adult.data` + `16,281` `adult.test`, `0` synthetic rows)** — exposing how excluding `sex`, `race`, and `age` still fails when family proxies (`marital_status`/`relationship`) sneak in, auditing the `fnlwgt` census sampling-weight trap, repairing real ETL defects (`16,281` trailing dots, `?` missing values, `99999` top-coding, `52` duplicates), calibrating Mondrian 90% conformal HITL gates, measuring real `Private → Government + Self-Employed` shift, and shipping a 15-endpoint Dockerized FastAPI, 8-command CLI, SHA-256 ledger, 16 h Spanish teaching kit, and 7-tab offline GitHub Pages Studio.

**Author:** Alejandro Montejo de Luna · **License:** MIT · **[Interactive offline Studio (ES)](https://alexmontejodeluna.github.io/census-income-fairness-conformal-platform/)** · **[16h teaching guide (ES)](docs/guia_docente_16h.md)**

> **Mandatory Ethical & Educational Disclaimer:**
> - **NOT hiring, HR, or credit advice.** This repository uses historical **1994 US Census** data (`UCI #2`, CC BY 4.0) strictly for **teaching algorithmic fairness, proxy-discrimination detection, and EU AI Act Annex III governance**.
> - **Zero synthetic rows:** Offline CI runs on a deterministic `240`-row verbatim real slice ([`examples/sample_uci2_slice.csv`](examples/sample_uci2_slice.csv)) preserving real trailing dots, `?` values, `99999` caps, and exact duplicates.
> - **Illustrative tariffs only:** Screening unit values (`+€260 TP`, `−€140 FP`, `€18 HITL`) are pedagogical values to illustrate Bayes thresholding (`p* = 0.3500`).

![Proxy-Discrimination Trap & Illustrative Screening P&L](assets/census_proxy_trap_and_pnl.png)

## Key Verified Results (`results/metrics.json`)

| Audit / Benchmark | Verified Result |
| --- | --- |
| **Medallion SQLite ETL** | `48,842` raw rows (`adult.data` + `adult.test`) → **`16,281` trailing-dot labels repaired** · **`52` exact duplicates quarantined** → **`48,790` clean records** (`11,681` `>50K`, `23.94%`) · **`3,620` `?`-missing rows** (`2,799` workclass, `2,809` occ, `857` native_country) · **`244` `capital_gain == 99999`** · **`8/8` SQL assertions `PASS`**. |
| **Clean Non-Proxy Benchmark (`n_te=16,253`)** | `edu_hours_heuristic`: `0.6594` ROC / `0.3962` PR · `clean_22_irls_platt`: `0.8169` / `0.6248` (`0.0096` ECE) · **`clean_22_gbt_platt` (Champion)**: **`0.8256` ROC / `0.6551` PR / `0.1281` Brier / `0.0077` ECE** (raw `0.0143`, PAVA `0.0167`). |
| **`fnlwgt` Sampling-Weight Trap (`23` vars)** | Adding `log1p(fnlwgt)` gave **`−0.0003` ROC** (`0.8253`) and **`+0.0017` ECE** (`0.0094`) — confirms census sampling weights add no real predictive lift. |
| **Proxy-Discrimination Trap (`25` vars)** | Adding `Married-civ-spouse`, `Husband`, `Wife` (**still excluding `sex`, `race`, `age`!**) jumped ROC **`0.8256 → 0.9022` (`+0.0766`)** / PR **`+0.1120`**, while multiplying **`SEX ΔFPR` by `8.29×`** (**`1.65 pp PASS → 13.68 pp FAIL`**), `ΔTPR` **`3.04 → 10.56 pp`**, and `ΔSelection` **`9.84 → 24.14 pp`**. |
| **5-Fold CV (Official Train, `n=32,537`)** | `IRLS`: **`0.8210 ± 0.0072` ROC / `0.6383` PR** vs `GBT`: **`0.8292 ± 0.0068` ROC / `0.6695` PR**. |
| **Split Conformal (`90%`, `α=0.10`)** | **Marginal:** `90.30%` global, `y=0 98.95%`, **`y=1 62.34%`** (`20.38%` HITL) vs **Mondrian:** `90.18%` global, **`y=0 90.02%`**, **`y=1 90.68%`** (`40.15%` HITL, **`0.0%` empty sets**). |
| **Sector Shift (`Private → Gov+SelfEmp`, `19` vars)** | Trained on `22,673` `Private` (`21.88% >50K`) → eval `4,097` `Gov+SelfEmp` (`32.85% >50K`). Local Platt (`n_cal=8,007`) restored mean prediction **`0.2928 → 0.3293`** and cut ECE **`0.0379 → 0.0193` (`−49.1%`)**. |
| **Illustrative Screening P&L (`p*=0.35`)** | `qualify_all`: **`−€738,620`** · `edu_hours_rule`: `€222,720` · `gbt@0.50`: `€301,820` · `irls_bayes`: `€332,220` · `gbt_bayes`: `€338,080` · **`mondrian_hitl`: `+€395,938`** (`82.78%` `>50K` capture, `6,525` HITL reviews). |
| **3-Axis Fairness on Clean `22` (`Equal-FPR`)** | `SEX`: **`1.65 → 1.10 pp PASS`** · `AGE_BAND`: **`7.44 REVIEW_REQUIRED → 1.38 pp PASS`** · `RACE`: **`12.07 FAIL → 5.44 pp REVIEW_REQUIRED`** (honest residual gap reported; `Asian-Pac` TPR dropped `57.89% → 39.85%`). |
| **Explainability & Linear Collinearity Note** | Top global permutation drops: `capital_gain_log` (`0.05135`), `education_num` (`0.03341`), `occ_service_clean` (`0.02234`), `hours_per_week` (`0.01774`), `capital_loss_log` (`0.01521`). On real case `CEN-32569`, IRLS shows classic collinearity between `capital_gain_log` (`+8.8041`) and `has_cap_gain` (`−7.3083`) — a great teaching prompt on why additive explanations require multicollinearity checks. |
| **Traceability Ledger** | SQLite SHA-256 hash chain: **`62` rows · `valid=true`** (updated hash printed by `census-fair-ops verify-saved` & checked in CI). |

![Calibration, Mondrian 90%, Sector Shift & 5-Fold CV](assets/census_conformal_and_sector_shift.png)

![3-Axis Fairness Audit & Explainability](assets/census_fairness_and_explain.png)

## Quickstart

```bash
python -m pip install -e ".[dev]"
census-fair-ops run          # Downloads UCI #2 once, repairs ETL defects, builds SQLite, charts & Studio
census-fair-ops verify-saved # Verifies saved metrics, 8 SQL assertions, SHA-256 ledger, 3 PNGs & docs/index.html
python -m pytest -v --basetemp=.tmp_pytest
```

### API & Docker (`15` FastAPI endpoints)

```bash
docker compose up --build
# /health, /dataset/summary, /dataset/assertions, /models/benchmark, /models/proxy-audit,
# /models/cv-5fold, /models/sector-shift, /conformal/summary, /economics/screening,
# /fairness/sex, /fairness/age-band, /fairness/race, /explain/global, /ledger/verify, POST /predict/profile
```

## Documentation (Español)

- [Guía docente 16 h (`docs/guia_docente_16h.md`)](docs/guia_docente_16h.md)
- [Arquitectura (`docs/arquitectura_annex3_proxy.md`)](docs/arquitectura_annex3_proxy.md)
- [Rúbrica 100 pts (`docs/rubrica_equidad_ia.md`)](docs/rubrica_equidad_ia.md)
- [Dossier Anexo III automático (`results/census_eu_ai_act_annex3_dossier.md`)](results/census_eu_ai_act_annex3_dossier.md)
- [Studio interactivo offline (`docs/index.html`)](docs/index.html)

## Citation

> B. Becker and R. Kohavi (1996). *Adult.* UCI Machine Learning Repository #2 (`CC BY 4.0`). https://doi.org/10.24432/C5XW20
