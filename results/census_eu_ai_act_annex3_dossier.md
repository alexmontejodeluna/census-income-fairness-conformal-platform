# Dossier Educativo EU AI Act Anexo III — Discriminación por Proxy (UCI #2 Adult Census)

- **Plataforma:** `census-income-fairness-conformal-platform` v1.0.0
- **Autor:** Alejandro Montejo de Luna
- **Fuente real (0 filas sintéticas):** UCI ML Repository #2 — Adult Census Income (Becker & Kohavi 1996, CC BY 4.0). Historical 1994 US Census; educational fairness & proxy-audit demo only (NOT hiring, HR, or credit advice).
- **Advertencia ética:** Plataforma exclusivamente educativa. **NO** constituye asesoramiento de contratación, RRHH ni crédito. Tarifas 100 % ilustrativas.
- **Ledger SHA-256:** `62` eventos encadenados · `valid=True` · cabeza `541bd0018d05ae59f1fad892a75497519ce44f3fd4d8ca38819debf9237d3838`

## 1. Auditoría ETL y Defectos Reales (Medallion SQLite)
- Registros brutos (`adult.data` + `adult.test`): **`48842`** (`0` filas sintéticas)
- Etiquetas con punto final reparadas (`<=50K.` / `>50K.`): **`16281`**
- Duplicados exactos en cuarentena: **`52`** → registros únicos en `silver_clean_census`: **`48790`**
- Valores faltantes `?`: **`3620`** filas (`workclass`: `2799`, `occupation`: `2809`, `native_country`: `857`)
- Truncamiento `capital_gain == 99999`: **`244`** registros.

| Aserción SQL | Valor | Estado |
| --- | ---: | --- |
| `bronze_rows_ingested` | `48842` | `PASS` |
| `trailing_dot_labels_repaired` | `16281` | `PASS` |
| `exact_duplicates_quarantined` | `52` | `PASS` |
| `silver_unique_records_clean` | `48790` | `PASS` |
| `zero_protected_or_proxy_in_clean_X` | `0` | `PASS` |
| `three_disjoint_splits` | `3` | `PASS` |
| `missing_qmark_audited` | `3620` | `PASS` |
| `zero_null_target_or_hours` | `0` | `PASS` |

## 2. Trampa de Discriminación por Proxy y Trampa `fnlwgt`
- **Modelo limpio (`22` variables, sin demografía ni proxies):** `clean_22_gbt_platt` **`0.8256` ROC / `0.6551` PR / `0.0077` ECE**.
- **Trampa `fnlwgt` (`+log1p(fnlwgt)`, peso muestral del censo):** `ΔROC = -0.0003` · `ΔECE = +0.0017` (no aporta capacidad discriminativa real).
- **Trampa proxy (`+proxy_married_civ`, `proxy_rel_husband`, `proxy_rel_wife` — aún sin `sex`/`race`/`age`):**
  - ROC sube **`0.8256 → 0.9022`** (`+0.0766`), PR **`+0.1120`**.
  - **Costo en equidad de género (`p* = 0.35`):** `SEX ΔFPR` se multiplica **`8.29×`** (**`1.65 pp PASS` → `13.68 pp FAIL`**) y `ΔSelección` pasa de **`9.84 pp → 24.14 pp`**.

## 3. CV 5-Fold y Conformal Mondrian (90 %, α = 0,10)
- **CV 5-fold oficial (`n=32537`):** `IRLS` **`0.821 ± 0.0072`** vs `GBT` **`0.8292 ± 0.0068`**.
- **Marginal 90 %:** cobertura `y=0`: `0.9895` · **`y=1`: `0.6234`** · HITL `20.38` %.
- **Mondrian 90 %:** cobertura `y=0`: `0.9002` · **`y=1`: `0.9068`** · HITL `40.15` % · vacíos `0.0` %.

## 4. Shift Real de Sector (`Private → Government + Self-Employed`, 19 vars)
- Origen `Private` (21.88 % `>50K`) → Destino `Gov+SelfEmp` (32.85 % `>50K`, `n_cal=8007`, `n_test=4097`).
- Media predicha: `0.2928` → Platt local **`0.3293`** · ECE: `0.0379` → **`0.0193`** (**`−49.1` %**).

## 5. Economía Ilustrativa de Cribado (`p* = 0.35`)
Tarifas 100 % pedagógicas e ilustrativas (NO es asesoramiento RRHH, selección ni crédito): +€260 TP, −€140 FP (Bayes p*=0.3500), revisión humana HITL €18 (80% TP retenidos, 80% FP frenados).

| Política | Cualificados % | Captura `>50K` % | Falsos Pos. | HITL | Beneficio Neto (€) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qualify_all` | 100.0% | 100.0% | 12411.0 | 0 | €-738,620.00 |
| `edu_hours_rule` | 20.5% | 44.85% | 1609.0 | 0 | €222,720.00 |
| `gbt_thr_050` | 11.86% | 37.19% | 498.0 | 0 | €301,820.00 |
| `irls_bayes` | 23.18% | 55.93% | 1618.0 | 0 | €332,220.00 |
| `gbt_bayes` | 21.34% | 53.59% | 1409.0 | 0 | €338,080.00 |
| `mondrian_hitl` | 33.35% | 82.78% | 2239.4 | 6525 | €395,938.00 |

## 6. Equidad 3 Ejes sobre el Modelo Limpio (`22` variables)
| Eje | ΔFPR Global | ΔFPR Equal-FPR |
| --- | --- | --- |
| `by_sex` | 1.65 pp (`PASS`) | 1.1 pp (`PASS`) |
| `by_age_band` | 7.44 pp (`REVIEW_REQUIRED`) | 1.38 pp (`PASS`) |
| `by_race` | 12.07 pp (`FAIL`) | 5.44 pp (`REVIEW_REQUIRED`) |

## 7. Caso Real Explicado (`CEN-32569`)
- Sexo (no en `X`): `Male` · Edad (no en `X`): `60+` · `champ_prob`: `0.4524` · `irls_prob`: `0.6717`.
