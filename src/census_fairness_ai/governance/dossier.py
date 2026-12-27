"""Automated EU AI Act Annex III proxy-discrimination & fairness dossier (Spanish)."""

from __future__ import annotations

from typing import Any


def render_dossier(metrics: dict[str, Any]) -> str:
    ds = metrics["dataset"]
    bm = metrics["benchmark"]
    pa = bm["proxy_audit"]
    cv = bm["cv_5fold"]
    cf = bm["conformal"]
    sh = bm["sector_shift"]
    ec = metrics["economics"]
    eq = metrics["fairness"]
    ex = metrics["explainability"]
    led = metrics["ledger"]
    ch = bm["models"][bm["champion_model"]]

    assert_rows = "\n".join(
        f"| `{a['name']}` | `{a['value']}` | `{'PASS' if a['passed'] else 'FAIL'}` |"
        for a in metrics["sql_assertions"]
    )
    econ_rows = "\n".join(
        f"| `{v['policy']}` | {v['qualified_pct']}% | {v['gt50k_capture_pct']}% | {v['false_positives']} | {v['hitl_reviewed']} | €{v['net_profit_eur']:,.2f} |"
        for v in ec["policies"].values()
    )
    eq_rows = "\n".join(
        f"| `{ax}` | {eq[ax]['raw_delta_fpr_pp']} pp (`{eq[ax]['raw_verdict']}`) | {eq[ax]['mit_delta_fpr_pp']} pp (`{eq[ax]['mit_verdict']}`) |"
        for ax in ("by_sex", "by_age_band", "by_race")
    )

    return f"""# Dossier Educativo EU AI Act Anexo III — Discriminación por Proxy (UCI #2 Adult Census)

- **Plataforma:** `{metrics['platform']}` v{metrics['version']}
- **Autor:** {metrics['author']}
- **Fuente real (0 filas sintéticas):** {ds['source']}
- **Advertencia ética:** Plataforma exclusivamente educativa. **NO** constituye asesoramiento de contratación, RRHH ni crédito. Tarifas 100 % ilustrativas.
- **Ledger SHA-256:** `{led['rows']}` eventos encadenados · `valid={led['valid']}` · cabeza `{led['head_hash']}`

## 1. Auditoría ETL y Defectos Reales (Medallion SQLite)
- Registros brutos (`adult.data` + `adult.test`): **`{ds['total_raw_rows']}`** (`0` filas sintéticas)
- Etiquetas con punto final reparadas (`<=50K.` / `>50K.`): **`{ds['trailing_dots_repaired']}`**
- Duplicados exactos en cuarentena: **`{ds['exact_duplicates_quarantined']}`** → registros únicos en `silver_clean_census`: **`{ds['unique_records']}`**
- Valores faltantes `?`: **`{ds['missing_qmark_any_rows']}`** filas (`workclass`: `{ds['missing_qmark_workclass']}`, `occupation`: `{ds['missing_qmark_occupation']}`, `native_country`: `{ds['missing_qmark_native_country']}`)
- Truncamiento `capital_gain == 99999`: **`{ds['capital_gain_topcoded_99999']}`** registros.

| Aserción SQL | Valor | Estado |
| --- | ---: | --- |
{assert_rows}

## 2. Trampa de Discriminación por Proxy y Trampa `fnlwgt`
- **Modelo limpio (`22` variables, sin demografía ni proxies):** `{bm['champion_model']}` **`{ch['roc_auc']}` ROC / `{ch['pr_auc']}` PR / `{ch['ece']}` ECE**.
- **Trampa `fnlwgt` (`+log1p(fnlwgt)`, peso muestral del censo):** `ΔROC = {pa['fnlwgt_roc_delta']:+.4f}` · `ΔECE = {pa['fnlwgt_ece_delta']:+.4f}` (no aporta capacidad discriminativa real).
- **Trampa proxy (`+proxy_married_civ`, `proxy_rel_husband`, `proxy_rel_wife` — aún sin `sex`/`race`/`age`):**
  - ROC sube **`{pa['clean_roc_auc']} → {pa['proxy_roc_auc']}`** (`{pa['roc_gain_from_proxy']:+.4f}`), PR **`{pa['pr_gain_from_proxy']:+.4f}`**.
  - **Costo en equidad de género (`p* = {eq['bayes_threshold']}`):** `SEX ΔFPR` se multiplica **`{pa['dfpr_multiplier']}×`** (**`{pa['clean_sex_disparity']['delta_fpr_pp']} pp {pa['clean_sex_disparity']['verdict']}` → `{pa['proxy_sex_disparity']['delta_fpr_pp']} pp {pa['proxy_sex_disparity']['verdict']}`**) y `ΔSelección` pasa de **`{pa['clean_sex_disparity']['delta_selection_pp']} pp → {pa['proxy_sex_disparity']['delta_selection_pp']} pp`**.

## 3. CV 5-Fold y Conformal Mondrian (90 %, α = 0,10)
- **CV 5-fold oficial (`n={cv['rows_used']}`):** `IRLS` **`{cv['irls_roc_mean']} ± {cv['irls_roc_std']}`** vs `GBT` **`{cv['gbt_roc_mean']} ± {cv['gbt_roc_std']}`**.
- **Marginal 90 %:** cobertura `y=0`: `{cf['marginal']['coverage_y0']}` · **`y=1`: `{cf['marginal']['coverage_y1']}`** · HITL `{cf['marginal']['abstain_hitl_pct']}` %.
- **Mondrian 90 %:** cobertura `y=0`: `{cf['mondrian']['coverage_y0']}` · **`y=1`: `{cf['mondrian']['coverage_y1']}`** · HITL `{cf['mondrian']['abstain_hitl_pct']}` % · vacíos `{cf['mondrian']['empty_set_pct']}` %.

## 4. Shift Real de Sector (`Private → Government + Self-Employed`, 19 vars)
- Origen `Private` ({sh['private_gt50k_pct']} % `>50K`) → Destino `Gov+SelfEmp` ({sh['target_gt50k_pct']} % `>50K`, `n_cal={sh['target_cal_rows']}`, `n_test={sh['target_test_rows']}`).
- Media predicha: `{sh['raw_mean_pred']}` → Platt local **`{sh['platt_local_mean_pred']}`** · ECE: `{sh['target_raw']['ece']}` → **`{sh['target_platt_local']['ece']}`** (**`−{sh['ece_reduction_pct']}` %**).

## 5. Economía Ilustrativa de Cribado (`p* = {eq['bayes_threshold']}`)
{ec['disclaimer']}

| Política | Cualificados % | Captura `>50K` % | Falsos Pos. | HITL | Beneficio Neto (€) |
| --- | ---: | ---: | ---: | ---: | ---: |
{econ_rows}

## 6. Equidad 3 Ejes sobre el Modelo Limpio (`22` variables)
| Eje | ΔFPR Global | ΔFPR Equal-FPR |
| --- | --- | --- |
{eq_rows}

## 7. Caso Real Explicado (`{ex['case_study']['record_id']}`)
- Sexo (no en `X`): `{ex['case_study']['sex_group']}` · Edad (no en `X`): `{ex['case_study']['age_band']}` · `champ_prob`: `{ex['case_study']['champ_prob']}` · `irls_prob`: `{ex['case_study']['irls_prob']}`.
"""
