"""Generate self-contained 7-tab offline Spanish EU AI Act Proxy-Audit Studio (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from census_fairness_ai.config import BAYES_THRESHOLD


def build_studio_html(metrics: dict[str, Any], serving: dict[str, Any], docs_dir: Path) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"m": metrics, "s": serving}, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adult Census Proxy-Audit &amp; EU AI Act Studio — Alejandro Montejo de Luna</title>
<style>
  :root {{ --bg:#0b1220; --card:#111c33; --border:#243456; --txt:#e2e8f0; --muted:#94a3b8; --blue:#38bdf8; --teal:#2dd4bf; --amber:#fbbf24; --red:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,sans-serif; background:var(--bg); color:var(--txt); line-height:1.5; }}
  header {{ padding:22px 28px; border-bottom:1px solid var(--border); background:linear-gradient(120deg,#0f172a,#1e293b); }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  nav {{ display:flex; flex-wrap:wrap; gap:8px; padding:12px 28px; border-bottom:1px solid var(--border); background:#0f172a; }}
  nav button {{ background:#162440; color:var(--txt); border:1px solid var(--border); padding:8px 13px; border-radius:8px; cursor:pointer; font-weight:600; font-size:13px; }}
  nav button.active {{ background:#0284c7; border-color:#38bdf8; color:#fff; }}
  main {{ max-width:1180px; margin:20px auto; padding:0 20px 40px; }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:14px; }}
  .kpi {{ font-size:25px; font-weight:800; color:var(--teal); margin-top:4px; }}
  .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
  th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--blue); font-size:12px; text-transform:uppercase; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#064e3b; color:#6ee7b7; }} .fail {{ background:#7f1d1d; color:#fca5a5; }} .warn {{ background:#78350f; color:#fde68a; }}
  input[type=range] {{ width:100%; }}
  footer {{ text-align:center; color:var(--muted); font-size:12px; padding:18px; border-top:1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>census-income-fairness-conformal-platform <span style="font-size:13px;color:var(--teal)">v1.0.0</span></h1>
  <p>UCI #2 Adult Census (48.842 filas reales, <strong>0 sintéticas</strong>) · Auditoría educativa de discriminación por proxy · <strong>NO es asesoramiento RRHH ni crédito</strong> — <strong>Alejandro Montejo de Luna</strong></p>
</header>
<nav id="tabs">
  <button class="active" data-t="overview">1. Resumen &amp; ETL</button>
  <button data-t="proxy">2. Trampa Proxy &amp; fnlwgt</button>
  <button data-t="shift">3. Conformal &amp; Shift</button>
  <button data-t="econ">4. Economía Ilustrativa</button>
  <button data-t="fair">5. Equidad 3 Ejes</button>
  <button data-t="explain">6. Explicabilidad</button>
  <button data-t="scorer">7. Simulador Perfil</button>
</nav>
<main>
  <section id="overview" class="panel active"></section>
  <section id="proxy" class="panel"></section>
  <section id="shift" class="panel"></section>
  <section id="econ" class="panel"></section>
  <section id="fair" class="panel"></section>
  <section id="explain" class="panel"></section>
  <section id="scorer" class="panel"></section>
</main>
<footer>© 2026 Alejandro Montejo de Luna · Datos históricos UCI #2 (CC BY 4.0, 1994) · Solo docencia e ingeniería de equidad IA</footer>
<script>
const D = {payload};
const m = D.m, s = D.s;
const ds = m.dataset, bm = m.benchmark, pa = bm.proxy_audit, ec = m.economics, fq = m.fairness, ex = m.explainability;

document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => {{
  document.querySelectorAll('#tabs button,.panel').forEach(e => e.classList.remove('active'));
  b.classList.add('active'); document.getElementById(b.dataset.t).classList.add('active');
}});

const ch = bm.models[bm.champion_model];
document.getElementById('overview').innerHTML = `
  <div class="grid">
    <div class="card"><div class="label">Registros reales (0 sintéticas)</div><div class="kpi">${{ds.total_raw_rows.toLocaleString()}}</div><div style="color:var(--muted);font-size:12px">${{ds.unique_records.toLocaleString()}} únicos · ${{ds.exact_duplicates_quarantined}} dupes</div></div>
    <div class="card"><div class="label">Defectos ETL reparados</div><div class="kpi">${{ds.trailing_dots_repaired.toLocaleString()}}</div><div style="color:var(--muted);font-size:12px">Puntos finales · ${{ds.missing_qmark_any_rows.toLocaleString()}} filas con '?' · cap 99999: ${{ds.capital_gain_topcoded_99999}}</div></div>
    <div class="card"><div class="label">Campeón limpio (22 vars)</div><div class="kpi">${{ch.roc_auc.toFixed(4)}} ROC</div><div style="color:var(--muted);font-size:12px">PR ${{ch.pr_auc.toFixed(4)}} · ECE ${{ch.ece.toFixed(4)}}</div></div>
    <div class="card"><div class="label">Ledger SHA-256</div><div class="kpi">${{m.ledger.rows}} filas</div><div style="color:var(--muted);font-size:12px">${{m.ledger.valid?'OK':'ERROR'}} · ${{m.ledger.head_hash.slice(0,12)}}…</div></div>
  </div>
  <div class="card"><h3>Aserciones SQL Medallion (8/8)</h3><table><tr><th>Aserción</th><th>Valor</th><th>Estado</th></tr>${{m.sql_assertions.map(a=>`<tr><td><code>${{a.name}}</code></td><td>${{a.value}}</td><td><span class="pill ${{a.passed?'pass':'fail'}}">${{a.passed?'PASS':'FAIL'}}</span></td></tr>`).join('')}}</table></div>`;

document.getElementById('proxy').innerHTML = `
  <div class="card"><h3>La trampa de discriminación por proxy (<code>married_civ</code>, <code>husband</code>, <code>wife</code>)</h3>
    <p>Aunque <code>sex</code>, <code>race</code> y <code>age</code> estén excluidos de <code>X</code>, añadir variables familiares dispara el ROC de <strong>${{pa.clean_roc_auc}} → ${{pa.proxy_roc_auc}} (+${{pa.roc_gain_from_proxy}})</strong> pero multiplica la brecha de género <code>SEX ΔFPR</code> por <strong>${{pa.dfpr_multiplier}}×</strong> (de <strong>${{pa.clean_sex_disparity.delta_fpr_pp}} pp <span class="pill pass">${{pa.clean_sex_disparity.verdict}}</span></strong> a <strong>${{pa.proxy_sex_disparity.delta_fpr_pp}} pp <span class="pill fail">${{pa.proxy_sex_disparity.verdict}}</span></strong>).</p>
    <p style="color:var(--muted);font-size:12px">Trampa <code>fnlwgt</code> (peso muestral del censo): <code>ΔROC = ${{pa.fnlwgt_roc_delta}}</code>, <code>ΔECE = ${{pa.fnlwgt_ece_delta}}</code> (sin ganancia real).</p>
    <table><tr><th>Modelo</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>ECE</th></tr>
      ${{Object.entries(bm.models).map(([k,v])=>`<tr><td><code>${{k}}</code></td><td>${{v.roc_auc}}</td><td>${{v.pr_auc}}</td><td>${{v.brier}}</td><td>${{v.ece}}</td></tr>`).join('')}}
    </table></div>`;

const cm = bm.conformal.marginal, cd = bm.conformal.mondrian, sh = bm.sector_shift;
document.getElementById('shift').innerHTML = `
  <div class="card"><h3>Conformal Split (90 %, α=0,10) &amp; Shift Private → Gov+SelfEmp</h3>
    <table><tr><th>Método</th><th>Cobertura y=0</th><th>Cobertura y=1</th><th>HITL (%)</th><th>Vacíos</th></tr>
      <tr><td>Marginal</td><td>${{(cm.coverage_y0*100).toFixed(2)}}%</td><td>${{(cm.coverage_y1*100).toFixed(2)}}%</td><td>${{cm.abstain_hitl_pct}}%</td><td>${{cm.empty_set_pct}}%</td></tr>
      <tr><td><strong>Mondrian</strong></td><td>${{(cd.coverage_y0*100).toFixed(2)}}%</td><td><strong>${{(cd.coverage_y1*100).toFixed(2)}}%</strong></td><td>${{cd.abstain_hitl_pct}}%</td><td>${{cd.empty_set_pct}}%</td></tr>
    </table>
    <p style="margin-top:14px">Shift <strong>Private (${{sh.private_gt50k_pct}}%) → Gov+SelfEmp (${{sh.target_gt50k_pct}}%, n=${{sh.target_test_rows.toLocaleString()}})</strong>: media predicha <code>${{sh.raw_mean_pred}} → ${{sh.platt_local_mean_pred}}</code> · ECE <code>${{sh.target_raw.ece}} → ${{sh.target_platt_local.ece}}</code> (<strong>−${{sh.ece_reduction_pct}}%</strong>).</p>
  </div>`;

document.getElementById('econ').innerHTML = `
  <div class="card"><h3>Economía ilustrativa de cribado (test oficial n=16.253)</h3>
    <p style="color:var(--muted);font-size:12px">${{ec.disclaimer}}</p>
    <table><tr><th>Política</th><th>Cualif. %</th><th>Captura &gt;50K %</th><th>FP</th><th>HITL</th><th>Valor neto (€)</th></tr>
      ${{Object.values(ec.policies).map(v=>`<tr><td><code>${{v.policy}}</code></td><td>${{v.qualified_pct}}%</td><td>${{v.gt50k_capture_pct}}%</td><td>${{v.false_positives}}</td><td>${{v.hitl_reviewed}}</td><td><strong>€${{v.net_profit_eur.toLocaleString()}}</strong></td></tr>`).join('')}}
    </table></div>`;

const mkF = (title, b) => `<div class="card"><h3>${{title}} — ΔFPR ${{b.raw_delta_fpr_pp}} pp <span class="pill ${{b.raw_verdict==='PASS'?'pass':b.raw_verdict==='FAIL'?'fail':'warn'}}">${{b.raw_verdict}}</span> → ${{b.mit_delta_fpr_pp}} pp <span class="pill ${{b.mit_verdict==='PASS'?'pass':b.mit_verdict==='FAIL'?'fail':'warn'}}">${{b.mit_verdict}}</span></h3><table><tr><th>Grupo</th><th>n test</th><th>&gt;50K %</th><th>ROC</th><th>FPR Raw</th><th>FPR Eq</th><th>TPR Eq</th></tr>${{b.groups.map(r=>`<tr><td>${{r.group}}</td><td>${{r.test_rows}}</td><td>${{r.gt50k_pct}}%</td><td>${{r.roc_auc}}</td><td>${{r.raw_fpr_pct}}%</td><td><strong>${{r.mit_fpr_pct}}%</strong></td><td>${{r.mit_tpr_pct}}%</td></tr>`).join('')}}</table></div>`;
document.getElementById('fair').innerHTML = mkF('SEX (excluido de X)', fq.by_sex) + mkF('AGE_BAND (excluido de X)', fq.by_age_band) + mkF('RACE (excluido de X)', fq.by_race);

document.getElementById('explain').innerHTML = `
  <div class="grid">
    <div class="card"><h3>Ranking global (permutación, n=${{ex.sample_size.toLocaleString()}})</h3><table><tr><th>Variable</th><th>Caída ROC</th></tr>${{ex.permutation_ranking.slice(0,10).map(r=>`<tr><td><code>${{r.feature}}</code></td><td>${{r.roc_auc_drop}}</td></tr>`).join('')}}</table></div>
    <div class="card"><h3>Caso real ${{ex.case_study.record_id}} (${{ex.case_study.sex_group}}, ${{ex.case_study.age_band}})</h3><p>Campeón: <strong>${{(ex.case_study.champ_prob*100).toFixed(2)}}%</strong> · IRLS: <strong>${{(ex.case_study.irls_prob*100).toFixed(2)}}%</strong></p><table><tr><th>Variable</th><th>Valor</th><th>Log-odds</th></tr>${{ex.case_study.waterfall_top10.slice(0,8).map(r=>`<tr><td><code>${{r.feature}}</code></td><td>${{r.raw_value}}</td><td style="color:${{r.log_odds>=0?'var(--teal)':'var(--red)'}}">${{r.log_odds>=0?'+':''}}${{r.log_odds}}</td></tr>`).join('')}}</table></div>
  </div>`;

document.getElementById('scorer').innerHTML = `
  <div class="card"><h3>Simulador offline sin demografía ni proxies (IRLS + Platt + Mondrian 90 %)</h3>
    <div class="grid" id="sliders"></div>
    <div class="card" style="background:#0f172a;margin-top:10px"><div class="label">Probabilidad estimada (&gt;50K histórico 1994)</div><div class="kpi" id="liveOut">—</div><div id="liveAct" style="font-size:13px;color:var(--muted)"></div></div>
  </div>`;
const specs = [
  ['education_num',1,16,1,13],
  ['hours_per_week',10,70,1,40],
  ['capital_gain_log',0,11.5,0.5,0],
  ['capital_loss_log',0,8.0,0.5,0],
  ['occ_exec_mgr',0,1,1,0],
  ['occ_prof_spec',0,1,1,1],
  ['work_self_emp',0,1,1,0],
];
const sl = document.getElementById('sliders');
specs.forEach(([k,mn,mx,st,df]) => {{ sl.innerHTML += `<div><label style="font-size:12px"><code>${{k}}</code>: <span id="v_${{k}}">${{df}}</span></label><input type="range" id="r_${{k}}" min="${{mn}}" max="${{mx}}" step="${{st}}" value="${{df}}"></div>`; }});
function scoreNow() {{
  const map = Object.fromEntries(s.feature_names.map((n,i)=>[n,s.train_medians[i]]));
  specs.forEach(([k]) => {{ const v = parseFloat(document.getElementById('r_'+k).value); map[k]=v; document.getElementById('v_'+k).textContent=v; }});
  map.edu_bachelors_plus = map.education_num >= 13 ? 1 : 0;
  map.edu_grad_prof = map.education_num >= 14 ? 1 : 0;
  map.overtime_gt40 = map.hours_per_week > 40 ? 1 : 0;
  map.part_time_lt35 = map.hours_per_week < 35 ? 1 : 0;
  map.has_cap_gain = map.capital_gain_log > 0 ? 1 : 0;
  map.has_cap_loss = map.capital_loss_log > 0 ? 1 : 0;
  let zdot = s.irls.intercept;
  s.feature_names.forEach((n,i) => {{
    const xv = map[n];
    const sv = Math.sign(xv)*Math.log1p(Math.abs(xv));
    const zv = Math.max(-s.scaler.clip, Math.min(s.scaler.clip, (sv - s.scaler.median[i]) / s.scaler.scale[i]));
    zdot += zv * s.irls.coef[i];
  }});
  const rp = Math.max(1e-6, Math.min(1-1e-6, 1/(1+Math.exp(-Math.max(-35,Math.min(35,zdot))))));
  const pl = s.platt_irls.a * Math.log(rp/(1-rp)) + s.platt_irls.b;
  const p = 1/(1+Math.exp(-Math.max(-35,Math.min(35,pl))));
  const i0 = p <= s.conformal_mondrian.q0, i1 = (1-p) <= s.conformal_mondrian.q1;
  const act = (i0 && i1) ? 'HUMAN_REVIEW_HITL' : (p >= {BAYES_THRESHOLD:.4f} ? 'HIGH_BAND' : 'BASE_BAND');
  document.getElementById('liveOut').textContent = (p*100).toFixed(2) + ' %';
  document.getElementById('liveAct').textContent = 'Decisión ilustrativa (Mondrian 90 %): ' + act + ' · Set: {' + [i0?0:null, i1?1:null].filter(x=>x!==null).join(', ') + '}';
}}
specs.forEach(([k]) => document.getElementById('r_'+k).oninput = scoreNow);
scoreNow();
</script>
</body>
</html>
"""
    out = docs_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    return out
