# Guía Docente — Auditoría EU AI Act Anexo III y Discriminación por Proxy (16 h)

**Autor:** Alejandro Montejo de Luna  
**Nivel:** FP Superior en IA y Big Data (módulos 5072/5074/5075) · Escuela de negocios y gobernanza de IA aplicada  
**Dataset real (0 filas sintéticas):** UCI ML Repository #2 *Adult Census Income* (1994, CC BY 4.0) — 48.842 registros reales. **Solo uso educativo**, NO asesoramiento de RRHH, selección ni crédito.

## Estructura (4 sesiones × 4 h)

### Sesión 1 (4 h) — Auditoría ETL Real y Almacén Medallion SQLite
- Detectar y reparar los 4 defectos reales de UCI #2: línea espuria `|1x3 Cross validator` en `adult.test`, **16.281 etiquetas con punto final (`<=50K.`)**, **3.620 filas con `?`**, **244 `capital_gain == 99999`** y **52 duplicados exactos**.
- Comprobar las 8 aserciones SQL en `bronze_raw_census`, `bronze_etl_audit`, `bronze_duplicate_quarantine`, `silver_clean_census` y `gold_splits`.

### Sesión 2 (4 h) — La Trampa de Discriminación por Proxy y `fnlwgt`
- Comparar el modelo limpio (`22` variables sin demografía ni proxies) frente a `+log1p(fnlwgt)` (peso muestral sin señal predictiva real).
- **Experimento central:** añadir `proxy_married_civ`, `proxy_rel_husband` y `proxy_rel_wife` **manteniendo `sex`, `race` y `age` excluidos**; debatir el salto aparente de ROC/PR frente a la multiplicación de la brecha `SEX ΔFPR` (`PASS → FAIL`).

### Sesión 3 (4 h) — Conformal Mondrian (90 %) y Shift `Private → Gov+SelfEmp`
- Analizar por qué Conformal marginal oculta baja cobertura en la clase minoritaria `>50K` y cómo Mondrian equilibra ambas clases (`y=0`, `y=1`) a costa de una banda HITL transparente.
- Evaluar el shift de sector (`Private` → `Government + Self-Employed`) usando 19 variables sin sector y calibración Platt local.

### Sesión 4 (4 h) — Economía Ilustrativa, Equidad 3 Ejes y Despliegue
- Simular las 6 políticas pedagógicas (`+€260 TP / −€140 FP / €18 HITL`, `p* = 0,35`).
- Auditar `SEX`, `AGE_BAND` y `RACE` antes y después de `Equal-FPR` (incluyendo brechas residuales honestas).
- Ejecutar `census-fair-ops verify-saved`, levantar la API FastAPI (`15` endpoints) y defender el dossier Anexo III.
