# Arquitectura — `census-income-fairness-conformal-platform`

**Autor:** Alejandro Montejo de Luna

1. **Ingesta y Medallion SQLite (`src/census_fairness_ai/data/loader.py`)**
   - Descarga única de `adult.zip` (`32.561` `adult.data` + `16.281` `adult.test`).
   - Slice offline real de 240 filas (`examples/sample_uci2_slice.csv`) conservando puntos finales, `?`, `99999` y duplicados exactos para CI sin red.
   - Tablas `bronze_raw_census`, `bronze_etl_audit`, `bronze_duplicate_quarantine`, `silver_clean_census` y `gold_splits` (8/8 aserciones SQL).

2. **Separación estricta de matrices de atributos**
   - `X_clean` (`22` cols): trabajo, formación, horas y capital — sin `sex`, `race`, `age`, `native_country`, `fnlwgt`, `marital_status` ni `relationship`.
   - `X_fnlwgt` (`23` cols): auditoría del peso muestral.
   - `X_proxy` (`25` cols): demostración controlada de discriminación indirecta por proxy.
   - `X_shift` (`19` cols): transferencia `Private → Gov+SelfEmp`.

3. **Motor en NumPy puro (`src/census_fairness_ai/models/`)**
   - `SignedLogRobustScaler`, `IRLSLogisticRegression`, `FastBinnedGBTClassifier`, `PlattCalibrator`, `IsotonicPAVACalibrator` y `SplitConformalClassifier` (Marginal y Mondrian `α=0,10`).

4. **Servicio, CLI, Trazabilidad y Studio Offline**
   - Ledger SHA-256 append-only en SQLite (`>= 60` eventos).
   - FastAPI (`15` endpoints) + Dockerfile/`docker-compose.yml` + CLI `census-fair-ops` (`8` subcomandos).
   - Studio HTML5 offline de 7 pestañas en `docs/index.html`.
