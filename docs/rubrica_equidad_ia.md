# Rúbrica de Evaluación y Defensa Oral — Equidad e IA (100 puntos)

**Autor:** Alejandro Montejo de Luna

| Criterio | Puntos | Evidencia |
| --- | ---: | --- |
| 1. Auditoría ETL Medallion y reproducibilidad | 20 | 8/8 aserciones SQL `PASS` (incluyendo reparación de 16.281 puntos finales y cuarentena de 52 duplicados). |
| 2. Detección de proxy y trampa `fnlwgt` | 20 | Comparativa cuantitativa `X_clean` vs `X_fnlwgt` vs `X_proxy` explicando la explosión de `SEX ΔFPR`. |
| 3. Incertidumbre Conformal y shift de sector | 20 | Marginal vs Mondrian 90 % y recalibración Platt local en `Private → Gov+SelfEmp`. |
| 4. Economía ilustrativa y honestidad regulatoria | 20 | Aviso explícito educativo (no RRHH/crédito), `Equal-FPR` 3 ejes y análisis de brechas residuales (`RACE`). |
| 5. Trazabilidad SHA-256, API, CI y defensa oral | 20 | `census-fair-ops verify-saved` OK, 20/20 pytest y defensa técnica clara. |

## Preguntas para defensa oral
1. ¿Por qué excluir `sex`, `race` y `age` (*fairness through unawareness*) no impide que `relationship` actúe como proxy de género?
2. ¿Qué ocurre si un modelo productivo usa el peso muestral `fnlwgt` como variable predictiva?
3. ¿Qué ventaja operativa ofrece Mondrian 90 % frente a Conformal marginal cuando la clase positiva es el 23,6 %?
4. ¿Por qué la auditoría reporta `REVIEW_REQUIRED` en `RACE` tras `Equal-FPR` en vez de declarar cumplimiento total?
