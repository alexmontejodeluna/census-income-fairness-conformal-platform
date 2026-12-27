"""FastAPI service (15 endpoints) for UCI #2 Adult Census proxy-audit platform."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from census_fairness_ai.config import BAYES_THRESHOLD, LEDGER_FILENAME, METRICS_FILENAME, RESULTS_DIR, SERVING_MODEL_FILENAME
from census_fairness_ai.governance.ledger import AuditLedger

app = FastAPI(title="Adult Census Proxy-Audit & EU AI Act API", version="1.0.0")
_BASE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict[str, Any]:
    p = _BASE / RESULTS_DIR / name
    if not p.exists():
        raise HTTPException(status_code=503, detail=f"Missing {name}")
    return json.loads(p.read_text(encoding="utf-8"))


class ProfileReq(BaseModel):
    record_id: str = Field("CEN-DEMO")
    features: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0", "author": "Alejandro Montejo de Luna"}


@app.get("/dataset/summary")
def ds_sum() -> dict[str, Any]: return _load(METRICS_FILENAME)["dataset"]


@app.get("/dataset/assertions")
def ds_ass() -> list[dict[str, Any]]: return _load(METRICS_FILENAME)["sql_assertions"]


@app.get("/models/benchmark")
def bm() -> dict[str, Any]: return _load(METRICS_FILENAME)["benchmark"]["models"]


@app.get("/models/proxy-audit")
def pa() -> dict[str, Any]: return _load(METRICS_FILENAME)["benchmark"]["proxy_audit"]


@app.get("/models/cv-5fold")
def cv() -> dict[str, Any]: return _load(METRICS_FILENAME)["benchmark"]["cv_5fold"]


@app.get("/models/sector-shift")
def sh() -> dict[str, Any]: return _load(METRICS_FILENAME)["benchmark"]["sector_shift"]


@app.get("/conformal/summary")
def cf() -> dict[str, Any]: return _load(METRICS_FILENAME)["benchmark"]["conformal"]


@app.get("/economics/screening")
def ec() -> dict[str, Any]: return _load(METRICS_FILENAME)["economics"]


@app.get("/fairness/sex")
def fsx() -> dict[str, Any]: return _load(METRICS_FILENAME)["fairness"]["by_sex"]


@app.get("/fairness/age-band")
def fab() -> dict[str, Any]: return _load(METRICS_FILENAME)["fairness"]["by_age_band"]


@app.get("/fairness/race")
def frc() -> dict[str, Any]: return _load(METRICS_FILENAME)["fairness"]["by_race"]


@app.get("/explain/global")
def ex_g() -> dict[str, Any]: return {"ranking": _load(METRICS_FILENAME)["explainability"]["permutation_ranking"]}


@app.get("/ledger/verify")
def lv() -> dict[str, Any]: return AuditLedger(_BASE / RESULTS_DIR / LEDGER_FILENAME).verify()


@app.post("/predict/profile")
def predict_profile(req: ProfileReq) -> dict[str, Any]:
    if not req.features:
        raise HTTPException(status_code=422, detail="features required")
    art = _load(SERVING_MODEL_FILENAME)
    x = np.asarray([float(req.features.get(n, art["train_medians"][i])) for i, n in enumerate(art["feature_names"])])
    z = np.clip((np.sign(x) * np.log1p(np.abs(x)) - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]), -float(art["scaler"]["clip"]), float(art["scaler"]["clip"]))
    rl = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
    rp = max(1e-6, min(1.0 - 1e-6, 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, rl))))))
    pl = float(art["platt_irls"]["a"]) * math.log(rp / (1.0 - rp)) + float(art["platt_irls"]["b"])
    p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, pl))))
    i0, i1 = p <= float(art["conformal_mondrian"]["q0"]), (1.0 - p) <= float(art["conformal_mondrian"]["q1"])
    act = "HUMAN_REVIEW_HITL" if (i0 and i1) else ("HIGH_BAND" if p >= BAYES_THRESHOLD else "BASE_BAND")
    return {"record_id": req.record_id, "gt50k_prob": round(p, 4), "action": act, "conformal_set": [c for ok, c in ((i0, 0), (i1, 1)) if ok]}
