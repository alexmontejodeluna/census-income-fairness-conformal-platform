"""Tests for 15-endpoint FastAPI service and census-fair-ops CLI."""

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from census_fairness_ai.api.app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_read_endpoints_ok() -> None:
    for ep in (
        "/health", "/dataset/summary", "/dataset/assertions",
        "/models/benchmark", "/models/proxy-audit", "/models/cv-5fold", "/models/sector-shift",
        "/conformal/summary", "/economics/screening", "/fairness/sex", "/fairness/age-band",
        "/fairness/race", "/explain/global", "/ledger/verify",
    ):
        r = client.get(ep)
        assert r.status_code == 200, f"{ep} -> {r.status_code}"


def test_predict_profile_endpoint() -> None:
    sample = json.loads((ROOT / "examples" / "sample_profile.json").read_text(encoding="utf-8"))
    r = client.post("/predict/profile", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["gt50k_prob"] <= 1.0
    assert body["action"] in {"HUMAN_REVIEW_HITL", "HIGH_BAND", "BASE_BAND"}


def test_predict_profile_empty_422() -> None:
    r = client.post("/predict/profile", json={"record_id": "BAD", "features": {}})
    assert r.status_code == 422


def test_cli_verify_saved() -> None:
    cp = subprocess.run([sys.executable, "-m", "census_fairness_ai.cli.main", "verify-saved"], cwd=ROOT, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    assert json.loads(cp.stdout)["verified"] is True


def test_cli_score_sample() -> None:
    cp = subprocess.run(
        [sys.executable, "-m", "census_fairness_ai.cli.main", "score", "examples/sample_profile.json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert cp.returncode == 0, cp.stderr
    assert 0.0 <= json.loads(cp.stdout)["gt50k_prob"] <= 1.0
