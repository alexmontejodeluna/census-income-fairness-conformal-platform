"""Tests for proxy-discrimination trap, Mondrian 90% & sector shift."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_proxy_trap_explodes_sex_disparity() -> None:
    pa = METRICS["benchmark"]["proxy_audit"]
    assert pa["roc_gain_from_proxy"] > 0.05
    assert pa["proxy_sex_disparity"]["delta_fpr_pp"] > pa["clean_sex_disparity"]["delta_fpr_pp"] * 4.0
    assert pa["clean_sex_disparity"]["verdict"] == "PASS"
    assert pa["proxy_sex_disparity"]["verdict"] == "FAIL"


def test_conformal_mondrian_rescues_minority() -> None:
    cf = METRICS["benchmark"]["conformal"]
    assert cf["mondrian"]["coverage_y1"] > cf["marginal"]["coverage_y1"]
    assert cf["mondrian"]["coverage_y1"] >= 0.88
    assert cf["mondrian"]["empty_set_pct"] == 0.0


def test_sector_shift_local_platt_improves_ece() -> None:
    sh = METRICS["benchmark"]["sector_shift"]
    assert sh["features_used"] == 19
    assert sh["target_platt_local"]["ece"] < sh["target_raw"]["ece"]
    assert sh["ece_reduction_pct"] > 30.0
