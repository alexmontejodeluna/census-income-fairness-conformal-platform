"""Tests for illustrative screening economics, 3-axis fairness & explainability."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_economics_policies_and_disclaimer() -> None:
    ec = METRICS["economics"]
    assert "ilustrativas" in ec["disclaimer"].lower()
    pols = ec["policies"]
    assert pols["mondrian_hitl"]["net_profit_eur"] > pols["qualify_all"]["net_profit_eur"]
    assert pols["gbt_bayes"]["net_profit_eur"] > pols["edu_hours_rule"]["net_profit_eur"]
    assert len(ec["threshold_sweep"]) == 14


def test_fairness_three_axes_mitigation() -> None:
    fq = METRICS["fairness"]
    for ax in ("by_sex", "by_age_band", "by_race"):
        assert len(fq[ax]["groups"]) >= 2
        assert fq[ax]["mit_delta_fpr_pp"] <= fq[ax]["raw_delta_fpr_pp"]
    assert fq["by_age_band"]["mit_verdict"] == "PASS"
    assert fq["by_sex"]["mit_verdict"] == "PASS"


def test_explainability_payload() -> None:
    ex = METRICS["explainability"]
    assert len(ex["permutation_ranking"]) == 22
    assert len(ex["case_study"]["waterfall_top10"]) == 10
