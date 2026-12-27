"""CLI entrypoint (census-fair-ops) with 8 subcommands."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from census_fairness_ai.config import BAYES_THRESHOLD, LEDGER_FILENAME, METRICS_FILENAME, RESULTS_DIR, SERVING_MODEL_FILENAME
from census_fairness_ai.governance.ledger import AuditLedger
from census_fairness_ai.pipeline import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser(prog="census-fair-ops")
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("run", "verify-saved", "summary", "proxy-audit", "cv", "sector-shift", "fairness"):
        sub.add_parser(c)
    ps = sub.add_parser("score")
    ps.add_argument("json_path", type=Path)
    args = p.parse_args()
    root = Path.cwd()

    if args.cmd == "run":
        m = run_pipeline(root)
        ch = m["benchmark"]["models"][m["benchmark"]["champion_model"]]
        print(json.dumps({"status": "ok", "raw_rows": m["dataset"]["total_raw_rows"], "unique_records": m["dataset"]["unique_records"], "champion": m["benchmark"]["champion_model"], "roc": ch["roc_auc"], "pr": ch["pr_auc"], "ledger_rows": m["ledger"]["rows"]}, indent=2))
        return

    m = json.loads((root / RESULTS_DIR / METRICS_FILENAME).read_text(encoding="utf-8"))
    if args.cmd == "verify-saved":
        led = AuditLedger(root / RESULTS_DIR / LEDGER_FILENAME).verify()
        assert m["dataset"]["synthetic_rows"] == 0 and m["dataset"]["total_raw_rows"] == 48842 and m["dataset"]["unique_records"] == 48790
        assert all(a["passed"] for a in m["sql_assertions"]) and led["valid"] and led["rows"] >= 60
        for ch in m["charts"]:
            assert (root / "assets" / ch).exists()
        assert (root / "docs" / "index.html").exists()
        print(json.dumps({"verified": True, "ledger": led}, indent=2))
    elif args.cmd == "summary":
        print(json.dumps(m["benchmark"]["models"][m["benchmark"]["champion_model"]], indent=2))
    elif args.cmd == "proxy-audit":
        print(json.dumps(m["benchmark"]["proxy_audit"], indent=2))
    elif args.cmd == "cv":
        print(json.dumps(m["benchmark"]["cv_5fold"], indent=2))
    elif args.cmd == "sector-shift":
        print(json.dumps(m["benchmark"]["sector_shift"], indent=2))
    elif args.cmd == "fairness":
        print(json.dumps(m["fairness"], indent=2))
    elif args.cmd == "score":
        art = json.loads((root / RESULTS_DIR / SERVING_MODEL_FILENAME).read_text(encoding="utf-8"))
        feats = json.loads(args.json_path.read_text(encoding="utf-8"))["features"]
        x = np.asarray([float(feats.get(n, art["train_medians"][i])) for i, n in enumerate(art["feature_names"])])
        z = np.clip((np.sign(x) * np.log1p(np.abs(x)) - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]), -float(art["scaler"]["clip"]), float(art["scaler"]["clip"]))
        rl = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
        rp = max(1e-6, min(1.0 - 1e-6, 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, rl))))))
        pl = float(art["platt_irls"]["a"]) * math.log(rp / (1.0 - rp)) + float(art["platt_irls"]["b"])
        prob = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, pl))))
        print(json.dumps({"gt50k_prob": round(prob, 4), "action": "HIGH_BAND" if prob >= BAYES_THRESHOLD else "BASE_BAND"}, indent=2))


if __name__ == "__main__":
    main()
