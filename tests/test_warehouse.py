"""Offline tests for UCI #2 Adult Census Medallion SQLite warehouse (240-row real slice)."""

from pathlib import Path

from census_fairness_ai.config import CLEAN_FEATURE_NAMES, SLICE_CSV_REL
from census_fairness_ai.data.loader import build_warehouse

ROOT = Path(__file__).resolve().parents[1]


def test_offline_slice_warehouse_and_assertions(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh.sqlite")
    assert ds["summary"]["synthetic_rows"] == 0
    assert ds["summary"]["total_raw_rows"] == 240
    assert ds["summary"]["trailing_dots_repaired"] >= 20
    assert ds["summary"]["exact_duplicates_quarantined"] >= 1
    assert len(ds["sql_assertions"]) == 8
    assert all(a["passed"] for a in ds["sql_assertions"])


def test_clean_proxy_fnlwgt_shift_shapes(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh2.sqlite")
    assert ds["X_clean"].shape[1] == 22
    assert ds["X_fnlwgt"].shape[1] == 23
    assert ds["X_proxy"].shape[1] == 25
    assert ds["X_shift"].shape[1] == 19
    forbidden = {"sex", "race", "age", "native_country", "fnlwgt", "relationship", "marital_status"}
    assert not ({n.lower() for n in CLEAN_FEATURE_NAMES} & forbidden)


def test_official_test_kept_disjoint(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh3.sqlite")
    sp = ds["splits"]
    osp = ds["official_splits"]
    assert set(sp.tolist()) == {"train", "cal", "test"}
    assert all(s == "test" for s, o in zip(sp, osp) if o == "test")
