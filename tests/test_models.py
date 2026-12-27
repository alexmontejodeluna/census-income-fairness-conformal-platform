"""Unit tests for pure-NumPy ML, calibration & conformal primitives."""

import numpy as np

from census_fairness_ai.models.calibration import IsotonicPAVACalibrator, PlattCalibrator
from census_fairness_ai.models.conformal import SplitConformalClassifier
from census_fairness_ai.models.gbt import FastBinnedGBTClassifier
from census_fairness_ai.models.logistic import IRLSLogisticRegression
from census_fairness_ai.models.preprocessing import SignedLogRobustScaler


def test_irls_and_platt_fit_separable() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(240, 4))
    y = (X[:, 0] + 0.8 * X[:, 1] > 0).astype(np.int32)
    sc = SignedLogRobustScaler().fit(X)
    Z = sc.transform(X)
    m = IRLSLogisticRegression(l2=2.0).fit(Z, y)
    pl = PlattCalibrator().fit(m.predict_proba(Z), y)
    pp = pl.predict_proba(m.predict_proba(Z))
    assert np.all((pp >= 0.0) & (pp <= 1.0))
    assert float(np.mean((pp >= 0.5) == y)) > 0.90


def test_gbt_and_pava_monotonic() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(240, 4))
    y = (X[:, 0] - X[:, 2] > 0.2).astype(np.int32)
    gbt = FastBinnedGBTClassifier(n_estimators=25, max_depth=2, min_leaf=10).fit(X, y)
    pava = IsotonicPAVACalibrator().fit(gbt.predict_proba(X), y)
    out = pava.predict_proba(np.linspace(0.05, 0.95, 20))
    assert np.all(np.diff(out) >= -1e-9)


def test_mondrian_conformal_bounds() -> None:
    rng = np.random.default_rng(13)
    y = (rng.random(300) < 0.24).astype(np.int32)
    p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, size=300), 0.01, 0.99)
    ev = SplitConformalClassifier(alpha=0.10, mondrian=True).fit(p[:150], y[:150]).evaluate(p[150:], y[150:])
    assert 0.0 <= ev["coverage_y1"] <= 1.0
    assert ev["empty_set_pct"] == 0.0
