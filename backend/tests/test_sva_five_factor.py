"""Core SVA formula tests (now the nine-factor v3 model).

Historically this file covered the five-factor v2 weights; the scoring engine
is now the nine-factor v3 model, so these tests assert the v3 weighted formula,
available-weight normalisation, and coverage.
"""

import sys

sys.path.insert(0, ".")

from app.services.seismic_calculator import SVA_V3_WEIGHTS, compute_sva_score


def test_weights_sum_to_one() -> None:
    assert round(sum(SVA_V3_WEIGHTS.values()), 10) == 1.0
    assert len(SVA_V3_WEIGHTS) == 9


def test_sva_68() -> None:
    subs = {
        "crack_severity": 0.80,
        "element_criticality": 0.60,
        "material_baseline": 0.50,
        "structural_system": 0.60,
        "site_conditions": 0.65,
        "structural_irregularities": 0.80,
        "stories": 0.80,
        "year_built": 0.60,
        "retrofit_status": 0.50,
    }
    assert compute_sva_score(subs) == 68.5


def test_unavailable_normalization() -> None:
    # Only three factors available: weights 0.25 + 0.05 + 0.05 = 0.35
    subs = {"crack_severity": 0.80, "stories": 0.80, "year_built": 0.60}
    expected = (0.80 * 0.25 + 0.80 * 0.05 + 0.60 * 0.05) / 0.35 * 100
    assert abs(compute_sva_score(subs) - round(expected, 2)) < 1e-9


def test_no_available_factors_returns_zero() -> None:
    assert compute_sva_score({}) == 0.0
    assert compute_sva_score({"unknown_factor": 0.9}) == 0.0


if __name__ == "__main__":
    test_weights_sum_to_one()
    test_sva_68()
    test_unavailable_normalization()
    test_no_available_factors_returns_zero()
    print("PASS")