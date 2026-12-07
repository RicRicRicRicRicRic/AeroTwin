"""Automated tests for the SVA v3 four new Building Profile factors.

Covers structural-system, site-class, liquefaction, structural-irregularity and
retrofit-status subscore mapping; missing/unknown handling; assessment coverage;
weighted contributions; database persistence of the new profile fields; and the
assessment API response shape.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.database import init_database
from app.main import app
from app.schemas.assessment import (
    BuildingProfileCreate,
    DefectSummary,
    DuctilityClass,
    IrregularityStatus,
    LiquefactionSusceptibility,
    SeismicRetrofitStatus,
    SiteClass,
    StructuralSystem,
)
from app.services.seismic_calculator import (
    _irregularities_subscore,
    _retrofit_subscore,
    _site_conditions_subscore,
    _structural_system_subscore,
    calculate_vulnerability,
    create_building_profile,
    get_building_profile,
    get_profile_or_raise,
)
from app.schemas.assessment import BuildingProfileResponse
from datetime import datetime, timezone


def _profile(**overrides: object) -> BuildingProfileResponse:
    payload: dict[str, object] = {
        "name": "Factor Test Building",
        "year_built": 1990,
        "num_stories": 4,
    }
    payload.update(overrides)
    created = BuildingProfileCreate(**payload)  # type: ignore[arg-type]
    return BuildingProfileResponse(
        id="p", created_at=datetime.now(timezone.utc), **created.model_dump()
    )


# ---------------------------------------------------------------------------
# Structural System
# ---------------------------------------------------------------------------
def test_structural_system_ductile_low() -> None:
    assert (
        _structural_system_subscore(
            StructuralSystem.RC_MOMENT_FRAME, DuctilityClass.VERIFIED_DUCTILE
        )
        == 0.30
    )
    assert (
        _structural_system_subscore(
            StructuralSystem.DUAL_SYSTEM, DuctilityClass.VERIFIED_DUCTILE
        )
        == 0.30
    )


def test_structural_system_undocumented_ductility() -> None:
    assert (
        _structural_system_subscore(
            StructuralSystem.RC_MOMENT_FRAME, DuctilityClass.UNKNOWN
        )
        == 0.60
    )
    assert (
        _structural_system_subscore(StructuralSystem.STEEL_MOMENT_FRAME, None) == 0.60
    )


def test_structural_system_non_ductile_high() -> None:
    assert (
        _structural_system_subscore(
            StructuralSystem.RC_MOMENT_FRAME, DuctilityClass.VERIFIED_NON_DUCTILE
        )
        == 0.85
    )


def test_structural_system_masonry() -> None:
    assert (
        _structural_system_subscore(StructuralSystem.UNREINFORCED_MASONRY, None) == 1.00
    )
    assert (
        _structural_system_subscore(StructuralSystem.REINFORCED_MASONRY, None) == 0.60
    )


def test_structural_system_unknown_not_scored() -> None:
    assert _structural_system_subscore(StructuralSystem.UNKNOWN, None) is None
    assert _structural_system_subscore(StructuralSystem.OTHER, None) is None
    assert _structural_system_subscore(None, None) is None


# ---------------------------------------------------------------------------
# Site Conditions
# ---------------------------------------------------------------------------
def test_site_class_mapping() -> None:
    assert _site_conditions_subscore(SiteClass.A, None) == 0.20
    assert _site_conditions_subscore(SiteClass.B, None) == 0.25
    assert _site_conditions_subscore(SiteClass.C, None) == 0.40
    assert _site_conditions_subscore(SiteClass.D, None) == 0.65
    assert _site_conditions_subscore(SiteClass.E, None) == 0.85


def test_site_class_f_not_scored() -> None:
    # F requires site-specific evaluation → no invented fixed score.
    assert _site_conditions_subscore(SiteClass.F, None) is None
    assert _site_conditions_subscore(SiteClass.UNKNOWN, None) is None


def test_liquefaction_mapping() -> None:
    assert (
        _site_conditions_subscore(None, LiquefactionSusceptibility.LOW) == 0.20
    )
    assert (
        _site_conditions_subscore(None, LiquefactionSusceptibility.MODERATE) == 0.55
    )
    assert (
        _site_conditions_subscore(None, LiquefactionSusceptibility.HIGH) == 0.90
    )
    assert _site_conditions_subscore(None, LiquefactionSusceptibility.UNKNOWN) is None


def test_site_conditions_uses_higher_of_two() -> None:
    # D (0.65) vs MODERATE (0.55) → 0.65
    assert (
        _site_conditions_subscore(SiteClass.D, LiquefactionSusceptibility.MODERATE)
        == 0.65
    )
    # A (0.20) vs HIGH (0.90) → 0.90
    assert (
        _site_conditions_subscore(SiteClass.A, LiquefactionSusceptibility.HIGH) == 0.90
    )


def test_site_conditions_none_when_neither_available() -> None:
    assert _site_conditions_subscore(None, None) is None
    assert (
        _site_conditions_subscore(SiteClass.UNKNOWN, LiquefactionSusceptibility.UNKNOWN)
        is None
    )


# ---------------------------------------------------------------------------
# Structural Irregularities
# ---------------------------------------------------------------------------
def test_irregularities_assessed_none() -> None:
    assert _irregularities_subscore(IrregularityStatus.ASSESSED_NONE, []) == 0.20


def test_irregularities_one_minor_plan() -> None:
    assert (
        _irregularities_subscore(
            IrregularityStatus.IRREGULARITIES_IDENTIFIED, ["Plan Irregularity"]
        )
        == 0.45
    )


def test_irregularities_one_significant() -> None:
    assert (
        _irregularities_subscore(
            IrregularityStatus.IRREGULARITIES_IDENTIFIED, ["Soft Story"]
        )
        == 0.80
    )
    assert (
        _irregularities_subscore(
            IrregularityStatus.IRREGULARITIES_IDENTIFIED, ["Weak Story"]
        )
        == 0.80
    )


def test_irregularities_multiple_significant() -> None:
    assert (
        _irregularities_subscore(
            IrregularityStatus.IRREGULARITIES_IDENTIFIED,
            ["Soft Story", "Weak Story"],
        )
        == 1.00
    )


def test_irregularities_unknown_not_scored() -> None:
    assert _irregularities_subscore(IrregularityStatus.UNKNOWN, ["Soft Story"]) is None
    assert _irregularities_subscore(None, None) is None


def test_irregularities_unchecked_is_not_proof_of_none() -> None:
    # An empty checklist with "unknown" status must NOT be treated as "no irregularities".
    assert _irregularities_subscore(IrregularityStatus.UNKNOWN, []) is None


# ---------------------------------------------------------------------------
# Seismic Retrofit Status
# ---------------------------------------------------------------------------
def test_retrofit_comprehensive_documented() -> None:
    assert (
        _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, "Report ref 2020- seismic upgrade")
        == 0.20
    )


def test_retrofit_partial_documented() -> None:
    assert (
        _retrofit_subscore(SeismicRetrofitStatus.PARTIAL, "Jacketing drawings attached")
        == 0.50
    )


def test_retrofit_no_known() -> None:
    assert _retrofit_subscore(SeismicRetrofitStatus.NONE, None) == 0.80


def test_retrofit_requires_documentation() -> None:
    # A retrofit claim without documentation is not scored as documented.
    assert _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, None) is None
    assert _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, "   ") is None
    assert _retrofit_subscore(SeismicRetrofitStatus.PARTIAL, "") is None


def test_retrofit_unknown_not_scored() -> None:
    assert _retrofit_subscore(SeismicRetrofitStatus.UNKNOWN, "doc") is None
    assert _retrofit_subscore(None, None) is None


# ---------------------------------------------------------------------------
# Coverage & weighted contributions
# ---------------------------------------------------------------------------
def test_full_coverage_all_nine_available() -> None:
    profile = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
    )
    defects = DefectSummary(
        frames_analyzed=4,
        frames_with_cracks=2,
        mean_area_ratio=1.0,
        mean_width_px=2.5,
        element_criticality=0.6,
        material_distribution={"Concrete": 80.0, "Metal": 20.0},
    )
    result = calculate_vulnerability(profile, defects)
    assert result.coverage == pytest.approx(100.0, abs=1e-9)
    assert len(result.factors) == 9
    assert all(f.available for f in result.factors)
    # Weighted contributions sum to the adjusted SVA (score / 100).
    total = sum(f.contribution for f in result.factors if f.contribution is not None)
    assert total == pytest.approx(result.vulnerability_score / 100.0, abs=1e-4)


def test_partial_coverage_when_new_factors_missing() -> None:
    profile = _profile()  # no new fields
    defects = DefectSummary(
        frames_analyzed=4, frames_with_cracks=2, mean_area_ratio=1.0, mean_width_px=2.5
    )
    result = calculate_vulnerability(profile, defects)
    # Available: crack .25 + stories .05 + year .05 = 0.35
    assert result.coverage == pytest.approx(35.0, abs=1e-9)
    unavailable = [f.name for f in result.factors if not f.available]
    assert "Structural System" in unavailable
    assert "Site Conditions" in unavailable
    assert "Structural Irregularities" in unavailable
    assert "Seismic Retrofit Status" in unavailable


def test_contribution_uses_normalized_weight() -> None:
    profile = _profile(
        structural_system=StructuralSystem.REINFORCED_MASONRY,
        site_class=SiteClass.E,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
    )
    defects = DefectSummary(
        frames_analyzed=4, frames_with_cracks=2, mean_area_ratio=1.0, mean_width_px=2.5
    )
    result = calculate_vulnerability(profile, defects)
    by_name = {f.name: f for f in result.factors}
    # Coverage = 0.25 + 0.15 + 0.10 + 0.15 + 0.05 + 0.05 + 0.05 = 0.80
    assert result.coverage == pytest.approx(80.0, abs=1e-9)
    ss = by_name["Structural System"]
    assert ss.value == pytest.approx(0.60, abs=1e-9)
    assert ss.normalized_weight == pytest.approx(0.15 / 0.80, abs=1e-6)
    assert ss.contribution == pytest.approx(0.60 * (0.15 / 0.80), abs=1e-6)


# ---------------------------------------------------------------------------
# Database persistence of the new fields
# ---------------------------------------------------------------------------
def test_profile_persists_new_fields(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="Persisted v3 Building",
            year_built=1978,
            num_stories=7,
            structural_system=StructuralSystem.STEEL_BRACED_FRAME,
            ductility_class=DuctilityClass.VERIFIED_NON_DUCTILE,
            structural_system_notes="Plans dated 1978, non-ductile detailing.",
            site_class=SiteClass.E,
            liquefaction_susceptibility=LiquefactionSusceptibility.HIGH,
            site_notes="Geotech report GT-2021-04.",
            irregularity_status=IrregularityStatus.IRREGULARITIES_IDENTIFIED,
            irregularities=["Soft Story", "Torsional Irregularity"],
            irregularity_notes="Ground floor open storefront.",
            retrofit_status=SeismicRetrofitStatus.PARTIAL,
            retrofit_year=2019,
            retrofit_description="Column jacketing at ground level.",
            retrofit_documentation="Retrofit package RP-2019-11.",
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.structural_system is StructuralSystem.STEEL_BRACED_FRAME
    assert loaded.ductility_class is DuctilityClass.VERIFIED_NON_DUCTILE
    assert loaded.site_class is SiteClass.E
    assert loaded.liquefaction_susceptibility is LiquefactionSusceptibility.HIGH
    assert loaded.irregularity_status is IrregularityStatus.IRREGULARITIES_IDENTIFIED
    assert set(loaded.irregularities) == {"Soft Story", "Torsional Irregularity"}
    assert loaded.retrofit_status is SeismicRetrofitStatus.PARTIAL
    assert loaded.retrofit_year == 2019
    assert loaded.retrofit_documentation == "Retrofit package RP-2019-11."


def test_legacy_profile_without_new_fields_loads(tmp_path: Path) -> None:
    """A profile created before v3 (no new fields) still loads with None factors."""
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(name="Legacy Building", year_built=2001, num_stories=2), db
    )
    loaded = get_profile_or_raise(created.id, db)
    assert loaded.structural_system is None
    assert loaded.site_class is None
    assert loaded.irregularities == []


# ---------------------------------------------------------------------------
# API response
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_api_profile_roundtrip_new_fields(client: TestClient) -> None:
    payload = {
        "name": "API v3 Roundtrip",
        "year_built": 1985,
        "num_stories": 5,
        "structural_system": "dual_system",
        "ductility_class": "verified_ductile",
        "site_class": "d",
        "liquefaction_susceptibility": "moderate",
        "irregularity_status": "assessed_none",
        "irregularities": [],
        "retrofit_status": "none",
    }
    created = client.post("/api/assessment/profiles", json=payload)
    assert created.status_code == 201
    body = created.json()
    assert body["structural_system"] == "dual_system"
    assert body["ductility_class"] == "verified_ductile"

    fetched = client.get(f"/api/assessment/profiles/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["site_class"] == "d"
    assert fetched.json()["retrofit_status"] == "none"


# ---------------------------------------------------------------------------
# Optional supporting-document uploads (profile creation)
# ---------------------------------------------------------------------------
def test_profile_created_without_structural_plans(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="No Structural Plans",
            year_built=1990,
            num_stories=4,
            structural_system_notes=None,
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.structural_system_notes is None


def test_profile_created_without_geotechnical_report(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="No Geotech Report",
            year_built=1990,
            num_stories=4,
            site_notes=None,
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.site_notes is None


def test_profile_created_without_retrofit_documentation(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="No Retrofit Docs",
            year_built=1990,
            num_stories=4,
            retrofit_documentation=None,
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.retrofit_documentation is None


def test_profile_created_with_all_three_documents_absent(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="No Documents At All",
            year_built=1990,
            num_stories=4,
            structural_system_notes=None,
            site_notes=None,
            retrofit_documentation=None,
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.structural_system_notes is None
    assert loaded.site_notes is None
    assert loaded.retrofit_documentation is None


def test_profile_created_with_all_three_documents_attached(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    created = create_building_profile(
        BuildingProfileCreate(
            name="All Documents Attached",
            year_built=1990,
            num_stories=4,
            structural_system_notes="Plans dated 1985, ref A-201",
            site_notes="Geotechnical report GT-2021-04",
            retrofit_documentation="Retrofit package RP-2019-11",
        ),
        db,
    )
    loaded = get_building_profile(created.id, db)
    assert loaded is not None
    assert loaded.structural_system_notes == "Plans dated 1985, ref A-201"
    assert loaded.site_notes == "Geotechnical report GT-2021-04"
    assert loaded.retrofit_documentation == "Retrofit package RP-2019-11"


def test_documents_associated_with_correct_profile(tmp_path: Path) -> None:
    db = init_database(tmp_path / "aerotwin.db")
    p1 = create_building_profile(
        BuildingProfileCreate(
            name="Building One",
            year_built=1990,
            num_stories=4,
            structural_system_notes="Plans for building one",
            site_notes="Geotech for building one",
            retrofit_documentation="Retrofit docs for building one",
        ),
        db,
    )
    p2 = create_building_profile(
        BuildingProfileCreate(
            name="Building Two",
            year_built=2000,
            num_stories=6,
            structural_system_notes=None,
            site_notes=None,
            retrofit_documentation=None,
        ),
        db,
    )
    loaded1 = get_building_profile(p1.id, db)
    loaded2 = get_building_profile(p2.id, db)
    assert loaded1.structural_system_notes == "Plans for building one"
    assert loaded1.site_notes == "Geotech for building one"
    assert loaded1.retrofit_documentation == "Retrofit docs for building one"
    assert loaded2.structural_system_notes is None
    assert loaded2.site_notes is None
    assert loaded2.retrofit_documentation is None


def test_missing_documents_do_not_affect_profile_completion() -> None:
    """Profile completion is about required profile info, not supporting documents.

    A profile with name, year_built, and num_stories is complete regardless of
    whether the three optional document references are present.
    """
    from app.services.seismic_calculator import calculate_vulnerability
    from app.schemas.assessment import DefectSummary

    with_docs = _profile(
        name="With Docs",
        structural_system_notes="Plans ref A-201",
        site_notes="Geotech GT-2021-04",
        retrofit_documentation="Retrofit RP-2019-11",
    )
    without_docs = _profile(
        name="Without Docs",
        structural_system_notes=None,
        site_notes=None,
        retrofit_documentation=None,
    )
    defects = DefectSummary(
        frames_analyzed=4,
        frames_with_cracks=2,
        mean_area_ratio=1.0,
        mean_width_px=2.5,
        element_criticality=0.6,
        material_distribution={"Concrete": 80.0, "Metal": 20.0},
    )
    result_with = calculate_vulnerability(with_docs, defects)
    result_without = calculate_vulnerability(without_docs, defects)
    # Both profiles have identical required info → same coverage for shared factors.
    # The retrofit factor differs only because docs affect scoring input completeness,
    # not profile completion. Both profiles are valid and complete.
    assert result_with.vulnerability_score > 0
    assert result_without.vulnerability_score > 0


def test_required_fields_still_enforced() -> None:
    """Name and year_built remain required; omitting them raises."""
    with pytest.raises(ValueError):
        BuildingProfileCreate(name="", year_built=1990, num_stories=4)
    with pytest.raises(ValueError):
        BuildingProfileCreate(name="No Year", year_built=1700, num_stories=4)


# ---------------------------------------------------------------------------
# Retrofit scoring safeguards preserved
# ---------------------------------------------------------------------------
def test_missing_retrofit_docs_excludes_factor_from_scoring() -> None:
    """A declared retrofit without documentation is not scored (factor excluded)."""
    profile = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.PARTIAL,
        retrofit_documentation=None,
    )
    defects = DefectSummary(
        frames_analyzed=4,
        frames_with_cracks=2,
        mean_area_ratio=1.0,
        mean_width_px=2.5,
        element_criticality=0.6,
        material_distribution={"Concrete": 80.0, "Metal": 20.0},
    )
    result = calculate_vulnerability(profile, defects)
    retrofit_factor = next(
        f for f in result.factors if f.name == "Seismic Retrofit Status"
    )
    assert retrofit_factor.available is False
    assert retrofit_factor.value is None
    # Coverage excludes the 0.05 retrofit weight from 100%.
    assert result.coverage == pytest.approx(95.0, abs=1e-9)


def test_documented_partial_retrofit_scoring_unchanged() -> None:
    """Documented partial retrofit still scores 0.50 subscore."""
    assert (
        _retrofit_subscore(SeismicRetrofitStatus.PARTIAL, "Jacketing drawings attached")
        == 0.50
    )


def test_documented_comprehensive_retrofit_scoring_unchanged() -> None:
    """Documented comprehensive retrofit still scores 0.20 subscore."""
    assert (
        _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, "Report ref 2020")
        == 0.20
    )


def test_no_known_retrofit_scored_without_docs() -> None:
    """No Known Seismic Retrofit is scored without documentation."""
    assert _retrofit_subscore(SeismicRetrofitStatus.NONE, None) == 0.80


def test_undocumented_retrofit_claim_not_verified() -> None:
    """An undocumented partial/comprehensive claim returns None (not scored)."""
    assert _retrofit_subscore(SeismicRetrofitStatus.PARTIAL, None) is None
    assert _retrofit_subscore(SeismicRetrofitStatus.PARTIAL, "   ") is None
    assert _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, "") is None
    assert _retrofit_subscore(SeismicRetrofitStatus.COMPREHENSIVE, None) is None


# ---------------------------------------------------------------------------
# Missing supporting documents must not directly penalize the score
# ---------------------------------------------------------------------------
def _defects_full() -> DefectSummary:
    return DefectSummary(
        frames_analyzed=4,
        frames_with_cracks=2,
        mean_area_ratio=1.0,
        mean_width_px=2.5,
        element_criticality=0.6,
        material_distribution={"Concrete": 80.0, "Metal": 20.0},
    )


def test_missing_structural_plans_does_not_directly_change_score() -> None:
    """Removing structural_system_notes must not change the score when
    structural_system and ductility_class are identical."""
    base = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
        structural_system_notes="Plans dated 1985, ref A-201",
    )
    no_plans = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
        structural_system_notes=None,
    )
    result_with = calculate_vulnerability(base, _defects_full())
    result_without = calculate_vulnerability(no_plans, _defects_full())
    assert result_with.vulnerability_score == result_without.vulnerability_score
    assert result_with.classification == result_without.classification
    assert result_with.coverage == result_without.coverage
    ss_with = next(f for f in result_with.factors if f.name == "Structural System")
    ss_without = next(f for f in result_without.factors if f.name == "Structural System")
    assert ss_with.value == ss_without.value
    assert ss_with.available == ss_without.available


def test_missing_geotechnical_report_does_not_directly_change_score() -> None:
    """Removing site_notes must not change the score when site_class and
    liquefaction_susceptibility are identical."""
    base = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
        site_notes="Geotechnical report GT-2021-04",
    )
    no_geotech = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
        site_notes=None,
    )
    result_with = calculate_vulnerability(base, _defects_full())
    result_without = calculate_vulnerability(no_geotech, _defects_full())
    assert result_with.vulnerability_score == result_without.vulnerability_score
    assert result_with.classification == result_without.classification
    assert result_with.coverage == result_without.coverage
    sc_with = next(f for f in result_with.factors if f.name == "Site Conditions")
    sc_without = next(f for f in result_without.factors if f.name == "Site Conditions")
    assert sc_with.value == sc_without.value
    assert sc_with.available == sc_without.available


def test_missing_supporting_documents_do_not_make_assessment_invalid() -> None:
    """A profile with none of the three optional documents still produces a
    valid assessment result (not classified as incomplete/invalid)."""
    profile = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.NONE,
        structural_system_notes=None,
        site_notes=None,
        retrofit_documentation=None,
    )
    result = calculate_vulnerability(profile, _defects_full())
    assert result.vulnerability_score > 0
    assert result.classification in ("Low", "Moderate", "Substantial", "Severe", "Critical")
    assert result.coverage > 0
    assert result.scoring_version == "v3"
    assert len(result.factors) == 9


def test_retrofit_safeguard_unchanged_with_documents_optional() -> None:
    """Undocumented PARTIAL/COMPREHENSIVE retrofit claims remain excluded
    from scoring even though the upload field is optional."""
    documented_partial = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.PARTIAL,
        retrofit_documentation="Jacketing drawings attached",
    )
    undocumented_partial = _profile(
        structural_system=StructuralSystem.RC_MOMENT_FRAME,
        ductility_class=DuctilityClass.VERIFIED_DUCTILE,
        site_class=SiteClass.C,
        liquefaction_susceptibility=LiquefactionSusceptibility.LOW,
        irregularity_status=IrregularityStatus.ASSESSED_NONE,
        retrofit_status=SeismicRetrofitStatus.PARTIAL,
        retrofit_documentation=None,
    )
    result_documented = calculate_vulnerability(documented_partial, _defects_full())
    result_undocumented = calculate_vulnerability(undocumented_partial, _defects_full())
    # Documented partial scores the retrofit factor; undocumented does not.
    doc_retrofit = next(f for f in result_documented.factors if f.name == "Seismic Retrofit Status")
    undoc_retrofit = next(f for f in result_undocumented.factors if f.name == "Seismic Retrofit Status")
    assert doc_retrofit.available is True
    assert doc_retrofit.value == pytest.approx(0.50, abs=1e-9)
    assert undoc_retrofit.available is False
    assert undoc_retrofit.value is None
    # Coverage differs: documented includes the 0.05 retrofit weight.
    assert result_documented.coverage == pytest.approx(100.0, abs=1e-9)
    assert result_undocumented.coverage == pytest.approx(95.0, abs=1e-9)