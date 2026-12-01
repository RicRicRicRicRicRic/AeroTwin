"""Seismic vulnerability scoring engine (Phase 4: Structural Assessment).

Combines **building profile metadata** (age, construction type, stories,
seismic-code compliance — stored in ``aerotwin.db``) with **mapped defect
metrics** (crack area ratios / widths / extents from ``frame_defect_metrics``
and element damage states derived by comparing element masks against crack
masks) into a standardised 0-100 vulnerability score and classification tier.

Design guarantees:
* **Deterministic** — a pure lookup/weighting model with fixed ordering and
  final rounding; identical inputs always produce identical scores.
* **Auditable** — every factor's value, weight, and contribution is returned
  and persisted so the thesis results chapter can reproduce each score.
* **Resilient** — unknown construction/compliance values map to neutral
  factors; a missing element-damage input redistributes its weight across
  the remaining factors instead of failing.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.database import get_connection, get_job_record
from ..schemas.assessment import (
    AssessmentResponse,
    BuildingProfileCreate,
    BuildingProfileResponse,
    CodeCompliance,
    ConstructionType,
    DefectSummary,
    FactorContribution,
    JobStatus,
    SeismicAssessmentResult,
    SeismicCalculationRequest,
)
from .defect_metrics import fetch_job_metrics, summarize_crack_metrics

logger = logging.getLogger("aerotwin.seismic")

# ---------------------------------------------------------------------------
# Scoring model constants (documented, fixed, deterministic)
# ---------------------------------------------------------------------------
#: Base weights of all factors (they sum to 1.0).
#: Profile (building metadata) + AI (crack / element / material) factors.
PROFILE_WEIGHTS: dict[str, float] = {
    "age": 0.10,
    "construction": 0.12,
    "stories": 0.05,
    "compliance": 0.08,
}
DEFECT_WEIGHTS: dict[str, float] = {
    "crack_intensity": 0.30,
    "extent": 0.10,
    "element_damage": 0.10,
    "material_consistency": 0.15,
}
#: Weights redistributed when a factor is unavailable (element or material).
ELEMENT_WEIGHT: float = 0.10
MATERIAL_WEIGHT: float = 0.15

#: Normalisation endpoints: value at which a factor reaches 1.0.
AGE_FULL_YEARS: float = 50.0
AREA_RATIO_FULL_PERCENT: float = 2.0  # mean crack area ratio >= 2 % → 1.0
WIDTH_FULL_PX: float = 5.0  # mean crack width >= 5 px → 1.0
STORIES_FULL: float = 10.0  # (stories - 1) / 9 → 1.0 at 10 stories

#: Lookup tables (documented vulnerability priors per construction system).
CONSTRUCTION_FACTORS: dict[ConstructionType, float] = {
    ConstructionType.RC_FRAME: 0.15,
    ConstructionType.STEEL: 0.25,
    ConstructionType.TIMBER: 0.55,
    ConstructionType.REINFORCED_MASONRY: 0.45,
    ConstructionType.UNREINFORCED_MASONRY: 0.75,
    ConstructionType.ADOBE: 0.95,
    ConstructionType.UNKNOWN: 0.50,  # neutral prior
}
COMPLIANCE_FACTORS: dict[CodeCompliance, float] = {
    CodeCompliance.COMPLIANT: 0.0,
    CodeCompliance.PARTIALLY_COMPLIANT: 0.4,
    CodeCompliance.NON_COMPLIANT: 0.8,
    CodeCompliance.UNKNOWN: 0.6,  # neutral prior
}

#: Classification tiers: (inclusive upper score bound, label).
CLASSIFICATION_TIERS: tuple[tuple[float, str], ...] = (
    (20.0, "Low"),
    (40.0, "Moderate"),
    (60.0, "Substantial"),
    (80.0, "Severe"),
)
DEFAULT_TIER: str = "Critical"

#: Element damage states: (exclusive upper crack density, state label).
ELEMENT_DAMAGE_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (0.05, "intact"),
    (0.15, "minor"),
    (0.30, "moderate"),
)
ELEMENT_SEVERE_STATE: str = "severe"
#: Severity weights used to fold the state histogram into a 0-1 factor.
ELEMENT_STATE_SEVERITY: dict[str, int] = {
    "intact": 0,
    "minor": 1,
    "moderate": 2,
    "severe": 3,
}
#: Fixed output order of element damage state counts.
ELEMENT_STATE_ORDER: tuple[str, ...] = ("intact", "minor", "moderate", "severe")

#: Factor iteration order for the audit trail (stable across runs).
FACTOR_ORDER: tuple[str, ...] = (
    "age",
    "construction",
    "stories",
    "compliance",
    "crack_intensity",
    "extent",
    "element_damage",
    "material_consistency",
)

#: DMS46 material classes that strongly indicate masonry construction.
MASONRY_MATERIALS: frozenset[str] = frozenset(
    {
        "Brickwork",
        "Stone, natural",
        "Stone, polished",
        "Concrete",
        "Tile",
        "Ceramic",
        "Cement",
    }
)
#: DMS46 material classes that strongly indicate reinforced concrete.
RC_FRAME_MATERIALS: frozenset[str] = frozenset(
    {
        "Concrete",
        "Stone, natural",
        "Stone, polished",
        "Tile",
    }
)
#: DMS46 material classes that strongly indicate steel construction.
STEEL_MATERIALS: frozenset[str] = frozenset(
    {
        "Metal",
        "Mirror",
    }
)
#: Neutral / non-structural materials that should not drive vulnerability.
NEUTRAL_MATERIALS: frozenset[str] = frozenset(
    {
        "Sky",
        "Foliage",
        "Water",
        "Snow",
        "Glass",
        "Paint/plaster/enamel",
        "Wallpaper",
        "Fabric/cloth",
        "Carpet/rug",
        "Fire",
        "Food",
        "Fur",
        "Gemstone/quartz",
        "Hair",
        "Ice",
        "Leather",
        "Paper",
        "Photograph/painting",
        "Plastic, clear",
        "Plastic, non-clear",
        "Rubber/latex",
        "Sand",
        "Skin/lips",
        "Soil/mud",
        "Wax",
        "Whiteboard",
        "Wicker",
        "Wood",
        "Wood, tree",
        "Asphalt",
        "Animal skin",
        "Bone/teeth/horn",
        "Cardboard",
        "Ceiling tile",
        "Chalkboard/blackboard",
        "Clutter",
        "Cork/corkboard",
        "Engineered stone",
        "Foil",
    }
)


class ProfileNotFoundError(Exception):
    """The requested building profile does not exist (API maps to HTTP 404)."""


class ProfileAlreadyExistsError(Exception):
    """A building profile with the same name exists (API maps to HTTP 409)."""


def compute_sva_score(subscores: dict[str, float]) -> float:
    """Pure weighted SVA index (0-100) from normalised subscores.

    Applies available-weight normalisation when a factor is missing.
    """
    weights = {
        "crack_severity": 0.35,
        "element_criticality": 0.25,
        "material_baseline": 0.15,
        "stories": 0.15,
        "year_built": 0.10,
    }
    available = {k: v for k, v in subscores.items() if k in weights}
    avail_w = sum(weights[k] for k in available)
    if avail_w <= 0:
        return 0.0
    raw = sum(available[k] * (weights[k] / avail_w) for k in available)
    return round(100.0 * raw, 2)


def classify_vulnerability(score: float) -> str:
    """Map a 0-100 score onto its standardised classification tier."""
    for upper_bound, label in CLASSIFICATION_TIERS:
        if score <= upper_bound:
            return label
    return DEFAULT_TIER


def _clamp01(value: float) -> float:
    """Clamp a factor value into the [0, 1] range."""
    return max(0.0, min(1.0, value))


def _element_damage_factor(states: dict[str, int]) -> float:
    """Fold a state histogram into 0-1: severity-weighted mean (3 = severe)."""
    total = sum(states.get(state, 0) for state in ELEMENT_STATE_ORDER)
    if total <= 0:
        return 0.0
    weighted = sum(
        ELEMENT_STATE_SEVERITY[state] * int(states.get(state, 0))
        for state in ELEMENT_STATE_ORDER
    )
    return weighted / (3.0 * total)


def _material_consistency_factor(
    distribution: dict[str, float] | None,
    construction_type: str,
) -> float | None:
    """Measure agreement between visible DMS46 materials and declared construction.

    Returns a 0-1 consistency score, or ``None`` when the material distribution
    cannot support any structural conclusion (neutral treatment).

    The factor is *not* a vulnerability penalty for ordinary materials (glass,
    sky, foliage, paint, etc.). It measures whether the dominant visible
    materials are *compatible* with the declared structural system:

    * Declared rc_frame + dominant concrete → consistent (low factor value)
    * Declared unreinforced_masonry + dominant brickwork → consistent (low)
    * Declared steel + dominant metal → consistent (low)
    * Declared timber + dominant wood → consistent (low)
    * Mismatched or ambiguous → neutral (0.5)
    * No structural materials detected → None (weight redistributed)

    The returned value is inverted for scoring: higher consistency = lower
    contribution to vulnerability (better agreement = less concern).
    """
    if not distribution:
        return None

    # Filter out neutral / non-structural materials for the consistency check.
    structural = {
        name: pct
        for name, pct in distribution.items()
        if name not in NEUTRAL_MATERIALS and pct > 0.0
    }
    if not structural:
        return None  # No structural materials visible → neutral treatment

    total_structural = sum(structural.values())
    if total_structural <= 0:
        return None

    # Determine the dominant structural material(s).
    dominant = max(structural, key=structural.get)
    dominant_share = structural[dominant] / total_structural

    # Map declared construction type to expected material classes.
    expected: frozenset[str]
    if construction_type == ConstructionType.UNREINFORCED_MASONRY:
        expected = MASONRY_MATERIALS
    elif construction_type == ConstructionType.RC_FRAME:
        expected = RC_FRAME_MATERIALS
    elif construction_type == ConstructionType.STEEL:
        expected = STEEL_MATERIALS
    elif construction_type == ConstructionType.TIMBER:
        expected = frozenset({"Wood", "Wood, tree"})
    elif construction_type == ConstructionType.REINFORCED_MASONRY:
        expected = MASONRY_MATERIALS
    else:
        # UNKNOWN or ADOBE: cannot determine expected materials → neutral
        return 0.5

    # Consistency: fraction of structural pixels matching expected classes.
    matching = sum(pct for name, pct in structural.items() if name in expected)
    consistency = matching / total_structural if total_structural > 0 else 0.0

    # Weight by dominance: if the dominant material matches, consistency is high.
    if dominant in expected:
        consistency = max(consistency, dominant_share)

    # Invert for scoring: high consistency = low vulnerability contribution.
    # Clamp to [0, 1].
    return _clamp01(1.0 - consistency)


_BASE_RECOMMENDATIONS: dict[str, str] = {
    "Low": "No urgent action: re-inspect after the next seismic event or within 24 months.",
    "Moderate": "Schedule a detailed manual inspection within 12 months and monitor crack propagation.",
    "Substantial": "Commission a structural engineering evaluation within 6 months and install crack monitors.",
    "Severe": "Restrict occupancy of affected areas and obtain an urgent seismic retrofit assessment.",
    "Critical": "Immediately restrict occupancy and arrange an emergency structural intervention assessment.",
}


def _build_recommendations(
    classification: str,
    profile: BuildingProfileResponse,
    summary: DefectSummary,
) -> list[str]:
    """Rule-based, deterministic recommendations for the report."""
    recommendations: list[str] = [_BASE_RECOMMENDATIONS[classification]]
    compliance = CodeCompliance(profile.code_compliance)
    if compliance is CodeCompliance.NON_COMPLIANT:
        recommendations.append(
            "Design and implement a seismic retrofit to reach current code compliance."
        )
    elif compliance in (CodeCompliance.PARTIALLY_COMPLIANT, CodeCompliance.UNKNOWN):
        recommendations.append(
            "Verify seismic-code compliance status and document any retrofit history."
        )
    construction = ConstructionType(profile.construction_type)
    if construction in (ConstructionType.UNREINFORCED_MASONRY, ConstructionType.ADOBE):
        recommendations.append(
            f"Prioritise {construction.value} elements for confinement or jacketing before other works."
        )
    if profile.structure_age_years >= 40.0:
        recommendations.append(
            "Structure is 40+ years old: verify original drawings and assess material degradation."
        )
    if (
        summary.frames_analyzed > 0
        and summary.frames_with_cracks * 2 >= summary.frames_analyzed
    ):
        recommendations.append(
            "Cracks affect at least half of the inspected frames: measure crack widths "
            "in-situ (GSD-calibrated)."
        )
    states = summary.element_damage_states or {}
    if states.get("severe", 0) > 0:
        recommendations.append(
            "Detected elements show severe cracking: verify load paths without delay."
        )
    # Material consistency recommendations.
    if summary.material_distribution:
        dominant = (
            max(summary.material_distribution, key=summary.material_distribution.get)
            if summary.material_distribution
            else None
        )
        if dominant and dominant not in NEUTRAL_MATERIALS:
            recommendations.append(
                f"Dominant visible material is {dominant}: confirm this matches the "
                "declared structural construction type; visual material identification "
                "is not a substitute for engineering verification."
            )
        if summary.material_distribution.get("Glass", 0) > 20.0:
            recommendations.append(
                "High glass/glazing percentage detected: verify glazing seismic "
                "detailing and fall-out protection."
            )
    if summary.material_distribution is None:
        recommendations.append(
            "No material segmentation data available: material consistency factor "
            "excluded from scoring (weight redistributed)."
        )
    return recommendations


def _stories_subscore(stories: int) -> float:
    if stories <= 2:
        return 0.20
    if stories <= 5:
        return 0.50
    if stories <= 10:
        return 0.80
    return 1.00


def _year_built_subscore(year: int) -> float:
    if year >= 2015:
        return 0.20
    if year >= 2000:
        return 0.50
    if year >= 1980:
        return 0.80
    return 1.00


def _material_baseline_subscore(material_distribution: dict[str, float] | None) -> float | None:
    if not material_distribution:
        return None
    steel = 0.0
    concrete = 0.0
    masonry = 0.0
    total = 0.0
    for name, pct in material_distribution.items():
        lname = name.lower()
        if "metal" in lname or "steel" in lname:
            steel += pct
        elif "concrete" in lname or "cement" in lname:
            concrete += pct
        elif "brick" in lname or "masonry" in lname:
            masonry += pct
        total += pct
    if total <= 0:
        return None
    # weighted average of category subscores by share
    score = (steel * 0.30 + concrete * 0.60 + masonry * 0.85) / total
    if score == 0.0:
        return None
    return _clamp01(score)


def calculate_vulnerability(
    profile: BuildingProfileResponse,
    defects: DefectSummary | None,
) -> SeismicAssessmentResult:
    summary = defects if defects is not None else DefectSummary()

    # Crack severity consolidated
    crack_intensity = (
        _clamp01(summary.mean_area_ratio / 2.0) + _clamp01(summary.mean_width_px / 5.0)
    ) / 2.0
    extent = (
        _clamp01(summary.frames_with_cracks / summary.frames_analyzed)
        if summary.frames_analyzed > 0
        else 0.0
    )
    crack_severity = _clamp01((crack_intensity + extent) / 2.0)

    # Element criticality: derived from ArchiVision classes; unavailable if None
    element_criticality = summary.element_criticality

    # Material baseline
    material_baseline = _material_baseline_subscore(summary.material_distribution)

    # Stories
    stories_sub = _stories_subscore(profile.num_stories)

    # Year built
    year_sub = _year_built_subscore(profile.year_built)

    weights_original = {
        "crack_severity": 0.35,
        "element_criticality": 0.25,
        "material_baseline": 0.15,
        "stories": 0.15,
        "year_built": 0.10,
    }
    values = {
        "crack_severity": crack_severity,
        "stories": stories_sub,
        "year_built": year_sub,
    }
    if element_criticality is not None:
        values["element_criticality"] = element_criticality
    if material_baseline is not None:
        values["material_baseline"] = material_baseline

    available_total = sum(weights_original[k] for k in values)
    adjusted = {}
    for k in values:
        adjusted[k] = weights_original[k] / available_total

    contributions = []
    for name in ["crack_severity", "element_criticality", "material_baseline", "stories", "year_built"]:
        if name not in values:
            continue
        disp_name = {
            "crack_severity": "Crack Severity",
            "element_criticality": "Element Criticality",
            "material_baseline": "Material Baseline",
            "stories": "Number of Stories",
            "year_built": "Year Built",
        }[name]
        contributions.append(FactorContribution(
            name=disp_name,
            value=round(values[name], 6),
            weight=round(adjusted[name], 6),
            contribution=round(values[name] * adjusted[name], 6),
        ))
    raw_score = sum(values[name] * adjusted[name] for name in values)
    score = round(100.0 * raw_score, 2)
    classification = classify_vulnerability(score)
    return SeismicAssessmentResult(
        scoring_version="v2",
        vulnerability_score=score,
        classification=classification,
        factors=contributions,
        defect_summary=summary,
        recommendations=[],
    )

# ---------------------------------------------------------------------------
# Persistence: building profiles
# ---------------------------------------------------------------------------
def _utc_now() -> datetime:
    """Timezone-aware current time (all persisted timestamps are UTC ISO-8601)."""
    return datetime.now(timezone.utc)


def _row_to_profile(row: Any) -> BuildingProfileResponse:
    year_built = row["year_built"] if "year_built" in row.keys() and row["year_built"] is not None else (2025 - int(row["structure_age_years"] or 0))
    return BuildingProfileResponse(
        id=row["id"],
        name=row["name"],
        address=row["address"] if "address" in row.keys() else None,
        year_built=year_built,
        num_stories=row["num_stories"],
        notes=row["notes"],
        ai_analysis_id=row["ai_analysis_id"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def create_building_profile(
    payload: BuildingProfileCreate,
    db_path: Path | None = None,
) -> BuildingProfileResponse:
    """Persist a building profile; names are unique (duplicates raise)."""
    name = payload.name.strip()
    if not name:
        raise ValueError("Building profile name must not be empty.")
    with get_connection(db_path) as connection:
        existing = connection.execute(
            "SELECT id FROM building_profiles WHERE name = ?", (name,)
        ).fetchone()
        if existing is not None:
            raise ProfileAlreadyExistsError(f"Building profile already exists: {name!r}")
        profile_id = uuid.uuid4().hex
        created_at = _utc_now()
        connection.execute(
            """
            INSERT INTO building_profiles (
                id, name, address, year_built, num_stories, notes, ai_analysis_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile_id,
                name,
                payload.address,
                payload.year_built,
                payload.num_stories,
                payload.notes,
                payload.ai_analysis_id,
                created_at.isoformat(),
            ),
        )
    logger.info("Created building profile %s (%s)", profile_id, name)
    return BuildingProfileResponse(
        id=profile_id,
        created_at=created_at,
        **payload.model_dump(exclude={"name"}),
        name=name,
    )


def get_building_profile(
    profile_id: str,
    db_path: Path | None = None,
) -> BuildingProfileResponse | None:
    """Fetch a profile by id, or ``None``."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM building_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
    return _row_to_profile(row) if row is not None else None


def get_profile_or_raise(
    profile_id: str,
    db_path: Path | None = None,
) -> BuildingProfileResponse:
    """Fetch a profile or raise :class:`ProfileNotFoundError` (API maps to 404)."""
    profile = get_building_profile(profile_id, db_path)
    if profile is None:
        raise ProfileNotFoundError(f"Unknown building profile: {profile_id}")
    return profile


def list_building_profiles(db_path: Path | None = None) -> list[BuildingProfileResponse]:
    """Return all profiles, newest first."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM building_profiles ORDER BY created_at DESC, name ASC"
        ).fetchall()
    return [_row_to_profile(row) for row in rows]


# ---------------------------------------------------------------------------
# Persistence: assessments
# ---------------------------------------------------------------------------
_ASSESSMENT_UPDATABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "status",
        "result_json",
        "vulnerability_score",
        "classification",
        "error",
        "completed_at",
    }
)


def _row_to_assessment(row: Any) -> AssessmentResponse:
    result = (
        SeismicAssessmentResult.model_validate_json(row["result_json"])
        if row["result_json"]
        else None
    )
    return AssessmentResponse(
        assessment_id=row["id"],
        status=JobStatus(row["status"]),
        profile_id=row["profile_id"],
        building_name=row["building_name"],
        params=json.loads(row["params_json"]) if row["params_json"] else {},
        vulnerability_score=row["vulnerability_score"],
        classification=row["classification"],
        result=result,
        error=row["error"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=(
            datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None
        ),
    )


def create_assessment(
    profile: BuildingProfileResponse,
    params: SeismicCalculationRequest,
    db_path: Path | None = None,
) -> str:
    """Insert a ``pending`` assessment and return its id."""
    assessment_id = uuid.uuid4().hex
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO assessments (
                id, profile_id, building_name, status, params_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                profile.id,
                profile.name,
                JobStatus.PENDING.value,
                params.model_dump_json(),
                _utc_now().isoformat(),
            ),
        )
    logger.info("Created assessment %s for %s", assessment_id, profile.name)
    return assessment_id


def update_assessment(
    assessment_id: str,
    values: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Persist selected assessment columns (whitelist-enforced).

    Raises:
        KeyError: Unknown assessment id. ValueError: Non-whitelisted column.
    """
    if not values:
        return
    unknown = set(values) - _ASSESSMENT_UPDATABLE_COLUMNS
    if unknown:
        raise ValueError(f"Cannot update assessment columns: {sorted(unknown)}")
    assignments = ", ".join(f"{column} = ?" for column in values)
    sql = f"UPDATE assessments SET {assignments} WHERE id = ?"  # noqa: S608 (whitelisted identifiers)
    with get_connection(db_path) as connection:
        cursor = connection.execute(sql, (*values.values(), assessment_id))
        if cursor.rowcount == 0:
            raise KeyError(f"Unknown assessment: {assessment_id}")


def get_assessment(
    assessment_id: str,
    db_path: Path | None = None,
) -> AssessmentResponse | None:
    """Fetch an assessment by id, or ``None``."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM assessments WHERE id = ?", (assessment_id,)
        ).fetchone()
    return _row_to_assessment(row) if row is not None else None


def list_assessments(
    limit: int = 50,
    db_path: Path | None = None,
) -> list[AssessmentResponse]:
    """Return the most recent assessments, newest first."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM assessments ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_assessment(row) for row in rows]


# ---------------------------------------------------------------------------
# Defect integration (frame metrics + element damage states)
# ---------------------------------------------------------------------------
def _state_for_density(density: float) -> str:
    """Map a crack-pixel density inside one element to its damage state."""
    for upper_bound, label in ELEMENT_DAMAGE_THRESHOLDS:
        if density < upper_bound:
            return label
    return ELEMENT_SEVERE_STATE


def derive_element_damage_states(
    element_output_dir: Path,
    crack_output_dir: Path,
) -> dict[str, int] | None:
    """Grade every detected element instance by crack density inside it.

    For each element mask (``mask_<frame>.png`` from an element-detection job)
    the matching crack mask (``crack_mask_<frame>.png`` from a crack-mapping
    job) is intersected with every connected component; the crack-pixel
    density selects the state (``<5 % intact, <15 % minor, <30 % moderate,
    else severe``). Frames missing from either run are skipped.

    Returns a state histogram, or ``None`` when nothing could be evaluated.
    """
    if not element_output_dir.is_dir() or not crack_output_dir.is_dir():
        return None
    counts: dict[str, int] = {state: 0 for state in ELEMENT_STATE_ORDER}
    evaluated = 0
    for element_path in sorted(element_output_dir.glob("mask_*.png")):
        frame_id = element_path.stem.removeprefix("mask_")
        crack_path = crack_output_dir / f"crack_mask_{frame_id}.png"
        elements = cv2.imread(str(element_path), cv2.IMREAD_UNCHANGED)
        if elements is None or not crack_path.is_file():
            continue
        cracks = cv2.imread(str(crack_path), cv2.IMREAD_UNCHANGED)
        if cracks is None:
            continue
        if elements.shape != cracks.shape:
            logger.warning(
                "Skipping frame %s: element/crack mask shapes disagree (%s vs %s)",
                frame_id,
                elements.shape,
                cracks.shape,
            )
            continue
        crack_bool = cracks > 0
        for class_index in (int(value) for value in np.unique(elements) if value > 0):
            class_mask = (elements == class_index).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                class_mask, connectivity=8
            )
            for component in range(1, count):
                area = int(stats[component, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue
                density = float(crack_bool[labels == component].mean())
                counts[_state_for_density(density)] += 1
                evaluated += 1
    if evaluated == 0:
        return None
    logger.info("Element damage states: %s (%d instances)", counts, evaluated)
    return counts


def derive_element_criticality(
    element_output_dir: Path,
    crack_output_dir: Path,
) -> float | None:
    """Derive element criticality from ArchiVision classes and crack overlap.

    Returns a 0-1 subscore or None when no elements could be evaluated.
    """
    if not element_output_dir.is_dir() or not crack_output_dir.is_dir():
        return None
    CRIT = {1: 0.20, 2: 0.20, 3: 0.85, 4: 0.55, 5: 0.55}
    cracked_crits = []
    evaluated = 0
    for element_path in sorted(element_output_dir.glob("mask_*.png")):
        frame_id = element_path.stem.removeprefix("mask_")
        crack_path = crack_output_dir / f"crack_mask_{frame_id}.png"
        elements = cv2.imread(str(element_path), cv2.IMREAD_UNCHANGED)
        if elements is None or not crack_path.is_file():
            continue
        cracks = cv2.imread(str(crack_path), cv2.IMREAD_UNCHANGED)
        if cracks is None or elements.shape != cracks.shape:
            continue
        crack_bool = cracks > 0
        for class_index in (int(v) for v in np.unique(elements) if v > 0):
            if class_index not in CRIT:
                continue
            class_mask = (elements == class_index).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
            for comp in range(1, count):
                area = int(stats[comp, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue
                density = float(crack_bool[labels == comp].mean())
                evaluated += 1
                if density > 0:
                    cracked_crits.append(CRIT[class_index])
    if evaluated == 0:
        return None
    if not cracked_crits:
        return 0.0
    return _clamp01(float(sum(cracked_crits) / len(cracked_crits)))


def aggregate_defect_metrics(
    crack_job_id: str | None,
    element_job_id: str | None,
    ai_analysis_id: str | None = None,
    db_path: Path | None = None,
) -> DefectSummary:
    """Aggregate defect inputs for the scoring engine.

    When ``ai_analysis_id`` is provided, crack, element, and material metrics
    are read from the saved AI analysis record (durable outputs). Otherwise,
    crack metrics come from ``frame_defect_metrics`` rows and element damage
    states are derived by intersecting the two jobs' stored masks.
    """
    # --- Saved AI Analysis path (durable outputs) ------------------------
    if ai_analysis_id:
        from ..services.saved_analysis_service import get_saved_analysis, get_analysis_outputs

        saved = get_saved_analysis(ai_analysis_id, db_path)
        if saved is None:
            logger.warning(
                "Saved AI analysis %s not found; falling back to job-based metrics.",
                ai_analysis_id,
            )
        else:
            crack_metrics = saved.get("crack_metrics") or {}
            element_metrics = saved.get("element_metrics") or {}
            material_metrics = saved.get("material_metrics") or {}

            crack_summary = crack_metrics if isinstance(crack_metrics, dict) else {}
            outputs = get_analysis_outputs(ai_analysis_id, db_path)
            output_map: dict[str, list[dict[str, Any]]] = {}
            for out in outputs:
                cat = out["category"]
                if cat not in output_map:
                    output_map[cat] = []
                output_map[cat].append(
                    {
                        "relative_path": out["relative_path"],
                        "original_path": out["original_path"],
                        "file_type": out["file_type"],
                    }
                )
            # Use deduplicated unique crack defect count from aggregator if available
            unique_crack_defects = 0
            raw_crack_observations = crack_summary.get("frames_analyzed", 0) or 0
            if "crack" in output_map:
                raw_crack_observations = len(output_map["crack"])
            # Try to get unique defect count from the saved analysis metadata if present
            try:
                _meta = get_saved_analysis(ai_analysis_id, db_path)
                if _meta and _meta.get("output_manifest"):
                    manifest = json.loads(_meta["output_manifest"]) if isinstance(_meta["output_manifest"], str) else _meta["output_manifest"]
                    if isinstance(manifest, dict) and manifest.get("unique_crack_defects") is not None:
                        unique_crack_defects = manifest["unique_crack_defects"]
                    elif isinstance(manifest, dict) and manifest.get("raw_crack_observations") is not None:
                        raw_crack_observations = manifest["raw_crack_observations"]
            except Exception:
                pass
            defect_summary = DefectSummary(
                frames_analyzed=int(crack_summary.get("frames_analyzed", 0) or 0),
                frames_with_cracks=int(crack_summary.get("frames_with_cracks", 0) or 0),
                mean_area_ratio=float(crack_summary.get("mean_area_ratio", 0.0) or 0.0),
                mean_width_px=float(crack_summary.get("mean_width_px", 0.0) or 0.0),
                mean_length_px=float(crack_summary.get("mean_crack_length_px", 0.0) or 0.0),
                longest_crack_px=float(crack_summary.get("longest_crack_px", 0.0) or 0.0),
                total_crack_pixels=int(crack_summary.get("total_crack_pixels", 0) or 0),
                unique_crack_defects=unique_crack_defects,
                raw_crack_observations=raw_crack_observations,
            )

            element_states: dict[str, int] | None = None
            element_criticality: float | None = None
            if "element" in output_map:
                elem_base = Path(output_map["element"][0]["original_path"]).parent
                crack_base = None
                if "crack" in output_map:
                    crack_base = Path(output_map["crack"][0]["original_path"]).parent
                if elem_base.is_dir():
                    if crack_base is not None and crack_base.is_dir():
                        element_states = derive_element_damage_states(elem_base, crack_base)
                        element_criticality = derive_element_criticality(elem_base, crack_base)
                    else:
                        total_elements = len(list(elem_base.glob("mask_*.png")))
                        if total_elements > 0:
                            element_states = {"intact": total_elements, "minor": 0, "moderate": 0, "severe": 0}
                            element_criticality = None
                if element_states is None and isinstance(element_metrics, dict) and element_metrics.get("elements_by_label"):
                    total_elements = sum(element_metrics.get("elements_by_label", {}).values())
                    if total_elements > 0:
                        element_states = {"intact": total_elements, "minor": 0, "moderate": 0, "severe": 0}
                        element_criticality = None
            elif isinstance(element_metrics, dict) and element_metrics.get("elements_by_label"):
                total_elements = sum(element_metrics.get("elements_by_label", {}).values())
                if total_elements > 0:
                    element_states = {"intact": total_elements, "minor": 0, "moderate": 0, "severe": 0}
                    element_criticality = None
            defect_summary.element_damage_states = element_states
            defect_summary.element_criticality = element_criticality

            # Material distribution from saved AI analysis
            if isinstance(material_metrics, dict) and material_metrics.get("material_distribution"):
                defect_summary.material_distribution = material_metrics["material_distribution"]
            elif isinstance(material_metrics, dict) and material_metrics.get("dominant_materials"):
                defect_summary.material_distribution = material_metrics["dominant_materials"]
            else:
                # Try to construct material distribution from the output map
                mat_dist: dict[str, float] = {}
                if "material" in output_map:
                    # Read manifest to get material percentages per frame
                    for out in outputs:
                        mpath = Path(out["original_path"]).parent / "manifest.json"
                        if mpath.is_file():
                            try:
                                with open(mpath, encoding="utf-8") as f:
                                    manifest = json.load(f)
                                # Aggregate material percentages across frames
                                for frame_id, frame_mats in manifest.get("categories", {}).get("material", {}).items():
                                    for mat_name, mat_pct in frame_mats.items():
                                        if isinstance(mat_pct, (int, float)) and mat_pct > 0:
                                            mat_dist[mat_name] = mat_dist.get(mat_name, 0.0) + float(mat_pct)
                            except (json.JSONDecodeError, OSError):
                                pass
                if mat_dist:
                    # Normalize to sum to 100
                    total = sum(mat_dist.values())
                    if total > 0:
                        defect_summary.material_distribution = {k: v / total * 100.0 for k, v in mat_dist.items()}
                else:
                    defect_summary.material_distribution = None
            defect_summary.dominant_materials = None
            if defect_summary.material_distribution:
                dom = max(defect_summary.material_distribution, key=defect_summary.material_distribution.get)
                defect_summary.dominant_materials = [dom]
            return defect_summary

    # --- Job-based path (original behavior) ------------------------------
    rows = fetch_job_metrics(crack_job_id, db_path) if crack_job_id else []
    if crack_job_id and not rows:
        logger.warning(
            "Crack job %s has no metric rows; treating as zero-defect.", crack_job_id
        )
    if rows:
        aggregate = summarize_crack_metrics(rows)
        defect_summary = DefectSummary(
            frames_analyzed=aggregate.frames_analyzed,
            frames_with_cracks=aggregate.frames_with_cracks,
            mean_area_ratio=aggregate.mean_area_ratio,
            mean_width_px=aggregate.mean_width_px,
            mean_length_px=aggregate.mean_crack_length_px,
            longest_crack_px=aggregate.longest_crack_px,
            total_crack_pixels=aggregate.total_crack_pixels,
        )
    else:
        defect_summary = DefectSummary()

    element_states: dict[str, int] | None = None
    element_criticality: float | None = None
    if element_job_id and crack_job_id:
        element_row = get_job_record(element_job_id, db_path)
        crack_row = get_job_record(crack_job_id, db_path)
        element_out = Path(element_row["output_dir"]) if element_row and element_row["output_dir"] else None
        crack_out = Path(crack_row["output_dir"]) if crack_row and crack_row["output_dir"] else None
        if element_out is not None and crack_out is not None:
            element_states = derive_element_damage_states(element_out, crack_out)
            element_criticality = derive_element_criticality(element_out, crack_out)
        if element_states is None:
            logger.warning(
                "Element damage states unavailable (job outputs missing or empty); "
                "the element factor weight will be redistributed."
            )
    defect_summary.element_damage_states = element_states
    defect_summary.element_criticality = element_criticality
    return defect_summary


# ---------------------------------------------------------------------------
# Background assessment runner
# ---------------------------------------------------------------------------
def run_seismic_assessment_job(
    assessment_id: str,
    params: SeismicCalculationRequest,
    db_path: Path | None = None,
) -> None:
    """Background task: compute the vulnerability score for an assessment.

    Never raises — failures are recorded on the assessment row so the API and
    frontend always have a structured error instead of a traceback. Inputs
    (profile + job ids) and the resulting score/factors are persisted as the
    assessment's telemetry record.
    """
    update_assessment(assessment_id, {"status": JobStatus.RUNNING.value}, db_path)
    timer = time.perf_counter()
    try:
        profile = get_profile_or_raise(params.profile_id, db_path)
        for job_label, job_id in (
            ("crack_job_id", params.crack_job_id),
            ("element_job_id", params.element_job_id),
        ):
            if job_id and get_job_record(job_id, db_path) is None:
                raise ValueError(f"Unknown {job_label}: {job_id}")
        defect_summary = aggregate_defect_metrics(
            params.crack_job_id,
            params.element_job_id,
            ai_analysis_id=params.ai_analysis_id,
            db_path=db_path,
        )
        result = calculate_vulnerability(profile, defect_summary)
        processing_time = time.perf_counter() - timer
        update_assessment(
            assessment_id,
            {
                "status": JobStatus.COMPLETED.value,
                "result_json": result.model_dump_json(),
                "vulnerability_score": result.vulnerability_score,
                "classification": result.classification,
                "completed_at": _utc_now().isoformat(),
            },
            db_path,
        )
        logger.info(
            "Assessment %s finished: %.2f (%s) for %s in %.3fs",
            assessment_id,
            result.vulnerability_score,
            result.classification,
            profile.name,
            processing_time,
        )
    except Exception as exc:  # noqa: BLE001 — job boundary: everything lands on the row
        update_assessment(
            assessment_id,
            {
                "status": JobStatus.FAILED.value,
                "error": str(exc),
                "completed_at": _utc_now().isoformat(),
            },
            db_path,
        )
        logger.exception("Assessment %s failed", assessment_id)
