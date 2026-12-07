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
    DuctilityClass,
    FactorContribution,
    IrregularityStatus,
    JobStatus,
    LiquefactionSusceptibility,
    SeismicAssessmentResult,
    SeismicCalculationRequest,
    SeismicRetrofitStatus,
    SiteClass,
    StructuralSystem,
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


# ---------------------------------------------------------------------------
# SVA v3 — nine-factor weighting model (weights sum to exactly 1.00)
# ---------------------------------------------------------------------------
#: Base weights of all nine v3 factors (they sum to 1.0).
SVA_V3_WEIGHTS: dict[str, float] = {
    "crack_severity": 0.25,
    "element_criticality": 0.15,
    "material_baseline": 0.05,
    "structural_system": 0.15,
    "site_conditions": 0.10,
    "structural_irregularities": 0.15,
    "stories": 0.05,
    "year_built": 0.05,
    "retrofit_status": 0.05,
}

#: Canonical display order of the nine v3 factors (audit trail + dashboard).
FACTOR_ORDER_V3: tuple[str, ...] = (
    "crack_severity",
    "element_criticality",
    "material_baseline",
    "structural_system",
    "site_conditions",
    "structural_irregularities",
    "stories",
    "year_built",
    "retrofit_status",
)

#: Human-readable factor names for the audit trail / dashboard.
FACTOR_DISPLAY_NAMES: dict[str, str] = {
    "crack_severity": "Crack Severity",
    "element_criticality": "Element Criticality",
    "material_baseline": "Material Baseline",
    "structural_system": "Structural System",
    "site_conditions": "Site Conditions",
    "structural_irregularities": "Structural Irregularities",
    "stories": "Number of Stories",
    "year_built": "Year Built",
    "retrofit_status": "Seismic Retrofit Status",
}

#: v3 subscore lookup tables (documented conceptual priors, not calibrated).
SITE_CLASS_SUBSCORES: dict[SiteClass, float] = {
    SiteClass.A: 0.20,
    SiteClass.B: 0.25,
    SiteClass.C: 0.40,
    SiteClass.D: 0.65,
    SiteClass.E: 0.85,
    # SiteClass.F requires site-specific engineering evaluation → not scored.
}
LIQUEFACTION_SUBSCORES: dict[LiquefactionSusceptibility, float] = {
    LiquefactionSusceptibility.LOW: 0.20,
    LiquefactionSusceptibility.MODERATE: 0.55,
    LiquefactionSusceptibility.HIGH: 0.90,
    # Unknown → not scored.
}
#: Ductile frame / wall / dual systems eligible for the low (0.30) ductile score.
_DUCTILE_ELIGIBLE_SYSTEMS: frozenset[StructuralSystem] = frozenset(
    {
        StructuralSystem.RC_MOMENT_FRAME,
        StructuralSystem.RC_SHEAR_WALL,
        StructuralSystem.DUAL_SYSTEM,
        StructuralSystem.STEEL_MOMENT_FRAME,
        StructuralSystem.STEEL_BRACED_FRAME,
    }
)
#: Significant irregularities (soft/weak story, major vertical discontinuity).
_SIGNIFICANT_IRREGULARITIES: frozenset[str] = frozenset(
    {"Soft Story", "Weak Story", "Vertical Structural Discontinuity"}
)
#: Minor / moderate irregularities (plan, torsional, short-column, other).
_MINOR_IRREGULARITIES: frozenset[str] = frozenset(
    {"Plan Irregularity", "Torsional Irregularity", "Short-Column Condition", "Other"}
)


def compute_sva_score(subscores: dict[str, float]) -> float:
    """Pure weighted SVA index (0-100) from normalised v3 subscores.

    Applies available-weight normalisation when a factor is missing (value is
    ``None`` or not one of the nine v3 factors). Returns 0.0 when no factor is
    available.
    """
    available = {
        k: v
        for k, v in subscores.items()
        if k in SVA_V3_WEIGHTS and v is not None
    }
    avail_w = sum(SVA_V3_WEIGHTS[k] for k in available)
    if avail_w <= 0:
        return 0.0
    raw = sum(available[k] * SVA_V3_WEIGHTS[k] for k in available) / avail_w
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
    coverage: float = 100.0,
) -> list[str]:
    """Rule-based, deterministic recommendations for the report (SVA v3)."""
    recommendations: list[str] = [_BASE_RECOMMENDATIONS[classification]]
    # Calculate building age from year_built
    current_year = 2025
    building_age = current_year - profile.year_built if profile.year_built else 0
    # Structural system recommendations (replaces legacy construction_type)
    if profile.structural_system in (
        StructuralSystem.UNREINFORCED_MASONRY,
        StructuralSystem.REINFORCED_MASONRY,
    ):
        recommendations.append(
            f"Prioritise {profile.structural_system.value} elements for confinement or jacketing before other works."
        )
    if building_age >= 40:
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

    # --- SVA v3: new Building Profile factor recommendations -------------
    if profile.structural_system is None or profile.structural_system in (
        StructuralSystem.UNKNOWN,
        StructuralSystem.OTHER,
    ):
        recommendations.append(
            "Structural system is not documented: obtain and verify structural plans "
            "to enable a justified structural-system score."
        )
    if profile.site_class is None or profile.site_class is SiteClass.UNKNOWN:
        recommendations.append(
            "Site class is unknown: obtain a geotechnical report; do not infer soil "
            "conditions from the building address alone."
        )
    if profile.irregularity_status is None or profile.irregularity_status is IrregularityStatus.UNKNOWN:
        recommendations.append(
            "Structural irregularities have not been assessed: arrange a documented "
            "inspection to confirm or rule out soft/weak story and plan irregularities."
        )
    if profile.retrofit_status is None or profile.retrofit_status is SeismicRetrofitStatus.UNKNOWN:
        recommendations.append(
            "Seismic retrofit status is undocumented: verify whether any structural "
            "strengthening has been performed (ordinary renovations do not qualify)."
        )
    elif profile.retrofit_status in (
        SeismicRetrofitStatus.PARTIAL,
        SeismicRetrofitStatus.COMPREHENSIVE,
    ) and not profile.retrofit_documentation:
        recommendations.append(
            f"Seismic retrofit status is declared as {profile.retrofit_status.value}, "
            "but supporting documentation was not provided. This factor was excluded "
            "from the vulnerability calculation, and the remaining available factor "
            "weights were redistributed."
        )

    # --- SVA v3: incomplete-coverage disclosure --------------------------
    if coverage < 100.0:
        recommendations.append(
            f"Scoring input completeness (coverage) is {coverage:.2f}%: one or more factors were "
            "unavailable and their weight was redistributed. Missing information is "
            "not evidence of a safe building; complete the profile for a full score."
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


# ---------------------------------------------------------------------------
# SVA v3 — subscore mapping for the four new Building Profile factors
# ---------------------------------------------------------------------------
def _structural_system_subscore(
    system: StructuralSystem | None,
    ductility: DuctilityClass | None,
) -> float | None:
    """Map structural system + verified ductility onto a 0-1 subscore.

    Returns ``None`` (not scored) when the classification is unknown or does
    not provide enough information for a justified score. Ductility is never
    inferred from material, age, or exterior AI detections.
    """
    if system is None or system in (StructuralSystem.UNKNOWN, StructuralSystem.OTHER):
        return None
    if system is StructuralSystem.UNREINFORCED_MASONRY:
        return 1.00
    if system is StructuralSystem.REINFORCED_MASONRY:
        return 0.60
    if system in _DUCTILE_ELIGIBLE_SYSTEMS:
        if ductility is DuctilityClass.VERIFIED_DUCTILE:
            return 0.30
        if ductility is DuctilityClass.VERIFIED_NON_DUCTILE:
            return 0.85
        return 0.60  # reinforced concrete / steel with undocumented ductility
    return None


def _site_conditions_subscore(
    site_class: SiteClass | None,
    liquefaction: LiquefactionSusceptibility | None,
) -> float | None:
    """Map site class + liquefaction onto a 0-1 subscore (conservative max).

    Uses the higher of the two subscores when both are available, the single
    available subscore otherwise, and ``None`` when neither is available. Site
    class F and unknown values are not scored (no invented fixed score).
    """
    scores: list[float] = []
    if site_class is not None and site_class in SITE_CLASS_SUBSCORES:
        scores.append(SITE_CLASS_SUBSCORES[site_class])
    if liquefaction is not None and liquefaction in LIQUEFACTION_SUBSCORES:
        scores.append(LIQUEFACTION_SUBSCORES[liquefaction])
    if not scores:
        return None
    return _clamp01(max(scores))


def _irregularities_subscore(
    status: IrregularityStatus | None,
    irregularities: list[str] | None,
) -> float | None:
    """Map the irregularity assessment onto a 0-1 subscore.

    Distinguishes an assessed building with no known irregularities (0.20) from
    a building that has not been assessed (``None`` → not scored). Uses the most
    severe verified irregularity; multiple significant irregularities → 1.00.
    """
    if status is IrregularityStatus.ASSESSED_NONE:
        return 0.20
    if status is not IrregularityStatus.IRREGULARITIES_IDENTIFIED:
        return None  # Unknown / not assessed
    selected = set(irregularities or [])
    significant = [name for name in selected if name in _SIGNIFICANT_IRREGULARITIES]
    minor = [name for name in selected if name in _MINOR_IRREGULARITIES]
    if len(significant) >= 2:
        return 1.00
    if len(significant) == 1:
        return 0.80
    if minor:
        return 0.45
    # Status says identified but nothing specific was confirmed: treat as a
    # single unspecified (minor) irregularity rather than "no irregularities".
    return 0.45


def _retrofit_subscore(
    status: SeismicRetrofitStatus | None,
    documentation: str | None,
) -> float | None:
    """Map documented seismic retrofit status onto a 0-1 subscore.

    A comprehensive/partial retrofit only qualifies when supporting
    documentation is present; otherwise the factor is not scored. Ordinary
    renovations never count as a retrofit.
    """
    has_documentation = bool(documentation and documentation.strip())
    if status is SeismicRetrofitStatus.COMPREHENSIVE:
        return 0.20 if has_documentation else None
    if status is SeismicRetrofitStatus.PARTIAL:
        return 0.50 if has_documentation else None
    if status is SeismicRetrofitStatus.NONE:
        return 0.80
    return None  # Unknown / undocumented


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

    # --- SVA v3: four new Building Profile factors -----------------------
    structural_system_sub = _structural_system_subscore(
        profile.structural_system, profile.ductility_class
    )
    site_conditions_sub = _site_conditions_subscore(
        profile.site_class, profile.liquefaction_susceptibility
    )
    irregularities_sub = _irregularities_subscore(
        profile.irregularity_status, profile.irregularities
    )
    retrofit_sub = _retrofit_subscore(
        profile.retrofit_status, profile.retrofit_documentation
    )

    # All nine subscores (None = unavailable → weight redistributed).
    values: dict[str, float | None] = {
        "crack_severity": crack_severity,
        "element_criticality": element_criticality,
        "material_baseline": material_baseline,
        "structural_system": structural_system_sub,
        "site_conditions": site_conditions_sub,
        "structural_irregularities": irregularities_sub,
        "stories": stories_sub,
        "year_built": year_sub,
        "retrofit_status": retrofit_sub,
    }

    available = {k: v for k, v in values.items() if v is not None}
    available_total = sum(SVA_V3_WEIGHTS[k] for k in available)
    coverage = round(available_total * 100.0, 2)

    if available_total > 0:
        raw_score = (
            sum(available[k] * SVA_V3_WEIGHTS[k] for k in available) / available_total
        )
        score = round(100.0 * raw_score, 2)
    else:
        score = 0.0
    classification = classify_vulnerability(score)

    contributions: list[FactorContribution] = []
    for name in FACTOR_ORDER_V3:
        base_weight = SVA_V3_WEIGHTS[name]
        value = values[name]
        if value is None:
            contributions.append(
                FactorContribution(
                    name=FACTOR_DISPLAY_NAMES[name],
                    value=None,
                    weight=base_weight,
                    contribution=None,
                    available=False,
                    normalized_weight=None,
                )
            )
        else:
            normalized = base_weight / available_total if available_total > 0 else 0.0
            contributions.append(
                FactorContribution(
                    name=FACTOR_DISPLAY_NAMES[name],
                    value=round(value, 6),
                    weight=base_weight,
                    contribution=round(value * normalized, 6),
                    available=True,
                    normalized_weight=round(normalized, 6),
                )
            )

    recommendations = _build_recommendations(classification, profile, summary, coverage)
    return SeismicAssessmentResult(
        scoring_version="v3",
        vulnerability_score=score,
        classification=classification,
        factors=contributions,
        defect_summary=summary,
        recommendations=recommendations,
        coverage=coverage,
    )

# ---------------------------------------------------------------------------
# Persistence: building profiles
# ---------------------------------------------------------------------------
def _utc_now() -> datetime:
    """Timezone-aware current time (all persisted timestamps are UTC ISO-8601)."""
    return datetime.now(timezone.utc)


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    """Read *key* from a sqlite Row, returning *default* when the column is absent."""
    if key in row.keys():
        return row[key]
    return default


def _parse_irregularities(raw: Any) -> list[str]:
    """Decode the stored irregularity checklist JSON into a list of strings."""
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw]
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def _row_to_profile(row: Any) -> BuildingProfileResponse:
    structure_age = _row_get(row, "structure_age_years", 0.0) or 0.0
    year_built_raw = _row_get(row, "year_built", None)
    year_built = (
        int(year_built_raw)
        if year_built_raw is not None
        else (2025 - int(structure_age))
    )

    def _enum_or_none(enum_cls: Any, value: Any) -> Any:
        if value is None:
            return None
        try:
            return enum_cls(value)
        except ValueError:
            return None

    return BuildingProfileResponse(
        id=row["id"],
        name=row["name"],
        address=_row_get(row, "address", None),
        year_built=year_built,
        num_stories=row["num_stories"],
        notes=_row_get(row, "notes", None),
        ai_analysis_id=_row_get(row, "ai_analysis_id", None),
        created_at=datetime.fromisoformat(row["created_at"]),
        # SVA v3 Building Profile factors.
        structural_system=_enum_or_none(
            StructuralSystem, _row_get(row, "structural_system", None)
        ),
        ductility_class=_enum_or_none(
            DuctilityClass, _row_get(row, "ductility_class", None)
        ),
        structural_system_notes=_row_get(row, "structural_system_notes", None),
        site_class=_enum_or_none(SiteClass, _row_get(row, "site_class", None)),
        liquefaction_susceptibility=_enum_or_none(
            LiquefactionSusceptibility,
            _row_get(row, "liquefaction_susceptibility", None),
        ),
        site_notes=_row_get(row, "site_notes", None),
        irregularity_status=_enum_or_none(
            IrregularityStatus, _row_get(row, "irregularity_status", None)
        ),
        irregularities=_parse_irregularities(
            _row_get(row, "irregularities_json", None)
        ),
        irregularity_notes=_row_get(row, "irregularity_notes", None),
        retrofit_status=_enum_or_none(
            SeismicRetrofitStatus, _row_get(row, "retrofit_status", None)
        ),
        retrofit_year=_row_get(row, "retrofit_year", None),
        retrofit_description=_row_get(row, "retrofit_description", None),
        retrofit_documentation=_row_get(row, "retrofit_documentation", None),
    )


def create_building_profile(
    payload: BuildingProfileCreate,
    db_path: Path | None = None,
) -> BuildingProfileResponse:
    """Persist a building profile; names are unique (duplicates raise)."""
    name = payload.name.strip()
    if not name:
        raise ValueError("Building profile name must not be empty.")
    created_at = _utc_now()
    profile_id = uuid.uuid4().hex
    # Legacy columns are written with neutral defaults so the INSERT satisfies
    # NOT NULL constraints on both fresh and pre-existing databases.
    irregularities_json = json.dumps(payload.irregularities or [])
    with get_connection(db_path) as connection:
        existing = connection.execute(
            "SELECT id FROM building_profiles WHERE name = ?", (name,)
        ).fetchone()
        if existing is not None:
            raise ProfileAlreadyExistsError(f"Building profile already exists: {name!r}")
        connection.execute(
            """
            INSERT INTO building_profiles (
                id, name, address, year_built, num_stories, notes, ai_analysis_id,
                created_at, structure_age_years, construction_type, code_compliance,
                structural_system, ductility_class, structural_system_notes,
                site_class, liquefaction_susceptibility, site_notes,
                irregularity_status, irregularities_json, irregularity_notes,
                retrofit_status, retrofit_year, retrofit_description,
                retrofit_documentation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                0.0,
                "unknown",
                "unknown",
                payload.structural_system.value if payload.structural_system else None,
                payload.ductility_class.value if payload.ductility_class else None,
                payload.structural_system_notes,
                payload.site_class.value if payload.site_class else None,
                payload.liquefaction_susceptibility.value
                if payload.liquefaction_susceptibility
                else None,
                payload.site_notes,
                payload.irregularity_status.value
                if payload.irregularity_status
                else None,
                irregularities_json,
                payload.irregularity_notes,
                payload.retrofit_status.value if payload.retrofit_status else None,
                payload.retrofit_year,
                payload.retrofit_description,
                payload.retrofit_documentation,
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
#: IoU threshold for matching element components across consecutive frames.
#: Used for cross-frame deduplication to prevent repeated observations of the
#: same physical element from inflating damage-state counts.
ELEMENT_TRACK_IOU_THRESHOLD: float = 0.30


def _xywh_to_x1y1x2y2(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Convert an ``(x, y, width, height)`` box to ``(x1, y1, x2, y2)`` corners.

    This matches the format expected by :func:`report_generator._bbox_iou`.
    """
    x, y, w, h = box
    return (x, y, x + w, y + h)


def _state_for_density(density: float) -> str:
    """Map a crack-pixel density inside one element to its damage state."""
    for upper_bound, label in ELEMENT_DAMAGE_THRESHOLDS:
        if density < upper_bound:
            return label
    return ELEMENT_SEVERE_STATE


def _load_element_confidences(
    element_output_dir: Path,
) -> dict[int, list[dict[str, Any]]]:
    """Load per-frame element detection confidences from ``elements.json``.

    Returns a mapping of frame index -> list of detection dicts with
    ``label``, ``confidence``, and ``bbox`` (x, y, width, height).
    """
    elements_path = element_output_dir / "elements.json"
    if not elements_path.is_file():
        return {}
    try:
        data = json.loads(elements_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        logger.warning("Could not read element detections from %s: %s", elements_path, exc)
        return {}
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for item in data.get("frames", []):
        frame_idx = item.get("frame_index")
        if frame_idx is None:
            frame_idx = _extract_frame_id(str(item.get("frame", "")))
        if frame_idx is None:
            continue
        by_frame[int(frame_idx)] = item.get("elements", []) or []
    return by_frame


def _extract_frame_id(filename: str) -> int | None:
    """Extract the trailing numeric frame identifier from a filename."""
    import re

    matches = re.findall(r"(\d+)", Path(filename).stem)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except (TypeError, ValueError):
        return None


def _track_elements_across_frames(
    frame_data: dict[int, list[dict[str, Any]]],
    confidence_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Track element instances across consecutive frames using IoU matching.

    Groups component detections across frames into tracks. Each track
    represents one physical element observed over one or more consecutive
    frames. The worst damage state observed in the track is retained.

    Args:
        frame_data: Mapping of frame index -> list of component dicts, each
            with ``class_index``, ``bbox`` (x, y, w, h), ``state``, and
            optionally ``confidence``.
        confidence_threshold: Detections below this confidence are excluded
            from tracking.

    Returns:
        List of tracks, each with ``class_index``, ``worst_state``,
        ``frame_count``, and ``frames`` list.
    """
    sorted_frames = sorted(frame_data.keys())
    tracks: list[dict[str, Any]] = []

    for frame_id in sorted_frames:
        components = [
            c for c in frame_data[frame_id]
            if c.get("confidence", 1.0) >= confidence_threshold
        ]
        unmatched = list(components)

        from .report_generator import _bbox_iou

        for track in tracks:
            if track["last_frame"] != frame_id - 1:
                continue  # Only match consecutive frames
            best_match = None
            best_iou = 0.0
            for i, comp in enumerate(unmatched):
                if comp["class_index"] != track["class_index"]:
                    continue
                iou = _bbox_iou(
                    _xywh_to_x1y1x2y2(track["last_bbox"]),
                    _xywh_to_x1y1x2y2(comp["bbox"]),
                )
                if iou >= ELEMENT_TRACK_IOU_THRESHOLD and iou > best_iou:
                    best_iou = iou
                    best_match = i
            if best_match is not None:
                comp = unmatched.pop(best_match)
                # Update track with worst damage state
                state_order = ELEMENT_STATE_ORDER
                if state_order.index(comp["state"]) > state_order.index(track["worst_state"]):
                    track["worst_state"] = comp["state"]
                track["last_bbox"] = comp["bbox"]
                track["last_frame"] = frame_id
                track["frames"].append(frame_id)
                track["frame_count"] += 1

        # Remaining unmatched components start new tracks
        for comp in unmatched:
            tracks.append(
                {
                    "class_index": comp["class_index"],
                    "last_bbox": comp["bbox"],
                    "last_frame": frame_id,
                    "worst_state": comp["state"],
                    "frames": [frame_id],
                    "frame_count": 1,
                }
            )

    return tracks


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

    Cross-frame tracking prevents repeated observations of the same physical
    element from inflating the damage-state histogram. Component detections
    are matched across consecutive frames using IoU overlap
    (:data:`ELEMENT_TRACK_IOU_THRESHOLD`); each track is counted once with
    its worst observed damage state.

    Detection confidence filtering: per-frame detections from
    ``elements.json`` are used to exclude low-confidence observations
    (threshold :data:`ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD`, imported
    from the report generator configuration).

    Classification rule: crack-pixel density inside an element mask indicates
    observed surface cracking within that element's region. It does not
    establish confirmed structural capacity or internal damage. Damage states
    reflect observed crack overlap only, within AeroTwin AI's preliminary
    assessment scope.

    Returns a state histogram, or ``None`` when nothing could be evaluated.
    """
    from .report_generator import ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD

    if not element_output_dir.is_dir() or not crack_output_dir.is_dir():
        return None

    conf_threshold = ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD
    element_confidences = _load_element_confidences(element_output_dir)

    counts: dict[str, int] = {state: 0 for state in ELEMENT_STATE_ORDER}

    # Collect per-frame component data with bounding boxes and damage states.
    frame_data: dict[int, list[dict[str, Any]]] = {}
    for element_path in sorted(element_output_dir.glob("mask_*.png")):
        frame_id_str = element_path.stem.removeprefix("mask_")
        try:
            frame_id = int(frame_id_str)
        except ValueError:
            continue

        crack_path = crack_output_dir / f"crack_mask_{frame_id_str}.png"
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
        frame_confidences = element_confidences.get(frame_id, [])

        frame_components: list[dict[str, Any]] = []
        for class_index in (int(value) for value in np.unique(elements) if value > 0):
            class_mask = (elements == class_index).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                class_mask, connectivity=8
            )
            for component in range(1, count):
                area = int(stats[component, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue
                x = int(stats[component, cv2.CC_STAT_LEFT])
                y = int(stats[component, cv2.CC_STAT_TOP])
                w = int(stats[component, cv2.CC_STAT_WIDTH])
                h = int(stats[component, cv2.CC_STAT_HEIGHT])
                density = float(crack_bool[labels == component].mean())
                state = _state_for_density(density)

                # Find matching detection confidence from elements.json
                from .report_generator import _bbox_iou

                conf = 1.0  # Default when no confidence data available
                for det in frame_confidences:
                    det_x = int(det.get("x", 0))
                    det_y = int(det.get("y", 0))
                    det_w = int(det.get("width", 0))
                    det_h = int(det.get("height", 0))
                    det_bbox = _xywh_to_x1y1x2y2((det_x, det_y, det_w, det_h))
                    if _bbox_iou(_xywh_to_x1y1x2y2((x, y, w, h)), det_bbox) >= 0.30:
                        conf = float(det.get("confidence", 1.0) or 1.0)
                        break

                frame_components.append(
                    {
                        "class_index": class_index,
                        "bbox": (x, y, w, h),
                        "state": state,
                        "confidence": conf,
                    }
                )

        if frame_components:
            frame_data[frame_id] = frame_components

    if not frame_data:
        return None

    # Track elements across frames and count each track once.
    tracks = _track_elements_across_frames(frame_data, confidence_threshold=conf_threshold)

    for track in tracks:
        counts[track["worst_state"]] += 1

    total_tracks = len(tracks)
    if total_tracks == 0:
        return None

    logger.info(
        "Element damage states (tracked): %s (%d tracks across %d frames)",
        counts,
        total_tracks,
        len(frame_data),
    )
    return counts


def derive_element_criticality(
    element_output_dir: Path,
    crack_output_dir: Path,
) -> float | None:
    """Derive element criticality from ArchiVision classes and crack overlap.

    Returns a 0-1 subscore or None when no elements could be evaluated.

    Uses the same cross-frame tracking and confidence filtering as
    :func:`derive_element_damage_states` so that repeated observations of
    the same physical element and low-confidence detections do not inflate
    the criticality score.
    """
    from .report_generator import ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD, _bbox_iou

    if not element_output_dir.is_dir() or not crack_output_dir.is_dir():
        return None

    conf_threshold = ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD
    CRIT = {1: 0.20, 2: 0.20, 3: 0.85, 4: 0.55, 5: 0.55}
    element_confidences = _load_element_confidences(element_output_dir)

    # Collect per-frame component data with bounding boxes and cracked flag.
    frame_data: dict[int, list[dict[str, Any]]] = {}
    for element_path in sorted(element_output_dir.glob("mask_*.png")):
        frame_id_str = element_path.stem.removeprefix("mask_")
        try:
            frame_id = int(frame_id_str)
        except ValueError:
            continue

        crack_path = crack_output_dir / f"crack_mask_{frame_id_str}.png"
        elements = cv2.imread(str(element_path), cv2.IMREAD_UNCHANGED)
        if elements is None or not crack_path.is_file():
            continue
        cracks = cv2.imread(str(crack_path), cv2.IMREAD_UNCHANGED)
        if cracks is None or elements.shape != cracks.shape:
            continue

        crack_bool = cracks > 0
        frame_confidences = element_confidences.get(frame_id, [])

        frame_components: list[dict[str, Any]] = []
        for class_index in (int(v) for v in np.unique(elements) if v > 0):
            if class_index not in CRIT:
                continue
            class_mask = (elements == class_index).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                class_mask, connectivity=8
            )
            for comp in range(1, count):
                area = int(stats[comp, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue
                x = int(stats[comp, cv2.CC_STAT_LEFT])
                y = int(stats[comp, cv2.CC_STAT_TOP])
                w = int(stats[comp, cv2.CC_STAT_WIDTH])
                h = int(stats[comp, cv2.CC_STAT_HEIGHT])
                density = float(crack_bool[labels == comp].mean())

                conf = 1.0
                for det in frame_confidences:
                    det_x = int(det.get("x", 0))
                    det_y = int(det.get("y", 0))
                    det_w = int(det.get("width", 0))
                    det_h = int(det.get("height", 0))
                    det_bbox = _xywh_to_x1y1x2y2((det_x, det_y, det_w, det_h))
                    if _bbox_iou(_xywh_to_x1y1x2y2((x, y, w, h)), det_bbox) >= 0.30:
                        conf = float(det.get("confidence", 1.0) or 1.0)
                        break

                frame_components.append(
                    {
                        "class_index": class_index,
                        "bbox": (x, y, w, h),
                        "state": "intact" if not density > 0 else "minor",
                        "cracked": density > 0,
                        "confidence": conf,
                    }
                )

        if frame_components:
            frame_data[frame_id] = frame_components

    if not frame_data:
        return None

    # Track elements across frames; each track counts once.
    tracks = _track_elements_across_frames(frame_data, confidence_threshold=conf_threshold)

    total_tracks = len(tracks)
    if total_tracks == 0:
        return None

    # For each track, check if any observation was cracked.
    tracked_crits: list[float] = []
    for track in tracks:
        cls = track["class_index"]
        if cls not in CRIT:
            continue
        # Check if any frame in this track had a cracked observation.
        track_cracked = False
        for frame_id in track["frames"]:
            for comp in frame_data.get(frame_id, []):
                if (
                    comp["class_index"] == cls
                    and comp["confidence"] >= conf_threshold
                    and _bbox_iou(
                        _xywh_to_x1y1x2y2(comp["bbox"]),
                        _xywh_to_x1y1x2y2(track["last_bbox"]),
                    )
                    >= ELEMENT_TRACK_IOU_THRESHOLD
                    and comp["cracked"]
                ):
                    track_cracked = True
                    break
            if track_cracked:
                break
        if track_cracked:
            tracked_crits.append(CRIT[cls])

    if not tracked_crits:
        return 0.0
    return _clamp01(float(sum(tracked_crits) / len(tracked_crits)))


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
