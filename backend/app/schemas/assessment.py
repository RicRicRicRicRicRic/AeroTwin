"""Pydantic schemas for building profiles and seismic vulnerability assessment.

Covers Phase 4 of the pipeline: Cross-Frame Result Aggregation → Structural
Assessment. All request bodies and responses for ``backend/app/api/assessment.py``
are defined here.

Scoring model history:
* ``v2`` — legacy five-factor model (crack / element / material / stories /
  year built). Historical ``v2`` assessments are preserved verbatim.
* ``v3`` — nine-factor model. Adds four Building-Profile factors
  (structural system, site conditions, structural irregularities, seismic
  retrofit status) to the five AI/profile factors. Missing factors are handled
  with available-weight normalisation and reported via ``coverage``.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .processing import JobStatus


class ConstructionType(str, Enum):
    """Supported construction systems (legacy, retained for historical records)."""

    RC_FRAME = "rc_frame"
    REINFORCED_MASONRY = "reinforced_masonry"
    UNREINFORCED_MASONRY = "unreinforced_masonry"
    STEEL = "steel"
    TIMBER = "timber"
    ADOBE = "adobe"
    UNKNOWN = "unknown"


class CodeCompliance(str, Enum):
    """Seismic-code compliance indicator (legacy, retained for historical records)."""

    COMPLIANT = "compliant"
    PARTIALLY_COMPLIANT = "partially_compliant"
    NON_COMPLIANT = "non_compliant"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# SVA v3 — four new Building Profile factors
# ---------------------------------------------------------------------------
class StructuralSystem(str, Enum):
    """Structural system classification (Building Profile, user-confirmed)."""

    RC_MOMENT_FRAME = "rc_moment_frame"
    RC_SHEAR_WALL = "rc_shear_wall"
    DUAL_SYSTEM = "dual_system"
    STEEL_MOMENT_FRAME = "steel_moment_frame"
    STEEL_BRACED_FRAME = "steel_braced_frame"
    REINFORCED_MASONRY = "reinforced_masonry"
    UNREINFORCED_MASONRY = "unreinforced_masonry"
    OTHER = "other"
    UNKNOWN = "unknown"


class DuctilityClass(str, Enum):
    """Ductility / detailing classification (never inferred from age/material)."""

    VERIFIED_DUCTILE = "verified_ductile"
    VERIFIED_NON_DUCTILE = "verified_non_ductile"
    UNKNOWN = "unknown"


class SiteClass(str, Enum):
    """ASCE 7 site class (Building Profile / geotechnical data)."""

    A = "a"
    B = "b"
    C = "c"
    D = "d"
    E = "e"
    F = "f"
    UNKNOWN = "unknown"


class LiquefactionSusceptibility(str, Enum):
    """Liquefaction susceptibility (Building Profile / geotechnical data)."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    UNKNOWN = "unknown"


class IrregularityStatus(str, Enum):
    """Structural irregularity assessment status (distinguishes assessed vs unknown)."""

    ASSESSED_NONE = "assessed_none"
    IRREGULARITIES_IDENTIFIED = "irregularities_identified"
    UNKNOWN = "unknown"


class SeismicRetrofitStatus(str, Enum):
    """Documented seismic retrofit status (only structural strengthening qualifies)."""

    COMPREHENSIVE = "comprehensive"
    PARTIAL = "partial"
    NONE = "none"
    UNKNOWN = "unknown"


class BuildingProfileCreate(BaseModel):
    """Payload for ``POST /api/assessment/profiles``."""

    name: str = Field(min_length=1, max_length=200, description="Unique building name.")
    address: str | None = Field(default=None, max_length=500, description="Building address.")
    year_built: int = Field(ge=1800, le=2100, description="Year the building was constructed.")
    num_stories: int = Field(default=1, ge=1, le=200)
    notes: str | None = Field(default=None, max_length=2000)
    ai_analysis_id: str | None = Field(
        default=None,
        description="Optional saved AI Analysis id linked to this building profile.",
    )

    # --- SVA v3: Structural System ---------------------------------------
    structural_system: StructuralSystem | None = Field(
        default=None,
        description="User-confirmed structural system classification.",
    )
    ductility_class: DuctilityClass | None = Field(
        default=None,
        description="Verified ductility / detailing classification (never inferred).",
    )
    structural_system_notes: str | None = Field(
        default=None,
        max_length=2000,
        description="Supporting documentation / references to available structural plans.",
    )

    # --- SVA v3: Site Conditions -----------------------------------------
    site_class: SiteClass | None = Field(
        default=None,
        description="ASCE 7 site class (A-F); F requires site-specific evaluation.",
    )
    liquefaction_susceptibility: LiquefactionSusceptibility | None = Field(
        default=None,
        description="Liquefaction susceptibility from geotechnical data.",
    )
    site_notes: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional supporting information / geotechnical report reference.",
    )

    # --- SVA v3: Structural Irregularities -------------------------------
    irregularity_status: IrregularityStatus | None = Field(
        default=None,
        description="Assessed status; distinguishes 'assessed none' from 'unknown'.",
    )
    irregularities: list[str] = Field(
        default_factory=list,
        description="User-confirmed irregularity checklist selections.",
    )
    irregularity_notes: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional notes supporting the irregularity assessment.",
    )

    # --- SVA v3: Seismic Retrofit Status ---------------------------------
    retrofit_status: SeismicRetrofitStatus | None = Field(
        default=None,
        description="Documented seismic retrofit status; only structural strengthening qualifies.",
    )
    retrofit_year: int | None = Field(
        default=None,
        ge=1800,
        le=2100,
        description="Year of last seismic retrofit (optional).",
    )
    retrofit_description: str | None = Field(
        default=None,
        max_length=2000,
        description="Retrofit description (optional).",
    )
    retrofit_documentation: str | None = Field(
        default=None,
        max_length=2000,
        description="Supporting documentation reference (required for a retrofit to count).",
    )

    # --- Normalise empty strings coming from form submissions -----------------
    @field_validator(
        "address",
        "notes",
        "ai_analysis_id",
        "structural_system_notes",
        "site_notes",
        "irregularity_notes",
        "retrofit_description",
        "retrofit_documentation",
        mode="before",
    )
    @classmethod
    def _empty_optional_str(cls, value: Any) -> Any:
        if value == "":
            return None
        return value

    @field_validator(
        "structural_system",
        "ductility_class",
        "site_class",
        "liquefaction_susceptibility",
        "irregularity_status",
        "retrofit_status",
        mode="before",
    )
    @classmethod
    def _empty_optional_enum(cls, value: Any) -> Any:
        if value == "":
            return None
        return value

    @field_validator("retrofit_year", mode="before")
    @classmethod
    def _empty_retrofit_year(cls, value: Any) -> Any:
        if value == "" or value is None:
            return None
        return value

    @field_validator("num_stories", mode="before")
    @classmethod
    def _empty_num_stories(cls, value: Any) -> Any:
        if value == "" or value is None:
            return 1
        return value

    @field_validator("year_built", mode="before")
    @classmethod
    def _empty_year_built(cls, value: Any) -> Any:
        if value == "":
            return None
        return value


class BuildingProfileResponse(BuildingProfileCreate):
    """A stored building profile."""

    id: str
    created_at: datetime
    # Legacy response-only fields (not user inputs in v3, kept for old records).
    structure_age_years: float = 0.0
    construction_type: str = "unknown"
    code_compliance: str = "unknown"


class SeismicCalculationRequest(BaseModel):
    """Payload for ``POST /api/assessment/calculate``."""

    profile_id: str = Field(min_length=1, description="Building profile to assess.")
    ai_analysis_id: str | None = Field(
        default=None,
        description=(
            "Saved AI Analysis id whose crack, element, and material metrics "
            "supply the AI inputs for scoring. When provided, crack_job_id and "
            "element_job_id are derived from the linked analysis."
        ),
    )
    crack_job_id: str | None = Field(
        default=None,
        description=(
            "Completed crack-mapping job supplying frame defect metrics; "
            "omit for a zero-defect baseline assessment."
        ),
    )
    element_job_id: str | None = Field(
        default=None,
        description=(
            "Completed element-detection job whose masks are compared against the "
            "crack masks to derive element damage states; optional."
        ),
    )


class DefectSummary(BaseModel):
    """Aggregated defect inputs fed into the scoring engine."""

    frames_analyzed: int = 0
    frames_with_cracks: int = 0
    mean_area_ratio: float = 0.0
    mean_width_px: float = 0.0
    mean_length_px: float = 0.0
    longest_crack_px: float = 0.0
    total_crack_pixels: int = 0
    element_damage_states: dict[str, int] | None = Field(
        default=None,
        description="Counts per element damage state (intact/minor/moderate/severe).",
    )
    element_criticality: float | None = Field(
        default=None,
        description="Element criticality subscore 0-1 derived from ArchiVision classes.",
    )
    # --- Material segmentation (DMS46) -----------------------------------
    material_distribution: dict[str, float] | None = Field(
        default=None,
        description=(
            "DMS46 class display name -> percentage (0-100) from saved material "
            "segmentation. Keys are the 46 display names; values sum to ~100."
        ),
    )
    dominant_materials: list[str] | None = Field(
        default=None,
        description="Top material classes by pixel percentage (descending).",
    )


class FactorContribution(BaseModel):
    """One weighted factor of the vulnerability score (audit trail).

    For unavailable factors (v3), ``value``/``contribution`` are ``None`` and
    ``available`` is ``False``; the factor's weight is excluded from the
    available-weight normalisation. Historical ``v2`` rows always have a value.
    """

    name: str
    value: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalised factor value 0-1, or null when unavailable.",
    )
    weight: float = Field(ge=0.0, le=1.0, description="Base factor weight (sums to 1 across all nine).")
    contribution: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="value x normalised weight, or null when unavailable.",
    )
    available: bool = Field(
        default=True,
        description="False when the factor input was missing/unknown (weight redistributed).",
    )
    normalized_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="weight / available-weight total (null when unavailable).",
    )


class SeismicAssessmentResult(BaseModel):
    """Deterministic output of the seismic vulnerability scoring engine."""

    scoring_version: str = Field(default="v2", description="Scoring model version (v2 or v3).")
    vulnerability_score: float = Field(ge=0.0, le=100.0)
    classification: str = Field(description="Low / Moderate / Substantial / Severe / Critical.")
    factors: list[FactorContribution]
    defect_summary: DefectSummary
    recommendations: list[str]
    coverage: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Assessment coverage = sum of available weights x 100 (v3).",
    )


class AssessmentResponse(BaseModel):
    """Status payload for seismic assessments."""

    assessment_id: str
    status: JobStatus
    profile_id: str
    building_name: str
    params: dict[str, Any] = Field(default_factory=dict)
    vulnerability_score: float | None = None
    classification: str | None = None
    result: SeismicAssessmentResult | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None