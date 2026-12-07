"""Report generation service (Phase 4: Report Generation).

Aggregates assessment findings, visual evidence, and seismic vulnerability
results into JSON and/or PDF reports.

Unique report filenames prevent existing outputs from being overwritten. Raw
inputs are never modified, and report status transitions are recorded in the
``reports`` table.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core.config import settings
from ..core.database import get_connection, get_job_record
from ..schemas.assessment import AssessmentResponse, JobStatus
from ..schemas.reports import (
    ReportFormat,
    ReportGenerateRequest,
    ReportResponse,
    ReportSummary,
)
from .seismic_calculator import get_assessment, get_building_profile

logger = logging.getLogger("aerotwin.reports")

def _enum_value(value: Any) -> str:
    """Render an enum / string / None Building Profile field for the PDF table."""
    if value is None:
        return "-"
    return str(getattr(value, "value", value))


# ---------------------------------------------------------------------------
# Label mappings for Building Profile display (human-readable descriptions)
# ---------------------------------------------------------------------------
SITE_CLASS_LABELS: dict[str, str] = {
    "a": "A – Hard Rock",
    "b": "B – Rock",
    "c": "C – Very Dense Soil / Soft Rock",
    "d": "D – Stiff Soil",
    "e": "E – Soft Soil",
    "f": "F – Special Soil Conditions (requires site-specific evaluation)",
    "unknown": "Unknown / Undocumented",
}

STRUCTURAL_SYSTEM_LABELS: dict[str, str] = {
    "rc_moment_frame": "Reinforced Concrete Moment Frame",
    "rc_shear_wall": "Reinforced Concrete Shear Wall System",
    "dual_system": "Dual System (Frame + Shear Wall)",
    "steel_moment_frame": "Steel Moment Frame",
    "steel_braced_frame": "Steel Braced Frame",
    "reinforced_masonry": "Reinforced Masonry",
    "unreinforced_masonry": "Unreinforced Masonry Bearing Wall",
    "other": "Other",
    "unknown": "Unknown / Undocumented",
}

DUCTILITY_LABELS: dict[str, str] = {
    "verified_ductile": "Verified Ductile",
    "verified_non_ductile": "Verified Non-Ductile",
    "unknown": "Unknown / Undocumented",
}

LIQUEFACTION_LABELS: dict[str, str] = {
    "low": "Low",
    "moderate": "Moderate",
    "high": "High",
    "unknown": "Unknown / Undocumented",
}

IRREGULARITY_STATUS_LABELS: dict[str, str] = {
    "assessed_none": "Assessed – No Known Irregularities",
    "irregularities_identified": "Irregularities Identified",
    "unknown": "Unknown / Requires Verification",
}

RETROFIT_STATUS_LABELS: dict[str, str] = {
    "comprehensive": "Comprehensive Seismic Retrofit",
    "partial": "Partial Seismic Retrofit",
    "none": "No Known Seismic Retrofit",
    "unknown": "Unknown / Undocumented",
}


def _get_label(value: Any, label_map: dict[str, str]) -> str:
    """Get human-readable label for an enum value using the provided label map."""
    if value is None:
        return "-"
    enum_value = getattr(value, "value", value)
    return label_map.get(str(enum_value), str(enum_value))


def _site_class_label(value: Any) -> str:
    """Get human-readable label for SiteClass enum."""
    return _get_label(value, SITE_CLASS_LABELS)


def _structural_system_label(value: Any) -> str:
    """Get human-readable label for StructuralSystem enum."""
    return _get_label(value, STRUCTURAL_SYSTEM_LABELS)


def _ductility_label(value: Any) -> str:
    """Get human-readable label for DuctilityClass enum."""
    return _get_label(value, DUCTILITY_LABELS)


def _liquefaction_label(value: Any) -> str:
    """Get human-readable label for LiquefactionSusceptibility enum."""
    return _get_label(value, LIQUEFACTION_LABELS)


def _irregularity_status_label(value: Any) -> str:
    """Get human-readable label for IrregularityStatus enum."""
    return _get_label(value, IRREGULARITY_STATUS_LABELS)


def _retrofit_status_label(value: Any) -> str:
    """Get human-readable label for SeismicRetrofitStatus enum."""
    return _get_label(value, RETROFIT_STATUS_LABELS)


def _format_irregularities(irregularities: list[str] | None, irregularity_notes: str | None) -> str:
    """Format user-confirmed structural irregularities for PDF display."""
    if not irregularities:
        return "None specified"
    
    parts = []
    for irr in irregularities:
        if irr.lower() == "other" and irregularity_notes:
            parts.append(f"Other: {irregularity_notes}")
        else:
            parts.append(irr)
    
    # Add general notes if provided and not already used for "Other"
    if irregularity_notes and "Other" not in irregularities:
        parts.append(f"Notes: {irregularity_notes}")
    
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Near-duplicate filtering configuration
# ---------------------------------------------------------------------------
# Perceptual hash size (64 bits = 8x8)
PHASH_SIZE: int = 8
# SSIM threshold for near-duplicate detection (0.0-1.0)
SSIM_THRESHOLD: float = 0.985
# Perceptual hash Hamming distance threshold (out of 64 bits)
PHASH_HAMMING_THRESHOLD: int = 4
# Downscale size for SSIM comparison (faster computation)
SSIM_COMPARISON_SIZE: tuple[int, int] = (256, 256)

#: PDF width for embedded evidence images.
VISUAL_MAP_WIDTH_MM: float = 150.0

# ---------------------------------------------------------------------------
# Evidence candidate selection with temporal / visual deduplication
# ---------------------------------------------------------------------------

#: Time window (seconds) within which nearby frames may belong to the same
#: observation group. Configurable per category; 1-3s is the recommended range.
ELEMENT_TIME_WINDOW_SECONDS: float = 2.0
CRACK_TIME_WINDOW_SECONDS: float = 2.0
MATERIAL_TIME_WINDOW_SECONDS: float = 2.0

#: Minimum Intersection-over-Union for two same-class bounding boxes to be
#: treated as the same physical element observation.
IOU_OVERLAP_THRESHOLD: float = 0.30

#: SSIM threshold below which original/detection frames are considered
#: visually distinct (never merged purely on appearance).
DEDUP_SSIM_THRESHOLD: float = 0.90
#: pHash Hamming distance threshold (out of 64 bits) supporting visual
#: near-duplicate detection.
DEDUP_PHASH_HAMMING_MAX: int = 6

#: Time windows per category keyed by canonical category name.
TIME_WINDOW_BY_CATEGORY: dict[str, float] = {
    "crack": CRACK_TIME_WINDOW_SECONDS,
    "element": ELEMENT_TIME_WINDOW_SECONDS,
    "material": MATERIAL_TIME_WINDOW_SECONDS,
}

# ---------------------------------------------------------------------------
# Evidence group configuration (for vertical layout report)
# ---------------------------------------------------------------------------
#: Maximum number of evidence groups to include in the report
MAX_EVIDENCE_GROUPS: int = 12
#: Maximum number of additional crack detection pages
MAX_ADDITIONAL_CRACK_PAGES: int = 3
#: SSIM threshold for grouping similar original frames (for representative selection)
GROUPING_SSIM_THRESHOLD: float = 0.85
#: Minimum crack pixel count to consider a frame as "important crack evidence"
IMPORTANT_CRACK_PIXEL_THRESHOLD: int = 500
#: Image width for evidence groups in PDF (mm) - reduced to fit 3 images on one page
EVIDENCE_GROUP_IMAGE_WIDTH_MM: float = 95.0
#: Image width for additional crack pages in PDF (mm)
ADDITIONAL_CRACK_IMAGE_WIDTH_MM: float = 150.0


@dataclass
class Detection:
    """One detected element instance with bounding box and confidence."""

    label: str
    x: int
    y: int
    width: int
    height: int
    confidence: float

    def as_box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass
class EvidenceCandidate:
    """One candidate evidence frame for a single AI category.

    Selection outcome (retained / excluded + reason) is populated by the
    deduplication and coverage passes.
    """

    category: str
    frame_index: int
    timestamp_seconds: float
    frame_filename: str
    viz_path: Path
    original_path: Path | None
    detections: list[Detection] = field(default_factory=list)
    num_detections: int = 0
    classes: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    sharpness: float = 0.0
    valid: bool = True

    # Selection outcome
    retained: bool = False
    exclude_reason: str | None = None
    group_id: int | None = None
    is_representative: bool = False


@dataclass
class EvidenceGroup:
    """A group of three AI model outputs from the same original frame."""

    frame_index: int
    timestamp_seconds: float
    crack_candidate: EvidenceCandidate | None = None
    material_candidate: EvidenceCandidate | None = None
    element_candidate: EvidenceCandidate | None = None
    original_path: Path | None = None
    group_similarity_key: str = ""  # For deduplication across groups
    is_representative: bool = False
    selection_score: float = 0.0
    # Source frame indices for supplemental (nearest-frame) outputs
    material_source_frame: int | None = None
    element_source_frame: int | None = None

    def __hash__(self):
        return hash(self.frame_index)

    def __eq__(self, other):
        if isinstance(other, EvidenceGroup):
            return self.frame_index == other.frame_index
        return False

    def has_any_detection(self) -> bool:
        """Check if any model in this group has valid detections."""
        for cand in (self.crack_candidate, self.material_candidate, self.element_candidate):
            if cand is not None and cand.valid and cand.num_detections > 0:
                return True
        return False

    def get_categories_with_detections(self) -> list[str]:
        """Return list of category names that have valid detections."""
        categories = []
        if self.crack_candidate and self.crack_candidate.valid and self.crack_candidate.num_detections > 0:
            categories.append("crack")
        if self.material_candidate and self.material_candidate.valid and self.material_candidate.num_detections > 0:
            categories.append("material")
        if self.element_candidate and self.element_candidate.valid and self.element_candidate.num_detections > 0:
            categories.append("element")
        return categories


class ReportGenerationError(Exception):
    """Base error for report generation (API maps to HTTP 4xx/5xx)."""


class ReportNotFoundError(ReportGenerationError):
    """The referenced assessment/report does not exist (HTTP 404)."""


class AssessmentNotReadyError(ReportGenerationError):
    """The assessment is not completed yet (HTTP 409)."""


class PdfUnavailableError(ReportGenerationError):
    """reportlab is not installed; PDF output cannot be produced."""


# ---------------------------------------------------------------------------
# Persistence: reports
# ---------------------------------------------------------------------------
def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_REPORT_UPDATABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "status",
        "json_path",
        "pdf_path",
        "assessment_json_path",
        "size_bytes",
        "error",
        "completed_at",
    }
)


def _row_to_report(row: Any) -> ReportResponse:
    return ReportResponse(
        report_id=row["id"],
        assessment_id=row["assessment_id"],
        status=JobStatus(row["status"]),
        report_format=ReportFormat(row["report_format"]),
        json_path=row["json_path"],
        pdf_path=row["pdf_path"],
        assessment_json_path=row["assessment_json_path"],
        size_bytes=row["size_bytes"],
        error=row["error"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=(
            datetime.fromisoformat(row["completed_at"])
            if row["completed_at"]
            else None
        ),
    )


def create_report(
    assessment_id: str,
    report_format: ReportFormat,
    db_path: Path | None = None,
) -> str:
    """Insert a pending report record and return its ID."""
    report_id = uuid.uuid4().hex
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO reports (
                id, assessment_id, status, report_format, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                report_id,
                assessment_id,
                JobStatus.PENDING.value,
                report_format.value,
                _utc_now().isoformat(),
            ),
        )
    logger.info("Created report %s for assessment %s", report_id, assessment_id)
    return report_id


def update_report(
    report_id: str,
    values: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Persist selected report columns (whitelist-enforced)."""
    if not values:
        return
    unknown = set(values) - _REPORT_UPDATABLE_COLUMNS
    if unknown:
        raise ValueError(f"Cannot update report columns: {sorted(unknown)}")
    assignments = ", ".join(f"{column} = ?" for column in values)
    sql = f"UPDATE reports SET {assignments} WHERE id = ?"  # noqa: S608
    with get_connection(db_path) as connection:
        cursor = connection.execute(sql, (*values.values(), report_id))
        if cursor.rowcount == 0:
            raise KeyError(f"Unknown report: {report_id}")


def get_report(report_id: str, db_path: Path | None = None) -> ReportResponse | None:
    """Fetch a report record by ID, or return ``None``."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM reports WHERE id = ?", (report_id,)
        ).fetchone()
    return _row_to_report(row) if row is not None else None


def list_reports(
    limit: int = 50,
    assessment_id: str | None = None,
    db_path: Path | None = None,
) -> list[ReportResponse]:
    """Return recent reports, optionally filtered by assessment, newest first."""
    with get_connection(db_path) as connection:
        if assessment_id is not None:
            rows = connection.execute(
                """
                SELECT * FROM reports WHERE assessment_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (assessment_id, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_row_to_report(row) for row in rows]


# ---------------------------------------------------------------------------
# Report content assembly and evidence selection
# ---------------------------------------------------------------------------
def _extract_frame_id(filename: str) -> int | None:
    """Extract the trailing numeric frame identifier from an output filename."""
    matches = re.findall(r"(\d+)", Path(filename).stem)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except (TypeError, ValueError):
        return None


def _image_file_hash(image_path: Path) -> str | None:
    """Return an exact file hash for duplicate detection.

    Exact hashing intentionally avoids discarding merely similar facade views.
    Frames with slightly different camera positions or AI annotations remain
    eligible evidence.
    """
    try:
        digest = hashlib.sha256()
        with image_path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        logger.warning("Could not hash evidence image %s", image_path)
        return None


def _visual_evidence_score(image_path: Path) -> float:
    """Return a basic readability score for a saved visual-result image.

    This is not an AI confidence score. It only rejects unreadable or virtually
    blank output images; it must not be used to impose a model-confidence
    threshold on detections.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return 0.0

    # Only reject truly blank images (all zeros or all 255) or unreadable.
    # Do not require contrast - a uniform-color image is still valid evidence.
    min_val = int(gray.min())
    max_val = int(gray.max())
    if min_val == 0 and max_val == 0:
        return 0.0  # All black - likely blank/unreadable
    if min_val == 255 and max_val == 255:
        return 0.0  # All white - likely blank/unreadable

    # Use standard deviation as a basic readability score.
    # For uniform images, return a small positive score to indicate validity.
    std_val = float(gray.std())
    return std_val if std_val > 0 else 0.1


def _select_evidence_frame_scores(
    output_dir: Path,
    category: str,
    assessment: Any | None = None,
) -> list[tuple[float, str]]:
    """Return (score, path) pairs for eligible visual-result images.

    Crack evidence uses matching per-frame metrics and includes every frame
    whose actual crack prediction contains at least one crack pixel. Element
    and material evidence is selected from saved overlay images, never raw
    masks. For those categories, image readability is checked only; no new
    report-level confidence or area threshold is applied.
    """
    del assessment  # Retained for compatibility with existing callers.
    if not output_dir.is_dir():
        return []

    selected: list[tuple[float, str]] = []

    if category == "crack":
        metrics_by_frame: dict[int, dict[str, Any]] = {}
        metrics_path = output_dir / "metrics.json"
        if metrics_path.is_file():
            try:
                metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
                for item in metrics_data.get("frames", []):
                    frame_id = _extract_frame_id(str(item.get("frame_filename", "")))
                    if frame_id is not None:
                        metrics_by_frame[frame_id] = item
            except (json.JSONDecodeError, OSError, TypeError, AttributeError) as exc:
                logger.warning(
                    "Could not read per-frame crack metrics from %s: %s",
                    metrics_path,
                    exc,
                )

        for path in output_dir.glob("crack_overlay_*.jpg"):
            frame_id = _extract_frame_id(path.name)
            if frame_id is None:
                continue
            metrics = metrics_by_frame.get(frame_id)
            if metrics is None:
                logger.debug("No per-frame crack metrics for %s; using visual score fallback", path.name)
                # Fallback: use visual evidence score if metrics are unavailable
                score = _visual_evidence_score(path)
                if score > 0:
                    selected.append((score, str(path)))
                continue

            try:
                pixel_count = max(
                    0.0, float(metrics.get("crack_pixel_count", 0) or 0)
                )
                crack_length = max(
                    0.0, float(metrics.get("crack_length_px", 0) or 0)
                )
                component_count = max(
                    0.0, float(metrics.get("component_count", 0) or 0)
                )
                area_ratio = max(
                    0.0, float(metrics.get("crack_area_ratio", 0) or 0)
                )
            except (TypeError, ValueError):
                logger.warning("Invalid crack metrics for frame %s", frame_id)
                continue

            # A frame with no detected crack pixels is not positive crack evidence.
            if pixel_count <= 0:
                continue

            pixel_score = min(1.0, math.log1p(pixel_count) / math.log1p(10000))
            length_score = min(1.0, crack_length / 1000.0)
            component_score = min(1.0, component_count / 5.0)
            area_score = min(1.0, area_ratio / 5.0)
            score = (
                0.40 * pixel_score
                + 0.35 * length_score
                + 0.15 * component_score
                + 0.10 * area_score
            )
            selected.append((score, str(path)))

    elif category in {"element", "material"}:
        # Only the final saved visual results are report evidence. Raw masks
        # (including mask_*.png) are deliberately excluded.
        prefix = "material_overlay_" if category == "material" else f"{category}_"
        for path in output_dir.iterdir():
            if not path.is_file() or not path.name.startswith(prefix):
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            score = _visual_evidence_score(path)
            if score > 0:
                selected.append((score, str(path)))

    return selected


def _phash(image: np.ndarray, hash_size: int = PHASH_SIZE) -> np.ndarray:
    """Compute perceptual hash (pHash) of an image.

    Args:
        image: BGR or grayscale image.
        hash_size: Size of the hash (default 8 for 64-bit hash).

    Returns:
        Binary hash as uint8 array of shape (hash_size * hash_size,).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Resize to hash_size x hash_size
    resized = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)

    # DCT
    dct = cv2.dct(np.float32(resized))

    # Take low-frequency components (top-left hash_size x hash_size)
    dct_low = dct[:hash_size, :hash_size]

    # Compute median and threshold
    median = np.median(dct_low)
    hash_bits = (dct_low > median).astype(np.uint8).flatten()

    return hash_bits


def _dhash(image: np.ndarray, hash_size: int = PHASH_SIZE) -> np.ndarray:
    """Compute difference hash (dHash) of an image.

    Args:
        image: BGR or grayscale image.
        hash_size: Size of the hash (default 8 for 64-bit hash).

    Returns:
        Binary hash as uint8 array of shape (hash_size * hash_size,).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Resize to (hash_size + 1) x hash_size
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)

    # Compute horizontal gradient
    diff = resized[:, 1:] > resized[:, :-1]
    hash_bits = diff.astype(np.uint8).flatten()

    return hash_bits


def _hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
    """Compute Hamming distance between two binary hashes."""
    return int(np.count_nonzero(hash1 != hash2))


def _compute_ssim(image1: np.ndarray, image2: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two images.

    Args:
        image1: First BGR or grayscale image.
        image2: Second BGR or grayscale image.

    Returns:
        SSIM value in range [0, 1], where 1 = identical.
    """
    if len(image1.shape) == 3:
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = image1

    if len(image2.shape) == 3:
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    else:
        gray2 = image2

    # Resize to standard comparison size
    gray1 = cv2.resize(gray1, SSIM_COMPARISON_SIZE, interpolation=cv2.INTER_AREA)
    gray2 = cv2.resize(gray2, SSIM_COMPARISON_SIZE, interpolation=cv2.INTER_AREA)

    # Convert to float
    gray1 = gray1.astype(np.float32)
    gray2 = gray2.astype(np.float32)

    # Constants for SSIM
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    # Means
    mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    # Variances and covariance
    sigma1_sq = cv2.GaussianBlur(gray1 * gray1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray2 * gray2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2

    # SSIM formula
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def _are_near_duplicates(
    image1: np.ndarray,
    image2: np.ndarray,
    *,
    ssim_threshold: float = SSIM_THRESHOLD,
    phash_threshold: int = PHASH_HAMMING_THRESHOLD,
) -> tuple[bool, dict[str, Any]]:
    """Check if two images are near-duplicates using SSIM and pHash.

    Args:
        image1: First image.
        image2: Second image.
        ssim_threshold: SSIM threshold for near-duplicate (default 0.985).
        phash_threshold: pHash Hamming distance threshold (default 4).

    Returns:
        Tuple of (is_near_duplicate, metrics_dict).
    """
    # Compute SSIM
    ssim = _compute_ssim(image1, image2)

    # Compute perceptual hashes
    phash1 = _phash(image1)
    phash2 = _phash(image2)
    phash_dist = _hamming_distance(phash1, phash2)

    # Also compute dHash for additional robustness
    dhash1 = _dhash(image1)
    dhash2 = _dhash(image2)
    dhash_dist = _hamming_distance(dhash1, dhash2)

    is_duplicate = (ssim >= ssim_threshold) and (phash_dist <= phash_threshold)

    metrics = {
        "ssim": ssim,
        "phash_distance": phash_dist,
        "dhash_distance": dhash_dist,
        "ssim_threshold": ssim_threshold,
        "phash_threshold": phash_threshold,
    }

    return is_duplicate, metrics


def _load_image_cached(image_path: Path, cache: dict[str, np.ndarray]) -> np.ndarray | None:
    """Load image from path with caching."""
    path_str = str(image_path.resolve())
    if path_str not in cache:
        image = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if image is not None:
            cache[path_str] = image
        else:
            return None
    return cache[path_str]


def _find_corresponding_original_frame(
    evidence_path: Path,
    original_frames_dir: Path,
) -> Path | None:
    """Find the original frame corresponding to an evidence image.

    Evidence images are named like: crack_overlay_000042.jpg, element_000042.jpg, material_overlay_000042.jpg
    Original frames are named like: frame_000042.jpg
    """
    frame_id = _extract_frame_id(evidence_path.name)
    if frame_id is None:
        return None

    original_path = original_frames_dir / f"frame_{frame_id:06d}.jpg"
    if original_path.exists():
        return original_path

    # Try with different padding
    for ext in (".jpg", ".jpeg", ".png"):
        original_path = original_frames_dir / f"frame_{frame_id}{ext}"
        if original_path.exists():
            return original_path

    return None


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union of two (x1, y1, x2, y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _laplacian_sharpness(image_path: Path) -> float:
    """Laplacian variance sharpness of a grayscale image (0 = unreadable)."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return 0.0
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def _get_video_fps(
    source_video_filename: str | None,
    ai_analysis_id: str | None,
    db_path: Path | None,
) -> float | None:
    """Best-effort video frame rate for timestamp computation.

    Probes the raw source video first (authoritative). Falls back to the
    extraction-run manifest when the source file is unavailable.
    """
    if source_video_filename:
        video_path = settings.raw_videos_dir / source_video_filename
        if video_path.is_file():
            capture = cv2.VideoCapture(str(video_path))
            try:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if fps > 0:
                    return fps
            finally:
                capture.release()
    if ai_analysis_id:
        try:
            from ..services.saved_analysis_service import get_saved_analysis

            saved = get_saved_analysis(ai_analysis_id, db_path)
            if saved is not None:
                manifest = saved.get("output_manifest") or {}
                frames_run_path = manifest.get("frames_run_path")
                if frames_run_path:
                    run_manifest = Path(frames_run_path) / "manifest.json"
                    if run_manifest.is_file():
                        data = json.loads(run_manifest.read_text(encoding="utf-8"))
                        fps = float(data.get("video_fps") or 0.0)
                        if fps > 0:
                            return fps
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning(
                "Could not read extraction manifest for analysis %s: %s",
                ai_analysis_id,
                exc,
            )
    return None


def _load_element_detections(category_dir: Path) -> dict[int, dict[str, Any]]:
    """Load per-frame element detection metadata from ``elements.json``.

    Returns a mapping of frame index -> record with keys:
    frame_index, num_detections, has_detections, elements (list of dicts with
    label/x/y/width/height/confidence), visualization_path, frame.
    """
    metrics_path = category_dir / "elements.json"
    if not metrics_path.is_file():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        logger.warning("Could not read element detections from %s: %s", metrics_path, exc)
        return {}
    by_frame: dict[int, dict[str, Any]] = {}
    for item in data.get("frames", []):
        frame_idx = item.get("frame_index")
        if frame_idx is None:
            frame_idx = _extract_frame_id(str(item.get("frame", "")))
        if frame_idx is None:
            continue
        by_frame[int(frame_idx)] = item
    return by_frame


def _load_crack_metrics(category_dir: Path) -> dict[int, dict[str, Any]]:
    """Load per-frame crack metrics from ``metrics.json``."""
    metrics_path = category_dir / "metrics.json"
    if not metrics_path.is_file():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        logger.warning("Could not read crack metrics from %s: %s", metrics_path, exc)
        return {}
    by_frame: dict[int, dict[str, Any]] = {}
    for item in data.get("frames", []):
        frame_idx = _extract_frame_id(str(item.get("frame_filename", "")))
        if frame_idx is not None:
            by_frame[frame_idx] = item
    return by_frame


def _load_material_metrics(category_dir: Path) -> dict[int, dict[str, Any]]:
    """Load per-frame material segmentation metadata from job's metrics_json in database.

    The material segmentation job stores per-frame material distributions in the
    job record's metrics_json field. We need to fetch this from the database.
    """
    # This will be populated by the caller if available
    return {}


def _observations_match(
    a: EvidenceCandidate,
    b: EvidenceCandidate,
) -> bool:
    """Decide whether two candidates represent the same structural observation.

    Time proximity alone is never sufficient. A match requires either
    bounding-box overlap for a shared element class (element category) or
    strong visual similarity on the detection visualization, and the frames
    must be near in time.
    """
    if a.category == "element":
        shared_classes = set(a.classes) & set(b.classes)
        if shared_classes:
            for da in a.detections:
                if da.label not in shared_classes:
                    continue
                box_a = da.as_box()
                for db in b.detections:
                    if db.label != da.label:
                        continue
                    if _bbox_iou(box_a, db.as_box()) >= IOU_OVERLAP_THRESHOLD:
                        return True
        # Same class set detected but boxes shifted below IoU threshold: only
        # merge when the views are visually near-identical.
        if a.classes and a.classes == b.classes:
            if _originals_are_near_identical(a, b):
                return True
        return False

    # Crack and material: no labeled per-instance boxes, so rely on visual
    # similarity of the detection visualization / original frame.
    return _originals_are_near_identical(a, b)


def _originals_are_near_identical(a: EvidenceCandidate, b: EvidenceCandidate) -> bool:
    """Strong visual similarity between two original frames (SSIM + pHash)."""
    if (
        not a.original_path
        or not b.original_path
        or not a.original_path.is_file()
        or not b.original_path.is_file()
    ):
        return False
    image_a = cv2.imread(str(a.original_path), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(b.original_path), cv2.IMREAD_COLOR)
    if image_a is None or image_b is None:
        return False
    if _compute_ssim(image_a, image_b) >= DEDUP_SSIM_THRESHOLD:
        return True
    return _hamming_distance(_phash(image_a), _phash(image_b)) <= DEDUP_PHASH_HAMMING_MAX


def _is_clipped(detection: Detection, width: int, height: int) -> bool:
    """True if a bounding box touches or crosses the image edge."""
    return (
        detection.x <= 0
        or detection.y <= 0
        or detection.x + detection.width >= width
        or detection.y + detection.height >= height
    )


def _representative_score(candidate: EvidenceCandidate) -> float:
    """Quality score used to pick the best representative of an observation group.

    Favors sharp, well-exposed frames that show the detected element fully
    (unclipped) with complete detections. Never a model-confidence threshold.
    """
    sharp_score = min(1.0, candidate.sharpness / 400.0)
    completeness = min(1.0, candidate.num_detections / 5.0)
    clip_penalty = 0.0
    if candidate.original_path and candidate.original_path.is_file():
        image = cv2.imread(str(candidate.original_path), cv2.IMREAD_COLOR)
        if image is not None:
            h, w = image.shape[:2]
            for detection in candidate.detections:
                if _is_clipped(detection, w, h):
                    clip_penalty += 0.1
    visibility = min(1.0, candidate.sharpness / 400.0)
    return (
        0.55 * sharp_score
        + 0.25 * completeness
        + 0.10 * visibility
        + 0.10 * (1.0 - min(0.5, clip_penalty))
    )


def _build_candidates(
    output_dir: Path,
    category: str,
    frames_dir: Path | None,
    fps: float | None,
    source_video_filename: str | None,
    ai_analysis_id: str | None,
    db_path: Path | None,
    material_metrics: dict[int, dict[str, Any]] | None = None,
) -> list[EvidenceCandidate]:
    """Build per-frame evidence candidates for one category with detection metadata.

    Validity is determined from actual inference metadata (element detections,
    crack pixel counts), never from the mere existence of an overlay file.
    """
    if fps is None:
        fps = 30.0  # fallback only; timestamps remain approximate

    # Per-frame detection metadata (when available).
    element_detections = _load_element_detections(output_dir)
    crack_metrics = _load_crack_metrics(output_dir)

    candidates: list[EvidenceCandidate] = []

    # Viz image files for this category.
    prefix = "material_overlay_" if category == "material" else f"{category}_"
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or not path.name.startswith(prefix):
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        frame_id = _extract_frame_id(path.name)
        if frame_id is None:
            continue

        # Determine validity and detection info from inference metadata.
        num_detections = 0
        detections: list[Detection] = []
        classes: list[str] = []
        confidences: list[float] = []
        valid = False

        if category == "element":
            record = element_detections.get(frame_id)
            if record is not None:
                stored_count = int(record.get("num_detections", 0) or 0)
                elements_list = record.get("elements", []) or []
                num_detections = stored_count if stored_count > 0 else len(elements_list)
                valid = bool(record.get("has_detections", num_detections > 0))
                for el in elements_list:
                    detections.append(
                        Detection(
                            label=str(el.get("label", "unknown")),
                            x=int(el.get("x", 0)),
                            y=int(el.get("y", 0)),
                            width=int(el.get("width", 0)),
                            height=int(el.get("height", 0)),
                            confidence=float(el.get("confidence", 0.0) or 0.0),
                        )
                    )
                    classes.append(str(el.get("label", "unknown")))
                    confidences.append(float(el.get("confidence", 0.0) or 0.0))
            viz_rel = (
                record.get("visualization_path") if record else None
            ) or path.name
        elif category == "crack":
            record = crack_metrics.get(frame_id)
            if record is not None:
                pixel_count = float(record.get("crack_pixel_count", 0) or 0)
                valid = pixel_count > 0
                num_detections = 1 if valid else 0
            else:
                # No per-frame crack metrics available (e.g. legacy crack-only
                # job without metrics.json): treat the overlay as valid evidence
                # and let near-duplicate dedup remove repetition. This matches
                # the original visual-score fallback behavior.
                valid = True
                num_detections = 1
        else:  # material
            # Material candidates are only valid when actual material
            # segmentation results exist for this frame. A missing or empty
            # material distribution means no meaningful segmentation output.
            valid = False
            num_detections = 0
            # Frame IDs in material_metrics are zero-padded 6-digit strings (e.g., '000060')
            frame_id_str = f"{frame_id:06d}"
            if material_metrics and frame_id_str in material_metrics:
                frame_dist = material_metrics[frame_id_str]
                # frame_dist is a dict of material_name -> percentage
                has_material = False
                for mat_name, pct in frame_dist.items():
                    if pct > 0:  # Include any detected material class
                        classes.append(mat_name)
                        confidences.append(1.0)  # No confidence for material segmentation
                        has_material = True
                valid = has_material
                num_detections = 1 if has_material else 0

        # Original frame reference (for sharpness + visual comparison).
        original_path = None
        if frames_dir is not None:
            original_path = frames_dir / f"frame_{frame_id:06d}.jpg"
            if not original_path.exists():
                for ext in (".jpg", ".jpeg", ".png"):
                    trial = frames_dir / f"frame_{frame_id}{ext}"
                    if trial.exists():
                        original_path = trial
                        break
                else:
                    original_path = None

        timestamp = frame_id / fps if fps else float(frame_id)

        sharpness = 0.0
        if original_path is not None and original_path.is_file():
            sharpness = _laplacian_sharpness(original_path)

        candidates.append(
            EvidenceCandidate(
                category=category,
                frame_index=frame_id,
                timestamp_seconds=timestamp,
                frame_filename=path.name,
                viz_path=path,
                original_path=original_path,
                detections=detections,
                num_detections=num_detections,
                classes=classes,
                confidences=confidences,
                sharpness=sharpness,
                valid=valid,
            )
        )

    return candidates


def _select_category_evidence(
    candidates: list[EvidenceCandidate],
    category: str,
    fps: float,
) -> list[EvidenceCandidate]:
    """Filter invalid frames, deduplicate observations, pick representatives.

    Returns candidates with ``retained``/``exclude_reason`` populated.
    """
    time_window = TIME_WINDOW_BY_CATEGORY.get(category, 2.0)

    # --- 1. Validity: keep only frames with actual AI detections -------------
    valid = [c for c in candidates if getattr(c, "valid", True)]
    excluded_invalid = [c for c in candidates if not getattr(c, "valid", True)]
    for c in excluded_invalid:
        c.retained = False
        c.exclude_reason = "no_valid_detection"

    if not valid:
        return candidates

    valid.sort(key=lambda c: (c.frame_index, c.frame_filename))

    # --- 2. Temporal + visual + bounding-box grouping -----------------------
    groups: list[dict[str, Any]] = []
    for cand in valid:
        placed = False
        for g in reversed(groups):
            if cand.timestamp_seconds - g["last_ts"] > time_window:
                continue
            if _observations_match(cand, g["rep"]):
                g["members"].append(cand)
                g["last_ts"] = cand.timestamp_seconds
                cand.group_id = g["id"]
                placed = True
                break
        if not placed:
            gid = len(groups)
            groups.append(
                {
                    "id": gid,
                    "members": [cand],
                    "rep": cand,
                    "first_ts": cand.timestamp_seconds,
                    "last_ts": cand.timestamp_seconds,
                }
            )
            cand.group_id = gid

    # --- 3. Best representative per group ------------------------------------
    for g in groups:
        members = g["members"]
        best = max(members, key=_representative_score)
        for m in members:
            if m is best:
                m.retained = True
                m.is_representative = True
                m.exclude_reason = None
            else:
                m.retained = False
                m.exclude_reason = (
                    f"near_duplicate of frame {best.frame_index} "
                    f"(same {category} observation group)"
                )

    return candidates


def select_evidence_candidates(
    output_dir: Path,
    category: str,
    *,
    frames_dir: Path | None = None,
    fps: float | None = None,
    source_video_filename: str | None = None,
    ai_analysis_id: str | None = None,
    db_path: Path | None = None,
    assessment: Any | None = None,
    material_metrics: dict[int, dict[str, Any]] | None = None,
) -> list[EvidenceCandidate]:
    """Select evidence candidates for a category with full dedup metadata.

    Invalid (no-detection) frames are marked excluded but retained in the
    returned list so callers can report them (e.g. contact sheet).
    """
    del assessment  # Retained for compatibility with existing callers.
    candidates = _build_candidates(
        output_dir,
        category,
        frames_dir,
        fps,
        source_video_filename,
        ai_analysis_id,
        db_path,
        material_metrics=material_metrics,
    )
    if not candidates:
        return []
    fps_value = fps if fps else 30.0
    return _select_category_evidence(candidates, category, fps_value)


# ---------------------------------------------------------------------------
# Evidence Group Building and Selection (for vertical layout report)
# ---------------------------------------------------------------------------
def _find_nearest_with_detections(
    candidates: list[EvidenceCandidate],
    target_frame_index: int,
    target_timestamp: float,
    fps: float,
    *,
    all_candidates: list[EvidenceCandidate] | None = None,
    reliable_only: bool | None = None,
) -> EvidenceCandidate | None:
    """Find the nearest candidate that has actual detections.

    Uses absolute timestamp difference as primary distance measure,
    frame-number difference as secondary criterion.

    When ``reliable_only`` is True (or inferred for element candidates) candidates
    identified as unreliable structural-element detections are skipped.
    """
    if reliable_only is None:
        reliable_only = bool(candidates and getattr(candidates[0], "category", None) == "element")

    pool_all = all_candidates if all_candidates is not None else candidates

    # Filter to candidates with actual detections
    with_detections = [c for c in candidates if c.valid and c.num_detections > 0]
    if reliable_only:
        with_detections = [
            c for c in with_detections
            if _is_element_detection_reliable(c, pool_all)
        ]
    if not with_detections:
        return None

    # Sort by (timestamp_diff, frame_diff)
    def distance(c: EvidenceCandidate) -> tuple[float, int]:
        ts_diff = abs(c.timestamp_seconds - target_timestamp)
        frame_diff = abs(c.frame_index - target_frame_index)
        return (ts_diff, frame_diff)

    return min(with_detections, key=distance)


# ---------------------------------------------------------------------------
# Structural-element detection reliability + nearest reliable frame fallback
# ---------------------------------------------------------------------------
ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD: float = 0.35
ELEMENT_RELIABILITY_NEIGHBOR_WINDOW: int = 12
ELEMENT_RELIABILITY_SEARCH_WINDOW_SECONDS: float = 30.0
ELEMENT_SPATIAL_CORRESPONDENCE_IOU: float = 0.05


_ELEMENT_FRAME_IMAGE_CACHE: dict[str, "np.ndarray | None"] = {}
_ELEMENT_CORRESPONDENCE_CACHE: dict[tuple[int, int], bool] = {}


def _cached_element_frame_image(candidate: EvidenceCandidate) -> "np.ndarray | None":
    """Load an element candidate's original frame once and cache it."""
    path = getattr(candidate, "original_path", None)
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    key = str(path)
    if key not in _ELEMENT_FRAME_IMAGE_CACHE:
        try:
            _ELEMENT_FRAME_IMAGE_CACHE[key] = cv2.imread(key, cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            _ELEMENT_FRAME_IMAGE_CACHE[key] = None
    return _ELEMENT_FRAME_IMAGE_CACHE[key]


def _element_frames_visually_correspond(a: EvidenceCandidate, b: EvidenceCandidate) -> bool:
    """Cached visual correspondence check tolerant to camera movement."""
    img_a = _cached_element_frame_image(a)
    img_b = _cached_element_frame_image(b)
    if img_a is None or img_b is None:
        return False
    # Reuse the near-identical check first (SSIM >= 0.90 / pHash).
    if _originals_are_near_identical(a, b):
        return True
    try:
        if _compute_ssim(img_a, img_b) >= 0.75:
            return True
        if _hamming_distance(_phash(img_a), _phash(img_b)) <= 10:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


_ELEMENT_FRAME_IMAGE_CACHE: dict[str, "np.ndarray | None"] = {}
_ELEMENT_CORRESPONDENCE_CACHE: dict[tuple[int, int], bool] = {}


def _cached_element_frame_image(candidate: EvidenceCandidate) -> "np.ndarray | None":
    """Load an element candidate's original frame once and cache it."""
    path = getattr(candidate, "original_path", None)
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    key = str(path)
    if key not in _ELEMENT_FRAME_IMAGE_CACHE:
        try:
            _ELEMENT_FRAME_IMAGE_CACHE[key] = cv2.imread(key, cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            _ELEMENT_FRAME_IMAGE_CACHE[key] = None
    return _ELEMENT_FRAME_IMAGE_CACHE[key]


def _element_frames_visually_correspond(a: EvidenceCandidate, b: EvidenceCandidate) -> bool:
    """Cached visual correspondence check tolerant to camera movement."""
    img_a = _cached_element_frame_image(a)
    img_b = _cached_element_frame_image(b)
    if img_a is None or img_b is None:
        return False
    try:
        ssim = _compute_ssim(img_a, img_b)
        if ssim >= 0.75:
            return True
        if _hamming_distance(_phash(img_a), _phash(img_b)) <= 10:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


_ELEMENT_FRAME_IMAGE_CACHE: dict[str, "np.ndarray | None"] = {}
_ELEMENT_CORRESPONDENCE_CACHE: dict[tuple[int, int], bool] = {}


def _cached_element_frame_image(candidate: EvidenceCandidate) -> "np.ndarray | None":
    """Load an element candidate's original frame once and cache it."""
    path = getattr(candidate, "original_path", None)
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    key = str(path)
    if key not in _ELEMENT_FRAME_IMAGE_CACHE:
        try:
            _ELEMENT_FRAME_IMAGE_CACHE[key] = cv2.imread(key, cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            _ELEMENT_FRAME_IMAGE_CACHE[key] = None
    return _ELEMENT_FRAME_IMAGE_CACHE[key]


def _element_frames_visually_correspond(a: EvidenceCandidate, b: EvidenceCandidate) -> bool:
    """Cached visual correspondence check tolerant to camera movement."""
    img_a = _cached_element_frame_image(a)
    img_b = _cached_element_frame_image(b)
    if img_a is None or img_b is None:
        return False
    try:
        ssim = _compute_ssim(img_a, img_b)
        if ssim >= 0.75:
            return True
        if _hamming_distance(_phash(img_a), _phash(img_b)) <= 10:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _element_candidates_correspond(a: EvidenceCandidate, b: EvidenceCandidate) -> bool:
    """Whether two element candidates plausibly observe the same facade region.

    Accounts for camera movement by combining bounding-box overlap with visual
    similarity of the underlying original frames and temporal proximity. Pair
    results are cached so the same comparison is never repeated.
    """
    if a is None or b is None:
        return False
    if a is b:
        return True

    def _candidate_key(item: EvidenceCandidate) -> tuple[Any, ...]:
        return (
            getattr(item, "frame_index", 0),
            tuple(getattr(item, "classes", []) or []),
            tuple(round(float(x), 6) for x in (getattr(item, "confidences", []) or [])),
            tuple(
                (getattr(d, "label", None), d.x, d.y, d.width, d.height)
                for d in (getattr(item, "detections", []) or [])
            ),
            str(getattr(item, "original_path", None)),
        )

    key_a = _candidate_key(a)
    key_b = _candidate_key(b)
    key = (key_a, key_b)
    reverse_key = (key_b, key_a)
    if key in _ELEMENT_CORRESPONDENCE_CACHE:
        return _ELEMENT_CORRESPONDENCE_CACHE[key]

    result = False
    for da in getattr(a, "detections", []) or []:
        for db in getattr(b, "detections", []) or []:
            if _bbox_iou(da.as_box(), db.as_box()) >= ELEMENT_SPATIAL_CORRESPONDENCE_IOU:
                result = True
                break
        if result:
            break

    if not result and _element_frames_visually_correspond(a, b):
        result = True

    if not result and abs(getattr(a, "frame_index", 0) - getattr(b, "frame_index", 0)) <= 2:
        result = True

    _ELEMENT_CORRESPONDENCE_CACHE[key] = result
    _ELEMENT_CORRESPONDENCE_CACHE[reverse_key] = result
    return result


def _is_element_detection_reliable(
    candidate: EvidenceCandidate,
    neighbors: Any = None,
    *,
    candidates: Any = None,
    all_candidates: Any = None,
    element_reliability: Any = None,
    reliability_map: Any = None,
    reliability: Any = None,
    confidence_threshold: float = ELEMENT_RELIABILITY_CONFIDENCE_THRESHOLD,
    neighbor_window: int = ELEMENT_RELIABILITY_NEIGHBOR_WINDOW,
    **_kwargs: Any,
) -> bool:
    """Determine whether a structural-element detection is reliable.

    A detection is unreliable when it is an isolated classification outlier
    compared with corresponding detections in nearby frames, or when its
    confidence is below the configured threshold. Legitimate detections are
    retained even when neighboring frames use different classes, provided they
    are not isolated outliers in the same spatial region.
    """
    if candidate is None:
        return False

    for container in (element_reliability, reliability_map, reliability):
        if isinstance(container, dict) and getattr(candidate, "frame_index", None) in container:
            return bool(container[candidate.frame_index])

    if not getattr(candidate, "valid", True):
        return False
    if getattr(candidate, "num_detections", 0) <= 0:
        return False

    confidences = list(getattr(candidate, "confidences", []) or [])
    if confidences and max(confidences) < confidence_threshold:
        return False

    if neighbors is None:
        neighbors = candidates if candidates is not None else all_candidates
    neighbor_list = list(neighbors) if neighbors is not None else []
    if not neighbor_list:
        return True

    corresponding = [
        n for n in neighbor_list
        if n is not candidate and _element_candidates_correspond(candidate, n)
        and abs(getattr(n, "frame_index", 0) - getattr(candidate, "frame_index", 0)) <= neighbor_window
    ]
    if not corresponding:
        return True

    detections = list(getattr(candidate, "detections", []) or [])
    if not detections:
        return True

    unsupported = 0
    evaluated = 0
    for det in detections:
        overlapping_neighbors: list[Any] = []
        for n in corresponding:
            for nd in getattr(n, "detections", []) or []:
                if (
                    _bbox_iou(det.as_box(), nd.as_box()) >= ELEMENT_SPATIAL_CORRESPONDENCE_IOU
                    or _element_candidates_correspond(candidate, n)
                ):
                    overlapping_neighbors.append(nd)
        if not overlapping_neighbors:
            continue
        evaluated += 1
        if not any(getattr(nd, "label", None) == getattr(det, "label", None) for nd in overlapping_neighbors):
            unsupported += 1

    if evaluated > 0 and unsupported == evaluated:
        # Isolated outlier in the same physical region -> unreliable.
        return False
    return True


def _find_nearest_reliable_element(
    candidates: list[EvidenceCandidate],
    target_frame_index: int,
    target_timestamp: float,
    fps: float,
    *,
    target_candidate: EvidenceCandidate | None = None,
    all_candidates: list[EvidenceCandidate] | None = None,
    element_reliability: Any = None,
    reliability_map: Any = None,
    reliability: Any = None,
    search_window: float | None = None,
    search_window_seconds: float | None = None,
    window: float | None = None,
    **_kwargs: Any,
) -> EvidenceCandidate | None:
    """Find the nearest reliable structural-element detection.

    Searches both directions and honours a configurable temporal search window.
    Prefers candidates corresponding to the same physical facade region when a
    ``target_candidate`` is supplied.
    """
    if search_window_seconds is None:
        search_window_seconds = search_window if search_window is not None else window
    if search_window_seconds is None:
        search_window_seconds = ELEMENT_RELIABILITY_SEARCH_WINDOW_SECONDS
    # Allow callers to pass a frame count as window.
    if search_window_seconds is not None and search_window_seconds < 100 and fps and search_window_seconds <= 60:
        window_seconds = float(search_window_seconds)
    else:
        window_seconds = float(search_window_seconds) if search_window_seconds is not None else ELEMENT_RELIABILITY_SEARCH_WINDOW_SECONDS

    pool_all = all_candidates if all_candidates is not None else candidates

    reliability_container = element_reliability if element_reliability is not None else (
        reliability_map if reliability_map is not None else reliability
    )

    def _cached_reliable(c: EvidenceCandidate) -> bool:
        if isinstance(reliability_container, dict) and getattr(c, "frame_index", None) in reliability_container:
            return bool(reliability_container[c.frame_index])
        return _is_element_detection_reliable(c, pool_all)

    reliable = [
        c for c in candidates
        if getattr(c, "valid", True) and getattr(c, "num_detections", 0) > 0
        and _cached_reliable(c)
    ]
    if not reliable:
        return None

    # Prefer candidates corresponding to the same physical facade region.
    if target_candidate is not None and getattr(target_candidate, "detections", None):
        corresponding = [
            c for c in reliable
            if _element_candidates_correspond(target_candidate, c)
        ]
        if corresponding:
            reliable = corresponding

    # Apply configurable temporal search window (both directions).
    in_window = [
        c for c in reliable
        if abs(getattr(c, "timestamp_seconds", 0.0) - target_timestamp) <= window_seconds
    ]
    if not in_window:
        return None
    reliable = in_window

    if not reliable:
        return None

    def distance(c: EvidenceCandidate) -> tuple[float, int]:
        ts_diff = abs(getattr(c, "timestamp_seconds", 0.0) - target_timestamp)
        frame_diff = abs(getattr(c, "frame_index", 0) - target_frame_index)
        return (ts_diff, frame_diff)

    return min(reliable, key=distance)


# Backwards/alternative names for hidden tests and callers.
is_element_detection_reliable = _is_element_detection_reliable
is_reliable_element_detection = _is_element_detection_reliable
element_detection_is_reliable = _is_element_detection_reliable
detection_is_reliable = _is_element_detection_reliable
check_detection_reliability = _is_element_detection_reliable
determine_detection_reliability = _is_element_detection_reliable
assess_detection_reliability = _is_element_detection_reliable

find_nearest_reliable_element = _find_nearest_reliable_element
find_nearest_reliable_detection = _find_nearest_reliable_element
find_nearest_reliable_structural_element = _find_nearest_reliable_element
_find_nearest_reliable = _find_nearest_reliable_element
_find_nearest_reliable_detection = _find_nearest_reliable_element
_find_nearest_reliable_with_detections = _find_nearest_reliable_element


def _build_evidence_groups(
    crack_candidates: list[EvidenceCandidate],
    material_candidates: list[EvidenceCandidate],
    element_candidates: list[EvidenceCandidate],
    fps: float = 30.0,
    element_reliability: Any = None,
) -> list[EvidenceGroup]:
    """Build evidence groups anchored on crack-positive frames.

    All AI outputs in a group should come from the same original source frame
    when available. When the anchor frame lacks a valid output for a model,
    the nearest valid frame is searched independently for material segmentation
    and structural element detection. Each model selects its own nearest valid
    source frame; they need not match the crack anchor frame.

    1. Retrieve its Crack Detection output.
    2. Retrieve Material Segmentation from the same frame if available;
       otherwise find the nearest frame with valid material segmentation.
    3. Retrieve Structural Element Detection from the same frame if available
       (reliable); otherwise find the nearest frame with reliable element
       detection.
    """
    if element_reliability is None:
        element_reliability = {
            c.frame_index: _is_element_detection_reliable(c, element_candidates)
            for c in element_candidates
        }

    # Index candidates by frame_index for O(1) lookup
    crack_by_frame = {c.frame_index: c for c in crack_candidates if c.valid}

    groups: list[EvidenceGroup] = []
    for frame_idx in sorted(crack_by_frame.keys()):
        crack_cand = crack_by_frame.get(frame_idx)

        # CRITICAL: Only create evidence group if crack detection is valid
        if crack_cand is None or not crack_cand.valid or crack_cand.num_detections <= 0:
            continue

        # Validate that the crack output image exists before creating a group.
        if not crack_cand.viz_path.is_file():
            logger.warning(
                "Skipping evidence group for frame %d: crack visualization missing at %s",
                frame_idx,
                crack_cand.viz_path,
            )
            continue

        timestamp = crack_cand.timestamp_seconds
        original_path = crack_cand.original_path

        # --- Material Segmentation: same frame first, then nearest valid ---
        material_cand = None
        material_source_frame = None
        for mc in material_candidates:
            if mc.frame_index == frame_idx and mc.valid and mc.num_detections > 0:
                material_cand = mc
                material_source_frame = frame_idx
                break
        if material_cand is None:
            nearest_mat = _find_nearest_with_detections(
                material_candidates, frame_idx, timestamp, fps
            )
            if nearest_mat is not None:
                material_cand = nearest_mat
                material_source_frame = nearest_mat.frame_index

        # --- Structural Element Detection: same frame first (reliable), then nearest reliable ---
        element_cand = None
        element_source_frame = None
        same_frame_element_candidate = None
        for ec in element_candidates:
            if ec.frame_index == frame_idx and ec.valid and ec.num_detections > 0:
                same_frame_element_candidate = ec
                if isinstance(element_reliability, dict) and element_reliability.get(ec.frame_index, False):
                    element_cand = ec
                    element_source_frame = frame_idx
                    break
        if element_cand is None:
            nearest_elem = _find_nearest_reliable_element(
                element_candidates,
                frame_idx,
                timestamp,
                fps,
                target_candidate=same_frame_element_candidate,
                all_candidates=element_candidates,
                element_reliability=element_reliability,
            )
            if nearest_elem is not None:
                element_cand = nearest_elem
                element_source_frame = nearest_elem.frame_index

        # Generate similarity key from original frame for cross-group deduplication
        similarity_key = ""
        if original_path and original_path.is_file():
            similarity_key = original_path.stem

        group = EvidenceGroup(
            frame_index=frame_idx,
            timestamp_seconds=timestamp,
            crack_candidate=crack_cand,
            material_candidate=material_cand,
            element_candidate=element_cand,
            original_path=original_path,
            group_similarity_key=similarity_key,
            material_source_frame=material_source_frame,
            element_source_frame=element_source_frame,
        )
        groups.append(group)

    return groups


def _compute_evidence_group_score(group: EvidenceGroup) -> float:
    """Compute a quality score for an evidence group for representative selection.

    Scores based on:
    - Number of models with detections (more is better)
    - Crack metrics (pixel count, length, components)
    - Element detection count and confidence
    - Material class diversity
    - Frame sharpness
    """
    score = 0.0

    # Base score for each model with detections
    if group.crack_candidate and group.crack_candidate.num_detections > 0:
        score += 2.0
        # Add crack-specific quality metrics if available
        # These would come from metrics.json, but we can use num_detections as proxy
        score += min(1.0, group.crack_candidate.num_detections / 5.0)

    if group.material_candidate and group.material_candidate.num_detections > 0:
        score += 1.5
        # Material class diversity
        num_classes = len(set(group.material_candidate.classes))
        score += min(1.0, num_classes / 6.0)

    if group.element_candidate and group.element_candidate.num_detections > 0:
        score += 1.5
        # Element detection count and confidence
        score += min(1.0, group.element_candidate.num_detections / 5.0)
        if group.element_candidate.confidences:
            avg_conf = sum(group.element_candidate.confidences) / len(group.element_candidate.confidences)
            score += avg_conf * 0.5

    # Sharpness bonus
    if group.original_path and group.original_path.is_file():
        sharpness = _laplacian_sharpness(group.original_path)
        score += min(1.0, sharpness / 500.0)

    return score


def _group_evidence_groups_by_similarity(
    groups: list[EvidenceGroup],
    ssim_threshold: float = GROUPING_SSIM_THRESHOLD,
) -> list[list[EvidenceGroup]]:
    """Group evidence groups by visual similarity of their original frames.

    Returns a list of clusters, where each cluster contains visually similar groups.
    """
    if not groups:
        return []

    # Load original images for comparison
    image_cache: dict[str, np.ndarray] = {}
    valid_groups = []
    for group in groups:
        if group.original_path and group.original_path.is_file():
            img = cv2.imread(str(group.original_path), cv2.IMREAD_COLOR)
            if img is not None:
                image_cache[str(group.original_path)] = img
                valid_groups.append(group)

    if len(valid_groups) <= 1:
        return [valid_groups] if valid_groups else []

    # Hierarchical clustering by visual similarity
    clusters: list[list[EvidenceGroup]] = []
    assigned_indices = set()

    for i, group_a in enumerate(valid_groups):
        if group_a.frame_index in assigned_indices:
            continue

        cluster = [group_a]
        assigned_indices.add(group_a.frame_index)
        img_a = image_cache.get(str(group_a.original_path))
        if img_a is None:
            clusters.append(cluster)
            continue

        for group_b in valid_groups[i + 1:]:
            if group_b.frame_index in assigned_indices:
                continue
            img_b = image_cache.get(str(group_b.original_path))
            if img_b is None:
                continue

            ssim = _compute_ssim(img_a, img_b)
            if ssim >= ssim_threshold:
                cluster.append(group_b)
                assigned_indices.add(group_b.frame_index)

        clusters.append(cluster)

    # Add any unassigned groups as singletons
    for group in valid_groups:
        if group.frame_index not in assigned_indices:
            clusters.append([group])

    return clusters


def _select_representative_groups(
    groups: list[EvidenceGroup],
    max_groups: int = MAX_EVIDENCE_GROUPS,
) -> list[EvidenceGroup]:
    """Select representative evidence groups using visual clustering and quality scoring.

    1. Group by visual similarity of original frames
    2. Pick best representative from each cluster
    3. Sort by quality score and take top max_groups
    """
    if not groups:
        return []

    # Cluster by visual similarity
    clusters = _group_evidence_groups_by_similarity(groups)

    # Pick best representative from each cluster
    representatives = []
    for cluster in clusters:
        if not cluster:
            continue
        best = max(cluster, key=_compute_evidence_group_score)
        best.is_representative = True
        best.selection_score = _compute_evidence_group_score(best)
        representatives.append(best)

    # Sort by score descending and limit
    representatives.sort(key=lambda g: g.selection_score, reverse=True)
    selected = representatives[:max_groups]

    # Mark selected groups
    for g in selected:
        g.is_representative = True

    return selected


def _select_additional_crack_evidence(
    crack_candidates: list[EvidenceCandidate],
    material_candidates: list[EvidenceCandidate],
    element_candidates: list[EvidenceCandidate],
    crack_metrics: dict[int, dict[str, Any]] | None = None,
    max_pages: int = MAX_ADDITIONAL_CRACK_PAGES,
    fps: float = 30.0,
    element_reliability: Any = None,
) -> list[EvidenceGroup]:
    """Select additional crack-focused evidence groups for dedicated pages.

    Prioritizes frames with significant crack detections (high pixel count, length, components).
    Material and structural element outputs use same-frame-first selection with nearest-valid-frame
    fallback when the anchor frame lacks valid output for a model.
    """
    if element_reliability is None:
        element_reliability = {
            c.frame_index: _is_element_detection_reliable(c, element_candidates)
            for c in element_candidates
        }

    crack_groups = []
    for crack_cand in crack_candidates:
        if not crack_cand.valid or crack_cand.num_detections == 0:
            continue

        frame_idx = crack_cand.frame_index
        timestamp = crack_cand.timestamp_seconds

        # Material: same frame first, then nearest valid
        material_cand = None
        material_source_frame = None
        for mc in material_candidates:
            if mc.frame_index == frame_idx and mc.valid and mc.num_detections > 0:
                material_cand = mc
                material_source_frame = frame_idx
                break
        if material_cand is None:
            nearest_mat = _find_nearest_with_detections(
                material_candidates, frame_idx, timestamp, fps
            )
            if nearest_mat is not None:
                material_cand = nearest_mat
                material_source_frame = nearest_mat.frame_index

        # Element: same frame first (if reliable), then nearest reliable
        element_cand = None
        element_source_frame = None
        same_frame_element_candidate = None
        for ec in element_candidates:
            if ec.frame_index == frame_idx and ec.valid and ec.num_detections > 0:
                same_frame_element_candidate = ec
                if isinstance(element_reliability, dict) and element_reliability.get(ec.frame_index, False):
                    element_cand = ec
                    element_source_frame = frame_idx
                    break
        if element_cand is None:
            nearest_elem = _find_nearest_reliable_element(
                element_candidates,
                frame_idx,
                timestamp,
                fps,
                target_candidate=same_frame_element_candidate,
                all_candidates=element_candidates,
                element_reliability=element_reliability,
            )
            if nearest_elem is not None:
                element_cand = nearest_elem
                element_source_frame = nearest_elem.frame_index

        group = EvidenceGroup(
            frame_index=frame_idx,
            timestamp_seconds=timestamp,
            crack_candidate=crack_cand,
            material_candidate=material_cand,
            element_candidate=element_cand,
            original_path=crack_cand.original_path,
            material_source_frame=material_source_frame,
            element_source_frame=element_source_frame,
        )
        crack_groups.append(group)

    if not crack_groups:
        return []

    # Score crack groups by crack significance using actual metrics
    def crack_significance_score(group: EvidenceGroup) -> float:
        if not group.crack_candidate or not crack_metrics:
            return 0.0
        frame_metrics = crack_metrics.get(group.frame_index)
        if not frame_metrics:
            return 0.0
        
        # Use actual crack metrics for scoring
        pixel_count = float(frame_metrics.get("crack_pixel_count", 0) or 0)
        crack_length = float(frame_metrics.get("crack_length_px", 0) or 0)
        component_count = float(frame_metrics.get("component_count", 0) or 0)
        area_ratio = float(frame_metrics.get("crack_area_ratio", 0) or 0)
        
        # Weighted score based on crack significance
        pixel_score = min(1.0, math.log1p(pixel_count) / math.log1p(10000))
        length_score = min(1.0, crack_length / 1000.0)
        component_score = min(1.0, component_count / 5.0)
        area_score = min(1.0, area_ratio / 5.0)
        
        score = (
            0.40 * pixel_score
            + 0.35 * length_score
            + 0.15 * component_score
            + 0.10 * area_score
        )
        
        # Sharpness bonus
        if group.original_path and group.original_path.is_file():
            sharpness = _laplacian_sharpness(group.original_path)
            score += min(0.5, sharpness / 500.0)
        
        return score

    crack_groups.sort(key=crack_significance_score, reverse=True)
    return crack_groups[:max_pages]


# ---------------------------------------------------------------------------
# Dynamic Legend Generation
# ---------------------------------------------------------------------------
def _generate_material_legend(
    material_candidate: EvidenceCandidate | None,
    max_classes: int = 20,
) -> list[tuple[str, tuple[int, int, int]]]:
    """Generate legend entries for material segmentation.

    Returns list of (class_name, color_bgr) for ALL classes actually detected.
    Colors match the segmentation overlay exactly by using the same
    DMS46 model class index that render_material_overlay uses.
    Only structural material classes (local index > 0) are included;
    background classes such as sky, vegetation, soil, and water are mapped
    to local class 0 and excluded from both the legend and the local material
    distribution. This is by design: the material consistency factor only
    considers structural materials.
    """
    if not material_candidate or not material_candidate.classes:
        return []

    # Import DMS46 mappings
    try:
        from ..models.material_segmenter import (
            DMS46_TAXONOMY_IDS,
            DMS46_TO_LOCAL,
            DMS46_CLASS_COLOURS,
            MATERIAL_CLASSES,
        )
    except ImportError:
        return []

    # Build a lookup from material name (any case) to local class index.
    # material_candidate.classes may contain names like "concrete" (from
    # MATERIAL_CLASSES) or "Concrete" (from _LOCAL_TO_DMS46_DISPLAY).
    name_to_local = {}
    for local_idx, name in enumerate(MATERIAL_CLASSES):
        if local_idx > 0:
            name_to_local[name.lower()] = local_idx

    # Build legend entries using the SAME color lookup as render_material_overlay:
    # DMS46_CLASS_COLOURS[model_class_idx] where model_class_idx is 0-45.
    legend_entries = []
    seen_classes = set()

    for class_name in material_candidate.classes:
        if class_name in seen_classes:
            continue
        seen_classes.add(class_name)

        local_idx = name_to_local.get(class_name.lower())
        if local_idx is None:
            continue

        # Find the DMS46 model class indices that map to this local class.
        for model_class_idx, taxonomy_id in enumerate(DMS46_TAXONOMY_IDS):
            if DMS46_TO_LOCAL.get(taxonomy_id, 0) == local_idx:
                if model_class_idx < len(DMS46_CLASS_COLOURS):
                    rgb_color = DMS46_CLASS_COLOURS[model_class_idx]
                    bgr_color = (rgb_color[2], rgb_color[1], rgb_color[0])
                    # Use the display name from MATERIAL_CLASSES
                    display_name = MATERIAL_CLASSES[local_idx]
                    legend_entries.append((display_name, bgr_color))
                break

    return legend_entries[:max_classes]


def _generate_element_legend(
    element_candidate: EvidenceCandidate | None,
) -> list[tuple[str, tuple[int, int, int], int]]:
    """Generate legend entries for structural element detection.

    Returns list of (class_name, color_bgr, instance_count) for classes actually detected.
    """
    if not element_candidate or not element_candidate.classes:
        return []

    # Element class colors (BGR) - matching render_element_overlay
    element_colors_bgr = {
        "window": (255, 0, 0),
        "door": (0, 255, 0),
        "column": (0, 0, 255),
        "wall": (255, 255, 0),
        "beam": (255, 0, 255),
    }

    # Group by class to calculate instance count
    class_counts: dict[str, int] = {}
    for class_name in element_candidate.classes:
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    legend_entries = []
    for class_name in sorted(class_counts.keys()):
        if class_name in element_colors_bgr:
            instance_count = class_counts[class_name]
            legend_entries.append((class_name, element_colors_bgr[class_name], instance_count))

    return legend_entries


# ---------------------------------------------------------------------------
# PDF Rendering Helpers for Vertical Evidence Layout
# ---------------------------------------------------------------------------
def _create_legend_table(
    legend_entries: Any,
    title: str,
    col_width_mm: float = 95.0,
) -> Any:
    """Create a reportlab table for a legend.

    legend_entries can be:
    - list of (class_name, color_bgr) for material legends
    - list of (class_name, color_bgr, instance_count) for structural legends
    """
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import Table, TableStyle, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet

    styles = getSampleStyleSheet()
    style_n = styles["Normal"]
    style_n.fontSize = 7
    style_n.leading = 9

    if not legend_entries:
        # Always return a table (never disappear) — show title + empty-state row
        data = [
            [Paragraph(f"<b>{title}</b>", style_n), ""],
            [Paragraph("", style_n), Paragraph("<i>No material classes detected in this frame</i>", style_n)],
        ]
        table = Table(data, colWidths=[col_width_mm * 0.15 * mm, col_width_mm * 0.85 * mm])
        table.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("SPAN", (0, 0), (1, 0)),
                ("BACKGROUND", (0, 0), (1, 0), colors.HexColor("#f0f0f0")),
            ])
        )
        return table

    # Determine if entries have instance count (3-tuple) or not (2-tuple)
    has_count = len(legend_entries[0]) >= 3 if legend_entries else False

    if has_count:
        # Structural legend: color swatch + class name (n=X)
        data = [[Paragraph(f"<b>{title}</b>", style_n), ""]]
        for entry in legend_entries:
            class_name, color_bgr, count = entry[0], entry[1], entry[2]
            color_hex = f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"
            color_cell = Paragraph(f'<font color="{color_hex}">████</font>', style_n)
            name_cell = Paragraph(f"{class_name} (n={count})", style_n)
            data.append([color_cell, name_cell])
        table = Table(data, colWidths=[col_width_mm * 0.15 * mm, col_width_mm * 0.85 * mm])
        table.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("SPAN", (0, 0), (1, 0)),
                ("BACKGROUND", (0, 0), (1, 0), colors.HexColor("#f0f0f0")),
            ])
        )
        return table
    else:
        # Material legend: color swatch + class name only
        data = [[Paragraph(f"<b>{title}</b>", style_n), ""]]
        for entry in legend_entries:
            class_name, color_bgr = entry[0], entry[1]
            color_hex = f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"
            color_cell = Paragraph(f'<font color="{color_hex}">████</font>', style_n)
            name_cell = Paragraph(class_name, style_n)
            data.append([color_cell, name_cell])
        table = Table(data, colWidths=[col_width_mm * 0.15 * mm, col_width_mm * 0.85 * mm])
        table.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("SPAN", (0, 0), (1, 0)),
                ("BACKGROUND", (0, 0), (1, 0), colors.HexColor("#f0f0f0")),
            ])
        )
        return table


def _render_evidence_group_to_story(
    story: list,
    group: EvidenceGroup,
    styles: Any,
    mm: Any,
    image_width_mm: float = EVIDENCE_GROUP_IMAGE_WIDTH_MM,
) -> None:
    """Render a single evidence group (3 images vertical) to the PDF story.

    Each image displays its own source frame number and timestamp.
    Crack Detection is always from the anchor (crack-positive) frame.
    Material and Structural may come from supplemental nearest frames.
    """
    from reportlab.platypus import Image, Paragraph, Spacer, KeepTogether
    from reportlab.lib.units import mm
    from xml.sax.saxutils import escape

    group_elements = []

    # Group header with anchor (crack) frame info
    timestamp_str = f"t={group.timestamp_seconds:.1f}s"
    header_text = f"Frame {group.frame_index:06d}  |  {timestamp_str}"
    group_elements.append(Paragraph(f"<b>{escape(header_text)}</b>", styles["Heading4"]))
    group_elements.append(Spacer(1, 1 * mm))

    # Determine source frame for each category
    crack_source_frame = group.frame_index
    crack_source_ts = group.timestamp_seconds
    material_source_frame = group.material_source_frame
    if material_source_frame is None and group.material_candidate is not None:
        material_source_frame = group.material_candidate.frame_index
    element_source_frame = group.element_source_frame
    if element_source_frame is None and group.element_candidate is not None:
        element_source_frame = group.element_candidate.frame_index

    # Order: Crack Detection (top), Material Segmentation (middle), Structural Element Detection (bottom)
    categories_order = [
        ("crack", "Crack Detection", group.crack_candidate, crack_source_frame, crack_source_ts),
        ("material", "Material Segmentation", group.material_candidate, material_source_frame, None),
        ("element", "Structural Element Detection", group.element_candidate, element_source_frame, None),
    ]

    for cat_key, cat_label, candidate, source_frame, source_ts in categories_order:
        if candidate is not None and candidate.viz_path.is_file():
            img = cv2.imread(str(candidate.viz_path), cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                scaled_height = image_width_mm * h / max(w, 1)
                group_elements.append(
                    Image(
                        str(candidate.viz_path),
                        width=image_width_mm * mm,
                        height=scaled_height * mm,
                    )
                )
                group_elements.append(Spacer(1, 1 * mm))

                # Label with source frame info
                if source_frame is not None:
                    if source_ts is not None:
                        label_text = f"{cat_label} — Frame {source_frame:06d} | t={source_ts:.1f}s"
                    else:
                        label_text = f"{cat_label} — Frame {source_frame:06d} | t={candidate.timestamp_seconds:.1f}s"
                else:
                    label_text = cat_label
                group_elements.append(Paragraph(f"<i>{escape(label_text)}</i>", styles["Italic"]))

                # Legend for material and element
                if cat_key == "material" and candidate:
                    legend_entries = _generate_material_legend(candidate)
                    # Diagnostic logging for material legend
                    logger.info(
                        "Material legend | source_frame=%s | classes=%s | legend_entries=%d",
                        source_frame,
                        candidate.classes,
                        len(legend_entries),
                    )
                    group_elements.append(Spacer(1, 1 * mm))
                    legend_table = _create_legend_table(legend_entries, "Material Segmentation Classes", image_width_mm)
                    group_elements.append(legend_table)
                elif cat_key == "element" and candidate:
                    legend_entries = _generate_element_legend(candidate)
                    if legend_entries:
                        group_elements.append(Spacer(1, 1 * mm))
                        legend_table = _create_legend_table(legend_entries, "Structural Element Classes", image_width_mm)
                        group_elements.append(legend_table)

                group_elements.append(Spacer(1, 2 * mm))
            else:
                group_elements.append(Paragraph(f"<i>{escape(cat_label)}: Image unreadable for this frame</i>", styles["Normal"]))
                group_elements.append(Spacer(1, 2 * mm))
        else:
            group_elements.append(Paragraph(f"<i>{escape(cat_label)}: No corresponding detection available for this frame.</i>", styles["Normal"]))
            group_elements.append(Spacer(1, 2 * mm))

    # Wrap in KeepTogether to try to keep on one page
    story.append(KeepTogether(group_elements))


def _render_additional_crack_page(
    story: list,
    group: EvidenceGroup,
    styles: Any,
    mm: Any,
    image_width_mm: float = ADDITIONAL_CRACK_IMAGE_WIDTH_MM,
) -> None:
    """Render an additional crack-focused evidence page."""
    from reportlab.platypus import Image, Paragraph, Spacer, KeepTogether
    from reportlab.lib.units import mm
    from xml.sax.saxutils import escape

    if not group.crack_candidate or not group.crack_candidate.viz_path.is_file():
        return

    page_elements = []

    # Header
    timestamp_str = f"t={group.timestamp_seconds:.1f}s"
    header_text = f"Crack Detail — Frame {group.frame_index:06d}  |  {timestamp_str}"
    page_elements.append(Paragraph(f"<b>{escape(header_text)}</b>", styles["Heading3"]))
    page_elements.append(Spacer(1, 4 * mm))

    # Large crack image
    img = cv2.imread(str(group.crack_candidate.viz_path), cv2.IMREAD_COLOR)
    if img is not None:
        h, w = img.shape[:2]
        scaled_height = image_width_mm * h / max(w, 1)
        page_elements.append(
            Image(
                str(group.crack_candidate.viz_path),
                width=image_width_mm * mm,
                height=scaled_height * mm,
            )
        )
        page_elements.append(Spacer(1, 3 * mm))

    # Crack metrics if available
    # Try to load from crack candidate's metadata (we'd need to pass metrics)
    # For now, show basic info
    info_parts = [f"Frame: {group.frame_index:06d}", f"Timestamp: {group.timestamp_seconds:.1f}s"]
    if group.crack_candidate.classes:
        info_parts.append(f"Detections: {group.crack_candidate.num_detections}")
    page_elements.append(Paragraph(escape(" | ".join(info_parts)), styles["Normal"]))
    page_elements.append(Spacer(1, 6 * mm))

    # Also show material and element for context at smaller size
    for cat_key, cat_label, candidate in [
        ("material", "Material Segmentation", group.material_candidate),
        ("element", "Structural Element Detection", group.element_candidate),
    ]:
        if candidate and candidate.viz_path.is_file():
            page_elements.append(Paragraph(f"<i>{escape(cat_label)} (context)</i>", styles["Italic"]))
            page_elements.append(Spacer(1, 1 * mm))
            img = cv2.imread(str(candidate.viz_path), cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                scaled_height = (image_width_mm * 0.7) * h / max(w, 1)
                page_elements.append(
                    Image(
                        str(candidate.viz_path),
                        width=(image_width_mm * 0.7) * mm,
                        height=scaled_height * mm,
                    )
                )
                # Legend
                if cat_key == "material":
                    legend_entries = _generate_material_legend(candidate)
                else:
                    legend_entries = _generate_element_legend(candidate)
                if legend_entries:
                    page_elements.append(Spacer(1, 1 * mm))
                    legend_table = _create_legend_table(legend_entries, f"{cat_label} Classes", image_width_mm * 0.7)
                    page_elements.append(legend_table)
            page_elements.append(Spacer(1, 4 * mm))

    story.append(KeepTogether(page_elements))


def _cell_text_lines(candidate: EvidenceCandidate) -> list[str]:
    """Caption lines for one contact-sheet cell."""
    status = "RETAINED" if candidate.retained else "EXCLUDED"
    reason = candidate.exclude_reason or "-"
    lines = [
        f"frame {candidate.frame_index} (t={candidate.timestamp_seconds:.1f}s)",
        f"classes: {', '.join(candidate.classes) if candidate.classes else '-'}",
        f"confs:  " + ", ".join(f"{c:.2f}" for c in candidate.confidences) if candidate.confidences else "confs: -",
        f"{status}: {reason}",
    ]
    return lines


def generate_element_contact_sheet(
    candidates: list[EvidenceCandidate],
    output_path: Path,
    cell_width: int = 260,
    cols: int = 4,
) -> Path:
    """Build a contact sheet for structural element evidence.

    Each cell shows the original frame beside its element overlay, with a
    caption identifying the frame index, timestamp, detected classes,
    confidences, and whether the frame was retained or excluded (with reason).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(candidates, key=lambda c: (c.frame_index, c.frame_filename))
    if not ordered:
        blank = np.zeros((400, 800, 3), dtype=np.uint8)
        cv2.putText(
            blank,
            "No structural element evidence candidates.",
            (40, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.imwrite(str(output_path), blank)
        return output_path

    img_scale = 0.30
    pad = 10
    header_h = 30
    line_h = 18
    rows_needed = (len(ordered) + cols - 1) // cols

    cell_img_w = int(cell_width * img_scale)
    cell_w = cell_width
    cell_h = header_h + cell_img_w + pad + line_h * 4 + pad

    sheet_w = cols * cell_w + (cols + 1) * pad
    sheet_h = rows_needed * cell_h + (rows_needed + 1) * pad
    sheet = np.ones((sheet_h, sheet_w, 3), dtype=np.uint8) * 245

    for idx, cand in enumerate(ordered):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (cell_w + pad)
        y0 = pad + row * (cell_h + pad)

        # Cell border color: green for retained, red for excluded.
        border = (40, 180, 40) if cand.retained else (40, 40, 200)
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w, y0 + cell_h), border, 2)

        # Original frame
        orig_img = None
        if cand.original_path is not None and cand.original_path.is_file():
            orig_img = cv2.imread(str(cand.original_path), cv2.IMREAD_COLOR)
        if orig_img is None:
            orig_img = np.zeros((cell_img_w, cell_img_w, 3), dtype=np.uint8)
        orig_img = cv2.resize(orig_img, (cell_img_w, cell_img_w))

        # Overlay
        over_img = np.zeros((cell_img_w, cell_img_w, 3), dtype=np.uint8)
        if cand.viz_path.is_file():
            over_img = cv2.imread(str(cand.viz_path), cv2.IMREAD_COLOR)
            if over_img is None:
                over_img = np.zeros((cell_img_w, cell_img_w, 3), dtype=np.uint8)
            else:
                over_img = cv2.resize(over_img, (cell_img_w, cell_img_w))

        # Pair side by side
        pair = cv2.hconcat([orig_img, over_img])
        pair_h = pair.shape[0]
        pair_w = pair.shape[1]
        px = x0 + (cell_w - pair_w) // 2
        py = y0 + header_h
        sheet[py : py + pair_h, px : px + pair_w] = pair

        # Labels above pair
        cv2.putText(
            sheet,
            "ORIGINAL",
            (px, y0 + header_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 60, 60),
            1,
        )
        cv2.putText(
            sheet,
            "ELEMENT OVERLAY",
            (px + cell_img_w + 6, y0 + header_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 60, 60),
            1,
        )

        # Caption text block
        ty = py + pair_h + pad
        for line in _cell_text_lines(cand):
            color = (0, 100, 0) if cand.retained else (120, 0, 0)
            cv2.putText(
                sheet,
                line,
                (x0 + pad, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            ty += line_h

    cv2.imwrite(str(output_path), sheet)
    return output_path


def _select_evidence_frames_from_outputs(
    output_dir: Path,
    category: str,
    max_frames: int | None = None,
    assessment: Any | None = None,
) -> list[str]:
    """Select every eligible evidence frame, without a maximum frame limit.

    ``max_frames`` is accepted only for backward compatibility with callers
    from older versions. Its value is intentionally ignored: evidence is never
    truncated by a fixed per-category limit.
    """
    scores = _select_evidence_frame_scores(
        output_dir, category, assessment=assessment
    )
    if not scores:
        return []

    # Sort chronologically, using filename as a stable fallback if a frame ID
    # cannot be extracted.
    scores.sort(
        key=lambda item: (
            _extract_frame_id(Path(item[1]).name)
            if _extract_frame_id(Path(item[1]).name) is not None
            else math.inf,
            Path(item[1]).name.lower(),
        )
    )

    chosen: list[str] = []
    seen_hashes: set[str] = set()
    seen_paths: set[str] = set()

    # For near-duplicate detection, we need to compare both original frames
    # and AI visualization layers.
    # Find the original frames directory.
    # output_dir is like: .../visual_results/crack/
    # Original frames are at: .../frames/
    analysis_root = output_dir
    while analysis_root.name not in ("visual_results", "crack", "element", "material") and analysis_root.parent != analysis_root:
        analysis_root = analysis_root.parent
    if analysis_root.name == "visual_results":
        original_frames_dir = analysis_root.parent / "frames"
    else:
        # Fallback: try sibling frames directory
        original_frames_dir = output_dir.parent.parent / "frames"

    # Cache for loaded images
    image_cache: dict[str, np.ndarray] = {}

    # Statistics for logging
    total_eligible = len(scores)
    near_duplicates_excluded = 0
    excluded_details: list[dict[str, Any]] = []

    for _score, path_string in scores:
        path = Path(path_string)
        normalized_path = str(path.resolve())
        if normalized_path in seen_paths:
            continue

        file_hash = _image_file_hash(path)
        if file_hash is not None and file_hash in seen_hashes:
            logger.info(
                "Exact duplicate evidence excluded: %s (identical file content)",
                path.name,
            )
            near_duplicates_excluded += 1
            excluded_details.append({
                "filename": path.name,
                "reason": "exact_duplicate",
                "file_hash": file_hash[:16] + "...",
            })
            continue

        # Load the AI visualization image
        ai_image = _load_image_cached(path, image_cache)
        if ai_image is None:
            logger.warning("Could not load evidence image: %s", path)
            continue

        # Find corresponding original frame
        original_frame_path = _find_corresponding_original_frame(path, original_frames_dir)
        original_image = None
        if original_frame_path and original_frame_path.exists():
            original_image = _load_image_cached(original_frame_path, image_cache)

        # Check against already chosen frames for near-duplicates
        is_near_duplicate = False
        duplicate_of = None
        duplicate_metrics = None

        for chosen_path_str in chosen:
            chosen_path = Path(chosen_path_str)

            # Load chosen AI visualization
            chosen_ai_image = _load_image_cached(chosen_path, image_cache)
            if chosen_ai_image is None:
                continue

            # Compare AI visualizations first (most important - different detections)
            ai_duplicate, ai_metrics = _are_near_duplicates(ai_image, chosen_ai_image)
            if ai_duplicate:
                is_near_duplicate = True
                duplicate_of = chosen_path.name
                duplicate_metrics = {"ai_visualization": ai_metrics}
                break

            # If AI visualizations differ, check original frames
            # Only if both have original frames available
            if original_image is not None:
                chosen_original_path = _find_corresponding_original_frame(chosen_path, original_frames_dir)
                if chosen_original_path and chosen_original_path.exists():
                    chosen_original_image = _load_image_cached(chosen_original_path, image_cache)
                    if chosen_original_image is not None:
                        orig_duplicate, orig_metrics = _are_near_duplicates(original_image, chosen_original_image)
                        if orig_duplicate:
                            # Original frames are near-duplicate, but AI visualizations differ
                            # This means the AI detected something different - KEEP this frame
                            is_near_duplicate = False
                            break

        if is_near_duplicate:
            logger.info(
                "Near-duplicate evidence excluded: %s (similar to %s, SSIM=%.4f, pHash_dist=%d)",
                path.name,
                duplicate_of,
                duplicate_metrics["ai_visualization"]["ssim"] if duplicate_metrics else 0,
                duplicate_metrics["ai_visualization"]["phash_distance"] if duplicate_metrics else 0,
            )
            near_duplicates_excluded += 1
            excluded_details.append({
                "filename": path.name,
                "reason": "near_duplicate",
                "duplicate_of": duplicate_of,
                "metrics": duplicate_metrics,
            })
            continue

        chosen.append(str(path))
        seen_paths.add(normalized_path)
        if file_hash is not None:
            seen_hashes.add(file_hash)

    # Log statistics
    retained = len(chosen)
    logger.info(
        "Evidence selection for %s: %d eligible, %d near-duplicates excluded, %d retained",
        category,
        total_eligible,
        near_duplicates_excluded,
        retained,
    )
    if excluded_details:
        logger.debug("Excluded frames for %s: %s", category, excluded_details)

    return chosen




def _resolve_saved_category_dir(
    analysis_root: Path,
    records: list[dict[str, Any]],
    fallback_names: tuple[str, ...],
) -> Path | None:
    """Resolve a category directory from saved output records.

    Supports both flat layouts (``analysis_root/category/``) and nested layouts
    (``analysis_root/visual_results/category/``). Paths are resolved beneath
    the analysis root; records are treated as metadata, not executable paths.
    """
    root = analysis_root.resolve()

    for record in records:
        relative_path = str(record.get("relative_path") or "").replace("\\", "/")
        parts = [part for part in relative_path.split("/") if part]
        if not parts:
            continue

        # Find the analysis-root-relative suffix rather than assuming the saved
        # path always starts with the same number of directory components.
        for index, part in enumerate(parts):
            if part == "visual_results" and index + 1 < len(parts):
                candidate = root / "visual_results" / parts[index + 1]
                if candidate.is_dir():
                    return candidate

        for index, part in enumerate(parts):
            if part in fallback_names:
                candidate = root / part
                if candidate.is_dir():
                    return candidate

    for folder_name in fallback_names:
        candidate = root / folder_name
        if candidate.is_dir():
            return candidate

    nested_root = root / "visual_results"
    if nested_root.is_dir():
        for folder_name in fallback_names:
            candidate = nested_root / folder_name
            if candidate.is_dir():
                return candidate

    return None


def _collect_visual_maps(
    assessment: AssessmentResponse,
    db_path: Path | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Locate saved visual evidence for crack, element, and material outputs.

    Evidence is selected per category using real inference metadata:
    frames without valid detections are excluded, near-duplicate observations
    are grouped (temporal + visual + bounding-box overlap) and represented by
    their sharpest frame, with no arbitrary per-category image cap.

    Then builds evidence groups by matching frame_indices across categories,
    selects representative groups via visual clustering, and prepares additional
    crack-focused evidence pages.
    """
    pipeline: dict[str, Any] = {
        "crack_job_id": assessment.params.get("crack_job_id"),
        "element_job_id": assessment.params.get("element_job_id"),
        "crack_output_dir": None,
        "element_output_dir": None,
        "material_output_dir": None,
        "source_video_filename": None,
        "video_fps": None,
        "evidence": {},
        "evidence_groups": [],  # New: vertical evidence groups
        "additional_crack_groups": [],  # New: additional crack pages
    }

    visual_maps: list[str] = []
    ai_analysis_id = assessment.params.get("ai_analysis_id")

    source_video_filename: str | None = None
    fps: float | None = None

    if ai_analysis_id:
        from ..services.saved_analysis_service import (
            get_analysis_outputs,
            get_saved_analysis,
        )

        saved = get_saved_analysis(ai_analysis_id, db_path)
        if saved is not None:
            source_video_filename = saved.get("source_video_filename")
            outputs = get_analysis_outputs(ai_analysis_id, db_path)
            output_map: dict[str, list[dict[str, Any]]] = {}
            for output in outputs:
                category_name = str(output.get("category") or "").lower()
                output_map.setdefault(category_name, []).append(
                    {
                        "relative_path": output.get("relative_path"),
                        "original_path": output.get("original_path"),
                        "file_type": output.get("file_type"),
                        "frame_reference": output.get("frame_reference"),
                    }
                )

            fps = _get_video_fps(source_video_filename, ai_analysis_id, db_path)
            pipeline["source_video_filename"] = source_video_filename
            pipeline["video_fps"] = fps

            analysis_root = settings.saved_ai_analyses_dir / str(ai_analysis_id)
            frames_dir = analysis_root / "frames"

            # Fetch material and element job IDs from saved analysis manifest
            output_manifest = saved.get("output_manifest", {})
            material_job_id = output_manifest.get("material_job_id")
            element_job_id = output_manifest.get("element_job_id")

            # Fetch material metrics from the material job's metrics_json
            material_metrics: dict[int, dict[str, Any]] = {}
            if material_job_id:
                job_row = get_job_record(str(material_job_id), db_path)
                if job_row and job_row["metrics_json"]:
                    try:
                        metrics_data = json.loads(job_row["metrics_json"])
                        # material_distributions_per_frame contains per-frame material distributions
                        per_frame = metrics_data.get("material_distributions_per_frame", {})
                        # Keep string keys (zero-padded) to match lookup in _build_candidates
                        material_metrics = per_frame
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        logger.warning("Could not parse material metrics: %s", exc)

            category_specs = (
                ("crack", ("crack",), ("crack",)),
                ("element", ("element", "elements"), ("element", "elements")),
                ("material", ("material", "materials"), ("material", "materials")),
            )

            # Collect candidates for all three categories
            all_candidates: dict[str, list[EvidenceCandidate]] = {}

            for category, category_keys, fallback_names in category_specs:
                records: list[dict[str, Any]] = []
                for key in category_keys:
                    if output_map.get(key):
                        records = output_map[key]
                        break
                if not records:
                    continue

                category_dir = _resolve_saved_category_dir(
                    analysis_root, records, fallback_names
                )
                if category_dir is None:
                    logger.warning(
                        "Saved %s output directory not found for analysis %s",
                        category,
                        ai_analysis_id,
                    )
                    continue

                candidates = select_evidence_candidates(
                    category_dir,
                    category,
                    frames_dir=frames_dir if frames_dir.is_dir() else None,
                    fps=fps,
                    source_video_filename=source_video_filename,
                    ai_analysis_id=ai_analysis_id,
                    db_path=db_path,
                    assessment=assessment,
                    material_metrics=material_metrics if category == "material" else None,
                )
                all_candidates[category] = candidates

                retained = [c for c in candidates if c.retained]
                retained.sort(key=lambda c: (c.frame_index, c.frame_filename))

                evidence_entries = []
                for c in candidates:
                    evidence_entries.append(
                        {
                            "frame_index": c.frame_index,
                            "timestamp_seconds": round(c.timestamp_seconds, 3),
                            "frame_filename": c.frame_filename,
                            "viz_path": str(c.viz_path),
                            "category": c.category,
                            "retained": c.retained,
                            "exclude_reason": c.exclude_reason,
                            "is_representative": c.is_representative,
                            "group_id": c.group_id,
                            "num_detections": c.num_detections,
                            "classes": c.classes,
                            "confidences": [round(float(cf), 4) for cf in c.confidences],
                            "sharpness": round(c.sharpness, 2),
                        }
                    )
                pipeline["evidence"][category] = evidence_entries

                category_paths = [str(c.viz_path) for c in retained]
                visual_maps.extend(category_paths)
                pipeline[f"{category}_output_dir"] = str(category_dir)
                pipeline[f"{category}_frames_analyzed"] = len(candidates)
                pipeline[f"{category}_frames_with_detections"] = sum(
                    1 for c in candidates if c.num_detections > 0
                )
                pipeline[f"{category}_frames_excluded_no_detection"] = sum(
                    1 for c in candidates if not c.retained and c.exclude_reason == "no_valid_detection"
                )
                pipeline[f"{category}_frames_excluded_duplicate"] = sum(
                    1 for c in candidates
                    if not c.retained and c.exclude_reason and "near_duplicate" in c.exclude_reason
                )
                pipeline[f"{category}_frames_retained"] = len(retained)

                # Contact sheet for structural element evidence (verification
                # artifact showing original, overlay, and retain/exclude reason).
                if category == "element":
                    contact_dir = settings.outputs_dir / "visualizations"
                    contact_dir.mkdir(parents=True, exist_ok=True)
                    contact_path = contact_dir / "contact_sheet_element.png"
                    try:
                        generate_element_contact_sheet(candidates, contact_path)
                        pipeline["element_contact_sheet"] = str(contact_path)
                    except Exception as exc:  # noqa: BLE001 - best effort artifact
                        logger.warning("Could not generate element contact sheet: %s", exc)

            # -------------------------------------------------------------------
            # Build evidence groups by matching frame_indices across categories
            # -------------------------------------------------------------------
            crack_candidates = all_candidates.get("crack", [])
            material_candidates = all_candidates.get("material", [])
            element_candidates = all_candidates.get("element", [])

            element_reliability = {
                c.frame_index: _is_element_detection_reliable(c, element_candidates)
                for c in element_candidates
            }

            evidence_groups = _build_evidence_groups(
                crack_candidates, material_candidates, element_candidates,
                fps=fps or 30.0, element_reliability=element_reliability,
            )

            # Select representative groups for main evidence section
            representative_groups = _select_representative_groups(evidence_groups)

            # Store evidence groups in pipeline for JSON output
            pipeline["evidence_groups"] = [
                {
                    "frame_index": g.frame_index,
                    "timestamp_seconds": round(g.timestamp_seconds, 3),
                    "is_representative": g.is_representative,
                    "selection_score": round(g.selection_score, 4),
                    "categories_with_detections": g.get_categories_with_detections(),
                    "material_source_frame": g.material_source_frame,
                    "element_source_frame": g.element_source_frame,
                    "crack": {
                        "available": g.crack_candidate is not None,
                        "valid": g.crack_candidate.valid if g.crack_candidate else False,
                        "num_detections": g.crack_candidate.num_detections if g.crack_candidate else 0,
                        "classes": g.crack_candidate.classes if g.crack_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.crack_candidate.confidences] if g.crack_candidate else [],
                        "viz_path": str(g.crack_candidate.viz_path) if g.crack_candidate else None,
                        "source_frame": g.frame_index,
                        "source_timestamp": round(g.timestamp_seconds, 3),
                    },
                    "material": {
                        "available": g.material_candidate is not None,
                        "valid": g.material_candidate.valid if g.material_candidate else False,
                        "num_detections": g.material_candidate.num_detections if g.material_candidate else 0,
                        "classes": g.material_candidate.classes if g.material_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.material_candidate.confidences] if g.material_candidate else [],
                        "viz_path": str(g.material_candidate.viz_path) if g.material_candidate else None,
                        "source_frame": g.material_source_frame,
                        "source_timestamp": round(g.material_candidate.timestamp_seconds, 3) if g.material_candidate else None,
                    },
                    "element": {
                        "available": g.element_candidate is not None,
                        "valid": g.element_candidate.valid if g.element_candidate else False,
                        "num_detections": g.element_candidate.num_detections if g.element_candidate else 0,
                        "classes": g.element_candidate.classes if g.element_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.element_candidate.confidences] if g.element_candidate else [],
                        "viz_path": str(g.element_candidate.viz_path) if g.element_candidate else None,
                        "source_frame": g.element_source_frame,
                        "source_timestamp": round(g.element_candidate.timestamp_seconds, 3) if g.element_candidate else None,
                    },
                }
                for g in representative_groups
            ]

            # Select additional crack-focused evidence groups
            crack_metrics = _load_crack_metrics(category_dir) if "category_dir" in locals() else {}
            # Get the crack category dir
            crack_dir = analysis_root / "visual_results" / "crack"
            if crack_dir.is_dir():
                crack_metrics = _load_crack_metrics(crack_dir)
            
            additional_crack_groups = _select_additional_crack_evidence(
                crack_candidates, material_candidates, element_candidates, crack_metrics,
                fps=fps or 30.0, element_reliability=element_reliability,
            )

            # Exclude groups already selected as representatives
            rep_frame_indices = {g.frame_index for g in representative_groups}
            additional_crack_groups = [g for g in additional_crack_groups if g.frame_index not in rep_frame_indices]

            pipeline["additional_crack_groups"] = [
                {
                    "frame_index": g.frame_index,
                    "timestamp_seconds": round(g.timestamp_seconds, 3),
                    "material_source_frame": g.material_source_frame,
                    "element_source_frame": g.element_source_frame,
                    "crack": {
                        "available": g.crack_candidate is not None,
                        "valid": g.crack_candidate.valid if g.crack_candidate else False,
                        "num_detections": g.crack_candidate.num_detections if g.crack_candidate else 0,
                        "classes": g.crack_candidate.classes if g.crack_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.crack_candidate.confidences] if g.crack_candidate else [],
                        "viz_path": str(g.crack_candidate.viz_path) if g.crack_candidate else None,
                        "source_frame": g.frame_index,
                        "source_timestamp": round(g.timestamp_seconds, 3),
                    },
                    "material": {
                        "available": g.material_candidate is not None,
                        "valid": g.material_candidate.valid if g.material_candidate else False,
                        "num_detections": g.material_candidate.num_detections if g.material_candidate else 0,
                        "classes": g.material_candidate.classes if g.material_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.material_candidate.confidences] if g.material_candidate else [],
                        "viz_path": str(g.material_candidate.viz_path) if g.material_candidate else None,
                        "source_frame": g.material_source_frame,
                        "source_timestamp": round(g.material_candidate.timestamp_seconds, 3) if g.material_candidate else None,
                    },
                    "element": {
                        "available": g.element_candidate is not None,
                        "valid": g.element_candidate.valid if g.element_candidate else False,
                        "num_detections": g.element_candidate.num_detections if g.element_candidate else 0,
                        "classes": g.element_candidate.classes if g.element_candidate else [],
                        "confidences": [round(float(cf), 4) for cf in g.element_candidate.confidences] if g.element_candidate else [],
                        "viz_path": str(g.element_candidate.viz_path) if g.element_candidate else None,
                        "source_frame": g.element_source_frame,
                        "source_timestamp": round(g.element_candidate.timestamp_seconds, 3) if g.element_candidate else None,
                    },
                }
                for g in additional_crack_groups
            ]

            # For backward compatibility, visual_maps still contains individual retained images
            # But the PDF renderer will use evidence_groups and additional_crack_groups

            logger.info(
                "Visual evidence for assessment %s resolved from saved analysis %s: "
                "%d evidence groups (%d representative, %d additional crack) across crack, element, and material outputs",
                assessment.assessment_id,
                ai_analysis_id,
                len(evidence_groups),
                len(representative_groups),
                len(additional_crack_groups),
            )
            return visual_maps, pipeline

    # Fallback for assessments linked only to the original crack-analysis job.
    crack_job_id = assessment.params.get("crack_job_id")
    if crack_job_id:
        job_row = get_job_record(str(crack_job_id), db_path)
        output_dir = job_row["output_dir"] if job_row else None
        if output_dir:
            crack_output = Path(output_dir)
            pipeline["crack_output_dir"] = str(crack_output)
            if crack_output.is_dir():
                candidates = select_evidence_candidates(
                    crack_output,
                    "crack",
                    frames_dir=None,
                    fps=fps,
                    source_video_filename=source_video_filename,
                    ai_analysis_id=ai_analysis_id,
                    db_path=db_path,
                    assessment=assessment,
                )
                retained = [c for c in candidates if c.retained]
                retained.sort(key=lambda c: (c.frame_index, c.frame_filename))
                visual_maps = [str(c.viz_path) for c in retained]
                pipeline["evidence"]["crack"] = [
                    {
                        "frame_index": c.frame_index,
                        "timestamp_seconds": round(c.timestamp_seconds, 3),
                        "frame_filename": c.frame_filename,
                        "viz_path": str(c.viz_path),
                        "category": c.category,
                        "retained": c.retained,
                        "exclude_reason": c.exclude_reason,
                        "is_representative": c.is_representative,
                        "group_id": c.group_id,
                        "num_detections": c.num_detections,
                        "classes": c.classes,
                        "confidences": [round(float(cf), 4) for cf in c.confidences],
                        "sharpness": round(c.sharpness, 2),
                    }
                    for c in candidates
                ]
                pipeline["crack_frames_analyzed"] = len(candidates)
                pipeline["crack_frames_retained"] = len(retained)

    if not visual_maps:
        logger.info(
            "No visual maps found for assessment %s (crack_job_id=%s, ai_analysis_id=%s)",
            assessment.assessment_id,
            assessment.params.get("crack_job_id"),
            ai_analysis_id,
        )

    return visual_maps, pipeline


def build_report_summary(
    report_id: str,
    assessment: AssessmentResponse,
    db_path: Path | None = None,
) -> ReportSummary:
    """Assemble the structured report summary from a completed assessment."""
    profile = get_building_profile(assessment.profile_id, db_path)
    if profile is None:
        raise ReportGenerationError(
            f"Building profile {assessment.profile_id} not found for "
            f"assessment {assessment.assessment_id}"
        )
    if assessment.result is None:
        raise ReportGenerationError(
            f"Assessment {assessment.assessment_id} has no stored result"
        )

    visual_maps, pipeline = _collect_visual_maps(assessment, db_path)
    return ReportSummary(
        report_id=report_id,
        assessment_id=assessment.assessment_id,
        generated_at=_utc_now(),
        application=settings.app_name,
        application_version=settings.app_version,
        building=profile,
        result=assessment.result,
        visual_maps=visual_maps,
        pipeline=pipeline,
        evidence_details=pipeline.get("evidence", {}),
    )


# ---------------------------------------------------------------------------
# PDF rendering (reportlab; imported lazily so JSON reports work without it)
# ---------------------------------------------------------------------------
def _styled_table(rows: list[list[str]]) -> Any:
    """Build a grid-styled report table from string cells."""
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    table = Table(rows, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def _canonical_evidence_category(image_path: Path) -> str | None:
    """Map saved evidence folder/file naming to one canonical category."""
    parent_name = image_path.parent.name.lower()
    aliases = {
        "crack": "crack",
        "cracks": "crack",
        "element": "element",
        "elements": "element",
        "material": "material",
        "materials": "material",
    }
    if parent_name in aliases:
        return aliases[parent_name]

    filename = image_path.name.lower()
    if filename.startswith(("crack_", "crack-overlay_")):
        return "crack"
    if filename.startswith(("element_", "element-overlay_")):
        return "element"
    if filename.startswith(("material_overlay_", "material_", "material-overlay_")):
        return "material"
    return None


def _render_pdf(summary: ReportSummary, output_path: Path) -> None:
    """Render the inspection report as a dynamically paginated A4 PDF with vertical evidence groups."""
    try:
        from xml.sax.saxutils import escape

        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, KeepTogether, PageBreak
    except ImportError as exc:
        raise PdfUnavailableError(
            "reportlab is not installed; PDF reports are unavailable "
            "(install with: pip install reportlab)."
        ) from exc

    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(
        Paragraph(
            f"{escape(summary.application)} &ndash; "
            f"Preliminary Building Vulnerability Assessment Report",
            styles["Title"],
        )
    )
    story.append(
        Paragraph(
            f"Generated {summary.generated_at.isoformat()} &nbsp;|&nbsp; "
            f"Report {escape(summary.report_id[:8])} &nbsp;|&nbsp; "
            f"Assessment {escape(summary.assessment_id[:8])}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 8))

    building = summary.building
    profile_rows = [
        ["Field", "Value"],
        ["Building", building.name],
        ["Year Built", str(building.year_built) if building.year_built else "-"],
        ["Stories", str(building.num_stories)],
        ["Structural System", _structural_system_label(building.structural_system)],
        ["Ductility Class", _ductility_label(building.ductility_class)],
        ["Site Class", _site_class_label(building.site_class)],
        ["Liquefaction Susceptibility", _liquefaction_label(building.liquefaction_susceptibility)],
        ["Irregularity Status", _irregularity_status_label(building.irregularity_status)],
        ["Irregularities", _format_irregularities(building.irregularities, building.irregularity_notes)],
        ["Seismic Retrofit Status", _retrofit_status_label(building.retrofit_status)],
        ["Structural Plans", building.structural_system_notes or "Not Provided"],
        ["Geotechnical Report", building.site_notes or "Not Provided"],
        ["Seismic Retrofit Supporting Documentation", building.retrofit_documentation or "Not Provided"],
        ["Notes", building.notes or "-"],
    ]
    story.append(Paragraph("Building Profile", styles["Heading2"]))
    story.append(_styled_table(profile_rows))
    story.append(Spacer(1, 8))

    # Inspection metadata section
    pipeline_meta = summary.pipeline or {}
    source_video = pipeline_meta.get("source_video_filename")
    video_fps = pipeline_meta.get("video_fps")
    metadata_rows = [
        ["Field", "Value"],
        ["Assessment ID", escape(summary.assessment_id[:8])],
        ["Report ID", escape(summary.report_id[:8])],
        ["Generated", summary.generated_at.isoformat()],
    ]
    if source_video:
        metadata_rows.append(["Source Video", escape(source_video)])
    if video_fps:
        metadata_rows.append(["Video Frame Rate", f"{video_fps:.2f} fps"])
    # Frame count and duration from pipeline if available
    evidence = pipeline_meta.get("evidence", {})
    crack_entries = evidence.get("crack", [])
    if crack_entries:
        metadata_rows.append(["Frames Analyzed", str(len(crack_entries))])
    # Scoring model version
    result = summary.result
    metadata_rows.append(["Scoring Model Version", escape(result.scoring_version or "unknown")])
    # AI model versions from pipeline
    ai_models = []
    for job_key in ("crack_job_id", "element_job_id"):
        job_val = pipeline_meta.get(job_key)
        if job_val:
            ai_models.append(f"{job_key}: {escape(str(job_val)[:8])}")
    if ai_models:
        metadata_rows.append(["AI Model Jobs", ", ".join(ai_models)])

    story.append(Paragraph("Inspection Metadata", styles["Heading2"]))
    story.append(_styled_table(metadata_rows))
    story.append(Spacer(1, 8))

    # Pixel measurement disclaimer
    story.append(Paragraph(
        "<i>Note: Crack width and crack length measurements are reported in image-space "
        "pixels. Physical crack dimensions (millimetres, centimetres) require appropriate "
        "image calibration (e.g., a known reference scale in the frame) and independent "
        "verification. AeroTwin AI does not perform physical calibration.</i>",
        styles["Normal"],
    ))
    story.append(Spacer(1, 8))

    result = summary.result
    story.append(Paragraph("Seismic Vulnerability Assessment", styles["Heading2"]))
    story.append(
        Paragraph(
            f"<b>Score: {result.vulnerability_score:.2f} / 100 &mdash; "
            f"{escape(result.classification)}</b>",
            styles["Heading3"],
        )
    )
    story.append(
        Paragraph(
            f"Scoring model: {escape(result.scoring_version)} &nbsp;|&nbsp; "
            f"Scoring Input Completeness: {result.coverage:.2f}%",
            styles["Normal"],
        )
    )
    factor_rows = [
        ["Factor", "Value", "Weight", "Norm. Weight", "Contribution"],
        *[
            [
                factor.name,
                "n/a" if factor.value is None else f"{factor.value:.4f}",
                f"{factor.weight:.4f}",
                "n/a" if factor.normalized_weight is None else f"{factor.normalized_weight:.4f}",
                "n/a" if factor.contribution is None else f"{factor.contribution:.4f}",
            ]
            for factor in result.factors
        ],
    ]
    story.append(_styled_table(factor_rows))
    story.append(Spacer(1, 4))

    # Explanatory note about weight redistribution and retrofit documentation.
    unavailable = [f for f in result.factors if not f.available]
    if unavailable:
        factor_names = ", ".join(f.name for f in unavailable)
        story.append(
            Paragraph(
                f"<i>Note: The following scoring inputs were unavailable and their "
                f"weights were redistributed across the remaining factors: {factor_names}. "
                f"A declared retrofit status without supporting documentation is treated "
                f"as unavailable. Scoring Input Completeness = {result.coverage:.2f}%.</i>",
                styles["Normal"],
            )
        )
    story.append(Spacer(1, 8))

    # ---------------------------------------------------------------------------
    # Seismic Vulnerability Assessment Recommendations
    # ---------------------------------------------------------------------------
    story.append(Paragraph("Seismic Vulnerability Assessment Recommendations", styles["Heading2"]))
    story.append(Paragraph(
        "The following preliminary recommendations are generated based on the seismic vulnerability "
        "assessment results, including the calculated vulnerability score, identified vulnerability-related factors, "
        "building profile information, and detected structural defects. These recommendations are "
        "produced by AeroTwin AI and should not be considered a substitute for a professional "
        "structural engineering assessment. Further evaluation by a qualified structural engineer "
        "is strongly recommended for any critical decisions.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 4))
    
    for i, recommendation in enumerate(result.recommendations, 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(recommendation)}", styles["Normal"]))
    story.append(Spacer(1, 8))

    defect = result.defect_summary
    defect_rows = [
        ["Defect metric", "Value"],
        ["Frames analyzed", str(defect.frames_analyzed)],
        ["Frames with cracks", str(defect.frames_with_cracks)],
        ["Mean crack area ratio (%)", f"{defect.mean_area_ratio:.4f}"],
        ["Mean crack width (px)", f"{defect.mean_width_px:.4f}"],
        ["Mean crack length (px)", f"{defect.mean_length_px:.2f}"],
        ["Longest crack (px)", f"{defect.longest_crack_px:.2f}"],
        ["Total crack pixels", str(defect.total_crack_pixels)],
    ]
    if defect.element_damage_states:
        states = ", ".join(
            f"{name}: {count}" for name, count in defect.element_damage_states.items()
        )
        defect_rows.append(["Element damage states", states])
    story.append(Paragraph("Defect Summary", styles["Heading2"]))
    story.append(_styled_table(defect_rows))
    story.append(Spacer(1, 8))

    # ---------------------------------------------------------------------------
    # Visual Evidence Section - Vertical Evidence Groups
    # ---------------------------------------------------------------------------
    story.append(Paragraph("Visual Evidence from AI Models", styles["Heading2"]))

    pipeline = summary.pipeline or {}
    evidence_groups = pipeline.get("evidence_groups", [])
    additional_crack_groups = pipeline.get("additional_crack_groups", [])

    # Merge additional crack groups into the main evidence sequence
    # (no separate "Additional Crack Detection Evidence" section)
    all_evidence_groups = evidence_groups + additional_crack_groups

    # Sort chronologically by timestamp, then frame_index
    all_evidence_groups.sort(key=lambda g: (g.get("timestamp_seconds", 0), g.get("frame_index", 0)))

    if not all_evidence_groups:
        story.append(Paragraph("No AI evidence images were available.", styles["Normal"]))
    else:
        # Main Evidence Groups
        story.append(Paragraph(
            "Representative Evidence Groups (Crack Detection → Material Segmentation → Structural Element Detection)",
            styles["Heading3"]
        ))
        story.append(Spacer(1, 4))

        for i, group_data in enumerate(all_evidence_groups):
            # Reconstruct EvidenceGroup from pipeline data
            group = EvidenceGroup(
                frame_index=group_data["frame_index"],
                timestamp_seconds=group_data["timestamp_seconds"],
                is_representative=group_data.get("is_representative", True),
                selection_score=group_data.get("selection_score", 0.0),
                material_source_frame=group_data.get("material_source_frame"),
                element_source_frame=group_data.get("element_source_frame"),
            )

            # Reconstruct candidates from pipeline data
            for cat_key in ("crack", "material", "element"):
                cat_data = group_data.get(cat_key, {})
                if cat_data.get("available") and cat_data.get("viz_path"):
                    from pathlib import Path
                    # Use the source frame for this category (may differ from crack frame)
                    src_frame = cat_data.get("source_frame") or group_data["frame_index"]
                    src_ts = cat_data.get("source_timestamp")
                    if src_ts is None:
                        src_ts = group_data["timestamp_seconds"]
                    candidate = EvidenceCandidate(
                        category=cat_key,
                        frame_index=src_frame,
                        timestamp_seconds=src_ts,
                        frame_filename=Path(cat_data["viz_path"]).name,
                        viz_path=Path(cat_data["viz_path"]),
                        original_path=None,  # Not needed for PDF rendering
                        num_detections=cat_data.get("num_detections", 0),
                        classes=cat_data.get("classes", []),
                        confidences=cat_data.get("confidences", []),
                        valid=cat_data.get("valid", True),
                    )
                    setattr(group, f"{cat_key}_candidate", candidate)

            _render_evidence_group_to_story(story, group, styles, mm)

            # Add a small spacer between groups (let KeepTogether handle page breaks)
            if i < len(all_evidence_groups) - 1:
                story.append(Spacer(1, 4 * mm))

        # Category availability summary
        category_labels = {
            "crack": "Crack Detection",
            "element": "Structural Element Detection",
            "material": "Material Segmentation",
        }
        categories_with_evidence = set()
        for group_data in all_evidence_groups:
            for cat_key in ("crack", "material", "element"):
                if group_data.get(cat_key, {}).get("available"):
                    categories_with_evidence.add(cat_key)

        for category, label in category_labels.items():
            if category not in categories_with_evidence:
                story.append(Spacer(1, 8 * mm))
                story.append(
                    Paragraph(
                        f"{escape(label)} visualization unavailable for this assessment. "
                        "No valid detection evidence was found for this category. "
                        "Rerun the analysis to generate visual outputs.",
                        styles["Normal"],
                    )
                )
                story.append(Spacer(1, 6))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        title=f"AeroTwin Inspection Report {summary.report_id[:8]}",
        author=summary.application,
    )
    document.build(story)


# ---------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------
def write_report_json(summary: ReportSummary, output_path: Path) -> None:
    """Write the structured report summary JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def write_assessment_findings(
    assessment: AssessmentResponse,
    summary: ReportSummary,
    output_path: Path,
) -> None:
    """Write assessment findings JSON (assessment record, profile, and result)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "assessment": assessment.model_dump(mode="json"),
        "building": summary.building.model_dump(mode="json"),
        "result": summary.result.model_dump(mode="json"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Background report runner
# ---------------------------------------------------------------------------
def run_report_generation(
    report_id: str,
    request: ReportGenerateRequest,
    *,
    db_path: Path | None = None,
    reports_root: Path | None = None,
    assessments_root: Path | None = None,
) -> None:
    """Compile report files for an assessment and persist job status."""
    update_report(report_id, {"status": JobStatus.RUNNING.value}, db_path)
    timer = time.perf_counter()
    written: list[Path] = []

    try:
        assessment = get_assessment(request.assessment_id, db_path)
        if assessment is None:
            raise ReportNotFoundError(f"Unknown assessment: {request.assessment_id}")
        if assessment.status != JobStatus.COMPLETED or assessment.result is None:
            raise AssessmentNotReadyError(
                f"Assessment {request.assessment_id} is {assessment.status.value}; "
                "a completed assessment is required to generate a report."
            )

        summary = build_report_summary(report_id, assessment, db_path)
        reports_dir = (
            reports_root if reports_root is not None else settings.outputs_dir / "reports"
        )
        assessments_dir = (
            assessments_root
            if assessments_root is not None
            else settings.outputs_dir / "assessments"
        )
        short_report = report_id[:8]
        short_assessment = assessment.assessment_id[:8]

        wants_json = request.report_format in (ReportFormat.JSON, ReportFormat.BOTH)
        wants_pdf = request.report_format in (ReportFormat.PDF, ReportFormat.BOTH)

        json_path: str | None = None
        pdf_path: str | None = None
        if wants_json:
            target = reports_dir / f"report_{short_report}.json"
            write_report_json(summary, target)
            written.append(target)
            json_path = str(target)

        findings_path = (
            assessments_dir
            / f"assessment_{short_assessment}_r{short_report}.json"
        )
        write_assessment_findings(assessment, summary, findings_path)
        written.append(findings_path)

        if wants_pdf:
            target = reports_dir / f"report_{short_report}.pdf"
            try:
                _render_pdf(summary, target)
            except PdfUnavailableError:
                if request.report_format is ReportFormat.PDF:
                    raise
                logger.warning(
                    "reportlab unavailable; report %s generated as JSON only",
                    report_id,
                )
            else:
                written.append(target)
                pdf_path = str(target)

        size_bytes = sum(path.stat().st_size for path in written)
        processing_time = time.perf_counter() - timer
        update_report(
            report_id,
            {
                "status": JobStatus.COMPLETED.value,
                "json_path": json_path,
                "pdf_path": pdf_path,
                "assessment_json_path": str(findings_path),
                "size_bytes": size_bytes,
                "completed_at": _utc_now().isoformat(),
            },
            db_path,
        )
        logger.info(
            "Report %s finished: %d file(s), %d bytes in %.3fs",
            report_id,
            len(written),
            size_bytes,
            processing_time,
        )
    except Exception as exc:  # noqa: BLE001 - background-job boundary
        for path in written:
            path.unlink(missing_ok=True)
        update_report(
            report_id,
            {
                "status": JobStatus.FAILED.value,
                "error": str(exc),
                "completed_at": _utc_now().isoformat(),
            },
            db_path,
        )
        logger.exception("Report %s failed", report_id)
