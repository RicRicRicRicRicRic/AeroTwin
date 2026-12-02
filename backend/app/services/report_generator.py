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
            # Material segmentation always yields a per-frame overlay; treat as
            # valid evidence and let visual/temporal dedup remove repetition.
            valid = True
            num_detections = 1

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
    )
    if not candidates:
        return []
    fps_value = fps if fps else 30.0
    return _select_category_evidence(candidates, category, fps_value)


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
    """
    pipeline: dict[str, Any] = {
        "crack_job_id": assessment.params.get("crack_job_id"),
        "element_job_id": assessment.params.get("element_job_id"),
        "crack_output_dir": None,
        "element_output_dir": None,
        "material_output_dir": None,
        "evidence": {},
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

            analysis_root = settings.saved_ai_analyses_dir / str(ai_analysis_id)
            frames_dir = analysis_root / "frames"
            category_specs = (
                ("crack", ("crack",), ("crack",)),
                ("element", ("element", "elements"), ("element", "elements")),
                ("material", ("material", "materials"), ("material", "materials")),
            )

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
                )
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

            logger.info(
                "Visual evidence for assessment %s resolved from saved analysis %s: "
                "%d image(s) across crack, element, and material outputs",
                assessment.assessment_id,
                ai_analysis_id,
                len(visual_maps),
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
    """Render the inspection report as a dynamically paginated A4 PDF."""
    try:
        from xml.sax.saxutils import escape

        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:
        raise PdfUnavailableError(
            "reportlab is not installed; PDF reports are unavailable "
            "(install with: pip install reportlab)."
        ) from exc

    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(
        Paragraph(
            f"{escape(summary.application)} &ndash; Inspection Report",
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
        ["Age (years)", f"{building.structure_age_years:g}"],
        ["Construction type", str(building.construction_type)],
        ["Stories", str(building.num_stories)],
        ["Code compliance", str(building.code_compliance)],
        ["Structural system", _enum_value(building.structural_system)],
        ["Ductility class", _enum_value(building.ductility_class)],
        ["Site class", _enum_value(building.site_class)],
        ["Liquefaction", _enum_value(building.liquefaction_susceptibility)],
        ["Irregularities", _enum_value(building.irregularity_status)],
        ["Seismic retrofit", _enum_value(building.retrofit_status)],
        ["Notes", building.notes or "-"],
    ]
    story.append(Paragraph("Building Profile", styles["Heading2"]))
    story.append(_styled_table(profile_rows))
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
            f"Coverage: {result.coverage:.2f}%",
            styles["Normal"],
        )
    )
    factor_rows = [
        ["Factor", "Value", "Weight", "Contribution"],
        *[
            [
                factor.name,
                "n/a" if factor.value is None else f"{factor.value:.4f}",
                f"{factor.weight:.4f}",
                "n/a" if factor.contribution is None else f"{factor.contribution:.4f}",
            ]
            for factor in result.factors
        ],
    ]
    story.append(_styled_table(factor_rows))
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

    story.append(Paragraph("Recommendations", styles["Heading2"]))
    for recommendation in result.recommendations:
        story.append(Paragraph(f"&bull; {escape(recommendation)}", styles["Normal"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Visual Evidence from AI Models", styles["Heading2"]))
    category_labels = {
        "crack": "Crack Detection",
        "element": "Structural Element Detection",
        "material": "Material Segmentation",
    }
    categories_found: set[str] = set()
    maps_embedded = 0
    last_category: str | None = None

    # Index evidence details by (category, frame_index) for enriched captions.
    evidence_index: dict[str, dict[int, dict[str, Any]]] = {}
    for category, entries in (summary.evidence_details or {}).items():
        index: dict[int, dict[str, Any]] = {}
        for entry in entries or []:
            index[int(entry.get("frame_index", -1))] = entry
        evidence_index[category] = index

    for map_path in summary.visual_maps:
        image_path = Path(map_path)
        if not image_path.is_file():
            logger.warning("Evidence image does not exist; skipping: %s", image_path)
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Evidence image is unreadable; skipping: %s", image_path)
            continue

        category = _canonical_evidence_category(image_path)
        if category is None:
            logger.warning("Evidence image has unknown category; skipping: %s", image_path)
            continue

        categories_found.add(category)
        if category != last_category:
            story.append(Paragraph(escape(category_labels[category]), styles["Heading3"]))
            last_category = category

        height, width = image.shape[:2]
        scaled_height = VISUAL_MAP_WIDTH_MM * height / max(width, 1)
        story.append(
            Image(
                str(image_path),
                width=VISUAL_MAP_WIDTH_MM * mm,
                height=scaled_height * mm,
            )
        )

        frame_id = _extract_frame_id(image_path.name)
        entry = evidence_index.get(category, {}).get(frame_id or -1, {}) if frame_id is not None else {}
        parts = [image_path.name]
        if frame_id is not None:
            parts.append(f"frame {frame_id}")
        ts = entry.get("timestamp_seconds")
        if ts is not None:
            parts.append(f"t={ts}s")
        classes = entry.get("classes") or []
        confs = entry.get("confidences") or []
        if classes:
            class_conf = ", ".join(
                f"{label} {conf:.2f}" for label, conf in zip(classes, confs)
            )
            parts.append(f"[{class_conf}]")
        story.append(
            Paragraph(escape("Evidence image: " + " | ".join(parts)), styles["Italic"])
        )
        story.append(Spacer(1, 6))
        maps_embedded += 1

    # Check each canonical category exactly once. A category with no retained
    # evidence (e.g. every element frame had no detection) shows a single
    # unavailable message rather than empty-detection placeholder images.
    for category, label in category_labels.items():
        if category not in categories_found:
            retained_count = 0
            entries = (summary.evidence_details or {}).get(category) or []
            for entry in entries:
                if entry.get("retained"):
                    retained_count += 1
            detail = f" ({retained_count} retained candidate(s) before filtering)" if entries else ""
            story.append(
                Paragraph(
                    f"{escape(label)} visualization unavailable for this assessment. "
                    f"No valid {category.lower()} detection evidence was selected.{detail} "
                    "Rerun the analysis to generate visual outputs.",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 6))

    if maps_embedded == 0:
        story.append(Paragraph("No AI evidence images were available.", styles["Normal"]))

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
