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

import cv2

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

#: PDF width for embedded evidence images.
VISUAL_MAP_WIDTH_MM: float = 150.0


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

    # A visual result should contain some contrast. Do not require a minimum
    # detection area or confidence here: those decisions belong to inference.
    if int(gray.max()) == int(gray.min()):
        return 0.0
    return float(gray.std())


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
                logger.debug("No per-frame crack metrics for %s", path.name)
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
        prefix = f"{category}_"
        for path in output_dir.iterdir():
            if not path.is_file() or not path.name.startswith(prefix):
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            score = _visual_evidence_score(path)
            if score > 0:
                selected.append((score, str(path)))

    return selected


def _select_evidence_frames_no_limit(
    output_dir: Path,
    category: str,
    assessment: Any | None = None,
) -> list[str]:
    """Return all eligible evidence frames in chronological frame order.

    Exact duplicate files are removed. Merely similar views of the same facade
    are retained, because they may contain different AI predictions.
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
            continue

        chosen.append(str(path))
        seen_paths.add(normalized_path)
        if file_hash is not None:
            seen_hashes.add(file_hash)

    return chosen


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
    if max_frames not in (None, 0):
        logger.warning(
            "Ignoring legacy max_frames=%s for %s evidence; unlimited selection is active",
            max_frames,
            category,
        )
    return _select_evidence_frames_no_limit(
        output_dir, category, assessment=assessment
    )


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
    """Locate saved visual evidence for crack, element, and material outputs."""
    pipeline: dict[str, Any] = {
        "crack_job_id": assessment.params.get("crack_job_id"),
        "element_job_id": assessment.params.get("element_job_id"),
        "crack_output_dir": None,
        "element_output_dir": None,
        "material_output_dir": None,
    }

    visual_maps: list[str] = []
    ai_analysis_id = assessment.params.get("ai_analysis_id")

    if ai_analysis_id:
        from ..services.saved_analysis_service import (
            get_analysis_outputs,
            get_saved_analysis,
        )

        saved = get_saved_analysis(ai_analysis_id, db_path)
        if saved is not None:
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

            analysis_root = settings.saved_ai_analyses_dir / str(ai_analysis_id)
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

                selected = _select_evidence_frames_from_outputs(
                    category_dir,
                    category,
                    assessment=assessment,
                )
                visual_maps.extend(selected)
                pipeline[f"{category}_output_dir"] = str(category_dir)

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
                visual_maps = _select_evidence_frames_from_outputs(
                    crack_output,
                    "crack",
                    assessment=assessment,
                )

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
    if filename.startswith(("material_", "material-overlay_")):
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
        ["Construction type", building.construction_type.value],
        ["Stories", str(building.num_stories)],
        ["Code compliance", building.code_compliance.value],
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
    factor_rows = [
        ["Factor", "Value", "Weight", "Contribution"],
        *[
            [
                factor.name,
                f"{factor.value:.4f}",
                f"{factor.weight:.4f}",
                f"{factor.contribution:.4f}",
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
        source_label = (
            f"{image_path.name} (frame {frame_id})"
            if frame_id is not None
            else image_path.name
        )
        story.append(
            Paragraph(escape(f"Evidence image: {source_label}"), styles["Italic"])
        )
        story.append(Spacer(1, 6))
        maps_embedded += 1

    # Check each canonical category exactly once. This avoids contradictory
    # unavailable messages caused by checking singular and plural aliases.
    for category, label in category_labels.items():
        if category not in categories_found:
            story.append(
                Paragraph(
                    f"{escape(label)} visualization unavailable for this assessment. "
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
