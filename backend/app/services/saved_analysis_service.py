"""Saved AI Analysis persistence service (Phase 5: Analysis Persistence).

Persists completed AI inspection results (crack mapping, structural element
detection, material segmentation) into durable storage so they survive
temporary job-directory cleanup and can be linked to Building Profiles.

Architecture:
  data/saved_ai_analyses/{analysis_id}/
    crack/          masks, overlays, metrics.json, manifest.json
    elements/       masks, elements.json, metrics.json, manifest.json
    materials/      raw DMS46 masks, colorized, manifest.json
    frames/         source frame references
    metadata/       analysis record snapshot

All file references are stored as database-relative paths. Large assets are
never stored inside SQLite BLOB columns.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.config import settings
from ..core.database import get_connection

logger = logging.getLogger("aerotwin.saved_analysis")

#: Subdirectory layout under each saved analysis (new visual-result structure).
_CATEGORY_SUBDIRS: tuple[str, ...] = (
    "frames",
    "visual_results",
    "visual_results/crack",
    "visual_results/element",
    "visual_results/material",
    "metadata",
)

#: File categories used when registering output references.
_CATEGORY_CRACK = "crack"
_CATEGORY_ELEMENT = "element"
_CATEGORY_MATERIAL = "material"
_CATEGORY_FRAME = "frame"
_CATEGORY_METADATA = "metadata"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


#: Frame index regex for extracting frame numbers from filenames.
_FRAME_INDEX_RE = re.compile(r"(\d+)")


def _frame_index_from_filename(filename: str) -> int:
    """Extract trailing numeric frame index from a filename (frame_000042.jpg -> 42)."""
    digits = _FRAME_INDEX_RE.findall(Path(filename).stem)
    if not digits:
        return 0
    try:
        return int(digits[-1])
    except (TypeError, ValueError):
        return 0


def _ensure_analysis_dir(analysis_id: str) -> Path:
    """Create (idempotent) the persistent directory tree for *analysis_id*."""
    root = settings.saved_ai_analyses_dir / analysis_id
    for sub in _CATEGORY_SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _relative_within_data_dir(path: Path) -> str:
    """Return *path* as a path relative to the data dir, or absolute if outside."""
    try:
        return str(path.resolve().relative_to(settings.data_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _copy_file(src: Path, dst: Path) -> None:
    """Copy *src* to *dst*, creating parent directories."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _job_output_dir(job_id: str, db_path: Path | None = None) -> Path | None:
    """Return the output_dir of a processing job, or None."""
    from ..core.database import get_job_record

    row = get_job_record(job_id, db_path)
    if row is None or not row["output_dir"]:
        return None
    return Path(str(row["output_dir"]))


def _gather_job_outputs(job_id: str, category: str, db_path: Path | None = None) -> list[tuple[str, Path, str]]:
    """Return (relative_path, original_path, file_type) tuples for a job's outputs.

    Only collects files that are final visual results (overlays, original frames)
    — raw masks are intentionally excluded.
    """
    out_dir = _job_output_dir(job_id, db_path)
    if out_dir is None or not out_dir.is_dir():
        return []

    # Prefixes for final visual results (not raw masks)
    visual_prefixes = {
        "crack": ("crack_overlay_", "frame_", "metrics.json", "manifest.json"),
        "element": ("element_", "frame_", "elements.json", "metrics.json", "manifest.json"),
        "material": ("material_overlay_", "frame_", "manifest.json"),
    }
    prefixes = visual_prefixes.get(category, ())

    results: list[tuple[str, Path, str]] = []
    for path in sorted(out_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        # Skip raw mask files
        if name.startswith("mask_"):
            continue
        matches = any(name.startswith(p) or name == p for p in prefixes)
        if matches:
            rel = _relative_within_data_dir(path)
            results.append((rel, path, path.suffix.lower().lstrip(".") or "json"))
    return results


def save_ai_analysis(
    *,
    analysis_name: str,
    crack_job_id: str,
    element_job_id: str,
    material_job_id: str,
    source_video_filename: str,
    frames_processed: int,
    inspection_date: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Persist a completed three-model AI analysis durably."""
    from ..core.database import get_job_record

    jobs: dict[str, Any] = {}
    for label, job_id in (
        ("crack", crack_job_id),
        ("element", element_job_id),
        ("material", material_job_id),
    ):
        row = get_job_record(job_id, db_path)
        if row is None:
            raise ValueError(f"Unknown {label} job: {job_id}")
        if str(row["status"]) != "completed":
            raise ValueError(
                f"{label} job {job_id} is {row['status']}; only completed jobs can be saved"
            )
        jobs[label] = row

    with get_connection(db_path) as connection:
        existing = connection.execute(
            """
            SELECT id FROM saved_ai_analyses
            WHERE inspection_job_id = ? OR (inspection_job_id = ? AND analysis_name = ?)
            """,
            (crack_job_id, crack_job_id, analysis_name),
        ).fetchone()
        if existing is not None:
            raise ValueError(
                f"AI analysis already saved for inspection job {crack_job_id} "
                f"(analysis id {existing['id']})"
            )

    analysis_id = uuid.uuid4().hex
    now = _utc_now()
    inspection_date_value = inspection_date or now.date().isoformat()

    crack_metrics = jobs["crack"]["metrics_json"]
    element_metrics = jobs["element"]["metrics_json"]
    material_metrics = jobs["material"]["metrics_json"]

    manifest: dict[str, Any] = {
        "analysis_id": analysis_id,
        "analysis_name": analysis_name,
        "source_video_filename": source_video_filename,
        "inspection_date": inspection_date_value,
        "frames_processed": frames_processed,
        "crack_job_id": crack_job_id,
        "element_job_id": element_job_id,
        "material_job_id": material_job_id,
        "saved_at": now.isoformat(),
        "frames": [],
        "categories": {},
    }

    analysis_root = _ensure_analysis_dir(analysis_id)
    output_records: list[dict[str, Any]] = []

    # Gather outputs per category from job output directories
    category_outputs: dict[str, list[tuple[str, Path, str]]] = {}
    for category, job_id in (
        (_CATEGORY_CRACK, crack_job_id),
        (_CATEGORY_ELEMENT, element_job_id),
        (_CATEGORY_MATERIAL, material_job_id),
    ):
        outputs = _gather_job_outputs(job_id, category, db_path)
        category_outputs[category] = outputs
        manifest["categories"][category] = []

    # Build per-frame index: map frame index -> paths to all visual results
    frame_entries: dict[int, dict[str, Any]] = {}

    for category, outputs in category_outputs.items():
        for relative_path, original_path, file_type in outputs:
            frame_idx = _frame_index_from_filename(Path(original_path).stem)
            if frame_idx not in frame_entries:
                frame_entries[frame_idx] = {
                    "frame_index": frame_idx,
                    "original_frame_path": None,
                    "crack_visualization_path": None,
                    "element_visualization_path": None,
                    "material_visualization_path": None,
                }

            dest_dir = analysis_root / "visual_results" / category
            dest = dest_dir / Path(original_path).name

            try:
                _copy_file(original_path, dest)
                dest_rel = _relative_within_data_dir(dest)
                output_records.append(
                    {
                        "analysis_id": analysis_id,
                        "category": category,
                        "file_type": file_type,
                        "relative_path": dest_rel,
                        "original_path": str(original_path),
                        "frame_reference": Path(original_path).stem,
                        "created_at": now.isoformat(),
                    }
                )
                manifest["categories"][category].append(
                    {
                        "file_type": file_type,
                        "relative_path": dest_rel,
                        "frame_reference": Path(original_path).stem,
                    }
                )

                # Map to the appropriate frame entry field
                stem = Path(original_path).stem
                if category == _CATEGORY_FRAME:
                    frame_entries[frame_idx]["original_frame_path"] = dest_rel
                elif category == _CATEGORY_CRACK and stem.startswith("crack_overlay_"):
                    frame_entries[frame_idx]["crack_visualization_path"] = dest_rel
                elif category == _CATEGORY_ELEMENT and stem.startswith("element_"):
                    frame_entries[frame_idx]["element_visualization_path"] = dest_rel
                elif category == _CATEGORY_MATERIAL and stem.startswith("material_overlay_"):
                    frame_entries[frame_idx]["material_visualization_path"] = dest_rel

            except OSError as exc:
                logger.warning("Failed to copy %s -> %s: %s", original_path, dest, exc)

    # Save original frames: copy from crack job output (contains frame_*.jpg copies)
    frames_src = _job_output_dir(crack_job_id, db_path)
    if frames_src and frames_src.is_dir():
        frames_dir = analysis_root / "frames"
        frame_refs: list[str] = []
        for path in sorted(frames_src.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem.startswith("frame_"):
                frame_idx = _frame_index_from_filename(path.stem)
                if frame_idx not in frame_entries:
                    frame_entries[frame_idx] = {
                        "frame_index": frame_idx,
                        "original_frame_path": None,
                        "crack_visualization_path": None,
                        "element_visualization_path": None,
                        "material_visualization_path": None,
                    }
                dest = frames_dir / path.name
                try:
                    _copy_file(path, dest)
                    dest_rel = _relative_within_data_dir(dest)
                    output_records.append(
                        {
                            "analysis_id": analysis_id,
                            "category": _CATEGORY_FRAME,
                            "file_type": path.suffix.lower().lstrip("."),
                            "relative_path": dest_rel,
                            "original_path": str(path),
                            "frame_reference": path.stem,
                            "created_at": now.isoformat(),
                        }
                    )
                    frame_refs.append(dest_rel)
                    if frame_idx in frame_entries:
                        frame_entries[frame_idx]["original_frame_path"] = dest_rel
                except OSError as exc:
                    logger.warning("Failed to copy frame %s: %s", path, exc)
        manifest["categories"]["frames"] = frame_refs

    # Build ordered frames list
    frames_list = [frame_entries[idx] for idx in sorted(frame_entries.keys())]
    manifest["frames"] = frames_list

    manifest_path = analysis_root / "metadata" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO saved_ai_analyses (
                id, analysis_name, inspection_job_id, source_video_filename,
                inspection_date, frames_processed,
                crack_analysis_status, element_analysis_status, material_analysis_status,
                crack_metrics, element_metrics, material_metrics,
                output_manifest, saved_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                analysis_name,
                crack_job_id,
                source_video_filename,
                inspection_date_value,
                frames_processed,
                str(jobs["crack"]["status"]),
                str(jobs["element"]["status"]),
                str(jobs["material"]["status"]),
                crack_metrics,
                element_metrics,
                material_metrics,
                json.dumps(manifest),
                now.isoformat(),
                now.isoformat(),
            ),
        )
        for record in output_records:
            connection.execute(
                """
                INSERT INTO saved_ai_analysis_outputs (
                    analysis_id, category, file_type, relative_path,
                    original_path, frame_reference, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["analysis_id"],
                    record["category"],
                    record["file_type"],
                    record["relative_path"],
                    record["original_path"],
                    record["frame_reference"],
                    record["created_at"],
                ),
            )

    logger.info(
        "Saved AI analysis %s (%s): %d outputs across crack/elements/materials",
        analysis_id,
        analysis_name,
        len(output_records),
    )

    return {
        "id": analysis_id,
        "analysis_name": analysis_name,
        "inspection_job_id": crack_job_id,
        "source_video_filename": source_video_filename,
        "inspection_date": inspection_date_value,
        "frames_processed": frames_processed,
        "crack_analysis_status": jobs["crack"]["status"],
        "element_analysis_status": jobs["element"]["status"],
        "material_analysis_status": jobs["material"]["status"],
        "saved_at": now.isoformat(),
        "created_at": now.isoformat(),
        "output_count": len(output_records),
    }


def list_saved_analyses(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all saved AI analyses, newest first. Only completed analyses."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT * FROM saved_ai_analyses
            WHERE crack_analysis_status = 'completed'
              AND element_analysis_status = 'completed'
              AND material_analysis_status = 'completed'
            ORDER BY created_at DESC
            """
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "id": row["id"],
                "analysis_name": row["analysis_name"],
                "inspection_job_id": row["inspection_job_id"],
                "source_video_filename": row["source_video_filename"],
                "inspection_date": row["inspection_date"],
                "frames_processed": row["frames_processed"],
                "crack_analysis_status": row["crack_analysis_status"],
                "element_analysis_status": row["element_analysis_status"],
                "material_analysis_status": row["material_analysis_status"],
                "crack_metrics": json.loads(row["crack_metrics"]) if row["crack_metrics"] else None,
                "element_metrics": json.loads(row["element_metrics"]) if row["element_metrics"] else None,
                "material_metrics": json.loads(row["material_metrics"]) if row["material_metrics"] else None,
                "output_manifest": json.loads(row["output_manifest"]) if row["output_manifest"] else None,
                "saved_at": row["saved_at"],
                "created_at": row["created_at"],
            }
        )
    return results


def get_saved_analysis(analysis_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return one saved analysis by id, or None."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM saved_ai_analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "analysis_name": row["analysis_name"],
        "inspection_job_id": row["inspection_job_id"],
        "source_video_filename": row["source_video_filename"],
        "inspection_date": row["inspection_date"],
        "frames_processed": row["frames_processed"],
        "crack_analysis_status": row["crack_analysis_status"],
        "element_analysis_status": row["element_analysis_status"],
        "material_analysis_status": row["material_analysis_status"],
        "crack_metrics": json.loads(row["crack_metrics"]) if row["crack_metrics"] else None,
        "element_metrics": json.loads(row["element_metrics"]) if row["element_metrics"] else None,
        "material_metrics": json.loads(row["material_metrics"]) if row["material_metrics"] else None,
        "output_manifest": json.loads(row["output_manifest"]) if row["output_manifest"] else None,
        "saved_at": row["saved_at"],
        "created_at": row["created_at"],
    }


def get_analysis_outputs(analysis_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all output file references for a saved analysis."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT category, file_type, relative_path, original_path, frame_reference
            FROM saved_ai_analysis_outputs
            WHERE analysis_id = ?
            ORDER BY category, file_type, relative_path
            """,
            (analysis_id,),
        ).fetchall()
    return [
        {
            "category": row["category"],
            "file_type": row["file_type"],
            "relative_path": row["relative_path"],
            "original_path": row["original_path"],
            "frame_reference": row["frame_reference"],
        }
        for row in rows
    ]


def analysis_exists_for_job(crack_job_id: str, db_path: Path | None = None) -> bool:
    """Return True if a completed analysis already exists for this crack job id."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT id FROM saved_ai_analyses WHERE inspection_job_id = ?",
            (crack_job_id,),
        ).fetchone()
    return row is not None