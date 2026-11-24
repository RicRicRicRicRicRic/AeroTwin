#!/usr/bin/env python3
"""Diagnose one saved AeroTwin AI analysis and its persisted outputs.

Run from the AeroTwin project root (or place this file in the project root):
    python debug_trace2.py

Optional:
    python debug_trace2.py --analysis-id <ID>
    python debug_trace2.py --db path/to/aerotwin.db --analysis-id <ID>

This script is read-only. It does not modify the database or saved analysis.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_ANALYSIS_ID = "f0362b6292a347509a4c0a51fcfb21f1"
DEFAULT_DB_RELATIVE = Path("data") / "aerotwin.db"
MAX_TEXT_CHARS = 12000
MAX_OUTPUT_RECORDS = 100


def find_project_root(script_dir: Path) -> Path:
    """Find the directory containing backend/app from the script or current cwd."""
    candidates = [script_dir, Path.cwd()]
    for base in tuple(candidates):
        candidates.extend(base.parents)
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "backend" / "app").is_dir():
            return candidate
    # A sensible fallback for the usual project-root placement.
    return Path.cwd().resolve()


def get_value(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict, SQLAlchemy-like object, or other record."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except Exception:
            pass
    return getattr(obj, key, default)


def parse_json_if_needed(value: Any, field_name: str) -> Any:
    """Parse JSON strings without failing the whole diagnostic on invalid JSON."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    if stripped[0] not in "[{\"" and stripped not in ("true", "false", "null"):
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        print(f"[WARN] {field_name} looks like JSON text but could not be parsed: {exc}")
        return value


def print_json(label: str, value: Any, max_chars: int = MAX_TEXT_CHARS) -> None:
    print(f"\n=== {label} ===")
    try:
        rendered = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = repr(value)
    if len(rendered) > max_chars:
        print(rendered[:max_chars])
        print(f"... [truncated; {len(rendered)} characters total]")
    else:
        print(rendered)


def print_metric_fields(label: str, value: Any) -> None:
    parsed = parse_json_if_needed(value, label)
    print_json(label, parsed)
    if isinstance(parsed, dict):
        print(f"{label} keys: {list(parsed.keys())}")
        # Print common summary fields explicitly, even if missing.
        common = (
            "frames_analyzed",
            "frames_processed",
            "frames_with_cracks",
            "mean_area_ratio",
            "mean_crack_area_ratio",
            "mean_width_px",
            "mean_crack_width_px",
            "mean_length_px",
            "mean_crack_length_px",
            "longest_crack_px",
            "total_crack_pixels",
            "unique_crack_defects",
            "raw_crack_observations",
            "elements_by_label",
            "element_damage_states",
            "class_distribution",
            "material_distribution",
        )
        for key in common:
            if key in parsed:
                print(f"  {key}: {parsed[key]!r}")


def normalize_output_records(outputs: Any) -> list[Any]:
    if outputs is None:
        return []
    if isinstance(outputs, list):
        return outputs
    if isinstance(outputs, tuple):
        return list(outputs)
    if isinstance(outputs, dict):
        # Some service implementations return a category->records mapping.
        records: list[Any] = []
        for category, value in outputs.items():
            if isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, dict):
                        copied = dict(item)
                        copied.setdefault("category", category)
                        records.append(copied)
                    else:
                        records.append({"category": category, "value": item})
            else:
                records.append({"category": category, "value": value})
        return records
    try:
        return list(outputs)
    except TypeError:
        return [outputs]


def output_record_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, dict):
        return record
    if hasattr(record, "__dict__"):
        return {k: v for k, v in vars(record).items() if not k.startswith("_")}
    return {"value": record}


def infer_category(record: dict[str, Any]) -> str:
    for key in ("category", "type", "kind", "output_type", "model", "stage", "name"):
        value = record.get(key)
        if value is not None:
            return str(value)
    path = infer_path(record)
    if path:
        lower = path.lower()
        for token in ("crack", "element", "structural", "material", "frame", "overlay", "mask"):
            if token in lower:
                return token
    return "(category not identified)"


def infer_path(record: dict[str, Any]) -> str | None:
    for key in (
        "path", "file_path", "relative_path", "output_path", "uri", "filename",
        "file_name", "storage_path", "local_path",
    ):
        value = record.get(key)
        if isinstance(value, (str, Path)):
            return str(value)
    return None


def extract_frame_id(text: str) -> str | None:
    patterns = (
        r"(?:frame|mask|overlay)[_\-]?(\d{3,})",
        r"(?:^|[/\\])(\d{3,})(?:\.[a-zA-Z0-9]+)?$",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def inspect_outputs(outputs: Any, project_root: Path) -> None:
    records = normalize_output_records(outputs)
    print("\n=== SAVED OUTPUT RECORDS ===")
    print(f"Output record count: {len(records)}")
    if not records:
        print("[WARN] No output records were returned by get_analysis_outputs().")
        return

    category_counts: Counter[str] = Counter()
    frame_ids_by_category: dict[str, set[str]] = defaultdict(set)
    missing_paths: list[str] = []
    existing_paths: list[str] = []

    for index, raw_record in enumerate(records):
        record = output_record_dict(raw_record)
        category = infer_category(record)
        category_counts[category] += 1
        path_value = infer_path(record)
        frame_value = record.get("frame_id") or record.get("frame_number") or record.get("source_frame")
        frame_id = str(frame_value) if frame_value is not None else (extract_frame_id(path_value) if path_value else None)
        if frame_id:
            frame_ids_by_category[category].add(frame_id)

        if path_value:
            path = Path(path_value)
            resolved = path if path.is_absolute() else (project_root / path)
            exists = resolved.exists()
            path_line = f"path={path_value!r} | resolved={str(resolved)!r} | exists={exists}"
            (existing_paths if exists else missing_paths).append(str(resolved))
        else:
            path_line = "path=(no recognized path field)"

        if index < MAX_OUTPUT_RECORDS:
            print(f"\n[{index}] category={category!r} frame_id={frame_id!r}")
            print(path_line)
            print("record:", json.dumps(record, indent=2, ensure_ascii=False, default=str)[:3000])

    if len(records) > MAX_OUTPUT_RECORDS:
        print(f"\n... omitted {len(records) - MAX_OUTPUT_RECORDS} additional output records")

    print("\nOutput counts by inferred category:")
    for category, count in category_counts.most_common():
        ids = frame_ids_by_category.get(category, set())
        print(f"  {category}: {count} records; {len(ids)} distinct frame IDs")

    print(f"\nRecognized paths that exist: {len(existing_paths)}")
    print(f"Recognized paths that are missing: {len(missing_paths)}")
    for missing in missing_paths[:30]:
        print(f"  MISSING: {missing}")


def inspect_database(db_path: Path, analysis_id: str) -> None:
    print("\n=== SQLITE DATABASE CHECK ===")
    print(f"Database: {db_path}")
    if not db_path.is_file():
        print("[WARN] Database file does not exist at this path; skipping direct SQLite inspection.")
        return

    try:
        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        print(f"[WARN] Could not open database: {exc}")
        return

    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        print("Tables:", [row[0] for row in tables])

        matched_any = False
        for table_row in tables:
            table = table_row[0]
            # Table names come from sqlite_master; quote embedded quotes defensively.
            escaped_table = table.replace('"', '""')
            columns = connection.execute(f'PRAGMA table_info("{escaped_table}")').fetchall()
            column_names = [row[1] for row in columns]
            candidate_columns = [
                name for name in column_names
                if name.lower() in {"id", "ai_analysis_id", "saved_analysis_id", "analysis_id"}
            ]
            for column in candidate_columns:
                escaped_column = column.replace('"', '""')
                query = f'SELECT * FROM "{escaped_table}" WHERE "{escaped_column}" = ? LIMIT 5'
                try:
                    rows = connection.execute(query, (analysis_id,)).fetchall()
                except sqlite3.Error:
                    continue
                if rows:
                    matched_any = True
                    print(f"\nRows in {table!r} matching {column!r}={analysis_id!r}:")
                    for row in rows:
                        data = dict(row)
                        print_json(f"{table} row", data, max_chars=5000)
        if not matched_any:
            print("No rows found by exact analysis-ID match in common ID columns.")
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a saved AeroTwin AI analysis (read-only).")
    parser.add_argument("--analysis-id", default=DEFAULT_ANALYSIS_ID, help="Saved AI analysis ID")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database path (default: <project root>/data/aerotwin.db)")
    parser.add_argument("--skip-db-inspection", action="store_true", help="Skip direct SQLite schema/row inspection")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = find_project_root(script_dir)
    db_path = (args.db if args.db is not None else project_root / DEFAULT_DB_RELATIVE).expanduser().resolve()

    # Ensure `backend.app...` imports work even if the script is launched elsewhere.
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    print("=" * 78)
    print("AEROTWIN AI — SAVED ANALYSIS DIAGNOSTIC (READ ONLY)")
    print("=" * 78)
    print(f"Project root : {project_root}")
    print(f"Database     : {db_path}")
    print(f"Analysis ID  : {args.analysis_id}")

    try:
        from backend.app.services.saved_analysis_service import get_saved_analysis, get_analysis_outputs
    except Exception as exc:
        print("\n[ERROR] Could not import saved_analysis_service.")
        print(f"Reason: {type(exc).__name__}: {exc}")
        print("Run this script from the AeroTwin project environment where backend dependencies are installed.")
        return 2

    for function in (get_saved_analysis, get_analysis_outputs):
        try:
            print(f"{function.__name__} signature: {inspect.signature(function)}")
        except (TypeError, ValueError):
            pass

    try:
        saved = get_saved_analysis(args.analysis_id, str(db_path))
    except Exception as exc:
        print("\n[ERROR] get_saved_analysis() failed.")
        print(f"Reason: {type(exc).__name__}: {exc}")
        return 3

    if saved is None:
        print("\n[ERROR] No saved analysis was returned for this ID.")
        print("Check the analysis ID and database path.")
        return 4

    print("\n=== SAVED ANALYSIS RECORD ===")
    if isinstance(saved, dict):
        print("Record type: dict")
        print("Record keys:", list(saved.keys()))
    else:
        print("Record type:", type(saved).__name__)
        print("Record attributes:", [name for name in dir(saved) if not name.startswith("_")][:80])

    # Print key identity and relationship fields without dumping binary or huge objects.
    for key in (
        "id", "ai_analysis_id", "analysis_name", "inspection_job_id", "job_id",
        "source_video_filename", "status", "saved_at", "created_at", "building_profile_id",
    ):
        value = get_value(saved, key)
        if value is not None:
            print(f"{key}: {value!r}")

    crack_metrics = parse_json_if_needed(get_value(saved, "crack_metrics"), "crack_metrics")
    element_metrics = parse_json_if_needed(get_value(saved, "element_metrics"), "element_metrics")
    material_metrics = parse_json_if_needed(get_value(saved, "material_metrics"), "material_metrics")
    output_manifest = parse_json_if_needed(get_value(saved, "output_manifest"), "output_manifest")

    print_metric_fields("CRACK METRICS", crack_metrics)
    print_metric_fields("ELEMENT METRICS", element_metrics)
    print_metric_fields("MATERIAL METRICS", material_metrics)
    print_json("OUTPUT MANIFEST", output_manifest)

    try:
        outputs = get_analysis_outputs(args.analysis_id, str(db_path))
    except Exception as exc:
        print("\n[ERROR] get_analysis_outputs() failed.")
        print(f"Reason: {type(exc).__name__}: {exc}")
        outputs = None

    inspect_outputs(outputs, project_root)

    if not args.skip_db_inspection:
        inspect_database(db_path, args.analysis_id)

    print("\n" + "=" * 78)
    print("DIAGNOSTIC COMPLETE — no database or analysis files were modified.")
    print("=" * 78)
    print("\nPlease provide the complete terminal output when asking for the next debugging step.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
