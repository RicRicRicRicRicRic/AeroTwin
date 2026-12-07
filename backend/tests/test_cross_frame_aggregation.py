"""Unit and integration tests for Phase 6 cross-frame aggregation.

Covers the geometry helpers (frame-index parsing, bounding-box IoU), the greedy
best-IoU-first deduplication (including the one-entity-per-frame guard and frame
gaps), mask/JSON observation extraction, entity building with provenance, the
database registry tables, the background job, and the two API routes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.database import (
    create_job_record,
    get_connection,
    init_database,
    update_job_record,
)
from app.main import app
from app.schemas.defect_registry import AggregationRequest, DefectObservation, DefectRegistry
from app.schemas.processing import JobStatus
from app.services.cross_frame_aggregator import (
    JOB_TYPE_AGGREGATION,
    EntityAccumulator,
    FrameObservations,
    bbox_iou,
    build_crack_entities,
    build_element_entities,
    deduplicate_observations,
    extract_crack_frames,
    extract_element_frames,
    frame_index_from_filename,
    load_aggregation_run,
    run_aggregation_job,
)

MASK_SHAPE: tuple[int, int] = (40, 80)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return init_database(tmp_path / "aerotwin.db")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def observation(
    frame_index: int,
    x: int = 0,
    y: int = 0,
    width: int = 20,
    height: int = 20,
    **extra: object,
) -> DefectObservation:
    return DefectObservation(
        frame_filename=f"frame_{frame_index:06d}.jpg",
        frame_index=frame_index,
        x=x,
        y=y,
        width=width,
        height=height,
        **extra,
    )


def write_crack_job(
    db_path: Path | None,
    job_id: str,
    masks: list[np.ndarray],
    *,
    video_filename: str = "phase6_video",
) -> Path:
    """Register a completed crack-mapping job and write its masks/metrics sidecar."""
    out_dir = settings.crack_maps_dir / video_filename / f"job_{job_id[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for index, mask in enumerate(masks):
        frame_id = f"{index:06d}"
        written = cv2.imwrite(str(out_dir / f"crack_mask_{frame_id}.png"), mask.astype(np.uint8) * 255)
        assert written
        names.append(f"frame_{frame_id}.jpg")
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": {}, "frames": [{"frame_filename": name} for name in names]}),
        encoding="utf-8",
    )
    create_job_record(
        job_type="crack_mapping",
        video_filename=video_filename,
        params_json=json.dumps({"frames_path": f"{video_filename}/x"}),
        job_id=job_id,
        db_path=db_path,
    )
    update_job_record(
        job_id,
        {"status": JobStatus.COMPLETED.value, "output_dir": str(out_dir)},
        db_path,
    )
    return out_dir


def crack_bar(x: int, y: int, width: int = 12) -> np.ndarray:
    """A single horizontal 3-px-tall crack component inside ``MASK_SHAPE``."""
    mask = np.zeros(MASK_SHAPE, dtype=bool)
    mask[y : y + 3, x : x + width] = True
    return mask


def register_aggregation_job(
    db_path: Path, job_id: str, params: AggregationRequest
) -> None:
    """Create a pending aggregation job row, as the API route would."""
    create_job_record(
        job_type=JOB_TYPE_AGGREGATION,
        video_filename="phase6_video",
        params_json=params.model_dump_json(),
        job_id=job_id,
        db_path=db_path,
    )



def frame(frame_index: int, *observations: DefectObservation) -> FrameObservations:
    return FrameObservations(
        frame_filename=f"frame_{frame_index:06d}.jpg",
        frame_index=frame_index,
        frame_id=f"{frame_index:06d}",
        observations=observations,
    )



# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def test_frame_index_from_filename_parses_trailing_digits() -> None:
    assert frame_index_from_filename("frame_000042.jpg") == 42
    assert frame_index_from_filename("frame_000042.png") == 42
    assert frame_index_from_filename("nodigits.jpg") == 0


def test_bbox_iou_identical_and_disjoint() -> None:
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert bbox_iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0
    # Half-overlapping boxes: intersection 50, union 150.
    assert bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_bbox_iou_degenerate_box_is_zero() -> None:
    assert bbox_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0


# ---------------------------------------------------------------------------
# _bbox_iou from report_generator (used by seismic element tracking)
# ---------------------------------------------------------------------------
def test_bbox_iou_identical_boxes() -> None:
    """Identical (x1, y1, x2, y2) boxes must have IoU = 1.0."""
    from app.services.report_generator import _bbox_iou

    assert _bbox_iou((10, 20, 50, 80), (10, 20, 50, 80)) == pytest.approx(1.0)


def test_bbox_iou_non_overlapping_boxes() -> None:
    """Non-overlapping boxes must have IoU = 0.0."""
    from app.services.report_generator import _bbox_iou

    assert _bbox_iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0


def test_bbox_iou_partial_overlap() -> None:
    """Partially overlapping boxes must yield correct IoU."""
    from app.services.report_generator import _bbox_iou

    # Box A: (0, 0, 10, 10) area=100. Box B: (5, 5, 15, 15) area=100.
    # Intersection: (5, 5, 10, 10) area=25. Union: 100+100-25=175. IoU=25/175.
    from app.services.report_generator import _bbox_iou

    assert _bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25.0 / 175.0)


def test_bbox_iou_zero_area_box() -> None:
    """Zero-area boxes must not cause division-by-zero; IoU = 0.0."""
    from app.services.report_generator import _bbox_iou

    assert _bbox_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0
    assert _bbox_iou((0, 0, 10, 0), (0, 0, 10, 10)) == 0.0
    assert _bbox_iou((0, 0, 0, 0), (0, 0, 10, 10)) == 0.0


def test_bbox_iou_xywh_format_conversion() -> None:
    """(x, y, w, h) boxes converted via _xywh_to_x1y1x2y2 produce correct IoU."""
    from app.services.report_generator import _bbox_iou
    from app.services.seismic_calculator import _xywh_to_x1y1x2y2

    # Box A: (x=0, y=0, w=10, h=10) → (0, 0, 10, 10)
    # Box B: (x=5, y=0, w=10, h=10) → (5, 0, 15, 10)
    # Intersection: (5, 0, 10, 10) area=50. Union: 100+100-50=150. IoU=50/150.
    a = _xywh_to_x1y1x2y2((0, 0, 10, 10))
    b = _xywh_to_x1y1x2y2((5, 0, 10, 10))
    assert _bbox_iou(a, b) == pytest.approx(50.0 / 150.0)


# ---------------------------------------------------------------------------
# Cross-frame element deduplication using actual detection data format
# ---------------------------------------------------------------------------
def test_cross_frame_element_deduplication_prevents_double_counting() -> None:
    """Same element in consecutive frames should be tracked once (IoU >= 0.30)."""
    from app.services.seismic_calculator import (
        _track_elements_across_frames,
        ELEMENT_TRACK_IOU_THRESHOLD,
    )

    # Same physical element observed in frames 0, 1, 2 with overlapping boxes
    frame_data = {
        0: [
            {
                "class_index": 3,  # wall
                "bbox": (100, 100, 50, 50),
                "state": "intact",
                "confidence": 0.9,
            }
        ],
        1: [
            {
                "class_index": 3,  # wall - same element, shifted slightly
                "bbox": (105, 105, 50, 50),
                "state": "minor",
                "confidence": 0.85,
            }
        ],
        2: [
            {
                "class_index": 3,  # wall - same element, shifted further
                "bbox": (110, 110, 50, 50),
                "state": "moderate",
                "confidence": 0.8,
            }
        ],
    }

    tracks = _track_elements_across_frames(frame_data, confidence_threshold=0.35)

    # All three observations should form ONE track (same element across frames)
    assert len(tracks) == 1
    assert tracks[0]["frame_count"] == 3
    assert tracks[0]["worst_state"] == "moderate"  # worst state across track


def test_cross_frame_element_deduplication_low_confidence_excluded() -> None:
    """Low-confidence detections should be excluded from tracking."""
    from app.services.seismic_calculator import (
        _track_elements_across_frames,
        ELEMENT_TRACK_IOU_THRESHOLD,
    )

    frame_data = {
        0: [
            {
                "class_index": 3,
                "bbox": (100, 100, 50, 50),
                "state": "intact",
                "confidence": 0.20,  # below threshold
            }
        ],
        1: [
            {
                "class_index": 3,
                "bbox": (100, 100, 50, 50),
                "state": "minor",
                "confidence": 0.90,
            }
        ],
    }

    tracks = _track_elements_across_frames(frame_data, confidence_threshold=0.35)

    # Frame 0 detection excluded (low confidence); frame 1 starts its own track
    assert len(tracks) == 1
    assert tracks[0]["frame_count"] == 1
    assert tracks[0]["frames"] == [1]


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def test_dedup_merges_same_crack_across_frames() -> None:
    frames = [frame(i, observation(i, x=10 * i)) for i in range(5)]

    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    assert len(entities) == 1
    assert len(entities[0].observations) == 5
    # Union box spans the first and last observation.
    assert entities[0].box == (0, 0, 10 * 4 + 20, 20)


def test_dedup_keeps_distinct_cracks_separate() -> None:
    frames = [frame(i, observation(i, x=0), observation(i, x=60)) for i in range(3)]

    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    assert len(entities) == 2
    assert all(len(entity.observations) == 3 for entity in entities)


def test_dedup_never_merges_two_candidates_in_one_frame() -> None:
    # Two heavily overlapping observations in one frame, both matching the same
    # existing entity: only one may be absorbed, the other opens a new entity.
    frames = [frame(0, observation(0)), frame(1, observation(1, x=0), observation(1, x=2))]

    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    assert len(entities) == 2
    assert sorted(len(entity.observations) for entity in entities) == [1, 2]


def test_dedup_respects_max_frame_gap() -> None:
    frames = [frame(0, observation(0)), frame(50, observation(50))]

    assert len(deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)) == 2
    assert len(deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=100)) == 1


def test_dedup_is_deterministic_regardless_of_frame_order() -> None:
    frames = [frame(i, observation(i, x=3 * i)) for i in range(6)]
    shuffled = [frames[3], frames[0], frames[5], frames[2], frames[1], frames[4]]

    forward = [entity.box for entity in deduplicate_observations(frames)]
    backward = [entity.box for entity in deduplicate_observations(shuffled)]

    assert forward == backward


def test_dedup_separates_element_labels() -> None:
    frames = [
        frame(0, observation(0, label="column")),
        frame(1, observation(1, x=0, label="beam")),
    ]

    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    assert {entity.label for entity in entities} == {"column", "beam"}


# ---------------------------------------------------------------------------
# Observation extraction
# ---------------------------------------------------------------------------
def test_extract_crack_frames_reads_masks_and_metrics_sidecar(db_path: Path) -> None:
    out_dir = write_crack_job(
        db_path, "a" * 32, [crack_bar(10, 5), np.zeros(MASK_SHAPE, dtype=bool)]
    )

    frames = extract_crack_frames(out_dir)

    assert [item.frame_filename for item in frames] == ["frame_000000.jpg", "frame_000001.jpg"]
    assert len(frames[0].observations) == 1
    assert frames[0].observations[0].pixel_count == 36  # 12 x 3
    assert frames[1].observations == ()


def test_extract_crack_frames_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_crack_frames(tmp_path / "nope")


def test_extract_element_frames_from_sidecar_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "elements"
    out_dir.mkdir()
    (out_dir / "elements.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "frame_filename": "frame_000000.jpg",
                        "elements": [
                            {
                                "label": "column",
                                "x": 4,
                                "y": 6,
                                "width": 10,
                                "height": 20,
                                "confidence": 0.9,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    frames = extract_element_frames(out_dir)

    assert len(frames) == 1
    found = frames[0].observations[0]
    assert found.label == "column"
    assert found.confidence == pytest.approx(0.9)
    assert (found.x, found.y, found.width, found.height) == (4, 6, 10, 20)


def test_extract_element_frames_falls_back_to_class_masks(tmp_path: Path) -> None:
    out_dir = tmp_path / "elements"
    out_dir.mkdir()
    class_mask = np.zeros(MASK_SHAPE, dtype=np.uint8)
    class_mask[5:25, 5:25] = 1  # a "column" component
    assert cv2.imwrite(str(out_dir / "mask_000000.png"), class_mask)

    frames = extract_element_frames(out_dir)

    assert len(frames) == 1
    found = frames[0].observations[0]
    assert found.label == "column"
    assert found.pixel_count == 400


def test_extract_element_frames_ignores_unreadable_sidecar(tmp_path: Path) -> None:
    out_dir = tmp_path / "elements"
    out_dir.mkdir()
    (out_dir / "elements.json").write_text("{not json", encoding="utf-8")

    assert extract_element_frames(out_dir) == []


def test_extract_element_frames_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_element_frames(tmp_path / "nope")


# ---------------------------------------------------------------------------
# Entity building
# ---------------------------------------------------------------------------
def test_build_crack_entities_aggregates_extrema_and_provenance() -> None:
    frames = [
        frame(0, observation(0, length_px=40.0, width_px=3.0, pixel_count=120)),
        frame(1, observation(1, x=2, length_px=60.0, width_px=5.0, pixel_count=300)),
    ]
    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    built = build_crack_entities(entities, include_observations=True)

    assert len(built) == 1
    crack = built[0]
    assert crack.defect_id == "CRK-0001"
    assert crack.observation_count == 2
    assert crack.length_px_max == pytest.approx(60.0)
    assert crack.length_px_mean == pytest.approx(50.0)
    assert crack.width_px_max == pytest.approx(5.0)
    assert crack.pixel_count_max == 300
    # The first observation opens the entity (no IoU); the second records its match.
    assert crack.observations[0].match_iou is None
    assert crack.observations[1].match_iou is not None
    # The representative is the strongest (longest) observation.
    assert crack.representative.length_px == pytest.approx(60.0)


def test_build_crack_entities_without_observations_keeps_representative() -> None:
    frames = [frame(0, observation(0, length_px=10.0)), frame(1, observation(1, length_px=90.0))]
    entities = deduplicate_observations(frames)

    built = build_crack_entities(entities, include_observations=False)

    assert len(built[0].observations) == 1
    assert built[0].observations[0].length_px == pytest.approx(90.0)


def test_build_element_entities_uses_element_id_field() -> None:
    # Regression: element entities must populate ``element_id`` (not the
    # crack-only ``defect_id``); found by the Phase 7 system evaluation once
    # fixtures finally produced non-empty element detections.
    frames = [
        frame(0, observation(0, label="column", confidence=0.80)),
        frame(1, observation(1, x=2, label="column", confidence=0.90)),
    ]
    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    built = build_element_entities(entities, include_observations=True)

    assert len(built) == 1
    element = built[0]
    assert element.element_id == "ELM-COLUMN-0001"
    assert element.kind == "element"
    assert element.observation_count == 2
    assert element.label == "column"
    assert element.confidence_max == pytest.approx(0.90)
    assert element.confidence_mean == pytest.approx(0.85)
    assert len(element.observations) == 2


def test_entities_are_ordered_by_first_seen_frame() -> None:
    # Three spatially separate cracks given out of chronological order.
    frames = [
        frame(2, observation(2, x=60)),
        frame(0, observation(0, x=0)),
        frame(1, observation(1, x=30)),
    ]
    entities = deduplicate_observations(frames, iou_threshold=0.3, max_frame_gap=10)

    built = build_crack_entities(entities)

    assert [crack.first_frame_index for crack in built] == [0, 1, 2]
    assert [crack.defect_id for crack in built] == ["CRK-0001", "CRK-0002", "CRK-0003"]


def test_mean_match_iou_is_none_for_single_observation_entity() -> None:
    accumulator = EntityAccumulator(label="crack")
    accumulator.add(observation(0), None)

    assert accumulator.mean_match_iou is None


# ---------------------------------------------------------------------------
# Job, persistence, and API
# ---------------------------------------------------------------------------
def test_run_aggregation_job_end_to_end(tmp_path: Path, db_path: Path) -> None:
    crack_job_id = "b" * 32
    # One crack drifting a few pixels per frame → six observations, one defect.
    write_crack_job(db_path, crack_job_id, [crack_bar(10 + i, 5) for i in range(6)])
    params = AggregationRequest(crack_job_id=crack_job_id)
    job_id = "c" * 32
    register_aggregation_job(db_path, job_id, params)

    run_aggregation_job(
        job_id, crack_job_id, params, output_root=tmp_path / "agg", db_path=db_path
    )

    with get_connection(db_path) as connection:
        record = connection.execute(
            "SELECT status, output_dir FROM processing_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    assert record["status"] == JobStatus.COMPLETED.value
    out_dir = Path(record["output_dir"])
    registry_path = out_dir / "aggregated_defects.json"
    assert registry_path.is_file() and (out_dir / "manifest.json").is_file()

    registry = DefectRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    assert registry.summary.raw_crack_observations == 6
    assert registry.summary.unique_crack_defects == 1
    assert registry.summary.crack_dedup_ratio == pytest.approx(1 - 1 / 6)
    assert registry.cracks[0].observation_count == 6

    with get_connection(db_path) as connection:
        stored = connection.execute(
            "SELECT observation_count, provenance_json FROM global_crack_defects "
            "WHERE job_id = ?",
            (job_id,),
        ).fetchall()
    assert len(stored) == 1
    assert stored[0]["observation_count"] == 6
    assert len(json.loads(stored[0]["provenance_json"])) == 6


def test_run_aggregation_job_rejects_incomplete_source(db_path: Path, tmp_path: Path) -> None:
    params = AggregationRequest(crack_job_id="d" * 32)
    job_id = "e" * 32
    register_aggregation_job(db_path, job_id, params)

    run_aggregation_job(
        job_id, params.crack_job_id, params, output_root=tmp_path / "agg", db_path=db_path
    )

    with get_connection(db_path) as connection:
        record = connection.execute(
            "SELECT status, error FROM processing_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    assert record["status"] == JobStatus.FAILED.value
    assert "Unknown crack_mapping job" in record["error"]


def test_load_aggregation_run_returns_none_for_unknown_job(db_path: Path) -> None:
    assert load_aggregation_run("f" * 32, db_path=db_path) is None


def test_aggregate_endpoint_returns_404_for_unknown_crack_job(client: TestClient) -> None:
    response = client.post("/api/processing/aggregate-results", json={"crack_job_id": "0" * 32})

    assert response.status_code == 404


def test_aggregate_endpoint_runs_and_exposes_registry(client: TestClient) -> None:
    # The client talks to the default database, so the source job is seeded there.
    crack_job_id = "1" * 32
    write_crack_job(None, crack_job_id, [crack_bar(10, 5), crack_bar(10, 5)])

    response = client.post(
        "/api/processing/aggregate-results", json={"crack_job_id": crack_job_id}
    )

    assert response.status_code == 202
    body = response.json()
    job_id = body["job_id"]
    assert body["status"] == JobStatus.PENDING.value
    assert body["summary"] is None

    fetched = client.get(f"/api/processing/aggregations/{job_id}")
    assert fetched.status_code == 200
    result = fetched.json()
    assert result["status"] == JobStatus.COMPLETED.value
    assert result["summary"]["raw_crack_observations"] == 2
    assert result["summary"]["unique_crack_defects"] == 1
    assert result["cracks"][0]["defect_id"] == "CRK-0001"
    assert result["cracks"][0]["observation_count"] == 2
    # Provenance is included by default, so the UI can link a defect to its frames.
    assert len(result["cracks"][0]["observations"]) == 2


def test_aggregate_endpoint_returns_409_for_pending_source(client: TestClient) -> None:
    pending_id = create_job_record(
        job_type="crack_mapping", video_filename="phase6_video", params_json="{}"
    )

    response = client.post("/api/processing/aggregate-results", json={"crack_job_id": pending_id})

    assert response.status_code == 409


def test_get_aggregation_returns_404_for_unknown_id(client: TestClient) -> None:
    assert client.get("/api/processing/aggregations/does-not-exist").status_code == 404


# ---------------------------------------------------------------------------
# Evidence group nearest-valid-frame selection acceptance tests
# ---------------------------------------------------------------------------
def _make_candidate(
    frame_index: int,
    category: str,
    valid: bool = True,
    num_detections: int = 1,
    timestamp_seconds: float | None = None,
    classes: list[str] | None = None,
    confidences: list[float] | None = None,
    viz_exists: bool = True,
) -> "EvidenceCandidate":
    from app.services.report_generator import EvidenceCandidate
    from pathlib import Path
    import tempfile

    if timestamp_seconds is None:
        timestamp_seconds = frame_index / 30.0

    tmp_dir = Path(tempfile.mkdtemp(prefix="aerotwin_test_viz_"))
    viz_path = tmp_dir / f"test_viz_{category}_{frame_index}.jpg"
    if viz_exists:
        viz_path.write_text("fake image")

    return EvidenceCandidate(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        frame_filename=f"frame_{frame_index:06d}.jpg",
        original_path=tmp_dir / f"test_frame_{frame_index}.jpg",
        viz_path=viz_path,
        category=category,
        valid=valid,
        num_detections=num_detections,
        classes=classes or [],
        confidences=confidences or [],
        sharpness=10.0,
        group_id=None,
        is_representative=False,
        retained=True,
        exclude_reason=None,
    )


def _cleanup_viz_files() -> None:
    import shutil
    import tempfile
    from pathlib import Path

    tmp_base = Path(tempfile.gettempdir())
    for d in tmp_base.glob("aerotwin_test_viz_*"):
        try:
            shutil.rmtree(d)
        except OSError:
            pass


def test_evidence_group_exact_frame_material_and_element_selected() -> None:
    """Acceptance test 1: Anchor frame valid output is selected for both models."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        material_cands = [_make_candidate(50, "material", num_detections=3)]
        element_cands = [_make_candidate(50, "element", num_detections=2)]

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_candidate is not None
        assert g.material_source_frame == 50
        assert g.element_candidate is not None
        assert g.element_source_frame == 50
    finally:
        _cleanup_viz_files()


def test_evidence_group_material_nearest_frame_fallback() -> None:
    """Acceptance test 2: Material falls back to nearest valid frame."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # Frame 50 material invalid; frame 49 material valid
        material_cands = [
            _make_candidate(49, "material", num_detections=3),
            _make_candidate(50, "material", valid=False, num_detections=0),
        ]
        element_cands = []

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_candidate is not None
        assert g.material_source_frame == 49
    finally:
        _cleanup_viz_files()


def test_evidence_group_element_nearest_frame_fallback() -> None:
    """Acceptance test 2b: Element falls back to nearest valid reliable frame."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        material_cands = []
        # Frame 50 element invalid; frame 51 element valid and reliable
        element_cands = [
            _make_candidate(51, "element", num_detections=2, confidences=[0.90]),
            _make_candidate(50, "element", valid=False, num_detections=0),
        ]

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.element_candidate is not None
        assert g.element_source_frame == 51
    finally:
        _cleanup_viz_files()


def test_evidence_group_invalid_nearest_skipped_for_material() -> None:
    """Acceptance test 3: Invalid nearest candidate is skipped; search continues."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # Frame 49 material invalid; frame 48 material valid
        material_cands = [
            _make_candidate(48, "material", num_detections=3),
            _make_candidate(49, "material", valid=False, num_detections=0),
            _make_candidate(50, "material", valid=False, num_detections=0),
        ]
        element_cands = []

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_candidate is not None
        assert g.material_source_frame == 48
    finally:
        _cleanup_viz_files()


def test_evidence_group_multiple_invalid_material_skipped() -> None:
    """Acceptance test 4: Multiple invalid candidates skipped until valid found."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # Frames 47, 48, 49 material invalid; frame 46 material valid
        material_cands = [
            _make_candidate(46, "material", num_detections=3),
            _make_candidate(47, "material", valid=False, num_detections=0),
            _make_candidate(48, "material", valid=False, num_detections=0),
            _make_candidate(49, "material", valid=False, num_detections=0),
            _make_candidate(50, "material", valid=False, num_detections=0),
        ]
        element_cands = []

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_candidate is not None
        assert g.material_source_frame == 46
    finally:
        _cleanup_viz_files()


def test_evidence_group_independent_model_source_frames() -> None:
    """Acceptance test 5: Material and element can select different source frames."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # Material valid at frame 48
        material_cands = [
            _make_candidate(48, "material", num_detections=3),
            _make_candidate(50, "material", valid=False, num_detections=0),
        ]
        # Element valid at frame 53
        element_cands = [
            _make_candidate(53, "element", num_detections=2, confidences=[0.90]),
            _make_candidate(50, "element", valid=False, num_detections=0),
        ]

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_source_frame == 48
        assert g.element_source_frame == 53
        assert g.material_source_frame != g.element_source_frame
    finally:
        _cleanup_viz_files()


def test_evidence_group_no_valid_candidates_shows_unavailable() -> None:
    """Acceptance test 6: No valid candidates after all frames checked."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # All material candidates invalid
        material_cands = [
            _make_candidate(48, "material", valid=False, num_detections=0),
            _make_candidate(49, "material", valid=False, num_detections=0),
            _make_candidate(50, "material", valid=False, num_detections=0),
        ]
        # All element candidates invalid
        element_cands = [
            _make_candidate(48, "element", valid=False, num_detections=0),
            _make_candidate(49, "element", valid=False, num_detections=0),
            _make_candidate(50, "element", valid=False, num_detections=0),
        ]

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.material_candidate is None
        assert g.material_source_frame is None
        assert g.element_candidate is None
        assert g.element_source_frame is None
    finally:
        _cleanup_viz_files()


def test_evidence_group_element_false_positive_skipped() -> None:
    """Critical acceptance test: Frame 49 false positive skipped, frame 48 valid selected."""
    from app.services.report_generator import _build_evidence_groups, _is_element_detection_reliable

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        material_cands = []
        # Frame 50: no valid element
        # Frame 49: element exists but unreliable (low confidence = false positive)
        # Frame 48: element valid and reliable
        element_cands = [
            _make_candidate(48, "element", num_detections=2, confidences=[0.90]),
            _make_candidate(49, "element", num_detections=1, confidences=[0.10]),  # below 0.35 threshold
            _make_candidate(50, "element", valid=False, num_detections=0),
        ]

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        assert g.element_candidate is not None
        assert g.element_source_frame == 48, f"Expected frame 48, got {g.element_source_frame}"
    finally:
        _cleanup_viz_files()


def test_evidence_group_material_correct_source_frame_label() -> None:
    """Acceptance test 7: PDF displays actual source frame, not anchor frame."""
    from app.services.report_generator import _build_evidence_groups

    _cleanup_viz_files()
    try:
        crack_cands = [_make_candidate(50, "crack", num_detections=5)]
        # Material at frame 48 only
        material_cands = [_make_candidate(48, "material", num_detections=3)]
        element_cands = []

        groups = _build_evidence_groups(crack_cands, material_cands, element_cands)

        assert len(groups) == 1
        g = groups[0]
        # Anchor is frame 50 but material comes from frame 48
        assert g.material_source_frame == 48
        assert g.material_candidate.frame_index == 48
        assert g.material_candidate.timestamp_seconds == pytest.approx(48 / 30.0)
    finally:
        _cleanup_viz_files()
