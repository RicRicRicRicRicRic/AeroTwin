"""Crack mapping service (Phase 3): detector output → mapped defect artifacts.

Orchestrates :class:`~app.models.crack_detector.CrackDetector` over an
extracted-frames run and writes, per run, under
``data/processed/crack_maps/<stem>/job_<id8>/``:

* ``crack_mask_<id>.png``    — binary crack masks (0/255)
* ``crack_overlay_<id>.jpg`` — frames with a translucent red crack overlay
* ``metrics.json``           — per-frame defect metrics + run summary
* ``manifest.json``          — reproducibility sidecar

Per-frame metric rows are persisted to ``aerotwin.db``
(``frame_defect_metrics``). Raw inputs are never modified and unique job
directories guarantee outputs are never overwritten.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from ..core.config import settings
from ..core.database import update_job_record
from ..models.crack_detector import CrackDetector, JOB_TYPE_CRACK_MAPPING
from ..schemas.processing import (
    AnalysisRunManifest,
    CrackMappingRequest,
    CrackRunSummary,
    JobStatus,
)
from ..schemas.processing import CrackFrameMetrics
from .defect_metrics import (
    compute_crack_metrics,
    log_frame_metrics,
    summarize_crack_metrics,
    validate_crack_mask,
    MAX_CRACK_AREA_RATIO_PCT,
    MAX_SINGLE_COMPONENT_RATIO_PCT,
    MIN_CRACK_COMPONENT_PIXELS,
)
from .uav_preprocessor import list_run_frames

logger = logging.getLogger("aerotwin.crack_mapper")

#: Crack overlay styling (BGR) applied to visualized defect maps.
OVERLAY_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)
OVERLAY_ALPHA: float = 0.35


def render_crack_overlay(frame_bgr: np.ndarray, crack_mask: np.ndarray) -> np.ndarray:
    """Blend a translucent red overlay of *crack_mask* onto *frame_bgr*.

    Raises:
        ValueError: Frame and mask shapes disagree.
    """
    if frame_bgr.shape[:2] != np.asarray(crack_mask).shape[:2]:
        raise ValueError(
            f"Shape mismatch: frame {frame_bgr.shape[:2]} vs mask {np.asarray(crack_mask).shape[:2]}"
        )
    overlay = frame_bgr.astype(np.float32)
    mask = np.asarray(crack_mask, dtype=bool)
    overlay[mask] = (
        (1.0 - OVERLAY_ALPHA) * overlay[mask]
        + OVERLAY_ALPHA * np.asarray(OVERLAY_COLOR_BGR, dtype=np.float32)
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def render_element_overlay(frame_bgr: np.ndarray, element_mask: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    """Render a translucent colorized overlay of structural element detection mask.

    The element_mask contains local class indices (1=window, 2=door, 3=column, 4=wall, 5=beam).
    Each class gets a distinct color. Background (0) is left original.

    The color overlay is blended onto the original frame *only* within detected
    element regions (never the whole image) using ``cv2.addWeighted`` semantics so
    the original building remains clearly visible behind every colored detection:

        result = original * 0.72 + color * 0.28   (per detected pixel)

    Args:
        frame_bgr: Original BGR frame.
        element_mask: ``(H, W)`` int array with local class indices (0-5).
        alpha: Detection color overlay weight (0 = original only, 1 = mask only).

    Returns:
        BGR overlay image with translucent colorized element masks blended over
        the frame, restricted to detected regions.
    """
    # Color palette for element classes (BGR format, as used by OpenCV)
    # Index 0 is background - we'll leave it original
    # Classes: 1=window, 2=door, 3=column, 4=wall, 5=beam
    element_colors_bgr = [
        (0, 0, 0),              # 0: background (transparent/keep original)
        (255, 0, 0),            # 1: window - red
        (0, 255, 0),            # 2: door - green
        (0, 0, 255),            # 3: column - blue
        (255, 255, 0),          # 4: wall - yellow
        (255, 0, 255),          # 5: beam - magenta
    ]

    # Ensure mask is uint8
    mask = np.asarray(element_mask, dtype=np.uint8)
    h, w = mask.shape

    # Build the full-colorized frame where every detected pixel carries its class
    # color and background keeps the original pixels.
    colored = frame_bgr.copy()
    foreground = np.zeros((h, w), dtype=bool)
    for local_idx, color in enumerate(element_colors_bgr[1:], start=1):
        class_mask = (mask == local_idx)
        if class_mask.any():
            colored[class_mask] = color
            foreground |= class_mask

    # Blend only the detected foreground regions; leave the rest of the building
    # untouched so the original facade remains visible.
    result = frame_bgr.copy().astype(np.float32)
    colored_f = colored.astype(np.float32)
    result[foreground] = (
        (1.0 - alpha) * result[foreground]
        + alpha * colored_f[foreground]
    )
    return np.clip(result, 0, 255).astype(np.uint8)


def render_material_overlay(frame_bgr: np.ndarray, material_mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Render a colorized overlay of material segmentation mask blended over the original frame.
    
    The material_mask contains DMS46 model class indices (0-45). Each model class index
    maps to a DMS46 taxonomy ID via DMS46_TAXONOMY_IDS, and to a local application class
    via DMS46_TO_LOCAL. The color palette DMS46_CLASS_COLOURS is indexed by model class index.
    
    Args:
        frame_bgr: Original BGR frame
        material_mask: HxW int64 array of DMS46 model class indices (0-45)
        alpha: Transparency factor for blending (0=original only, 1=mask only)
    
    Returns:
        BGR overlay image with colorized material segmentation blended over the frame.
    """
    from ..models.material_segmenter import DMS46_TAXONOMY_IDS, DMS46_TO_LOCAL, DMS46_CLASS_COLOURS
    
    # Build a lookup table: model class index (0-45) -> BGR color
    # Only assign colors to classes that map to a non-background local class.
    # The mask contains model class indices (0-45), so we index the LUT by model_class_idx.
    lut_bgr = [None] * 46  # One entry per model class index (0-45)
    
    for model_class_idx in range(46):
        taxonomy_id = DMS46_TAXONOMY_IDS[model_class_idx]
        local_id = DMS46_TO_LOCAL.get(taxonomy_id, 0)
        if local_id > 0 and model_class_idx < len(DMS46_CLASS_COLOURS):
            color = DMS46_CLASS_COLOURS[model_class_idx]  # (R, G, B) tuple for this model class
            # OpenCV uses BGR
            lut_bgr[model_class_idx] = (color[2], color[1], color[0])  # Convert RGB to BGR
    
    # Initialize overlay as a copy of the frame
    overlay = frame_bgr.copy().astype(np.float32)
    
    # Apply colors per pixel using the LUT
    mask_uint8 = material_mask.astype(np.uint8)
    
    for model_class_idx in range(46):
        if lut_bgr[model_class_idx] is not None:
            class_pixels = (mask_uint8 == model_class_idx)
            if class_pixels.any():
                overlay[class_pixels] = (
                    (1.0 - alpha) * overlay[class_pixels] + alpha * np.asarray(lut_bgr[model_class_idx], dtype=np.float32)
                )
    
    # Convert back to uint8
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def render_colorized_mask(material_mask: np.ndarray) -> np.ndarray:
    """Create a colorized visualization of a material segmentation mask.
    
    The output is an RGB image where each pixel color corresponds to its DMS46 model class index.
    This is useful for display/legend generation without needing the original frame.
    
    Returns:
        HxWx3 BGR image with colorized material classes (OpenCV BGR format).
    """
    from ..models.material_segmenter import DMS46_TAXONOMY_IDS, DMS46_TO_LOCAL, DMS46_CLASS_COLOURS
    
    # Build BGR lookup table indexed by model class index (0-45)
    lut_bgr = [None] * 46
    for model_class_idx in range(46):
        taxonomy_id = DMS46_TAXONOMY_IDS[model_class_idx]
        local_id = DMS46_TO_LOCAL.get(taxonomy_id, 0)
        if local_id > 0 and model_class_idx < len(DMS46_CLASS_COLOURS):
            color = DMS46_CLASS_COLOURS[model_class_idx]  # (R, G, B) tuple
            lut_bgr[model_class_idx] = (color[2], color[1], color[0])  # Convert RGB to BGR for OpenCV
    
    # Create output image
    h, w = material_mask.shape
    colorized = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Apply colors
    mask_uint8 = material_mask.astype(np.uint8)
    for model_class_idx in range(46):
        if lut_bgr[model_class_idx] is not None:
            class_pixels = (mask_uint8 == model_class_idx)
            if class_pixels.any():
                colorized[class_pixels] = lut_bgr[model_class_idx]
    
    return colorized


def render_material_legend(class_names=None, colors=None, shape=(200, 400), fontsize=0.6) -> np.ndarray:
    """Generate a material segmentation legend image.
    
    Returns:
        BGR image with a legend showing class names and colors (OpenCV BGR format).
    """
    from ..models.material_segmenter import DMS46_TAXONOMY_IDS, DMS46_TO_LOCAL, DMS46_CLASS_COLOURS, DMS46_CLASS_DISPLAY_NAMES
    
    if class_names is None:
        class_names = DMS46_CLASS_DISPLAY_NAMES
    if colors is None:
        colors = DMS46_CLASS_COLOURS
    
    # Create a blank canvas
    h, w = shape
    legend = np.ones((h, w, 3), dtype=np.uint8) * 255  # White background
    
    # Display only the relevant classes - iterate over model class indices (0-45)
    # Show classes that map to non-background local classes
    classes_to_show = []
    for model_class_idx in range(1, 46):  # Skip background (0)
        taxonomy_id = DMS46_TAXONOMY_IDS[model_class_idx]
        local_idx = DMS46_TO_LOCAL.get(taxonomy_id, 0)
        if local_idx > 0 and local_idx - 1 < len(class_names):
            name = class_names[local_idx - 1]  # Adjust for 0-indexed display names
            # Check if this class has a color defined
            if model_class_idx < len(colors) and colors[model_class_idx]:
                # Convert RGB to BGR for OpenCV
                color_rgb = colors[model_class_idx]
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                classes_to_show.append((model_class_idx, name, color_bgr))
    
    # Draw legend
    cell_h = (h - 20) // max(len(classes_to_show), 1)
    y_text = 20
    
    for model_class_idx, name, color_bgr in classes_to_show[:20]:  # Limit to 20 classes
        # Draw color swatch
        x1 = 20
        y1 = y_text
        x2 = 20 + 30
        y2 = y_text + cell_h - 10
        
        # Draw color rectangle
        cv2.rectangle(legend, (x1, y1), (x2, y2), color_bgr, -1)
        
        # Draw text
        text_x = x2 + 10
        text_y = y_text + (cell_h // 2)
        
        # Truncate long names
        disp_name = name[:20] if len(name) > 20 else name
        cv2.putText(legend, disp_name, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, fontsize, (0, 0, 0), 1)
        
        y_text += cell_h
    
    return legend


def run_crack_mapping_job(
    job_id: str,
    frames_run_dir: Path,
    params: CrackMappingRequest,
    *,
    output_root: Path | None = None,
    db_path: Path | None = None,
) -> None:
    """Background task: detect cracks, map them, and log defect metrics.

    Never raises — any failure is recorded on the job row and partial output
    directories are removed so incomplete runs can't be mistaken for results.
    """
    update_job_record(job_id, {"status": JobStatus.RUNNING.value}, db_path)
    started_at = datetime.now(timezone.utc)
    timer = time.perf_counter()
    root = output_root if output_root is not None else settings.crack_maps_dir
    out_dir = root / frames_run_dir.parent.name / f"job_{job_id[:8]}"
    try:
        frames = list_run_frames(frames_run_dir)
        detector = CrackDetector(threshold=params.crack_threshold)
        out_dir.mkdir(parents=True, exist_ok=False)
        frame_times: list[float] = []
        frame_metrics: list[CrackFrameMetrics] = []
        frame_validations: list[dict[str, Any]] = []
        for frame_path in frames:
            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Unreadable frame image: {frame_path.name}")
            frame_timer = time.perf_counter()
            raw_mask = detector.predict(image)
            validation = validate_crack_mask(raw_mask)
            crack_mask = validation.refined_mask
            frame_times.append(time.perf_counter() - frame_timer)
            frame_id = frame_path.stem.removeprefix("frame_")
            mask_path = out_dir / f"crack_mask_{frame_id}.png"
            if not cv2.imwrite(str(mask_path), crack_mask.astype(np.uint8) * 255):
                raise RuntimeError(f"Failed to write crack mask: {mask_path}")

            # Save original frame copy
            frame_copy_path = out_dir / f"frame_{frame_id}.jpg"
            if not cv2.imwrite(str(frame_copy_path), image):
                logger.warning(f"Failed to write original frame copy: {frame_copy_path}")

            overlay_path = out_dir / f"crack_overlay_{frame_id}.jpg"
            overlay = render_crack_overlay(image, crack_mask)
            if not cv2.imwrite(str(overlay_path), overlay):
                raise RuntimeError(f"Failed to write crack overlay: {overlay_path}")
            frame_metrics.append(compute_crack_metrics(frame_path.name, crack_mask))
            frame_validations.append(
                {
                    "frame_filename": frame_path.name,
                    "frame_id": frame_id,
                    "removed_noise_components": validation.removed_noise_components,
                    "removed_noise_pixels": validation.removed_noise_pixels,
                    "total_area_ratio_pct": validation.total_area_ratio_pct,
                    "is_suspicious": validation.is_suspicious,
                    "suspicious_components": validation.suspicious_components,
                }
            )
            if validation.is_suspicious:
                logger.warning(
                    "Suspicious crack mask for frame %s: area_ratio=%.4f%%, "
                    "noise_removed=%d components/%d pixels",
                    frame_path.name,
                    validation.total_area_ratio_pct,
                    validation.removed_noise_components,
                    validation.removed_noise_pixels,
                )
        summary = summarize_crack_metrics(frame_metrics)
        log_frame_metrics(job_id, frame_metrics, db_path)
        processing_time = time.perf_counter() - timer
        completed_at = datetime.now(timezone.utc)
        (out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "summary": summary.model_dump(mode="json"),
                    "frames": [row.model_dump(mode="json") for row in frame_metrics],
                    "frame_validations": frame_validations,
                    "crack_threshold_used": params.crack_threshold,
                    "validation": {
                        "min_component_pixels": MIN_CRACK_COMPONENT_PIXELS,
                        "max_area_ratio_pct": MAX_CRACK_AREA_RATIO_PCT,
                        "max_single_component_ratio_pct": MAX_SINGLE_COMPONENT_RATIO_PCT,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest = AnalysisRunManifest(
            job_id=job_id,
            job_type=JOB_TYPE_CRACK_MAPPING,
            frames_run=frames_run_dir.name,
            frames_run_path=str(frames_run_dir),
            frames_processed=len(frames),
            params=params.model_dump(mode="json"),
            class_names=None,
            weights_file=detector.weights_path.name,
            device=str(detector.device),
            tile_size=detector.tile_size,
            torch_version=torch.__version__,
            opencv_version=cv2.__version__,
            processing_time_seconds=processing_time,
            started_at=started_at,
            completed_at=completed_at,
        )
        (out_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        update_job_record(
            job_id,
            {
                "status": JobStatus.COMPLETED.value,
                "output_dir": str(out_dir),
                "frames_written": len(frames),
                "total_video_frames": len(frames),
                "processing_time_seconds": processing_time,
                "metrics_json": summary.model_dump_json(),
                "completed_at": completed_at.isoformat(),
            },
            db_path,
        )
        logger.info(
            "Crack mapping job %s finished: %d frames (%d with cracks, "
            "mean width %.3f px) in %.3fs -> %s",
            job_id,
            summary.frames_analyzed,
            summary.frames_with_cracks,
            summary.mean_width_px,
            processing_time,
            out_dir,
        )
    except Exception as exc:  # noqa: BLE001 — job boundary: everything lands on the row
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        update_job_record(
            job_id,
            {
                "status": JobStatus.FAILED.value,
                "error": str(exc),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            db_path,
        )
        logger.exception("Crack mapping job %s failed", job_id)
