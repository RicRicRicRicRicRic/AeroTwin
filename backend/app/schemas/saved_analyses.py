"""Pydantic schemas for saved AI analyses.

Used by ``backend/app/api/saved_analyses.py`` to persist and retrieve
completed three-model AI inspection results.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SavedAnalysisCreate(BaseModel):
    """Payload for ``POST /api/saved-analyses/``."""

    analysis_name: str = Field(
        min_length=1,
        max_length=200,
        description="Human-readable name for this saved analysis.",
    )
    crack_job_id: str = Field(
        min_length=1,
        description="Completed crack-mapping processing job id.",
    )
    element_job_id: str = Field(
        min_length=1,
        description="Completed element-detection processing job id.",
    )
    material_job_id: str = Field(
        min_length=1,
        description="Completed material-segmentation processing job id.",
    )
    source_video_filename: str = Field(
        min_length=1,
        description="Original source video filename.",
    )
    frames_processed: int = Field(
        ge=1,
        description="Number of frames processed across all three analyses.",
    )
    inspection_date: str | None = Field(
        default=None,
        description="Inspection date (ISO-8601). Defaults to today.",
    )


class SavedAnalysisOutput(BaseModel):
    """One persisted output file reference for a saved analysis."""

    category: str = Field(
        description="Output category: crack, element, material, frame, metadata."
    )
    file_type: str = Field(description="File extension without leading dot.")
    relative_path: str = Field(
        description="Path relative to the data directory (database-relative)."
    )
    original_path: str = Field(description="Original absolute path at save time.")
    frame_reference: str | None = Field(
        default=None,
        description="Frame identifier (filename stem) when applicable.",
    )


class SavedAnalysisResponse(BaseModel):
    """A persisted AI analysis record with all metrics and output references."""

    id: str
    analysis_name: str
    inspection_job_id: str
    source_video_filename: str
    inspection_date: str
    frames_processed: int
    crack_analysis_status: str
    element_analysis_status: str
    material_analysis_status: str
    crack_metrics: dict[str, Any] | None = None
    element_metrics: dict[str, Any] | None = None
    material_metrics: dict[str, Any] | None = None
    output_manifest: dict[str, Any] | None = None
    saved_at: str
    created_at: str