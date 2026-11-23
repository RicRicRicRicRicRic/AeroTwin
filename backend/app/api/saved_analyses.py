"""Saved AI Analysis API routes.

Endpoints under ``/api/saved-analyses``:
* ``POST /`` — persist a completed three-model AI analysis (HTTP 201).
* ``GET /`` — list all saved analyses (completed only).
* ``GET /{analysis_id}`` — get one saved analysis with metrics.
* ``GET /{analysis_id}/outputs`` — list persisted output file references.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from starlette.concurrency import run_in_threadpool

from ..schemas.saved_analyses import (
    SavedAnalysisCreate,
    SavedAnalysisResponse,
    SavedAnalysisOutput,
)
from ..services import saved_analysis_service

router = APIRouter(prefix="/api/saved-analyses", tags=["saved-analyses"])


@router.post(
    "/",
    response_model=SavedAnalysisResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Save a completed AI analysis",
)
async def save_analysis(payload: SavedAnalysisCreate) -> SavedAnalysisResponse:
    """Persist a completed three-model AI analysis durably.

    Validates that crack, element, and material jobs are all completed
    before copying outputs and writing the database record.
    """
    try:
        result = await run_in_threadpool(
            saved_analysis_service.save_ai_analysis,
            analysis_name=payload.analysis_name,
            crack_job_id=payload.crack_job_id,
            element_job_id=payload.element_job_id,
            material_job_id=payload.material_job_id,
            source_video_filename=payload.source_video_filename,
            frames_processed=payload.frames_processed,
            inspection_date=payload.inspection_date,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT
            if "already saved" in str(exc)
            else status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return SavedAnalysisResponse.model_validate(result)


@router.get(
    "/",
    response_model=list[SavedAnalysisResponse],
    summary="List saved AI analyses",
)
async def list_analyses() -> list[SavedAnalysisResponse]:
    """Return all completed saved AI analyses, newest first."""
    rows = await run_in_threadpool(saved_analysis_service.list_saved_analyses)
    return [SavedAnalysisResponse.model_validate(row) for row in rows]


@router.get(
    "/{analysis_id}",
    response_model=SavedAnalysisResponse,
    summary="Get a saved AI analysis",
)
async def get_analysis(analysis_id: str) -> SavedAnalysisResponse:
    """Return one saved analysis by id, or HTTP 404."""
    row = await run_in_threadpool(
        saved_analysis_service.get_saved_analysis, analysis_id
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown saved AI analysis: {analysis_id}",
        )
    return SavedAnalysisResponse.model_validate(row)


@router.get(
    "/{analysis_id}/outputs",
    response_model=list[SavedAnalysisOutput],
    summary="List output file references for a saved analysis",
)
async def list_outputs(analysis_id: str) -> list[SavedAnalysisOutput]:
    """Return all persisted output file references for a saved analysis."""
    # Verify the analysis exists first
    row = await run_in_threadpool(
        saved_analysis_service.get_saved_analysis, analysis_id
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown saved AI analysis: {analysis_id}",
        )
    outputs = await run_in_threadpool(
        saved_analysis_service.get_analysis_outputs, analysis_id
    )
    return [SavedAnalysisOutput.model_validate(item) for item in outputs]


@router.get(
    "/job/{crack_job_id}/exists",
    summary="Check if an analysis is already saved for a crack job",
)
async def analysis_exists(crack_job_id: str) -> dict[str, bool]:
    """Return whether a saved analysis already exists for the given crack job id."""
    exists = await run_in_threadpool(
        saved_analysis_service.analysis_exists_for_job, crack_job_id
    )
    return {"exists": exists}