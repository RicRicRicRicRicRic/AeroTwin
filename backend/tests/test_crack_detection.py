"""Unit and API tests for Phase 3 crack detection model execution paths.

Weights are absent by default (isolated ``AEROTWIN_WEIGHTS_DIR``): missing
paths assert the descriptive HTTP-503 errors, while fake ``state_dict``
fixtures drive the real load → tiled inference → thresholding pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.models import crack_detector
from app.models.base import MiniUNet, ModelLoadError, ModelWeightsMissingError
from app.models.crack_detector import CRACK_CLASSES, CRACK_WEIGHTS_FILENAME, CrackDetector
from app.services.defect_metrics import (
    MAX_CRACK_AREA_RATIO_PCT,
    MAX_SINGLE_COMPONENT_RATIO_PCT,
    MIN_CRACK_COMPONENT_PIXELS,
    validate_crack_mask,
)

FRAME_SHAPE: tuple[int, int] = (48, 64)  # h, w


def save_fake_crack_weights() -> Path:
    """Write a randomly initialised but structurally valid state_dict fixture."""
    model = MiniUNet(in_channels=3, num_classes=len(CRACK_CLASSES), base_channels=16)
    path = settings.weights_dir / CRACK_WEIGHTS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def clear_crack_weights() -> None:
    (settings.weights_dir / CRACK_WEIGHTS_FILENAME).unlink(missing_ok=True)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Missing / corrupt weights → descriptive errors and HTTP 503
# ---------------------------------------------------------------------------
def test_crack_weights_missing_raises_descriptive_error() -> None:
    clear_crack_weights()

    with pytest.raises(ModelWeightsMissingError) as excinfo:
        crack_detector.ensure_model_available()

    assert CRACK_WEIGHTS_FILENAME in str(excinfo.value)
    assert "HTTP 503" in str(excinfo.value)


def test_api_map_cracks_missing_weights_returns_503(client: TestClient) -> None:
    run_dir = settings.frames_dir / "ph3_crack_video" / "run_api"
    run_dir.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(
        str(run_dir / "frame_000000.jpg"), np.zeros((*FRAME_SHAPE, 3), dtype=np.uint8)
    )
    clear_crack_weights()

    response = client.post(
        "/api/processing/map-cracks",
        json={"frames_path": "ph3_crack_video/run_api"},
    )

    assert response.status_code == 503
    assert CRACK_WEIGHTS_FILENAME in response.json()["detail"]


def test_corrupt_weights_raise_model_load_error(tmp_path: Path) -> None:
    bad_weights = tmp_path / CRACK_WEIGHTS_FILENAME
    bad_weights.write_bytes(b"this is not a torch checkpoint")

    with pytest.raises(ModelLoadError) as excinfo:
        CrackDetector(weights_path=bad_weights)

    assert CRACK_WEIGHTS_FILENAME in str(excinfo.value)


# ---------------------------------------------------------------------------
# Model execution paths (fake state_dict fixtures)
# ---------------------------------------------------------------------------
def test_crack_detector_predict_returns_bool_mask() -> None:
    weights = save_fake_crack_weights()
    detector = CrackDetector(weights_path=weights, tile_size=64)
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (*FRAME_SHAPE, 3), dtype=np.uint8)

    mask = detector.predict(image)

    assert mask.dtype == np.bool_
    assert mask.shape == FRAME_SHAPE


def test_crack_detector_tiled_probabilities_are_valid() -> None:
    weights = save_fake_crack_weights()
    detector = CrackDetector(weights_path=weights, tile_size=32, tile_overlap=8)
    rng = np.random.default_rng(5)
    image = rng.integers(0, 255, (70, 90, 3), dtype=np.uint8)

    probabilities = detector.predict_proba(image)

    assert probabilities.shape == (2, 70, 90)
    np.testing.assert_allclose(probabilities.sum(axis=0), 1.0, atol=1e-3)


def test_crack_threshold_is_monotonic() -> None:
    weights = save_fake_crack_weights()
    rng = np.random.default_rng(9)
    image = rng.integers(0, 255, (*FRAME_SHAPE, 3), dtype=np.uint8)

    permissive = CrackDetector(weights_path=weights, tile_size=64, threshold=0.1).predict(image)
    strict = CrackDetector(weights_path=weights, tile_size=64, threshold=0.9).predict(image)

    # A stricter threshold can only shrink the mask (never adds pixels).
    assert np.all(~strict | permissive)


# ---------------------------------------------------------------------------
# Crack mask validation (post-processing)
# ---------------------------------------------------------------------------
def test_validate_crack_mask_empty_mask() -> None:
    """Empty mask should pass through unchanged, not flagged as suspicious."""
    mask = np.zeros(FRAME_SHAPE, dtype=bool)
    result = validate_crack_mask(mask)

    assert np.array_equal(result.refined_mask, mask)
    assert result.removed_noise_components == 0
    assert result.removed_noise_pixels == 0
    assert result.total_area_ratio_pct == 0.0
    assert not result.is_suspicious


def test_validate_crack_mask_thin_crack_preserved() -> None:
    """A thin vertical crack (1-pixel wide line) should not be removed."""
    mask = np.zeros(FRAME_SHAPE, dtype=bool)
    mask[:, FRAME_SHAPE[1] // 2] = True  # Vertical line down the middle

    result = validate_crack_mask(mask)

    # The vertical line has many pixels (> MIN_CRACK_COMPONENT_PIXELS), so it's kept.
    assert result.removed_noise_components == 0
    assert np.array_equal(result.refined_mask, mask)
    assert not result.is_suspicious


def test_validate_crack_mask_tiny_noise_removed() -> None:
    """Components smaller than MIN_CRACK_COMPONENT_PIXELS should be removed."""
    mask = np.zeros(FRAME_SHAPE, dtype=bool)
    # Add a tiny 3-pixel component (below MIN_CRACK_COMPONENT_PIXELS=10)
    mask[5:8, 5:8] = True  # 3x3 = 9 pixels, below threshold of 10

    result = validate_crack_mask(mask)

    assert result.removed_noise_components == 1
    assert result.removed_noise_pixels == 9
    assert not result.refined_mask.any()  # All removed


def test_validate_crack_mask_broad_region_flagged() -> None:
    """A broad region exceeding MAX_SINGLE_COMPONENT_RATIO_PCT should be flagged."""
    h, w = FRAME_SHAPE
    mask = np.zeros(FRAME_SHAPE, dtype=bool)
    # Fill a broad region exceeding the single-component threshold
    mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True

    result = validate_crack_mask(mask)

    # Broad region should be kept (not automatically removed) but flagged.
    assert result.is_suspicious
    assert any(
        c["area_ratio_pct"] > MAX_SINGLE_COMPONENT_RATIO_PCT
        for c in result.suspicious_components
    )


def test_validate_crack_mask_fragmented_crack_preserved() -> None:
    """Multiple small crack segments (each above noise threshold) should be preserved."""
    mask = np.zeros(FRAME_SHAPE, dtype=bool)
    # Create several 15-pixel segments (above MIN_CRACK_COMPONENT_PIXELS=10)
    for y in range(5, 20, 5):
        mask[y : y + 3, 10 : 15] = True  # 3x5 = 15 pixels each

    result = validate_crack_mask(mask)

    assert result.removed_noise_components == 0
    # All segments preserved
    assert int(result.refined_mask.sum()) == int(mask.sum())