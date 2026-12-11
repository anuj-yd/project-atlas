"""
Automated pytest suite for Level 3:
1. Mask geometry & morphological cleaning against synthetic rotated ground truth.
2. Non-blocking async VisionGrounder worker & invalid-response handling.
3. End-to-end VisionPipeline tracking, LOST absence, and re-acquisition.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from geometry import clean_mask, compute_motion, extract_mask_geometry
from grounder import AsyncGrounderWorker, VisionGrounder, validate_grounding_payload
from pipeline import VisionPipeline


def test_geometry_empty_mask():
    empty = np.zeros((480, 640), dtype=np.uint8)
    geom = extract_mask_geometry(empty)
    assert geom["area_px"] == 0
    assert geom["area_pct"] == 0.0
    assert geom["centroid_px"] is None
    assert geom["bbox"] is None
    assert geom["orientation_deg"] is None


def test_geometry_rotated_rectangle_accuracy():
    h, w = 480, 640
    mask = np.zeros((h, w), dtype=np.uint8)
    true_cx, true_cy = 310.0, 230.0
    true_angle = 28.0
    box = cv2.boxPoints(((true_cx, true_cy), (100, 40), true_angle)).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    # Add isolated noise pixels
    mask[10:12, 10:12] = 255
    cleaned = clean_mask(mask, min_area_px=50)
    geom = extract_mask_geometry(cleaned)

    assert geom["centroid_px"] is not None
    assert abs(geom["centroid_px"][0] - true_cx) < 1.5
    assert abs(geom["centroid_px"][1] - true_cy) < 1.5
    assert 3500 < geom["area_px"] < 4500

    # Orientation modulo 180 degrees
    ang = geom["orientation_deg"]
    assert ang is not None
    diff = abs((ang - true_angle + 90) % 180 - 90)
    assert diff < 3.0


def test_motion_handles_invalid_timestamps():
    m1 = compute_motion([100.0, 100.0], [90.0, 100.0], 1000.0, 1000.0)
    assert m1["displacement_px"] == 10.0
    assert m1["velocity_px_s"] is None

    m2 = compute_motion([100.0, 100.0], [90.0, 100.0], 1100.0, 1000.0)
    assert m2["speed_px_s"] == 100.0


def test_async_grounder_non_blocking_and_validation():
    mock_path = VISION_DIR / "samples" / "mock_grounding.json"
    grounder = VisionGrounder(offline=True, mock_grounding_path=str(mock_path), mock_delay_s=0.20)
    worker = AsyncGrounderWorker(grounder, cooldown_s=0.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        t0 = time.perf_counter()
        submitted = worker.submit_if_idle(frame, "the red target", 0, 0.0, prompt_version=1, force=True)
        assert submitted is True
        # Second submit while busy must be rejected (bounded 1 in-flight)
        assert worker.submit_if_idle(frame, "the red target", 1, 33.3, prompt_version=1, force=True) is False
        # Poll immediately must not block
        assert worker.poll(current_prompt_version=1) is None
        assert (time.perf_counter() - t0) < 0.05

        # Wait for worker to finish, then verify stale prompt_version is rejected
        time.sleep(0.25)
        assert worker.poll(current_prompt_version=2) is None
    finally:
        worker.shutdown()

    # Invalid payload validation
    try:
        validate_grounding_payload({"found": True, "bbox_norm": [0.5, 0.5, 0.2, 0.2]})
        assert False, "Expected ValueError for inverted box"
    except ValueError:
        pass


def test_end_to_end_tracking_lost_reacquire():
    video_path = VISION_DIR / "samples" / "sample.mp4"
    mock_path = VISION_DIR / "samples" / "mock_grounding.json"
    assert video_path.exists(), "Run generate_sample.py first"

    cap = cv2.VideoCapture(str(video_path))
    grounder = VisionGrounder(offline=True, mock_grounding_path=str(mock_path))
    pipeline = VisionPipeline(grounder, grounding_interval_s=0.5)

    statuses = []
    lost_areas = []
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipeline.process_frame(frame, idx * 33.33, "the red target")
            rec = res["record"]
            statuses.append(rec["status"])
            if rec["status"] == "LOST":
                lost_areas.append(rec["area_px"])
            idx += 1
    finally:
        cap.release()
        pipeline.close()

    assert "TRACKING" in statuses[:60]
    assert "LOST" in statuses[65:90]
    assert all(a == 0 for a in lost_areas)
    assert "TRACKING" in statuses[90:]
