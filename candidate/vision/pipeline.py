"""
Shared core VisionPipeline exposing `process_frame(frame, timestamp_ms, description)`.
Used identically by both video file mode and live frame-stream mode.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from geometry import compute_motion, extract_mask_geometry
from grounder import AsyncGrounderWorker, VisionGrounder
from segmenter_tracker import SegmenterTracker


class VisionPipeline:
    """
    Combines asynchronous VisionGrounder with high-FPS local SegmenterTracker.
    """

    def __init__(
        self,
        grounder: VisionGrounder,
        grounding_interval_s: float = 3.0,
        ema_alpha: float = 0.5,
    ) -> None:
        self.worker = AsyncGrounderWorker(grounder, cooldown_s=0.02)
        self.tracker = SegmenterTracker()
        self.grounding_interval_s = grounding_interval_s
        self.ema_alpha = ema_alpha

        self.frame_idx = -1
        self._current_description: str | None = None
        self._prompt_version = 0
        self._last_grounding_submit_ms: float | None = None
        self._last_vlm_sync_ms: float | None = None

        self._prev_centroid_px: list[float] | None = None
        self._prev_timestamp_ms: float | None = None
        self._filtered_centroid: list[float] | None = None

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.frame_idx += 1

        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to process_frame")

        if description != self._current_description:
            self._current_description = description
            self._prompt_version += 1
            self.tracker.status = "REACQUIRING"
            self._last_grounding_submit_ms = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Non-blocking poll for completed grounding
        g_res = self.worker.poll(self._prompt_version)
        if g_res is not None:
            self._last_vlm_sync_ms = timestamp_ms
            if g_res.found and g_res.bbox_norm is not None:
                ok, mask = self.tracker.initialize_from_bbox(frame, gray, g_res.bbox_norm)
                if not ok:
                    self.tracker.reset_to_lost(frame.shape[:2])
            else:
                self.tracker.reset_to_lost(frame.shape[:2])
                self._prev_centroid_px = None
                self._filtered_centroid = None

        # 2. Schedule async grounding if needed (startup, periodic, or LOST/REACQUIRING)
        need_grounding = (
            self._last_grounding_submit_ms is None
            or self.tracker.status != "TRACKING"
            or (timestamp_ms - self._last_grounding_submit_ms) >= self.grounding_interval_s * 1000.0
        )
        if need_grounding:
            submitted = self.worker.submit_if_idle(
                frame,
                description,
                self.frame_idx,
                timestamp_ms,
                self._prompt_version,
                force=(self._last_grounding_submit_ms is None or self.tracker.status != "TRACKING"),
            )
            if submitted:
                self._last_grounding_submit_ms = timestamp_ms

        # 3. Propagate mask locally if we didn't just initialize on this frame
        if g_res is None:
            status, mask = self.tracker.propagate(frame, gray)
        else:
            status = self.tracker.status
            mask = self.tracker.mask if self.tracker.mask is not None else np.zeros(frame.shape[:2], dtype=np.uint8)

        # 4. Extract spatial geometry directly from cleaned binary mask
        if status == "TRACKING":
            geom = extract_mask_geometry(mask)
        else:
            geom = {
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "orientation_deg": None,
                "area_px": 0,
                "area_pct": 0.0,
            }

        # 5. Compute motion & temporal EMA filter
        if status == "TRACKING" and geom["centroid_px"] is not None:
            motion = compute_motion(
                geom["centroid_px"],
                self._prev_centroid_px,
                timestamp_ms,
                self._prev_timestamp_ms,
            )
            cx, cy = geom["centroid_px"]
            if self._filtered_centroid is None:
                self._filtered_centroid = [cx, cy]
            else:
                a = self.ema_alpha
                self._filtered_centroid = [
                    round(a * cx + (1.0 - a) * self._filtered_centroid[0], 2),
                    round(a * cy + (1.0 - a) * self._filtered_centroid[1], 2),
                ]
            self._prev_centroid_px = geom["centroid_px"]
            self._prev_timestamp_ms = timestamp_ms
        else:
            motion = {"displacement_px": None, "velocity_px_s": None, "speed_px_s": None}
            self._prev_centroid_px = None
            self._filtered_centroid = None

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        fps_instant = round(1.0 / elapsed_s, 2)
        vlm_sync_age_ms = (
            round(max(0.0, timestamp_ms - self._last_vlm_sync_ms), 2)
            if self._last_vlm_sync_ms is not None
            else None
        )

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": status,
            "centroid_px": geom["centroid_px"],
            "centroid_filtered_px": self._filtered_centroid,
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": motion["displacement_px"],
            "velocity_px_s": motion["velocity_px_s"],
            "speed_px_s": motion["speed_px_s"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }

        return {
            "record": record,
            "mask": mask,
            "latency_ms": elapsed_s * 1000.0,
        }

    def close(self) -> None:
        self.worker.shutdown()
