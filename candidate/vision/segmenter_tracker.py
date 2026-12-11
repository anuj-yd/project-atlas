"""
High-FPS local pixel-level segmentation and optical-flow mask propagation.
- Initial / re-acquisition segmentation: ROI-cropped GrabCut from grounding bbox.
- Frame-to-frame propagation: Lucas-Kanade sparse optical flow + RANSAC affine warp.
- Periodic lightweight color-evidence refinement & temporal consistency gating.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from geometry import clean_mask


class SegmenterTracker:
    """Maintains binary segmentation mask and tracking state (TRACKING | REACQUIRING | LOST)."""

    def __init__(self, min_area_px: int = 80, max_jump_ratio: float = 0.28) -> None:
        self.min_area_px = min_area_px
        self.max_jump_ratio = max_jump_ratio

        self.status: str = "REACQUIRING"
        self.mask: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.features: np.ndarray | None = None
        self.prev_centroid: tuple[float, float] | None = None
        self.prev_area: int | None = None
        self.fg_hsv_hist: np.ndarray | None = None
        self.frames_since_refine: int = 0
        self.lost_streak: int = 0

    def reset_to_lost(self, frame_shape: tuple[int, int]) -> np.ndarray:
        self.status = "LOST"
        self.mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        self.features = None
        self.prev_centroid = None
        self.prev_area = None
        self.fg_hsv_hist = None
        self.frames_since_refine = 0
        return self.mask

    def initialize_from_bbox(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        bbox_norm: list[float],
    ) -> tuple[bool, np.ndarray]:
        """Runs ROI-cropped GrabCut initialized from normalized [x1, y1, x2, y2]."""
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 2, int(round(bbox_norm[0] * w))))
        y1 = max(0, min(h - 2, int(round(bbox_norm[1] * h))))
        x2 = max(x1 + 2, min(w, int(round(bbox_norm[2] * w))))
        y2 = max(y1 + 2, min(h, int(round(bbox_norm[3] * h))))

        pad_x = max(8, int(0.15 * (x2 - x1)))
        pad_y = max(8, int(0.15 * (y2 - y1)))
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w, x2 + pad_x)
        ry2 = min(h, y2 + pad_y)

        roi = frame[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]
        if rh < 8 or rw < 8:
            return False, self.reset_to_lost((h, w))

        gc_mask = np.zeros((rh, rw), dtype=np.uint8)
        rect = (
            max(1, x1 - rx1),
            max(1, y1 - ry1),
            max(2, min(rw - 2, x2 - x1)),
            max(2, min(rh - 2, y2 - y1)),
        )
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return False, self.reset_to_lost((h, w))

        roi_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = roi_bin

        cleaned = clean_mask(full_mask, min_area_px=self.min_area_px)
        area = int(cv2.countNonZero(cleaned))
        if area < self.min_area_px:
            return False, self.reset_to_lost((h, w))

        self.mask = cleaned
        self.prev_gray = gray
        self.prev_area = area
        ys, xs = np.nonzero(cleaned)
        self.prev_centroid = (float(xs.mean()), float(ys.mean()))
        self._refresh_features(gray, cleaned)
        self._update_appearance(frame, cleaned)
        self.status = "TRACKING"
        self.lost_streak = 0
        self.frames_since_refine = 0
        return True, cleaned

    def propagate(self, frame: np.ndarray, gray: np.ndarray) -> tuple[str, np.ndarray]:
        """Propagates the previous mask to the current frame using LK optical flow."""
        h, w = frame.shape[:2]
        if self.mask is None or self.prev_gray is None or self.status == "LOST":
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        if self.features is None or len(self.features) < 6:
            self._refresh_features(self.prev_gray, self.mask)

        if self.features is None or len(self.features) < 4:
            self.lost_streak += 1
            if self.lost_streak >= 3:
                return "LOST", self.reset_to_lost((h, w))
            self.status = "REACQUIRING"
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.features,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        if p1 is None or st is None:
            self.lost_streak += 1
            self.status = "LOST" if self.lost_streak >= 3 else "REACQUIRING"
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        good_new = p1[st.ravel() == 1]
        good_old = self.features[st.ravel() == 1]
        if len(good_new) < 4:
            self.lost_streak += 1
            if self.lost_streak >= 3:
                return "LOST", self.reset_to_lost((h, w))
            self.status = "REACQUIRING"
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        M, inliers = cv2.estimateAffinePartial2D(
            good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if M is None or inliers is None or int(inliers.sum()) < 3:
            self.lost_streak += 1
            if self.lost_streak >= 3:
                return "LOST", self.reset_to_lost((h, w))
            self.status = "REACQUIRING"
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        warped = cv2.warpAffine(
            self.mask,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        cleaned = clean_mask(
            warped,
            prev_centroid=self.prev_centroid,
            prev_area=self.prev_area,
            min_area_px=self.min_area_px,
        )
        area = int(cv2.countNonZero(cleaned))

        # Validate area & centroid jump
        if area < self.min_area_px or (
            self.prev_area and (area > self.prev_area * 2.2 or area < self.prev_area * 0.35)
        ):
            self.lost_streak += 1
            if self.lost_streak >= 3:
                return "LOST", self.reset_to_lost((h, w))
            self.status = "REACQUIRING"
            self.prev_gray = gray
            return self.status, np.zeros((h, w), dtype=np.uint8)

        ys, xs = np.nonzero(cleaned)
        cx, cy = float(xs.mean()), float(ys.mean())
        if self.prev_centroid is not None:
            jump = math.hypot(cx - self.prev_centroid[0], cy - self.prev_centroid[1])
            if jump > math.hypot(w, h) * self.max_jump_ratio:
                self.lost_streak += 1
                if self.lost_streak >= 3:
                    return "LOST", self.reset_to_lost((h, w))
                self.status = "REACQUIRING"
                self.prev_gray = gray
                return self.status, np.zeros((h, w), dtype=np.uint8)

        # Appearance consistency check (HSV histogram correlation)
        if self.fg_hsv_hist is not None and self.frames_since_refine % 5 == 0:
            corr = self._compare_appearance(frame, cleaned)
            if corr < 0.25:
                self.lost_streak += 1
                if self.lost_streak >= 3:
                    return "LOST", self.reset_to_lost((h, w))
                self.status = "REACQUIRING"
                self.prev_gray = gray
                return self.status, np.zeros((h, w), dtype=np.uint8)

        self.mask = cleaned
        self.prev_gray = gray
        self.prev_centroid = (cx, cy)
        self.prev_area = area
        self.status = "TRACKING"
        self.lost_streak = 0
        self.frames_since_refine += 1

        if self.frames_since_refine % 6 == 0 or len(good_new) < 12:
            self._refresh_features(gray, cleaned)
        else:
            self.features = good_new.reshape(-1, 1, 2)

        return self.status, cleaned

    def _refresh_features(self, gray: np.ndarray, mask: np.ndarray) -> None:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=40,
            qualityLevel=0.05,
            minDistance=5,
            mask=mask,
        )
        self.features = pts

    def _update_appearance(self, frame: np.ndarray, mask: np.ndarray) -> None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        self.fg_hsv_hist = hist

    def _compare_appearance(self, frame: np.ndarray, mask: np.ndarray) -> float:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return float(cv2.compareHist(self.fg_hsv_hist, hist, cv2.HISTCMP_CORREL))
