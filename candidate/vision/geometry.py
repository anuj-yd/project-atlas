"""
Morphological mask cleaning and spatial geometry extraction from binary masks.
All coordinates are reported in the original frame space.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def clean_mask(
    mask: np.ndarray,
    prev_centroid: tuple[float, float] | None = None,
    prev_area: int | None = None,
    min_area_px: int = 80,
) -> np.ndarray:
    """
    Cleans a binary mask (0 / 255) using morphological open/close and selects
    the best-matching connected component.
    """
    if mask is None or mask.size == 0:
        return mask

    binary = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(closed)

    best_label = -1
    best_score = -1e18

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = float(centroids[label][0]), float(centroids[label][1])
        score = float(area)
        if prev_centroid is not None:
            dist = math.hypot(cx - prev_centroid[0], cy - prev_centroid[1])
            score -= dist * 15.0
        if prev_area is not None and prev_area > 0:
            area_diff = abs(area - prev_area) / float(prev_area)
            score -= area_diff * 500.0
        if score > best_score:
            best_score = score
            best_label = label

    if best_label == -1:
        return np.zeros_like(closed)

    out = np.zeros_like(closed)
    out[labels == best_label] = 255
    return out


def extract_mask_geometry(mask: np.ndarray) -> dict[str, Any]:
    """
    Extracts centroid_px, centroid_norm, bbox [x, y, w, h], orientation_deg,
    area_px, and area_pct directly from a cleaned binary mask.
    """
    h, w = mask.shape[:2]
    area_px = int(cv2.countNonZero(mask))
    total_px = max(1, h * w)
    area_pct = round(100.0 * area_px / total_px, 4)

    if area_px == 0:
        return {
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
        }

    m = cv2.moments(mask, binaryImage=True)
    m00 = m["m00"]
    if m00 <= 1e-6:
        return {
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
        }

    cx = float(m["m10"] / m00)
    cy = float(m["m01"] / m00)
    cx_norm = float(min(1.0, max(0.0, cx / max(1, w - 1))))
    cy_norm = float(min(1.0, max(0.0, cy / max(1, h - 1))))

    ys, xs = np.nonzero(mask)
    x_min = int(xs.min())
    y_min = int(ys.min())
    bw = int(xs.max() - x_min + 1)
    bh = int(ys.max() - y_min + 1)

    # Principal-axis orientation in [-90, 90) degrees (image +x right, +y down)
    mu20 = m["mu20"]
    mu02 = m["mu02"]
    mu11 = m["mu11"]
    denom = mu20 - mu02
    # Check if shape is nearly circular/isotropic where orientation is ambiguous
    eccentricity_num = denom * denom + 4.0 * mu11 * mu11
    eccentricity_den = (mu20 + mu02) ** 2 + 1e-9
    if eccentricity_num / eccentricity_den < 0.02:
        orientation_deg = None
    else:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, denom)
        orientation_deg = round(math.degrees(theta_rad), 2)

    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx_norm, 4), round(cy_norm, 4)],
        "bbox": [x_min, y_min, bw, bh],
        "orientation_deg": orientation_deg,
        "area_px": area_px,
        "area_pct": area_pct,
    }


def compute_motion(
    centroid_px: list[float] | None,
    prev_centroid_px: list[float] | None,
    timestamp_ms: float,
    prev_timestamp_ms: float | None,
) -> dict[str, Any]:
    """Computes frame-to-frame displacement_px, velocity_px_s, and speed_px_s."""
    if centroid_px is None or prev_centroid_px is None or prev_timestamp_ms is None:
        return {
            "displacement_px": None,
            "velocity_px_s": None,
            "speed_px_s": None,
        }

    dt_s = (timestamp_ms - prev_timestamp_ms) / 1000.0
    dx = centroid_px[0] - prev_centroid_px[0]
    dy = centroid_px[1] - prev_centroid_px[1]
    disp = math.hypot(dx, dy)

    if dt_s <= 1e-6:
        return {
            "displacement_px": round(disp, 2),
            "velocity_px_s": None,
            "speed_px_s": None,
        }

    vx = dx / dt_s
    vy = dy / dt_s
    speed = math.hypot(vx, vy)
    return {
        "displacement_px": round(disp, 2),
        "velocity_px_s": [round(vx, 2), round(vy, 2)],
        "speed_px_s": round(speed, 2),
    }
