"""
Deterministic synthetic 640x480 sample video generator for Level 3 testing.
Generates:
- `sample.mp4` (120 frames: visible -> occluded -> absent -> re-entry)
- `frames/` (sequential PNG frames for --live directory testing)
- `mock_grounding.json` (bounding-box hints only, no masks)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


def generate_sample(out_dir: Path | None = None, num_frames: int = 120) -> dict:
    if out_dir is None:
        out_dir = Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = 640, 480
    rng = np.random.default_rng(42)

    video_path = out_dir / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))

    mock_responses = []

    for idx in range(num_frames):
        # Textured background + distractor
        frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Blue distractor circle on the bottom-right
        cv2.circle(frame, (520, 380), 32, (200, 90, 40), -1)

        # Target state schedule:
        # 0..64: visible & moving/rotating
        # 65..89: completely absent (tests LOST)
        # 90..119: re-enters (tests REACQUIRING -> TRACKING)
        visible = idx < 65 or idx >= 90

        if visible:
            t = idx if idx < 65 else (idx - 25)
            cx = int(140 + 3.2 * t)
            cy = int(220 + 45 * math.sin(t * 0.08))
            angle = (t * 2.5) % 180.0
            rw, rh = 86, 48

            rect = ((cx, cy), (rw, rh), angle)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillPoly(frame, [box], (30, 40, 220))  # Red target in BGR

            # Brief partial occlusion around frames 35..42
            if 35 <= idx <= 42:
                cv2.rectangle(frame, (cx - 12, cy - 40), (cx + 12, cy + 40), (90, 90, 90), -1)

            if idx in (0, 90):
                x1 = max(0.0, (cx - 55) / w)
                y1 = max(0.0, (cy - 55) / h)
                x2 = min(1.0, (cx + 55) / w)
                y2 = min(1.0, (cy + 55) / h)
                mock_responses.append({
                    "frame_idx": idx,
                    "found": True,
                    "bbox_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                    "confidence": 0.95,
                    "description": "the red target",
                })
        else:
            if idx == 65:
                mock_responses.append({
                    "frame_idx": idx,
                    "found": False,
                    "bbox_norm": None,
                    "confidence": 0.0,
                    "description": "Target absent",
                })

        writer.write(frame)
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), frame)

    writer.release()

    mock_path = out_dir / "mock_grounding.json"
    with open(mock_path, "w", encoding="utf-8") as f:
        json.dump({"responses": mock_responses}, f, indent=2)

    return {
        "video": str(video_path),
        "frames_dir": str(frames_dir),
        "mock_grounding": str(mock_path),
        "num_frames": num_frames,
    }


if __name__ == "__main__":
    info = generate_sample()
    print(json.dumps(info, indent=2))
