"""
CPU-only sustained FPS and latency benchmark for Level 3 VisionPipeline.
Saves results to `candidate/vision/out/benchmark.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np

from grounder import VisionGrounder
from pipeline import VisionPipeline


def run_benchmark() -> dict:
    vision_dir = Path(__file__).parent
    video_path = vision_dir / "samples" / "sample.mp4"
    mock_path = vision_dir / "samples" / "mock_grounding.json"
    out_path = vision_dir / "out" / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("No frames loaded from sample.mp4; run generate_sample.py first.")

    h, w = frames[0].shape[:2]
    grounder = VisionGrounder(offline=True, mock_grounding_path=str(mock_path))
    pipeline = VisionPipeline(grounder, grounding_interval_s=3.0)

    latencies_ms = []
    state_counts = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}

    t_start = time.perf_counter()
    try:
        for idx, frame in enumerate(frames):
            ts_ms = idx * (1000.0 / 30.0)
            res = pipeline.process_frame(frame, ts_ms, "the red target")
            latencies_ms.append(res["latency_ms"])
            st = res["record"]["status"]
            state_counts[st] = state_counts.get(st, 0) + 1
    finally:
        pipeline.close()

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    arr = np.array(latencies_ms, dtype=np.float64)
    sustained_fps = len(frames) / elapsed_s

    result = {
        "device": "CPU",
        "input_resolution": [w, h],
        "working_resolution": [w, h],
        "processed_frames": len(frames),
        "elapsed_seconds": round(elapsed_s, 4),
        "sustained_fps": round(sustained_fps, 2),
        "avg_latency_ms": round(float(np.mean(arr)), 3),
        "median_latency_ms": round(float(np.median(arr)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "max_latency_ms": round(float(np.max(arr)), 3),
        "state_counts": state_counts,
        "grounding_requests": pipeline.worker.total_requests,
        "target_fps": 15,
        "passed": bool(sustained_fps >= 15.0),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
