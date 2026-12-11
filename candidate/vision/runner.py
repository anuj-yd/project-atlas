"""
PROJECT ATLAS — Level 3 CLI Runner
Supports both `--video <path.mp4>` and `--live <camera_index | frame_dir>`
through the exact same `VisionPipeline.process_frame()` API.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterator

import cv2
import numpy as np

from grounder import VisionGrounder
from pipeline import VisionPipeline

STATE_COLORS = {
    "TRACKING": (0, 220, 0),      # Green
    "REACQUIRING": (0, 180, 255), # Amber
    "LOST": (0, 0, 255),          # Red
}


def draw_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    record: dict,
    prompt: str,
) -> np.ndarray:
    vis = frame.copy()
    status = record["status"]
    color = STATE_COLORS.get(status, (255, 255, 255))

    if status == "TRACKING" and mask is not None and cv2.countNonZero(mask) > 0:
        overlay = vis.copy()
        overlay[mask > 0] = color
        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

        bbox = record["bbox"]
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

        c = record["centroid_px"]
        if c:
            cx, cy = int(round(c[0])), int(round(c[1]))
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            angle = record["orientation_deg"]
            if angle is not None:
                rad = math.radians(angle)
                ex = int(round(cx + 35 * math.cos(rad)))
                ey = int(round(cy + 35 * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    cv2.putText(vis, f"STATUS: {status}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(vis, f"FPS: {record['fps_instant']:.1f}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, f"Prompt: {prompt[:45]}", (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return vis


def iter_video_frames(video_path: str) -> Iterator[tuple[np.ndarray, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or math.isnan(fps):
        fps = 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ts_ms <= 0 and idx > 0:
                ts_ms = (idx / fps) * 1000.0
            yield frame, float(ts_ms)
            idx += 1
    finally:
        cap.release()


def iter_live_frames(live_source: str, max_frames: int | None = None) -> Iterator[tuple[np.ndarray, float]]:
    if os.path.isdir(live_source):
        files = sorted(
            f for f in os.listdir(live_source)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        )
        for idx, fname in enumerate(files):
            if max_frames is not None and idx >= max_frames:
                break
            img = cv2.imread(os.path.join(live_source, fname))
            if img is not None:
                yield img, idx * (1000.0 / 30.0)
        return

    src = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open live source: {live_source}")
    t0 = time.perf_counter()
    idx = 0
    try:
        while max_frames is None or idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = (time.perf_counter() - t0) * 1000.0
            yield frame, ts_ms
            idx += 1
    finally:
        cap.release()


def run_pipeline(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    mock_path = args.mock_grounding
    if args.offline and not mock_path:
        default_mock = Path(__file__).parent / "samples" / "mock_grounding.json"
        if default_mock.exists():
            mock_path = str(default_mock)

    grounder = VisionGrounder(offline=args.offline, mock_grounding_path=mock_path)
    pipeline = VisionPipeline(grounder, grounding_interval_s=args.grounding_interval)

    frames_iter = (
        iter_video_frames(args.video)
        if args.video
        else iter_live_frames(args.live, max_frames=args.max_frames)
    )

    writer = None
    processed = 0
    t_start = time.perf_counter()
    latencies = []

    try:
        with open(tracks_path, "w", encoding="utf-8") as f_out:
            for frame, ts_ms in frames_iter:
                if args.max_frames is not None and processed >= args.max_frames:
                    break

                res = pipeline.process_frame(frame, ts_ms, args.prompt)
                rec = res["record"]
                latencies.append(res["latency_ms"])
                f_out.write(json.dumps(rec) + "\n")

                vis = draw_overlay(frame, res["mask"], rec, args.prompt)
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_path), fourcc, 30.0, (w, h))
                if writer.isOpened():
                    writer.write(vis)

                if args.preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                processed += 1
    finally:
        pipeline.close()
        if writer is not None:
            writer.release()
        if args.preview:
            cv2.destroyAllWindows()

    elapsed = max(1e-6, time.perf_counter() - t_start)
    return {
        "processed_frames": processed,
        "elapsed_seconds": round(elapsed, 4),
        "sustained_fps": round(processed / elapsed, 2),
        "tracks_path": str(tracks_path),
        "annotated_path": str(video_out_path),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 — Prompt-Driven Segmentation & Tracking")
    p.add_argument("--prompt", required=True, help="Plain-English description of the target object")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Path to input video file (.mp4)")
    src.add_argument("--live", help="Webcam index (e.g. 0), stream URL, or frame directory")
    p.add_argument("--offline", action="store_true", help="Use offline mock grounding mode (no API key)")
    p.add_argument("--mock-grounding", help="Path to mock grounding JSON file")
    p.add_argument("--output-dir", default=str(Path(__file__).parent / "out"), help="Output directory")
    p.add_argument("--grounding-interval", type=float, default=3.0, help="Periodic grounding interval (s)")
    p.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process")
    p.add_argument("--preview", action="store_true", help="Show live OpenCV preview window")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    summary = run_pipeline(args)
    print(json.dumps(summary, indent=2))
