"""
Asynchronous plain-English semantic grounding adapter (VisionGrounder) and
non-blocking background worker (AsyncGrounderWorker).
Supports OpenAI-compatible, Gemini REST, and deterministic offline/mock modes.
"""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
import re
import time
from typing import Any

import cv2
from dotenv import load_dotenv
import numpy as np
import requests

load_dotenv()


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: list[float] | None
    confidence: float
    description: str
    request_id: int
    prompt_version: int
    source_frame_idx: int
    source_timestamp_ms: float
    response_timestamp_ms: float
    error: str | None = None


def validate_grounding_payload(payload: dict[str, Any]) -> tuple[bool, list[float] | None, float, str]:
    """Validates VLM/mock JSON grounding response."""
    if not isinstance(payload, dict) or "found" not in payload:
        raise ValueError("Missing 'found' field in grounding response")

    found = bool(payload["found"])
    conf = float(payload.get("confidence", 0.0))
    if not math.isfinite(conf):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    desc = str(payload.get("description", ""))

    if not found:
        return False, None, conf, desc

    box = payload.get("bbox_norm")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("Invalid 'bbox_norm' for found=true")

    coords = [float(v) for v in box]
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Non-finite coordinates in 'bbox_norm'")

    x1, y1, x2, y2 = coords
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    if x2 - x1 < 0.01 or y2 - y1 < 0.01:
        raise ValueError("Bounding box too small or inverted")

    return True, [x1, y1, x2, y2], conf, desc


def _extract_json_from_text(text: str) -> dict[str, Any]:
    """Extracts JSON object from plain or markdown-fenced VLM output."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return json.loads(text)


class VisionGrounder:
    """
    Env-var configured VLM/LLM grounding adapter.
    Reads VISION_API_URL, VISION_API_KEY, VISION_MODEL, VISION_PROVIDER,
    and VISION_TIMEOUT_SECONDS from environment variables.
    """

    def __init__(
        self,
        offline: bool = False,
        mock_grounding_path: str | None = None,
        mock_delay_s: float = 0.0,
    ) -> None:
        self.offline = offline
        self.mock_delay_s = mock_delay_s
        self.api_url = os.getenv("VISION_API_URL", "").strip()
        self.api_key = os.getenv("VISION_API_KEY", "").strip()
        self.model = os.getenv("VISION_MODEL", "gpt-4o-mini").strip()
        self.provider = os.getenv("VISION_PROVIDER", "openai").strip().lower()
        self.timeout_s = float(os.getenv("VISION_TIMEOUT_SECONDS", "15"))

        self._mock_entries: list[dict[str, Any]] = []
        if mock_grounding_path:
            with open(mock_grounding_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._mock_entries = sorted(
                data.get("responses", []),
                key=lambda r: int(r.get("frame_idx", 0)),
            )

    def ground(
        self,
        frame: np.ndarray,
        description: str,
        frame_idx: int,
        timestamp_ms: float,
        request_id: int,
        prompt_version: int,
    ) -> GroundingResult:
        if self.mock_delay_s > 0:
            time.sleep(self.mock_delay_s)

        if self.offline:
            return self._ground_offline(frame_idx, timestamp_ms, request_id, prompt_version)

        if not self.api_url or not self.api_key:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                description="Missing VISION_API_URL or VISION_API_KEY",
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=time.perf_counter() * 1000.0,
                error="MISSING_CREDENTIALS",
            )

        return self._ground_live(frame, description, frame_idx, timestamp_ms, request_id, prompt_version)

    def _ground_offline(
        self,
        frame_idx: int,
        timestamp_ms: float,
        request_id: int,
        prompt_version: int,
    ) -> GroundingResult:
        chosen = None
        for entry in self._mock_entries:
            if int(entry.get("frame_idx", 0)) <= frame_idx:
                chosen = entry
            else:
                break

        now_ms = time.perf_counter() * 1000.0
        if chosen is None:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                description="No mock grounding entry for frame",
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=now_ms,
            )

        try:
            found, box, conf, desc = validate_grounding_payload(chosen)
            return GroundingResult(
                found=found,
                bbox_norm=box,
                confidence=conf,
                description=desc,
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=now_ms,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                description=f"Invalid mock payload: {exc}",
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=now_ms,
                error="INVALID_MOCK_PAYLOAD",
            )

    def _ground_live(
        self,
        frame: np.ndarray,
        description: str,
        frame_idx: int,
        timestamp_ms: float,
        request_id: int,
        prompt_version: int,
    ) -> GroundingResult:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                description="JPEG encode failed",
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=time.perf_counter() * 1000.0,
                error="ENCODE_ERROR",
            )
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt_text = (
            f'Locate the target described as: "{description}". '
            "Return ONLY valid JSON with keys: "
            '{"found": boolean, "bbox_norm": [x_min, y_min, x_max, y_max] or null, '
            '"confidence": float in [0,1], "description": string}. '
            "Coordinates must be normalized [0,1] with origin at top-left. "
            "If the object is not visible, return found=false and bbox_norm=null."
        )

        try:
            if self.provider == "gemini":
                url = f"{self.api_url}?key={self.api_key}"
                body = {
                    "contents": [{
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }]
                }
                resp = requests.post(url, json=body, timeout=self.timeout_s)
                resp.raise_for_status()
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            else:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                body = {
                    "model": self.model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }],
                    "max_tokens": 200,
                }
                resp = requests.post(self.api_url, headers=headers, json=body, timeout=self.timeout_s)
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]

            parsed = _extract_json_from_text(raw_text)
            found, box, conf, desc = validate_grounding_payload(parsed)
            return GroundingResult(
                found=found,
                bbox_norm=box,
                confidence=conf,
                description=desc,
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=time.perf_counter() * 1000.0,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                description=f"Grounding error: {type(exc).__name__}",
                request_id=request_id,
                prompt_version=prompt_version,
                source_frame_idx=frame_idx,
                source_timestamp_ms=timestamp_ms,
                response_timestamp_ms=time.perf_counter() * 1000.0,
                error=type(exc).__name__,
            )


class AsyncGrounderWorker:
    """
    Bounded single-worker async wrapper around VisionGrounder.
    Never blocks the fast frame-processing loop.
    """

    def __init__(self, grounder: VisionGrounder, cooldown_s: float = 0.25) -> None:
        self.grounder = grounder
        self.cooldown_s = cooldown_s
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future[GroundingResult] | None = None
        self._request_id = 0
        self._last_submit_s = 0.0
        self.total_requests = 0

    def is_busy(self) -> bool:
        return self._future is not None and not self._future.done()

    def submit_if_idle(
        self,
        frame: np.ndarray,
        description: str,
        frame_idx: int,
        timestamp_ms: float,
        prompt_version: int,
        force: bool = False,
    ) -> bool:
        if self.is_busy():
            return False
        now = time.perf_counter()
        if not force and (now - self._last_submit_s) < self.cooldown_s:
            return False

        self._request_id += 1
        self.total_requests += 1
        self._last_submit_s = now
        frame_copy = frame.copy()
        self._future = self._executor.submit(
            self.grounder.ground,
            frame_copy,
            description,
            frame_idx,
            timestamp_ms,
            self._request_id,
            prompt_version,
        )
        return True

    def poll(self, current_prompt_version: int) -> GroundingResult | None:
        if self._future is None or not self._future.done():
            return None
        res = self._future.result()
        self._future = None
        if res.prompt_version != current_prompt_version:
            return None
        return res

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
