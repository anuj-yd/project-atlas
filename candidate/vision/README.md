# PROJECT ATLAS — Level 3: Live Prompt-Driven Object Segmentation & Localization

## Overview
A CPU-only computer vision pipeline that decouples slow plain-English VLM/LLM semantic grounding from a fast local segmentation and optical-flow tracking loop, sustaining **88.31 FPS** (3-run median) at **640×480** on CPU.

## Setup (Windows PowerShell)
```powershell
python -m venv candidate/vision/.venv
candidate\vision\.venv\Scripts\python.exe -m pip install -r candidate/vision/requirements.txt
```

## Offline Demonstration
```powershell
python candidate/vision/samples/generate_sample.py
python candidate/vision/runner.py --prompt "the red target" --video candidate/vision/samples/sample.mp4 --offline
python candidate/vision/runner.py --prompt "the red target" --live candidate/vision/samples/frames --offline
```
Outputs are written to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.

## Live Evaluator API Configuration
Set environment variables (or copy `candidate/vision/.env.example` to `.env`):
```powershell
$env:VISION_API_URL = "https://api.openai.com/v1/chat/completions"
$env:VISION_API_KEY = "EVALUATOR_PROVIDED_KEY"
$env:VISION_MODEL = "gpt-4o-mini"
$env:VISION_PROVIDER = "openai"   # or "gemini"
```
Run on an unseen video or webcam:
```powershell
python candidate/vision/runner.py --prompt "the silver wrench" --video unseen_video.mp4
python candidate/vision/runner.py --prompt "the person holding a backpack" --live 0
```

## Tests & CPU Benchmark
```powershell
python -m pytest candidate/vision/tests -v
python candidate/vision/benchmark.py
```
Measured CPU performance (`640×480`, 120 frames, 3-run median): **88.31 sustained FPS**, `11.303 ms` avg latency, `24.774 ms` p95 latency (`candidate/vision/out/benchmark.json`).
