"""Local FastAPI bridge for Dadi's Recipe AI.

The frontend contract mirrors lib/api/client.ts:
  POST /uploads -> {jobId, uploadUrl}
  PUT  /uploads/{job_id}/file -> accepts raw video bytes
  GET  /jobs/{job_id} -> ProcessingStatus
  GET  /recipes/{recipe_id}/validated -> recipe_validated.json

The long-running processing pipeline runs in a background task. It reuses the
existing CLI modules and does not modify the audio/vision/fusion/recipe agents.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
UPLOAD_DIR = PROJECT_ROOT / "data" / "videos" / "uploads"
MAX_UPLOAD_BYTES = int(os.getenv("DADI_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
API_PUBLIC_URL = os.getenv("DADI_API_PUBLIC_URL", "http://127.0.0.1:8000").rstrip("/")

app = FastAPI(title="Dadi's Recipe AI API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "DADI_FRONTEND_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# This in-memory job store is suitable for the first local demo. For AWS,
# replace it with persistent storage/queue state (e.g. DynamoDB + SQS).
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


class CreateUploadRequest(BaseModel):
    fileName: str = Field(min_length=1, max_length=255)
    contentType: str = Field(default="application/octet-stream", max_length=120)
    size: int = Field(gt=0)
    recipeName: str = Field(default="", max_length=120)


def _slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")[:48] or "recipe"


def _set_status(job_id: str, stage: str, progress: float, **extra: Any) -> None:
    with JOBS_LOCK:
        if job_id not in JOBS:
            return
        JOBS[job_id]["status"] = {
            "jobId": job_id,
            "stage": stage,
            "progress": max(0.0, min(1.0, progress)),
            **extra,
        }
        JOBS[job_id]["updatedAt"] = datetime.now(timezone.utc).isoformat()


def _run_stage(job_id: str, label: str, args: list[str]) -> None:
    """Run one existing pipeline module and append its output to the job log."""
    run_dir = OUTPUT_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "api_processing.log"

    completed = subprocess.run(
        args,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n{'=' * 18} {label} {'=' * 18}\n")
        if completed.stdout:
            log.write(completed.stdout)
            if not completed.stdout.endswith("\n"):
                log.write("\n")
        if completed.stderr:
            log.write("[stderr]\n")
            log.write(completed.stderr)
            if not completed.stderr.endswith("\n"):
                log.write("\n")
        log.write(f"Exit code: {completed.returncode}\n")

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "No output returned.").strip()
        raise RuntimeError(f"{label} failed (exit {completed.returncode}): {detail[-2500:]}")


def _process_video_job(job_id: str) -> None:
    """Run audio -> vision -> Task 9 validation -> fusion -> final recipe -> Step D."""
    job = JOBS.get(job_id)
    if not job:
        return

    video_path: Path = job["video_path"]
    python = sys.executable

    try:
        # Stages 1-8: extract, transcribe, Hinglish, quality, normalize,
        # event extraction, confidence/questions and initial recipe.
        _set_status(job_id, "transcribing", 0.10)
        _run_stage(
            job_id,
            "Audio pipeline (Stages 1-8)",
            [python, "-m", "app.audio_pipeline", str(video_path), "--language", "hi"],
        )

        # Stages 9-10: select key frames and run visual checks.
        _set_status(job_id, "frames", 0.38)
        _run_stage(job_id, "Select video frames", [python, "-m", "app.vision.select_frames", job_id])
        _run_stage(job_id, "Visual analysis", [python, "-m", "app.vision.visual_check", job_id])

        # Task 9 validator must run before fusion because fusion consumes
        # validation.json from this validator.
        _set_status(job_id, "ingredients", 0.58)
        _run_stage(job_id, "Task 9 validator", [python, "-m", "app.agents.validator", job_id])

        # Step B and Step C.
        _set_status(job_id, "writing", 0.76)
        _run_stage(job_id, "Evidence fusion", [python, "-m", "app.fusion.fuse", job_id])
        _run_stage(job_id, "Final recipe generation", [python, "-m", "app.recipe.finalize", job_id])

        # Task 11 Step D: final validation after fresh evidence + final recipe.
        _run_stage(job_id, "Task 11 Step D final validation", [python, "-m", "app.agents.validate_final", job_id])

        validated_path = OUTPUT_DIR / job_id / "recipe_validated.json"
        if not validated_path.exists():
            raise FileNotFoundError(f"Expected validated recipe was not created: {validated_path}")

        _set_status(job_id, "done", 1.0, recipeId=job_id)
    except Exception as exc:  # status is surfaced to the upload UI via /jobs/{id}
        _set_status(job_id, "done", 1.0, error=str(exc))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "dadi-recipe-ai-api"}


@app.post("/uploads")
def create_upload(payload: CreateUploadRequest) -> dict[str, str]:
    extension = Path(payload.fileName).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{extension}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    if payload.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")

    # make_video_id() derives the output folder from the uploaded file's stem.
    # Add a unique suffix so two uploads with the same filename never overwrite.
    base = _slug(payload.recipeName or Path(payload.fileName).stem)
    job_id = f"{base}_{uuid.uuid4().hex[:8]}"

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    video_path = UPLOAD_DIR / f"{job_id}{extension}"

    with JOBS_LOCK:
        JOBS[job_id] = {
            "video_path": video_path,
            "file_name": Path(payload.fileName).name,
            "recipe_name": payload.recipeName,
            "status": {"jobId": job_id, "stage": "uploading", "progress": 0.0},
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "uploaded": False,
        }

    return {
        "jobId": job_id,
        "uploadUrl": f"{API_PUBLIC_URL}/uploads/{job_id}/file",
    }


@app.put("/uploads/{job_id}/file", status_code=202)
async def receive_upload(job_id: str, request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Upload session not found or expired.")
    if job.get("uploaded"):
        raise HTTPException(status_code=409, detail="This upload has already been received.")

    destination: Path = job["video_path"]
    temporary = destination.with_suffix(destination.suffix + ".part")
    total = 0

    try:
        with temporary.open("wb") as output:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit.")
                output.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    with JOBS_LOCK:
        JOBS[job_id]["uploaded"] = True
        JOBS[job_id]["actualSize"] = total

    background_tasks.add_task(_process_video_job, job_id)
    return {"jobId": job_id, "status": "uploaded", "message": "Video received; processing started."}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Processing job not found. The local API may have restarted.")
    return dict(job["status"])


def _safe_video_id(video_id: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", video_id):
        raise HTTPException(status_code=400, detail="Invalid recipe ID.")
    return video_id


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Recipe output not found: {path.name}") from None
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Recipe JSON is invalid: {path.name}: {exc}") from exc


@app.get("/recipes/{recipe_id}/validated")
def get_validated_recipe(recipe_id: str) -> Any:
    recipe_id = _safe_video_id(recipe_id)
    run_dir = OUTPUT_DIR / recipe_id
    validated = run_dir / "recipe_validated.json"
    final = run_dir / "recipe_final.json"
    if validated.exists():
        return _read_json(validated)
    if final.exists():
        return _read_json(final)
    raise HTTPException(status_code=404, detail="Validated recipe is not ready yet.")


@app.get("/recipes/{recipe_id}")
def get_recipe(recipe_id: str) -> Any:
    recipe_id = _safe_video_id(recipe_id)
    return _read_json(OUTPUT_DIR / recipe_id / "recipe.json")


@app.get("/recipes/{recipe_id}/questions")
def get_recipe_questions(recipe_id: str) -> Any:
    recipe_id = _safe_video_id(recipe_id)
    run_dir = OUTPUT_DIR / recipe_id
    final_questions = run_dir / "questions_for_dadi_final.json"
    if final_questions.exists():
        return _read_json(final_questions)
    validated = run_dir / "recipe_validated.json"
    if validated.exists():
        data = _read_json(validated)
        return data.get("questions_for_dadi", [])
    final = run_dir / "recipe_final.json"
    if final.exists():
        data = _read_json(final)
        return data.get("questions_for_dadi", [])
    raise HTTPException(status_code=404, detail="Recipe questions are not ready yet.")


@app.get("/recipes")
def list_recipes() -> list[dict[str, Any]]:
    """Return lightweight summaries; no generated food image is fabricated."""
    summaries: list[dict[str, Any]] = []
    if not OUTPUT_DIR.exists():
        return summaries
    for folder in OUTPUT_DIR.iterdir():
        if not folder.is_dir():
            continue
        recipe_path = folder / "recipe_validated.json"
        if not recipe_path.exists():
            recipe_path = folder / "recipe_final.json"
        if not recipe_path.exists():
            continue
        try:
            data = json.loads(recipe_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        questions = data.get("questions_for_dadi", []) or []
        summaries.append({
            "id": folder.name,
            "title": data.get("title") or folder.name.replace("_", " ").title(),
            "localTitle": data.get("title"),
            "image": "/images/gajar-halwa-finished.png" if folder.name == "gajar_ka_halwa" else "",
            "narrator": "Dadi",
            "status": "needs-review" if questions else "ready",
            "openQuestions": len(questions),
            "available": True,
        })
    summaries.sort(key=lambda item: item["id"], reverse=True)
    return summaries
