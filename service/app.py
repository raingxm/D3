import asyncio
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from service.inference import D3Detector, DecodeTimeout, InvalidVideo


class TimedFeature(BaseModel):
    timestamp_seconds: float
    value: float


class DetectionResult(BaseModel):
    model: str
    encoder: str
    loss: str
    score: float
    video_duration_seconds: float
    sampling_fps: int
    analysis_start_seconds: float
    analysis_end_seconds: float
    frame_timestamps_seconds: list[float]
    first_order: list[float]
    second_order: list[TimedFeature]
    preprocessing_seconds: float
    inference_seconds: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.max_upload_bytes = int(os.getenv("D3_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
    if app.state.max_upload_bytes <= 0:
        raise ValueError("D3_MAX_UPLOAD_BYTES must be positive.")
    app.state.detector = await run_in_threadpool(D3Detector)
    app.state.detect_lock = asyncio.Lock()
    yield


app = FastAPI(title="D3 video detection", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ready", "model": "D3"}


def detect_upload(detector: D3Detector, video: UploadFile) -> dict:
    with TemporaryDirectory(prefix="d3-") as directory:
        path = Path(directory) / "input.mp4"
        with path.open("wb") as output:
            shutil.copyfileobj(video.file, output, length=1024 * 1024)
        return detector.detect(path)


@app.post("/api/v1/detect", response_model=DetectionResult)
async def detect(request: Request, video: Annotated[UploadFile, File()]) -> dict:
    if len((await request.form()).getlist("video")) != 1:
        raise HTTPException(422, "Upload exactly one video.")
    if Path(video.filename or "").suffix.lower() != ".mp4":
        raise HTTPException(415, "Upload one MP4 file in the video field.")
    if not video.size:
        raise HTTPException(422, "The uploaded video is empty.")
    if video.size > request.app.state.max_upload_bytes:
        raise HTTPException(413, "The MP4 exceeds D3_MAX_UPLOAD_BYTES.")
    async with request.app.state.detect_lock:
        try:
            return await run_in_threadpool(detect_upload, request.app.state.detector, video)
        except InvalidVideo as exc:
            raise HTTPException(422, str(exc)) from exc
        except DecodeTimeout as exc:
            raise HTTPException(408, str(exc)) from exc
