import json
import math
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import torch

from data.datasets import read_video, set_preprocessing
from models import D3_model


ENCODER = "XCLIP-16"
LOSS = "l2"
SAMPLE_FPS = 8
WINDOW_SECONDS = 3
DECODE_TIMEOUT_SECONDS = 20


class InvalidVideo(ValueError):
    pass


class DecodeTimeout(Exception):
    pass


def run_media_command(args: list[str]) -> str:
    try:
        return subprocess.run(
            args, check=True, capture_output=True, text=True, timeout=DECODE_TIMEOUT_SECONDS
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise DecodeTimeout("Video decoding timed out.") from exc
    except subprocess.CalledProcessError as exc:
        raise InvalidVideo("The uploaded MP4 could not be decoded.") from exc


def video_duration(video: Path) -> float:
    metadata = json.loads(run_media_command([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "V:0",
        "-show_entries", "stream=index:format=format_name,duration:format_tags=major_brand",
        "-of", "json", str(video),
    ]))
    container = metadata.get("format", {})
    formats = container.get("format_name", "").split(",")
    brand = container.get("tags", {}).get("major_brand", "").strip().lower()
    if "mp4" not in formats or brand == "qt" or not metadata.get("streams"):
        raise InvalidVideo("The upload must be an MP4 with a video track.")
    try:
        duration = float(container["duration"])
    except (KeyError, ValueError) as exc:
        raise InvalidVideo("The MP4 duration could not be read.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise InvalidVideo("The MP4 duration must be positive.")
    return duration


class D3Detector:
    def __init__(self) -> None:
        for executable in ("ffmpeg", "ffprobe"):
            if shutil.which(executable) is None:
                raise RuntimeError(f"{executable} must be installed on PATH.")
        if not torch.cuda.is_available():
            raise RuntimeError("D3 requires a CUDA GPU.")
        self.model = D3_model(encoder_type=ENCODER, loss_type=LOSS).eval().cuda()
        self.transform = set_preprocessing(None, None)

    @torch.inference_mode()
    def detect(self, video: Path) -> dict:
        start = perf_counter()
        duration = video_duration(video)
        frames = video.parent / "frames"
        frames.mkdir()
        run_media_command([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-protocol_whitelist", "file", "-threads", "1", "-ss", "0",
            "-i", str(video), "-t", str(WINDOW_SECONDS), "-map", "0:V:0",
            "-vf", f"fps={SAMPLE_FPS}", "-threads", "1", str(frames / "%d.jpg"),
        ])
        if len(list(frames.glob("*.jpg"))) < SAMPLE_FPS:
            raise InvalidVideo("The video yielded fewer than 8 sampled frames.")
        batch = read_video(str(frames), self.transform).unsqueeze(0)
        preprocessing_seconds = perf_counter() - start

        batch = batch.cuda()
        torch.cuda.synchronize()
        inference_start = perf_counter()
        features, _, score = self.model(batch)
        first = torch.norm(features[0, 1:] - features[0, :-1], p=2, dim=-1)
        second = first.diff()
        torch.cuda.synchronize()
        inference_seconds = perf_counter() - inference_start

        timestamps = [index / SAMPLE_FPS for index in range(batch.shape[1])]
        second_order = [
            {"timestamp_seconds": timestamp, "value": value}
            for timestamp, value in zip(timestamps[1:-1], second.tolist(), strict=True)
        ]
        return {
            "model": "D3",
            "encoder": ENCODER,
            "loss": LOSS,
            "score": score.item(),
            "video_duration_seconds": duration,
            "sampling_fps": SAMPLE_FPS,
            "analysis_start_seconds": timestamps[0],
            "analysis_end_seconds": timestamps[-1],
            "frame_timestamps_seconds": timestamps,
            "first_order": first.tolist(),
            "second_order": second_order,
            "preprocessing_seconds": preprocessing_seconds,
            "inference_seconds": inference_seconds,
        }
