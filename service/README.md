# D3 single-video API

Requires Python 3.11.13 or later, one CUDA GPU, and `ffmpeg` and `ffprobe` on PATH. The service uses the upstream D3 model and frame preprocessing with XCLIP-16 and L2. On first start the model loads `microsoft/xclip-base-patch16` from Hugging Face. Prepopulate the Hugging Face cache to run offline.

From the repository root, install the service requirements in a dedicated virtual environment and run one worker per GPU.

```bash
python -m pip install -r service/requirements.txt
CUDA_VISIBLE_DEVICES=0 python -m uvicorn service.app:app --host 127.0.0.1 --port 18014
```

```bash
curl -fsS http://127.0.0.1:18014/health
curl -fsS -F 'video=@sample.mp4' http://127.0.0.1:18014/api/v1/detect
```

The request contains one MP4 in the multipart `video` field. The default file limit is 50 MiB and can be configured with `D3_MAX_UPLOAD_BYTES`. Set a request-body limit at the reverse proxy when exposing the multipart endpoint to clients.

| Response field | Meaning |
| --- | --- |
| `model`, `encoder`, `loss` | D3 configuration |
| `score` | Upstream D3 score, the sample standard deviation of the second-order values |
| `video_duration_seconds` | Input video duration reported by ffprobe |
| `sampling_fps` | FFmpeg output sampling grid |
| `analysis_start_seconds`, `analysis_end_seconds` | First and last timestamps actually used by D3 |
| `frame_timestamps_seconds` | Sampling-grid timestamps of the analyzed frames |
| `first_order` | Entry i is the L2 feature distance between sampled frames i and i+1 |
| `second_order` | Signed change between adjacent first-order values, timestamped at the middle frame of each three-frame group |
| `preprocessing_seconds`, `inference_seconds` | Probe, frame extraction and preprocessing time, and synchronized GPU calculation time |

The service samples up to the first three seconds at 8 fps and passes the first 8 or 16 frames to the upstream loader, depending on how many are available. A low-frame-rate input can contribute repeated frames. The score covers the returned analysis range. The API returns the original score without applying a classification threshold. If the upload is too large, unsupported, or cannot be decoded, it receives an HTTP error with a `detail` message.
