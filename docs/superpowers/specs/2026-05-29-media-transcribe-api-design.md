# Media Transcribe API — Design Spec

**Date:** 2026-05-29  
**Status:** Approved

## Overview

Single-file FastAPI service that transcribes audio and video files using `faster-whisper`. Runs on a VPS managed via EasyPanel, containerized with Docker.

## Architecture

Single `main.py` with:
- FastAPI app
- WhisperModel loaded once at startup (global, shared across requests)
- All configuration via environment variables
- FFmpeg called via `subprocess` for video-to-audio extraction

### File Structure

```
media-transcribe/
├── main.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Configuration (Environment Variables)

| Variable | Default | Required | Description |
|---|---|---|---|
| `API_KEY` | — | Yes | Authentication key for all protected endpoints |
| `WHISPER_MODEL` | `base` | No | Model size: `tiny`, `base`, `small`, `medium`, `large` |
| `WHISPER_DEVICE` | `cpu` | No | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | No | `int8`, `float16`, `float32` |

If `API_KEY` is not set, the application must refuse to start (raise at import time).

## Endpoints

### `GET /health` (unauthenticated)

Returns service status. Used by EasyPanel for container health checks.

**Response 200:**
```json
{"status": "ok", "model": "base"}
```

### `POST /transcribe` (requires `X-API-Key` header)

Accepts an audio or video file upload and returns the transcription.

**Request:** `multipart/form-data` with field `audio` of type `UploadFile`.

**Supported formats:**
- Audio: `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.aac`
- Video: `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`

**Response 200:**
```json
{"text": "transcrição completa aqui", "duration": 12.4}
```

## Request Flow

1. Validate `X-API-Key` header → 401 if missing or wrong
2. Validate file extension against allowed list → 415 if unsupported
3. Save upload to `tempfile.NamedTemporaryFile(delete=False)`
4. If video format: extract audio via `subprocess` FFmpeg to a second temp `.wav` file
5. Call `model.transcribe(path, language="pt")`
6. Join segments into full text string; get duration from last segment end time
7. Return `{"text": text, "duration": duration}`
8. `finally`: delete all temp files created in this request (original + extracted audio)

## Error Handling

| Condition | HTTP Status | Detail |
|---|---|---|
| Missing or invalid `X-API-Key` | 401 | `Unauthorized` |
| Unsupported file extension | 415 | `Unsupported media type: .xyz` |
| FFmpeg binary not found | 500 | `FFmpeg not available` |
| FFmpeg extraction fails | 500 | stderr output from FFmpeg |
| Whisper transcription error | 500 | exception message |
| Temp file cleanup | — | always in `finally`, never raises |

## Authentication

FastAPI `Depends` pattern:

```python
def require_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
```

Applied to every protected route via `dependencies=[Depends(require_api_key)]`.

## Docker Setup

**`Dockerfile`:**
- Base: `python:3.11-slim`
- Install `ffmpeg` via `apt-get`
- Copy `requirements.txt` and install dependencies
- Copy `main.py`
- Expose port `8000`
- CMD: `uvicorn main:app --host 0.0.0.0 --port 8000`

**`docker-compose.yml`:**
- Single service `api`
- Port mapping `8000:8000`
- `env_file: .env` for secrets
- Restart policy: `unless-stopped`

**`requirements.txt`:**
```
fastapi
uvicorn[standard]
faster-whisper
python-multipart
```

## Out of Scope

- Multi-language support per request (language is fixed to `pt`)
- Async/background job processing
- Result storage or caching
- Rate limiting
- GPU support configuration (device is env-var driven, but no GPU-specific setup)
