# Media Transcribe API — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-file FastAPI service that transcribes audio and video files using faster-whisper, with API key authentication and Docker packaging for EasyPanel deployment.

**Architecture:** Single `main.py` with all logic — FastAPI app, WhisperModel loaded once at startup (global), FFmpeg invoked via subprocess for video-to-audio extraction, all config via env vars.

**Tech Stack:** Python 3.11, FastAPI, faster-whisper, FFmpeg, pytest, httpx, Docker

---

## File Structure

```
media-transcribe/
├── main.py               # All app logic
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container definition
├── docker-compose.yml    # EasyPanel deploy config
├── .env.example          # Template for secrets
└── tests/
    ├── __init__.py
    ├── conftest.py       # Pytest setup: env vars, WhisperModel mock, fixtures
    └── test_main.py      # All tests
```

---

### Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `main.py` (skeleton with all imports + config)

- [ ] **Step 1: Create `requirements.txt`**

```
fastapi
uvicorn[standard]
faster-whisper
python-multipart
pytest
httpx
```

- [ ] **Step 2: Create `.env.example`**

```
API_KEY=your-secret-key-here
WHISPER_MODEL=base
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

- [ ] **Step 3: Create `tests/__init__.py`** (empty file)

```bash
touch tests/__init__.py
```

- [ ] **Step 4: Create `tests/conftest.py`**

`WhisperModel` is instantiated at module level in `main.py`. The patch must start
before `main` is imported, so it runs here at conftest module level, not inside a
fixture. The `reset_model` autouse fixture ensures each test starts with a clean
mock state (no stale `side_effect` or `return_value` from a previous test).

```python
import os

os.environ["API_KEY"] = "test-key"
os.environ.setdefault("WHISPER_MODEL", "base")
os.environ.setdefault("WHISPER_DEVICE", "cpu")
os.environ.setdefault("WHISPER_COMPUTE_TYPE", "int8")

from unittest.mock import MagicMock, patch

_mock_whisper_instance = MagicMock()
_whisper_patch = patch("faster_whisper.WhisperModel", return_value=_mock_whisper_instance)
_whisper_patch.start()

import pytest
import main  # noqa: E402 — must import after patch is started


@pytest.fixture(autouse=True)
def reset_model():
    _mock_whisper_instance.reset_mock()
    _mock_whisper_instance.transcribe.side_effect = None
    _mock_whisper_instance.transcribe.return_value = (iter([]), MagicMock())


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    return TestClient(main.app)


@pytest.fixture
def mock_model():
    return _mock_whisper_instance


@pytest.fixture
def api_key():
    return "test-key"
```

- [ ] **Step 5: Create skeleton `main.py`**

All imports included upfront so later tasks only add logic, not import lines.

```python
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from faster_whisper import WhisperModel

API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("API_KEY environment variable is required")

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")

model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)

app = FastAPI()
```

- [ ] **Step 6: Install dependencies**

```bash
pip install -r requirements.txt
```

- [ ] **Step 7: Verify pytest runs with no errors**

```bash
pytest tests/ -v
```

Expected: `no tests ran` or `collected 0 items` — no import errors.

- [ ] **Step 8: Init git and commit**

```bash
git init
git add requirements.txt .env.example tests/ main.py
git commit -m "chore: project scaffold"
```

---

### Task 2: /health endpoint

**Files:**
- Create: `tests/test_main.py`
- Modify: `main.py`

- [ ] **Step 1: Write the failing test**

All imports that will be needed across all tasks are added at the top now.

```python
# tests/test_main.py
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "base"
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_main.py::test_health -v
```

Expected: FAIL — `404 Not Found`

- [ ] **Step 3: Add `/health` to `main.py`**

Add after `app = FastAPI()`:

```python
@app.get("/health")
def health():
    return {"status": "ok", "model": WHISPER_MODEL}
```

- [ ] **Step 4: Run to verify it passes**

```bash
pytest tests/test_main.py::test_health -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add /health endpoint"
```

---

### Task 3: Authentication

**Files:**
- Modify: `main.py`
- Modify: `tests/test_main.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_main.py`:

```python
def test_transcribe_no_key_returns_401(client):
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio", "audio/mpeg")},
    )
    assert response.status_code == 401


def test_transcribe_wrong_key_returns_401(client):
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio", "audio/mpeg")},
        headers={"X-API-Key": "wrong-key"},
    )
    assert response.status_code == 401


def test_transcribe_correct_key_returns_200(client, api_key):
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio", "audio/mpeg")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 200
```

- [ ] **Step 2: Run to verify they fail**

```bash
pytest tests/test_main.py::test_transcribe_no_key_returns_401 tests/test_main.py::test_transcribe_wrong_key_returns_401 tests/test_main.py::test_transcribe_correct_key_returns_200 -v
```

Expected: all FAIL with `404 Not Found`

- [ ] **Step 3: Add `require_api_key` and stub `/transcribe` to `main.py`**

Add after `app = FastAPI()`, before `/health`:

```python
def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
```

Add after the `/health` endpoint:

```python
@app.post("/transcribe", dependencies=[Depends(require_api_key)])
async def transcribe(audio: UploadFile = File(...)):
    return {"text": "", "duration": 0.0}
```

- [ ] **Step 4: Run all tests to verify they pass**

```bash
pytest tests/ -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add API key authentication"
```

---

### Task 4: File extension validation

**Files:**
- Modify: `main.py`
- Modify: `tests/test_main.py`

Audio and video extension tests are separate because video tests need subprocess
mocked after Task 6 wires in FFmpeg. Adding the mock now ensures these tests
remain valid through all future tasks.

- [ ] **Step 1: Write failing tests**

Add to `tests/test_main.py`:

```python
@pytest.mark.parametrize("filename", [
    "test.wav", "test.mp3", "test.ogg", "test.flac", "test.m4a", "test.aac",
])
def test_audio_extension_accepted(client, api_key, filename):
    response = client.post(
        "/transcribe",
        files={"audio": (filename, b"fake data", "application/octet-stream")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 200


@pytest.mark.parametrize("filename", [
    "test.mp4", "test.mkv", "test.webm", "test.mov", "test.avi",
])
def test_video_extension_accepted(client, api_key, filename):
    with patch("main.subprocess.run", return_value=MagicMock(returncode=0)):
        response = client.post(
            "/transcribe",
            files={"audio": (filename, b"fake data", "application/octet-stream")},
            headers={"X-API-Key": api_key},
        )
    assert response.status_code == 200


def test_invalid_extension_returns_415(client, api_key):
    response = client.post(
        "/transcribe",
        files={"audio": ("test.txt", b"fake data", "text/plain")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 415
    assert ".txt" in response.json()["detail"]
```

- [ ] **Step 2: Run to verify `test_invalid_extension_returns_415` fails**

```bash
pytest tests/test_main.py::test_invalid_extension_returns_415 -v
```

Expected: FAIL — gets `200` instead of `415`

- [ ] **Step 3: Add extension constants and validation to `main.py`**

Add after `app = FastAPI()`, before `require_api_key`:

```python
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
ALLOWED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
```

Replace the stub `transcribe` body:

```python
@app.post("/transcribe", dependencies=[Depends(require_api_key)])
async def transcribe(audio: UploadFile = File(...)):
    ext = Path(audio.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported media type: {ext}")
    return {"text": "", "duration": 0.0}
```

- [ ] **Step 4: Run all tests**

```bash
pytest tests/ -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add file extension validation"
```

---

### Task 5: FFmpeg audio extraction

**Files:**
- Modify: `main.py`
- Modify: `tests/test_main.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_main.py`:

```python
def test_extract_audio_returns_wav_path(tmp_path):
    import main
    video_path = str(tmp_path / "test.mp4")
    (tmp_path / "test.mp4").write_bytes(b"fake video")

    with patch("main.subprocess.run", return_value=MagicMock(returncode=0)):
        audio_path = main.extract_audio(video_path)

    assert audio_path.endswith(".wav")
    assert os.path.exists(audio_path)
    os.remove(audio_path)


def test_extract_audio_raises_500_when_ffmpeg_missing():
    import main

    with patch("main.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(HTTPException) as exc_info:
            main.extract_audio("/fake/video.mp4")

    assert exc_info.value.status_code == 500
    assert "FFmpeg not available" in exc_info.value.detail


def test_extract_audio_raises_500_when_ffmpeg_fails():
    import main

    version_ok = MagicMock(returncode=0)
    convert_fail = MagicMock(returncode=1, stderr=b"invalid codec error")

    with patch("main.subprocess.run", side_effect=[version_ok, convert_fail]):
        with pytest.raises(HTTPException) as exc_info:
            main.extract_audio("/fake/video.mp4")

    assert exc_info.value.status_code == 500
    assert "invalid codec error" in exc_info.value.detail
```

- [ ] **Step 2: Run to verify they fail**

```bash
pytest tests/test_main.py::test_extract_audio_returns_wav_path tests/test_main.py::test_extract_audio_raises_500_when_ffmpeg_missing tests/test_main.py::test_extract_audio_raises_500_when_ffmpeg_fails -v
```

Expected: FAIL — `AttributeError: module 'main' has no attribute 'extract_audio'`

- [ ] **Step 3: Add `extract_audio` to `main.py`**

Add after `ALLOWED_EXTENSIONS`, before `require_api_key`:

```python
def extract_audio(video_path: str) -> str:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True)
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="FFmpeg not available")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio_path = tmp.name

    result = subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", audio_path],
        capture_output=True,
    )
    if result.returncode != 0:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise HTTPException(status_code=500, detail=result.stderr.decode())

    return audio_path
```

- [ ] **Step 4: Run all tests**

```bash
pytest tests/ -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add FFmpeg audio extraction"
```

---

### Task 6: Complete /transcribe endpoint

**Files:**
- Modify: `main.py`
- Modify: `tests/test_main.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_main.py`:

```python
def _make_segment(text, end):
    seg = MagicMock()
    seg.text = text
    seg.end = end
    return seg


def test_transcribe_audio_returns_text_and_duration(client, mock_model, api_key):
    mock_model.transcribe.return_value = (
        iter([_make_segment("Olá mundo", 2.5)]),
        MagicMock(),
    )
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio data", "audio/mpeg")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "Olá mundo"
    assert data["duration"] == 2.5


def test_transcribe_video_extracts_audio_first(client, mock_model, api_key):
    mock_model.transcribe.return_value = (
        iter([_make_segment("Vídeo transcrito", 5.0)]),
        MagicMock(),
    )
    with patch("main.subprocess.run", return_value=MagicMock(returncode=0)):
        response = client.post(
            "/transcribe",
            files={"audio": ("test.mp4", b"fake video data", "video/mp4")},
            headers={"X-API-Key": api_key},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "Vídeo transcrito"
    assert data["duration"] == 5.0


def test_transcribe_empty_result(client, mock_model, api_key):
    mock_model.transcribe.return_value = (iter([]), MagicMock())
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio data", "audio/mpeg")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == ""
    assert data["duration"] == 0.0


def test_transcribe_whisper_error_returns_500(client, mock_model, api_key):
    mock_model.transcribe.side_effect = RuntimeError("model crashed")
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", b"fake audio data", "audio/mpeg")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 500
    assert "model crashed" in response.json()["detail"]
```

- [ ] **Step 2: Run to verify they fail**

```bash
pytest tests/test_main.py::test_transcribe_audio_returns_text_and_duration tests/test_main.py::test_transcribe_video_extracts_audio_first tests/test_main.py::test_transcribe_empty_result tests/test_main.py::test_transcribe_whisper_error_returns_500 -v
```

Expected: FAIL — stub returns `{"text": "", "duration": 0.0}` regardless of model mock

- [ ] **Step 3: Replace stub `/transcribe` body with full implementation**

Replace the `transcribe` function in `main.py`:

```python
@app.post("/transcribe", dependencies=[Depends(require_api_key)])
async def transcribe(audio: UploadFile = File(...)):
    ext = Path(audio.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported media type: {ext}")

    tmp_input = None
    tmp_audio = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_input = tmp.name
            tmp.write(await audio.read())

        transcribe_path = tmp_input
        if ext in VIDEO_EXTENSIONS:
            tmp_audio = extract_audio(tmp_input)
            transcribe_path = tmp_audio

        try:
            segments, _ = model.transcribe(transcribe_path, language="pt")
            segments = list(segments)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        text = " ".join(s.text.strip() for s in segments)
        duration = segments[-1].end if segments else 0.0

        return {"text": text, "duration": duration}
    finally:
        for path in [tmp_input, tmp_audio]:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
```

- [ ] **Step 4: Run all tests**

```bash
pytest tests/ -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: complete /transcribe endpoint with Whisper and FFmpeg"
```

---

### Task 7: Docker packaging

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`

- [ ] **Step 1: Create `Dockerfile`**

```dockerfile
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Create `docker-compose.yml`**

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    restart: unless-stopped
```

- [ ] **Step 3: Run all tests one final time**

```bash
pytest tests/ -v
```

Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add Dockerfile docker-compose.yml
git commit -m "feat: add Docker packaging for EasyPanel deployment"
```

---

## Post-deploy checklist (manual)

After deploying to EasyPanel:

1. Set `API_KEY` in EasyPanel environment variables (never commit `.env` with real keys)
2. Verify health: `curl https://your-domain/health`
3. Test transcription:
   ```bash
   curl -X POST https://your-domain/transcribe \
     -H "X-API-Key: your-key" \
     -F "audio=@sample.mp3"
   ```
4. First request will be slow — faster-whisper downloads the model weights on first run; subsequent requests are fast
