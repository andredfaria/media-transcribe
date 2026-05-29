import os
import subprocess
import tempfile
from pathlib import Path
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from faster_whisper import WhisperModel

API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("API_KEY environment variable is required")

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
UPLOAD_LIMIT_BYTES = int(os.environ.get("UPLOAD_LIMIT_MB", "200")) * 1024 * 1024

model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)

app = FastAPI()

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
ALLOWED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def extract_audio(video_path: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio_path = tmp.name

    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", audio_path],
            capture_output=True,
        )
    except FileNotFoundError:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise HTTPException(status_code=500, detail="FFmpeg not available")

    if result.returncode != 0:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise HTTPException(status_code=500, detail=result.stderr.decode())

    return audio_path


def require_api_key(x_api_key: str | None = Header(default=None)):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health():
    return {"status": "ok", "model": WHISPER_MODEL}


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
            content = await audio.read(UPLOAD_LIMIT_BYTES + 1)
            if len(content) > UPLOAD_LIMIT_BYTES:
                raise HTTPException(status_code=413, detail=f"File too large (max {UPLOAD_LIMIT_BYTES // 1024 // 1024} MB)")
            tmp.write(content)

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
