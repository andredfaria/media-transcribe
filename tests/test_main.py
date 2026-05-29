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

    convert_fail = MagicMock(returncode=1, stderr=b"invalid codec error")

    with patch("main.subprocess.run", return_value=convert_fail):
        with pytest.raises(HTTPException) as exc_info:
            main.extract_audio("/fake/video.mp4")

    assert exc_info.value.status_code == 500
    assert "invalid codec error" in exc_info.value.detail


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


def test_transcribe_file_too_large_returns_413(client, api_key):
    import main
    big_content = b"x" * (main.UPLOAD_LIMIT_BYTES + 1)
    response = client.post(
        "/transcribe",
        files={"audio": ("test.mp3", big_content, "audio/mpeg")},
        headers={"X-API-Key": api_key},
    )
    assert response.status_code == 413
