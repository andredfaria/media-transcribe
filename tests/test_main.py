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
