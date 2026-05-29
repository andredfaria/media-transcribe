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
