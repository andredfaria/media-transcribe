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
