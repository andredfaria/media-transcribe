import os

os.environ["API_KEY"] = "test-key"
os.environ.setdefault("WHISPER_MODEL", "base")
os.environ.setdefault("WHISPER_DEVICE", "cpu")
os.environ.setdefault("WHISPER_COMPUTE_TYPE", "int8")

from unittest.mock import MagicMock, patch

_mock_whisper_instance = MagicMock()
_whisper_patch = patch("main.WhisperModel", return_value=_mock_whisper_instance)
_whisper_patch.start()

import pytest
import main  # noqa: E402 — must import after patch is started


@pytest.fixture(autouse=True)
def reset_model():
    _mock_whisper_instance.reset_mock()
    _mock_whisper_instance.transcribe.side_effect = None
    _mock_whisper_instance.transcribe.return_value = ([], MagicMock())
    yield
    _mock_whisper_instance.reset_mock()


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
