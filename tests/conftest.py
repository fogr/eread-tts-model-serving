# tests/conftest.py
from typing import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import encode_wav, wav_frames
from app.schemas import VoiceOut


class FakeEngine:
    """Engine stand-in for API tests — no vieneu/torch, returns a canned WAV."""

    def __init__(self, loaded: bool = True):
        self._loaded = loaded
        self.calls: list[tuple] = []

    model_version = "fake-v1+test"
    device = "cpu"
    backbone_repo = "fake/repo"

    def ready(self) -> bool:
        return self._loaded

    def voices(self) -> list[VoiceOut]:
        return [VoiceOut(id="vn-female", description="Hương (Female, North)")]

    def synth(self, text: str, voice_id, speed: float) -> bytes:
        if voice_id is not None and voice_id != "vn-female":
            raise ValueError(voice_id)
        self.calls.append((text, voice_id, speed))
        return encode_wav(np.zeros(2400, dtype=np.float32))

    def synth_stream(self, text: str, voice_id, speed: float) -> Iterator[bytes]:
        return wav_frames(self.synth(text, voice_id, speed))


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(fake_engine) -> TestClient:
    from app.main import app
    from app.deps import get_engine

    app.dependency_overrides[get_engine] = lambda: fake_engine
    yield TestClient(app)
    app.dependency_overrides.clear()
