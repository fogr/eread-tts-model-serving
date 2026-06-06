# tests/test_engine_integration.py
"""Loads the REAL VieNeu model on CPU. Marked `integration`; auto-skips unless
TTS_RUN_INTEGRATION=1 and the `vieneu` package imports. Slow (downloads weights once)."""
import io
import os
import wave

import pytest

pytestmark = pytest.mark.integration

_RUN = os.getenv("TTS_RUN_INTEGRATION") == "1"


@pytest.mark.skipif(not _RUN, reason="set TTS_RUN_INTEGRATION=1 to run (downloads weights)")
def test_real_cpu_synthesis_produces_valid_wav():
    pytest.importorskip("vieneu")
    from app.config import Settings
    from app.engine import VieNeuEngine

    engine = VieNeuEngine(Settings(device="cpu"))
    data = engine.synth("Xin chào, đây là bài kiểm tra.", voice_id=None, speed=1.0)

    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getnframes() > 0
    assert engine.ready() is True
    assert engine.model_version.startswith("vieneu-tts-v2+gguf")
