# tests/test_api.py
import io
import shutil
import wave

import pytest


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_metadata(client):
    r = client.get("/v1/model")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "fake-v1+test"
    assert body["device"] == "cpu"


def test_voices(client):
    r = client.get("/v1/voices")
    assert r.status_code == 200
    assert r.json() == [{"id": "vn-female", "description": "Hương (Female, North)"}]


def test_synthesize_returns_wav(client):
    r = client.post("/v1/synthesize", json={"text": "xin chào"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content), "rb") as w:
        assert w.getframerate() == 24000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_synthesize_opus_returns_ogg(client):
    r = client.post("/v1/synthesize", json={"text": "xin chào", "format": "opus"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/ogg"
    assert r.content[:4] == b"OggS"  # Ogg container magic


def test_synthesize_empty_text_400(client):
    r = client.post("/v1/synthesize", json={"text": ""})
    assert r.status_code == 422  # pydantic min_length


def test_synthesize_unknown_voice_400(client):
    r = client.post("/v1/synthesize", json={"text": "hi", "voice_id": "nope"})
    assert r.status_code == 400


def test_synthesize_bad_format_400(client):
    r = client.post("/v1/synthesize", json={"text": "hi", "format": "mp3"})
    assert r.status_code == 400


def test_stream_concatenates_to_wav(client):
    with client.stream("POST", "/v1/synthesize/stream", json={"text": "hi"}) as r:
        assert r.status_code == 200
        body = b"".join(r.iter_bytes())
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.getframerate() == 24000


def test_synthesize_503_when_not_loaded(client, fake_engine):
    fake_engine._loaded = False  # ready() False but synth still callable -> 503 path
    # simulate load failure by making synth raise RuntimeError
    def boom(*a, **k):
        raise RuntimeError("model not loaded")
    fake_engine.synth = boom
    r = client.post("/v1/synthesize", json={"text": "hi"})
    assert r.status_code == 503
