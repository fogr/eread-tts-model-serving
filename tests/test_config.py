# tests/test_config.py
from app.config import Settings, resolve_device, compose_model_version


def test_settings_defaults():
    s = Settings()
    assert s.device == "auto"
    assert s.backbone_repo == "pnnbao-ump/VieNeu-TTS-v2"
    assert s.top_k == 50


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_explicit_cuda():
    assert resolve_device("cuda") == "cuda"


def test_compose_model_version_cpu_gguf():
    mv = compose_model_version("pnnbao-ump/VieNeu-TTS-v2", "cpu", "VieNeu-TTS-v2-Q4-K-M.gguf")
    assert mv == "vieneu-tts-v2+gguf-q4+onnx"


def test_compose_model_version_cuda_torch():
    mv = compose_model_version("pnnbao-ump/VieNeu-TTS-v2", "cuda", "ignored.gguf")
    assert mv == "vieneu-tts-v2+torch+neucodec"


from app.schemas import SynthesizeRequest


def test_synthesize_request_defaults():
    r = SynthesizeRequest(text="xin chào")
    assert r.voice_id is None
    assert r.speed == 1.0
    assert r.format == "wav"
