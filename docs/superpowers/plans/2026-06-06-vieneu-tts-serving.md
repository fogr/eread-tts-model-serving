# VieNeu-TTS Standalone Serving — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone FastAPI service that serves VieNeu-TTS narration (text → 24 kHz WAV) on CPU, NVIDIA CUDA, and AMD ROCm from one codebase, by wrapping the `vieneu` PyPI package.

**Architecture:** A thin HTTP layer over the `vieneu` package. `engine.py` is the only module that imports `vieneu`/torch (lazily). `audio.py` owns the stdlib WAV contract (PCM16/24 kHz/mono — byte-compatible with `eread-tts-svc`'s `StubTTSEngine`). Routes/schemas/config import no model deps, so the API is fully testable with a fake engine. Backend selection is by device string only; the vendor difference is which torch wheel the Docker image installs.

**Tech Stack:** Python ≥3.11, FastAPI, uvicorn, pydantic-settings, `vieneu` (wraps Qwen2 backbone + NeuCodec), numpy, stdlib `wave`, librosa (speed only), pytest.

---

## File Structure

```
eread-tts-model-serving/
  pyproject.toml          base(cpu) deps + [gpu] + [dev] extras
  .gitignore
  .env.example
  README.md
  app/
    __init__.py
    config.py             Settings (TTS_ prefix) + resolve_device() + compose_model_version()
    schemas.py            SynthesizeRequest, VoiceOut, ModelOut, HealthOut
    audio.py              encode_wav, duration_ms, wav_frames, time_stretch  (stdlib + numpy/librosa)
    engine.py             Engine protocol + VieNeuEngine (only module importing vieneu)
    deps.py               engine singleton + get_engine FastAPI dependency
    main.py               FastAPI app + routes
  docker/
    Dockerfile.cpu
    Dockerfile.cuda
    Dockerfile.rocm
  tests/
    conftest.py           FakeEngine + app fixture with DI override
    test_audio.py         pure-stdlib WAV/chunk/stretch
    test_config.py        device resolution + model_version
    test_api.py           routes via FakeEngine
    test_engine_integration.py   marked `integration`, auto-skips without weights
```

Contract recap (must match `eread-tts-svc/app/tts/stub.py`): WAV `nchannels=1`, `sampwidth=2`, `framerate=24000`; streaming frame size 8192 bytes.

---

## Task 0: Project scaffold

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `app/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "eread-tts-model-serving"
version = "0.1.0"
description = "Standalone VieNeu-TTS serving service (CPU/CUDA/ROCm) for the eread reader."
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.110",
    "uvicorn[standard]>=0.29",
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
    "python-multipart>=0.0.9",
    "numpy>=1.26",
    "vieneu>=1.1.4",
]

[project.optional-dependencies]
# GPU backends: torch/torchaudio installed from the cu128 or rocm6.4 index in the Dockerfile.
gpu = ["torch", "torchaudio", "neucodec>=0.0.4"]
# Pitch-preserving speed control (only imported when speed != 1.0).
speed = ["librosa>=0.10"]

[dependency-groups]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23", "httpx>=0.27", "librosa>=0.10"]

[tool.setuptools]
packages = ["app"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
filterwarnings = ["ignore::DeprecationWarning"]
markers = [
    "integration: loads the real VieNeu-TTS model; auto-skips when weights/torch unavailable",
]
```

- [ ] **Step 2: Create `.gitignore`**

```gitignore
__pycache__/
*.pyc
.venv/
.env
_models/
*.wav
.pytest_cache/
```

- [ ] **Step 3: Create `.env.example`**

```bash
# Device: auto | cpu | cuda  (cuda covers NVIDIA and AMD-ROCm; vendor = which torch wheel)
TTS_DEVICE=auto
# Default backbone (v2). Laptop/1050Ti: keep cpu device; it uses the GGUF below.
TTS_BACKBONE_REPO=pnnbao-ump/VieNeu-TTS-v2
TTS_GGUF_FILENAME=VieNeu-TTS-v2-Q4-K-M.gguf
TTS_DEFAULT_VOICE=
TTS_TEMPERATURE=0.3
TTS_TOP_K=1
TTS_WATERMARK=true
TTS_HOST=0.0.0.0
TTS_PORT=8800
# TTS_HF_TOKEN=
```

- [ ] **Step 4: Create empty `app/__init__.py`**

```python
```

- [ ] **Step 5: Commit**

```bash
cd /home/tramoc/workspaces/eread/eread-tts-model-serving
git add pyproject.toml .gitignore .env.example app/__init__.py
git commit -m "chore: project scaffold for VieNeu-TTS serving"
```

---

## Task 1: `audio.py` — WAV encode + duration

**Files:**
- Create: `app/audio.py`
- Test: `tests/test_audio.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_audio.py
import io
import wave
import numpy as np
from app.audio import encode_wav, duration_ms


def test_encode_wav_is_pcm16_mono_24k():
    samples = np.zeros(2400, dtype=np.float32)  # 0.1s of silence at 24kHz
    data = encode_wav(samples)
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert w.getnframes() == 2400


def test_encode_wav_clips_and_scales():
    samples = np.array([1.5, -1.5, 0.0], dtype=np.float32)  # out of range -> clip
    data = encode_wav(samples)
    with wave.open(io.BytesIO(data), "rb") as w:
        frames = w.readframes(3)
    pcm = np.frombuffer(frames, dtype="<i2")
    assert pcm[0] == 32767
    assert pcm[1] == -32767
    assert pcm[2] == 0


def test_duration_ms():
    data = encode_wav(np.zeros(24000, dtype=np.float32))  # 1.0s
    assert duration_ms(data) == 1000
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audio.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.audio'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/audio.py
"""Audio encoding for the VieNeu-TTS service.

The WAV contract (PCM16, 24 kHz, mono) is byte-compatible with eread-tts-svc's
StubTTSEngine output, so this service is a drop-in audio source for that control plane.
Pure stdlib + numpy — no model dependency, fully unit-testable.
"""
from __future__ import annotations

import io
import wave

import numpy as np

SAMPLE_RATE = 24_000
_FRAME_BYTES = 8192  # streaming frame size (matches StubTTSEngine)


def encode_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 PCM in [-1, 1] as a mono 16-bit WAV at ``sample_rate``."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def duration_ms(wav_bytes: bytes) -> int:
    """Duration of an encoded WAV in milliseconds."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        return round(w.getnframes() / w.getframerate() * 1000)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_audio.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add app/audio.py tests/test_audio.py
git commit -m "feat(audio): PCM16/24kHz WAV encode + duration"
```

---

## Task 2: `audio.py` — streaming frame chunker

**Files:**
- Modify: `app/audio.py`
- Test: `tests/test_audio.py`

- [ ] **Step 1: Write the failing test (append to `tests/test_audio.py`)**

```python
from app.audio import wav_frames


def test_wav_frames_concatenate_to_whole():
    data = encode_wav(np.zeros(24000, dtype=np.float32))
    frames = list(wav_frames(data))
    assert b"".join(frames) == data
    assert all(len(f) <= 8192 for f in frames)
    assert len(frames) > 1  # 48KB+ of audio splits into multiple frames
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audio.py::test_wav_frames_concatenate_to_whole -v`
Expected: FAIL with `ImportError: cannot import name 'wav_frames'`

- [ ] **Step 3: Add implementation to `app/audio.py`**

```python
from typing import Iterator


def wav_frames(wav_bytes: bytes) -> Iterator[bytes]:
    """Yield a complete WAV in <=8192-byte frames; concatenation == ``wav_bytes``.

    v1 streaming synthesizes the full clip then chunks it (valid WAV, parity with the
    stub's streaming lane). True token-level streaming is a future enhancement.
    """
    for i in range(0, len(wav_bytes), _FRAME_BYTES):
        yield wav_bytes[i : i + _FRAME_BYTES]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_audio.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add app/audio.py tests/test_audio.py
git commit -m "feat(audio): WAV streaming frame chunker"
```

---

## Task 3: `audio.py` — speed (time-stretch)

**Files:**
- Modify: `app/audio.py`
- Test: `tests/test_audio.py`

- [ ] **Step 1: Write the failing test (append)**

```python
from app.audio import time_stretch


def test_time_stretch_noop_at_1():
    samples = np.ones(1000, dtype=np.float32)
    out = time_stretch(samples, 1.0)
    assert out is samples  # exact no-op, no librosa import


def test_time_stretch_faster_is_shorter():
    samples = np.sin(np.linspace(0, 40 * np.pi, 24000)).astype(np.float32)
    out = time_stretch(samples, 2.0)  # 2x speed -> ~half length
    assert len(out) < len(samples) * 0.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audio.py::test_time_stretch_noop_at_1 -v`
Expected: FAIL with `ImportError: cannot import name 'time_stretch'`

- [ ] **Step 3: Add implementation to `app/audio.py`**

```python
def time_stretch(samples: np.ndarray, speed: float) -> np.ndarray:
    """Pitch-preserving time-stretch. ``speed`` > 1 is faster (shorter).

    No-op (returns the input unchanged) when ``speed == 1.0`` so the librosa import is
    only paid for when a non-default speed is requested. Approximate — VieNeu has no
    native speed control.
    """
    if speed == 1.0:
        return samples
    if speed <= 0:
        raise ValueError(f"speed must be > 0, got {speed}")
    import librosa  # lazy: heavy, only needed off the default path

    return librosa.effects.time_stretch(np.asarray(samples, dtype=np.float32), rate=speed)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_audio.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add app/audio.py tests/test_audio.py
git commit -m "feat(audio): pitch-preserving speed control"
```

---

## Task 4: `config.py` — settings + device + model_version

**Files:**
- Create: `app/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from app.config import Settings, resolve_device, compose_model_version


def test_settings_defaults():
    s = Settings()
    assert s.device == "auto"
    assert s.backbone_repo == "pnnbao-ump/VieNeu-TTS-v2"
    assert s.top_k == 1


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 3: Write implementation**

```python
# app/config.py
"""Runtime configuration via TTS_-prefixed env vars, plus device/version helpers.

device/model_version are pure functions (no model import) so they are unit-testable and
also drive engine wiring. ``model_version`` is consumed by eread-tts-svc's audio_key, so a
backbone/codec change there silently re-synthesizes (svc design D8).
"""
from __future__ import annotations

import re

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TTS_", env_file=".env", extra="ignore")

    # Device: "auto" | "cpu" | "cuda". "cuda" covers NVIDIA and AMD-ROCm.
    device: str = "auto"

    backbone_repo: str = "pnnbao-ump/VieNeu-TTS-v2"
    gguf_filename: str = "VieNeu-TTS-v2-Q4-K-M.gguf"  # used only on the cpu/gguf path

    # Empty -> the model's own default preset voice.
    default_voice: str = ""

    # Near-greedy decode for re-synthesis stability (output is not byte-critical: the
    # svc caches by input hash, not audio bytes).
    temperature: float = 0.3
    top_k: int = 1
    watermark: bool = True
    max_chars: int = 256

    hf_token: str = ""
    host: str = "0.0.0.0"
    port: int = 8800


def resolve_device(device: str) -> str:
    """Map ``device`` to "cpu" or "cuda"; "auto" probes torch for a usable GPU."""
    d = device.lower()
    if d == "cpu":
        return "cpu"
    if d == "cuda":
        return "cuda"
    # auto
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _quant_tag(gguf_filename: str) -> str:
    m = re.search(r"q\d+", gguf_filename.lower())
    return m.group(0) if m else "q"


def compose_model_version(backbone_repo: str, device: str, gguf_filename: str) -> str:
    """Stable identifier of the active model + runtime + codec (flows into svc audio_key)."""
    base = backbone_repo.split("/")[-1].lower()
    if device == "cpu":
        return f"{base}+gguf-{_quant_tag(gguf_filename)}+onnx"
    return f"{base}+torch+neucodec"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "feat(config): settings + device resolution + model_version"
```

---

## Task 5: `schemas.py` — request/response models

**Files:**
- Create: `app/schemas.py`
- Test: `tests/test_config.py` (append a schema smoke test)

- [ ] **Step 1: Write the failing test (append to `tests/test_config.py`)**

```python
from app.schemas import SynthesizeRequest


def test_synthesize_request_defaults():
    r = SynthesizeRequest(text="xin chào")
    assert r.voice_id is None
    assert r.speed == 1.0
    assert r.format == "wav"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_synthesize_request_defaults -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.schemas'`

- [ ] **Step 3: Write implementation**

```python
# app/schemas.py
"""Pydantic request/response models for the HTTP API. No model deps."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1)
    voice_id: str | None = None     # None -> service default voice
    speed: float = Field(default=1.0, gt=0)
    format: str = "wav"             # v1 supports "wav" only


class VoiceOut(BaseModel):
    id: str
    description: str


class ModelOut(BaseModel):
    model_version: str
    device: str
    backbone_repo: str


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py::test_synthesize_request_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/schemas.py tests/test_config.py
git commit -m "feat(schemas): API request/response models"
```

---

## Task 6: `engine.py` — Engine protocol + VieNeuEngine

The real engine cannot be unit-tested (needs weights/GPU); it is exercised by the
`integration` test in Task 9 and by a `FakeEngine` in the API tests. Here we define the
`Engine` protocol the routes depend on and the real implementation.

**Files:**
- Create: `app/engine.py`
- Test: covered by `tests/test_api.py` (Task 8) + `tests/test_engine_integration.py` (Task 9)

- [ ] **Step 1: Write implementation**

```python
# app/engine.py
"""VieNeuEngine — the ONLY module that imports `vieneu`/torch (lazily).

Wraps the `vieneu` package: builds the model once on first use, exposes a small surface
(synth/synth_stream/voices/model_version/ready) that the HTTP layer and tests depend on.
"""
from __future__ import annotations

import logging
from typing import Iterator, Protocol

from app.audio import encode_wav, time_stretch, wav_frames
from app.config import Settings, compose_model_version, resolve_device
from app.schemas import VoiceOut

logger = logging.getLogger("vieneu-serving.engine")


class Engine(Protocol):
    """Interface the routes depend on; FakeEngine and VieNeuEngine both satisfy it."""

    @property
    def model_version(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def backbone_repo(self) -> str: ...
    def ready(self) -> bool: ...
    def voices(self) -> list[VoiceOut]: ...
    def synth(self, text: str, voice_id: str | None, speed: float) -> bytes: ...
    def synth_stream(self, text: str, voice_id: str | None, speed: float) -> Iterator[bytes]: ...


class VieNeuEngine:
    """Real engine backed by the `vieneu` package."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._device = resolve_device(settings.device)
        self._tts = None  # lazy: built on first synth/voices call
        self._model_version = compose_model_version(
            settings.backbone_repo, self._device, settings.gguf_filename
        )

    # --- metadata -------------------------------------------------------------
    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def device(self) -> str:
        return self._device

    @property
    def backbone_repo(self) -> str:
        return self._settings.backbone_repo

    def ready(self) -> bool:
        return self._tts is not None

    # --- model loading --------------------------------------------------------
    def _ensure(self):
        if self._tts is not None:
            return self._tts
        from vieneu import Vieneu  # lazy heavy import

        s = self._settings
        if self._device == "cpu":
            # GGUF backbone via llama-cpp + ONNX-int8 codec (no torch needed).
            self._tts = Vieneu(
                mode="standard",
                backbone_repo=s.backbone_repo,
                backbone_device="cpu",
                gguf_filename=s.gguf_filename,
                codec_repo="neuphonic/neucodec-onnx-decoder-int8",
                codec_device="cpu",
                hf_token=s.hf_token or None,
            )
        else:
            # transformers (safetensors) backbone + torch NeuCodec on the GPU.
            # gguf_filename=None forces the non-GGUF path (see vieneu standard._load_backbone).
            self._tts = Vieneu(
                mode="standard",
                backbone_repo=s.backbone_repo,
                backbone_device="cuda",
                gguf_filename=None,
                codec_repo="neuphonic/neucodec",
                codec_device="cuda",
                hf_token=s.hf_token or None,
            )
        logger.info("VieNeu model loaded: %s on %s", self._model_version, self._device)
        return self._tts

    def warmup(self) -> None:
        """Eagerly load the model (called at startup)."""
        self._ensure()

    # --- inference ------------------------------------------------------------
    def _voice_arg(self, tts, voice_id: str | None):
        name = voice_id or (self._settings.default_voice or None)
        return tts.get_preset_voice(name)  # None -> model default voice

    def synth(self, text: str, voice_id: str | None, speed: float) -> bytes:
        tts = self._ensure()
        voice = self._voice_arg(tts, voice_id)
        audio = tts.infer(
            text=text,
            voice=voice,
            temperature=self._settings.temperature,
            top_k=self._settings.top_k,
            apply_watermark=self._settings.watermark,
        )
        audio = time_stretch(audio, speed)
        return encode_wav(audio)

    def synth_stream(self, text: str, voice_id: str | None, speed: float) -> Iterator[bytes]:
        # v1: synthesize fully, then chunk (valid WAV). See audio.wav_frames.
        return wav_frames(self.synth(text, voice_id, speed))

    def voices(self) -> list[VoiceOut]:
        tts = self._ensure()
        return [VoiceOut(id=vid, description=desc) for desc, vid in tts.list_preset_voices()]
```

- [ ] **Step 2: Verify it imports without model deps**

Run: `python -c "import app.engine; print('ok')"`
Expected: prints `ok` (no `vieneu`/torch imported at module load)

- [ ] **Step 3: Commit**

```bash
git add app/engine.py
git commit -m "feat(engine): Engine protocol + VieNeuEngine (lazy vieneu wrapper)"
```

---

## Task 7: `deps.py` — engine singleton + dependency

**Files:**
- Create: `app/deps.py`

- [ ] **Step 1: Write implementation**

```python
# app/deps.py
"""Process-wide engine singleton + FastAPI dependency (overridable in tests)."""
from __future__ import annotations

from functools import lru_cache

from app.config import Settings
from app.engine import Engine, VieNeuEngine


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def _engine_singleton() -> VieNeuEngine:
    return VieNeuEngine(get_settings())


def get_engine() -> Engine:
    """FastAPI dependency. Tests override this via app.dependency_overrides."""
    return _engine_singleton()
```

- [ ] **Step 2: Verify import**

Run: `python -c "import app.deps; print('ok')"`
Expected: prints `ok`

- [ ] **Step 3: Commit**

```bash
git add app/deps.py
git commit -m "feat(deps): engine singleton + get_engine dependency"
```

---

## Task 8: `main.py` — FastAPI routes + API tests

**Files:**
- Create: `app/main.py`, `tests/conftest.py`
- Test: `tests/test_api.py`

- [ ] **Step 1: Write the FakeEngine + fixtures in `tests/conftest.py`**

```python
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
            raise KeyError(voice_id)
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
```

- [ ] **Step 2: Write the failing API tests**

```python
# tests/test_api.py
import io
import wave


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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`

- [ ] **Step 4: Write `app/main.py`**

```python
# app/main.py
"""FastAPI app exposing VieNeu-TTS synthesis. Routes depend on the Engine protocol."""
from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse

from app.deps import get_engine
from app.engine import Engine
from app.schemas import HealthOut, ModelOut, SynthesizeRequest, VoiceOut

logger = logging.getLogger("vieneu-serving")

app = FastAPI(title="eread-tts-model-serving", version="0.1.0")


@app.get("/healthz", response_model=HealthOut)
def healthz(engine: Engine = Depends(get_engine)) -> HealthOut:
    return HealthOut(status="ok", model_loaded=engine.ready())


@app.get("/v1/model", response_model=ModelOut)
def model(engine: Engine = Depends(get_engine)) -> ModelOut:
    return ModelOut(
        model_version=engine.model_version,
        device=engine.device,
        backbone_repo=engine.backbone_repo,
    )


@app.get("/v1/voices", response_model=list[VoiceOut])
def voices(engine: Engine = Depends(get_engine)) -> list[VoiceOut]:
    return engine.voices()


def _validate_format(fmt: str) -> None:
    if fmt != "wav":
        raise HTTPException(status_code=400, detail=f"unsupported format {fmt!r}; v1 supports 'wav'")


@app.post("/v1/synthesize")
def synthesize(req: SynthesizeRequest, engine: Engine = Depends(get_engine)) -> Response:
    _validate_format(req.format)
    try:
        data = engine.synth(req.text, req.voice_id, req.speed)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"unknown voice or bad input: {exc}")
    except RuntimeError as exc:
        logger.exception("synthesis failed")
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}")
    return Response(content=data, media_type="audio/wav")


@app.post("/v1/synthesize/stream")
def synthesize_stream(req: SynthesizeRequest, engine: Engine = Depends(get_engine)) -> StreamingResponse:
    _validate_format(req.format)
    try:
        frames = engine.synth_stream(req.text, req.voice_id, req.speed)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"unknown voice or bad input: {exc}")
    except RuntimeError as exc:
        logger.exception("synthesis failed")
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}")
    return StreamingResponse(frames, media_type="audio/wav")


@app.on_event("startup")
def _warmup() -> None:
    """Best-effort eager model load so the first request isn't slow. Never crashes boot.

    Does not run under the API tests: the test fixture builds ``TestClient(app)`` without
    a ``with`` block, so FastAPI's startup events don't fire — the model is never loaded.
    """
    try:
        engine = get_engine()
        warmup = getattr(engine, "warmup", None)
        if callable(warmup):
            warmup()
    except Exception:  # noqa: BLE001 — degrade to lazy load on first request
        logger.exception("startup warmup failed; model will load on first request")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: PASS (9 tests)

Note: the `test_synthesize_unknown_voice_400` relies on `FakeEngine.synth` raising
`KeyError` for unknown voices; the real `VieNeuEngine` raises `ValueError` from
`get_preset_voice` — both are mapped to 400.

- [ ] **Step 6: Run the full suite**

Run: `pytest -v`
Expected: PASS (all non-integration tests; integration auto-skipped)

- [ ] **Step 7: Commit**

```bash
git add app/main.py tests/conftest.py tests/test_api.py
git commit -m "feat(api): synthesize/voices/model/health routes + FakeEngine tests"
```

---

## Task 9: Integration test (marked, auto-skip)

**Files:**
- Create: `tests/test_engine_integration.py`

- [ ] **Step 1: Write the integration test**

```python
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
```

- [ ] **Step 2: Verify it skips cleanly by default**

Run: `pytest tests/test_engine_integration.py -v`
Expected: 1 skipped

- [ ] **Step 3: Commit**

```bash
git add tests/test_engine_integration.py
git commit -m "test: real-model CPU integration test (auto-skips)"
```

---

## Task 10: Dockerfiles + README + run entrypoint

**Files:**
- Create: `docker/Dockerfile.cpu`, `docker/Dockerfile.cuda`, `docker/Dockerfile.rocm`, `README.md`

- [ ] **Step 1: `docker/Dockerfile.cpu`**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
RUN pip install --no-cache-dir .
COPY app ./app
ENV TTS_DEVICE=cpu TTS_HOST=0.0.0.0 TTS_PORT=8800
EXPOSE 8800
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800"]
```

- [ ] **Step 2: `docker/Dockerfile.cuda`**

```dockerfile
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip build-essential libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
# torch/torchaudio from the CUDA 12.8 index, then the package + gpu extra.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir ".[gpu,speed]"
COPY app ./app
ENV TTS_DEVICE=cuda TTS_HOST=0.0.0.0 TTS_PORT=8800
EXPOSE 8800
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800"]
```

- [ ] **Step 3: `docker/Dockerfile.rocm` (RX 9070 XT / RDNA4)**

```dockerfile
FROM rocm/dev-ubuntu-22.04:6.4-complete
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip build-essential libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
# torch/torchaudio from the ROCm 6.4 index, then the package + gpu extra.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.4 \
    && pip install --no-cache-dir ".[gpu,speed]"
COPY app ./app
# RX 9070 XT is gfx1201 (RDNA4). On ROCm builds that don't yet enumerate it, uncomment:
# ENV HSA_OVERRIDE_GFX_VERSION=12.0.0
ENV TTS_DEVICE=cuda TTS_HOST=0.0.0.0 TTS_PORT=8800
EXPOSE 8800
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800"]
```

- [ ] **Step 4: `README.md`**

````markdown
# eread-tts-model-serving

Standalone HTTP service serving **VieNeu-TTS** (Vietnamese, NeuTTS Air architecture) for
`eread-tts-svc`. One codebase, three backends: **CPU**, **NVIDIA CUDA**, **AMD ROCm**.
Wraps the [`vieneu`](https://pypi.org/project/vieneu/) package; ships 6 preset voices.

## Run (local, CPU)

```bash
pip install ".[speed]"          # base = CPU (GGUF + ONNX codec, no torch)
TTS_DEVICE=cpu uvicorn app.main:app --port 8800
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/v1/synthesize` | `{text, voice_id?, speed?, format?}` | `audio/wav` |
| POST | `/v1/synthesize/stream` | same | streamed `audio/wav` |
| GET | `/v1/voices` | — | `[{id, description}]` |
| GET | `/v1/model` | — | `{model_version, device, backbone_repo}` |
| GET | `/healthz` | — | `{status, model_loaded}` |

```bash
curl -s -X POST localhost:8800/v1/synthesize \
  -H 'content-type: application/json' \
  -d '{"text":"Xin chào","voice_id":"vn-female"}' -o out.wav
```

## Backends

| Backend | Build | Notes |
|---|---|---|
| CPU | `docker build -f docker/Dockerfile.cpu -t tts-cpu .` | GGUF-Q4 + ONNX codec. Best for dev/laptops. |
| NVIDIA | `docker build -f docker/Dockerfile.cuda -t tts-cuda .` | torch cu128, safetensors backbone. `--gpus all`. |
| AMD ROCm | `docker build -f docker/Dockerfile.rocm -t tts-rocm .` | torch rocm6.4. RX 9070 XT = RDNA4/gfx1201, needs ROCm ≥6.4. |

### Hardware profiles

| Machine | `TTS_DEVICE` | Model |
|---|---|---|
| 1050Ti laptop | `cpu` | 0.3B-Q4 GGUF (Pascal FP16 weak; CPU is faster) |
| RX 9070 XT | `cuda` | VieNeu-TTS-v2 |
| NVIDIA server | `cuda` | VieNeu-TTS-v2 |

`TTS_DEVICE=auto` picks CUDA if torch sees a GPU, else CPU. All settings are `TTS_`-prefixed
env vars (see `.env.example`).

## Config (env, `TTS_` prefix)

`DEVICE`, `BACKBONE_REPO`, `GGUF_FILENAME`, `DEFAULT_VOICE`, `TEMPERATURE`, `TOP_K`,
`WATERMARK`, `MAX_CHARS`, `HF_TOKEN`, `HOST`, `PORT`.

## Integration with eread-tts-svc

`model_version` (e.g. `vieneu-tts-v2+gguf-q4+onnx`) is returned by `/v1/model` and folds
into the svc's content-addressed `audio_key`, so swapping models there re-synthesizes
cleanly. A `RemoteTTSEngine` in that repo POSTs to `/v1/synthesize` (future work).

## Tests

```bash
pytest                              # unit + API (no weights, fast)
TTS_RUN_INTEGRATION=1 pytest -m integration   # loads real model on CPU (slow, downloads)
```
````

- [ ] **Step 5: Verify Dockerfile.cpu builds the image (optional, slow)**

Run: `docker build -f docker/Dockerfile.cpu -t tts-cpu .`
Expected: build succeeds (skip if Docker/network unavailable; note in execution log).

- [ ] **Step 6: Commit**

```bash
git add docker README.md
git commit -m "docs: Dockerfiles (cpu/cuda/rocm) + README"
```

---

## Final verification

- [ ] **Run the full unit/API suite**

Run: `pytest -v`
Expected: all pass, integration test(s) skipped.

- [ ] **Confirm clean module imports (no accidental heavy import)**

Run: `python -c "import app.main; print('ok')"`
Expected: `ok` with no torch/vieneu import error (proves API layer is dep-light).
````
