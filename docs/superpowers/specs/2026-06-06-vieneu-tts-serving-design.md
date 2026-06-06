# eread-tts-model-serving — design

**Date:** 2026-06-06
**Status:** approved-pending-review

## Purpose

A standalone HTTP service that serves real Vietnamese text-to-speech using
**VieNeu-TTS** (NeuTTS Air architecture). It exists so `eread-tts-svc` — which today
ships only the deterministic `StubTTSEngine` — can offload real narration to a separate
process that owns the heavy model + GPU dependencies. The control-plane service stays
light; this service stays focused on one job: text in, 24 kHz WAV out.

The service must run on three backends from a single codebase:

- **CPU** (no GPU) — dev laptops, cheap hosts
- **NVIDIA CUDA** — servers, also weak Pascal cards
- **AMD ROCm** — specifically the RX 9070 XT (RDNA4, `gfx1201`)

## Non-goals

- Not the EPUB/cache/manifest control plane — that is `eread-tts-svc`.
- Not user-facing voice cloning UI. Cloning capability exists in the model but v1 only
  exposes the bundled **preset voices**.
- No auth in v1 (service runs on a private network behind `eread-tts-svc`). A shared
  bearer token is a documented future toggle.

## Key decision: wrap the `vieneu` package, do not reimplement

The upstream `vieneu` PyPI package already wraps the full pipeline
(Qwen2 backbone → NeuCodec → 24 kHz waveform), ships **6 preset Vietnamese voices**
via a bundled `voices.json`, and supports both GGUF (llama-cpp, CPU) and safetensors
(transformers, GPU) backbones plus streaming. We depend on it rather than re-deriving
the prompt format, codec wiring, and voice assets.

Relevant upstream surface (mode `"standard"`):

```python
from vieneu import Vieneu
tts = Vieneu(mode="standard",
             backbone_repo="pnnbao-ump/VieNeu-TTS-v2",
             backbone_device="cpu" | "cuda",
             codec_repo=...,            # neucodec-onnx-decoder-int8 (cpu) | neuphonic/neucodec (torch)
             codec_device="cpu" | "cuda",
             gguf_filename="VieNeu-TTS-v2-Q4-K-M.gguf")   # only used on cpu/gguf path
audio = tts.infer(text, voice=tts.get_preset_voice(name),
                  temperature=..., top_k=..., apply_watermark=...)  # -> np.ndarray float32, 24 kHz, mono
for chunk in tts.infer_stream(text, voice=...): ...                 # -> Generator[np.ndarray]
tts.list_preset_voices()  # -> [(description, id), ...]
```

## Tri-backend strategy

The vendor difference is **the installed torch wheel, not the code**. ROCm's PyTorch
exposes AMD GPUs under the `"cuda"` device string (HIP), so `backbone_device="cuda"`
drives both NVIDIA and AMD. Selection:

| `TTS_DEVICE` | torch wheel installed | backbone path | codec | install extra |
|---|---|---|---|---|
| `cpu`  | none required | GGUF via llama-cpp-python | NeuCodec-ONNX-int8 | base (`vieneu`) |
| `cuda` (NVIDIA) | cu128 | safetensors via transformers | NeuCodec torch | `vieneu[gpu]` |
| `cuda` (AMD ROCm) | rocm6.4 | safetensors via transformers | NeuCodec torch | `vieneu[gpu]` |
| `auto` | — | CUDA if `torch.cuda.is_available()` else CPU-GGUF | follows device | — |

RX 9070 XT specifics (handled in the ROCm Dockerfile/env, **zero code change**):
RDNA4 = `gfx1201`, requires ROCm ≥ 6.4; if the runtime lags, set
`HSA_OVERRIDE_GFX_VERSION=12.0.0`. The image installs torch from the ROCm index.

### Per-hardware profiles (documented in README)

| Machine | `TTS_DEVICE` | Model | Rationale |
|---|---|---|---|
| 1050Ti laptop (dev) | `cpu` | 0.3B-Q4 GGUF | Pascal FP16 is half-rate; 4 GB tight. Q4 on CPU is faster and lighter. |
| RX 9070 XT (ROCm) | `cuda` | VieNeu-TTS-v2 | RDNA4 fast, full quality. |
| NVIDIA server | `cuda` | VieNeu-TTS-v2 | Full quality. |

Service default: model `pnnbao-ump/VieNeu-TTS-v2`, device `auto` — same image everywhere.

## Architecture

Standalone FastAPI app in `app/`, mirroring `eread-tts-svc` conventions
(pydantic-settings with `TTS_` env prefix, lazy heavy imports, dependency-injected
singletons). Units, each with one job and a clear interface:

```
app/
  config.py    Settings (TTS_ prefix): device, backbone_repo, gguf_filename, codec_repo,
               default_voice, watermark, temperature, top_k, max_chars, hf_token, host, port
  engine.py    VieNeuEngine — the ONLY module that imports `vieneu`. Lazy-loads the model
               on first use; exposes synth(text, voice_id, speed) -> wav bytes,
               synth_stream(...), voices() -> [VoiceOut], model_version -> str, ready() -> bool
  audio.py     pure-stdlib: float32 ndarray -> PCM16/24 kHz/mono WAV (wave module);
               WAV frame chunker for streaming; speed via pitch-preserving time-stretch
  schemas.py   SynthesizeRequest, VoiceOut, ModelOut, HealthOut (pydantic)
  deps.py      build_engine(settings) singleton + FastAPI dependency
  main.py      FastAPI app + routes
```

### Module boundaries

- **`audio.py`** depends on nothing heavy (stdlib `wave`, `struct`; `librosa` only when
  `speed != 1.0`). Fully unit-testable without a model. This is where the WAV contract
  with `eread-tts-svc` lives (PCM16, 24 kHz, mono — byte-compatible with `StubTTSEngine`
  output).
- **`engine.py`** is the only place `vieneu`/torch/llama-cpp are imported, all lazily.
  Everything else (routes, schemas, audio) imports cleanly with no model deps, so the
  API layer is testable with a fake engine.
- **`deps.py`** holds the process-wide engine singleton (model is expensive to load once,
  reused across requests). Injected into routes via FastAPI `Depends`, overridable in tests.

## HTTP API

All under `/v1`. Wire contract matches the future `RemoteTTSEngine` in `eread-tts-svc`.

| Method | Path | Body / params | Returns |
|---|---|---|---|
| POST | `/v1/synthesize` | `{text, voice_id?, speed=1.0, format="wav"}` | `audio/wav` bytes |
| POST | `/v1/synthesize/stream` | same | streamed `audio/wav` (best-effort, see below) |
| GET | `/v1/voices` | — | `[{id, description, gender, accent}]` |
| GET | `/v1/model` | — | `{model_version, device, backbone_repo}` |
| GET | `/healthz` | — | `{status, model_loaded}` |

- `voice_id` omitted → service `default_voice`. Unknown id → 400 with the available list.
- `format` other than `wav` → 400 in v1 (matches stub; mp3/opus is a future codec add).
- `model_version` (e.g. `vieneu-v2-q4-onnx`, composed from backbone + quant + codec) is
  returned by `/v1/model` and is what `eread-tts-svc` folds into its `audio_key`, so a
  model change there silently re-synthesizes (svc design §3 / decision D8).

### Streaming (best-effort, v1)

`infer_stream` yields float32 frames. The stream endpoint writes a WAV header with an
unknown/`0xFFFFFFFF` data size followed by PCM16 frames — playable by tolerant clients
for low-latency listen. The **non-streaming** endpoint always returns a correct,
finite-length WAV. True low-latency parity with the svc's tee-cache is out of v1 scope.

### Speed control

VieNeu has no native speed parameter. `speed != 1.0` applies pitch-preserving
time-stretch (`librosa.effects.time_stretch`) in `audio.py` after synthesis;
`speed == 1.0` is a no-op (no librosa import). Documented as approximate.

### Determinism

The model samples (`temperature`, `top_k`), and watermarking adds variation, so output
is **not** byte-identical across calls. This is acceptable: `eread-tts-svc` content-
addresses by **input hash** (norm_text, voice, speed, model_version, format), not by
audio bytes, and its object store is write-once — so audio is produced once per key and
never recomputed. We therefore use the **model-recommended sampling** (`temperature=1.0`,
`top_k=50`); near-greedy decode (low temp / `top_k=1`) is NOT safe — the TTS LM then fails
to emit its stop token and rambles to the context limit (~34 s regardless of input).
`apply_watermark` is configurable (default on, respecting upstream).

## Dependencies & packaging

`pyproject.toml`:

- **base** (CPU): `vieneu` (pulls onnxruntime + llama-cpp-python cpu), `fastapi`,
  `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `python-multipart`, `soundfile`.
- **`[gpu]` extra**: `torch`, `torchaudio`, `neucodec` (installed from the cu128 or
  rocm6.4 index depending on Dockerfile).
- **`[speed]` extra** (or in base): `librosa` — only needed when speed control is used.
- **dev**: `pytest`, `pytest-asyncio`, `httpx`.

`docker/`:

- `Dockerfile.cpu` — base install, `TTS_DEVICE=cpu`.
- `Dockerfile.cuda` — CUDA base image, torch cu128, `vieneu[gpu]`.
- `Dockerfile.rocm` — ROCm 6.4 base image, torch rocm6.4, `vieneu[gpu]`,
  `gfx1201` env notes for RX 9070 XT.

## Error handling

- Model not yet loaded / load failure → `/healthz` reports `model_loaded: false`;
  synthesize returns 503 until ready (lazy load triggers on first request or a warmup
  hook at startup).
- Empty `text` → 400.
- Unknown `voice_id` / unsupported `format` → 400 with detail.
- Synthesis exception → 500 with a safe message; full traceback logged server-side.

## Testing

No model weights or GPU in CI, mirroring `eread-tts-svc`'s `integration`-marker pattern:

- **`tests/test_audio.py`** — pure stdlib: ndarray → WAV is valid PCM16/24 kHz/mono,
  round-trips duration, frame chunker concatenates to the whole, time-stretch changes
  length predictably.
- **`tests/test_api.py`** — FastAPI `TestClient` with a `FakeEngine` injected via
  dependency override (returns a canned WAV). Exercises all routes, 400/503 paths,
  voice listing, model metadata. No `vieneu` import.
- **`tests/test_engine_integration.py`** — marked `integration`, auto-skips unless a
  real model is reachable (env flag / weights present). Loads the actual model on CPU
  and synthesizes one short clip.

## Integration with eread-tts-svc (out of scope for this repo, documented)

`eread-tts-svc` will later add a `RemoteTTSEngine(TTSEngine)` that POSTs to
`/v1/synthesize` and reads `model_version` from `/v1/model`, selected via its own
`TTS_ENGINE=remote` config. No changes to that repo are made here.
