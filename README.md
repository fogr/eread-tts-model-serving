# eread-tts-model-serving

Standalone HTTP service serving **VieNeu-TTS** (Vietnamese, NeuTTS Air architecture) for
`eread-tts-svc`. One codebase, three backends: **CPU**, **NVIDIA CUDA**, **AMD ROCm**.
Wraps the [`vieneu`](https://pypi.org/project/vieneu/) package; ships 6 preset voices.

## Run (local, CPU)

Needs [`uv`](https://docs.astral.sh/uv/). Python 3.11 is pinned via `.python-version`.

```bash
cp .env.example .env            # tweak TTS_* vars as needed (optional)
uv sync --extra cpu             # CPU: GGUF + ONNX codec, no torch
TTS_DEVICE=cpu uv run uvicorn app.main:app --port 8800
```

GPU is one extra away — torch/torchaudio resolve from the matching PyTorch index
automatically (see `[tool.uv.sources]`), no `--index-url` juggling:

```bash
uv sync --extra rocm            # AMD ROCm 6.4 (RX 9070 XT, gfx1201)
uv sync --extra cu128           # NVIDIA CUDA 12.8
TTS_DEVICE=cuda uv run uvicorn app.main:app --port 8800   # 'cuda' covers ROCm too
```

Service listens on `http://localhost:8800`. First request downloads the model weights
(cached afterwards). Check it is up:

```bash
curl -s localhost:8800/healthz        # {"status":"ok","model_loaded":...}
```

### Makefile shortcuts

```bash
make env        # cp .env.example -> .env
make install    # uv sync (EXTRA=cpu default; EXTRA=cu128|rocm for GPU)
make run        # start service on :8800 (PORT=… to override)
make dev        # start with --reload
make test       # uv run pytest
make docker-cpu # build the CPU image
make help       # list all targets
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/v1/synthesize` | `{text, voice_id?, speed?, format?}` | `audio/wav` or `audio/ogg` |
| POST | `/v1/synthesize/stream` | same | streamed `audio/wav` or `audio/ogg` |
| GET | `/v1/voices` | — | `[{id, description}]` |
| GET | `/v1/model` | — | `{model_version, device, backbone_repo}` |
| GET | `/healthz` | — | `{status, model_loaded}` |

`format` is `"wav"` (PCM16, default) or `"opus"` (Ogg Opus, ~10x smaller — set
`TTS_OPUS_BITRATE_KBPS`, default 24, to tune size/quality). Opus output needs the
`ffmpeg` binary on PATH (bundled in the Docker images).

```bash
curl -s -X POST localhost:8800/v1/synthesize \
  -H 'content-type: application/json' \
  -d '{"text":"Xin chào","voice_id":"vn-female"}' -o out.wav

curl -s -X POST localhost:8800/v1/synthesize \
  -H 'content-type: application/json' \
  -d '{"text":"Xin chào","format":"opus"}' -o out.opus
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
uv run pytest                              # unit + API (no weights, fast)
TTS_RUN_INTEGRATION=1 uv run pytest -m integration   # loads real model on CPU (slow, downloads)
```
