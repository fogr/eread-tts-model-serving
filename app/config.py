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

    # Model-recommended sampling. Do NOT lower to near-greedy (temp~0 / top_k=1): this TTS
    # LM then fails to emit its stop token and rambles to the context limit (~34 s of audio
    # regardless of input). Determinism is not needed anyway — the svc caches by input hash,
    # not audio bytes.
    temperature: float = 1.0
    top_k: int = 50
    watermark: bool = True
    max_chars: int = 256

    # Target Opus bitrate (kbps) for format="opus". libopus VBR averages this; 24 kbps keeps
    # 24 kHz mono speech ~10x smaller than WAV. Encoded by ffmpeg/libopus (real bps target).
    opus_bitrate_kbps: int = 24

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
