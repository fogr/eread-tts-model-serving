# app/engine.py
"""VieNeuEngine — the ONLY module that imports `vieneu`/torch (lazily).

Wraps the `vieneu` package: builds the model once on first use, exposes a small surface
(synth/synth_stream/voices/model_version/ready) that the HTTP layer and tests depend on.
"""
from __future__ import annotations

import logging
from typing import Iterator, Protocol

from app.audio import encode, time_stretch, wav_frames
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
    def synth(self, text: str, voice_id: str | None, speed: float, fmt: str = "wav") -> bytes: ...
    def synth_stream(
        self, text: str, voice_id: str | None, speed: float, fmt: str = "wav"
    ) -> Iterator[bytes]: ...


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
            import torch  # already a dep on this path

            if not torch.cuda.is_available():
                logger.warning(
                    "TTS_DEVICE=%s but torch sees no GPU (device_count=0) — inference will "
                    "run on CPU and be slow. On RX 9070 XT (gfx1201/RDNA4) set "
                    "HSA_OVERRIDE_GFX_VERSION=12.0.0 (use `make run-rocm`).",
                    self._device,
                )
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

    def synth(self, text: str, voice_id: str | None, speed: float, fmt: str = "opus") -> bytes:
        tts = self._ensure()
        voice = self._voice_arg(tts, voice_id)
        audio = tts.infer(
            text=text,
            voice=voice,
            temperature=self._settings.temperature,
            top_k=self._settings.top_k,
            apply_watermark=self._settings.watermark,
            max_chars=self._settings.max_chars,
        )
        audio = time_stretch(audio, speed)
        return encode(audio, fmt, opus_bitrate_kbps=self._settings.opus_bitrate_kbps)

    def synth_stream(
        self, text: str, voice_id: str | None, speed: float, fmt: str = "wav"
    ) -> Iterator[bytes]:
        # v1: synthesize fully, then chunk (valid WAV/Ogg). See audio.wav_frames.
        return wav_frames(self.synth(text, voice_id, speed, fmt))

    def voices(self) -> list[VoiceOut]:
        tts = self._ensure()
        return [VoiceOut(id=vid, description=desc) for desc, vid in tts.list_preset_voices()]
