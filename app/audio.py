# app/audio.py
"""Audio encoding for the VieNeu-TTS service.

The WAV contract (PCM16, 24 kHz, mono) is byte-compatible with eread-tts-svc's
StubTTSEngine output, so this service is a drop-in audio source for that control plane.
Pure stdlib + numpy — no model dependency, fully unit-testable.
"""
from __future__ import annotations

import io
import wave
from typing import Iterator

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


def wav_frames(wav_bytes: bytes) -> Iterator[bytes]:
    """Yield a complete WAV in <=8192-byte frames; concatenation == ``wav_bytes``.

    v1 streaming synthesizes the full clip then chunks it (valid WAV, parity with the
    stub's streaming lane). True token-level streaming is a future enhancement.
    """
    for i in range(0, len(wav_bytes), _FRAME_BYTES):
        yield wav_bytes[i : i + _FRAME_BYTES]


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
