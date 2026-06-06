# app/audio.py
"""Audio encoding for the VieNeu-TTS service.

The WAV contract (PCM16, 24 kHz, mono) is byte-compatible with eread-tts-svc's
StubTTSEngine output, so this service is a drop-in audio source for that control plane.
Pure stdlib + numpy — no model dependency, fully unit-testable.
"""
from __future__ import annotations

import io
import subprocess
import wave
from typing import Iterator

import numpy as np

SAMPLE_RATE = 24_000
_FRAME_BYTES = 8192  # streaming frame size (matches StubTTSEngine)

# Target Opus bitrate (kbps) for format="opus". libopus VBR averages this; ~10x smaller
# than PCM16 WAV at 24 kbps. Unlike soundfile, ffmpeg/libopus targets a real bps (see
# encode_opus) — soundfile only exposes a VBR *quality* knob, which can't pin a bitrate.
OPUS_BITRATE_KBPS = 24

# HTTP content types per supported format. Opus is muxed in an Ogg container.
MEDIA_TYPES = {"wav": "audio/wav", "opus": "audio/ogg"}
SUPPORTED_FORMATS = tuple(MEDIA_TYPES)


def encode(
    samples: np.ndarray,
    fmt: str = "wav",
    sample_rate: int = SAMPLE_RATE,
    opus_bitrate_kbps: int = OPUS_BITRATE_KBPS,
) -> bytes:
    """Encode float32 PCM in [-1, 1] to ``fmt`` ("wav" | "opus"). Dispatch helper."""
    if fmt == "wav":
        return encode_wav(samples, sample_rate)
    if fmt == "opus":
        return encode_opus(samples, sample_rate, opus_bitrate_kbps)
    raise ValueError(f"unsupported format {fmt!r}; supported: {', '.join(SUPPORTED_FORMATS)}")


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


def encode_opus(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    bitrate_kbps: int = OPUS_BITRATE_KBPS,
) -> bytes:
    """Encode float32 PCM in [-1, 1] as mono Ogg Opus targeting ``bitrate_kbps``.

    Shells out to ffmpeg/libopus (the only encoder here that targets a true bitrate) over
    pipes — no temp files. Opus accepts only 8/12/16/24/48 kHz; 24 kHz (our pipeline rate)
    is native, no resample. ffmpeg is a runtime dependency of the opus path.
    """
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2").tobytes()
    cmd = [
        "ffmpeg", "-loglevel", "error", "-nostdin",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-c:a", "libopus", "-b:a", f"{bitrate_kbps}k", "-f", "ogg", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg not found on PATH; required for opus output") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg opus encode failed: {exc.stderr.decode(errors='replace')}") from exc
    return proc.stdout


def duration_ms(wav_bytes: bytes) -> int:
    """Duration of an encoded WAV in milliseconds."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        return round(w.getnframes() / w.getframerate() * 1000)


def wav_frames(audio_bytes: bytes) -> Iterator[bytes]:
    """Yield an encoded clip in <=8192-byte frames; concatenation == ``audio_bytes``.

    Format-agnostic byte chunker (WAV or Ogg Opus): v1 streaming synthesizes the full clip
    then splits it, so the client must buffer to whole before decoding (parity with the
    stub's streaming lane). True token-level streaming is a future enhancement.
    """
    for i in range(0, len(audio_bytes), _FRAME_BYTES):
        yield audio_bytes[i : i + _FRAME_BYTES]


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
