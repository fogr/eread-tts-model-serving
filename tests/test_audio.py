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


from app.audio import wav_frames


def test_wav_frames_concatenate_to_whole():
    data = encode_wav(np.zeros(24000, dtype=np.float32))
    frames = list(wav_frames(data))
    assert b"".join(frames) == data
    assert all(len(f) <= 8192 for f in frames)
    assert len(frames) > 1  # 48KB+ of audio splits into multiple frames
