"""Shared test fixtures for christiangeorgelucas/loudness-tools's node tests.

Not a node, not itself a test module (pytest only collects `*_test.py`) —
plain helpers imported by the `*_test.py` files. WAV bytes are built directly
with the stdlib `wave` module here (independent of nodes/_audio_io.py's own
encoder), so decode-path tests aren't just round-tripping our own encoder.
"""

import io
import wave

import numpy as np

from gen.messages_pb2 import Audio


def sine(amplitude: float, freq_hz: float, duration_s: float, rate: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(round(duration_s * rate))) / float(rate)
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase)


def wav_bytes(samples: np.ndarray, rate: int, sampwidth: int = 2) -> bytes:
    """Encode a float64 array (mono (n,) or interleaved (n, ch), in [-1, 1])
    as PCM WAV bytes, independent of nodes/_audio_io.py's encoder."""
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    flat = samples.reshape(-1) if samples.ndim == 1 else samples.reshape(-1)
    if sampwidth == 2:
        ints = np.clip(np.round(flat * 32767.0), -32768, 32767).astype("<i2")
    elif sampwidth == 4:
        ints = np.clip(np.round(flat * 2147483647.0), -2147483648, 2147483647).astype("<i4")
    else:
        raise ValueError("sampwidth must be 2 or 4 in this test helper")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(rate)
        wf.writeframes(ints.tobytes())
    return buf.getvalue()


def wav_audio(samples: np.ndarray, rate: int, sampwidth: int = 2) -> Audio:
    return Audio(data=wav_bytes(samples, rate, sampwidth), format="wav")


def pcm_audio(samples: np.ndarray, rate: int, channels: int, sample_format: str = "float32") -> Audio:
    if sample_format == "float32":
        raw = samples.astype("<f4").tobytes()
    elif sample_format == "int16":
        raw = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2").tobytes()
    else:
        raise ValueError("unsupported sample_format in this test helper")
    return Audio(data=raw, format="pcm", sample_rate=rate, channels=channels, sample_format=sample_format)
