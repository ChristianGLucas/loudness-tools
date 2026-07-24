"""Direct tests of the shared decode/encode/validation helpers
(nodes/_audio_io.py) — not a node, but exercised directly since every node
depends on it for input handling."""

import math

import numpy as np
import pytest

from gen.messages_pb2 import Audio
from nodes._audio_io import (
    AudioError,
    decode_audio,
    encode_wav_pcm16,
    ensure_min_duration,
    resolve_filter_class,
)
from nodes._test_helpers import sine, wav_audio, wav_bytes, pcm_audio

RATE = 48000


def test_decode_wav_16bit_roundtrip():
    samples = sine(0.4, 440.0, 0.5, RATE)
    decoded, rate = decode_audio(wav_audio(samples, RATE, sampwidth=2))
    assert rate == RATE
    assert decoded.shape == samples.shape
    # 16-bit quantization error is small but nonzero.
    assert np.max(np.abs(decoded - samples)) < 0.001


def test_decode_wav_8bit():
    raw = wav_bytes(sine(0.4, 440.0, 0.1, RATE), RATE, sampwidth=2)
    # Re-decode at 16-bit first to confirm baseline, then check 8-bit path separately
    # via a hand-built 8-bit WAV (unsigned, centered at 128).
    import io
    import wave

    samples = sine(0.4, 440.0, 0.1, 8000)
    ints = np.clip(np.round((samples + 1.0) * 128.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(ints.tobytes())
    decoded, rate = decode_audio(Audio(data=buf.getvalue(), format="wav"))
    assert rate == 8000
    # 8-bit quantization is coarse (~1/128 ~ 0.0078) but should still track the sine.
    assert np.max(np.abs(decoded - samples)) < 0.02


def test_decode_wav_stereo_interleaved():
    left = sine(0.3, 440.0, 0.2, RATE)
    right = sine(0.3, 880.0, 0.2, RATE)
    stereo = np.column_stack([left, right])
    decoded, rate = decode_audio(wav_audio(stereo, RATE))
    assert decoded.shape == (int(0.2 * RATE), 2)
    assert np.max(np.abs(decoded[:, 0] - left)) < 0.001
    assert np.max(np.abs(decoded[:, 1] - right)) < 0.001


def test_decode_pcm_float32():
    samples = sine(0.5, 440.0, 0.1, RATE)
    decoded, rate = decode_audio(pcm_audio(samples, RATE, channels=1, sample_format="float32"))
    assert rate == RATE
    assert np.max(np.abs(decoded - samples)) < 1e-6


def test_decode_pcm_int16():
    samples = sine(0.5, 440.0, 0.1, RATE)
    decoded, rate = decode_audio(pcm_audio(samples, RATE, channels=1, sample_format="int16"))
    assert np.max(np.abs(decoded - samples)) < 0.001


def test_decode_pcm_auto_default_int16():
    samples = sine(0.5, 440.0, 0.1, RATE)
    audio = Audio(
        data=np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2").tobytes(),
        format="pcm",
        sample_rate=RATE,
        channels=1,
    )  # sample_format left empty -> defaults to int16
    decoded, rate = decode_audio(audio)
    assert np.max(np.abs(decoded - samples)) < 0.001


def test_decode_auto_detects_wav_from_riff_magic():
    samples = sine(0.4, 440.0, 0.1, RATE)
    raw = wav_bytes(samples, RATE)
    decoded, rate = decode_audio(Audio(data=raw))  # format left empty
    assert rate == RATE


def test_decode_error_empty_data():
    with pytest.raises(AudioError):
        decode_audio(Audio(data=b"", format="wav"))


def test_decode_error_unrecognized_format_no_magic():
    with pytest.raises(AudioError):
        decode_audio(Audio(data=b"not a wav file at all"))


def test_decode_error_pcm_missing_sample_rate():
    with pytest.raises(AudioError):
        decode_audio(Audio(data=b"\x00\x00" * 100, format="pcm", channels=1))


def test_decode_error_pcm_misaligned_length():
    with pytest.raises(AudioError):
        decode_audio(Audio(data=b"\x00\x00\x00", format="pcm", sample_rate=RATE, channels=2))


def test_decode_error_too_many_channels():
    samples = sine(0.4, 440.0, 0.1, RATE)
    six_ch = np.column_stack([samples] * 6)
    with pytest.raises(AudioError):
        decode_audio(wav_audio(six_ch, RATE))


def test_decode_error_non_finite_samples_pcm_float32():
    bad = np.array([0.1, float("nan"), 0.2, 0.3], dtype="<f4").tobytes()
    with pytest.raises(AudioError):
        decode_audio(Audio(data=bad, format="pcm", sample_rate=RATE, channels=1, sample_format="float32"))


def test_ensure_min_duration_raises_when_too_short():
    samples = sine(0.4, 440.0, 0.1, RATE)
    with pytest.raises(AudioError):
        ensure_min_duration(samples, RATE, 0.4, "TestOp")


def test_ensure_min_duration_ok_when_long_enough():
    samples = sine(0.4, 440.0, 0.5, RATE)
    ensure_min_duration(samples, RATE, 0.4, "TestOp")  # must not raise


def test_resolve_filter_class_default_and_deman():
    assert resolve_filter_class("") == "K-weighting"
    assert resolve_filter_class("K-weighting") == "K-weighting"
    assert resolve_filter_class("DeMan") == "DeMan"
    assert resolve_filter_class("deman") == "DeMan"


def test_resolve_filter_class_error_unknown():
    with pytest.raises(AudioError):
        resolve_filter_class("Fenton/Lee 1")


def test_encode_wav_pcm16_clips_out_of_range_without_wraparound():
    """A gain that pushes samples past +/-1.0 must clip cleanly to full
    scale in the encoded WAV, never wrap around to the opposite sign
    (the classic integer-overflow bug this clip step exists to prevent)."""
    out_of_range = np.array([1.5, -1.5, 0.0, 0.999])
    encoded = encode_wav_pcm16(out_of_range, RATE)
    decoded, _ = decode_audio(Audio(data=encoded, format="wav"))
    assert decoded[0] > 0.99  # clipped to +full-scale, not wrapped to negative
    assert decoded[1] < -0.99  # clipped to -full-scale, not wrapped to positive
    assert math.isclose(decoded[2], 0.0, abs_tol=1e-4)
