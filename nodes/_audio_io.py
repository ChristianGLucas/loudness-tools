"""Shared audio decode/encode + validation helpers for christiangeorgelucas/loudness-tools.

Not a node — a plain helper module imported by the node handlers. Decodes the
`christiangeorgelucas.audio_tools.Audio` envelope (imported from the
christiangeorgelucas/audio-tools package) into a numpy float64 array in
[-1, 1] plus its sample rate, using only Python's stdlib `wave` module for
WAV — never `soundfile`/`libsndfile` (LGPL) or `librosa`/`audioread`.

All functions raise `AudioError` (a plain ValueError subclass) with a short,
caller-safe message on malformed input; node handlers catch it (and any other
unexpected exception) and translate it into this package's structured
{ok:false, error} output contract instead of a raw traceback.
"""

import io
import struct
import wave

import numpy as np

# ITU-R BS.1770-4 / pyloudnorm's Meter supports at most 5 channels, following
# the [Left, Right, Center, Left surround, Right surround] channel ordering.
_MAX_CHANNELS = 5


class AudioError(ValueError):
    """Raised for any malformed/unsupported audio input. Always caught by the
    calling node and turned into a structured error — never propagated raw."""


def decode_audio(audio) -> tuple[np.ndarray, int]:
    """Decode an Audio message into (samples, sample_rate).

    samples is float64, normalized to [-1, 1], shape (n,) for mono or
    (n, channels) for multichannel (interleaved order preserved). Raises
    AudioError on anything malformed, empty, non-finite, or unsupported.
    """
    data = audio.data
    if not data:
        raise AudioError("audio.data is empty")

    fmt = (audio.format or "").strip().lower()
    if not fmt:
        # Auto-detect from the RIFF/WAVE magic bytes, like audio-tools does.
        fmt = "wav" if (len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WAVE") else ""
        if not fmt:
            raise AudioError(
                "audio.format is empty and data is not a recognizable RIFF/WAVE file; "
                "set format to 'wav' or 'pcm' explicitly"
            )
    elif fmt not in ("wav", "pcm"):
        raise AudioError(f"unsupported audio.format {audio.format!r}; expected 'wav' or 'pcm'")

    if fmt == "wav":
        samples, rate, channels = _decode_wav(data)
    else:
        samples, rate, channels = _decode_pcm(data, audio.sample_rate, audio.channels, audio.sample_format)

    if rate <= 0:
        raise AudioError(f"sample rate must be positive, got {rate}")
    if channels < 1:
        raise AudioError(f"channel count must be at least 1, got {channels}")
    if channels > _MAX_CHANNELS:
        raise AudioError(f"audio has {channels} channels; loudness measurement supports at most {_MAX_CHANNELS}")
    if samples.size == 0:
        raise AudioError("audio contains zero samples")
    if not np.isfinite(samples).all():
        raise AudioError("audio contains non-finite (NaN/Inf) sample values")

    return samples, rate


def _decode_wav(data: bytes) -> tuple[np.ndarray, int, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, struct.error) as e:
        raise AudioError(f"could not decode WAV data: {e}") from e

    if sampwidth == 1:
        # WAV 8-bit PCM is unsigned, centered at 128.
        ints = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        samples = (ints - 128.0) / 128.0
    elif sampwidth == 2:
        ints = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        samples = ints / 32768.0
    elif sampwidth == 3:
        n = len(raw) // 3
        ints = np.zeros(n, dtype=np.int32)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, 3)
        ints = (buf[:, 0].astype(np.int32) | (buf[:, 1].astype(np.int32) << 8) | (buf[:, 2].astype(np.int32) << 16))
        # sign-extend from 24-bit
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        ints = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        samples = ints / 2147483648.0
    else:
        raise AudioError(f"unsupported WAV sample width: {sampwidth * 8} bits")

    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, rate, channels


_PCM_DTYPES = {
    "": ("<i2", 32768.0),
    "int16": ("<i2", 32768.0),
    "int32": ("<i4", 2147483648.0),
    "float32": ("<f4", 1.0),
}


def _decode_pcm(data: bytes, sample_rate: int, channels: int, sample_format: str) -> tuple[np.ndarray, int, int]:
    if sample_rate <= 0:
        raise AudioError("sample_rate is required (and must be positive) for format='pcm'")
    if channels <= 0:
        raise AudioError("channels is required (and must be positive) for format='pcm'")

    key = (sample_format or "").strip().lower()
    if key not in _PCM_DTYPES:
        raise AudioError(f"unsupported sample_format {sample_format!r}; expected 'int16', 'int32', or 'float32'")
    dtype, scale = _PCM_DTYPES[key]

    itemsize = np.dtype(dtype).itemsize
    frame_bytes = itemsize * channels
    if len(data) % frame_bytes != 0:
        raise AudioError(
            f"pcm data length ({len(data)} bytes) is not a whole number of "
            f"{channels}-channel {key or 'int16'} frames"
        )

    raw = np.frombuffer(data, dtype=dtype).astype(np.float64)
    samples = raw / scale if scale != 1.0 else raw
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, sample_rate, channels


def ensure_min_duration(samples: np.ndarray, rate: int, min_seconds: float, op: str) -> None:
    """Raise AudioError if the decoded signal is shorter than an operation's
    minimum analysis window — pre-empting pyloudnorm's own raw ValueError."""
    n = samples.shape[0]
    if n / float(rate) < min_seconds:
        raise AudioError(
            f"{op} requires at least {min_seconds:.2f}s of audio; got {n / float(rate):.3f}s"
        )


_FILTER_CLASSES = {"": "K-weighting", "k-weighting": "K-weighting", "deman": "DeMan"}


def resolve_filter_class(filter_class: str) -> str:
    """Validate + normalize the caller-supplied filter_class field."""
    key = (filter_class or "").strip().lower()
    if key not in _FILTER_CLASSES:
        raise AudioError(
            f"unsupported filter_class {filter_class!r}; expected '' / 'K-weighting' (default) or 'DeMan'"
        )
    return _FILTER_CLASSES[key]


def channel_count(samples: np.ndarray) -> int:
    return 1 if samples.ndim == 1 else samples.shape[1]


def encode_wav_pcm16(samples: np.ndarray, rate: int) -> bytes:
    """Encode a float64 array (mono (n,) or multichannel (n, ch), any range)
    as 16-bit PCM WAV bytes. Values are clipped to [-1, 1] before quantizing
    to prevent integer wraparound — a numeric-correctness step (producing a
    valid, non-wrapped WAV file), not a size/duration cap."""
    clipped = np.clip(samples, -1.0, 1.0)
    ints = np.round(clipped * 32767.0).astype("<i2")
    channels = 1 if ints.ndim == 1 else ints.shape[1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(ints.tobytes())
    return buf.getvalue()
