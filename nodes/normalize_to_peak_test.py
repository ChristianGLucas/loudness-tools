import math

import numpy as np

from gen.messages_pb2 import NormalizeToPeakInput, PeakNormalizeResult
from gen.messages_pb2 import Audio
from nodes.normalize_to_peak import normalize_to_peak
from nodes._audio_io import decode_audio
from nodes._test_helpers import sine, wav_audio

RATE = 48000


class _TestContext:
    class _Logger:
        def debug(self, msg: str, **attrs) -> None: pass
        def info(self, msg: str, **attrs) -> None: pass
        def warn(self, msg: str, **attrs) -> None: pass
        def error(self, msg: str, **attrs) -> None: pass

    def __init__(self) -> None:
        self.log = self._Logger()


def test_normalize_to_peak_golden():
    """Golden/regression: an amp-0.3 sine has an exactly-known 20*log10(0.3)
    peak in dBFS and a deterministic gain to reach -1.0 dBFS."""
    ax = _TestContext()
    samples = sine(0.3, 1000.0, 1.0, RATE)
    result = normalize_to_peak(
        ax, NormalizeToPeakInput(audio=wav_audio(samples, RATE), target_peak_dbfs=-1.0)
    )
    assert isinstance(result, PeakNormalizeResult)
    assert result.error == ""
    # 16-bit PCM WAV quantization (this golden test goes through a real
    # encode/decode round-trip, like every node invocation) perturbs the
    # decoded peak by a few thousandths of a dB from the ideal float value.
    expected_input_peak = 20.0 * math.log10(0.3)
    assert math.isclose(result.input_peak_dbfs, expected_input_peak, abs_tol=1e-3)
    assert math.isclose(result.gain_db, -1.0 - expected_input_peak, abs_tol=1e-3)
    assert result.output_peak_dbfs == -1.0


def test_normalize_to_peak_independent_oracle_returned_audio_peak():
    """INDEPENDENT ORACLE: decode the ACTUAL returned WAV bytes (full
    encode/decode round-trip) and independently recompute its peak with
    plain numpy — it must land on target_peak_dbfs within 16-bit
    quantization tolerance, verifying the whole pipeline, not just the
    gain arithmetic.
    """
    ax = _TestContext()
    samples = sine(0.05, 440.0, 1.0, RATE)
    target = -3.0
    result = normalize_to_peak(
        ax,
        NormalizeToPeakInput(audio=wav_audio(samples, RATE), target_peak_dbfs=target, return_audio=True),
    )
    assert result.error == ""
    assert result.HasField("normalized_audio")

    decoded, rate = decode_audio(result.normalized_audio)
    actual_peak_dbfs = 20.0 * math.log10(float(np.max(np.abs(decoded))))
    assert math.isclose(actual_peak_dbfs, target, abs_tol=0.05)


def test_normalize_to_peak_error_silent_audio():
    ax = _TestContext()
    silent = np.zeros(RATE)
    result = normalize_to_peak(
        ax, NormalizeToPeakInput(audio=wav_audio(silent, RATE), target_peak_dbfs=-1.0)
    )
    assert result.error != ""


def test_normalize_to_peak_error_empty_audio():
    ax = _TestContext()
    result = normalize_to_peak(
        ax, NormalizeToPeakInput(audio=Audio(data=b"", format="wav"), target_peak_dbfs=-1.0)
    )
    assert result.error != ""
