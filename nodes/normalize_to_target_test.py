import math

import numpy as np

from gen.messages_pb2 import NormalizeToTargetInput, IntegratedLoudnessInput, NormalizeResult
from gen.messages_pb2 import Audio
from nodes.normalize_to_target import normalize_to_target
from nodes.measure_integrated_loudness import measure_integrated_loudness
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


def test_normalize_to_target_golden():
    """Golden/regression: a fixed amp-0.1, 1kHz, 2s sine has a fixed,
    deterministic measured loudness and gain to reach -23.0 LUFS."""
    ax = _TestContext()
    samples = sine(0.1, 1000.0, 2.0, RATE)
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=wav_audio(samples, RATE), target_lufs=-23.0)
    )
    assert isinstance(result, NormalizeResult)
    assert result.error == ""
    assert math.isclose(result.input_lufs, -23.044926897199073, abs_tol=1e-6)
    assert math.isclose(result.gain_db, 0.04492689719907261, abs_tol=1e-6)
    assert result.output_lufs == -23.0


def test_normalize_to_target_independent_oracle_scale_invariance():
    """INDEPENDENT ORACLE: multiplying a signal's amplitude by a constant
    gain shifts its BS.1770 integrated loudness by EXACTLY that gain in dB
    (log of a sum of squares of a linearly-scaled signal) — a mathematical
    invariant of the metric, not something specific to this implementation.
    So re-measuring the ACTUAL returned WAV bytes (full encode/decode
    round-trip, not just the arithmetic) must land on target_lufs within
    16-bit quantization tolerance.
    """
    ax = _TestContext()
    samples = sine(0.05, 440.0, 3.0, RATE)
    target = -18.0
    result = normalize_to_target(
        ax,
        NormalizeToTargetInput(
            audio=wav_audio(samples, RATE), target_lufs=target, return_audio=True
        ),
    )
    assert result.error == ""
    assert result.HasField("normalized_audio")

    remeasured = measure_integrated_loudness(
        ax, IntegratedLoudnessInput(audio=result.normalized_audio)
    )
    assert remeasured.error == ""
    assert math.isclose(remeasured.lufs, target, abs_tol=0.05)


def test_normalize_to_target_clipping_risk_true_when_gain_would_exceed_full_scale():
    ax = _TestContext()
    quiet = sine(0.01, 1000.0, 2.0, RATE)  # very quiet -> needs large positive gain
    # -1.0 LUFS is hot enough that, for a pure sine, the resulting gain always
    # pushes the peak to ~+2dB regardless of starting amplitude (verified
    # empirically at authoring time) — a reliable clipping_risk=True fixture.
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=wav_audio(quiet, RATE), target_lufs=-1.0)
    )
    assert result.error == ""
    assert result.clipping_risk is True


def test_normalize_to_target_clipping_risk_false_for_attenuation():
    ax = _TestContext()
    loud = sine(0.5, 1000.0, 2.0, RATE)
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=wav_audio(loud, RATE), target_lufs=-30.0)
    )
    assert result.error == ""
    assert result.clipping_risk is False


def test_normalize_to_target_error_silent_audio():
    ax = _TestContext()
    silent = np.zeros(int(RATE * 2))
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=wav_audio(silent, RATE), target_lufs=-23.0)
    )
    assert result.error != ""


def test_normalize_to_target_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 0.1, RATE)
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=wav_audio(samples, RATE), target_lufs=-23.0)
    )
    assert result.error != ""


def test_normalize_to_target_error_empty_audio():
    ax = _TestContext()
    result = normalize_to_target(
        ax, NormalizeToTargetInput(audio=Audio(data=b"", format="wav"), target_lufs=-23.0)
    )
    assert result.error != ""
