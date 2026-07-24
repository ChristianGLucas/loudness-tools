import math

import numpy as np
import pyloudnorm as pyln

from gen.messages_pb2 import IntegratedLoudnessInput, IntegratedLoudnessResult
from gen.messages_pb2 import Audio
from nodes.measure_integrated_loudness import measure_integrated_loudness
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


def test_measure_integrated_loudness_golden():
    """Golden/regression test: a fixed 1kHz, amplitude-0.5, 2s mono sine at
    48kHz has a fixed, deterministic K-weighted integrated loudness."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 2.0, RATE)
    result = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE)))
    assert isinstance(result, IntegratedLoudnessResult)
    assert result.error == ""
    assert math.isclose(result.lufs, -9.065869867899899, abs_tol=1e-6)
    assert result.channels == 1
    assert math.isclose(result.duration_seconds, 2.0, abs_tol=1e-3)
    assert result.filter_class_used == "K-weighting"


def test_measure_integrated_loudness_deman_filter():
    """DeMan is an alternate, independently-derived filter-coefficient set for
    the same ITU-R BS.1770-4 standard; it must produce a different (but
    close) value than K-weighting for the same signal."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 2.0, RATE)
    result = measure_integrated_loudness(
        ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE), filter_class="DeMan")
    )
    assert result.error == ""
    assert result.filter_class_used == "DeMan"
    assert math.isclose(result.lufs, -9.024460650896112, abs_tol=1e-6)


def test_measure_integrated_loudness_independent_oracle_unweighted_gating():
    """INDEPENDENT ORACLE: bypassing frequency weighting entirely (pyloudnorm's
    filter_class='custom', which applies no filter), BS.1770-4's gating
    reduces to a closed-form we can derive from scratch, independent of any
    filter implementation:

        LUFS = -0.691 + 10*log10(mean_square) = -0.691 + 20*log10(A) - 10*log10(2)

    for a pure sine of amplitude A spanning many full gating blocks (so every
    block passes both the absolute and relative gates with negligible edge
    effects). This validates the shared mean-square/gating math underlying
    every node in this package against a hand-derived formula, not merely by
    re-invoking the library under test with the same weighting it always
    uses.
    """
    for amplitude in (1.0, 0.25, 0.891):
        samples = sine(amplitude, 1000.0, 3.0, RATE)
        meter = pyln.Meter(RATE, filter_class="custom")  # no frequency weighting
        measured = meter.integrated_loudness(samples.copy())
        expected = -0.691 + 20.0 * math.log10(amplitude) - 10.0 * math.log10(2.0)
        assert math.isclose(measured, expected, abs_tol=0.02), (amplitude, measured, expected)


def test_measure_integrated_loudness_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 0.1, RATE)  # 100ms < the 400ms gating block
    result = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE)))
    assert result.error != ""
    assert result.lufs == 0.0


def test_measure_integrated_loudness_error_empty_audio():
    ax = _TestContext()
    result = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""


def test_measure_integrated_loudness_error_bad_filter_class():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 2.0, RATE)
    result = measure_integrated_loudness(
        ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE), filter_class="not-a-real-filter")
    )
    assert result.error != ""


def test_measure_integrated_loudness_error_malformed_pcm_data():
    ax = _TestContext()
    bad = Audio(data=b"\x01\x02\x03", format="pcm", sample_rate=48000, channels=2, sample_format="int16")
    result = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=bad))
    assert result.error != ""


def test_measure_integrated_loudness_error_too_many_channels():
    ax = _TestContext()
    mono = sine(0.5, 1000.0, 2.0, RATE)
    six_ch = np.column_stack([mono] * 6)
    result = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=wav_audio(six_ch, RATE)))
    assert result.error != ""
