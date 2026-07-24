import math

import numpy as np

from gen.messages_pb2 import TruePeakInput, TruePeakResult
from gen.messages_pb2 import Audio
from nodes.measure_true_peak import measure_true_peak
from nodes._test_helpers import sine, wav_audio


class _TestContext:
    class _Logger:
        def debug(self, msg: str, **attrs) -> None: pass
        def info(self, msg: str, **attrs) -> None: pass
        def warn(self, msg: str, **attrs) -> None: pass
        def error(self, msg: str, **attrs) -> None: pass

    def __init__(self) -> None:
        self.log = self._Logger()


def test_measure_true_peak_golden():
    """Golden/regression: a fixed low-rate, phase-offset sine (chosen so its
    discrete sample peak clearly undershoots its continuous peak) has a
    fixed, deterministic 4x-oversampled true-peak estimate."""
    ax = _TestContext()
    rate = 8000
    samples = sine(0.891, 1000.0, 0.05, rate, phase=0.35)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(samples, rate)))
    assert isinstance(result, TruePeakResult)
    assert result.error == ""
    assert result.channels == 1
    assert result.oversample_factor_used == 4
    assert math.isclose(result.max_sample_peak_dbfs, -1.5460659742593839, abs_tol=1e-4)
    assert math.isclose(result.max_true_peak_dbtp, -0.9105076303563502, abs_tol=1e-4)


def test_measure_true_peak_independent_oracle_sine_amplitude():
    """INDEPENDENT ORACLE: a pure sine wave's true (continuous-time) peak is
    ALWAYS exactly its amplitude — basic trigonometry, independent of any
    sampling/oversampling implementation. Choosing a phase offset that does
    NOT land a sample exactly on the peak makes the naive discrete sample
    peak under-report the true value; the oversampled estimate must land
    much closer to the analytically-known amplitude than the naive sample
    peak does.
    """
    ax = _TestContext()
    rate = 8000
    amplitude = 0.891
    samples = sine(amplitude, 1000.0, 0.05, rate, phase=0.35)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(samples, rate)))
    assert result.error == ""

    expected_dbtp = 20.0 * math.log10(amplitude)
    true_peak = result.max_true_peak_dbtp
    sample_peak = result.max_sample_peak_dbfs

    assert true_peak > sample_peak, "oversampling must recover some inter-sample energy the naive scan missed"
    assert abs(true_peak - expected_dbtp) < 0.3, (true_peak, expected_dbtp)
    assert abs(true_peak - expected_dbtp) < abs(sample_peak - expected_dbtp), (
        "the oversampled estimate should land closer to the true analytic peak than the naive sample peak"
    )


def test_measure_true_peak_silent_signal():
    ax = _TestContext()
    rate = 48000
    silent = np.zeros(4800)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(silent, rate)))
    assert result.error == ""
    assert result.max_true_peak_dbtp <= -299.0
    assert result.max_sample_peak_dbfs <= -299.0


def test_measure_true_peak_custom_oversample_factor():
    ax = _TestContext()
    rate = 48000
    samples = sine(0.5, 1000.0, 0.1, rate)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(samples, rate), oversample_factor=8))
    assert result.error == ""
    assert result.oversample_factor_used == 8


def test_measure_true_peak_error_invalid_oversample_factor():
    ax = _TestContext()
    rate = 48000
    samples = sine(0.5, 1000.0, 0.1, rate)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(samples, rate), oversample_factor=3))
    assert result.error != ""


def test_measure_true_peak_error_empty_audio():
    ax = _TestContext()
    result = measure_true_peak(ax, TruePeakInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""


def test_measure_true_peak_error_too_many_channels():
    ax = _TestContext()
    rate = 48000
    mono = sine(0.5, 1000.0, 0.1, rate)
    six_ch = np.column_stack([mono] * 6)
    result = measure_true_peak(ax, TruePeakInput(audio=wav_audio(six_ch, rate)))
    assert result.error != ""
