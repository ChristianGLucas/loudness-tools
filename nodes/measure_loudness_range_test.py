import numpy as np

from gen.messages_pb2 import LoudnessRangeInput, LoudnessRangeResult
from gen.messages_pb2 import Audio
from nodes.measure_loudness_range import measure_loudness_range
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


def test_measure_loudness_range_constant_signal_is_low():
    """INDEPENDENT ORACLE: EBU Tech 3342 defines LRA as the variation in
    loudness over time — a signal with NO variation (a constant-amplitude
    tone) must therefore have an LRA close to 0, independent of any
    implementation detail. This is a first-principles expectation of what
    the metric means, not a value derived by calling the code under test."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 10.0, RATE)
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=wav_audio(samples, RATE)))
    assert isinstance(result, LoudnessRangeResult)
    assert result.error == ""
    assert result.measurable is True
    assert result.lra < 1.0, f"constant signal should have near-zero LRA, got {result.lra}"


def test_measure_loudness_range_varying_signal_is_high():
    """INDEPENDENT ORACLE (cont.): a signal alternating between loud (0.5)
    and quiet (0.05) 3s sections — a 20dB amplitude swing — must show a
    SUBSTANTIALLY higher LRA than the constant-signal case above, since LRA
    is defined to measure exactly this kind of loudness variation."""
    ax = _TestContext()
    quiet = 0.05 * np.sin(2 * np.pi * 440 * np.linspace(0, 3, int(RATE * 3), endpoint=False))
    loud = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 3, int(RATE * 3), endpoint=False))
    varying = np.concatenate([quiet, loud, quiet, loud])
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=wav_audio(varying, RATE)))
    assert result.error == ""
    assert result.measurable is True
    assert result.lra > 5.0, f"strongly varying signal should have high LRA, got {result.lra}"


def test_measure_loudness_range_silent_signal_not_measurable():
    ax = _TestContext()
    silent = np.zeros(int(RATE * 5))
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=wav_audio(silent, RATE)))
    assert result.error == ""
    assert result.measurable is False
    assert result.lra == 0.0


def test_measure_loudness_range_stereo():
    ax = _TestContext()
    left = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 5, int(RATE * 5), endpoint=False))
    right = 0.5 * np.sin(2 * np.pi * 880 * np.linspace(0, 5, int(RATE * 5), endpoint=False))
    stereo = np.column_stack([left, right])
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=wav_audio(stereo, RATE)))
    assert result.error == ""
    assert result.measurable is True
    assert result.lra >= 0.0


def test_measure_loudness_range_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 0.5, RATE)  # 0.5s < the 1.5s minimum
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=wav_audio(samples, RATE)))
    assert result.error != ""


def test_measure_loudness_range_error_empty_audio():
    ax = _TestContext()
    result = measure_loudness_range(ax, LoudnessRangeInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""
