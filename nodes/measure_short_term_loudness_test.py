import math

from gen.messages_pb2 import ShortTermLoudnessInput, IntegratedLoudnessInput, LoudnessSeriesResult
from gen.messages_pb2 import Audio
from nodes.measure_short_term_loudness import measure_short_term_loudness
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


def test_measure_short_term_loudness_golden():
    """Golden/regression: block count for a fixed 5s stationary sine at
    48kHz (3s block, ~100ms refresh at 97% overlap -> 23 blocks)."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 5.0, RATE)
    result = measure_short_term_loudness(ax, ShortTermLoudnessInput(audio=wav_audio(samples, RATE)))
    assert isinstance(result, LoudnessSeriesResult)
    assert result.error == ""
    assert result.count == 23
    assert len(result.lufs_values) == 23
    assert len(result.time_seconds) == 23
    assert result.filter_class_used == "K-weighting"


def test_measure_short_term_loudness_independent_oracle_matches_integrated():
    """INDEPENDENT ORACLE (same physical argument as momentary loudness): a
    stationary signal's short-term series must be flat and equal to its own
    integrated loudness value."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 5.0, RATE)
    short_term = measure_short_term_loudness(ax, ShortTermLoudnessInput(audio=wav_audio(samples, RATE)))
    integrated = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE)))
    assert short_term.error == "" and integrated.error == ""

    values = list(short_term.lufs_values)
    assert max(values) - min(values) < 0.05
    for v in values:
        assert math.isclose(v, integrated.lufs, abs_tol=0.05)


def test_measure_short_term_loudness_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 1.0, RATE)  # 1s < the 3s analysis block
    result = measure_short_term_loudness(ax, ShortTermLoudnessInput(audio=wav_audio(samples, RATE)))
    assert result.error != ""
    assert result.count == 0


def test_measure_short_term_loudness_error_empty_audio():
    ax = _TestContext()
    result = measure_short_term_loudness(ax, ShortTermLoudnessInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""
