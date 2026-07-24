import math

from gen.messages_pb2 import MomentaryLoudnessInput, IntegratedLoudnessInput, LoudnessSeriesResult
from gen.messages_pb2 import Audio
from nodes.measure_momentary_loudness import measure_momentary_loudness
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


def test_measure_momentary_loudness_golden():
    """Golden/regression: block count and value range for a fixed 5s
    stationary sine at 48kHz (400ms block, 100ms refresh -> 47 blocks)."""
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 5.0, RATE)
    result = measure_momentary_loudness(ax, MomentaryLoudnessInput(audio=wav_audio(samples, RATE)))
    assert isinstance(result, LoudnessSeriesResult)
    assert result.error == ""
    assert result.count == 47
    assert len(result.lufs_values) == 47
    assert len(result.time_seconds) == 47
    assert result.filter_class_used == "K-weighting"
    # Time series must be non-decreasing and start near 0.2s (half a 400ms block).
    assert math.isclose(result.time_seconds[0], 0.2, abs_tol=1e-6)
    assert all(b >= a for a, b in zip(result.time_seconds, result.time_seconds[1:]))


def test_measure_momentary_loudness_independent_oracle_matches_integrated():
    """INDEPENDENT ORACLE: for a STATIONARY signal, BS.1770's per-block
    (ungated) momentary loudness must be nearly constant across the whole
    clip, and that constant must equal the signal's own gated integrated
    loudness (there is nothing to gate away when every block already reads
    the same value) — a physical/mathematical property of the measurement,
    independent of pyloudnorm's specific code path for either metric.
    """
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 5.0, RATE)
    momentary = measure_momentary_loudness(ax, MomentaryLoudnessInput(audio=wav_audio(samples, RATE)))
    integrated = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=wav_audio(samples, RATE)))
    assert momentary.error == "" and integrated.error == ""

    values = list(momentary.lufs_values)
    assert max(values) - min(values) < 0.05, "stationary signal's momentary series should be nearly flat"
    for v in values:
        assert math.isclose(v, integrated.lufs, abs_tol=0.05)


def test_measure_momentary_loudness_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 0.1, RATE)
    result = measure_momentary_loudness(ax, MomentaryLoudnessInput(audio=wav_audio(samples, RATE)))
    assert result.error != ""
    assert result.count == 0


def test_measure_momentary_loudness_error_empty_audio():
    ax = _TestContext()
    result = measure_momentary_loudness(ax, MomentaryLoudnessInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""
