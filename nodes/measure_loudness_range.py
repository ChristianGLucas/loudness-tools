from gen.messages_pb2 import LoudnessRangeInput, LoudnessRangeResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, decode_audio, ensure_min_duration, resolve_filter_class
from nodes._loudness import loudness_range as _loudness_range

# pyloudnorm's loudness_range() appends 1.5s of silence internally and then
# needs >= 3.0s total for its 3s analysis block — so the caller-supplied
# signal must be at least 1.5s.
_MIN_INPUT_SECONDS = 1.5


def _measure(input: LoudnessRangeInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, _MIN_INPUT_SECONDS, "MeasureLoudnessRange")
    lra, measurable = _loudness_range(samples, rate, filter_class)
    return dict(lra=lra, measurable=measurable, filter_class_used=filter_class, error="")


def measure_loudness_range(ax: AxiomContext, input: LoudnessRangeInput) -> LoudnessRangeResult:
    """Measure Loudness Range (LRA) in LU, per EBU Tech 3342: the 95th minus
    10th percentile of the (absolute- and relative-gated) short-term loudness
    distribution — a single number summarizing how much a program's loudness
    varies over time (a compressed, uniform program has low LRA; a dynamic
    one has high LRA). Returns measurable=false (lra=0) when the signal is
    too quiet for any analysis block to clear the -70 LUFS absolute gate.
    Malformed, empty, non-finite, too-short (<1.5s), or too-many-channel
    (>5) audio returns a structured error rather than raising.
    """
    try:
        return LoudnessRangeResult(**_measure(input))
    except AudioError as e:
        return LoudnessRangeResult(error=str(e))
    except Exception as e:
        return LoudnessRangeResult(error=f"failed to measure loudness range: {e}")
