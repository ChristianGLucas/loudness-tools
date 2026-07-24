from gen.messages_pb2 import MomentaryLoudnessInput, LoudnessSeriesResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, decode_audio, ensure_min_duration, resolve_filter_class
from nodes._loudness import MOMENTARY_BLOCK_SIZE, MOMENTARY_OVERLAP, blockwise_series


def _measure(input: MomentaryLoudnessInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, MOMENTARY_BLOCK_SIZE, "MeasureMomentaryLoudness")
    values, times = blockwise_series(samples, rate, filter_class, MOMENTARY_BLOCK_SIZE, MOMENTARY_OVERLAP)
    return dict(
        lufs_values=values,
        time_seconds=times,
        count=len(values),
        filter_class_used=filter_class,
        error="",
    )


def measure_momentary_loudness(ax: AxiomContext, input: MomentaryLoudnessInput) -> LoudnessSeriesResult:
    """Measure momentary loudness (EBU R128 "M") — the ungated BS.1770 loudness
    of a sliding 400ms window, refreshed every 100ms (75% overlap), across the
    whole clip. Unlike MeasureIntegratedLoudness this is NOT gated to a single
    value: it returns the full time series, useful for spotting loud moments
    or driving a loudness meter display. Malformed, empty, non-finite,
    too-short (<0.4s), or too-many-channel (>5) audio returns a structured
    error rather than raising.
    """
    try:
        return LoudnessSeriesResult(**_measure(input))
    except AudioError as e:
        return LoudnessSeriesResult(error=str(e))
    except Exception as e:
        return LoudnessSeriesResult(error=f"failed to measure momentary loudness: {e}")
