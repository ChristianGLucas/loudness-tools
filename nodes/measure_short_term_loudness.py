from gen.messages_pb2 import ShortTermLoudnessInput, LoudnessSeriesResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, decode_audio, ensure_min_duration, resolve_filter_class
from nodes._loudness import SHORT_TERM_BLOCK_SIZE, SHORT_TERM_OVERLAP, blockwise_series


def _measure(input: ShortTermLoudnessInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, SHORT_TERM_BLOCK_SIZE, "MeasureShortTermLoudness")
    values, times = blockwise_series(samples, rate, filter_class, SHORT_TERM_BLOCK_SIZE, SHORT_TERM_OVERLAP)
    return dict(
        lufs_values=values,
        time_seconds=times,
        count=len(values),
        filter_class_used=filter_class,
        error="",
    )


def measure_short_term_loudness(ax: AxiomContext, input: ShortTermLoudnessInput) -> LoudnessSeriesResult:
    """Measure short-term loudness (EBU R128 "S") — the ungated BS.1770
    loudness of a sliding 3-second window, sampled roughly every 100ms (97%
    overlap, matching the block/refresh rate EBU Tech 3342 uses to build its
    own loudness-range distribution), across the whole clip. Useful for
    tracking loudness trends over a program without the single-value gating
    MeasureIntegratedLoudness applies. Malformed, empty, non-finite,
    too-short (<3s), or too-many-channel (>5) audio returns a structured
    error rather than raising.
    """
    try:
        return LoudnessSeriesResult(**_measure(input))
    except AudioError as e:
        return LoudnessSeriesResult(error=str(e))
    except Exception as e:
        return LoudnessSeriesResult(error=f"failed to measure short-term loudness: {e}")
