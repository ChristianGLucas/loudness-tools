import math

from gen.messages_pb2 import IntegratedLoudnessInput, IntegratedLoudnessResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, channel_count, decode_audio, ensure_min_duration, resolve_filter_class
from nodes._loudness import MOMENTARY_BLOCK_SIZE, integrated_loudness


def _measure(input: IntegratedLoudnessInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, MOMENTARY_BLOCK_SIZE, "MeasureIntegratedLoudness")
    lufs = integrated_loudness(samples, rate, filter_class)
    if not math.isfinite(lufs):
        raise AudioError(
            "audio is silent or too quiet to measure a finite integrated loudness (every "
            "analysis block is below the -70 LUFS absolute gate)"
        )
    return dict(
        lufs=lufs,
        channels=channel_count(samples),
        duration_seconds=samples.shape[0] / float(rate),
        filter_class_used=filter_class,
        error="",
    )


def measure_integrated_loudness(ax: AxiomContext, input: IntegratedLoudnessInput) -> IntegratedLoudnessResult:
    """Measure the whole-signal integrated (gated) loudness in LUFS, per
    ITU-R BS.1770-4: frequency-weight the signal (K-weighting by default, or
    DeMan), compute mean-square power over 400ms blocks at 75% overlap, then
    apply the standard's two-stage absolute (-70 LUFS) and relative (-10 LU)
    gating before the final loudness value. This is the metric EBU R128 /
    streaming loudness targets (e.g. -23 LUFS, -14 LUFS) are measured against.
    Malformed, empty, non-finite, too-short (<0.4s), or too-many-channel
    (>5) audio returns a structured error rather than raising.
    """
    try:
        return IntegratedLoudnessResult(**_measure(input))
    except AudioError as e:
        return IntegratedLoudnessResult(error=str(e))
    except Exception as e:  # pyloudnorm/numpy/scipy can raise on edge-case input
        return IntegratedLoudnessResult(error=f"failed to measure integrated loudness: {e}")
