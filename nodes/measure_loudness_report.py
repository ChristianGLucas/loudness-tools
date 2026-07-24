import math

from gen.messages_pb2 import LoudnessReportInput, LoudnessReportResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, channel_count, decode_audio, ensure_min_duration, resolve_filter_class
from nodes._loudness import integrated_loudness, loudness_range as _loudness_range
from nodes._truepeak import DEFAULT_OVERSAMPLE_FACTOR, measure_peaks

# The report combines integrated loudness + LRA + true/sample peak in one
# call; LRA is the most demanding metric (needs >=1.5s — see
# measure_loudness_range.py), so that is this node's minimum too.
_MIN_INPUT_SECONDS = 1.5


def _measure(input: LoudnessReportInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, _MIN_INPUT_SECONDS, "MeasureLoudnessReport")

    integrated = integrated_loudness(samples, rate, filter_class)
    if not math.isfinite(integrated):
        raise AudioError(
            "audio is silent or too quiet to measure a finite integrated loudness (every "
            "analysis block is below the -70 LUFS absolute gate); cannot produce a loudness report"
        )
    lra, measurable = _loudness_range(samples, rate, filter_class)
    true_peaks, sample_peaks = measure_peaks(samples, DEFAULT_OVERSAMPLE_FACTOR)

    return dict(
        integrated_lufs=integrated,
        loudness_range_lra=lra,
        lra_measurable=measurable,
        max_true_peak_dbtp=max(true_peaks),
        max_sample_peak_dbfs=max(sample_peaks),
        channels=channel_count(samples),
        duration_seconds=samples.shape[0] / float(rate),
        filter_class_used=filter_class,
        error="",
    )


def measure_loudness_report(ax: AxiomContext, input: LoudnessReportInput) -> LoudnessReportResult:
    """Measure the full broadcast-delivery loudness picture in one call:
    integrated loudness (LUFS), loudness range (LRA), and true/sample peak
    (dBTP/dBFS) — the combination most delivery specs (EBU R128, streaming
    platform loudness targets) check against, without invoking
    MeasureIntegratedLoudness / MeasureLoudnessRange / MeasureTruePeak
    separately. loudness_range_lra is 0 with lra_measurable=false when the
    signal is too quiet for LRA's absolute gate. True peak uses the default
    4x oversampling factor (see MeasureTruePeak for a configurable version).
    Malformed, empty, non-finite, too-short (<1.5s), or too-many-channel
    (>5) audio returns a structured error rather than raising.
    """
    try:
        return LoudnessReportResult(**_measure(input))
    except AudioError as e:
        return LoudnessReportResult(error=str(e))
    except Exception as e:
        return LoudnessReportResult(error=f"failed to measure loudness report: {e}")
