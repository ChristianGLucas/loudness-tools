from gen.messages_pb2 import TruePeakInput, TruePeakResult
from gen.axiom_context import AxiomContext

from nodes._audio_io import AudioError, channel_count, decode_audio
from nodes._truepeak import measure_peaks, resolve_oversample_factor


def _measure(input: TruePeakInput) -> dict:
    samples, rate = decode_audio(input.audio)
    factor = resolve_oversample_factor(input.oversample_factor)
    true_peaks, sample_peaks = measure_peaks(samples, factor)
    return dict(
        true_peak_dbtp=true_peaks,
        max_true_peak_dbtp=max(true_peaks),
        sample_peak_dbfs=sample_peaks,
        max_sample_peak_dbfs=max(sample_peaks),
        channels=channel_count(samples),
        oversample_factor_used=factor,
        error="",
    )


def measure_true_peak(ax: AxiomContext, input: TruePeakInput) -> TruePeakResult:
    """Estimate true peak in dBTP, per ITU-R BS.1770-4 Annex 2: oversample the
    signal (4x by default) and scan for the maximum absolute inter-sample
    value, which can exceed the plain sample peak (also returned, in dBFS)
    for signals with energy near the Nyquist frequency. Broadcast delivery
    specs commonly cap this at -1 or -2 dBTP to guarantee no downstream D/A
    converter or lossy codec clips. This is an oversampling-based ESTIMATE,
    not a bit-exact implementation of Annex 2's specified interpolation
    filter — see the output message's documentation for the accuracy caveat.
    Malformed, empty, non-finite, or too-many-channel (>5) audio returns a
    structured error rather than raising.
    """
    try:
        return TruePeakResult(**_measure(input))
    except AudioError as e:
        return TruePeakResult(error=str(e))
    except Exception as e:
        return TruePeakResult(error=f"failed to measure true peak: {e}")
