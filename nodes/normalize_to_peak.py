import numpy as np

from gen.messages_pb2 import NormalizeToPeakInput, PeakNormalizeResult
from gen.axiom_context import AxiomContext
from gen.messages_pb2 import Audio

from nodes._audio_io import AudioError, decode_audio, encode_wav_pcm16


def _measure(input: NormalizeToPeakInput) -> dict:
    samples, rate = decode_audio(input.audio)
    current_peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if current_peak <= 0.0:
        raise AudioError("audio is silent (all-zero samples); cannot compute a peak-normalization gain")

    input_peak_dbfs = float(20.0 * np.log10(current_peak))
    gain_db = input.target_peak_dbfs - input_peak_dbfs
    gain_linear = 10.0 ** (gain_db / 20.0)

    out = dict(
        input_peak_dbfs=input_peak_dbfs,
        gain_db=gain_db,
        output_peak_dbfs=input.target_peak_dbfs,
        error="",
    )
    if input.return_audio:
        gained = samples * gain_linear
        out["normalized_audio"] = Audio(data=encode_wav_pcm16(gained, rate), format="wav", sample_rate=rate)
    return out


def normalize_to_peak(ax: AxiomContext, input: NormalizeToPeakInput) -> PeakNormalizeResult:
    """Compute the gain (in dB) that scales a caller-supplied audio clip's
    current sample peak to a target peak in dBFS — e.g. -1.0 for a common
    -1 dBFS safety margin before a downstream loudness or true-peak pass.
    This is plain linear peak normalization, distinct from LUFS-based
    loudness normalization (see NormalizeToTarget) — useful for gain-staging
    headroom rather than perceived loudness. Optionally returns the
    gain-applied audio as 16-bit PCM WAV. Malformed, empty, non-finite,
    or all-silent audio returns a structured error rather than raising.
    """
    try:
        return PeakNormalizeResult(**_measure(input))
    except AudioError as e:
        return PeakNormalizeResult(error=str(e))
    except Exception as e:
        return PeakNormalizeResult(error=f"failed to normalize to peak: {e}")
