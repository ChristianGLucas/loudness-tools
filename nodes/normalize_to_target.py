import math

import numpy as np

from gen.messages_pb2 import NormalizeToTargetInput, NormalizeResult
from gen.axiom_context import AxiomContext
from gen.messages_pb2 import Audio

from nodes._audio_io import AudioError, decode_audio, encode_wav_pcm16, ensure_min_duration, resolve_filter_class
from nodes._loudness import MOMENTARY_BLOCK_SIZE, integrated_loudness


def _measure(input: NormalizeToTargetInput) -> dict:
    filter_class = resolve_filter_class(input.filter_class)
    samples, rate = decode_audio(input.audio)
    ensure_min_duration(samples, rate, MOMENTARY_BLOCK_SIZE, "NormalizeToTarget")

    input_lufs = integrated_loudness(samples, rate, filter_class)
    if not math.isfinite(input_lufs):
        raise AudioError(
            "audio is silent or too quiet to measure a finite integrated loudness (every "
            "analysis block is below the -70 LUFS absolute gate); cannot compute a normalization gain"
        )

    gain_db = input.target_lufs - input_lufs
    gain_linear = 10.0 ** (gain_db / 20.0)
    current_peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    clipping_risk = (current_peak * gain_linear) >= 1.0

    out = dict(
        input_lufs=input_lufs,
        gain_db=gain_db,
        output_lufs=input.target_lufs,
        clipping_risk=clipping_risk,
        filter_class_used=filter_class,
        error="",
    )
    if input.return_audio:
        gained = samples * gain_linear
        out["normalized_audio"] = Audio(data=encode_wav_pcm16(gained, rate), format="wav", sample_rate=rate)
    return out


def normalize_to_target(ax: AxiomContext, input: NormalizeToTargetInput) -> NormalizeResult:
    """Compute the gain (in dB) that takes a caller-supplied audio clip from
    its measured integrated loudness to a target LUFS value — e.g. -23.0 for
    EBU R128 broadcast delivery or -14.0 for common streaming platform
    targets. Optionally returns the gain-applied audio as 16-bit PCM WAV.
    Sets clipping_risk=true (informational only — the audio is never limited
    or clipped for you) when applying the computed gain would push the
    loudest sample to or above full scale. Malformed, empty, non-finite,
    too-short (<0.4s), too-many-channel (>5), or too-quiet-to-measure audio
    returns a structured error rather than raising.
    """
    try:
        return NormalizeResult(**_measure(input))
    except AudioError as e:
        return NormalizeResult(error=str(e))
    except Exception as e:
        return NormalizeResult(error=f"failed to normalize to target loudness: {e}")
