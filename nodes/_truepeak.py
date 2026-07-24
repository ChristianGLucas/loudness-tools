"""True-peak / sample-peak helper for christiangeorgelucas/loudness-tools.

Not a node — shared helper. Estimates the ITU-R BS.1770-4 Annex 2 "true peak"
(the peak of the underlying continuous-time waveform, which can exceed the
peak of the discrete samples between sample instants) via polyphase
oversampling (scipy.signal.resample_poly) followed by a max-absolute scan.
This is a composition of a battle-tested resampling library, not a from-
scratch reimplementation of Annex 2's specific interpolation filter — see the
TruePeakResult message doc for the accuracy caveat that follows from that.
"""

import numpy as np
from scipy.signal import resample_poly

# A silent (all-zero) channel has no defined dB peak (-inf); report this
# floor instead so output stays a finite, JSON-safe double.
_SILENCE_FLOOR_DB = -300.0

_VALID_OVERSAMPLE_FACTORS = (2, 4, 8, 16)
DEFAULT_OVERSAMPLE_FACTOR = 4


def _amplitude_to_db(amplitude: float) -> float:
    if amplitude <= 0.0:
        return _SILENCE_FLOOR_DB
    return float(20.0 * np.log10(amplitude))


def resolve_oversample_factor(requested: int) -> int:
    factor = requested if requested else DEFAULT_OVERSAMPLE_FACTOR
    if factor not in _VALID_OVERSAMPLE_FACTORS:
        from nodes._audio_io import AudioError

        raise AudioError(
            f"oversample_factor must be one of {_VALID_OVERSAMPLE_FACTORS} (or 0 for the default "
            f"{DEFAULT_OVERSAMPLE_FACTOR}); got {requested}"
        )
    return factor


def measure_peaks(samples: np.ndarray, oversample_factor: int) -> tuple[list[float], list[float]]:
    """Return (true_peak_dbtp_per_channel, sample_peak_dbfs_per_channel)."""
    mono = samples.ndim == 1
    channels = [samples] if mono else [samples[:, c] for c in range(samples.shape[1])]

    true_peaks = []
    sample_peaks = []
    for ch in channels:
        sample_peaks.append(_amplitude_to_db(float(np.max(np.abs(ch))) if ch.size else 0.0))
        oversampled = resample_poly(ch, up=oversample_factor, down=1)
        true_peaks.append(_amplitude_to_db(float(np.max(np.abs(oversampled))) if oversampled.size else 0.0))

    return true_peaks, sample_peaks
