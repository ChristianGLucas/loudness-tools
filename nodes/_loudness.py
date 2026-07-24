"""pyloudnorm.Meter helpers shared across christiangeorgelucas/loudness-tools nodes.

Not a node — shared helper. Every function here is a thin, honest wrapper
around pyloudnorm (ITU-R BS.1770-4 / EBU R128), never a reimplementation of
its gating/filtering math.
"""

import numpy as np
import pyloudnorm as pyln

# EBU R128 momentary loudness: 400ms analysis block, refreshed every 100ms
# (75% overlap) — pyloudnorm's own default Meter block_size/overlap.
MOMENTARY_BLOCK_SIZE = 0.400
MOMENTARY_OVERLAP = 0.75

# EBU Tech 3342 short-term loudness series: 3s analysis block at a ~100ms
# refresh rate (97% overlap) — the same block size/overlap pyloudnorm uses
# internally for its own loudness_range() short-term series.
SHORT_TERM_BLOCK_SIZE = 3.0
SHORT_TERM_OVERLAP = 0.97


def make_meter(rate: int, filter_class: str, block_size: float = 0.400, overlap: float = 0.75) -> pyln.Meter:
    return pyln.Meter(rate, filter_class=filter_class, block_size=block_size, overlap=overlap)


def integrated_loudness(samples: np.ndarray, rate: int, filter_class: str) -> float:
    meter = make_meter(rate, filter_class)
    return float(meter.integrated_loudness(samples.copy()))


def blockwise_series(
    samples: np.ndarray, rate: int, filter_class: str, block_size: float, overlap: float
) -> tuple[list[float], list[float]]:
    """Run the gating pipeline at the given block size/overlap and return the
    UNGATED per-block loudness series pyloudnorm computes internally (exposed
    as `Meter.blockwise_loudness` as a side effect of integrated_loudness()),
    plus each block's center time in seconds."""
    meter = make_meter(rate, filter_class, block_size=block_size, overlap=overlap)
    meter.integrated_loudness(samples.copy())
    values = [float(v) for v in meter.blockwise_loudness]
    step = block_size * (1.0 - overlap)
    times = [float(j * step + block_size / 2.0) for j in range(len(values))]
    return values, times


def loudness_range(samples: np.ndarray, rate: int, filter_class: str) -> tuple[float, bool]:
    """Returns (lra, measurable). measurable=False (lra=0.0) when the signal
    is too quiet for any block to clear the -70 LUFS absolute gate (pyloudnorm
    returns NaN in that case)."""
    meter = make_meter(rate, filter_class)
    lra = meter.loudness_range(samples.copy())
    if lra is None or (isinstance(lra, float) and np.isnan(lra)):
        return 0.0, False
    return float(lra), True
