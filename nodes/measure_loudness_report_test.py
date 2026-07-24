import math

import numpy as np

from gen.messages_pb2 import (
    LoudnessReportInput,
    LoudnessReportResult,
    IntegratedLoudnessInput,
    LoudnessRangeInput,
    TruePeakInput,
)
from gen.messages_pb2 import Audio
from nodes.measure_loudness_report import measure_loudness_report
from nodes.measure_integrated_loudness import measure_integrated_loudness
from nodes.measure_loudness_range import measure_loudness_range
from nodes.measure_true_peak import measure_true_peak
from nodes._test_helpers import sine, wav_audio

RATE = 48000


class _TestContext:
    class _Logger:
        def debug(self, msg: str, **attrs) -> None: pass
        def info(self, msg: str, **attrs) -> None: pass
        def warn(self, msg: str, **attrs) -> None: pass
        def error(self, msg: str, **attrs) -> None: pass

    def __init__(self) -> None:
        self.log = self._Logger()


def test_measure_loudness_report_golden():
    ax = _TestContext()
    samples = sine(0.3, 1000.0, 4.0, RATE)
    result = measure_loudness_report(ax, LoudnessReportInput(audio=wav_audio(samples, RATE)))
    assert isinstance(result, LoudnessReportResult)
    assert result.error == ""
    assert result.channels == 1
    assert math.isclose(result.duration_seconds, 4.0, abs_tol=1e-3)
    assert result.filter_class_used == "K-weighting"
    assert result.lra_measurable is True


def test_measure_loudness_report_matches_individual_nodes():
    """INDEPENDENT ORACLE (cross-check): each field in the combined report
    must agree with the SAME metric computed by its own dedicated node on
    identical input — verifying the report's assembly logic didn't
    transpose or miscompute a field, not merely that some number came out.
    """
    ax = _TestContext()
    samples = sine(0.3, 1000.0, 4.0, RATE)
    audio = wav_audio(samples, RATE)

    report = measure_loudness_report(ax, LoudnessReportInput(audio=audio))
    integrated = measure_integrated_loudness(ax, IntegratedLoudnessInput(audio=audio))
    lra = measure_loudness_range(ax, LoudnessRangeInput(audio=audio))
    peak = measure_true_peak(ax, TruePeakInput(audio=audio))

    assert report.error == integrated.error == lra.error == peak.error == ""
    assert math.isclose(report.integrated_lufs, integrated.lufs, abs_tol=1e-9)
    assert math.isclose(report.loudness_range_lra, lra.lra, abs_tol=1e-9)
    assert report.lra_measurable == lra.measurable
    assert math.isclose(report.max_true_peak_dbtp, peak.max_true_peak_dbtp, abs_tol=1e-9)
    assert math.isclose(report.max_sample_peak_dbfs, peak.max_sample_peak_dbfs, abs_tol=1e-9)


def test_measure_loudness_report_fully_silent_signal_errors():
    """A fully digitally-silent clip has no finite integrated loudness (every
    block is below the -70 LUFS absolute gate), so the whole report — which
    always includes integrated loudness — is a structured error, not a
    partial result. (Contrast with MeasureLoudnessRange alone, which has a
    natural measurable=false/lra=0 partial result for the same input.)"""
    ax = _TestContext()
    silent = np.zeros(int(RATE * 3))
    result = measure_loudness_report(ax, LoudnessReportInput(audio=wav_audio(silent, RATE)))
    assert result.error != ""


def test_measure_loudness_report_error_too_short():
    ax = _TestContext()
    samples = sine(0.5, 1000.0, 0.5, RATE)  # 0.5s < the 1.5s minimum
    result = measure_loudness_report(ax, LoudnessReportInput(audio=wav_audio(samples, RATE)))
    assert result.error != ""


def test_measure_loudness_report_error_empty_audio():
    ax = _TestContext()
    result = measure_loudness_report(ax, LoudnessReportInput(audio=Audio(data=b"", format="wav")))
    assert result.error != ""
