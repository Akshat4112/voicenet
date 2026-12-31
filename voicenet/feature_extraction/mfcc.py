"""Local, trusted-source mono WAV feature extraction.

This narrow supported path does not classify speakers or load models.
"""
from os import PathLike

import numpy as np
from python_speech_features import delta, mfcc
from scipy.io import wavfile
from sklearn import preprocessing


def MFCC(filename: str | PathLike) -> np.ndarray:
    """Extract 13 MFCCs, scaled coefficients and their first/second deltas.

    Supports trusted local mono 8 or 16 kHz integer PCM or normalized
    finite float WAV of at least one 25 ms frame. No resampling, prediction,
    model download, or external data access. Original frame/delta/scaling
    settings are preserved for this supported subset.
    """
    rate, signal = wavfile.read(filename)
    if rate not in (8000, 16000):
        raise ValueError("supported sample rates are 8000 and 16000 Hz")
    if signal.ndim != 1 or signal.dtype.kind not in "iuf":
        raise ValueError("expected mono numeric WAV")
    if signal.size < round(rate * 0.025):
        raise ValueError("expected at least one 25 ms frame")
    if not np.isfinite(signal).all():
        raise ValueError("expected finite samples")
    if signal.dtype.kind == "f" and np.max(np.abs(signal)) > 1:
        raise ValueError("floating WAV samples must be normalized")
    coefficients = preprocessing.scale(mfcc(signal, rate, lowfreq=0))
    deltas = delta(coefficients, 2)
    double_deltas = delta(deltas, 2)
    result = np.hstack((coefficients, deltas, double_deltas))
    if result.ndim != 2 or result.shape[1] != 39 or not np.isfinite(result).all():
        raise ValueError("invalid MFCC feature result")
    return result
