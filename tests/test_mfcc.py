"""Real installed MFCC entrypoint exercised on invented non-speech samples."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from python_speech_features import delta, mfcc
from scipy.io import wavfile
from sklearn import preprocessing

from voicenet.feature_extraction import MFCC


class MFCCTests(unittest.TestCase):
    def write(self, directory, rate, samples):
        path = Path(directory) / "invented-samples.wav"
        wavfile.write(path, rate, samples)
        return path

    def test_feature_shape_finite_and_retained_algorithm_on_invented_noise(self):
        for rate in (8000, 16000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as d:
                signal = np.random.default_rng(42).integers(
                    -1000, 1001, size=rate // 4, dtype=np.int16)
                path = self.write(d, rate, signal)
                actual = MFCC(path)
                expected_frames = 1 + math.ceil((signal.size - round(rate * .025)) / round(rate * .01))
                self.assertEqual(actual.shape, (expected_frames, 39))
                self.assertTrue(np.isfinite(actual).all())
                # The original MFCC call graph on the same artificial input.
                original = preprocessing.scale(mfcc(signal, rate, lowfreq=0))
                first = delta(original, 2)
                second = delta(first, 2)
                np.testing.assert_allclose(actual, np.hstack((original, first, second)), atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual[:, :13].mean(axis=0), np.zeros(13), atol=1e-7)
                np.testing.assert_allclose(MFCC(str(path)), actual, atol=1e-12, rtol=0)

    def test_silence_finite_and_zero_deltas(self):
        with tempfile.TemporaryDirectory() as d:
            value = MFCC(self.write(d, 8000, np.zeros(800, dtype=np.int16)))
            self.assertEqual(value.shape[1], 39)
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_allclose(value, 0, atol=1e-8)

    def test_exactly_one_frame_and_normalized_float_wav(self):
        with tempfile.TemporaryDirectory() as d:
            signal = np.random.default_rng(19).uniform(-.1, .1, size=400).astype(np.float32)
            value = MFCC(self.write(d, 16000, signal))
            self.assertEqual(value.shape, (1, 39))
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_allclose(value, 0, atol=1e-8)

    def test_rejects_unsupported_inputs(self):
        for rate, samples in (
            (44100, np.zeros(4410, dtype=np.int16)),
            (16000, np.zeros((1600, 2), dtype=np.int16)),
            (8000, np.zeros(199, dtype=np.int16)),
            (8000, np.full(800, np.nan, dtype=np.float32)),
            (16000, np.full(1600, 2., dtype=np.float32)),
        ):
            with self.subTest(rate=rate, shape=samples.shape), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    MFCC(self.write(d, rate, samples))

    def test_corrupt_wav_refused(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "invalid.wav"
            file.write_bytes(b"not a wav file")
            with self.assertRaises((ValueError, EOFError)):
                MFCC(file)
