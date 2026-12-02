import unittest

import numpy as np

from ecg.inference import detect_rpeaks


class DetectRPeaksTests(unittest.TestCase):
    def test_does_not_count_t_waves_as_separate_beats(self):
        sample_rate = 360
        signal = np.zeros(3 * sample_rate, dtype=np.float64)
        r_peaks = (int(0.5 * sample_rate), int(1.3 * sample_rate), int(2.1 * sample_rate))
        for peak in r_peaks:
            signal[peak] = 5.0
            signal[peak + int(0.25 * sample_rate)] = 2.0

        detected = detect_rpeaks(signal, sample_rate)

        np.testing.assert_array_equal(detected, r_peaks)


if __name__ == "__main__":
    unittest.main()
