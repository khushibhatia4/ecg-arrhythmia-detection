import unittest

import numpy as np

from ecg import config as C
from ecg.signal_io import parse_samples


class ParseSamplesTests(unittest.TestCase):
    def test_selects_ecg_column_from_csv_header(self):
        rows = "\n".join(f"{i},{i / 10}" for i in range(C.WINDOW_SIZE))
        raw = f"sample_id,ecg\n{rows}".encode()

        signal = parse_samples(raw)

        self.assertEqual(signal.shape, (C.WINDOW_SIZE,))
        np.testing.assert_allclose(signal[:3], [0.0, 0.1, 0.2])

    def test_rejects_ambiguous_signal_columns(self):
        rows = "\n".join(f"{i},{i},{i}" for i in range(C.WINDOW_SIZE))
        raw = f"id,lead_a,lead_b\n{rows}".encode()

        with self.assertRaisesRegex(ValueError, "exactly one ECG signal column"):
            parse_samples(raw)


if __name__ == "__main__":
    unittest.main()
