"""Regression tests for quantization.py.

The original notebook implementation cast to int8 (range -128..127)
while its scale assumed 255 levels, ignored min_range as an offset,
truncated instead of rounding, and never saturated: 0.75 quantized on
[0, 1] became code -65 and reconstructed to about -0.255.
"""

import unittest

import numpy as np

from quantization import quantize, quantization_error_stats, to_float


class TestQuantize(unittest.TestCase):
    def test_codes_are_uint8_and_cover_full_range(self):
        codes = quantize(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 0, 1)
        self.assertEqual(codes.dtype, np.uint8)
        # 0.75 and 1.0 used to overflow int8 to -65 and -1.
        np.testing.assert_array_equal(codes, [0, 64, 128, 191, 255])

    def test_endpoints_reconstruct_exactly(self):
        for lo, hi in [(0, 1), (-1, 1), (100, 101), (-2.93, 3.24)]:
            recon = to_float(quantize(np.array([lo, hi], dtype=float), lo, hi), lo, hi)
            np.testing.assert_allclose(recon, [lo, hi], atol=1e-6)

    def test_min_range_is_an_offset(self):
        # 100 on [100, 101] used to reconstruct to about -0.392.
        codes = quantize(np.array([100.0, 100.5, 101.0]), 100, 101)
        np.testing.assert_array_equal(codes, [0, 128, 255])
        np.testing.assert_allclose(
            to_float(codes, 100, 101), [100.0, 100.502, 101.0], atol=1e-3)

    def test_out_of_range_values_saturate_instead_of_wrapping(self):
        # 2.0 on [0, 1] used to wrap to code -2 (reconstructed -0.0078).
        codes = quantize(np.array([-5.0, 2.0]), 0, 1)
        np.testing.assert_array_equal(codes, [0, 255])
        np.testing.assert_allclose(to_float(codes, 0, 1), [0.0, 1.0], atol=1e-7)

    def test_rounds_to_nearest_instead_of_truncating(self):
        scale = 1 / 255
        # 0.6 step above 0 must round up to code 1 (truncation gave 0).
        self.assertEqual(int(quantize(np.array([0.6 * scale]), 0, 1)[0]), 1)
        self.assertEqual(int(quantize(np.array([0.4 * scale]), 0, 1)[0]), 0)

    def test_max_error_is_half_a_step_inside_range(self):
        rng = np.random.default_rng(42)
        for lo, hi in [(0, 1), (-1, 1), (100, 101)]:
            values = rng.uniform(lo, hi, 10_000)
            recon = to_float(quantize(values, lo, hi), lo, hi)
            self.assertLessEqual(np.abs(values - recon).max(),
                                 (hi - lo) / 255 / 2 + 1e-5)  # + float32 rounding

    def test_situation_1bis_error_is_now_small(self):
        # Notebook situation 1bis reported mean error 0.519955 on [0, 1]
        # because of the int8 overflow; a correct 8-bit scheme gives
        # roughly scale / 4 = 0.00098 on uniform data.
        np.random.seed(42)
        np.random.uniform(0, 0.5, 1000)  # situation 1, as in the notebook
        values = np.random.uniform(0, 1, 1000)
        mean_err, _ = quantization_error_stats(values, 0, 1)
        self.assertLess(mean_err, 0.002)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            quantize(np.array([0.5]), 1, 1)
        with self.assertRaises(ValueError):
            quantize(np.array([np.nan]), 0, 1)
        with self.assertRaises(ValueError):
            to_float(np.array([256]), 0, 1)
        with self.assertRaises(ValueError):
            to_float(np.array([-1]), 0, 1)


if __name__ == "__main__":
    unittest.main()
