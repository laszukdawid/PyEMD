import unittest

import numpy as np

from PyEMD.utils import deduce_common_type, get_timeline, smallest_inclusive_dtype, unify_types


class MyTestCase(unittest.TestCase):
    def test_get_timeline_default_dtype(self):
        S = np.random.random(100)
        T = get_timeline(len(S))

        self.assertEqual(len(T), len(S), "Lengths must be equal")
        self.assertEqual(T.dtype, np.int64, "Default dtype is np.int64")
        self.assertEqual(T[-1], len(S) - 1, "Range is kept")

    def test_get_timeline_signal_dtype(self):
        S = np.random.random(100)
        T = get_timeline(len(S), dtype=S.dtype)

        self.assertEqual(len(T), len(S), "Lengths must be equal")
        self.assertEqual(T.dtype, S.dtype, "Dtypes must be equal")
        self.assertEqual(T[-1], len(S) - 1, "Range is kept")

    def test_get_timeline_does_not_overflow_int16(self):
        S = np.random.randint(100, size=(np.iinfo(np.int16).max + 10,), dtype=np.int16)
        T = get_timeline(len(S), dtype=S.dtype)

        self.assertGreater(len(S), np.iinfo(S.dtype).max, "Length of the signal is greater than its type max value")
        self.assertEqual(len(T), len(S), "Lengths must be equal")
        self.assertEqual(T[-1], len(S) - 1, "Range is kept")
        self.assertEqual(T.dtype, np.uint16, "UInt16 is the min type that matches requirements")

    def test_deduce_common_types(self):
        self.assertEqual(deduce_common_type(np.int16, np.int32), np.int32)
        self.assertEqual(deduce_common_type(np.int32, np.int16), np.int32)
        self.assertEqual(deduce_common_type(np.int32, np.int32), np.int32)
        self.assertEqual(deduce_common_type(np.float32, np.float64), np.float64)

    def test_unify_types(self):
        x = np.array([1, 2, 3], dtype=np.int16)
        y = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        x, y = unify_types(x, y)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(y.dtype, np.float32)

    def test_get_timeline_int8_overflow_promotes(self):
        T = get_timeline(300, dtype=np.int8)
        self.assertEqual(len(T), 300)
        self.assertEqual(T[-1], 299)
        self.assertEqual(T.dtype, np.uint16)

    def test_smallest_inclusive_dtype_integer_and_float_ranges(self):
        self.assertEqual(smallest_inclusive_dtype(np.int8, 300), np.uint16)
        self.assertEqual(smallest_inclusive_dtype(np.int16, 70000), np.uint32)
        self.assertEqual(smallest_inclusive_dtype(np.uint32, 2**33), np.uint64)
        with self.assertRaises(ValueError):
            smallest_inclusive_dtype(np.int64, np.iinfo(np.uint64).max)

        self.assertEqual(smallest_inclusive_dtype(np.float16, 1e5), np.float32)
        self.assertEqual(smallest_inclusive_dtype(np.float32, 1e40), np.float64)
        with self.assertRaises(ValueError):
            smallest_inclusive_dtype(np.float64, np.inf)

        with self.assertRaises(ValueError):
            smallest_inclusive_dtype(np.dtype(np.bool_), 1)

    def test_get_timeline_empty_and_negative(self):
        t0 = get_timeline(0)
        self.assertEqual(len(t0), 0)
        self.assertEqual(t0.dtype, np.int64)

        t0_f32 = get_timeline(0, dtype=np.float32)
        self.assertEqual(len(t0_f32), 0)
        self.assertEqual(t0_f32.dtype, np.float32)

        with self.assertRaises(ValueError):
            get_timeline(-1)

    def test_get_timeline_float16_precision_promotes_to_float32(self):
        """float16 loses unit-step integer precision past 2048 and must promote to float32."""
        for n in (3000, 3001):
            with self.subTest(n=n):
                T = get_timeline(n, dtype=np.float16)
                self.assertEqual(len(T), n)
                self.assertEqual(T.dtype, np.float32)
                self.assertEqual(T[-1], n - 1)
                self.assertTrue(np.all(np.diff(T) == 1.0))

        # EMD end-to-end on >2048-sample float16 signal must not fail _normalize_time
        from PyEMD import EMD

        t_sig = np.linspace(0, 1, 2500)
        S = (np.sin(20 * np.pi * t_sig) + 0.5 * np.cos(6 * np.pi * t_sig)).astype(np.float16)
        imfs = EMD().emd(S)
        self.assertEqual(imfs.shape[1], 2500)

    def test_smallest_inclusive_dtype_no_overflow_warning(self):
        with np.errstate(over="raise"):
            self.assertEqual(smallest_inclusive_dtype(np.float16, 1e5), np.float32)


if __name__ == "__main__":
    unittest.main()
