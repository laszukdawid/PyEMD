#!/usr/bin/python
# Coding: UTF-8

import unittest

import numpy as np

from PyEMD import EMD


class ExtremaTest(unittest.TestCase):
    def test_incorrectExtremaDetectionSetup(self):
        extrema_detection = "bubble_gum"

        # Sanity check
        emd = EMD()
        self.assertFalse(emd.extrema_detection == extrema_detection)

        # Assign incorrect extrema_detection
        emd.extrema_detection = extrema_detection
        self.assertTrue(emd.extrema_detection == extrema_detection)

        T = np.arange(10)
        S = np.sin(T)
        max_pos, max_val = np.random.random((2, 3))
        min_pos, min_val = np.random.random((2, 3))

        # Check for Exception
        with self.assertRaises(ValueError):
            emd.prepare_points(T, S, max_pos, max_val, min_pos, min_val)

    def test_wrong_extrema_detection_type(self):
        emd = EMD()
        emd.extrema_detection = "very_complicated"

        t = np.arange(10)
        s = np.array([-1, 0, 1, 0, -1, 0, 3, 0, -9, 0])

        with self.assertRaises(ValueError):
            emd.find_extrema(t, s)

    def test_find_extrema_simple(self):
        """Simple test for extrema."""
        emd = EMD()
        emd.extrema_detection = "simple"

        t = np.arange(10)
        s = np.array([-1, 0, 1, 0, -1, 0, 3, 0, -9, 0])
        expMaxPos = [2, 6]
        expMaxVal = [1, 3]
        expMinPos = [4, 8]
        expMinVal = [-1, -9]
        expZeros = t[s == 0]

        maxPos, maxVal, minPos, minVal, nz = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), expMaxPos)
        self.assertEqual(maxVal.tolist(), expMaxVal)
        self.assertEqual(minPos.tolist(), expMinPos)
        self.assertEqual(minVal.tolist(), expMinVal)
        self.assertEqual(nz.tolist(), expZeros.tolist())

    def test_simple_integer_extrema(self):
        # Both differences and their products can overflow at PCM amplitudes.
        s = np.array([-30000, 30000, -30000, -30000, 30000, -30000], dtype=np.int16)
        t = np.arange(s.size)
        maxima, _, minima, _, crossings = EMD().find_extrema(t, s)
        np.testing.assert_array_equal(maxima, [1, 4])
        np.testing.assert_array_equal(minima, [2])
        np.testing.assert_array_equal(crossings, [0, 1, 3, 4])

    def test_simple_unsigned_extrema(self):
        s = np.array([250, 10, 20, 20, 0], dtype=np.uint8)
        maxima, _, minima, _, crossings = EMD().find_extrema(np.arange(s.size), s)
        np.testing.assert_array_equal(maxima, [2])
        np.testing.assert_array_equal(minima, [1])
        np.testing.assert_array_equal(crossings, [4])

    def test_small_amplitude_crossings(self):
        s = np.array([-1e-200, 1e-200, -1e-200])
        for method in ("simple", "parabol"):
            with self.subTest(method=method), np.errstate(under="raise"):
                emd = EMD(extrema_detection=method)
                maxima, _, _, _, crossings = emd.find_extrema(np.arange(s.size, dtype=float), s)
                np.testing.assert_allclose(maxima, [1])
                np.testing.assert_array_equal(crossings, [0, 1])

    def test_large_amplitude_and_wide_integer_extrema_no_overflow(self):
        # Large float amplitudes must not trigger multiply overflow warnings.
        s_large = np.array([-1e200, 1e200, -1e200])
        with np.errstate(over="raise"):
            maxima, _, minima, _, crossings = EMD().find_extrema(np.arange(s_large.size, dtype=float), s_large)
        np.testing.assert_array_equal(maxima, [1.0])
        np.testing.assert_array_equal(minima, [])
        np.testing.assert_array_equal(crossings, [0, 1])

        s_i64 = np.array([-5 * 10**18, 5 * 10**18, -5 * 10**18], dtype=np.int64)
        maxima, _, minima, _, crossings = EMD().find_extrema(np.arange(s_i64.size), s_i64)
        np.testing.assert_array_equal(maxima, [1])
        np.testing.assert_array_equal(minima, [])
        np.testing.assert_array_equal(crossings, [0, 1])

        s_u64 = np.array([10**19, 0, 10**19, 10**19, 0], dtype=np.uint64)
        maxima, _, minima, _, crossings = EMD().find_extrema(np.arange(s_u64.size), s_u64)
        np.testing.assert_array_equal(maxima, [2])
        np.testing.assert_array_equal(minima, [1])
        np.testing.assert_array_equal(crossings, [1, 4])

    def test_low_precision_small_amplitude_emd(self):
        for dtype, amp in ((np.float16, 1e-3), (np.float32, 1e-23)):
            with self.subTest(dtype=dtype.__name__):
                t = np.linspace(0, 1, 100, dtype=dtype)
                s = (amp * (np.sin(10 * np.pi * t) + 0.5 * np.cos(4 * np.pi * t))).astype(dtype)
                emd = EMD(range_thr=0.0, total_power_thr=0.0, FIXE=2)
                maxima, _, minima, _, crossings = emd.find_extrema(t, s)
                self.assertGreater(len(maxima), 2)
                self.assertGreater(len(minima), 2)
                self.assertGreater(len(crossings), 4)
                imfs = emd(s, t, max_imf=2)
                self.assertGreaterEqual(imfs.shape[0], 2)
                self.assertEqual(imfs.dtype, dtype)

    def test_extrema_nan_inf_and_signed_zero_handling(self):
        # NaN must not create spurious crossings or extrema via the fast path,
        # and crossing indices stay integer when no consecutive zero-run occurs.
        s_nan = np.array([-1.0, np.nan, 1.0, -1.0, 2.0, -1.0])
        t_nan = np.arange(s_nan.size, dtype=float)
        for method in ("simple", "parabol"):
            with self.subTest(case="nan_gap", method=method):
                maxima, _, minima, _, crossings = EMD(extrema_detection=method).find_extrema(t_nan, s_nan)
                np.testing.assert_array_equal(crossings, [2, 3, 4])
                self.assertTrue(np.issubdtype(crossings.dtype, np.integer))
                if method == "simple":
                    np.testing.assert_array_equal(maxima, [4.0])
                    np.testing.assert_array_equal(minima, [3.0])

        # Infinite plateaus avoid inf - inf = nan and still resolve to their midpoint.
        s_inf = np.array([0.0, np.inf, np.inf, 0.0, -np.inf, -np.inf, 0.0])
        maxima, _, minima, _, crossings = EMD().find_extrema(np.arange(s_inf.size, dtype=float), s_inf)
        np.testing.assert_array_equal(maxima, [2.0])
        np.testing.assert_array_equal(minima, [4.0])
        np.testing.assert_array_equal(crossings, [0, 3, 6])
        self.assertTrue(np.issubdtype(crossings.dtype, np.integer))

        # Signed -0.0 and NaN gaps across both detectors: integer dtype without a zero-run,
        # floating-point ties-to-even midpoints when a consecutive zero-run is present.
        s_single_zero = np.array([-1.0, np.nan, 1.0, -0.0, -1.0])
        s_zero_even_up = np.array([1.0, -0.0, 0.0, -1.0])
        s_combo = np.array([-1.0, np.nan, 1.0, -1.0, -0.0, 0.0, 1.0])
        for method in ("simple", "parabol"):
            emd = EMD(extrema_detection=method)
            with self.subTest(case="single_signed_zero", method=method):
                _, _, _, _, crossings = emd.find_extrema(np.arange(s_single_zero.size, dtype=float), s_single_zero)
                np.testing.assert_array_equal(crossings, [3])
                self.assertTrue(np.issubdtype(crossings.dtype, np.integer))
            with self.subTest(case="zero_run_1_5", method=method):
                _, _, _, _, crossings = emd.find_extrema(np.arange(s_zero_even_up.size, dtype=float), s_zero_even_up)
                np.testing.assert_array_equal(crossings, [2.0])
                self.assertTrue(np.issubdtype(crossings.dtype, np.floating))
            with self.subTest(case="nan_flip_and_zero_run_4_5", method=method):
                _, _, _, _, crossings = emd.find_extrema(np.arange(s_combo.size, dtype=float), s_combo)
                np.testing.assert_array_equal(crossings, [2.0, 4.0])
                self.assertTrue(np.issubdtype(crossings.dtype, np.floating))

    def test_extrema_short_and_empty_inputs(self):
        emd = EMD(extrema_detection="simple")
        for s, expected_crossings in (
            (np.array([], dtype=float), []),
            (np.array([5.0]), []),
            (np.array([0.0]), [0]),
            (np.array([-1.0, 1.0]), [0]),
            (np.array([1.0, 1.0]), []),
        ):
            with self.subTest(size=s.size, values=s.tolist()):
                maxima, _, minima, _, crossings = emd.find_extrema(np.arange(s.size, dtype=float), s)
                self.assertEqual(maxima.size, 0)
                self.assertEqual(minima.size, 0)
                np.testing.assert_array_equal(crossings, expected_crossings)

    def test_find_extrema_simple_repeat(self):
        r"""
        Test what happens in /^^\ situation, i.e.
        when extremum is somewhere between two consecutive pts.
        """
        emd = EMD()
        emd.extrema_detection = "simple"

        t = np.arange(2, 13)
        s = np.array([-1, 0, 1, 1, 0, -1, 0, 3, 0, -9, 0])
        expMaxPos = [4, 9]
        expMaxVal = [1, 3]
        expMinPos = [7, 11]
        expMinVal = [-1, -9]

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), expMaxPos)
        self.assertEqual(maxVal.tolist(), expMaxVal)
        self.assertEqual(minPos.tolist(), expMinPos)
        self.assertEqual(minVal.tolist(), expMinVal)

    def test_find_extrema_simple_leading_plateau_not_spurious(self):
        """Leading flat plateau must be skipped rather than wrapping d[-1]."""
        emd = EMD(extrema_detection="simple")

        t = np.arange(6)
        s = np.array([5, 5, 2, 1, 2, 5])
        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), [])
        self.assertEqual(maxVal.tolist(), [])
        self.assertEqual(minPos.tolist(), [3])
        self.assertEqual(minVal.tolist(), [1])

    def test_find_extrema_simple_plateau_at_index_one(self):
        """Interior flat plateau starting at index 1 must be detected."""
        emd = EMD(extrema_detection="simple")

        t = np.arange(4)
        s = np.array([0, 5, 5, 0])
        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), [2])
        self.assertEqual(maxVal.tolist(), [5])
        self.assertEqual(minPos.tolist(), [])
        self.assertEqual(minVal.tolist(), [])

    def test_find_extrema_simple_constant_signal(self):
        """Completely flat signal has no extrema."""
        emd = EMD(extrema_detection="simple")

        t = np.arange(5)
        s = np.array([3, 3, 3, 3, 3])
        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), [])
        self.assertEqual(minPos.tolist(), [])

    def test_find_extrema_simple_leading_interior_trailing_plateaus(self):
        """Leading and trailing plateaus are ignored while interior plateau is kept."""
        emd = EMD(extrema_detection="simple")

        t = np.arange(8)
        s = np.array([5, 5, 0, 3, 3, 0, 2, 2])
        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), [4])
        self.assertEqual(maxVal.tolist(), [3])
        self.assertEqual(minPos.tolist(), [2, 5])
        self.assertEqual(minVal.tolist(), [0, 0])

    def test_bound_extrapolation_simple(self):
        emd = EMD()
        emd.extrema_detection = "simple"
        emd.nbsym = 1
        emd.DTYPE = np.int64

        S = [0, -3, 1, 4, 3, 2, -2, 0, 1, 2, 1, 0, 1, 2, 5, 4, 0, -2, -1]
        S = np.array(S)
        T = np.arange(len(S))

        pp = emd.prepare_points

        # There are 4 cases for both (L)eft and (R)ight ends. In case of left (L) bound:
        # L1) ,/ -- ext[0] is min, s[0] < ext[1] (1st max)
        # L2) / -- ext[0] is min, s[0] > ext[1] (1st max)
        # L3) ^. -- ext[0] is max, s[0] > ext[1] (1st min)
        # L4) \ -- ext[0] is max, s[0] < ext[1] (1st min)

        # CASE 1
        # L1, R1 -- no edge MIN & no edge MIN
        s = S.copy()
        t = T.copy()

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        self.assertEqual([-1, 3, 9, 14, 20], maxExtrema[0].tolist())
        self.assertEqual([4, 4, 2, 5, 5], maxExtrema[1].tolist())
        self.assertEqual([-4, 1, 6, 11, 17, 23], minExtrema[0].tolist())
        self.assertEqual([-2, -3, -2, 0, -2, 0], minExtrema[1].tolist())

        # CASE 2
        # L2, R2 -- edge MIN, edge MIN
        s = S[1:-1].copy()
        t = np.arange(s.size)

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        self.assertEqual([-2, 2, 8, 13, 19], maxExtrema[0].tolist())
        self.assertEqual([4, 4, 2, 5, 5], maxExtrema[1].tolist())
        self.assertEqual([0, 5, 10, 16], minExtrema[0].tolist())
        self.assertEqual([-3, -2, 0, -2], minExtrema[1].tolist())

        # CASE 3
        # L3, R3 -- no edge MAX & no edge MAX
        s = S[2:-3].copy()
        t = np.arange(s.size)

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        self.assertEqual([-5, 1, 7, 12, 17], maxExtrema[0].tolist())
        self.assertEqual([2, 4, 2, 5, 2], maxExtrema[1].tolist())
        self.assertEqual([-2, 4, 9, 15], minExtrema[0].tolist())
        self.assertEqual([-2, -2, 0, 0], minExtrema[1].tolist())

        # CASE 4
        # L4, R4 -- edge MAX & edge MAX
        s = S[3:-4].copy()
        t = np.arange(s.size)

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        self.assertEqual([0, 6, 11], maxExtrema[0].tolist())
        self.assertEqual([4, 2, 5], maxExtrema[1].tolist())
        self.assertEqual([-3, 3, 8, 14], minExtrema[0].tolist())
        self.assertEqual([-2, -2, 0, 0], minExtrema[1].tolist())

    def test_find_extrema_parabol(self):
        """
        Simple test for extrema.
        """
        emd = EMD()
        emd.extrema_detection = "parabol"

        t = np.arange(10)
        s = np.array([-1, 0, 1, 0, -1, 0, 3, 0, -9, 0])
        expMaxPos = [2, 6]
        expMaxVal = [1, 3]
        expMinPos = [4, 8]
        expMinVal = [-1, -9]

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), expMaxPos)
        self.assertEqual(maxVal.tolist(), expMaxVal)
        self.assertEqual(minPos.tolist(), expMinPos)
        self.assertEqual(minVal.tolist(), expMinVal)

    def test_find_extrema_parabol_repeat(self):
        r"""
        Test what happens in /^^\ situation, i.e.
        when extremum is somewhere between two consecutive pts.
        """
        emd = EMD()
        emd.extrema_detection = "parabol"

        t = np.arange(2, 13)
        s = np.array([-1, 0, 1, 1, 0, -1, 0, 3, 0, -9, 0])
        expMaxPos = [4.5, 9]
        expMaxVal = [1.125, 3]
        expMinPos = [7, 11]
        expMinVal = [-1, -9]

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        self.assertEqual(maxPos.tolist(), expMaxPos)
        self.assertEqual(maxVal.tolist(), expMaxVal)
        self.assertEqual(minPos.tolist(), expMinPos)
        self.assertEqual(minVal.tolist(), expMinVal)

    def test_bound_extrapolation_parabol(self):
        emd = EMD()
        emd.extrema_detection = "parabol"
        emd.nbsym = 1
        emd.DTYPE = np.float64

        S = [0, -3, 1, 4, 3, 2, -2, 0, 1, 2, 1, 0, 1, 2, 5, 4, 0, -2, -1]
        S = np.array(S)
        T = np.arange(len(S))

        pp = emd.prepare_points

        # There are 4 cases for both (L)eft and (R)ight ends. In case of left (L) bound:
        # L1) ,/ -- ext[0] is min, s[0] < ext[1] (1st max)
        # L2) / -- ext[0] is min, s[0] > ext[1] (1st max)
        # L3) ^. -- ext[0] is max, s[0] > ext[1] (1st min)
        # L4) \ -- ext[0] is max, s[0] < ext[1] (1st min)

        # CASE 1
        # L1, R1 -- no edge MIN & no edge MIN
        s = S.copy()
        t = T.copy()

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        maxExtrema = np.round(maxExtrema, decimals=3)
        minExtrema = np.round(minExtrema, decimals=3)

        self.assertEqual([-1.393, 3.25, 9, 14.25, 20.083], maxExtrema[0].tolist())
        self.assertEqual([4.125, 4.125, 2, 5.125, 5.125], maxExtrema[1].tolist())
        self.assertEqual([-4.31, 0.929, 6.167, 11, 17.167, 23.333], minExtrema[0].tolist())
        self.assertEqual([-2.083, -3.018, -2.083, 0, -2.042, 0], minExtrema[1].tolist())

        # CASE 2
        # L2, R2 -- edge MIN, edge MIN
        s = S[1:-1].copy()
        t = T[1:-1].copy()

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        maxExtrema = np.round(maxExtrema, decimals=3)
        minExtrema = np.round(minExtrema, decimals=3)

        self.assertEqual([-1.25, 3.25, 9, 14.25, 19.75], maxExtrema[0].tolist())
        self.assertEqual([4.125, 4.125, 2, 5.125, 5.125], maxExtrema[1].tolist())
        self.assertEqual([1, 6.167, 11, 17], minExtrema[0].tolist())
        self.assertEqual([-3, -2.083, 0, -2], minExtrema[1].tolist())

        # CASE 3
        # L3, R3 -- no edge MAX & no edge MAX
        s = S[2:-3].copy()
        t = T[2:-3].copy()

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        maxExtrema = np.round(maxExtrema, decimals=3)
        minExtrema = np.round(minExtrema, decimals=3)

        self.assertEqual([-2.5, 3.25, 9, 14.25, 19.5], maxExtrema[0].tolist())
        self.assertEqual([2, 4.125, 2, 5.125, 2], maxExtrema[1].tolist())
        self.assertEqual([0.333, 6.167, 11, 17.5], minExtrema[0].tolist())
        self.assertEqual([-2.083, -2.083, 0, 0], minExtrema[1].tolist())

        # CASE 4
        # L4, R4 -- edge MAX & edge MAX
        s = S[3:-4].copy()
        t = T[3:-4].copy()

        maxPos, maxVal, minPos, minVal, _ = emd.find_extrema(t, s)

        # Should extrapolate left and right bounds
        maxExtrema, minExtrema = pp(t, s, maxPos, maxVal, minPos, minVal)

        maxExtrema = np.round(maxExtrema, decimals=3)
        minExtrema = np.round(minExtrema, decimals=3)

        self.assertEqual([3, 9, 14], maxExtrema[0].tolist())
        self.assertEqual([4, 2, 5], maxExtrema[1].tolist())
        self.assertEqual([-0.167, 6.167, 11, 17], minExtrema[0].tolist())
        self.assertEqual([-2.083, -2.083, 0, 0], minExtrema[1].tolist())

    def test_find_extrema_consecutive_zeros(self):
        """Consecutive exact zeros collapse to a single zero-crossing midpoint for both detectors."""
        t = np.arange(9, dtype=np.float64)
        s = np.array([1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, -1.0])

        for mode in ("simple", "parabol"):
            with self.subTest(mode=mode):
                emd = EMD(extrema_detection=mode)
                _, _, _, _, indzer = emd.find_extrema(t, s)
                self.assertEqual(indzer.tolist(), [2.0, 6.0, 7.0])

    def test_find_extrema_simple_plateau_minima_and_trailing_plateau(self):
        emd = EMD(extrema_detection="simple")

        t = np.arange(4)
        s_min = np.array([5, 0, 0, 5])
        maxPos, _, minPos, minVal, _ = emd.find_extrema(t, s_min)
        self.assertEqual(maxPos.tolist(), [])
        self.assertEqual(minPos.tolist(), [2])
        self.assertEqual(minVal.tolist(), [0])

        s_trail = np.array([0, 2, 5, 5])
        maxPos, _, minPos, _, _ = emd.find_extrema(t, s_trail)
        self.assertEqual(maxPos.tolist(), [])
        self.assertEqual(minPos.tolist(), [])

    def test_bound_extrapolation_nbsym_gt_1(self):
        """Boundary mirroring with nbsym=2 and 3 spans the full domain [T[0], T[-1]]."""
        T = np.linspace(0, 4 * np.pi, 200)
        S = np.sin(3 * T) + 0.4 * np.cos(7 * T)

        for mode in ("simple", "parabol"):
            for nbsym in (2, 3):
                with self.subTest(mode=mode, nbsym=nbsym):
                    emd = EMD(extrema_detection=mode, nbsym=nbsym)
                    t_in = np.arange(len(S), dtype=np.float64) if mode == "simple" else T
                    max_pos, max_val, min_pos, min_val, _ = emd.find_extrema(t_in, S)
                    max_ext, min_ext = emd.prepare_points(t_in, S, max_pos, max_val, min_pos, min_val)

                    self.assertLessEqual(max_ext[0, 0], t_in[0])
                    self.assertGreaterEqual(max_ext[0, -1], t_in[-1])
                    self.assertLessEqual(min_ext[0, 0], t_in[0])
                    self.assertGreaterEqual(min_ext[0, -1], t_in[-1])
                    if mode == "simple":
                        self.assertTrue(np.all(np.diff(max_ext[0]) > 0))
                        self.assertTrue(np.all(np.diff(min_ext[0]) > 0))

    def test_find_extrema_parabol_large_and_shifted_timeline_no_cancellation(self):
        """Parabolic extrema detection must be shift-invariant and free of T^3 cancellation."""
        emd = EMD(extrema_detection="parabol")

        # Large timeline where T^3 overflows float64 mantissa precision
        n = 250_000
        t_large = np.arange(n, dtype=np.float64)
        s_large = np.sin(2 * np.pi * 10 * t_large / n)
        with np.errstate(divide="raise", invalid="raise"):
            max_pos, max_val, min_pos, min_val, _ = emd.find_extrema(t_large, s_large)

        self.assertEqual(len(max_pos), 10)
        self.assertEqual(len(min_pos), 10)
        np.testing.assert_allclose(max_val, 1.0, atol=1e-6)
        np.testing.assert_allclose(min_val, -1.0, atol=1e-6)

        # Shifted timeline (e.g. Unix-like offset) must give identical shifted vertices
        t_base = np.linspace(0.0, 2 * np.pi, 100)
        s_base = np.sin(3 * t_base)
        offset = 1e8
        base_res = emd.find_extrema(t_base, s_base)
        shift_res = emd.find_extrema(t_base + offset, s_base)
        np.testing.assert_allclose(shift_res[0] - offset, base_res[0], atol=1e-7)
        np.testing.assert_allclose(shift_res[1], base_res[1], atol=1e-10)
        np.testing.assert_allclose(shift_res[2] - offset, base_res[2], atol=1e-7)
        np.testing.assert_allclose(shift_res[3], base_res[3], atol=1e-10)

    def test_find_extrema_parabol_float32_accuracy(self):
        """Parabolic extrema detection must stay accurate for float32 signals."""
        emd = EMD(extrema_detection="parabol")
        t = np.arange(1000, dtype=np.float32)
        s = np.sin(2 * np.pi * 5 * t / 1000).astype(np.float32)
        max_pos, max_val, min_pos, min_val, _ = emd.find_extrema(t, s)

        self.assertEqual(len(max_pos), 5)
        self.assertEqual(len(min_pos), 5)
        self.assertEqual(max_pos.dtype, np.float32)
        np.testing.assert_allclose(max_val, 1.0, atol=1e-4)
        np.testing.assert_allclose(min_val, -1.0, atol=1e-4)

    def test_find_extrema_parabol_midpoint_peaks_no_duplicates_or_drops(self):
        """Symmetric peaks midway between samples must be detected once, neither duplicated nor dropped."""
        emd = EMD(extrema_detection="parabol")
        t = np.arange(100, dtype=np.float64)
        s = np.sin(2 * np.pi * 5.5 * np.linspace(0, 1, 100))
        max_pos, _, min_pos, _, _ = emd.find_extrema(t, s)

        np.testing.assert_allclose(max_pos, [4.5, 22.5, 40.5, 58.5, 76.5, 94.5], atol=1e-10)
        np.testing.assert_allclose(min_pos, [13.5, 31.5, 49.5, 67.5, 85.5], atol=1e-10)

    def test_emd_parabol_akima_half_integer_cycles(self):
        """EMD with parabol extrema and akima spline must not fail on symmetric midpoint peaks."""
        t = np.linspace(0, 1, 100)
        s = np.sin(2 * np.pi * 1.5 * t)
        emd = EMD(spline_kind="akima", extrema_detection="parabol")
        imfs = emd(s, t)
        np.testing.assert_allclose(np.sum(imfs, axis=0), s, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
