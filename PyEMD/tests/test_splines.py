#!/usr/bin/python
# Coding: UTF-8

import unittest

import numpy as np

from PyEMD import EMD
from PyEMD.splines import *


class IMFTest(unittest.TestCase):
    """
    Since these tests depend heavily on NumPy & SciPy,
    make sure you have NumPy >= 1.12 and SciPy >= 0.19.
    """

    def test_unsupporter_spline(self):
        emd = EMD()
        emd.spline_kind = "waterfall"

        S = np.random.random(20)

        with self.assertRaises(ValueError):
            emd.emd(S)

    def test_akima(self):
        dtype = np.float32

        emd = EMD()
        emd.spline_kind = "akima"
        emd.DTYPE = dtype

        # Test error: len(X)!=len(Y)
        with self.assertRaises(ValueError):
            akima(np.array([0]), np.array([1, 2]), np.array([0, 1, 2]))

        # Test error: any(dt) <= 0
        with self.assertRaises(ValueError):
            akima(np.array([1, 0, 2]), np.array([1, 2]), np.array([0, 1, 2]))
        with self.assertRaises(ValueError):
            akima(np.array([0, 0, 2]), np.array([1, 2]), np.array([0, 1, 1]))

        # Test for correct responses
        T = np.array([0, 1, 2, 3, 4], dtype)
        S = np.array([0, 1, -1, -1, 5], dtype)
        t = np.array([i / 2.0 for i in range(9)], dtype)

        _t, s = emd.spline_points(t, np.array((T, S)))
        s_true = np.array([S[0], 0.9125, S[1], 0.066666, S[2], -1.35416667, S[3], 1.0625, S[4]], dtype)

        self.assertTrue(np.allclose(s_true, s), "Comparing akima with true")

        s_np = akima(np.array(T), np.array(S), np.array(t))
        self.assertTrue(np.allclose(s, s_np), "Shouldn't matter if with numpy")

    def test_cubic(self):
        dtype = np.float64

        emd = EMD()
        emd.spline_kind = "cubic"
        emd.DTYPE = dtype

        T = np.array([0, 1, 2, 3, 4], dtype=dtype)
        S = np.array([0, 1, -1, -1, 5], dtype=dtype)
        t = np.arange(9, dtype=dtype) / 2.0

        # TODO: Something weird with float32.
        # Seems to be SciPy problem.
        _t, s = emd.spline_points(t, np.array((T, S)))

        s_true = np.array([S[0], 1.203125, S[1], 0.046875, S[2], -1.515625, S[3], 1.015625, S[4]], dtype=dtype)
        self.assertTrue(np.allclose(s, s_true, atol=0.01), "Comparing cubic")

        T = T[:-2].copy()
        S = S[:-2].copy()
        t = np.arange(5, dtype=dtype) / 2.0

        _t, s3 = emd.spline_points(t, np.array((T, S)))

        s3_true = np.array([S[0], 0.78125, S[1], 0.28125, S[2]], dtype=dtype)
        self.assertTrue(np.allclose(s3, s3_true), "Compare cubic 3pts")

    def test_cubic_matches_scipy_cubic_spline(self):
        from scipy.interpolate import CubicSpline

        rng = np.random.default_rng(12345)
        for n in (4, 5, 10, 50, 150):
            for _ in range(10):
                x = np.cumsum(rng.uniform(0.05, 3.0, size=n))
                y = rng.normal(scale=10.0, size=n)
                t = np.linspace(x[0], x[-1], 300)

                expected = CubicSpline(x, y)(t)
                actual = cubic(x, y, t)
                self.assertTrue(np.allclose(actual, expected, rtol=1e-12, atol=1e-12))

        # Invalid inputs still raise the same errors via CubicSpline fallback
        with self.assertRaises(ValueError):
            cubic(np.array([0.0, 2.0, 1.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]), np.linspace(0, 3, 10))
        with self.assertRaises(ValueError):
            cubic(np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, np.nan, 3.0, 4.0]), np.linspace(0, 3, 10))

    @staticmethod
    def _legacy_cubic_spline_3pts(x, y, T):
        x0, x1, x2 = x
        y0, y1, y2 = y

        x1x0, x2x1 = x1 - x0, x2 - x1
        y1y0, y2y1 = y1 - y0, y2 - y1
        _x1x0, _x2x1 = 1.0 / x1x0, 1.0 / x2x1

        m11, m12, m13 = 2 * _x1x0, _x1x0, 0
        m21, m22, m23 = _x1x0, 2.0 * (_x1x0 + _x2x1), _x2x1
        m31, m32, m33 = 0, _x2x1, 2.0 * _x2x1

        v1 = 3 * y1y0 * _x1x0 * _x1x0
        v3 = 3 * y2y1 * _x2x1 * _x2x1
        v2 = v1 + v3

        M = np.array([[m11, m12, m13], [m21, m22, m23], [m31, m32, m33]])
        v = np.array([v1, v2, v3]).T
        k = np.linalg.solve(M, v)

        a1 = k[0] * x1x0 - y1y0
        b1 = -k[1] * x1x0 + y1y0
        a2 = k[1] * x2x1 - y2y1
        b2 = -k[2] * x2x1 + y2y1

        t = T[np.r_[T >= x0] & np.r_[T <= x2]]
        t1 = (T[np.r_[T >= x0] & np.r_[T < x1]] - x0) / x1x0
        t2 = (T[np.r_[T >= x1] & np.r_[T <= x2]] - x1) / x2x1
        t11, t22 = 1.0 - t1, 1.0 - t2

        q1 = t11 * y0 + t1 * y1 + t1 * t11 * (a1 * t11 + b1 * t1)
        q2 = t22 * y1 + t2 * y2 + t2 * t22 * (a2 * t22 + b2 * t2)
        q = np.append(q1, q2)

        return t, q

    def test_cubic_spline_3pts_matches_legacy_solve(self):
        rng = np.random.default_rng(12345)

        for _ in range(100):
            x = np.sort(rng.uniform(-5, 5, 3))
            if np.min(np.diff(x)) < 1e-5:
                continue
            y = rng.normal(size=3)
            T = np.linspace(x[0] - 1, x[-1] + 1, 200)

            expected_t, expected = self._legacy_cubic_spline_3pts(x, y, T)
            actual_t, actual = cubic_spline_3pts(x, y, T)

            self.assertTrue(np.array_equal(actual_t, expected_t))
            self.assertTrue(np.allclose(actual, expected, rtol=1e-13, atol=1e-13))

    def test_slinear(self):
        dtype = np.float64

        emd = EMD()
        emd.spline_kind = "slinear"
        emd.DTYPE = dtype

        T = np.array([0, 1, 2, 3, 4], dtype=dtype)
        S = np.array([0, 1, -1, -1, 5], dtype=dtype)
        t = np.arange(9, dtype=dtype) / 2.0

        _t, s = emd.spline_points(t, np.array((T, S)))

        s_true = np.array([S[0], 0.5, S[1], 0, S[2], -1, S[3], 2, S[4]], dtype=dtype)
        self.assertTrue(np.allclose(s, s_true), "Comparing SLinear")

    def test_pchip(self):
        T = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        S = np.array([0.0, 1.0, 1.0, 3.0, 5.0])
        t = np.linspace(0.0, 4.0, 41)

        emd = EMD(spline_kind="pchip")
        t_out, s = emd.spline_points(t, np.array((T, S)))
        self.assertTrue(np.array_equal(t_out, t))
        # PCHIP preserves monotonicity on non-decreasing knots
        self.assertTrue(np.all(np.diff(s) >= -1e-12))
        self.assertTrue(np.allclose(s, pchip(T, S, t)))

    def test_cubic_hermite(self):
        T = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        S = np.array([0.0, 1.0, -1.0, -1.0, 5.0])
        t = np.arange(9, dtype=np.float64) / 2.0

        emd = EMD(spline_kind="cubic_hermite")
        t_out, s = emd.spline_points(t, np.array((T, S)))
        self.assertTrue(np.array_equal(t_out, t))
        self.assertTrue(np.allclose(s, cubic_hermite(T, S, t)))
        # Interpolates knot values at integer positions
        self.assertTrue(np.allclose(s[::2], S))

    def test_all_splines_interpolate_knots(self):
        """Every supported spline method must pass through all input knot points."""
        T = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        S = np.array([0.5, 2.0, -1.5, 1.0, 3.5])
        t = np.linspace(0.0, 4.0, 9)

        for kind in ("cubic", "akima", "pchip", "cubic_hermite", "linear", "slinear", "quadratic"):
            with self.subTest(spline_kind=kind):
                emd = EMD(spline_kind=kind)
                _, vals = emd.spline_points(t, np.array((T, S)))
                self.assertEqual(vals.shape, t.shape)
                self.assertTrue(np.allclose(vals[::2], S, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
