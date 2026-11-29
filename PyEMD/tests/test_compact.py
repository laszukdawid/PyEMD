#!/usr/bin/python
# Coding: UTF-8

import unittest

import numpy as np
import scipy as sp

from PyEMD.compact import *


class CompactTest(unittest.TestCase):
    @staticmethod
    def create_signal():
        # Do NOT modify this function! If you do, the following can happen:
        # -- Possible test errors for filter (tolerace of np.allclose).
        # -- Error in the derivative test (analytical derivative is hardcoded)
        t = np.linspace(0.0, np.pi, 200)
        return 0.1 * np.cos(2.0 * np.pi * t)

    def test_TDMA(self):
        diags = np.array([0.5 * np.ones(10), 1.0 * np.ones(10), 0.5 * np.ones(10)])
        positions = [-1, 0, 1]
        tridiag = sp.sparse.spdiags(diags, positions, 10, 10).todense()

        # change some diagonal values to make sure it is working
        diags[0][3] = 2.0
        diags[1][1] = 2.0
        tridiag[3, 2] = 2.0
        tridiag[1, 1] = 2.0

        rhs = np.arange(10)

        answer = np.linalg.solve(tridiag, rhs)
        # result = TDMAsolver(*diags, rhs)
        result = TDMAsolver(diags[0], diags[1], diags[2], rhs)

        self.assertTrue(np.allclose(answer, result))

    def test_filter_off(self):
        S = self.create_signal()
        self.assertTrue(np.allclose(S, filt6(S, 0.5), atol=1e-5))

    def test_filter_small(self):
        S = self.create_signal()
        self.assertTrue(np.allclose(S, filt6(S, 0.45), atol=1e-5))

    def test_filter_medium(self):
        S = self.create_signal()
        self.assertTrue(np.allclose(S, filt6(S, 0.0), atol=1e-5))

    def test_filter_high(self):
        S = self.create_signal()
        self.assertTrue(np.allclose(S, filt6(S, -0.5), atol=1e-5))

    def test_pade6(self):
        t = np.linspace(0.0, np.pi, 200)
        S = self.create_signal()
        Sprime = -0.1 * 2.0 * np.pi * np.sin(2.0 * np.pi * t)
        self.assertTrue(np.allclose(Sprime, pade6(S, t[1] - t[0]), atol=1e-5))

    def test_tdma_random_diagonally_dominant(self):
        """TDMAsolver must match dense np.linalg.solve tightly across sizes and coefficients."""
        rng = np.random.default_rng(12345)
        for n in (5, 16, 64):
            a = rng.uniform(-1.0, 1.0, size=n)
            c = rng.uniform(-1.0, 1.0, size=n)
            b = np.abs(a) + np.abs(c) + rng.uniform(1.0, 3.0, size=n)
            d = rng.normal(size=n)

            A = np.diag(b) + np.diag(a[1:], k=-1) + np.diag(c[:-1], k=1)
            expected = np.linalg.solve(A, d)
            actual = TDMAsolver(a, b, c, d)
            self.assertTrue(np.allclose(actual, expected, rtol=1e-12, atol=1e-12))

    def test_pade6_polynomial_exactness(self):
        """6th-order compact finite difference matches analytic derivative of a cubic polynomial."""
        x = np.linspace(0.0, 2.0, 50)
        h = x[1] - x[0]
        f = 3.0 * x**3 - 2.0 * x**2 + 5.0 * x - 1.0
        f_prime = 9.0 * x**2 - 4.0 * x + 5.0
        self.assertTrue(np.allclose(pade6(f, h), f_prime, atol=1e-10))


if __name__ == "__main__":
    unittest.main()
