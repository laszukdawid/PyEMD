"""Tests for checks.py."""

import unittest

import numpy as np

from PyEMD.checks import energy, mean_period, significance_aposteriori, significance_apriori, whitenoise_check


class TestCase(unittest.TestCase):
    """Test cases."""

    def test_mean_period(self):
        """Test to check if mean period output is correct."""
        T = np.linspace(0, 2, 100)
        S = np.sin(2 * np.pi * T)
        res = mean_period(S)
        self.assertEqual(type(res), float, "Default data type is float")
        self.assertTrue(res > 0, "mean-period cannot be zero")

    def test_mean_period_zero_peaks(self):
        """Tect to check if mean period function can handle zero peaks."""
        T = np.linspace(0, 2, 100)
        res = mean_period(T)
        self.assertEqual(res, len(T), "mean-period is same as signal length in case of monotonic curve")

    def test_energy(self):
        """Test to check if energy of signal is being computed properly."""
        T = np.linspace(0, 2, 200)
        S = np.sin(2 * 2 * np.pi * T)
        res = energy(S)
        self.assertEqual(type(res), np.float64, "Default data type is float")

    def test_significance_apriori(self):
        """a priori significance test."""
        T = np.linspace(0, 2, 200)
        S = np.sin(2 * 2 * np.pi * T)
        energy_density = energy(S) / len(S)
        res = significance_apriori(energy_density, 2, len(S), 0.9)
        self.assertEqual(type(res), bool, "Default data type is bool")

    def test_significance_aposteriori(self):
        """a posteriori significance test."""
        T = np.linspace(0, 2, 200)
        S = np.sin(2 * 2 * np.pi * T)
        energy_density = energy(S) / len(S)
        res = significance_aposteriori(energy_density, 2, len(S), 0.9)
        self.assertEqual(type(res), bool, "Default data type is bool")

    def test_whitenoise_check_apriori(self):
        """a priori whitenoise_check."""
        T = [np.linspace(0, i, 200) for i in range(5, 0, -1)]
        S = np.array([list(np.sin(2 * 2 * np.pi * i)) for i in T])
        res = whitenoise_check(S, test_name="apriori")
        self.assertIsInstance(res, dict)
        self.assertEqual(set(res.keys()), set(range(1, len(S) + 1)))
        self.assertTrue(all(v in (0, 1) for v in res.values()))

    def test_whitenoise_check_apriori_alpha(self):
        """a priori whitenoise_check with custom alpha."""
        T = [np.linspace(0, i, 200) for i in range(5, 0, -1)]
        S = np.array([list(np.sin(2 * 2 * np.pi * i)) for i in T])
        res = whitenoise_check(S, test_name="apriori", alpha=0.99)
        self.assertIsInstance(res, dict)
        self.assertEqual(set(res.keys()), set(range(1, len(S) + 1)))
        self.assertTrue(all(v in (0, 1) for v in res.values()))

    def test_whitenoise_check_alpha(self):
        """a posteriori whitenoise check with custom alpha value."""
        T = [np.linspace(0, i, 200) for i in range(5, 0, -1)]
        S = np.array([list(np.sin(2 * 2 * np.pi * i)) for i in T])
        res = whitenoise_check(S, alpha=0.9)
        self.assertIsInstance(res, dict)
        self.assertEqual(set(res.keys()), set(range(1, len(S) + 1)))
        self.assertTrue(all(v in (0, 1) for v in res.values()))

    def test_whitenoise_check_rescaling_imf(self):
        """a posteriori whitenoise check with custom rescaling imf."""
        T = [np.linspace(0, i, 200) for i in range(5, 0, -1)]
        S = np.array([list(np.sin(2 * 2 * np.pi * i)) for i in T])
        res = whitenoise_check(S, rescaling_imf=2)
        self.assertIsInstance(res, dict)
        self.assertEqual(set(res.keys()), set(range(1, len(S) + 1)))
        self.assertEqual(res[2], 0)
        self.assertTrue(all(v in (0, 1) for v in res.values()))

    def test_whitenoise_check_nan_values(self):
        """whitenoise check with nan in IMF."""
        S = np.array([np.full(100, np.nan) for i in range(5, 0, -1)])
        res = whitenoise_check(S)
        self.assertEqual(res, None, "Input nan returns None")

    def test_invalid_alpha(self):
        """Test if invalid alpha return AssertionError."""
        S = np.array([np.full(100, np.nan) for i in range(5, 0, -1)])
        self.assertRaises(AssertionError, whitenoise_check, S, alpha=1)
        self.assertRaises(AssertionError, whitenoise_check, S, alpha=0)
        self.assertRaises(AssertionError, whitenoise_check, S, alpha=-10)
        self.assertRaises(AssertionError, whitenoise_check, S, alpha=2)
        self.assertRaises(AssertionError, whitenoise_check, S, alpha="0.5")

    def test_invalid_test_name(self):
        """Test if invalid test return AssertionError."""
        S = np.random.random((5, 100))
        self.assertRaises(AssertionError, whitenoise_check, S, test_name="apri")
        self.assertRaises(AssertionError, whitenoise_check, S, test_name="apost")
        self.assertRaises(AssertionError, whitenoise_check, S, test_name=None)

    def test_invalid_input_type(self):
        """Test if invalid input type return AssertionError."""
        S = [np.full(100, np.nan) for i in range(5, 0, -1)]
        self.assertRaises(AssertionError, whitenoise_check, S)
        self.assertRaises(AssertionError, whitenoise_check, 1)
        self.assertRaises(AssertionError, whitenoise_check, 1.2)
        self.assertRaises(AssertionError, whitenoise_check, "[1,2,3,4,5]")

    def test_invalid_rescaling_imf(self):
        """Test if invalid rescaling imf return AssertionError."""
        T = [np.linspace(0, i, 200) for i in range(5, 0, -1)]
        S = np.array([list(np.sin(2 * 2 * np.pi * i)) for i in T])
        self.assertRaises(AssertionError, whitenoise_check, S, rescaling_imf=10)
        self.assertRaises(AssertionError, whitenoise_check, S, rescaling_imf=1.2)

    def test_empty_input_imf(self):
        """Test if empty IMF input returns None."""
        T1 = np.array([[], []])
        T2 = np.array([])
        res1 = whitenoise_check(T1)
        res2 = whitenoise_check(T2)
        self.assertEqual(res1, None, "Empty input returns None")
        self.assertEqual(res2, None, "Empty input returns None")

    def test_aposteriori_scale_invariance(self):
        """A posteriori test must be invariant to uniform amplitude rescaling."""
        rng = np.random.default_rng(42)
        t = np.linspace(0, 1, 500)
        noise_imf = rng.normal(scale=0.5, size=t.size)
        signal_imf = 3.0 * np.sin(2 * np.pi * 6 * t)
        weak_imf = 0.05 * np.sin(2 * np.pi * 2 * t)
        imfs = np.vstack([noise_imf, signal_imf, weak_imf])

        res_base = whitenoise_check(imfs, test_name="aposteriori", rescaling_imf=1)
        res_scaled = whitenoise_check(imfs * 1000.0, test_name="aposteriori", rescaling_imf=1)
        res_small = whitenoise_check(imfs * 1e-3, test_name="aposteriori", rescaling_imf=1)

        self.assertEqual(res_base, {1: 0, 2: 1, 3: 0})
        self.assertEqual(res_scaled, res_base)
        self.assertEqual(res_small, res_base)

    def test_aposteriori_reference_imf_not_flagged_significant(self):
        """Reference IMF placed on the upper spread line must not be flagged significant even for long mean periods."""
        t = np.linspace(0, 1, 400)
        # Low-frequency reference IMF where exp(log_T)/2 would diverge sharply from exp(log_T/2)
        ref_imf = np.sin(2 * np.pi * 5 * t)
        other_imf = 0.1 * np.sin(2 * np.pi * 2 * t)
        imfs = np.vstack([ref_imf, other_imf])

        res = whitenoise_check(imfs, test_name="aposteriori", rescaling_imf=1)
        self.assertEqual(res[1], 0)
        self.assertEqual(res[2], 0)

    def test_zero_energy_imf_handled(self):
        """Zero-energy IMFs must not raise math domain errors."""
        t = np.linspace(0, 1, 200)
        imf1 = np.sin(2 * np.pi * 10 * t)
        zero_imf = np.zeros_like(t)

        res_post = whitenoise_check(np.vstack([imf1, zero_imf]), test_name="aposteriori", rescaling_imf=1)
        self.assertEqual(res_post, {1: 0, 2: 0})

        res_post_zero_ref = whitenoise_check(np.vstack([zero_imf, imf1]), test_name="aposteriori", rescaling_imf=1)
        self.assertIsNone(res_post_zero_ref)

        res_pri = whitenoise_check(np.vstack([imf1, zero_imf]), test_name="apriori")
        self.assertIsInstance(res_pri, dict)
        self.assertIn(2, res_pri)


if __name__ == "__main__":
    unittest.main()
