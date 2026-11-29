import unittest

import numpy as np
from scipy.interpolate import interp1d

from PyEMD import EMD


class CountingEMD(EMD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.find_extrema_calls = 0

    def find_extrema(self, T, S):
        self.find_extrema_calls += 1
        return super().find_extrema(T, S)


class LegacyCountingEMD(CountingEMD):
    def extract_max_min_spline(self, T, S, ext_res=None):
        return super().extract_max_min_spline(T, S)


class EMDTest(unittest.TestCase):
    @staticmethod
    def test_default_call_EMD():
        T = np.arange(50)
        S = np.cos(T * 0.1)
        max_imf = 2

        emd = EMD()
        emd(S, T, max_imf)

    def test_different_length_input(self):
        T = np.arange(20)
        S = np.random.random(len(T) + 7)

        emd = EMD()
        with self.assertRaises(ValueError):
            emd.emd(S, T)

    def test_trend(self):
        """
        Input is trend. Expeting no shifting process.
        """
        emd = EMD()

        t = np.arange(0, 1, 0.01)
        S = 2 * t

        # Input - linear function f(t) = 2*t
        imfs = emd.emd(S, t)
        self.assertEqual(imfs.shape[0], 1, "Expecting single IMF")
        self.assertTrue(np.allclose(S, imfs[0]))

    def test_single_imf(self):
        """
        Input is IMF. Expecint single shifting.
        """

        def max_diff(a, b):
            return np.max(np.abs(a - b))

        emd = EMD()
        emd.FIXE_H = 2

        t = np.arange(0, 1, 0.001)
        c1 = np.cos(4 * 2 * np.pi * t)  # 2 Hz
        S = c1.copy()

        # Input - linear function f(t) = sin(2Hz t)
        imfs = emd.emd(S, t)
        self.assertEqual(imfs.shape[0], 1, "Expecting sin + trend")

        diff = np.allclose(imfs[0], c1)
        self.assertTrue(diff, "Expecting 1st IMF to be sin\nMaxDiff = " + str(max_diff(imfs[0], c1)))

        # Input - linear function f(t) = siin(2Hz t) + 2*t
        c2 = 5 * (t + 2)
        S += c2.copy()
        imfs = emd.emd(S, t)

        self.assertEqual(imfs.shape[0], 2, "Expecting sin + trend")
        diff1 = np.allclose(imfs[0], c1, atol=0.2)
        self.assertTrue(diff1, "Expecting 1st IMF to be sin\nMaxDiff = " + str(max_diff(imfs[0], c1)))
        diff2 = np.allclose(imfs[1], c2, atol=0.2)
        self.assertTrue(diff2, "Expecting 2nd IMF to be trend\nMaxDiff = " + str(max_diff(imfs[1], c2)))

    def test_emd_passArgsViaDict(self):
        FIXE = 10
        params = {"FIXE": FIXE, "nothing": 0}

        # First test without initiation
        emd = EMD()
        self.assertFalse(emd.FIXE == FIXE, "{} == {}".format(emd.FIXE, FIXE))

        # Second: test with passing
        emd = EMD(**params)
        self.assertTrue(emd.FIXE == FIXE, "{} == {}".format(emd.FIXE, FIXE))

    def test_emd_passImplicitParamsDirectly(self):
        FIXE = 10
        svar_thr = 0.2

        # First test without initiation
        emd = EMD()
        self.assertFalse(emd.FIXE == FIXE, "{} == {}".format(emd.FIXE, FIXE))

        # Second: test with passing
        emd = EMD(FIXE=FIXE, svar_thr=svar_thr, nothing=0)
        self.assertTrue(emd.FIXE == FIXE, "{} == {}".format(emd.FIXE, FIXE))
        self.assertTrue(emd.svar_thr == svar_thr, "{} == {}".format(emd.svar_thr, svar_thr))

    def test_emd_FIXE(self):
        T = np.linspace(0, 1, 100)
        c = np.sin(9 * 2 * np.pi * T)
        offset = 4
        S = c + offset

        emd = EMD()

        # Default state: converge
        self.assertTrue(emd.FIXE == 0)
        self.assertTrue(emd.FIXE_H == 0)

        # Set 1 iteration per each sift,
        # same as removing offset
        FIXE = 1
        emd.FIXE = FIXE

        # Check flags correctness
        self.assertTrue(emd.FIXE == FIXE)
        self.assertTrue(emd.FIXE_H == 0)

        # Extract IMFs
        IMFs = emd.emd(S)

        # Check that IMFs are correct
        self.assertTrue(np.allclose(IMFs[0], c))
        self.assertTrue(np.allclose(IMFs[1], offset))

    def test_emd_FIXEH(self):
        T = np.linspace(0, 2, 200)
        c1 = 1 * np.sin(11 * 2 * np.pi * T + 0.1)
        c2 = 11 * np.sin(1 * 2 * np.pi * T + 0.1)
        offset = 9
        S = c1 + c2 + offset

        emd = EMD()

        # Default state: converge
        self.assertTrue(emd.FIXE == 0)
        self.assertTrue(emd.FIXE_H == 0)

        # Set 5 iterations per each protoIMF
        FIXE_H = 6
        emd.FIXE_H = FIXE_H

        # Check flags correctness
        self.assertTrue(emd.FIXE == 0)
        self.assertTrue(emd.FIXE_H == FIXE_H)

        # Extract IMFs
        imfs = emd.emd(S)

        # Check that IMFs are correct
        self.assertTrue(imfs.shape[0] == 3)

        close_imf1 = np.allclose(c1[2:-2], imfs[0, 2:-2], atol=0.2)
        self.assertTrue(close_imf1)
        self.assertTrue(np.allclose(c1, imfs[0], atol=1.0))

        close_imf2 = np.allclose(c2[2:-2], imfs[1, 2:-2], atol=0.21)
        self.assertTrue(close_imf2)
        self.assertTrue(np.allclose(c2, imfs[1], atol=1.0))

        close_offset = np.allclose(offset, imfs[2, 2:-2], atol=0.1)
        self.assertTrue(close_offset)

        close_offset = np.allclose(offset, imfs[2, 1:-1], atol=0.5)
        self.assertTrue(close_offset)

    def test_emd_default(self):
        T = np.linspace(0, 2, 200)
        c1 = 1 * np.sin(11 * 2 * np.pi * T + 0.1)
        c2 = 11 * np.sin(1 * 2 * np.pi * T + 0.1)
        offset = 9
        S = c1 + c2 + offset

        emd = EMD(spline_kind="akima")
        imfs = emd.emd(S, T)
        self.assertTrue(imfs.shape[0] == 3)

        close_imfs1 = np.allclose(c1[2:-2], imfs[0, 2:-2], atol=0.21)
        self.assertTrue(close_imfs1)

        close_imfs2 = np.allclose(c2[2:-2], imfs[1, 2:-2], atol=0.24)
        self.assertTrue(close_imfs2)

        close_offset = np.allclose(offset, imfs[2, 1:-1], atol=0.5)
        self.assertTrue(close_offset)

    def test_emd_reuses_extrema_for_envelopes(self):
        rng = np.random.default_rng(12345)
        T = np.linspace(0, 2, 400)
        S = np.sin(17 * 2 * np.pi * T + 0.2) + 0.35 * np.sin(5 * 2 * np.pi * T - 0.1) + 0.03 * rng.normal(size=T.size)

        legacy = LegacyCountingEMD(spline_kind="cubic", MAX_ITERATION=50)
        optimized = CountingEMD(spline_kind="cubic", MAX_ITERATION=50)

        legacy_imfs = legacy.emd(S, T, max_imf=3)
        optimized_imfs = optimized.emd(S, T, max_imf=3)

        self.assertTrue(np.array_equal(legacy_imfs, optimized_imfs))
        self.assertLess(optimized.find_extrema_calls, legacy.find_extrema_calls)

    def test_emd_carries_extrema_across_sifting_iterations(self):
        """Sifting should reuse post-update extrema on the next iteration in both default and FIXE_H modes."""
        rng = np.random.default_rng(12345)
        T = np.linspace(0, 2, 400)
        S = np.sin(17 * 2 * np.pi * T + 0.2) + 0.35 * np.sin(5 * 2 * np.pi * T - 0.1) + 0.03 * rng.normal(size=T.size)

        class SiftCountingEMD(CountingEMD):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.envelope_calls = 0

            def extract_max_min_spline(self, T, S, ext_res=None):
                self.envelope_calls += 1
                return super().extract_max_min_spline(T, S, ext_res)

        for kwargs in ({}, {"FIXE_H": 4}):
            with self.subTest(kwargs=kwargs):
                emd = SiftCountingEMD(spline_kind="cubic", MAX_ITERATION=50, **kwargs)
                imfs = emd.emd(S, T, max_imf=3)
                # At most 1 initial find_extrema per IMF plus 1 per envelope extraction
                self.assertLessEqual(emd.find_extrema_calls, emd.envelope_calls + imfs.shape[0] + 1)

    def test_linear_spline_matches_interp1d(self):
        emd = EMD(spline_kind="linear")
        T = np.linspace(0, 10, 1000)
        extrema = np.array(
            [
                [0.0, 1.5, 3.0, 5.0, 7.5, 10.0],
                [0.0, 2.0, -1.0, 3.0, 1.0, 4.0],
            ]
        )

        _, spline = emd.spline_points(T, extrema)
        expected_t = T[(T >= extrema[0, 0]) & (T <= extrema[0, -1])]
        expected = interp1d(extrema[0], extrema[1], kind="linear")(expected_t).astype(emd.DTYPE)

        self.assertTrue(np.array_equal(spline, expected))

    def test_prepare_points_simple_removes_duplicate_x(self):
        """prepare_points_simple must return strictly increasing x positions even when edge mirroring duplicates x."""
        emd = EMD(extrema_detection="simple", nbsym=2)
        T = np.arange(15, dtype=np.float64)
        # Edge values trigger lsym=0 / rsym=len(S)-1 with endpoint appended
        S = np.array([4.0, 2.0, -3.0, 1.0, 4.0, 0.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 3.0, -2.0, 5.0])
        max_pos, max_val, min_pos, min_val, _ = emd.find_extrema(T, S)
        max_extrema, min_extrema = emd.prepare_points_simple(T, S, max_pos, max_val, min_pos, min_val)

        self.assertTrue(np.all(np.diff(max_extrema[0]) > 0))
        self.assertTrue(np.all(np.diff(min_extrema[0]) > 0))
        self.assertLessEqual(max_extrema[0, 0], T[0])
        self.assertGreaterEqual(max_extrema[0, -1], T[-1])
        self.assertLessEqual(min_extrema[0, 0], T[0])
        self.assertGreaterEqual(min_extrema[0, -1], T[-1])

    def test_emd_reconstruction_all_splines_and_extrema(self):
        """EMD must exactly reconstruct the input signal across all spline kinds and extrema detectors."""
        rng = np.random.default_rng(12345)
        T = np.linspace(0, 2, 250)
        S = np.sin(13 * 2 * np.pi * T) + 0.5 * np.cos(4 * 2 * np.pi * T) + 0.4 * T + 0.05 * rng.normal(size=T.size)
        S_orig = S.copy()
        T_orig = T.copy()

        spline_kinds = ["cubic", "akima", "pchip", "cubic_hermite", "linear", "slinear", "quadratic"]
        for extrema_detection in ("simple", "parabol"):
            for spline_kind in spline_kinds:
                with self.subTest(extrema_detection=extrema_detection, spline_kind=spline_kind):
                    emd = EMD(spline_kind=spline_kind, extrema_detection=extrema_detection)
                    all_imfs = emd.emd(S, T)
                    self.assertGreaterEqual(all_imfs.shape[0], 2)
                    self.assertEqual(all_imfs.shape[1], S.size)
                    self.assertTrue(np.all(np.isfinite(all_imfs)))
                    self.assertTrue(np.allclose(np.sum(all_imfs, axis=0), S, atol=1e-10))

                    imfs, residue = emd.get_imfs_and_residue()
                    self.assertTrue(np.allclose(np.sum(imfs, axis=0) + residue, S, atol=1e-10))

                    t_imfs, trend = emd.get_imfs_and_trend()
                    self.assertTrue(np.allclose(np.sum(t_imfs, axis=0) + trend, S, atol=1e-10))

                    self.assertTrue(np.array_equal(S, S_orig))
                    self.assertTrue(np.array_equal(T, T_orig))

    def test_emd_stopping_modes_and_max_imf_invariants(self):
        """Stopping modes (default, FIXE, FIXE_H) and max_imf preserve exact reconstruction."""
        T = np.linspace(0, 2, 200)
        S = np.sin(12 * 2 * np.pi * T) + 0.6 * np.sin(3 * 2 * np.pi * T) + 1.5 * T

        configs = [
            ({"FIXE": 5}, -1),
            ({"FIXE_H": 4}, -1),
            ({}, 1),
            ({}, 2),
        ]
        for kwargs, max_imf in configs:
            with self.subTest(kwargs=kwargs, max_imf=max_imf):
                emd = EMD(**kwargs)
                imfs = emd.emd(S, T, max_imf=max_imf)
                self.assertTrue(np.allclose(np.sum(imfs, axis=0), S, atol=1e-10))
                if max_imf > 0:
                    pure_imfs, _ = emd.get_imfs_and_residue()
                    self.assertLessEqual(pure_imfs.shape[0], max_imf)

    def test_emd_non_uniform_time_parabol(self):
        """Parabolic extrema detection handles non-uniform strictly-increasing time axes."""
        T = np.cumsum(0.005 + 0.004 * np.abs(np.sin(np.arange(200))))
        S = np.sin(10 * T) + 0.5 * np.cos(2.5 * T) + 0.2 * T

        emd = EMD(extrema_detection="parabol")
        imfs = emd.emd(S, T)
        self.assertGreaterEqual(imfs.shape[0], 2)
        self.assertTrue(np.allclose(np.sum(imfs, axis=0), S, atol=1e-10))

    def test_emd_dtypes_and_constant_signal(self):
        """EMD handles float32, float64, int32 inputs and constant signals cleanly."""
        T = np.linspace(0, 1, 150)
        S_base = 10 * np.sin(8 * 2 * np.pi * T) + 5 * np.cos(2 * 2 * np.pi * T)
        for dtype in (np.float32, np.float64, np.int32):
            with self.subTest(dtype=dtype):
                S = S_base.astype(dtype)
                emd = EMD()
                imfs = emd.emd(S)
                self.assertTrue(np.allclose(np.sum(imfs, axis=0), S, atol=1e-4))

        S_const = np.full(100, 7.5)
        emd = EMD()
        imfs = emd.emd(S_const)
        self.assertEqual(imfs.shape, (1, 100))
        self.assertTrue(np.allclose(imfs[0], S_const))

    def test_emd_2d_signal_raises(self):
        emd = EMD()
        S_2d = np.ones((20, 2))
        with self.assertRaises(ValueError):
            emd.emd(S_2d)

    def test_extract_max_min_spline_few_extrema(self):
        emd = EMD()
        T = np.arange(10, dtype=np.float64)
        S = 2.0 * T
        self.assertEqual(emd.extract_max_min_spline(T, S), [-1, -1, -1, -1])

    def test_end_condition_and_check_imf_branches(self):
        emd = EMD(range_thr=1e-6, total_power_thr=1.0)
        S = np.ones(10)
        IMF = np.array([np.full(10, 0.99)])  # abs sum of diff = 0.1 < total_power_thr=1.0, range = 0
        self.assertTrue(emd.end_condition(S, IMF))

        # Specifically trigger total_power_thr (range >= range_thr, sum(abs) < total_power_thr)
        emd_pow = EMD(range_thr=0.01, total_power_thr=1.0)
        S2 = np.zeros(10)
        S2[0] = 0.05
        IMF2 = np.zeros((1, 10))
        self.assertTrue(emd_pow.end_condition(S2, IMF2))

        # check_imf: near-zero imf_new returns False
        e_max = np.array([[0.0, 1.0], [1.0, 1.0]])
        e_min = np.array([[0.0, 1.0], [-1.0, -1.0]])
        tiny = np.full(10, 1e-8)
        self.assertFalse(emd.check_imf(tiny, np.ones(10), e_max, e_min))

        # check_imf: std_thr branch passes when svar_thr is tiny
        emd_std = EMD(svar_thr=0.0, std_thr=0.5, energy_ratio_thr=0.0)
        imf_old = np.linspace(1.0, 2.0, 10)
        imf_new = imf_old + 0.05
        self.assertTrue(emd_std.check_imf(imf_new, imf_old, e_max, e_min))

    def test_get_imfs_and_trend_zero_residue_and_unrun(self):
        emd = EMD()
        with self.assertRaises(ValueError):
            emd.get_imfs_and_trend()

        # Pure cosine produces ~0 residue so get_imfs_and_trend splits last IMF as trend
        t = np.arange(0, 1, 0.005)
        S = np.cos(4 * 2 * np.pi * t)
        emd = EMD(FIXE_H=2)
        emd.emd(S, t)
        imfs, residue = emd.get_imfs_and_residue()
        self.assertTrue(np.allclose(residue, 0))
        t_imfs, trend = emd.get_imfs_and_trend()
        self.assertEqual(t_imfs.shape[0], imfs.shape[0] - 1)
        self.assertTrue(np.array_equal(trend, imfs[-1]))

    def test_emd_preserves_float32_dtype(self):
        T = np.linspace(0, 1, 150, dtype=np.float32)
        S = (np.sin(10 * 2 * np.pi * T) + 0.5 * np.cos(3 * 2 * np.pi * T) + 0.3 * T).astype(np.float32)
        emd = EMD()
        imfs = emd.emd(S, T)
        self.assertEqual(imfs.dtype, np.float32)
        pure_imfs, residue = emd.get_imfs_and_residue()
        self.assertEqual(pure_imfs.dtype, np.float32)
        self.assertEqual(residue.dtype, np.float32)

    def test_spline_points_subrange_returns_matching_t_for_all_kinds(self):
        T = np.linspace(0.0, 10.0, 101)
        extrema = np.array([[2.0, 4.0, 6.0, 8.0], [1.0, -1.0, 2.0, 0.0]])
        for kind in ("cubic", "akima", "pchip", "cubic_hermite", "linear", "slinear", "quadratic"):
            with self.subTest(kind=kind):
                emd = EMD(spline_kind=kind)
                t_out, vals = emd.spline_points(T, extrema)
                self.assertEqual(t_out.shape, vals.shape)
                self.assertEqual(t_out[0], 2.0)
                self.assertEqual(t_out[-1], 8.0)

    def test_prepare_points_parabol_single_extremum_and_duplicate_x(self):
        """prepare_points_parabol handles single max/min, nbsym=0 .size fallback, and duplicate mirrored x."""
        T = np.linspace(0.0, 4.0, 21)
        S = np.zeros_like(T)

        # Single interior max & min: must mirror across boundaries to cover [T[0], T[-1]] for cubic splines
        emd = EMD(extrema_detection="parabol", nbsym=2)
        max_ext, min_ext = emd.prepare_points_parabol(
            T, S, np.array([0.5]), np.array([1.0]), np.array([3.5]), np.array([-1.0])
        )
        self.assertTrue(np.all(np.diff(max_ext[0]) > 0))
        self.assertTrue(np.all(np.diff(min_ext[0]) > 0))
        self.assertLessEqual(max_ext[0, 0], T[0])
        self.assertGreaterEqual(max_ext[0, -1], T[-1])
        self.assertLessEqual(min_ext[0, 0], T[0])
        self.assertGreaterEqual(min_ext[0, -1], T[-1])
        t_max, s_max = emd.spline_points(T, max_ext)
        self.assertEqual(len(t_max), len(T))
        self.assertEqual(len(s_max), len(T))

        # Extremum on T[0] boundary + nbsym=0 empty-slice fallback: deduplicates coincident x
        for nbsym in (0, 2):
            emd_b = EMD(extrema_detection="parabol", nbsym=nbsym)
            max_b, min_b = emd_b.prepare_points_parabol(
                T, S, np.array([0.0]), np.array([1.0]), np.array([3.0]), np.array([-1.0])
            )
            self.assertTrue(np.all(np.diff(max_b[0]) > 0))
            self.assertTrue(np.all(np.diff(min_b[0]) > 0))

    def test_check_imf_zero_elements_and_constant_imf_old_no_warnings(self):
        emd = EMD(svar_thr=0.0, std_thr=0.5, energy_ratio_thr=0.5)
        e_max = np.array([[0.0, 1.0], [1.0, 1.0]])
        e_min = np.array([[0.0, 1.0], [-1.0, -1.0]])
        imf_new = np.array([0.0, 1.0, -1.0, 0.0, 1.0])
        imf_old = np.zeros_like(imf_new)
        with np.errstate(divide="raise", invalid="raise"):
            self.assertFalse(emd.check_imf(imf_new, imf_old, e_max, e_min))

    def test_max_iteration_flag(self):
        S = np.random.random(200)
        emd = EMD()
        emd.MAX_ITERATION = 10
        emd.FIXE = 20

        imfs = emd.emd(S)

        # There's not much to test, except that it doesn't fail.
        # With low MAX_ITERATION value for random signal it's
        # guaranteed to have at least 2 imfs.
        self.assertTrue(imfs.shape[0] > 1)

    def test_get_imfs_and_residue(self):
        S = np.random.random(200)
        emd = EMD(**{"MAX_ITERATION": 10, "FIXE": 20})
        all_imfs = emd(S, max_imf=3)

        imfs, residue = emd.get_imfs_and_residue()
        self.assertEqual(all_imfs.shape[0], imfs.shape[0] + 1, "Compare number of components")
        self.assertTrue(np.array_equal(all_imfs[:-1], imfs), "Shouldn't matter where imfs are from")
        self.assertTrue(np.array_equal(all_imfs[-1], residue), "Residue, if any, is the last row")

    def test_get_imfs_and_residue_without_running(self):
        emd = EMD()
        with self.assertRaises(ValueError):
            _, _ = emd.get_imfs_and_residue()

    def test_get_imfs_and_trend(self):
        emd = EMD()
        T = np.linspace(0, 2 * np.pi, 100)
        expected_trend = 5 * T
        S = 2 * np.sin(4.1 * 6.28 * T) + 1.2 * np.cos(7.4 * 6.28 * T) + expected_trend

        all_imfs = emd(S)
        imfs, trend = emd.get_imfs_and_trend()

        onset_trend = trend - trend.mean()
        onset_expected_trend = expected_trend - expected_trend.mean()
        self.assertEqual(all_imfs.shape[0], imfs.shape[0] + 1, "Compare number of components")
        self.assertTrue(np.array_equal(all_imfs[:-1], imfs), "Shouldn't matter where imfs are from")
        self.assertTrue(
            np.allclose(onset_trend, onset_expected_trend, rtol=0.1, atol=0.5),
            "Extracted trend should be close to the actual trend",
        )


if __name__ == "__main__":
    unittest.main()
