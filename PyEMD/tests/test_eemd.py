import unittest

import numpy as np

from PyEMD import EEMD


class EEMDTest(unittest.TestCase):
    @staticmethod
    def cmp_msg(a, b):
        return "Expected {}, Returned {}".format(a, b)

    @staticmethod
    def test_default_call_EEMD():
        T = np.arange(50)
        S = np.cos(T * 0.1)
        max_imf = 2

        eemd = EEMD()
        eemd(S, T, max_imf)

    def test_eemd_simpleRun(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(2 * np.pi * T)

        config = {"processes": 1}
        eemd = EEMD(trials=10, max_imf=1, **config)
        eemd.EMD.FIXE_H = 5
        eemd.eemd(S)

        self.assertTrue("processes" in eemd.__dict__)
        self.assertTrue(eemd.processes == 1)

    def test_eemd_passingArgumentsViaDict(self):
        trials = 10
        noise_kind = "uniform"
        spline_kind = "linear"

        # Making sure that we are not testing default options
        eemd = EEMD()

        self.assertFalse(eemd.trials == trials, self.cmp_msg(eemd.trials, trials))

        self.assertFalse(eemd.noise_kind == noise_kind, self.cmp_msg(eemd.noise_kind, noise_kind))

        self.assertFalse(eemd.EMD.spline_kind == spline_kind, self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

        # Testing for passing attributes via params
        params = {"trials": trials, "noise_kind": noise_kind, "spline_kind": spline_kind}
        eemd = EEMD(**params)

        self.assertTrue(eemd.trials == trials, self.cmp_msg(eemd.trials, trials))

        self.assertTrue(eemd.noise_kind == noise_kind, self.cmp_msg(eemd.noise_kind, noise_kind))

        self.assertTrue(eemd.EMD.spline_kind == spline_kind, self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

    def test_eemd_passingArgumentsDirectly(self):
        trials = 10
        noise_kind = "uniform"
        spline_kind = "linear"

        # Making sure that we are not testing default options
        eemd = EEMD()

        self.assertFalse(eemd.trials == trials, self.cmp_msg(eemd.trials, trials))

        self.assertFalse(eemd.noise_kind == noise_kind, self.cmp_msg(eemd.noise_kind, noise_kind))

        self.assertFalse(eemd.EMD.spline_kind == spline_kind, self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

        # Testing for passing attributes via params
        eemd = EEMD(trials=trials, noise_kind=noise_kind, spline_kind=spline_kind)

        self.assertTrue(eemd.trials == trials, self.cmp_msg(eemd.trials, trials))

        self.assertTrue(eemd.noise_kind == noise_kind, self.cmp_msg(eemd.noise_kind, noise_kind))

        self.assertTrue(eemd.EMD.spline_kind == spline_kind, self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

    def test_eemd_unsupportedNoiseKind(self):
        noise_kind = "whoever_supports_this_is_wrong"
        eemd = EEMD(noise_kind=noise_kind)

        with self.assertRaises(ValueError):
            eemd.generate_noise(1.0, 100)

    def test_integer_noise_scale(self):
        """Signed PCM values produce the same ensemble as their exact float values."""
        t = np.linspace(0, 1, 128)
        for dtype in (np.int8, np.int16, np.int32, np.int64):
            with self.subTest(dtype=dtype):
                amplitude = 0.9 * np.iinfo(dtype).max
                signal = (amplitude * np.sin(2 * np.pi * 7 * t)).astype(dtype)
                expected_scale = 0.05 * (float(signal.max()) - float(signal.min()))
                eemd = EEMD(trials=4, parallel=False)
                eemd.noise_seed(42)
                expected = eemd(signal.astype(float), max_imf=2)
                eemd.noise_seed(42)
                with np.errstate(over="raise"):
                    actual = eemd(signal, max_imf=2)
                self.assertEqual(eemd._scale, expected_scale)
                np.testing.assert_array_equal(actual, expected)

    def test_eemd_passingCustomEMD(self):
        spline_kind = "linear"
        params = {"spline_kind": spline_kind}

        eemd = EEMD()
        self.assertFalse(eemd.EMD.spline_kind == spline_kind, "Not" + self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

        from PyEMD import EMD

        emd = EMD(**params)

        eemd = EEMD(ext_EMD=emd)
        self.assertTrue(eemd.EMD.spline_kind == spline_kind, self.cmp_msg(eemd.EMD.spline_kind, spline_kind))

    def test_eemd_noiseSeed(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(2 * np.pi * T + 4**T) + np.cos((T - 0.4) ** 2)

        # Compare up to machine epsilon
        def cmpMachEps(x, y):
            return np.abs(x - y) <= 2 * np.finfo(x.dtype).eps

        # parallel=False required for reproducible seed behavior
        eemd = EEMD(trials=10, parallel=False)

        # First run random seed
        eIMF1 = eemd(S)

        # Second run with defined seed, diff than first
        eemd.noise_seed(12345)
        eIMF2 = eemd(S)

        # Extremly unlikely to have same seed, thus different results
        msg_false = "Different seeds, expected different outcomes"
        if eIMF1.shape == eIMF2.shape:
            self.assertFalse(np.all(cmpMachEps(eIMF1, eIMF2)), msg_false)

        # Third run with same seed as with 2nd
        eemd.noise_seed(12345)
        eIMF3 = eemd(S)

        # Using same seeds, thus expecting same results
        msg_true = "Used same seed, expected same results"
        self.assertTrue(np.all(cmpMachEps(eIMF2, eIMF3)), msg_true)

    def test_eemd_parallel_matches_sequential_with_seed(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(2 * np.pi * T + 4**T) + np.cos((T - 0.4) ** 2)

        eemd_seq = EEMD(trials=8, parallel=False)
        eemd_seq.noise_seed(12345)
        eIMF_seq = eemd_seq(S)

        eemd_par = EEMD(trials=8, parallel=True, processes=2)
        eemd_par.noise_seed(12345)
        eIMF_par = eemd_par(S)

        self.assertEqual(eIMF_seq.shape, eIMF_par.shape)
        self.assertTrue(np.array_equal(eIMF_seq, eIMF_par))

    def test_eemd_parallel_trials_are_distinct(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(6 * np.pi * T) + 0.5 * np.cos(14 * np.pi * T)

        eemd = EEMD(trials=8, parallel=True, processes=4)
        eemd.noise_seed(42)
        eemd(S)

        first_imfs = eemd.all_imfs[0]
        self.assertEqual(first_imfs.shape[0], 8)
        # All trials must produce distinct IMFs (no duplicated worker RNG streams)
        for i in range(len(first_imfs)):
            for j in range(i + 1, len(first_imfs)):
                self.assertFalse(
                    np.allclose(first_imfs[i], first_imfs[j]),
                    f"Trials {i} and {j} produced identical IMFs (duplicate RNG stream)",
                )

    def test_eemd_parallel_advances_rng_between_calls(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(6 * np.pi * T) + 0.5 * np.cos(14 * np.pi * T)

        eemd = EEMD(trials=6, parallel=True, processes=2)
        eemd.noise_seed(7)
        eIMF1 = eemd(S)
        eIMF2 = eemd(S)

        if eIMF1.shape == eIMF2.shape:
            self.assertFalse(np.allclose(eIMF1, eIMF2))

    def test_eemd_notParallel(self):
        S = np.random.random(100)

        eemd = EEMD(trials=5, max_imf=2, parallel=False)
        eemd.EMD.FIXE_H = 2
        eIMFs = eemd.eemd(S)

        self.assertTrue(eIMFs.shape[0] > 0)
        self.assertEqual(eIMFs.shape[1], len(S))

    def test_eemd_yesParallel(self):
        S = np.random.random(100)

        eemd = EEMD(trials=5, max_imf=2, parallel=True)
        eemd.EMD.FIXE_H = 2
        eIMFs = eemd.eemd(S)

        self.assertTrue(eIMFs.shape[0] > 0)
        self.assertEqual(eIMFs.shape[1], len(S))

    def test_imfs_and_residue_accessor(self):
        S = np.random.random(100)
        eemd = EEMD(trials=5, max_imf=2, parallel=False)
        eIMFs = eemd(S)

        imfs, residue = eemd.get_imfs_and_residue()
        self.assertEqual(eIMFs.shape[0], imfs.shape[0], "Compare number of components")
        self.assertEqual(len(residue), 100, "Check if residue exists")

    def test_imfs_and_residue_accessor2(self):
        eemd = EEMD()
        with self.assertRaises(ValueError):
            imfs, residue = eemd.get_imfs_and_residue()

    def test_separate_trends(self):
        T = np.linspace(0, 2 * np.pi, 100)
        S = np.sin(T) + 3 * np.sin(3 * T + 0.1) + 0.2 * (T + 0.5) * (T - 2)
        eemd = EEMD(trials=20, separate_trends=True)
        eemd.noise_seed(32167)

        eIMFs = eemd(S)
        for imf in eIMFs[:-1]:
            self.assertLess(abs(imf.mean()), 0.5)
        self.assertGreaterEqual(eIMFs[-1].mean(), 1)

    def test_eemd_ensemble_stats(self):
        T = np.linspace(0, 2 * np.pi, 100)
        S = np.sin(T) + 3 * np.sin(3 * T + 0.1) + 0.2 * (T + 0.5) * (T - 2)
        eemd = EEMD(trials=20, separate_trends=True)

        eIMFs = eemd(S)
        self.assertEqual(type(eemd.all_imfs), dict, "All imfs are stored as a dict")
        self.assertTrue(np.all(eIMFs == eemd.ensemble_mean()), "eIMFs are the mean over ensemble")
        self.assertEqual(eemd.ensemble_count(), [len(imfs) for imfs in eemd.all_imfs.values()])
        self.assertEqual(type(eemd.ensemble_std()), np.ndarray, "Ensemble std exists and it's a numpy array")

    def test_eemd_parallel_matches_sequential_uniform_and_rng_state(self):
        """Serial and parallel EEMD match bit-for-bit (including uniform noise and subsequent RNG state)."""
        T = np.linspace(0, 1, 128)
        S = np.sin(2 * np.pi * 7 * T) + 0.25 * np.sin(2 * np.pi * 21 * T)

        for noise_kind in ("normal", "uniform"):
            with self.subTest(noise_kind=noise_kind):
                serial = EEMD(trials=6, parallel=False, noise_kind=noise_kind)
                serial.noise_seed(99)
                expected = serial(S, max_imf=2)
                expected_next = serial.generate_noise(1.0, 5)

                parallel = EEMD(trials=6, parallel=True, processes=2, noise_kind=noise_kind)
                parallel.noise_seed(99)
                actual = parallel(S, max_imf=2)
                actual_next = parallel.generate_noise(1.0, 5)

                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(parallel.ensemble_std(), serial.ensemble_std())
                np.testing.assert_array_equal(actual_next, expected_next)

    def test_eemd_reconstruction_and_separate_trends_parallel(self):
        T = np.linspace(0, 2 * np.pi, 120)
        S = np.sin(2 * T) + 2.0 * np.sin(6 * T) + 0.3 * T

        seq = EEMD(trials=6, parallel=False, separate_trends=True)
        seq.noise_seed(77)
        e_seq = seq(S)

        par = EEMD(trials=6, parallel=True, processes=2, separate_trends=True)
        par.noise_seed(77)
        e_par = par(S)

        np.testing.assert_array_equal(e_seq, e_par)
        imfs, residue = par.get_imfs_and_residue()
        self.assertTrue(np.allclose(np.sum(imfs, axis=0) + residue, S, atol=1e-10))

    def test_eemd_processes_warning_when_not_parallel_and_progress(self):
        T = np.linspace(0, 1, 80)
        S = np.sin(6 * np.pi * T) + 0.3 * np.cos(14 * np.pi * T)
        with self.assertLogs("PyEMD.EEMD", level="WARNING"):
            eemd = EEMD(trials=4, parallel=False, processes=2)
        e_imfs = eemd(S, max_imf=2, progress=True)
        self.assertEqual(e_imfs.shape[1], S.size)

    def test_eemd_parallel_progress_streams_via_imap(self):
        """With parallel=True and progress=True, tqdm must receive a streaming iterator (not a materialized list)."""
        import sys
        from unittest.mock import patch

        T = np.linspace(0, 1, 100)
        S = np.sin(6 * np.pi * T) + 0.3 * np.cos(14 * np.pi * T)

        seen_iterables = []

        def fake_tqdm(iterable, **kwargs):
            seen_iterables.append(iterable)
            return iterable

        eemd_prog = EEMD(trials=6, parallel=True, processes=2)
        eemd_prog.noise_seed(123)
        with patch.object(sys.modules["PyEMD.EEMD"], "tqdm", side_effect=fake_tqdm):
            res_prog = eemd_prog(S, max_imf=2, progress=True)

        self.assertEqual(len(seen_iterables), 1)
        self.assertNotIsInstance(seen_iterables[0], list)

        eemd_noprog = EEMD(trials=6, parallel=True, processes=2)
        eemd_noprog.noise_seed(123)
        res_noprog = eemd_noprog(S, max_imf=2, progress=False)
        np.testing.assert_array_equal(res_prog, res_noprog)


if __name__ == "__main__":
    unittest.main()
