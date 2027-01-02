import copy
import pickle
import unittest

import numpy as np

from PyEMD import CEEMDAN


class CEEMDANTest(unittest.TestCase):
    @staticmethod
    def cmp_msg(a, b):
        return "Expected {}, Returned {}".format(a, b)

    @staticmethod
    def test_default_call_CEEMDAN():
        T = np.arange(50)
        S = np.cos(T * 0.1)
        max_imf = 2

        ceemdan = CEEMDAN(trials=5)
        ceemdan(S, T, max_imf)

    def test_ceemdan_simpleRun(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(2 * np.pi * T)

        config = {"processes": 1}
        ceemdan = CEEMDAN(trials=10, max_imf=1, **config)
        ceemdan.EMD.FIXE_H = 5
        ceemdan.ceemdan(S)
        self.assertTrue("processes" in ceemdan.__dict__)

    def test_ceemdan_completeRun(self):
        S = np.random.random(200)

        ceemdan = CEEMDAN()
        cIMFs = ceemdan(S)

        self.assertTrue(cIMFs.shape[0] > 1)
        self.assertTrue(cIMFs.shape[1] == S.size)

    def test_ceemdan_passingArgumentsViaDict(self):
        trials = 10
        noise_kind = "uniform"
        spline_kind = "linear"

        # Making sure that we are not testing default options
        ceemdan = CEEMDAN()

        self.assertFalse(ceemdan.trials == trials, self.cmp_msg(ceemdan.trials, trials))

        self.assertFalse(
            ceemdan.noise_kind == noise_kind,
            self.cmp_msg(ceemdan.noise_kind, noise_kind),
        )

        self.assertFalse(
            ceemdan.EMD.spline_kind == spline_kind,
            self.cmp_msg(ceemdan.EMD.spline_kind, spline_kind),
        )

        # Testing for passing attributes via params
        params = {
            "trials": trials,
            "noise_kind": noise_kind,
            "spline_kind": spline_kind,
        }
        ceemdan = CEEMDAN(**params)

        self.assertTrue(ceemdan.trials == trials, self.cmp_msg(ceemdan.trials, trials))

        self.assertTrue(
            ceemdan.noise_kind == noise_kind,
            self.cmp_msg(ceemdan.noise_kind, noise_kind),
        )

        self.assertTrue(
            ceemdan.EMD.spline_kind == spline_kind,
            self.cmp_msg(ceemdan.EMD.spline_kind, spline_kind),
        )

    def test_ceemdan_testMaxImf(self):
        S = np.random.random(100)

        ceemdan = CEEMDAN(trials=10)

        max_imf = 1
        cIMFs = ceemdan(S, max_imf=max_imf)
        self.assertTrue(cIMFs.shape[0] == max_imf + 1)

        max_imf = 3
        cIMFs = ceemdan(S, max_imf=max_imf)
        self.assertTrue(cIMFs.shape[0] == max_imf + 1)

    @staticmethod
    def test_ceemdan_constantEpsilon():
        S = np.random.random(100)

        ceemdan = CEEMDAN(trials=10, max_imf=2)
        ceemdan.beta_progress = False
        ceemdan(S)

    @staticmethod
    def test_ceemdan_noiseKind_uniform():
        ceemdan = CEEMDAN()
        ceemdan.noise_kind = "uniform"
        ceemdan.generate_noise(1.0, 100)

    def test_ceemdan_noiseKind_unknown(self):
        ceemdan = CEEMDAN()
        ceemdan.noise_kind = "bernoulli"
        with self.assertRaises(ValueError):
            ceemdan.generate_noise(1.0, 100)

    def test_ceemdan_passingCustomEMD(self):
        spline_kind = "linear"
        params = {"spline_kind": spline_kind}

        ceemdan = CEEMDAN()
        self.assertFalse(
            ceemdan.EMD.spline_kind == spline_kind,
            "Not" + self.cmp_msg(ceemdan.EMD.spline_kind, spline_kind),
        )

        from PyEMD import EMD

        emd = EMD(**params)

        ceemdan = CEEMDAN(ext_EMD=emd)
        self.assertTrue(
            ceemdan.EMD.spline_kind == spline_kind,
            self.cmp_msg(ceemdan.EMD.spline_kind, spline_kind),
        )

    def test_ceemdan_noiseSeed(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(2 * np.pi * T + 4**T) + np.cos((T - 0.4) ** 2)

        # Compare up to machine epsilon
        def cmpMachEps(x, y):
            return np.abs(x - y) <= 2 * np.finfo(x.dtype).eps

        # parallel=False required for reproducible seed behavior
        ceemdan = CEEMDAN(trials=10, parallel=False)

        # First run random seed
        cIMF1 = ceemdan(S)

        # Second run with defined seed, diff than first
        ceemdan.noise_seed(12345)
        cIMF2 = ceemdan(S)

        # Extremly unlikely to have same seed, thus different results
        msg_false = "Different seeds, expected different outcomes"
        if cIMF1.shape == cIMF2.shape:
            self.assertFalse(np.all(cmpMachEps(cIMF1, cIMF2)), msg_false)

        # Third run with same seed as with 2nd
        ceemdan.noise_seed(12345)
        cIMF3 = ceemdan(S)

        # Using same seeds, thus expecting same results
        msg_true = "Used same seed, expected same results"
        self.assertTrue(np.all(cmpMachEps(cIMF2, cIMF3)), msg_true)

    def test_ceemdan_originalSignal(self):
        T = np.linspace(0, 1, 100)
        S = 2 * np.cos(3 * np.pi * T) + np.cos(2 * np.pi * T + 4**T)

        # Make a copy of S for comparsion
        Scopy = np.copy(S)

        # Compare up to machine epsilon
        def cmpMachEps(x, y):
            return np.abs(x - y) <= 2 * np.finfo(x.dtype).eps

        ceemdan = CEEMDAN(trials=10)
        ceemdan(S)

        # The original signal should not be changed after the 'ceemdan' function.
        msg_true = "Expected no change of the original signal"
        self.assertTrue(np.all(cmpMachEps(Scopy, S)), msg_true)

    def test_ceemdan_notParallel(self):
        S = np.random.random(100)

        ceemdan = CEEMDAN(parallel=False)
        cIMFs = ceemdan(S)

        self.assertTrue(cIMFs.shape[0] > 1)
        self.assertTrue(cIMFs.shape[1] == S.size)

    def test_imfs_and_residue_accessor(self):
        S = np.random.random(100)
        ceemdan = CEEMDAN(parallel=False)
        cIMFs = ceemdan(S)

        imfs, residue = ceemdan.get_imfs_and_residue()
        self.assertEqual(cIMFs.shape[0], imfs.shape[0], "Compare number of components")
        self.assertEqual(len(residue), 100, "Check if residue exists")

    def test_imfs_and_residue_accessor2(self):
        ceemdan = CEEMDAN()
        with self.assertRaises(ValueError):
            _, _ = ceemdan.get_imfs_and_residue()

    def test_ceemdan_copy_and_pickle_reuse(self):
        signal = np.sin(np.linspace(0, 6 * np.pi, 64))
        reference = CEEMDAN(trials=3, parallel=False, seed=13)
        ref_results = [reference(signal, max_imf=2) for _ in range(3)]

        cold_ref_noise = CEEMDAN(trials=3, parallel=False, seed=13).generate_noise(1.0, 5)
        warm_ref = CEEMDAN(trials=3, parallel=False, seed=13)
        warm_ref(signal, max_imf=2)
        warm_ref_imfs, warm_ref_res = warm_ref.get_imfs_and_residue()
        warm_ref_noise = warm_ref.generate_noise(1.0, 5)

        roundtrips = (
            ("deepcopy", copy.deepcopy),
            ("pickle", lambda obj: pickle.loads(pickle.dumps(obj))),
        )
        for parallel in (False, True):
            for warm in (False, True):
                expected_results = ref_results[1:3] if warm else ref_results[:2]
                expected_orig_noise = warm_ref_noise if warm else cold_ref_noise
                for roundtrip_name, roundtrip in roundtrips:
                    with self.subTest(parallel=parallel, warm=warm, roundtrip=roundtrip_name):
                        original = CEEMDAN(trials=3, parallel=parallel, seed=13)
                        if parallel:
                            original.processes = 2
                        if warm:
                            original(signal, max_imf=2)

                        cloned = roundtrip(original)
                        self.assertIsNone(cloned._pool)
                        self.assertEqual(cloned.all_noise_EMD, [])
                        self.assertIsNot(cloned.all_noise_EMD, original.all_noise_EMD)

                        if warm:
                            for a, b in zip(cloned.get_imfs_and_residue(), original.get_imfs_and_residue()):
                                np.testing.assert_array_equal(a, b)
                        else:
                            with self.assertRaises(ValueError):
                                cloned.get_imfs_and_residue()

                        for expected in expected_results:
                            result = cloned(signal, max_imf=2)
                            np.testing.assert_array_equal(result, expected)
                            np.testing.assert_allclose(np.sum(result, axis=0), signal, atol=1e-12)

                        self.assertIsNone(cloned._pool)
                        self.assertEqual(cloned.all_noise_EMD, [])
                        np.testing.assert_array_equal(original.generate_noise(1.0, 5), expected_orig_noise)
                        if warm:
                            orig_imfs, orig_res = original.get_imfs_and_residue()
                            np.testing.assert_array_equal(orig_imfs, warm_ref_imfs)
                            np.testing.assert_array_equal(orig_res, warm_ref_res)

    def test_ceemdan_shallow_copy_and_stale_setstate(self):
        signal = np.sin(np.linspace(0, 6 * np.pi, 64))
        original = CEEMDAN(trials=3, parallel=False, seed=13)

        shallow = copy.copy(original)
        self.assertIsNone(shallow._pool)
        self.assertEqual(shallow.all_noise_EMD, [])
        self.assertIsNot(shallow.all_noise_EMD, original.all_noise_EMD)
        result = shallow(signal, max_imf=2)
        np.testing.assert_allclose(np.sum(result, axis=0), signal, atol=1e-12)
        self.assertIsNone(shallow._pool)
        self.assertEqual(shallow.all_noise_EMD, [])

        # Constant signal returns early before pool/noise setup; restored attributes must remain intact.
        cloned_const = copy.deepcopy(CEEMDAN(trials=3, parallel=False, seed=13))
        cloned_const(np.full(64, 5.0))
        self.assertIsNone(cloned_const._pool)
        self.assertEqual(cloned_const.all_noise_EMD, [])

        # Stale runtime keys in an externally supplied/legacy state dict must be reset.
        state = CEEMDAN(trials=3, parallel=False, seed=13).__getstate__()
        state["_pool"] = object()
        state["all_noise_EMD"] = [np.zeros((1, 4))]
        restored = CEEMDAN.__new__(CEEMDAN)
        restored.__setstate__(state)
        self.assertIsNone(restored._pool)
        self.assertEqual(restored.all_noise_EMD, [])
        restored_result = restored(signal, max_imf=2)
        np.testing.assert_allclose(np.sum(restored_result, axis=0), signal, atol=1e-12)

    def test_ceemdan_constant_signal_no_nan(self):
        S = np.full(100, 5.0)
        ceemdan = CEEMDAN(trials=5, parallel=False)
        cIMFs = ceemdan(S)

        self.assertEqual(cIMFs.shape, (1, 100))
        self.assertFalse(np.any(np.isnan(cIMFs)))
        self.assertTrue(np.allclose(cIMFs[0], S))

    def test_ceemdan_zero_noise_scale_no_nan(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(6 * np.pi * T) + 0.5 * np.cos(14 * np.pi * T)
        ceemdan = CEEMDAN(trials=4, noise_scale=0.0, parallel=False)
        cIMFs = ceemdan(S, T)

        self.assertFalse(np.any(np.isnan(cIMFs)))
        self.assertTrue(np.allclose(np.sum(cIMFs, axis=0), S))

    def test_ceemdan_kwargs_do_not_leak_thresholds_to_inner_emd(self):
        from PyEMD import EMD

        default_emd = EMD()
        ceemdan = CEEMDAN(range_thr=0.25, total_power_thr=0.5, spline_kind="akima")

        self.assertEqual(ceemdan.range_thr, 0.25)
        self.assertEqual(ceemdan.total_power_thr, 0.5)
        self.assertEqual(ceemdan.EMD.range_thr, default_emd.range_thr)
        self.assertEqual(ceemdan.EMD.total_power_thr, default_emd.total_power_thr)
        self.assertEqual(ceemdan.EMD.spline_kind, "akima")

    def test_ceemdan_pure_imf_local_mean_is_zero(self):
        """When a trial's EMD(res, max_imf=1) returns a pure IMF (zero residue omitted), local mean must be 0."""
        T = np.linspace(0, 1, 200)
        c1 = np.sin(20 * np.pi * T)
        c2 = np.sin(4 * np.pi * T)
        S = c1 + c2

        class PureImfStubEMD:
            def __init__(self):
                self._imfs = None
                self._residue = None

            def emd(self, sig, t=None, max_imf=-1):
                # Return a pure IMF with zero residue omitted from return value
                self._imfs = sig.reshape(1, -1).copy()
                self._residue = np.zeros_like(sig)
                return self._imfs

            def get_imfs_and_residue(self):
                return self._imfs, self._residue

        ceemdan = CEEMDAN(trials=3, epsilon=0.0, parallel=False, ext_EMD=PureImfStubEMD())
        # Override _decompose_noise and _eemd to isolate the main CEEMDAN loop
        ceemdan._decompose_noise = lambda: [np.zeros((2, S.size)) for _ in range(3)]
        ceemdan._eemd = lambda s, t=None, max_imf=-1, progress=False: np.array([c1 / np.std(S)])
        ceemdan.end_condition = lambda s, cimfs, m: cimfs.shape[0] >= 2

        cIMFs = ceemdan(S, T, max_imf=2)
        # 2nd cIMF should recover c2 (local_mean == 0), NOT 0 (which happened when imfs[-1] returned the IMF itself)
        self.assertTrue(np.allclose(cIMFs[1], c2))

    def test_ceemdan_completeness_parallel_and_uniform(self):
        """CEEMDAN components must reconstruct the original signal across serial, parallel, and uniform noise."""
        T = np.linspace(0, 1, 120)
        S = np.sin(8 * 2 * np.pi * T) + 0.5 * np.cos(2 * 2 * np.pi * T) + 0.3 * T

        for parallel, noise_kind in [(False, "normal"), (True, "normal"), (False, "uniform")]:
            with self.subTest(parallel=parallel, noise_kind=noise_kind):
                ceemdan = CEEMDAN(trials=5, parallel=parallel, noise_kind=noise_kind, seed=42)
                if parallel:
                    ceemdan.processes = 2
                cIMFs = ceemdan(S, T, max_imf=3)
                self.assertEqual(cIMFs.shape[1], S.size)
                self.assertTrue(np.all(np.isfinite(cIMFs)))
                self.assertTrue(np.allclose(np.sum(cIMFs, axis=0), S, atol=1e-10))

    def test_ceemdan_end_condition_range_and_power_thresholds(self):
        T = np.linspace(0, 1, 100)
        S = np.sin(6 * 2 * np.pi * T)
        # Small oscillatory residual with >2 extrema so it reaches the range/power threshold checks
        cIMFs = np.array([S - 0.002 * np.sin(20 * 2 * np.pi * T)])

        ceemdan_range = CEEMDAN(range_thr=0.01, total_power_thr=0.0, parallel=False)
        self.assertTrue(ceemdan_range.end_condition(S, cIMFs, max_imf=-1))

        ceemdan_power = CEEMDAN(range_thr=0.0, total_power_thr=1.0, parallel=False)
        self.assertTrue(ceemdan_power.end_condition(S, cIMFs, max_imf=-1))

        ceemdan_cont = CEEMDAN(range_thr=0.0, total_power_thr=0.0, parallel=False)
        self.assertFalse(ceemdan_cont.end_condition(S, cIMFs, max_imf=-1))

    def test_ceemdan_processes_warning_when_not_parallel_and_progress(self):
        T = np.linspace(0, 1, 80)
        S = np.sin(6 * np.pi * T) + 0.3 * np.cos(14 * np.pi * T)
        with self.assertLogs("PyEMD.CEEMDAN", level="WARNING"):
            ceemdan = CEEMDAN(trials=4, parallel=False, processes=2, seed=11)
        cIMFs = ceemdan(S, T, max_imf=2, progress=True)
        self.assertTrue(np.allclose(np.sum(cIMFs, axis=0), S, atol=1e-10))

    def test_ceemdan_parallel_matches_sequential_with_seed(self):
        """Parallel CEEMDAN must match sequential CEEMDAN bit-for-bit when seeded."""
        T = np.linspace(0, 1, 150)
        S = np.sin(8 * 2 * np.pi * T) + 0.5 * np.cos(2 * 2 * np.pi * T) + 0.2 * T

        seq = CEEMDAN(trials=8, parallel=False, seed=42)
        c_seq = seq(S, T, max_imf=3)

        par = CEEMDAN(trials=8, parallel=True, processes=2, seed=42)
        c_par = par(S, T, max_imf=3)

        self.assertEqual(c_seq.shape, c_par.shape)
        np.testing.assert_array_equal(c_par, c_seq)


if __name__ == "__main__":
    unittest.main()
