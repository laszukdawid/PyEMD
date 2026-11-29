import unittest

import numpy as np

from PyEMD.EMD_matlab import EMD


class EMDMatlabTest(unittest.TestCase):
    @staticmethod
    def test_default_call_EMD():
        T = np.arange(0, 1, 0.01)
        S = np.cos(2 * T * 2 * np.pi)
        max_imf = 2

        emd = EMD()
        emd.emd(emd, S, T, max_imf)

    def test_different_length_input(self):
        T = np.arange(20)
        S = np.random.random(len(T) + 7)

        emd = EMD()
        with self.assertRaises(ValueError):
            emd.emd(emd, S, T)

    def test_trend(self):
        """
        Input is trend. Expeting no shifting process.
        """
        emd = EMD()

        T = np.arange(0, 1, 0.01)
        S = np.cos(2 * T * 2 * np.pi)

        # Input - linear function f(t) = 2*t
        output = emd.emd(emd, S, T)
        self.assertEqual(len(output), 4, "Expecting 4 outputs - IMF, EXT, ITER, imfNo")

        IMF, EXT, ITER, imfNo = output
        self.assertEqual(len(IMF), 2, "Expecting single IMF + residue")
        self.assertEqual(len(IMF[0]), len(S), "Expecting single IMF")
        self.assertTrue(np.allclose(S, IMF[0]))
        self.assertLessEqual(ITER[0], 5, "Expecting 5 iterations at most")
        self.assertEqual(imfNo, 2, "Expecting 1 IMF")
        self.assertEqual(EXT[0], 3, "Expecting single EXT")

    def test_find_extrema_leading_and_index_one_plateau(self):
        t = np.arange(6)
        s_leading = np.array([5, 5, 2, 1, 2, 5])
        maxPos, maxVal, minPos, minVal, _ = EMD.findExtrema(t, s_leading)
        self.assertEqual(maxPos.tolist(), [])
        self.assertEqual(minPos.tolist(), [3])

        t4 = np.arange(4)
        s_idx1 = np.array([0, 5, 5, 0])
        maxPos, maxVal, minPos, minVal, _ = EMD.findExtrema(t4, s_idx1)
        self.assertEqual(maxPos.tolist(), [2])
        self.assertEqual(maxVal.tolist(), [5])
        self.assertEqual(minPos.tolist(), [])

    def test_emd_matlab_reconstruction_modes_and_splines(self):
        T = np.linspace(0, 2, 200)
        S = np.sin(10 * 2 * np.pi * T) + 0.5 * np.cos(3 * 2 * np.pi * T) + 0.4 * T

        for cfg in (
            {"splineKind": "cubic"},
            {"splineKind": "akima"},
            {"splineKind": "linear"},
            {"splineKind": "slinear"},
            {"FIXE": 4},
            {"FIXE_H": 3},
        ):
            with self.subTest(cfg=cfg):
                emd = EMD()
                for k, v in cfg.items():
                    setattr(emd, k, v)
                IMF, EXT, ITER, imfNo = emd.emd(emd, S, T)
                self.assertEqual(len(IMF), imfNo)
                rec = np.sum([IMF[i] for i in range(imfNo)], axis=0)
                self.assertTrue(np.allclose(rec, S, atol=1e-10))

    def test_emd_matlab_cubic_spline_3points(self):
        emd = EMD()
        T = np.linspace(0, 2, 5)
        extrema = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, -1.0]])
        t_out, vals = emd.splinePoints(T, extrema, "cubic")
        self.assertTrue(np.array_equal(t_out, T))
        self.assertTrue(np.allclose(vals, [0.0, 0.78125, 1.0, 0.28125, -1.0]))


if __name__ == "__main__":
    unittest.main()
