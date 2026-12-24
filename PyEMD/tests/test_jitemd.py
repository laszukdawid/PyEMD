import unittest

import numpy as np

from PyEMD import EEMD

try:
    from PyEMD.experimental.jitemd import JitEMD
except ImportError:
    JitEMD = None


@unittest.skipIf(JitEMD is None, "numba is not installed")
class JitEMDTest(unittest.TestCase):
    @staticmethod
    def _signal():
        T = np.linspace(0, 1, 200)
        S = np.sin(13 * T) + 0.5 * np.cos(40 * T) + T
        return T, S

    def test_imfs_and_trend_shapes(self):
        T, S = self._signal()

        emd = JitEMD()
        components = emd.emd(S, T)
        imfs, trend = emd.get_imfs_and_trend()

        self.assertEqual(imfs.shape, (components.shape[0] - 1, S.size))
        self.assertEqual(trend.shape, S.shape)
        self.assertTrue(np.allclose(trend, components[-1]))

    def test_eemd_separate_trends(self):
        T, S = self._signal()

        eemd = EEMD(trials=4, ext_EMD=JitEMD(), separate_trends=True, parallel=False)
        eemd.noise_seed(12345)
        eimfs = eemd.eemd(S, T)

        self.assertEqual(eimfs.shape[1], S.size)
        self.assertTrue(np.all(np.isfinite(eimfs)))


if __name__ == "__main__":
    unittest.main()
