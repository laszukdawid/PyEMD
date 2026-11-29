import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from PyEMD import EMD
from PyEMD.visualisation import Visualisation


class VisTest(unittest.TestCase):
    def test_instantiation(self):
        emd = EMD()
        with self.assertRaises(ValueError):
            Visualisation(emd)

    def test_instantiation2(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        emd.emd(S, t)
        imfs, res = emd.get_imfs_and_residue()
        vis = Visualisation(emd)
        self.assertTrue(np.all(vis.imfs == imfs))
        self.assertTrue(np.all(vis.residue == res))

    def test_check_imfs(self):
        vis = Visualisation()
        imfs = np.arange(50).reshape(2, 25)
        res = np.arange(25)
        imfs, res = vis._check_imfs(imfs, res, False)
        self.assertEqual(len(imfs), 2)

    def test_check_imfs2(self):
        vis = Visualisation()
        with self.assertRaises(AttributeError):
            vis._check_imfs(None, None, False)

    def test_check_imfs3(self):
        vis = Visualisation()
        imfs = np.arange(50).reshape(2, 25)

        out_imfs, out_res = vis._check_imfs(imfs, None, False)

        self.assertTrue(np.all(imfs == out_imfs))
        self.assertIsNone(out_res)

    def test_check_imfs4(self):
        vis = Visualisation()
        imfs = np.arange(50).reshape(2, 25)
        with self.assertRaises(AttributeError):
            vis._check_imfs(imfs, None, True)

    def test_check_imfs5(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        emd.emd(S, t)
        imfs, res = emd.get_imfs_and_residue()
        vis = Visualisation(emd)
        imfs2, res2 = vis._check_imfs(imfs, res, False)
        self.assertTrue(np.all(imfs == imfs2))
        self.assertTrue(np.all(res == res2))

    def test_plot_imfs(self):
        vis = Visualisation()
        with patch("PyEMD.visualisation.plt", MagicMock()):
            with self.assertRaises(AttributeError):
                vis.plot_imfs()

    def test_calc_instant_phase(self):
        sig = np.arange(10)
        vis = Visualisation()
        phase = vis._calc_inst_phase(sig, None)
        assert len(sig) == len(phase)

    def test_calc_instant_phase2(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        imfs = emd.emd(S, t)
        vis = Visualisation()
        phase = vis._calc_inst_phase(imfs, 0.4)
        assert len(imfs) == len(phase)

    def test_calc_instant_phase3(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        imfs = emd.emd(S, t)
        vis = Visualisation()
        with self.assertRaises(AssertionError):
            _ = vis._calc_inst_phase(imfs, 0.8)

    def test_calc_instant_freq_alphaNone(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        imfs = emd.emd(S, t)
        vis = Visualisation()
        freqs = vis._calc_inst_freq(imfs, t, False, None)
        self.assertEqual(imfs.shape, freqs.shape)

    def test_calc_instant_freq(self):
        t = np.linspace(0, 1, 50)
        S = t + np.cos(np.cos(4.0 * t**2))
        emd = EMD()
        imfs = emd.emd(S, t)
        vis = Visualisation()
        freqs = vis._calc_inst_freq(imfs, t, False, 0.4)
        self.assertEqual(imfs.shape, freqs.shape)

    def test_plot_instant_freq(self):
        vis = Visualisation()
        t = np.arange(20)
        with patch("PyEMD.visualisation.plt", MagicMock()):
            with self.assertRaises(AttributeError):
                vis.plot_instant_freq(t)

    def test_missing_matplotlib_raises_importerror(self):
        vis = Visualisation()
        imfs = np.ones((1, 10))
        with patch("PyEMD.visualisation.plt", None):
            with self.assertRaises(ImportError):
                vis.plot_imfs(imfs=imfs, include_residue=False)
            with self.assertRaises(ImportError):
                vis.plot_instant_freq(np.arange(10), imfs=imfs)
            with self.assertRaises(ImportError):
                vis.show()

    def test_plot_imfs_single_row_non_iterable_axes(self):
        """plt.subplots(1, 1) returns a single non-iterable Axes instance."""

        class NonIterableAxes:
            def __init__(self):
                self.plots = []
                self.title = None
                self.ylabel = None

            def set_title(self, title):
                self.title = title

            def plot(self, x, y):
                self.plots.append((x, y))

            def set_ylabel(self, label):
                self.ylabel = label

        t = np.linspace(0, 1, 20)
        imfs = np.sin(2 * np.pi * t).reshape(1, -1)
        vis = Visualisation()
        single_ax = NonIterableAxes()

        with patch("PyEMD.visualisation.plt") as mock_plt:
            mock_plt.subplots.return_value = (MagicMock(), single_ax)
            vis.plot_imfs(imfs=imfs, t=t, include_residue=False)

        self.assertEqual(len(single_ax.plots), 1)
        self.assertEqual(single_ax.title, "Time series")
        self.assertEqual(single_ax.ylabel, "IMF 1")

    def test_calc_instant_freq_high_order(self):
        t = np.linspace(0, 1, 100)
        freq_hz = 8.0
        imfs = np.array([np.sin(2 * np.pi * freq_hz * t)])
        vis = Visualisation()
        freqs = vis._calc_inst_freq(imfs, t, order=True, alpha=None)
        self.assertEqual(freqs.shape, imfs.shape)
        # Interior instantaneous frequency of pure sine matches its frequency
        self.assertTrue(np.allclose(freqs[0, 15:-15], freq_hz, atol=0.5))

    def test_plot_imfs_and_instant_freq_with_mock_plt(self):
        t = np.linspace(0, 1, 50)
        imfs = np.vstack([np.sin(2 * np.pi * 6 * t), np.cos(2 * np.pi * 2 * t)])
        res = 0.5 * t
        vis = Visualisation()

        with patch("PyEMD.visualisation.plt", create=True) as mock_plt:
            axes_3 = [MagicMock(), MagicMock(), MagicMock()]
            mock_plt.subplots.return_value = (MagicMock(axes=axes_3), axes_3)
            vis.plot_imfs(imfs=imfs, residue=res, t=t, include_residue=True)
            mock_plt.subplots.assert_called_once()
            self.assertEqual(axes_3[0].plot.call_count, 1)
            self.assertEqual(axes_3[1].plot.call_count, 1)
            self.assertEqual(axes_3[2].plot.call_count, 1)
            mock_plt.tight_layout.assert_called_once()

            mock_plt.reset_mock()
            axes_2 = [MagicMock(), MagicMock()]
            mock_plt.subplots.return_value = (MagicMock(axes=axes_2), axes_2)
            vis.plot_instant_freq(t, imfs=imfs, order=True, alpha=0.3)
            mock_plt.subplots.assert_called_once()
            self.assertEqual(axes_2[0].plot.call_count, 1)
            self.assertEqual(axes_2[1].plot.call_count, 1)

            mock_plt.reset_mock()
            ax_1 = MagicMock()
            mock_plt.subplots.return_value = (MagicMock(axes=[ax_1]), ax_1)
            vis.plot_instant_freq(t, imfs=imfs[:1], order=False, alpha=None)
            self.assertEqual(ax_1.plot.call_count, 1)

            with self.assertRaises(AssertionError):
                vis.plot_instant_freq(t, imfs=imfs, alpha=0.8)

            vis.show()
            mock_plt.show.assert_called_once()
