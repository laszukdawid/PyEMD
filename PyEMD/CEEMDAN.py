#!/usr/bin/python
# coding: UTF-8
#
# Author:   Dawid Laszuk
# Contact:  https://github.com/laszukdawid/PyEMD/issues
#
# Feel free to contact for any information.
"""
.. currentmodule:: CEEMDAN
"""

import logging
import os
from contextlib import ExitStack
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm


class CEEMDAN:
    r"""
    **"Complete Ensemble Empirical Mode Decomposition with Adaptive Noise"**

    "Complete ensemble empirical mode decomposition with adaptive
    noise" (CEEMDAN) [Torres2011]_  is noise-assisted EMD technique.
    Word "complete" presumably refers to decomposing completely
    everything, even added perturbation (noise).

    Provided implementation contains proposed "improvements" from
    paper [Colominas2014]_.

    Any parameters can be updated directly on the instance or passed
    through a `configuration` dictionary.

    Goodness of the decomposition can be configured by modifying threshold
    values. Two are `range_thr` and `total_power_thr` which relate to
    the value range (max - min) and check for total power below, respectively.

    Configuration can be passed through keyword parameters.
    For example, updating threshold would be through:

    Example:

    >>> ceemdan = CEEMDAN(range_thr=0.001, total_power_thr=0.01)

    To perform the decomposition one can either use directly initiated object,
    or use the `ceemdan` method. The following two lines produce the same output:

    >>> ceemdan = CEEMDAN()
    >>> c_imfs = ceemdan(signal)
    >>> c_imfs = ceemdan.ceemdan(signal)

    **Note** that some decompositions can take a while to complete. Please check
    docs to some tricks on how to improve performance.

    Parameters
    ----------

    trials : int (default: 100)
        Number of trials or EMD performance with added noise.
    epsilon : float (default: 0.005)
        Scale for added noise (:math:`\epsilon`) which multiply std :math:`\sigma`:
        :math:`\beta = \epsilon \cdot \sigma`
    ext_EMD : EMD (default: None)
        One can pass EMD object defined outside, which will be
        used to compute IMF decompositions in each trial. If none
        is passed then EMD with default options is used.
    parallel : bool (default: True)
        Flag whether to use multiprocessing in CEEMDAN execution.
        Since each trial's EMD(residue+noise) is independent within each IMF
        extraction step, this improves execution speed considerably.
        Enabled by default for better performance.
    processes : int or None (default: None)
        Number of processes harness when executing in parallel mode.
        If None, defaults to the number of CPUs available on the system.
        The value should be between 1 and max that depends on your hardware.
    noise_scale : float (default: 1)
        Scale (amplitude) of the added noise.
    noise_kind : str (default: "normal")
        What type of noise to add. Allowed are "normal" (default) and "uniform".
    range_thr : float (default: 0.01)
        Range threshold used as an IMF check. The value is in percentage compared
        to initial signal's amplitude. If absolute amplitude (max - min) is below
        the `range_thr` then the decomposition is finished.
    total_power_thr : float (default: 0.05)
        Signal's power threshold. Finishes decomposition if sum(abs(r)) < thr.
    beta_progress : bool (default: True)
        Flag whether to scale all noise IMFs by their 1st IMF's standard deviation.

    Performance Notes
    -----------------
    CEEMDAN extracts IMFs iteratively, where each IMF extraction runs multiple
    independent trials that can be parallelized. With ``parallel=True`` (default),
    each trial runs in a separate process within each IMF step.

    For very short signals (< 100 samples) or few trials (< 4), the multiprocessing
    overhead may exceed the benefit. In such cases, set ``parallel=False``.

    References
    ----------

    .. [Torres2011] M.E. Torres, M.A. Colominas, G. Schlotthauer, P. Flandrin
        A complete ensemble empirical mode decomposition with adaptive noise.
        Acoustics, Speech and Signal Processing (ICASSP), 2011, pp. 4144--4147

    .. [Colominas2014] M.A. Colominas, G. Schlotthauer, M.E. Torres,
        Improved complete ensemble EMD: A suitable tool for biomedical signal
        processing, In Biomed. Sig. Proc. and Control, V. 14, 2014, pp. 19--29
    """

    logger = logging.getLogger(__name__)

    noise_kinds_all = ["normal", "uniform"]

    def __init__(self, trials: int = 100, epsilon: float = 0.005, ext_EMD=None, parallel: bool = True, **kwargs):
        # Ensemble constants
        self.trials = trials
        self.epsilon = epsilon
        self.noise_scale = float(kwargs.pop("noise_scale", 1.0))
        self.range_thr = float(kwargs.pop("range_thr", 0.01))
        self.total_power_thr = float(kwargs.pop("total_power_thr", 0.05))

        self.beta_progress = bool(kwargs.pop("beta_progress", True))  # Scale noise by std
        self.random = np.random.RandomState(seed=kwargs.pop("seed", None))
        self.noise_kind = kwargs.pop("noise_kind", "normal")

        self._max_imf = int(kwargs.pop("max_imf", 100))
        self.parallel = parallel
        self.processes = kwargs.pop("processes", None)  # Optional[int]
        # Auto-set processes to CPU count if parallel is enabled and processes not specified
        if self.parallel and self.processes is None:
            self.processes = os.cpu_count()
        if self.processes is not None and not self.parallel:
            self.logger.warning("Passed value for process has no effect when `parallel` is False.")

        self.all_noise_EMD = []

        if ext_EMD is None:
            from PyEMD import EMD  # fmt: skip

            self.EMD = EMD(**kwargs)
        else:
            self.EMD = ext_EMD

        self.C_IMF = None  # Optional[np.ndarray]
        self.residue = None  # Optional[np.ndarray]
        self._pool = None

    def __call__(
        self, S: np.ndarray, T: Optional[np.ndarray] = None, max_imf: int = -1, progress: bool = False
    ) -> np.ndarray:
        return self.ceemdan(S, T=T, max_imf=max_imf, progress=progress)

    def __getstate__(self) -> Dict:
        self_dict = self.__dict__.copy()
        for key in ("pool", "_pool", "all_noises", "all_noise_EMD"):
            self_dict.pop(key, None)
        return self_dict

    def __setstate__(self, state: Dict) -> None:
        self.__dict__.update(state)
        self._pool = None
        self.all_noise_EMD = []

    def generate_noise(self, scale: float, size: Union[int, Sequence[int]]) -> np.ndarray:
        """
        Generate noise with specified parameters.
        Currently supported distributions are:

        * *normal* with std equal scale.
        * *uniform* with range [-scale/2, scale/2].

        Parameters
        ----------

        scale : float
            Width for the distribution.
        size : int or shape
            Shape of the noise that is added. In case of `int` an array of that len is generated.

        Returns
        -------

        noise : numpy array
            Noise sampled from selected distribution.
        """

        if self.noise_kind == "normal":
            noise = self.random.normal(loc=0, scale=scale, size=size)
        elif self.noise_kind == "uniform":
            noise = self.random.uniform(low=-scale / 2, high=scale / 2, size=size)
        else:
            raise ValueError(
                "Unsupported noise kind. Please assigned `noise_kind` to be one of these: {0}".format(
                    str(self.noise_kinds_all)
                )
            )

        return noise

    def noise_seed(self, seed: int) -> None:
        """Set seed for noise generation."""
        self.random.seed(seed)

    def ceemdan(
        self, S: np.ndarray, T: Optional[np.ndarray] = None, max_imf: int = -1, progress: bool = False
    ) -> np.ndarray:
        """Perform CEEMDAN decomposition.

        Parameters
        ----------
        S : numpy array
            Original signal on which CEEMDAN is to perform.
        T : Optional(numpy array) (default: None)
            Time (x) values for the signal. If not passed, i.e. `T = None`, then assumes equidistant values.
        max_imf : int (default: -1)
            Maximum number of components to extract.
        progress : bool (default: False)
            Whether to print out '.' every 1s to indicate progress.

        Returns
        -------
        components : np.ndarray
            CEEMDAN components.
        """
        scale_s = np.std(S)
        if scale_s == 0:
            res = np.array([S.copy()])
            self.C_IMF = res
            self.residue = np.zeros_like(S)
            return res
        S = S / scale_s

        # Define all noise
        self.all_noises = self.generate_noise(self.noise_scale, (self.trials, S.size))

        with ExitStack() as stack:
            if self.parallel:
                self._pool = stack.enter_context(Pool(processes=self.processes))
            try:
                # Decompose all noise and remember 1st's std
                self.logger.debug("Decomposing all noises")
                self.all_noise_EMD = self._decompose_noise()

                # Create first IMF
                last_imf = self._eemd(S, T, max_imf=1, progress=progress)[0]

                all_cimfs = last_imf.reshape((-1, last_imf.size))
                prev_res = S - last_imf

                self.logger.debug("Starting CEEMDAN")
                total = (max_imf - 1) if max_imf != -1 else None
                it = iter if not progress else lambda x: tqdm(x, desc="cIMF decomposition", total=total)
                for _ in it(range(self._max_imf)):
                    # Check end condition in the beginning because we've already have 1 IMF
                    if self.end_condition(S, all_cimfs, max_imf):
                        self.logger.debug("End Condition - Pass")
                        break

                    imfNo = all_cimfs.shape[0]
                    beta = self.epsilon * np.std(prev_res)

                    trial_inputs = [
                        (prev_res + beta * noise_imf[imfNo] if len(noise_imf) > imfNo else prev_res, T)
                        for noise_imf in self.all_noise_EMD
                    ]
                    if self._pool is not None:
                        trial_means = self._pool.map(self._extract_local_mean, trial_inputs)
                    else:
                        trial_means = map(self._extract_local_mean, trial_inputs)

                    local_mean = np.zeros(S.size)
                    for trial_mean in trial_means:
                        local_mean += trial_mean / self.trials

                    last_imf = prev_res - local_mean
                    all_cimfs = np.vstack((all_cimfs, last_imf))
                    prev_res = local_mean.copy()
                # END of while
            finally:
                self._pool = None

        res = S - np.sum(all_cimfs, axis=0)
        all_cimfs = np.vstack((all_cimfs, res))
        all_cimfs = all_cimfs * scale_s

        # Empty all IMFs noise
        del self.all_noise_EMD[:]

        self.C_IMF = all_cimfs
        self.residue = S * scale_s - np.sum(self.C_IMF, axis=0)

        return all_cimfs

    def end_condition(self, S: np.ndarray, cIMFs: np.ndarray, max_imf: int) -> bool:
        """Test for end condition of CEEMDAN.

        Procedure stops if:

        * number of components reach provided `max_imf`, or
        * last component is close to being pure noise (range or power), or
        * set of provided components reconstructs sufficiently input.

        Parameters
        ----------
        S : numpy array
            Original signal on which CEEMDAN was performed.
        cIMFs : numpy 2D array
            Set of cIMFs where each row is cIMF.
        max_imf : int
            The maximum number of imfs to extract.

        Returns
        -------
        end : bool
            Whether to stop CEEMDAN.
        """
        imfNo = cIMFs.shape[0]

        # Check if hit maximum number of cIMFs
        if 0 < max_imf <= imfNo:
            return True

        # Compute EMD on residue
        R = S - np.sum(cIMFs, axis=0)
        _test_imf = self.emd(R, None, max_imf=1)

        # Check if residue is IMF or no extrema
        if _test_imf.shape[0] == 1:
            self.logger.debug("Not enough extrema")
            return True

        # Check for range threshold
        if np.max(R) - np.min(R) < self.range_thr:
            self.logger.debug("FINISHED -- RANGE")
            return True

        # Check for power threshold
        if np.sum(np.abs(R)) < self.total_power_thr:
            self.logger.debug("FINISHED -- SUM POWER")
            return True

        return False

    def _extract_local_mean(self, args: Tuple[np.ndarray, Optional[np.ndarray]]) -> np.ndarray:
        """Extract local mean (residue of 1-IMF decomposition) for a single trial."""
        res, T = args
        imfs = self.emd(res, T, max_imf=1)
        if hasattr(self.EMD, "get_imfs_and_residue"):
            _, trial_mean = self.EMD.get_imfs_and_residue()
        else:
            trial_mean = imfs[-1]
        return trial_mean

    def _eemd_trial(self, args: Tuple[np.ndarray, Optional[np.ndarray], int]) -> np.ndarray:
        """Run a single EMD trial on an already noise-perturbed signal."""
        sig, T, max_imf = args
        return self.emd(sig, T, max_imf=max_imf)

    def _decompose_noise(self) -> List[np.ndarray]:
        if self._pool is not None:
            all_noise_EMD = self._pool.map(self.emd, self.all_noises)
        elif self.parallel:
            with Pool(processes=self.processes) as pool:
                all_noise_EMD = pool.map(self.emd, self.all_noises)
        else:
            all_noise_EMD = [self.emd(noise, max_imf=-1) for noise in self.all_noises]

        # Normalize w/ respect to 1st IMF's std
        if self.beta_progress:
            all_stds = [np.std(imfs[0]) if len(imfs) > 0 else 0.0 for imfs in all_noise_EMD]
            all_noise_EMD = [
                imfs / imfs_std if imfs_std != 0 else imfs for (imfs, imfs_std) in zip(all_noise_EMD, all_stds)
            ]

        return all_noise_EMD

    def _eemd(self, S: np.ndarray, T: Optional[np.ndarray] = None, max_imf: int = -1, progress=True) -> np.ndarray:
        if T is None:
            T = np.arange(len(S), dtype=S.dtype)

        self._S = S
        self._T = T
        self._N = N = len(S)
        self.max_imf = max_imf

        # For trial number of iterations perform EMD on a signal
        # with added white noise
        self.E_IMF = np.zeros((1, N))
        it = iter if not progress else lambda x: tqdm(x, desc="Decomposing noise", total=self.trials)
        trial_inputs = [
            (S + self.epsilon * noise_imfs[0] if len(noise_imfs) > 0 else S, T, max_imf)
            for noise_imfs in self.all_noise_EMD
        ]

        if self._pool is not None:
            results = self._pool.imap(self._eemd_trial, trial_inputs)
            for IMFs in it(results):
                if self.E_IMF.shape[0] < IMFs.shape[0]:
                    num_new_layers = IMFs.shape[0] - self.E_IMF.shape[0]
                    self.E_IMF = np.vstack((self.E_IMF, np.zeros(shape=(num_new_layers, N))))
                self.E_IMF[: IMFs.shape[0]] += IMFs
        elif self.parallel:
            with Pool(processes=self.processes) as pool:
                for IMFs in it(pool.imap(self._eemd_trial, trial_inputs)):
                    if self.E_IMF.shape[0] < IMFs.shape[0]:
                        num_new_layers = IMFs.shape[0] - self.E_IMF.shape[0]
                        self.E_IMF = np.vstack((self.E_IMF, np.zeros(shape=(num_new_layers, N))))
                    self.E_IMF[: IMFs.shape[0]] += IMFs
        else:  # Not parallel
            for IMFs in it(map(self._eemd_trial, trial_inputs)):
                if self.E_IMF.shape[0] < IMFs.shape[0]:
                    num_new_layers = IMFs.shape[0] - self.E_IMF.shape[0]
                    self.E_IMF = np.vstack((self.E_IMF, np.zeros(shape=(num_new_layers, N))))
                self.E_IMF[: IMFs.shape[0]] += IMFs

        return self.E_IMF / self.trials

    def _trial_update(self, trial: int) -> np.ndarray:
        """A single trial evaluation, i.e. EMD(signal + noise)."""
        # Generate noise
        noise_imfs = self.all_noise_EMD[trial]
        if len(noise_imfs) > 0:
            noise = self.epsilon * noise_imfs[0]
            return self.emd(self._S + noise, self._T, self.max_imf)
        return self.emd(self._S, self._T, self.max_imf)

    def emd(self, S: np.ndarray, T: Optional[np.ndarray] = None, max_imf: int = -1) -> np.ndarray:
        """Vanilla EMD method.

        Provides emd evaluation from provided EMD class.
        For reference please see :class:`PyEMD.EMD`.
        """
        return self.EMD.emd(S, T, max_imf=max_imf)

    def get_imfs_and_residue(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Provides access to separated imfs and residue from recently analysed signal.
        :return: (imfs, residue)
        """
        if self.C_IMF is None or self.residue is None:
            raise ValueError("No IMF found. Please, run EMD method or its variant first.")
        return self.C_IMF, self.residue


###################################################
# Beginning of program
if __name__ == "__main__":
    import pylab as plt

    # Logging options
    logging.basicConfig(level=logging.INFO)

    max_imf = -1

    # Signal options
    N = 500
    tMin, tMax = 0, 2 * np.pi
    T = np.linspace(tMin, tMax, N)

    S = 3 * np.sin(4 * T) + 4 * np.cos(9 * T) + np.sin(8.11 * T + 1.2)

    # Prepare and run EEMD
    trials = 20
    ceemdan = CEEMDAN(trials=trials)

    C_IMFs = ceemdan(S, T, max_imf)
    imfNo = C_IMFs.shape[0]

    # Plot results in a grid
    c = np.floor(np.sqrt(imfNo + 2))
    r = np.ceil((imfNo + 2) / c)

    plt.ioff()
    plt.subplot(r, c, 1)
    plt.plot(T, S, "r")
    plt.xlim((tMin, tMax))
    plt.title("Original signal")

    plt.subplot(r, c, 2)
    plt.plot(T, S - np.sum(C_IMFs, axis=0), "r")
    plt.xlim((tMin, tMax))
    plt.title("Residuum")

    for num in range(imfNo):
        plt.subplot(r, c, num + 3)
        plt.plot(T, C_IMFs[num], "g")
        plt.xlim((tMin, tMax))
        plt.title("Imf " + str(num + 1))

    plt.show()
