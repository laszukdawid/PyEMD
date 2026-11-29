Speedup tricks
==============

EMD is inherently slow with little chances on improving its performance. This is mainly due to it being a serial method. That's both on within IMF stage, i.e. iterative sifting, or between IMFs, i.e. the next IMF depends on the previous. On top of that, the common configuration of the EMD uses the natural cubic spline to span envelopes, which in turn additionally decreases performance since it depends on all extrema in the signal.

Since the EMD is the basis for other methods like EEMD and CEEMDAN these will also suffer from the same problem. What's more, these two methods perform the EMD many (hundreds) times which significantly increases any imperfections. It is expected that when it'll take more than a minute to perform an EEMD/CEEMDAN with default settings on a 10k+ samples long signal with a "medium complexity". There are, however, a couple of tweaks one can do to do make the computation finish sooner.

Sections below describe a tweaks one can do to improve performance of the EMD. In short, these changes are:

- `Parallel execution`_ (enabled by default for EEMD/CEEMDAN)
- `Change data type`_ (downscale)
- `Change spline method`_ to piecewise
- `Decrease number of trials`_
- `Limit numer of output IMFs`_


Parallel execution
------------------

**This is enabled by default since version 1.8.0.**

EEMD and CEEMDAN can take advantage of multiple CPU cores to speed up computation significantly. Both methods run multiple independent EMD decompositions on noise-perturbed signals, making them well-suited for parallel execution.

As of version 1.8.0, both EEMD and CEEMDAN have ``parallel=True`` by default and will automatically use all available CPU cores. This typically provides near-linear speedup with the number of cores.

To explicitly control parallelization::

    from PyEMD import EEMD, CEEMDAN

    # Use all available CPUs (default behavior)
    eemd = EEMD(trials=100)

    # Use specific number of processes
    eemd = EEMD(trials=100, processes=4)

    # Disable parallelization (for debugging or very small workloads)
    eemd = EEMD(trials=100, parallel=False)

.. note::
    Both ``EEMD`` and ``CEEMDAN`` collect trial results in deterministic order, so
    setting ``noise_seed()`` (or ``seed`` in ``CEEMDAN``) produces identical results
    under both ``parallel=True`` and ``parallel=False``.

**When to disable parallelization:**

- For very short signals (< 100 samples) where multiprocessing overhead exceeds the benefit
- For very few trials (< 4) where overhead isn't amortized
- When debugging or profiling


Change data type
----------------

Many programming frameworks by default casts numerical values to the largest data type it has. In case of Python's Numpy that's going to be numpy.float64. It's unlikely that one needs such resolution when using EMD [*]_. A suggestion is to downcast your data, e.g. to float16. The PyEMD should handle the same data type without upcasting but it can be additionally enforce a specific data type.  To enable data type enforcement one needs to pass the DTYPE, i.e. ::

    from PyEMD import EMD

    emd = EMD(DTYPE=np.float16)

Change spline method
--------------------

EMD was presented with the natural cubic spline method to span envelopes and that's the default option in the PyEMD. It's great for signals with not many extrema but its not suggested for longer/more complex signals. The suggestion is to change the spline method to some piecewise splines like 'Akima' or 'piecewise cubic'.

Example: ::

    from PyEMD import EEMD

    eemd = EEMD(spline_kind='akima')

Decrease number of trials
----------------------------

This relates more to EEMD and CEEMDAN since they perform an EMD a multiple times with slightly modified signal. It's difficult to choose a correct number of iterations. This definitely relates to the signal in question. The more iterations the more certain that the solution is convergent but there is likely a point beyond which more evaluations change little. On the other side, the quicker we can get output the quicker we can use it.

In the PyEMD, the number of iterations is referred to by `trials` and it's an explicit parameter to EEMD and CEEMDAN. The default value was selected arbitrarily and it's most likely wrong. An example on updating it: ::

    from PyEMD import CEEMDAN

    ceemdan = CEEMAN(trials=20)

Limit numer of output IMFs
--------------------------

Each method, by default, will perform decomposition until all components are returned. However, many use cases only require the first component. One can limit the number of returned components by setting up an implicit variable `max_imf` to the desired value.

Example: ::

    from PyEMD import EEMD

    eemd = EEMD(max_imfs=2)


Implementation notes
--------------------

The following implementation-level optimizations have been benchmarked in the
project to avoid repeating the same investigations:

- Reusing already detected extrema when constructing EMD envelopes removes one
  duplicate extrema scan per sift iteration. This keeps the decomposition output
  identical and measured about 4--8% faster on deterministic 400--4000 sample
  signals used in local benchmarks.
- Carrying post-sift extrema across iterations in ``EMD.emd``, vectorizing
  ``check_imf`` (replacing Python ``max``/``min`` and ``np.sum(a * a)`` with
  NumPy ``.max()``/``.min()`` and ``np.dot``), tightening
  ``_find_extrema_simple`` (single ``nonzero`` scan and zero-alloc ``.all()``
  checks), and short-circuiting ``spline_points`` domain slicing when extrema
  already cover ``[T[0], T[-1]]`` measured 15--45% faster across EMD scaling
  benchmarks (500--10,000 samples) and 15--21% faster for EEMD.
- Linear spline envelopes use ``numpy.interp`` instead of constructing a SciPy
  ``interp1d(kind="linear")`` object for every envelope. This keeps linear
  interpolation values identical and measured about 30% faster end-to-end for
  ``spline_kind="linear"`` on a 4000 sample benchmark signal.
- The special 3-point cubic helper avoids a generic ``numpy.linalg.solve`` for a
  fixed tridiagonal 3x3 system. The isolated helper benchmark measured about
  29% faster on the project cubic-3-point benchmark setup, with values matching
  the previous solve-based implementation within tight numerical tolerance.
- ``prepare_points_simple`` uses boolean masks instead of ``numpy.delete`` when
  removing duplicate mirrored extrema. The duplicate-filter operation is roughly
  70--110% faster in isolation while preserving the previous behavior of keeping
  the last point in duplicate runs. End-to-end impact is expected to be small
  because cubic spline construction remains the dominant cost.
- Replacing repeated ``vstack`` growth in the EMD loop with list accumulation was
  tested but not kept. It was neutral to slightly faster for small signals and
  slightly slower for a 4000 sample signal because the algorithm still needs
  array views for residual and stopping checks.
- Reworking residual/IMF accumulation can easily change trend and residue
  behavior. A naive residual reuse attempt failed existing trend/default EMD
  tests, so this should only be revisited with dedicated equivalence tests.
- Caching ``spline_kind.lower()``/dispatch was tested but not kept. Direct spline
  calls improved only about 1--2%, while full EMD was neutral or slower within
  benchmark noise.
- Explicit multiprocessing chunk sizes for EEMD were tested but not kept. One
  medium benchmark showed ``imap_unordered`` chunking about 3% faster, while a
  heavier benchmark was about 4--5% slower. The variance was high, so the
  default pool scheduling was retained. Profiling showed lower parent-side pool
  wait accounting for chunked ``imap_unordered``, but no stable elapsed-time
  improvement because worker-side EMD and cubic spline construction dominate.
- EEMD and CEEMDAN pool usage now uses context managers for safer worker cleanup.
  This is primarily a lifecycle/readability improvement; timing was noisy and is
  not treated as a guaranteed speedup.
- SciPy cubic alternatives such as ``interp1d(kind="cubic")`` and
  ``make_interp_spline(k=3)`` were tested against ``CubicSpline``. They produced
  matching values for the tested inputs but were slower, so ``CubicSpline``
  remains the cubic implementation.
- Solving the 1D not-a-knot cubic spline tridiagonal system directly via
  ``scipy.linalg.solve_banded`` and constructing ``scipy.interpolate.PPoly.construct_fast``
  bypasses ``CubicSpline``'s redundant Python input-validation overhead while
  matching ``CubicSpline`` to ``~1e-13`` across randomized knot sets. This
  measured roughly 2.6x faster in isolation and delivered substantial end-to-end
  speedups on default cubic EMD, EEMD, and CEEMDAN workloads.


.. [*] I, the PyEMD's author, will go even a bit further. If one needs such large resolution then the EMD is not suitable for them. The EMD is not robust. Hundreds of iterations make any small difference to be emphasised and potentially leading to a significant change in final decomposition. This is the reason for creating EEMD and CEEMDAN which add small perturbation in a hope that the ensemble provides a robust solution.
