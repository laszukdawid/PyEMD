import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicHermiteSpline, CubicSpline, PchipInterpolator, PPoly
from scipy.linalg import solve_banded


def cubic_spline_3pts(x, y, T):
    """
    Apparently scipy.interpolate.interp1d does not support
    cubic spline for less than 4 points.
    """
    x0, x1, x2 = x
    y0, y1, y2 = y

    x1x0, x2x1 = x1 - x0, x2 - x1
    y1y0, y2y1 = y1 - y0, y2 - y1
    _x1x0, _x2x1 = 1.0 / x1x0, 1.0 / x2x1

    m11, m12 = 2 * _x1x0, _x1x0
    m21, m22, m23 = _x1x0, 2.0 * (_x1x0 + _x2x1), _x2x1
    m32, m33 = _x2x1, 2.0 * _x2x1

    v1 = 3 * y1y0 * _x1x0 * _x1x0
    v3 = 3 * y2y1 * _x2x1 * _x2x1
    v2 = v1 + v3

    c0 = m12 / m11
    d0 = v1 / m11
    denom1 = m22 - m21 * c0
    c1 = m23 / denom1
    d1 = (v2 - m21 * d0) / denom1
    denom2 = m33 - m32 * c1
    k2 = (v3 - m32 * d1) / denom2
    k1 = d1 - c1 * k2
    k0 = d0 - c0 * k1

    a1 = k0 * x1x0 - y1y0
    b1 = -k1 * x1x0 + y1y0
    a2 = k1 * x2x1 - y2y1
    b2 = -k2 * x2x1 + y2y1

    mask = (T >= x0) & (T <= x2)
    t = T[mask]
    split = t < x1
    t1 = (t[split] - x0) / x1x0
    t2 = (t[~split] - x1) / x2x1
    t11, t22 = 1.0 - t1, 1.0 - t2

    q1 = t11 * y0 + t1 * y1 + t1 * t11 * (a1 * t11 + b1 * t1)
    q2 = t22 * y1 + t2 * y2 + t2 * t22 * (a2 * t22 + b2 * t2)
    q = np.concatenate((q1, q2))

    return t, q


def akima(X, Y, x):
    spl = Akima1DInterpolator(X, Y)
    return spl(x)


def cubic_hermite(X, Y, x):
    dydx = np.gradient(Y, X)
    spl = CubicHermiteSpline(X, Y, dydx)
    return spl(x)


def cubic(X, Y, x):
    """1D not-a-knot cubic spline equivalent to ``CubicSpline(X, Y)(x)``.

    Solves the tridiagonal system directly via ``scipy.linalg.solve_banded`` and
    constructs a fast ``PPoly`` to avoid SciPy's redundant input-validation overhead.
    Falls back to ``CubicSpline`` for non-1D, non-finite, or <4-knot inputs.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    n = X_arr.size
    if X_arr.ndim != 1 or Y_arr.ndim != 1 or n != Y_arr.size or n < 4:
        return CubicSpline(X, Y)(x)

    dx = X_arr[1:] - X_arr[:-1]
    if not (dx > 0).all() or not np.isfinite(Y_arr).all():
        return CubicSpline(X, Y)(x)

    slope = (Y_arr[1:] - Y_arr[:-1]) / dx

    A = np.zeros((3, n), dtype=np.float64)
    b = np.empty(n, dtype=np.float64)

    dx_prev = dx[:-1]
    dx_next = dx[1:]
    A[1, 1:-1] = 2.0 * (dx_prev + dx_next)
    A[0, 2:] = dx_prev
    A[2, :-2] = dx_next
    b[1:-1] = 3.0 * (dx_next * slope[:-1] + dx_prev * slope[1:])

    # Not-a-knot boundary conditions
    dx0, dx1 = dx[0], dx[1]
    d0 = dx0 + dx1
    A[1, 0] = dx1
    A[0, 1] = d0
    b[0] = ((dx0 + 2.0 * d0) * dx1 * slope[0] + dx0 * dx0 * slope[1]) / d0

    dxm2, dxm1 = dx[-2], dx[-1]
    dm = dxm2 + dxm1
    A[1, -1] = dxm2
    A[2, -2] = dm
    b[-1] = (dxm1 * dxm1 * slope[-2] + (2.0 * dm + dxm1) * dxm2 * slope[-1]) / dm

    s = solve_banded((1, 1), A, b, overwrite_ab=True, overwrite_b=True, check_finite=False)

    t = (s[:-1] + s[1:] - 2.0 * slope) / dx
    c = np.empty((4, n - 1), dtype=np.float64)
    c[0] = t / dx
    c[1] = (slope - s[:-1]) / dx - t
    c[2] = s[:-1]
    c[3] = Y_arr[:-1]

    spl = PPoly.construct_fast(c, X_arr, extrapolate=True)
    return spl(x)


def pchip(X, Y, x):
    spl = PchipInterpolator(X, Y)
    return spl(x)
