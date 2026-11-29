from functools import cache
from typing import Optional, Tuple

import numpy as np


def get_timeline(range_max: int, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Returns timeline array for requirements.

    Parameters
    ----------
    range_max : int
        Largest value in range. Assume `range(range_max)`. Commonly that's length of the signal.
    dtype : np.dtype
        Minimal definition type. Returned timeline will have dtype that's the same or with higher byte size.

    """
    if range_max < 0:
        raise ValueError("range_max must be non-negative, got {}.".format(range_max))
    if range_max == 0:
        return np.arange(0, 0, dtype=dtype)

    if dtype is not None:
        dt = np.dtype(dtype)
        max_index = range_max - 1
        if np.issubdtype(dt, np.integer):
            if max_index > np.iinfo(dt).max:
                dt = np.dtype(smallest_inclusive_dtype(dt, range_max))
        elif np.issubdtype(dt, np.floating):
            # Consecutive integers are exact up to 2**(nmant + 1)
            if max_index > (1 << (np.finfo(dt).nmant + 1)):
                for candidate in (np.float16, np.float32, np.float64):
                    if max_index <= (1 << (np.finfo(candidate).nmant + 1)):
                        dt = np.dtype(candidate)
                        break
                else:
                    raise ValueError(
                        "Requested timeline length {} exceeds exact integer precision of float64.".format(range_max)
                    )
        dtype = dt

    return np.arange(0, range_max, dtype=dtype)


def smallest_inclusive_dtype(ref_dtype: np.dtype, ref_value) -> np.dtype:
    """Returns a numpy dtype with the same base as reference dtype (ref_dtype)
    but with the range that includes reference value (ref_value).

    Parameters
    ----------
    ref_dtype : dtype
         Reference dtype. Used to select the base, i.e. int or float, for returned type.
    ref_value : value
        A value which needs to be included in returned dtype. Value will be typically int or float.

    """
    # Integer path
    if np.issubdtype(ref_dtype, np.integer):
        for dtype in [np.uint16, np.uint32, np.uint64]:
            if ref_value < np.iinfo(dtype).max:
                return dtype
        max_val = np.iinfo(np.uint64).max
        raise ValueError("Requested too large integer range. Exceeds max( uint64 ) == '{}.".format(max_val))

    # Float path
    if np.issubdtype(ref_dtype, np.floating):
        for dtype in [np.float16, np.float32, np.float64]:
            if ref_value < float(np.finfo(dtype).max):
                return dtype
        max_val = np.finfo(np.float64).max
        raise ValueError("Requested too large integer range. Exceeds max( float64 ) == '{}.".format(max_val))

    raise ValueError("Unsupported dtype '{}'. Only intX and floatX are supported.".format(ref_dtype))


@cache
def deduce_common_type(xtype: np.dtype, ytype: np.dtype) -> np.dtype:
    if xtype == ytype:
        return xtype
    if np.version.version[0] == "1":
        dtype = np.find_common_type([xtype, ytype], [])
    else:
        dtype = np.promote_types(xtype, ytype)
    return dtype


def unify_types(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dtype = deduce_common_type(x.dtype, y.dtype)
    if x.dtype != dtype:
        x = x.astype(dtype)
    if y.dtype != dtype:
        y = y.astype(dtype)

    return x, y
