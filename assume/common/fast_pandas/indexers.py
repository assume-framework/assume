# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from assume.common.fast_pandas.series import FastSeries

# a tuple, not a `|` union: a union inside isinstance is rebuilt on every call
_POSITION = (int, np.integer, slice)


class FastSeriesILocIndexer:
    def __init__(self, series: FastSeries):
        self._series = series

    def __getitem__(self, item: int | slice) -> float | np.ndarray:
        """
        Retrieve item(s) using integer-based indexing, with numpy (and pandas) semantics:
        negative positions count from the end, slice bounds are clipped and steps may be negative.

        Raises:
            IndexError: If an integer position is out of bounds.
            TypeError: If the index type is unsupported.
        """
        if not isinstance(item, _POSITION):
            raise TypeError(
                f"Unsupported index type for iloc: {type(item)}. Must be int or slice."
            )
        return self._series._data[item]

    def __setitem__(self, item: int | slice, value: float | np.ndarray):
        """
        Assign value(s) using integer-based indexing, with the same semantics as ``__getitem__``.

        Raises:
            IndexError: If an integer position is out of bounds.
            TypeError: If the index type is unsupported.
            ValueError: If the length of the value does not match the slice length.
        """
        if not isinstance(item, _POSITION):
            raise TypeError(
                f"Unsupported index type for iloc: {type(item)}. Must be int or slice."
            )
        if isinstance(item, slice) and not np.isscalar(value):
            slice_length = len(self._series._data[item])
            if len(value) != slice_length:
                raise ValueError(
                    f"Length of value ({len(value)}) does not match the length of the slice "
                    f"({slice_length})."
                )
        self._series._data[item] = value
