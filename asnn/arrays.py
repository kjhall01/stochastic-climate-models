"""Boundaries between labeled climate fields, xarray callers and PyTorch kernels."""
import xtorch as xt


def as_field(array):
    return array if isinstance(array, xt.DataArray) else xt.DataArray.from_xarray(array)


def tensor(array):
    return array.data if isinstance(array, xt.DataArray) else array
