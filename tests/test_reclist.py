import numpy as np
import pytest
import xarray as xr

import nlmod


@pytest.mark.parametrize("vertex", [False, True])
@pytest.mark.parametrize("layered_mask", [False, True])
def test_reclist_mixed_columns(vertex, layered_mask):
    dims = ("icell2d",) if vertex else ("y", "x")
    values = np.array([10, 20]) if vertex else np.array([[10, 20]])
    ds = xr.Dataset(
        {
            "level": (dims, values),
            "salt": (("layer", *dims), np.stack([values, values + 1])),
        }
    )
    mask = (ds.salt == 21) if layered_mask else (ds.level == 20)
    records = nlmod.grid.da_to_reclist(
        ds,
        mask,
        col1="level",
        col2=ds.salt,
        col3=3.0,
        aux=["salt", "level", 4.0],
        layer=1,
        only_active_cells=False,
    )
    cell = (1, 1) if vertex else (1, 0, 1)
    assert records == [(cell, 20, 21, 3.0, 21, 20, 4.0)]


def test_reclist_column_order():
    ds = xr.Dataset()
    mask = xr.DataArray([True, False], dims="icell2d")
    assert nlmod.grid.da_to_reclist(ds, mask, only_active_cells=False) == [((0, 0),)]
    with pytest.raises(ValueError, match="col2"):
        nlmod.grid.da_to_reclist(ds, mask, col2=1, only_active_cells=False)
    with pytest.raises(ValueError, match="col3"):
        nlmod.grid.da_to_reclist(ds, mask, col1=1, col3=1, only_active_cells=False)


def test_reclist_source_and_output_cells():
    ds = xr.Dataset({"head": (("layer", "y", "x"), [[[1.0, 2.0]]])})
    indices = np.where(ds["head"] == 2.0)
    assert nlmod.grid.lrc_to_reclist([1], [0], [0], indices, ds, "head") == [
        ((1, 0, 0), 2.0)
    ]
    for position, record in [(1, (2.0, (0, 0, 1), 3)), (None, (2.0, 3))]:
        assert nlmod.grid.cols_to_reclist(
            ds, indices, "head", 3, cellid_column=position
        ) == [record]
