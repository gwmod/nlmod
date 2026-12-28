import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import nlmod


@pytest.mark.parametrize("vertex", [True, False])
def test_layer_boxplot(vertex):
    da = xr.DataArray(
        [[1, 3, 100], [4, np.nan, 8], [np.nan, np.nan, 6]],
        dims=("layer", "icell2d"),
        coords={"layer": ["sand", "clay", "peat"]},
        name="kh",
    )
    if not vertex:
        da = da.rename(icell2d="x").expand_dims(y=[0])
    mask = da.isel(layer=0, drop=True) < 100
    fig, ax = plt.subplots()
    try:
        result = nlmod.plot.layer_boxplot(
            da, mask=mask, ax=ax, medianprops={"label": "median"}
        )
        fig.canvas.draw()
        assert result is ax
        assert ax.yaxis_inverted()
        assert ax.get_xlabel() == "kh"
        assert [t.get_text() for t in ax.get_yticklabels()] == ["sand", "clay", "peat"]
        medians = [
            line.get_xdata()[0] for line in ax.lines if line.get_label() == "median"
        ]
        np.testing.assert_allclose(medians, [2, 4, np.nan])
    finally:
        plt.close(fig)


def test_layer_boxplot_without_mask():
    da = xr.DataArray([[1, 2], [3, 4]], dims=("layer", "icell2d"))
    ax = nlmod.plot.layer_boxplot(da)
    try:
        assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "1"]
    finally:
        plt.close(ax.figure)


def test_layer_boxplot_invalid_dimensions():
    da = xr.DataArray([[1, 2], [3, 4]], dims=("layer", "icell2d"))
    with pytest.raises(ValueError, match="layer"):
        nlmod.plot.layer_boxplot(da.isel(layer=0))
    with pytest.raises(ValueError, match="mask"):
        nlmod.plot.layer_boxplot(da, mask=xr.DataArray([True], dims="x"))
    da = da.assign_coords(icell2d=[0, 1])
    with pytest.raises(ValueError, match="align"):
        nlmod.plot.layer_boxplot(da, mask=da.assign_coords(icell2d=[1, 2]) > 0)
