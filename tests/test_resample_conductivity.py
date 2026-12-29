import numpy as np
import pytest
import xarray as xr

import nlmod
from nlmod.dims.resample import structured_da_to_ds


@pytest.fixture
def layers():
    coords = {"x": [0.5, 1.5, 2.5, 3.5], "y": [3.5, 2.5, 1.5, 0.5], "layer": ["A"]}
    ds = xr.Dataset(coords=coords, attrs={"extent": [0, 4, 0, 4]})
    ds["top"] = (("y", "x"), np.full((4, 4), 5.0))
    ds["botm"] = (("layer", "y", "x"), np.zeros((1, 4, 4)))
    ds["kh"] = (("layer", "y", "x"), np.tile([1.0, 3.0], (1, 4, 2)))
    ds["kv"] = ds.kh.copy()
    return ds


def test_conductivity_methods(layers, monkeypatch):
    monkeypatch.setattr(nlmod.util, "get_exe_path", lambda **kwargs: "mf6")
    methods = {"kh": "average", "kv": "harmonic"}
    original = layers.copy(deep=True)
    default = nlmod.to_model_ds(layers, delr=2.0)
    model = nlmod.to_model_ds(layers, delr=2.0, method=methods)
    np.testing.assert_allclose(model.kh, 2.0)
    np.testing.assert_allclose(model.kv, 1.5)
    xr.testing.assert_identical(default.top, model.top)
    assert model.layer.equals(layers.layer)
    updated = nlmod.grid.update_ds_from_layer_ds(default, layers, method=methods)
    xr.testing.assert_allclose(updated.kh, model.kh)
    xr.testing.assert_allclose(updated.kv, model.kv)
    xr.testing.assert_identical(layers, original)


def test_harmonic_missing_and_zero(layers):
    ds = nlmod.dims.resample.ds_to_structured_grid(layers, layers.extent, 2.0)
    layers.kv[0, :2, 0] = np.nan
    layers.kv[0, :2, 2:] = np.nan
    layers.kv[0, 2, 0] = 0
    result = structured_da_to_ds(layers.kv, ds, method="harmonic")
    np.testing.assert_allclose(result, [[[3.0, np.nan], [0.0, 1.5]]])
    layers.kv[0, 2, 0] = -1
    with pytest.raises(ValueError, match="negative"):
        structured_da_to_ds(layers.kv, ds, method="harmonic")


def test_harmonic_weighted_overlap(layers):
    # Each target column covers one whole source column and half of the next.
    ds = nlmod.dims.resample.ds_to_structured_grid(layers, [0, 3, 0, 4], 1.5, 2.0)
    layers.kv.attrs["units"] = "m/d"
    result = structured_da_to_ds(layers.kv, ds, method="harmonic")
    np.testing.assert_allclose(result, 1.5 / (1 + 0.5 / 3))
    assert result.attrs["units"] == "m/d"


def test_harmonic_explicit_nodata(layers):
    ds = nlmod.dims.resample.ds_to_structured_grid(layers, layers.extent, 2.0)
    layers.kv[0, :2, 0] = -999
    layers.kv[0, :2, 2:] = -999
    result = structured_da_to_ds(layers.kv, ds, method="harmonic", nodata=-999)
    np.testing.assert_allclose(result, [[[3.0, -999], [1.5, 1.5]]])


def test_no_averaging_with_nonuniform_target(layers):
    with pytest.raises(ValueError, match="uniform"):
        nlmod.dims.resample.ds_to_structured_grid(
            layers,
            layers.extent,
            np.array([1.0, 3.0]),
            np.array([2.0, 2.0]),
            method={"kv": "harmonic"},
        )
