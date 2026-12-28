import numpy as np
import pytest
import xarray as xr

import nlmod


@pytest.fixture
def make_model(monkeypatch):
    monkeypatch.setattr(nlmod.util, "get_exe_path", lambda **kwargs: "mf6")
    layers = xr.Dataset(
        coords={"layer": ["inactive", "active"], "x": [0.5, 1.5], "y": [1.5, 0.5]},
        attrs={"extent": [0, 2, 0, 2]},
    )
    layers["top"] = (("y", "x"), np.ones((2, 2)))
    layers["botm"] = (
        ("layer", "y", "x"),
        np.array([np.ones((2, 2)), np.zeros((2, 2))]),
    )
    layers["kh"] = xr.ones_like(layers.botm)
    layers["kv"] = xr.ones_like(layers.botm)

    def create(**kwargs):
        return nlmod.to_model_ds(layers, delr=1.0, **kwargs)

    return create


@pytest.mark.parametrize("remove", [False, True])
def test_remove_inactive_layers(make_model, remove):
    ds = make_model(remove_inactive_layers=remove)
    assert ds.layer.values.tolist() == (
        ["active"] if remove else ["inactive", "active"]
    )
    with pytest.warns(DeprecationWarning, match="remove_inactive_layers"):
        legacy = make_model(remove_nan_layers=remove)
    xr.testing.assert_equal(legacy, ds)


def test_remove_inactive_layers_default(make_model):
    assert make_model().layer.values.tolist() == ["active"]
    with pytest.raises(TypeError, match="remove_nan_layers"):
        make_model(remove_inactive_layers=False, remove_nan_layers=True)
