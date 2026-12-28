import numpy as np
import pandas as pd
import pytest
import xarray as xr

from nlmod.gwf.surface_water import build_spd


@pytest.mark.parametrize("layer_method", ["lay_of_rbot", "distribute_cond_over_lays"])
@pytest.mark.parametrize("vertex", [False, True])
def test_build_spd_custom_domain(layer_method, vertex):
    dims = ("icell2d",) if vertex else ("y", "x")
    shape = (2,) if vertex else (1, 2)
    top = xr.DataArray(np.ones(shape), dims=dims)
    ds = xr.Dataset(
        {"top": top, "botm": -top.expand_dims(layer=[0])},
        attrs={"gridtype": "vertex" if vertex else "structured"},
    )
    ds["kh"] = xr.ones_like(ds.botm)
    ds["mask"] = (dims, np.array([False, True]).reshape(shape))
    cells = pd.DataFrame(
        {"stage": 1.0, "rbot": 0.0, "cond": 2.0},
        index=[0, 1] if vertex else [(0, 0), (0, 1)],
    )

    def records(**kwargs):
        return build_spd(cells, "RIV", ds, layer_method, silent=True, **kwargs)

    assert len(records()) == 2
    expected = [[(0, 1) if vertex else (0, 0, 1), 1.0, 2.0, 0.0]]
    assert records(active_domain="mask") == expected
    assert records(active_domain=ds["mask"]) == expected
    assert "active_domain" not in ds
    ds["active_domain"] = ds["mask"]
    assert records() == expected


def test_build_spd_custom_domain_per_layer():
    ds = xr.Dataset(
        {
            "top": ("icell2d", [2.0]),
            "botm": (("layer", "icell2d"), [[1.0], [0.0]]),
            "kh": (("layer", "icell2d"), [[1.0], [1.0]]),
        },
        attrs={"gridtype": "vertex"},
    )
    active = ds.botm < 1.0
    cells = pd.DataFrame({"stage": [2.0], "rbot": [1.5], "cond": [2.0]})
    assert build_spd(cells, "DRN", ds, silent=True, active_domain=active) == [
        [(1, 0), 2.0, 2.0]
    ]
