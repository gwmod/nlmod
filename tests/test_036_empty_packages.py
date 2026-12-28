import flopy
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import nlmod


def test_cnc_skips_inactive_cells(tmp_path, caplog):
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim)
    gwt = flopy.mf6.ModflowGwt(sim)
    ds = xr.Dataset(
        {
            "top": (("y", "x"), [[0.0, 0.0]]),
            "botm": (("layer", "y", "x"), [[[-1.0, -1.0]]]),
            "active_domain": (("y", "x"), [[False, True]]),
            "northsea": (("y", "x"), [[1, 0]]),
        },
        coords={"layer": [0]},
    )
    flopy.mf6.ModflowGwtdis(
        gwt, nrow=1, ncol=2, idomain=nlmod.layers.get_idomain(ds).values
    )
    mask = (ds["northsea"] == 1).expand_dims(layer=ds.layer)
    conc = xr.full_like(ds["botm"], 18.0)

    assert nlmod.gwt.cnc(ds, gwt, mask, conc) is None
    assert gwt.get_package("cnc") is None
    assert any(
        r.levelname == "WARNING" and "No CNC package added" in r.message
        for r in caplog.records
    )

    cnc = nlmod.gwt.cnc(ds, gwt, ~mask, conc)
    assert cnc.stress_period_data.get_data(0)["cellid"][0] == (0, 0, 1)


@pytest.mark.parametrize(("x", "top"), [(2.0, 0.0), (0.5, -2.0)])
def test_wel_skips_wells_outside_grid_or_layers(tmp_path, caplog, x, top):
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim, nper=2, perioddata=[(1.0, 1, 1.0)] * 2)
    gwf = flopy.mf6.ModflowGwf(sim)
    flopy.mf6.ModflowGwfdis(gwf, nrow=1, ncol=1, top=0.0, botm=-1.0)
    flopy.mf6.ModflowGwfnpf(gwf)
    # An existing package with records only in a later period must survive.
    late = flopy.mf6.ModflowGwfwel(
        gwf, pname="late", stress_period_data={0: [], 1: [((0, 0, 0), -1.0)]}
    )
    wells = pd.DataFrame(
        {"x": [x], "y": [0.5], "top": [top], "botm": [top - 1.0], "Q": [-1.0]}
    )

    assert nlmod.gwf.wells.wel_from_df(wells, gwf, pname="empty") is None
    assert gwf.get_package("empty") is None
    assert any(
        r.levelname == "WARNING" and "No WEL package added" in r.message
        for r in caplog.records
    )
    assert gwf.get_package("late") is late
    assert len(late.stress_period_data.get_data(1)) == 1


@pytest.fixture
def flow_model(tmp_path):
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim)
    gwf = flopy.mf6.ModflowGwf(sim)
    flopy.mf6.ModflowGwfdis(gwf, nrow=2, ncol=2, top=1.0, botm=-1.0)
    ds = xr.Dataset(
        coords={
            "layer": [0],
            "y": [1.5, 0.5],
            "x": [0.5, 1.5],
            "time": [np.datetime64("2020-01-02", "ns")],
        },
        attrs={"gridtype": "structured"},
    )
    ds.time.attrs["start"] = "2020-01-01"
    ds["top"] = (("y", "x"), np.ones((2, 2)))
    ds["botm"] = -ds.top.expand_dims(layer=ds.layer)
    ds["kh"] = xr.ones_like(ds.botm)
    ds["area"] = xr.ones_like(ds.top)
    ds["active_domain"] = xr.ones_like(ds.top, dtype=bool)
    return ds, gwf


@pytest.mark.parametrize("kind", ["rch", "evt", "drn"])
def test_empty_surface_packages(flow_model, caplog, kind):
    ds, gwf = flow_model

    def create(mask):
        if kind == "rch":
            return nlmod.gwf.rch(ds, gwf, recharge=0.001, mask=mask)
        if kind == "evt":
            return nlmod.gwf.evt(ds, gwf, rate=0.001, mask=mask)
        ds["ahn"] = ds.top.where(mask)
        return nlmod.gwf.surface_drain_from_ds(ds, gwf, resistance=2.0)

    mask = xr.zeros_like(ds.top, dtype=bool)
    assert create(mask) is None
    assert gwf.get_package(kind) is None
    assert f"No {kind.upper()} package added" in caplog.text

    mask[0, 1] = True
    package = create(mask)
    assert list(package.stress_period_data.get_data(0)["cellid"]) == [(0, 0, 1)]


@pytest.mark.parametrize("kind", ["DRN", "RIV", "GHB"])
def test_empty_seasonal_package(flow_model, caplog, kind):
    ds, gwf = flow_model
    cells = pd.DataFrame(
        {
            "cellid": [(0, 0)],
            "winter_stage": [np.nan],
            "summer_stage": [np.nan],
            "rbot": [0.0],
            "cond": [2.0],
        }
    )

    def create():
        return nlmod.gwf.gdf_to_seasonal_pkg(
            cells, gwf, ds, pkg=kind, boundname_column=None, silent=True
        )

    assert create() is None
    assert gwf.get_package(kind) is None
    assert f"No {kind} package added" in caplog.text

    # A single season with data is enough to create the package.
    cells["summer_stage"] = 0.5
    package = create()
    assert list(package.stress_period_data.get_data(0)["cellid"]) == [(0, 0, 0)]


def test_empty_polygon_hfb(flow_model, caplog):
    ds, gwf = flow_model
    zones = xr.zeros_like(ds.top)
    assert nlmod.gwf.polygon_to_hfb(zones, ds, 0.1) == []
    assert nlmod.gwf.polygon_to_hfb(zones, ds, 0.1, gwf=gwf) is None
    assert gwf.get_package("hfb") is None
    assert "No HFB package added" in caplog.text

    zones[0, 1] = 1
    package = nlmod.gwf.polygon_to_hfb(zones, ds, 0.1, gwf=gwf)
    assert len(package.stress_period_data.get_data(0)) == 1
