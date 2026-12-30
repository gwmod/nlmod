import os

import flopy
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import util
import xarray as xr
from shapely.geometry import box

import nlmod


def get_ds_and_gdf():
    model_name = "sw"
    model_ws = os.path.join(util.get_model_data_dir(), model_name)
    extent = [119000, 120000, 523000, 524000]
    ds = nlmod.get_ds(extent, model_ws=model_ws, model_name=model_name)
    ds = nlmod.time.set_ds_time(ds, time=[365.0], start=pd.Timestamp.today())
    fname = os.path.join(ds.model_ws, "sw_gdf.gpkg")
    if not os.path.isfile(fname):
        gdf = nlmod.gwf.surface_water.get_gdf(ds)
        gdf.to_file(fname)
    gdf = gpd.read_file(fname)
    gdf["cellid"] = [eval(x) for x in gdf["cellid"]]
    gdf = gdf.set_index("cellid")
    return ds, gdf


def test_gdf_to_seasonal_pkg():
    ds, gdf = get_ds_and_gdf()

    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)

    for layer_method in ["lay_of_rbot" and "distribute_cond_over_lays"]:
        nlmod.gwf.surface_water.gdf_to_seasonal_pkg(
            gdf, gwf, ds, pkg="DRN", layer_method=layer_method
        )


def test_get_seaonal_timeseries():
    extent = [119000, 120000, 523000, 524000]
    ds = nlmod.get_ds(extent)
    time = pd.date_range("2020", "2025", freq="MS")
    ds = nlmod.time.set_ds_time(ds, start="2019", time=time)
    s = nlmod.gwf.surface_water.get_seaonal_timeseries(ds, 1.0, 0.0)
    assert s.index[0] <= pd.to_datetime(ds.time.start)
    assert s.index[-1] >= ds.time[-1]


def test_gdf_lake():
    model_name = "la"
    model_ws = os.path.join(util.get_model_data_dir(), model_name)
    ds = nlmod.get_ds(
        [170000, 171000, 550000, 551000], model_ws=model_ws, model_name=model_name
    )
    ds = nlmod.time.set_ds_time(ds, time=[1], start=pd.Timestamp.today())
    ds = nlmod.dims.refine(ds)
    dims = ("time", "icell2d")
    size = (len(ds.time), len(ds.icell2d))
    ds["recharge"] = dims, np.full(size, 0.002)
    ds["evaporation"] = dims, np.full(size, 0.001)

    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    nlmod.sim.ims(sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)

    ds["lake_evap"] = (("time",), [0.0004])

    # add lake with outlet and evaporation
    gdf_lake = gpd.GeoDataFrame(
        {
            "name": ["lake_0", "lake_0", "lake_1"],
            "strt": [1.0, 1.0, 2.0],
            "clake": [10.0, 10.0, 10.0],
            "EVAPORATION": ["lake_evap", "lake_evap", "lake_evap"],
            "lakeout": ["lake_1", "lake_1", None],
            "outlet_invert": ["use_elevation", "use_elevation", None],
        },
        index=[14, 15, 16],
    )

    rainfall, evaporation = nlmod.gwf.copy_meteorological_data_from_ds(
        gdf_lake, ds, boundname_column="name"
    )
    # do not pass evaporation to lake_from_gdf, as we have specified it in gdf_lake
    nlmod.gwf.lake_from_gdf(
        gwf, gdf_lake, ds, boundname_column="name", rainfall=rainfall
    )

    # remove lake package
    gwf.remove_package("LAK_0")

    # add lake with outlet and inflow
    ds["inflow"] = (("time",), [100.0])
    gdf_lake = gpd.GeoDataFrame(
        {
            "name": ["lake_0", "lake_0", "lake_1"],
            "strt": [1.0, 1.0, 2.0],
            "clake": [10.0, 10.0, 10.0],
            "INFLOW": ["inflow", "inflow", None],
            "lakeout": [
                "lake_1",
                "lake_1",
                -1,
            ],  # lake 0 overflows in lake 1, the outlet from lake 1 is removed from the model
            "outlet_invert": [0, 0, None],
        },
        index=[14, 15, 16],
    )

    nlmod.gwf.lake_from_gdf(gwf, gdf_lake, ds, boundname_column="name")


@pytest.mark.parametrize("pkg", ["DRN", "GHB", "RIV"])
def test_build_spd_missing_rbot(pkg):
    ds = xr.Dataset(
        {
            "top": ("icell2d", [0.0]),
            "botm": (("layer", "icell2d"), [[-1.0], [-5.0]]),
            "kh": (("layer", "icell2d"), [[10.0], [10.0]]),
        },
        coords={"layer": [0, 1], "icell2d": [0]},
        attrs={"gridtype": "vertex"},
    )
    cells = gpd.GeoDataFrame({"stage": [-0.5], "cond": [2.0]})
    build_spd = nlmod.gwf.surface_water.build_spd
    expected = [(0, 0), -0.5, 2.0]
    if pkg == "RIV":
        expected.append(-0.5)

    for data in (cells, cells.assign(rbot=None), cells.assign(rbot=np.nan)):
        assert build_spd(data, pkg, ds, silent=True) == [expected]
        with pytest.raises(ValueError, match="Missing rbot"):
            build_spd(data, pkg, ds, "distribute_cond_over_lays", silent=True)

    # A time series name cannot be used as a bottom elevation.
    with pytest.raises(ValueError, match="Missing rbot"):
        build_spd(cells.assign(stage="level"), pkg, ds, silent=True)

    # Diagnostics must also work without optional area and bottom columns.
    for cond in (np.nan, -1.0):
        with pytest.raises(ValueError, match=r"Conductance is .*BL=-0\.5"):
            build_spd(cells.assign(cond=cond), pkg, ds, silent=True)

    # An explicit bottom selects the deeper layer even with a shallow stage.
    cells["rbot"] = -2.0
    assert build_spd(cells, pkg, ds, silent=True)[0][0] == (1, 0)
    records = build_spd(cells, pkg, ds, "distribute_cond_over_lays", silent=True)
    assert [row[0] for row in records] == [(0, 0), (1, 0)]
    assert sum(row[2] for row in records) == pytest.approx(2.0)


def test_aggregate():
    ds, gdf = get_ds_and_gdf()
    gdf = gdf.reset_index()
    gdf["stage"] = gdf[["summer_stage", "winter_stage"]].mean(1)
    gdf["botm"] = gdf["bottom_height"]
    mask = gdf["botm"].isna()
    gdf.loc[mask, "botm"] = gdf.loc[mask, "stage"] - 0.5
    gdf["c0"] = 1.0

    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)
    for method in ["area_weighted", "max_area", "de_lange"]:
        celldata = nlmod.gwf.aggregate(gdf, method, ds=ds)
        assert not celldata.isna().any(axis=None)
        riv_spd = nlmod.gwf.surface_water.build_spd(celldata, "RIV", ds)
        flopy.mf6.ModflowGwfriv(gwf, stress_period_data=riv_spd)


def _get_lake_model(model_name):
    model_ws = os.path.join(util.get_model_data_dir(), model_name)
    ds = nlmod.get_ds(
        [170000, 171000, 550000, 551000], model_ws=model_ws, model_name=model_name
    )
    ds = nlmod.time.set_ds_time(ds, time=[1], start=pd.Timestamp.today())
    ds = nlmod.dims.refine(ds)

    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    nlmod.sim.ims(sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)
    return ds, gwf


def test_lake_from_gdf_aggregates_pieces_per_cell():
    """Multiple pieces of a lake in one cell merge into a single connection.

    A lake commonly intersects a grid cell in multiple polygon pieces (e.g. after
    nlmod.grid.gdf_to_grid). Each piece should contribute conductance for its own
    area, and the pieces should collapse to a single lake-GWF connection per cell,
    like nlmod.gwf.surface_water.aggregate already does for RIV/DRN celldata.
    """
    ds, gwf = _get_lake_model("lp")

    # lake_0 covers cell 14 with two pieces (6000 m2 at clake=10 and 2000 m2 at
    # clake=20) and cell 15 with one piece (10000 m2, the full cell, at clake=10)
    gdf_lake = gpd.GeoDataFrame(
        {
            "name": ["lake_0", "lake_0", "lake_0"],
            "strt": [1.0, 1.0, 1.0],
            "clake": [10.0, 20.0, 10.0],
        },
        geometry=[
            box(0, 0, 100, 60),
            box(0, 60, 50, 100),
            box(100, 0, 200, 100),
        ],
        index=[14, 14, 15],
    )

    lak = nlmod.gwf.lake_from_gdf(gwf, gdf_lake, ds, boundname_column="name")

    conns = lak.connectiondata.array
    assert len(conns) == 2, "pieces within a cell should merge to one connection"
    bedleak = {
        cellid[-1]: bl
        for (_, _, cellid, *_), bl in zip(
            conns.tolist(), conns["bedleak"], strict=False
        )
    }
    # bedleak * cell_area == sum(piece_area / clake), cell area is 10000 m2
    assert bedleak[14] == pytest.approx((6000.0 / 10.0 + 2000.0 / 20.0) / 10000.0)
    assert bedleak[15] == pytest.approx((10000.0 / 10.0) / 10000.0)
    assert lak.packagedata.array[0][2] == 2  # nlakeconn counts cells, not pieces


def test_lake_from_gdf_accepts_floating_point_strt_noise():
    """Float-level noise in per-cell strt values is accepted as a single value.

    Aggregated inputs (e.g. area-weighted stages per cell) carry float-level noise;
    a single-value check with exact equality rejects them for no physical reason.
    """
    ds, gwf = _get_lake_model("ln")

    gdf_lake = gpd.GeoDataFrame(
        {
            "name": ["lake_0", "lake_0"],
            "strt": [1.0, 1.0 + 1e-12],
            "clake": [10.0, 10.0],
        },
        index=[14, 15],
    )

    lak = nlmod.gwf.lake_from_gdf(gwf, gdf_lake, ds, boundname_column="name")
    assert lak.packagedata.array[0][1] == pytest.approx(1.0)
