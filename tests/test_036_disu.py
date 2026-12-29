import flopy
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Polygon

import nlmod
from nlmod.plot import DatasetCrossSection

matplotlib.use("Agg")


def _make_base_ds(tmp_path, nlay=4, delr=100.0, extent=None, pinch_out=False):
    if extent is None:
        extent = [0.0, 400.0, 0.0, 400.0]
    layer_names = [f"L{i}" for i in range(nlay)]
    ds = nlmod.get_ds(
        extent,
        delr=delr,
        delc=delr,
        model_name="test_disu",
        model_ws=str(tmp_path),
        layer=layer_names,
        top=0.0,
        botm=[-10.0 * (i + 1) for i in range(nlay)],
        kh=[10.0, 0.1, 20.0, 15.0][:nlay],
        kv=[1.0, 0.01, 2.0, 1.5][:nlay],
    )
    if pinch_out and nlay >= 3:
        # Pinch out layer 1 on the right half (x > 200)
        botm = ds["botm"].values.copy()
        right = ds["x"].values > 200.0
        botm[1, :, right] = botm[0, :, right]
        ds["botm"].values = botm
    return ds


def test_grid_type_detection_without_attr(tmp_path):
    ds_struc = _make_base_ds(tmp_path / "struc", nlay=2)
    assert "gridtype" not in ds_struc.attrs
    assert nlmod.grid.get_grid_type(ds_struc) == "structured"
    assert nlmod.grid.is_structured(ds_struc)
    assert not nlmod.grid.is_vertex(ds_struc)
    assert not nlmod.grid.is_unstructured(ds_struc)

    ds_vert = nlmod.grid.refine(ds_struc, model_ws=str(tmp_path / "gg_v"))
    assert "gridtype" not in ds_vert.attrs
    assert nlmod.grid.get_grid_type(ds_vert) == "vertex"
    assert nlmod.grid.is_vertex(ds_vert)
    assert not nlmod.grid.is_structured(ds_vert)
    assert not nlmod.grid.is_unstructured(ds_vert)

    ds_disu = nlmod.grid.refine(
        ds_struc, model_ws=str(tmp_path / "gg_u"), gridtype="unstructured"
    )
    assert "gridtype" not in ds_disu.attrs
    assert nlmod.grid.get_grid_type(ds_disu) == "unstructured"
    assert nlmod.grid.is_unstructured(ds_disu)
    assert not nlmod.grid.is_structured(ds_disu)
    assert not nlmod.grid.is_vertex(ds_disu)
    assert "node" in ds_disu.dims
    assert "ija" in ds_disu.dims
    assert "layer" not in ds_disu.dims
    assert "layer" in ds_disu.coords


def test_layer_dependent_refine_and_schema(tmp_path):
    ds = _make_base_ds(tmp_path / "base", nlay=4, delr=100.0)
    full_poly = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0), (400, 0), (400, 400), (0, 400)])],
        crs="EPSG:28992",
    )
    # Refine top 2 layers (L0, L1) by level 1, keep L2 and L3 coarse
    ds_u = nlmod.grid.refine(
        ds,
        model_ws=str(tmp_path / "gg"),
        refinement_features=[(full_poly, 1, ["L0", "L1"])],
    )
    assert nlmod.grid.is_unstructured(ds_u)
    assert {"top", "botm", "area", "iac", "ja", "ihc", "cl12", "hwva"}.issubset(
        ds_u.data_vars
    )
    assert {"xv", "yv", "icvert"}.issubset(ds_u.data_vars)
    assert ds_u["ja"].dims == ("ija",)
    assert ds_u["top"].dims == ("node",)
    assert ds_u["botm"].dims == ("node",)

    # Top two layers should have 4x as many cells as bottom two layers
    n_l0 = int((ds_u["layer"] == "L0").sum())
    n_l1 = int((ds_u["layer"] == "L1").sum())
    n_l2 = int((ds_u["layer"] == "L2").sum())
    n_l3 = int((ds_u["layer"] == "L3").sum())
    assert n_l0 == 64
    assert n_l1 == 64
    assert n_l2 == 16
    assert n_l3 == 16
    assert ds_u.sizes["node"] == 160

    # Top nodes should be exactly L0
    top_nodes = nlmod.layers.get_top_nodes(ds_u)
    assert len(top_nodes) == 64
    assert (ds_u["layer"].sel(node=top_nodes) == "L0").all()

    # Thickness and area checks
    th = nlmod.layers.calculate_thickness(ds_u)
    np.testing.assert_allclose(th.values, 10.0)
    area = nlmod.grid.get_area(ds_u)
    np.testing.assert_allclose(area.sel(node=ds_u["layer"] == "L0").values, 2500.0)
    np.testing.assert_allclose(area.sel(node=ds_u["layer"] == "L2").values, 10000.0)

    # Modelgrid round-trip
    mg = nlmod.grid.modelgrid_from_ds(ds_u)
    assert mg.grid_type == "unstructured"
    assert mg.nnodes == 160
    ds_rt = nlmod.grid.modelgrid_to_ds(mg)
    assert nlmod.grid.is_unstructured(ds_rt)
    assert ds_rt.sizes["node"] == 160

    # NetCDF round-trip
    nc_path = tmp_path / "test_disu.nc"
    ds_u.to_netcdf(nc_path)
    with xr.open_dataset(nc_path) as ds_loaded:
        assert nlmod.grid.is_unstructured(ds_loaded)
        assert ds_loaded.sizes["node"] == 160
        assert ds_loaded.sizes["ija"] == ds_u.sizes["ija"]

    # Cache helper ds_contains
    ds_min = nlmod.cache.ds_contains(ds_u, coords_2d=True, coords_3d=True)
    assert nlmod.grid.is_unstructured(ds_min)


def test_disu_pinch_out_matches_disv_physics(tmp_path):
    """DISU with remove_inactive_nodes should match DISV (idomain=-1) heads."""
    ds_base = _make_base_ds(tmp_path / "base", nlay=3, delr=100.0, pinch_out=True)
    ds_base = nlmod.time.set_ds_time(
        ds_base, start="2020-01-01", perlen=1.0, steady=True
    )

    # Build DISV model
    ws_v = tmp_path / "model_v"
    ws_v.mkdir()
    ds_v = nlmod.grid.refine(ds_base, model_ws=str(ws_v / "gg"), gridtype="vertex")
    ds_v = nlmod.base.set_model_ws(ds_v, str(ws_v))
    sim_v = nlmod.sim.sim(ds_v)
    nlmod.sim.tdis(ds_v, sim_v)
    nlmod.sim.ims(sim_v)
    gwf_v = nlmod.gwf.gwf(ds_v, sim_v)
    nlmod.gwf.dis(ds_v, gwf_v)
    nlmod.gwf.npf(ds_v, gwf_v, save_flows=True)
    nlmod.gwf.ic(ds_v, gwf_v, starting_head=0.0)
    nlmod.gwf.oc(ds_v, gwf_v)
    # Fixed head +1 on top layer, 0 on bottom layer
    chd_v = [((0, i), 1.0) for i in range(ds_v.sizes["icell2d"])] + [
        ((2, i), 0.0) for i in range(ds_v.sizes["icell2d"])
    ]
    flopy.mf6.ModflowGwfchd(gwf_v, stress_period_data=chd_v)
    nlmod.sim.write_and_run(sim_v, ds_v, silent=True)
    head_v = nlmod.gwf.get_heads_da(ds_v).isel(time=0)

    # Build DISU model (removes pinched-out L1 cells with vertical pass-through)
    ws_u = tmp_path / "model_u"
    ws_u.mkdir()
    ds_u = nlmod.grid.refine(
        ds_base,
        model_ws=str(ws_u / "gg"),
        gridtype="unstructured",
        remove_inactive_nodes=True,
    )
    # 16 + 8 + 16 = 40 active nodes (8 pinched-out L1 cells removed)
    assert ds_u.sizes["node"] == 40
    ds_u = nlmod.base.set_model_ws(ds_u, str(ws_u))
    sim_u = nlmod.sim.sim(ds_u)
    nlmod.sim.tdis(ds_u, sim_u)
    nlmod.sim.ims(sim_u)
    gwf_u = nlmod.gwf.gwf(ds_u, sim_u)
    nlmod.gwf.dis(ds_u, gwf_u)
    nlmod.gwf.npf(ds_u, gwf_u, save_flows=True)
    nlmod.gwf.ic(ds_u, gwf_u, starting_head=0.0)
    nlmod.gwf.oc(ds_u, gwf_u)
    chd_u = [
        ((int(n),), 1.0) for n in ds_u["node"].values[ds_u["layer"].values == "L0"]
    ] + [((int(n),), 0.0) for n in ds_u["node"].values[ds_u["layer"].values == "L2"]]
    flopy.mf6.ModflowGwfchd(gwf_u, stress_period_data=chd_u)
    nlmod.sim.write_and_run(sim_u, ds_u, silent=True)
    head_u = nlmod.gwf.get_heads_da(ds_u).isel(time=0)

    # Compare flow_lower_face on L0 (both left half with L1 and right half pinched out!)
    flf_v = nlmod.gwf.output.get_flow_lower_face(ds_v).isel(time=0, layer=0).values
    flf_u_all = nlmod.gwf.output.get_flow_lower_face(ds_u).isel(time=0)
    flf_u = flf_u_all.sel(node=ds_u["layer"] == "L0").values
    np.testing.assert_allclose(flf_u, flf_v, rtol=1e-4)

    # Check active L1 heads match
    hv_l1 = head_v.isel(layer=1).values
    hv_l1_active = hv_l1[~np.isnan(hv_l1)]
    hu_l1 = head_u.sel(node=ds_u["layer"] == "L1").values
    np.testing.assert_allclose(hu_l1, hv_l1_active, atol=1e-5)


def test_disu_end_to_end_packages_output_and_plots(tmp_path):
    ds_base = _make_base_ds(tmp_path / "base", nlay=4, delr=100.0, pinch_out=True)
    full_poly = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0), (400, 0), (400, 400), (0, 400)])],
        crs="EPSG:28992",
    )
    ds = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "gg"),
        refinement_features=[(full_poly, 1, ["L0", "L1"])],
    )
    ds = nlmod.base.set_model_ws(ds, str(tmp_path / "run"))
    ds = nlmod.time.set_ds_time(
        ds,
        time=pd.date_range("2020-01-01", periods=3, freq="MS"),
        start="2019-12-01",
    )

    # Add spatially constant transient recharge
    ds["recharge"] = xr.DataArray(
        np.full((ds.sizes["time"], ds.sizes["node"]), 0.001),
        dims=("time", "node"),
        coords={"time": ds["time"], "node": ds["node"]},
    )

    # Build full GWF + GWT + PRT discretization checks
    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    nlmod.sim.ims(sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    disu = nlmod.gwf.dis(ds, gwf)
    assert isinstance(disu, flopy.mf6.ModflowGwfdisu)
    nlmod.gwf.npf(ds, gwf, save_flows=True)
    nlmod.gwf.ic(ds, gwf, starting_head=0.0)
    nlmod.gwf.oc(ds, gwf)
    nlmod.gwf.sto(ds, gwf)
    nlmod.gwf.rch(ds, gwf)

    # Surface water (RIV + DRN + LAK) via gdf_to_grid
    sw_gdf = gpd.GeoDataFrame(
        {
            "identificatie": ["riv1", "drn1", "lak1"],
            "winter_stage": [0.0, -0.5, -0.2],
            "summer_stage": [0.0, -0.3, -0.2],
            "rbot": [-2.0, -1.0, -1.5],
            "strt": [0.0, -0.5, -0.2],
            "clake": [1.0, 1.0, 10.0],
        },
        geometry=[
            Polygon([(0, 0), (100, 0), (100, 400), (0, 400)]),
            Polygon([(300, 0), (400, 0), (400, 400), (300, 400)]),
            Polygon([(150, 150), (250, 150), (250, 250), (150, 250)]),
        ],
        crs="EPSG:28992",
    )
    sw_grid = nlmod.grid.gdf_to_grid(sw_gdf, ds).set_index("cellid")
    sw_grid["cond"] = sw_grid.area / 1.0

    riv_gdf = sw_grid[sw_grid["identificatie"] == "riv1"].copy()
    riv_gdf["stage"] = 0.0
    spd_riv = nlmod.gwf.surface_water.build_spd(riv_gdf, "RIV", ds)
    flopy.mf6.ModflowGwfriv(gwf, stress_period_data={0: spd_riv})

    drn_gdf = sw_grid[sw_grid["identificatie"] == "drn1"].copy()
    nlmod.gwf.surface_water.gdf_to_seasonal_pkg(drn_gdf, gwf, ds)

    lak_gdf = sw_grid[sw_grid["identificatie"] == "lak1"].copy()
    lak_rain, lak_evap = nlmod.gwf.lake.copy_meteorological_data_from_ds(
        lak_gdf, ds, boundname_column="identificatie"
    )
    nlmod.gwf.lake_from_gdf(
        gwf,
        lak_gdf,
        ds,
        boundname_column="identificatie",
        rainfall=lak_rain,
        evaporation=lak_evap,
    )

    # Also verify GWT disu package creation (and PRT error when unsupported)
    sim_aux = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim_aux)
    gwt = nlmod.gwt.gwt(ds, sim_aux)
    assert isinstance(nlmod.gwt.dis(ds, gwt), flopy.mf6.ModflowGwtdisu)
    prt = nlmod.prt.prt(ds, sim_aux)
    if hasattr(flopy.mf6, "ModflowPrtdisu"):
        assert isinstance(nlmod.prt.dis(ds, prt), flopy.mf6.ModflowPrtdisu)
    else:
        with pytest.raises(NotImplementedError):
            nlmod.prt.dis(ds, prt)

    # Run GWF simulation
    nlmod.sim.write_and_run(sim, ds, silent=True)

    # Read output
    head = nlmod.gwf.get_heads_da(ds)
    assert head.dims == ("time", "node")
    assert "layer" in head.coords
    assert not np.isnan(head.values).all()

    res = nlmod.gwf.output.get_flow_residuals(ds)
    assert res.dims == ("time", "node")

    flf = nlmod.gwf.output.get_flow_lower_face(ds)
    assert flf.dims == ("time", "node")

    hp = nlmod.gwf.get_head_at_point(head, x=50.0, y=50.0, ds=ds)
    assert hp.dims == ("time", "layer")
    assert hp.sizes["layer"] == 4

    hp_right = nlmod.gwf.get_head_at_point(head, x=350.0, y=50.0, ds=ds)
    assert hp_right.dims == ("time", "layer")
    assert hp_right.sizes["layer"] == 3  # L1 pinched out on right half!

    # Test plotting (map, data_array, facet_plot, modelgrid, cross-section)
    ax = nlmod.plot.map_array(head.sel(node=ds["layer"] == "L0").mean("time"), ds)
    plt.close(ax.figure)

    ax2 = nlmod.plot.map_array(head.mean("time"), ds, ilay="L2")
    plt.close(ax2.figure)

    axes = nlmod.plot.facet_plot(ds, head.mean("time"), dim="layer")
    plt.close(axes.flat[0].figure)

    f, ax_cs = plt.subplots()
    dcs = DatasetCrossSection(ds, [(50.0, 0.0), (50.0, 400.0)], ax=ax_cs)
    dcs.plot_array(head.mean("time"), head=head.mean("time"))
    dcs.plot_grid()
    dcs.plot_layers(colors="none", min_label_area=100)
    dcs.plot_surface(ds["top"], color="k")
    plt.close(f)

    # Test GIS & spatial helpers
    gdf_out = nlmod.gis.unstructured_da_to_gdf(ds, ["top", "botm", "kh"])
    assert len(gdf_out) == ds.sizes["node"]

    bool_da = nlmod.grid.gdf_to_bool_da(sw_gdf.iloc[[0]], ds)
    assert bool_da.dims == ("node",)
    assert bool_da.sum() > 0

    edge_ds = nlmod.grid.mask_model_edge(ds)
    assert edge_ds["edge_mask"].dims == ("node",)
    assert edge_ds["edge_mask"].sum() > 0
