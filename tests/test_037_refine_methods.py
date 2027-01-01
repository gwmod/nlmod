import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import LineString, Point, box

import nlmod
from nlmod.plot import DatasetCrossSection

matplotlib.use("Agg")


def _make_base_ds(tmp_path, nlay=3, delr=200.0, extent=None, pinch_out=False):
    if extent is None:
        extent = [0.0, 1000.0, 0.0, 1000.0]
    layers = [f"L{i}" for i in range(nlay)]
    ds = nlmod.get_ds(
        extent,
        delr=delr,
        delc=delr,
        model_name="test_mesh",
        model_ws=str(tmp_path),
        layer=layers,
        top=0.0,
        botm=[-10.0 * (i + 1) for i in range(nlay)],
        kh=([10.0, 0.5, 20.0] * nlay)[:nlay],
        kv=([1.0, 0.05, 2.0] * nlay)[:nlay],
    )
    if pinch_out and nlay >= 3:
        botm = ds["botm"].values.copy()
        botm[1, :, ds["x"].values > 500.0] = botm[0, :, ds["x"].values > 500.0]
        ds["botm"].values = botm
    return ds


def _run_steady_gwf(ds, model_ws):
    """Build and run a simple steady-state GWF model (CHD west/east, no XT3D)."""
    ds = ds.copy()
    ds.attrs["model_ws"] = str(model_ws)
    ds = nlmod.time.set_ds_time(ds, time=[1.0], start="2020-01-01", steady=True)

    sim = nlmod.sim.sim(ds)
    nlmod.sim.tdis(ds, sim)
    nlmod.sim.ims(sim)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)
    nlmod.gwf.npf(ds, gwf, save_flows=True)
    nlmod.gwf.ic(ds, gwf, starting_head=0.0)
    nlmod.gwf.oc(ds, gwf)

    # Constant head on west (h=1.0) and east (h=0.0) edges
    cell_dim = "node" if nlmod.grid.is_unstructured(ds) else "icell2d"
    x = ds["x"].values
    west = x < 100.0
    east = x > 900.0
    if nlmod.grid.is_unstructured(ds):
        chd_spd = [((int(n),), 1.0) for n in np.where(west)[0]] + [
            ((int(n),), 0.0) for n in np.where(east)[0]
        ]
    else:
        nlay = ds.sizes["layer"]
        chd_spd = [
            ((lay, int(c)), 1.0) for lay in range(nlay) for c in np.where(west)[0]
        ] + [((lay, int(c)), 0.0) for lay in range(nlay) for c in np.where(east)[0]]
    import flopy

    flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: chd_spd})
    nlmod.sim.write_and_run(sim, ds, silent=True)
    head = nlmod.gwf.get_heads_da(ds)
    assert cell_dim in head.dims
    return head


def test_is_aligned_quadtree(tmp_path):
    """is_aligned_quadtree distinguishes quadtree grids from Voronoi/Triangle meshes."""
    ds_base = _make_base_ds(tmp_path / "base", nlay=2)
    line = LineString([(0.0, 500.0), (1000.0, 500.0)])
    gdf_line = gpd.GeoDataFrame(geometry=[line], crs=28992)

    assert not nlmod.grid.is_aligned_quadtree(ds_base)  # structured

    ds_qt_v = nlmod.grid.refine(
        ds_base, model_ws=str(tmp_path / "qt_v"), refinement_features=[(gdf_line, 2)]
    )
    assert nlmod.grid.is_aligned_quadtree(ds_qt_v)

    ds_qt_u = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "qt_u"),
        refinement_features=[(gdf_line, 1, ["L0"])],
    )
    assert nlmod.grid.is_aligned_quadtree(ds_qt_u)

    ds_vor = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "vor"),
        refinement_features=[(gdf_line, 60.0)],
        method="voronoi",
    )
    assert not nlmod.grid.is_aligned_quadtree(ds_vor)

    ds_tri = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "tri"),
        refinement_features=[(gdf_line, 80.0)],
        method="triangle",
    )
    assert not nlmod.grid.is_aligned_quadtree(ds_tri)


def test_refine_triangle_and_voronoi_disv(tmp_path):
    """FloPy Triangle and VoronoiGrid produce valid DISV grids that run in MF6."""
    ds_base = _make_base_ds(tmp_path / "base", nlay=2)
    line = gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 500.0), (1000.0, 500.0)])], crs=28992
    )
    well = gpd.GeoDataFrame(geometry=[Point(500.0, 250.0)], crs=28992)
    sub_poly = gpd.GeoDataFrame(geometry=[box(200.0, 600.0, 800.0, 850.0)], crs=28992)

    # 1. Voronoi DISV (CVFD-orthogonal, runs MF6 without XT3D)
    ds_vor = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "vor_ws"),
        refinement_features=[(line, 60.0), (well, 40.0), (sub_poly, 80.0)],
        method="voronoi",
    )
    assert nlmod.grid.is_vertex(ds_vor)
    assert not nlmod.grid.is_aligned_quadtree(ds_vor)
    assert np.isclose(ds_vor["area"].sum(), 1000.0 * 1000.0, rtol=1e-3)
    # Cells near the well should be noticeably smaller than base 200m*200m
    assert ds_vor["area"].min() < 0.25 * 200.0**2

    head_vor = _run_steady_gwf(ds_vor, tmp_path / "mf6_vor_disv")
    assert np.all(np.isfinite(head_vor.values))
    assert float(head_vor.min()) >= -1e-4
    assert float(head_vor.max()) <= 1.0 + 1e-4

    # 2. Triangular DISV
    ds_tri = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "tri_ws"),
        refinement_features=[(sub_poly, 80.0)],
        method="triangle",
    )
    assert nlmod.grid.is_vertex(ds_tri)
    assert np.isclose(ds_tri["area"].sum(), 1000.0 * 1000.0, rtol=1e-3)
    head_tri = _run_steady_gwf(ds_tri, tmp_path / "mf6_tri_disv")
    assert np.all(np.isfinite(head_tri.values))


def test_refine_voronoi_layer_dependent_disu(tmp_path):
    """Layer-dependent Voronoi refinement builds a DISU grid with vertical stitching."""
    ds_base = _make_base_ds(tmp_path / "base", nlay=3, pinch_out=True)
    line = gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 500.0), (1000.0, 500.0)])], crs=28992
    )

    ds_u = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "vor_disu"),
        refinement_features=[(line, 60.0, ["L0"])],
        method="voronoi",
    )
    assert nlmod.grid.is_unstructured(ds_u)
    assert not nlmod.grid.is_aligned_quadtree(ds_u)
    n_l0 = int((ds_u["layer"].values == "L0").sum())
    n_l2 = int((ds_u["layer"].values == "L2").sum())
    assert n_l0 > n_l2  # shallow layer refined, deep layer coarse!
    # L1 pinched out on right half -> fewer active nodes than L2
    n_l1 = int((ds_u["layer"].values == "L1").sum())
    assert 0 < n_l1 < n_l2

    # Run steady-state MODFLOW 6 (without XT3D!) and plot cross-section
    head = _run_steady_gwf(ds_u, tmp_path / "mf6_vor_disu")
    assert np.all(np.isfinite(head.values))
    assert float(head.min()) >= -1e-4
    assert float(head.max()) <= 1.0 + 1e-4

    f, ax = plt.subplots()
    dcs = DatasetCrossSection(ds_u, [(0.0, 500.0), (1000.0, 500.0)], ax=ax)
    dcs.plot_array(head.isel(time=0))
    dcs.plot_grid()
    plt.close(f)


def test_refine_pandamesh_backends(tmp_path):
    """Pandamesh (TriangleMesher, GmshMesher, quad-recombine, Voronoi, DISU)."""
    pytest.importorskip("pandamesh")
    ds_base = _make_base_ds(tmp_path / "base", nlay=2)
    line = gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 500.0), (1000.0, 500.0)])], crs=28992
    )
    well = gpd.GeoDataFrame(geometry=[Point(300.0, 300.0)], crs=28992)

    # 1. TriangleMesher via method="pandamesh"
    ds_pm_tri = nlmod.grid.refine(
        ds_base,
        refinement_features=[(line, 70.0), (well, 40.0)],
        method="pandamesh",
        mesher="triangle",
    )
    assert nlmod.grid.is_vertex(ds_pm_tri)
    assert np.isclose(ds_pm_tri["area"].sum(), 1000.0 * 1000.0, rtol=1e-3)

    # 2. Direct GeoDataFrame input with "cellsize" column + Voronoi dual
    gdf_direct = gpd.GeoDataFrame(
        {"cellsize": [70.0, 40.0]},
        geometry=[LineString([(0.0, 500.0), (1000.0, 500.0)]), Point(300.0, 300.0)],
        crs=28992,
    )
    ds_pm_vor = nlmod.grid.refine(
        ds_base,
        refinement_features=gdf_direct,
        method="voronoi",
        backend="pandamesh",
        mesher="triangle",
    )
    assert nlmod.grid.is_vertex(ds_pm_vor)
    assert np.isclose(ds_pm_vor["area"].sum(), 1000.0 * 1000.0, rtol=1e-3)
    head = _run_steady_gwf(ds_pm_vor, tmp_path / "mf6_pm_vor")
    assert np.all(np.isfinite(head.values))

    # 3. GmshMesher (triangles, quad-dominant recombine, and DISU Voronoi)
    pytest.importorskip("gmsh")
    ds_gmsh_quad = nlmod.grid.refine(
        ds_base,
        refinement_features=[(line, 80.0)],
        method="pandamesh",
        mesher="gmsh",
        recombine=True,
    )
    assert nlmod.grid.is_vertex(ds_gmsh_quad)
    assert np.isclose(ds_gmsh_quad["area"].sum(), 1000.0 * 1000.0, rtol=1e-3)

    ds_gmsh_disu = nlmod.grid.refine(
        ds_base,
        refinement_features=[(line, 70.0, ["L0"])],
        method="voronoi",
        backend="pandamesh",
        mesher="gmsh",
    )
    assert nlmod.grid.is_unstructured(ds_gmsh_disu)
    assert (ds_gmsh_disu["layer"].values == "L0").sum() > (
        ds_gmsh_disu["layer"].values == "L1"
    ).sum()
    head_u = _run_steady_gwf(ds_gmsh_disu, tmp_path / "mf6_gmsh_disu")
    assert np.all(np.isfinite(head_u.values))


def test_polygon_resampling_exactextract_and_shapely_fallback(tmp_path):
    """structured_da_to_ds resamples 2D, 3D, and harmonic rasters onto Voronoi grids."""
    ds_base = _make_base_ds(tmp_path / "base", nlay=2)
    line = gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 500.0), (1000.0, 500.0)])], crs=28992
    )
    ds_vor_v = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "vor_v"),
        refinement_features=[(line, 80.0)],
        method="voronoi",
    )
    ds_vor_u = nlmod.grid.refine(
        ds_base,
        model_ws=str(tmp_path / "vor_u"),
        refinement_features=[(line, 80.0, ["L0"])],
        method="voronoi",
    )

    # High-res 50 m raster with a known bilinear field (average == value at centroid!)
    x_hr = np.arange(25.0, 1000.0, 50.0)
    y_hr = np.arange(975.0, 0.0, -50.0)
    xx, yy = np.meshgrid(x_hr, y_hr)
    da_2d = xr.DataArray(
        10.0 + 0.01 * xx + 0.005 * yy,
        dims=("y", "x"),
        coords={"y": y_hr, "x": x_hr},
    )
    da_3d = xr.DataArray(
        np.stack([10.0 + 0.01 * xx, 100.0 + 0.01 * xx], axis=0),
        dims=("layer", "y", "x"),
        coords={"layer": ["L0", "L1"], "y": y_hr, "x": x_hr},
    )

    # 1. DISV Voronoi: average, min, max, harmonic
    res_avg = nlmod.resample.structured_da_to_ds(da_2d, ds_vor_v, method="average")
    assert res_avg.dims == ("icell2d",)
    # Compare against continuous linear field at centroid (within 50 m pixel error)
    polys_v = nlmod.grid.polygons_from_ds(ds_vor_v)
    expected_v = np.array(
        [10.0 + 0.01 * p.centroid.x + 0.005 * p.centroid.y for p in polys_v]
    )
    assert np.allclose(res_avg.values, expected_v, atol=0.25)

    res_harm = nlmod.resample.structured_da_to_ds(da_2d, ds_vor_v, method="harmonic")
    assert res_harm.dims == ("icell2d",)
    assert np.all(np.isfinite(res_harm.values))
    # Harmonic mean <= arithmetic mean for positive values
    assert np.all(res_harm.values <= res_avg.values + 1e-6)

    # 2. DISU Voronoi: 3D (layer, y, x) -> ("node",)
    res_3d = nlmod.resample.structured_da_to_ds(da_3d, ds_vor_u, method="average")
    assert res_3d.dims == ("node",)
    polys_u = nlmod.grid.polygons_from_ds(ds_vor_u)
    expected_u = np.array(
        [
            (10.0 if lay == "L0" else 100.0) + 0.01 * p.centroid.x
            for lay, p in zip(ds_vor_u["layer"].values, polys_u, strict=False)
        ]
    )
    assert np.allclose(res_3d.values, expected_u, atol=0.25)

    # 3. Verify pure-Shapely fallback matches exactextract closely
    from nlmod.dims.resample import _zonal_stats_2d_shapely

    da_2d_crs = da_2d.rio.write_crs(28992)
    res_shapely = _zonal_stats_2d_shapely(
        da_2d_crs, da_2d_crs.values.astype(float), polys_v, "mean"
    )
    assert np.allclose(res_shapely, res_avg.values, atol=1e-6)


def test_voronoi_disu_align_layers(tmp_path):
    """Multi-layer DISU Voronoi aligns unrefined areas 1-to-1 by default."""
    ds = _make_base_ds(tmp_path, nlay=2, delr=100.0)
    river = gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 250.0), (500.0, 250.0), (1000.0, 250.0)])]
    )
    well = gpd.GeoDataFrame(geometry=[Point(750.0, 750.0)])

    ds_aligned = nlmod.grid.refine(
        ds,
        model_ws=str(tmp_path / "vor_aligned"),
        refinement_features=[(river, 35.0, [0]), (well, 25.0, [1])],
        method="voronoi",
        align_layers=True,
    )
    ds_unaligned = nlmod.grid.refine(
        ds,
        model_ws=str(tmp_path / "vor_unaligned"),
        refinement_features=[(river, 35.0, [0]), (well, 25.0, [1])],
        method="voronoi",
        align_layers=False,
    )

    def _matching_center_count(ds_u):
        m0 = ds_u["layer"].values == "L0"
        m1 = ds_u["layer"].values == "L1"
        c0 = {
            tuple(r)
            for r in np.round(
                np.column_stack([ds_u["x"].values[m0], ds_u["y"].values[m0]]), 4
            )
        }
        c1 = {
            tuple(r)
            for r in np.round(
                np.column_stack([ds_u["x"].values[m1], ds_u["y"].values[m1]]), 4
            )
        }
        return len(c0 & c1), min(len(c0), len(c1))

    n_match_al, n_min_al = _matching_center_count(ds_aligned)
    n_match_un, _ = _matching_center_count(ds_unaligned)
    # Aligned grid shares many exact vertical cells outside the refinement buffers
    assert n_match_al > 0.35 * n_min_al
    assert n_match_al > n_match_un
    # Shared vertices reduce total vertex count compared to independent meshes
    assert ds_aligned.sizes["iv"] < ds_unaligned.sizes["iv"]

    # Common-feature + layer-specific feature aligns along the common feature too
    ds_common = nlmod.grid.refine(
        ds,
        model_ws=str(tmp_path / "vor_common"),
        refinement_features=[(river, 35.0), (well, 25.0, [1])],
        method="voronoi",
        align_layers=True,
    )
    n_match_cm, n_min_cm = _matching_center_count(ds_common)
    assert n_match_cm > 0.7 * n_min_cm

    # Verify MODFLOW 6 runs cleanly on the aligned DISU Voronoi grid
    head = _run_steady_gwf(ds_aligned, tmp_path / "mf6_vor_aligned")
    assert head.dims == ("time", "node")
    assert np.all(np.isfinite(head.values))
    assert np.nanmin(head.values) >= -0.05
    assert np.nanmax(head.values) <= 1.05


def test_voronoi_disu_align_layers_pandamesh(tmp_path):
    """Pandamesh Voronoi backend also supports align_layers=True for DISU."""
    pytest.importorskip("pandamesh")
    ds = _make_base_ds(tmp_path, nlay=2, delr=100.0)
    well = gpd.GeoDataFrame(geometry=[Point(750.0, 750.0)])

    ds_pm = nlmod.grid.refine(
        ds,
        refinement_features=[(well, 30.0, [0])],
        method="pandamesh",
        voronoi=True,
        align_layers=True,
    )
    m0 = ds_pm["layer"].values == "L0"
    m1 = ds_pm["layer"].values == "L1"
    c0 = {
        tuple(r)
        for r in np.round(
            np.column_stack([ds_pm["x"].values[m0], ds_pm["y"].values[m0]]), 4
        )
    }
    c1 = {
        tuple(r)
        for r in np.round(
            np.column_stack([ds_pm["x"].values[m1], ds_pm["y"].values[m1]]), 4
        )
    }
    assert len(c0 & c1) > 0.5 * min(len(c0), len(c1))
    head = _run_steady_gwf(ds_pm, tmp_path / "mf6_pm_vor_aligned")
    assert np.all(np.isfinite(head.values))
