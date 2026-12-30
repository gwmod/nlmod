import os

import flopy
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import util
import xarray as xr
from shapely.geometry import LineString, box

import nlmod

model_ws = os.path.join(util.get_model_data_dir(), "test_grid")
extent = [98000.0, 99000.0, 489000.0, 490000.0]


def get_bgt():
    fname = os.path.join(model_ws, "bgt.gpkg")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        bgt = nlmod.read.bgt.download_bgt(extent)
        bgt.to_file(fname)
    return gpd.read_file(fname)


def get_regis():
    fname = os.path.join(model_ws, "regis.nc")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        regis = nlmod.read.regis.download_regis(extent)
        regis.to_netcdf(fname)
    return xr.open_dataset(fname, decode_coords="all")


def get_structured_model_ds():
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_structured")
    fname = os.path.join(model_ws, "ds.nc")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        ds = nlmod.get_ds(extent, model_name="test_grid", model_ws=model_ws)
        ds.to_netcdf(fname)
    return xr.open_dataset(fname)


def get_structured_model_ds_rotated():
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_structured_rotated")
    fname = os.path.join(model_ws, "ds.nc")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        ds = nlmod.get_ds(extent, model_name="test_grid", model_ws=model_ws, angrot=15)
        ds.to_netcdf(fname)
    return xr.open_dataset(fname)


def get_vertex_model_ds(bgt=None):
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_vertex")
    fname = os.path.join(model_ws, "ds.nc")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        ds = get_structured_model_ds()
        if bgt is None:
            bgt = get_bgt()
        ds = nlmod.grid.refine(ds, model_ws=model_ws, refinement_features=[(bgt, 1)])
        ds.to_netcdf(fname)
    return xr.open_dataset(fname)


def get_vertex_model_ds_rotated(bgt=None):
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_vertex_rotated")
    fname = os.path.join(model_ws, "ds.nc")
    if not os.path.isfile(fname):
        if not os.path.isdir(model_ws):
            os.makedirs(model_ws)
        ds = get_structured_model_ds_rotated()
        if bgt is None:
            bgt = get_bgt()
        ds = nlmod.grid.refine(ds, model_ws=model_ws, refinement_features=[(bgt, 1)])
        ds.to_netcdf(fname)
    return xr.open_dataset(fname)


def test_xyz_to_cellid_structured():
    grid = flopy.discretization.StructuredGrid(
        delc=np.ones(2),
        delr=np.ones(3),
        top=np.full((2, 3), 2.0),
        botm=np.array([np.ones((2, 3)), np.zeros((2, 3))]),
        angrot=15.0,
    )
    ds = nlmod.grid.modelgrid_to_ds(grid)
    xyz = (*grid.get_coords(2.5, 0.5), 0.5)
    assert nlmod.grid.xyz_to_cellid(xyz, ds) == (1, 1, 2)
    with pytest.warns(DeprecationWarning, match="xyz_to_cellid"):
        assert nlmod.grid.xyz_to_cid(xyz, ds) == (1, 1, 2)


def test_xyz_to_cellid_vertex():
    grid = flopy.discretization.VertexGrid(
        vertices=[(0, 1, 0), (1, 1, 1), (2, 2, 1), (3, 2, 0), (4, 3, 1), (5, 3, 0)],
        cell2d=[(0, 1.5, 0.5, 4, 0, 1, 2, 3), (1, 2.5, 0.5, 4, 3, 2, 4, 5)],
        top=np.array([2.0, 2.0]),
        botm=np.array([[1.0, 1.0], [0.0, 0.0]]),
    )
    xyz = [2.5, 0.5, 1.5]
    assert nlmod.grid.xyz_to_cellid(xyz, modelgrid=grid) == (0, 1)
    with pytest.warns(DeprecationWarning, match="xyz_to_cellid"):
        assert nlmod.grid.xyz_to_cid(xyz, modelgrid=grid) == (0, 1)


def test_get_ds_rotated():
    ds0 = get_structured_model_ds_rotated()
    assert ds0.extent[0] == 0
    assert ds0.extent[2] == 0
    assert ds0.xorigin == extent[0]
    assert ds0.yorigin == extent[2]

    # test refine method, by refining in all cells that contain surface water polygons
    ds = get_vertex_model_ds_rotated()
    assert len(ds.area) > np.prod(ds0.area.shape)
    assert ds.extent[0] == 0
    assert ds.extent[2] == 0
    assert ds.xorigin == extent[0]
    assert ds.yorigin == extent[2]

    f0, ax0 = plt.subplots()
    nlmod.plot.modelgrid(ds0, ax=ax0)
    f, ax = plt.subplots()
    nlmod.plot.modelgrid(ds, ax=ax)
    assert (np.array(ax.axis()) == np.array(ax0.axis())).all()


def test_rotated_rectangular_grid():
    ds = xr.Dataset(
        coords={"x": np.arange(25.0, 1000.0, 50.0), "y": [50.0]},
        attrs={
            "extent": [0, 1000, 0, 100],
            "xorigin": 100_000,
            "yorigin": 400_000,
            "angrot": 45,
        },
    )
    grid = nlmod.grid.modelgrid_from_ds(ds)
    rows, cols = np.indices(grid.xcellcenters.shape)
    x, y = nlmod.grid.get_affine(ds) @ (cols + 0.5, rows + 0.5)
    np.testing.assert_allclose(x, grid.xcellcenters)
    np.testing.assert_allclose(y, grid.ycellcenters)

    # A constant raster covering the rotated extent should fill every cell.
    xmin, xmax, ymin, ymax = nlmod.grid.get_extent(ds)
    x = np.arange(xmin, xmax + 10, 10)
    y = np.arange(ymax, ymin - 10, -10)
    da = xr.DataArray(np.ones((len(y), len(x))), coords={"y": y, "x": x})
    result = nlmod.resample.structured_da_to_ds(da, ds)
    np.testing.assert_allclose(result, 1.0)


def test_vertex_da_to_ds():
    # for a normal grid
    ds0 = get_structured_model_ds()
    ds = get_vertex_model_ds()
    da = nlmod.resample.vertex_da_to_ds(ds["top"], ds0, method="linear")
    assert not da.isnull().all()
    da = nlmod.resample.vertex_da_to_ds(ds["botm"], ds0, method="linear")
    assert not da.isnull().all()

    # for a rotated grid
    ds0 = get_structured_model_ds_rotated()
    ds = get_vertex_model_ds_rotated()
    da = nlmod.resample.vertex_da_to_ds(ds["top"], ds0, method="linear")
    assert not da.isnull().all()
    da = nlmod.resample.vertex_da_to_ds(ds["botm"], ds0, method="linear")
    assert not da.isnull().all()


def test_ds_to_structured_grid_preserves_layer_index_with_active_domain():
    cells = np.ones((2, 2))
    ds = xr.Dataset(
        {
            "top": (("y", "x"), cells),
            "botm": (("layer", "y", "x"), np.stack([cells, -cells])),
            "active_domain": (("y", "x"), cells.astype(bool)),
        },
        coords={"layer": ["empty", "aquifer"], "y": [1.5, 0.5], "x": [0.5, 1.5]},
    )

    resampled = nlmod.resample.ds_to_structured_grid(ds, [0, 2, 0, 2], delr=0.5)
    active = nlmod.layers.remove_inactive_layers(resampled)

    assert "layer" in resampled.indexes
    assert active.layer.values.tolist() == ["aquifer"]
    assert (active.botm.sel(layer="aquifer") == -1).all()


def test_fillnan_da():
    """Test fillnan_da function improvements from PR."""
    # Test structured grid with uniform spacing (uses distance_transform_edt opt)
    ds = get_structured_model_ds()
    original = ds["top"].copy()

    # Test single NaN - should use fast distance_transform_edt path
    ds["top"][5, 5] = np.nan
    expected_value = original[5, 4].values  # nearest neighbor value

    top_nearest = nlmod.resample.fillnan_da(ds["top"], ds=ds, method="nearest")
    assert not np.isnan(top_nearest[5, 5])
    assert np.isclose(top_nearest[5, 5], expected_value, rtol=1e-10)

    # Test linear method (should use griddata fallback)
    top_linear = nlmod.resample.fillnan_da(ds["top"], ds=ds, method="linear")
    assert not np.isnan(top_linear[5, 5])

    # Test that original values are preserved where not NaN
    mask_valid = ~ds["top"].isnull()
    np.testing.assert_allclose(
        top_nearest.where(mask_valid), original.where(mask_valid), equal_nan=True
    )

    # Test vertex grid with improved coordinate handling
    ds_vertex = get_vertex_model_ds()
    ds_vertex["top"][100] = np.nan

    # Test with ds parameter (should extract x,y from ds)
    top_vertex_ds = nlmod.resample.fillnan_da(ds_vertex["top"], ds=ds_vertex)
    assert not np.isnan(top_vertex_ds[100])

    # Test vertex grid with coordinates in DataArray
    x_coords = ds_vertex["x"].values
    y_coords = ds_vertex["y"].values
    ds_vertex_coords = ds_vertex.copy()
    ds_vertex_coords["top"] = ds_vertex_coords["top"].assign_coords(
        x=("icell2d", x_coords), y=("icell2d", y_coords)
    )
    top_vertex_coords = nlmod.resample.fillnan_da(ds_vertex_coords["top"])
    assert not np.isnan(top_vertex_coords[100])


def test_fillnan_da_vertex_grid_coordinates():
    """Test improved coordinate handling in fillnan_da_vertex_grid."""
    for method in ("nearest", "linear"):
        ds_vertex = get_vertex_model_ds()
        ds_vertex["top"][100] = np.nan

        # Test with ds parameter
        for ds in (ds_vertex, None):
            top_ds = nlmod.resample.fillnan_da_vertex_grid(
                ds_vertex["top"], method=method, ds=ds
            )
            assert not np.isnan(top_ds[100])

        # Test with explicit x,y coordinates
        x_coords = ds_vertex["x"].values
        y_coords = ds_vertex["y"].values
        for ds in (ds_vertex, None):
            top_xy = nlmod.resample.fillnan_da_vertex_grid(
                ds_vertex["top"], x=x_coords, y=y_coords, method=method, ds=ds
            )
            assert not np.isnan(top_xy[100])
            assert np.isclose(top_ds[100], top_xy[100])

        # Test with coordinates in DataArray
        vertex_da_with_coords = ds_vertex["top"].assign_coords(
            x=("icell2d", x_coords), y=("icell2d", y_coords)
        )
        top_coords = nlmod.resample.fillnan_da_vertex_grid(
            vertex_da_with_coords, method=method
        )
        assert not np.isnan(top_coords[100])
        assert np.isclose(top_ds[100], top_coords[100])


def test_fillnan_da_uniform_vs_nonuniform():
    """Test optimization path selection for uniform vs non-uniform grids."""
    ds = get_structured_model_ds()

    # Create test data with known pattern
    test_values = np.arange(ds["top"].size).reshape(ds["top"].shape)
    ds["top"].values = test_values

    # Add NaN in center
    center_y, center_x = ds["top"].shape[0] // 2, ds["top"].shape[1] // 2
    ds["top"][center_y, center_x] = np.nan

    # Test uniform grid (should use distance_transform_edt)
    result_uniform = nlmod.resample.fillnan_da(ds["top"], ds=ds, method="nearest")

    # Create non-uniform grid by adjusting coordinates
    ds_nonuniform = ds.copy()
    x_coords = ds.x.values.copy()
    x_coords[5:] += 10  # Make spacing non-uniform
    ds_nonuniform = ds_nonuniform.assign_coords(x=x_coords)

    # Test non-uniform grid (should use griddata)
    result_nonuniform = nlmod.resample.fillnan_da(
        ds_nonuniform["top"], ds=ds_nonuniform, method="nearest"
    )

    # Both should fill the NaN but may give different results
    assert not np.isnan(result_uniform[center_y, center_x])
    assert not np.isnan(result_nonuniform[center_y, center_x])


def test_fillnan_da_error_handling():
    """Test improved error handling."""
    import pytest
    import xarray as xr

    # Test vertex grid with wrong dimensions
    ds_vertex = get_vertex_model_ds()
    wrong_vertex_da = ds_vertex["top"].rename({"icell2d": "wrong_dim"})

    with pytest.raises(ValueError, match="is not a valid GridTypeDims"):
        nlmod.resample.fillnan_da_vertex_grid(wrong_vertex_da, ds=ds_vertex)

    # Test vertex grid without coordinates (improved error handling from PR)
    # Create a clean DataArray without x,y coordinates
    clean_vertex_da = xr.DataArray(
        ds_vertex["top"].values,
        dims=("icell2d",),
        coords={"icell2d": ds_vertex.icell2d},
    )

    with pytest.raises(ValueError, match="x or ds must be provided"):
        nlmod.resample.fillnan_da_vertex_grid(clean_vertex_da)

    # Test y coordinate error
    with pytest.raises(ValueError, match="y or ds must be provided"):
        nlmod.resample.fillnan_da_vertex_grid(clean_vertex_da, x=ds_vertex["x"].values)


def test_interpolate_gdf_to_array():
    bgt = get_bgt()
    bgt.geometry = bgt.centroid
    bgt["values"] = range(len(bgt))

    regis = get_regis()
    ds = nlmod.to_model_ds(regis, model_ws=model_ws)
    sim = nlmod.sim.sim(ds)
    gwf = nlmod.gwf.gwf(ds, sim)
    nlmod.gwf.dis(ds, gwf)

    nlmod.grid.interpolate_gdf_to_array(bgt, gwf, field="values", method="linear")


@pytest.mark.parametrize(("cell", "other"), [(1, 2), ((0, 1), (0, 2))])
def test_aggregate_vector_per_cell_by_feature(cell, other):
    # Two pieces of A share a cell with B. A also extends into another cell.
    gdf = gpd.GeoDataFrame(
        {
            "cellid": [cell, cell, cell, other],
            "lake": ["A", "B", "A", "A"],
            "level": [2.0, 9.0, 6.0, 8.0],
            "category": [1, 2, 3, 4],
        },
        geometry=[box(0, 0, width, 1) for width in [1, 2, 3, 4]],
    )
    gdf["area"] = gdf.area
    methods = {"area": "sum", "level": "area_weighted", "category": "max_area"}

    result = nlmod.grid.aggregate_vector_per_cell(gdf, methods, by=["cellid", "lake"])
    assert result.index.names == ["cellid", "lake"]
    assert list(result.index) == [(cell, "A"), (cell, "B"), (other, "A")]
    np.testing.assert_allclose(result["area"], [4, 2, 4])
    np.testing.assert_allclose(result["level"], [5, 9, 8])
    np.testing.assert_array_equal(result["category"], [3, 2, 4])

    # Existing callers still combine all features in a cell.
    combined = nlmod.grid.aggregate_vector_per_cell(gdf, methods)
    assert list(combined.index) == [cell, other]
    np.testing.assert_allclose(combined["area"], [6, 4])
    np.testing.assert_allclose(combined["level"], [38 / 6, 8])


def test_aggregate_vector_per_cell_grouping_columns_and_index():
    gdf = gpd.GeoDataFrame(
        {"cellid": [1, 1], "lake": ["A", "B"], "value": [3, 4]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    ).set_index("cellid")
    gdf["lake"] = gdf["lake"].astype("category").cat.add_categories(["unused"])
    aggregate = nlmod.grid.aggregate_vector_per_cell
    result = aggregate(gdf, {"value": "sum"}, by=["cellid", "lake"])
    assert list(result.index) == [(1, "A"), (1, "B")]
    assert aggregate(gdf, {"value": "sum"}).loc[1, "value"] == 7

    # With one label per row, pandas can interpret a typo as grouping values.
    with pytest.raises(ValueError, match="missing"):
        aggregate(gdf, {"value": "sum"}, by=["cellid", "missing"])


def test_gdf_to_da_methods():
    bgt = get_bgt()
    regis = get_regis()
    ds = nlmod.to_model_ds(regis)
    bgt["values"] = range(len(bgt))

    bgt_line = bgt.copy()
    bgt_line.geometry = bgt.boundary

    for agg_method in [
        "nearest",
        "area_weighted",
        "max_area",
        "length_weighted",
        "max_length",
        # "center_grid",
        "max",
        "min",
        "mean",
        "sum",
    ]:
        if agg_method in ["length_weighted", "max_length"]:
            gdf = bgt_line
        else:
            gdf = bgt
        nlmod.grid.gdf_to_da(gdf, ds, column="values", agg_method=agg_method)


def test_gdf_to_bool_da():
    bgt = get_bgt()

    # test for a structured grid
    ds = get_structured_model_ds()
    da = nlmod.grid.gdf_to_bool_da(bgt, ds)
    assert da.any()

    # test for a vertex grid
    ds = get_vertex_model_ds()
    da = nlmod.grid.gdf_to_bool_da(bgt, ds)
    assert da.any()

    # tets for a slightly rotated structured grid
    ds = get_structured_model_ds_rotated()
    da = nlmod.grid.gdf_to_bool_da(bgt, ds)
    assert da.any()

    # test for a rotated vertex grid
    ds = get_vertex_model_ds_rotated()
    da = nlmod.grid.gdf_to_bool_da(bgt, ds)
    assert da.any()


def test_gdf_to_count_da():
    bgt = get_bgt()

    # test for a structured grid
    ds = get_structured_model_ds()
    da = nlmod.grid.gdf_to_count_da(bgt, ds)
    assert da.any()

    # test for a vertex grid
    ds = get_vertex_model_ds()
    da = nlmod.grid.gdf_to_count_da(bgt, ds)
    assert da.any()

    # tets for a slightly rotated structured grid
    ds = get_structured_model_ds_rotated()
    da = nlmod.grid.gdf_to_count_da(bgt, ds)
    assert da.any()

    # test for a rotated vertex grid
    ds = get_vertex_model_ds_rotated()
    da = nlmod.grid.gdf_to_count_da(bgt, ds)
    assert da.any()


def test_gdf_to_da():
    bgt = get_bgt()

    # test for a structured grid
    ds = get_structured_model_ds()
    da = nlmod.grid.gdf_to_da(bgt, ds, "relatieveHoogteligging", agg_method="max_area")
    assert not da.isnull().all()

    # test for a vertex grid
    ds = get_vertex_model_ds()
    da = nlmod.grid.gdf_to_da(bgt, ds, "relatieveHoogteligging", agg_method="max_area")
    assert not da.isnull().all()

    # tets for a slightly rotated structured grid
    ds = get_structured_model_ds_rotated()
    da = nlmod.grid.gdf_to_da(bgt, ds, "relatieveHoogteligging", agg_method="max_area")
    assert not da.isnull().all()

    # test for a rotated vertex grid
    ds = get_vertex_model_ds_rotated()
    da = nlmod.grid.gdf_to_da(bgt, ds, "relatieveHoogteligging", agg_method="max_area")
    assert not da.isnull().all()


def test_update_ds_from_layer_ds():
    bgt = get_bgt()
    regis = get_regis()

    # test for a structured grid
    ds = nlmod.get_ds(extent, delr=200)
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="nearest")
    assert len(np.unique(ds["top"])) > 1
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="average")
    assert len(np.unique(ds["top"])) > 1

    # test for a vertex grid
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_vertex_200")
    ds = nlmod.grid.refine(ds, model_ws=model_ws, refinement_features=[(bgt, 1)])
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="nearest")
    assert len(np.unique(ds["top"])) > 1
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="average")
    assert len(np.unique(ds["top"])) > 1

    # tets for a slightly rotated structured grid
    ds = nlmod.get_ds(extent, delr=200, angrot=15)
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="nearest")
    assert len(np.unique(ds["top"])) > 1
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="average")
    assert len(np.unique(ds["top"])) > 1

    # test for a rotated vertex grid
    model_ws = os.path.join(util.get_model_data_dir(), "test_grid_vertex_200_rotated")
    ds = nlmod.grid.refine(ds, model_ws=model_ws, refinement_features=[(bgt, 2)])
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="nearest")
    assert len(np.unique(ds["top"])) > 1
    ds = nlmod.grid.update_ds_from_layer_ds(ds, regis, method="average")
    assert len(np.unique(ds["top"])) > 1


def test_gdf_area_per_index_to_da():
    bgt = get_bgt()
    ds = get_structured_model_ds()
    ds["bgt"] = nlmod.grid.gdf_area_to_da(bgt, ds)
    assert (ds["bgt"].sum("index") > 0).any()

    ds = get_vertex_model_ds()
    ds["bgt"] = nlmod.grid.gdf_area_to_da(bgt, ds)
    assert (ds["bgt"].sum("index") > 0).any()


def test_gdf_to_grid_line_length():
    modelgrid = flopy.discretization.StructuredGrid(
        delc=np.full(10, 100.0), delr=np.full(10, 100.0), xoff=98000.0, yoff=489000.0
    )
    ix = flopy.utils.GridIntersect(modelgrid)
    line = LineString([(98050.0, 489550.0), (98950.0, 489550.0)])
    gdf = gpd.GeoDataFrame(geometry=[line], crs=28992)
    gdfg = nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True)
    assert "length" in gdfg.columns
    assert np.isclose(gdfg["length"].sum(), line.length)


def test_refine_overwrites_existing_shapefiles(tmp_path):
    ds = nlmod.get_ds([0, 1000, 0, 1000], delr=200, model_ws=str(tmp_path))
    gridgen_ws = tmp_path / "gridgen"
    gridgen_ws.mkdir()

    line1 = LineString([(0, 1000), (1000, 0)])
    line2 = LineString([(0, 500), (1000, 500)])

    # Repeated calls in the same model_ws with list-of-geometries features
    ds1 = nlmod.grid.refine(
        ds, model_ws=str(gridgen_ws), refinement_features=[([line1], "line", 1)]
    )
    ds2 = nlmod.grid.refine(
        ds, model_ws=str(gridgen_ws), refinement_features=[([line2], "line", 1)]
    )
    assert nlmod.grid.get_grid_type(ds1) == "vertex"
    assert nlmod.grid.get_grid_type(ds2) == "vertex"

    # Repeated calls in the same model_ws with GeoDataFrame features
    gdf = gpd.GeoDataFrame(geometry=[line1], crs=28992)
    ds3 = nlmod.grid.refine(
        ds, model_ws=str(gridgen_ws), refinement_features=[(gdf, 1)]
    )
    assert nlmod.grid.get_grid_type(ds3) == "vertex"
