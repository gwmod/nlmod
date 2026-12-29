import json

import flopy
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

import nlmod


@pytest.fixture(params=["structured", "vertex"])
def grid_case(request):
    """Return the intersection object and both addresses for point (2.5, 0.5)."""
    if request.param == "structured":
        grid = flopy.discretization.StructuredGrid(delc=np.ones(2), delr=np.ones(3))
        return flopy.utils.GridIntersect(grid), (1, 2), {"row": 1, "col": 2}

    grid = flopy.discretization.VertexGrid(
        vertices=[(0, 1, 0), (1, 1, 1), (2, 2, 1), (3, 2, 0), (4, 3, 1), (5, 3, 0)],
        cell2d=[(0, 1.5, 0.5, 4, 0, 1, 2, 3), (1, 2.5, 0.5, 4, 3, 2, 4, 5)],
    )
    return flopy.utils.GridIntersect(grid), 1, {"icell2d": 1}


def test_gdf_to_grid_legacy_cellid(grid_case, caplog):
    ix, cellid, expected = grid_case
    gdf = gpd.GeoDataFrame(geometry=[Point(2.5, 0.5), Point(2.6, 0.5)])
    default = nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True)
    assert default["cellid"].tolist() == [cellid, cellid]
    assert expected.keys().isdisjoint(default.columns)
    assert sum("add_cellid" in msg for msg in caplog.messages) == 1

    caplog.clear()
    legacy = nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True, add_cellid=True)
    assert legacy.equals(default)
    assert "add_cellid" not in caplog.text


def test_gdf_to_grid_integer_columns(grid_case, caplog):
    ix, _, expected = grid_case
    gdf = gpd.GeoDataFrame({"site": [Point(2.5, 0.5)]}, geometry="site", crs=28992)
    gdf.index.name = "source"
    result = nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True, add_cellid=False)
    assert "add_cellid" not in caplog.text
    assert result.index.name == gdf.index.name
    assert result.crs == gdf.crs
    assert result.geometry.name == "site"
    properties = json.loads(result.to_json())["features"][0]["properties"]
    assert properties == expected
    assert all(isinstance(value, int) for value in properties.values())
    assert gdf.columns.tolist() == ["site"]


@pytest.mark.parametrize("geometry", [[], [Point(10, 10)]])
def test_gdf_to_grid_empty(grid_case, geometry):
    ix, _, expected = grid_case
    gdf = gpd.GeoDataFrame(geometry=geometry)
    empty = nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True, add_cellid=False)
    assert empty.empty
    assert "cellid" not in empty
    for name in expected:
        assert np.issubdtype(empty[name].dtype, np.integer)


def test_gdf_to_grid_existing_column(grid_case):
    ix, _, expected = grid_case
    for name in expected:
        gdf = gpd.GeoDataFrame({name: [42]}, geometry=[Point(2.5, 0.5)])
        with pytest.raises(ValueError, match=name):
            nlmod.grid.gdf_to_grid(gdf, ix=ix, silent=True, add_cellid=False)
