import builtins
import json
import re
import webbrowser
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon

import nlmod


def _extract_config(html_text):
    match = re.search(r"const CONFIG = (\{.*?\});", html_text, re.DOTALL)
    assert match is not None, "CONFIG JSON block not found in generated HTML"
    return json.loads(match.group(1))


def test_choose_extent_defaults(monkeypatch):
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

    path = nlmod.util.choose_extent(open_browser=False)
    try:
        assert isinstance(path, Path)
        assert path.is_file()
        assert path.suffix == ".html"
        assert opened == []

        content = path.read_text(encoding="utf-8")
        assert "EPSG:28992" in content
        assert "service.pdok.nl/brt/achtergrondkaart/wmts/v2_0" in content
        assert "photon.komoot.io" in content
        assert "nominatim.openstreetmap.org" in content
        assert "api.pdok.nl" in content
        assert "chk-search-extent" in content
        config = _extract_config(content)
        assert config == {
            "extent": None,
            "resolution": 100,
            "background": "standaard",
            "gdf": None,
        }
    finally:
        path.unlink(missing_ok=True)


def test_choose_extent_opens_browser(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

    out_file = tmp_path / "subdir" / "extent.html"
    path = nlmod.util.choose_extent(
        extent=[116500, 120000, 439000, 442000],
        resolution=25,
        background="nlmaps.luchtfoto",
        filename=out_file,
        open_browser=True,
    )

    assert path == out_file
    assert out_file.is_file()
    assert opened == [out_file.resolve().as_uri()]

    config = _extract_config(out_file.read_text(encoding="utf-8"))
    assert config == {
        "extent": [116500, 120000, 439000, 442000],
        "resolution": 25,
        "background": "luchtfoto",
        "gdf": None,
    }


def test_choose_extent_float_resolution_and_coords(tmp_path):
    out_file = tmp_path / "float_extent.html"
    nlmod.util.choose_extent(
        extent=(116500.5, 120000.0, 439000.25, 442000.0),
        resolution=0.5,
        background="grijs",
        filename=out_file,
        open_browser=False,
    )
    config = _extract_config(out_file.read_text(encoding="utf-8"))
    assert config == {
        "extent": [116500.5, 120000, 439000.25, 442000],
        "resolution": 0.5,
        "background": "grijs",
        "gdf": None,
    }


def test_choose_extent_with_gdf_reprojects_to_rd(tmp_path):
    gdf = gpd.GeoDataFrame(
        {
            "name": ["Well A", "Canal", "Study area"],
            "date": [pd.Timestamp("2024-01-01"), pd.NaT, pd.Timestamp("2025-05-01")],
            "value": [1.5, float("nan"), 3.0],
        },
        geometry=[
            Point(5.38720621, 52.1551744),
            LineString([(5.38, 52.15), (5.40, 52.16)]),
            Polygon([(5.37, 52.14), (5.41, 52.14), (5.41, 52.17), (5.37, 52.17)]),
        ],
        crs="EPSG:4326",
    )
    out_file = tmp_path / "with_gdf.html"
    nlmod.util.choose_extent(gdf=gdf, filename=out_file, open_browser=False)

    config = _extract_config(out_file.read_text(encoding="utf-8"))
    gj = config["gdf"]
    assert gj is not None
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 3
    # Amersfoort point should reproject close to (155000, 463000)
    x, y = gj["features"][0]["geometry"]["coordinates"]
    assert abs(x - 155000) < 5
    assert abs(y - 463000) < 5
    assert gj["features"][1]["properties"]["value"] is None
    assert gj["features"][1]["properties"]["date"] is None


def test_choose_extent_with_gdf_no_crs_and_extra_geom_col(tmp_path):
    gdf = gpd.GeoDataFrame(
        {
            "label": ["p1", "p2"],
            "other_geom": gpd.GeoSeries([Point(1, 2), Point(3, 4)]),
        },
        geometry=[Point(150000, 450000), None],
    )
    out_file = tmp_path / "gdf_no_crs.html"
    nlmod.util.choose_extent(gdf=gdf, filename=out_file, open_browser=False)

    config = _extract_config(out_file.read_text(encoding="utf-8"))
    gj = config["gdf"]
    assert len(gj["features"]) == 1
    assert gj["features"][0]["geometry"]["coordinates"] == [150000.0, 450000.0]
    assert "other_geom" not in gj["features"][0]["properties"]


def test_choose_extent_with_geoseries_and_empty_gdf(tmp_path):
    gs = gpd.GeoSeries([Point(155000, 463000)], crs="EPSG:28992")
    out_file = tmp_path / "geoseries.html"
    nlmod.util.choose_extent(gdf=gs, filename=out_file, open_browser=False)
    config = _extract_config(out_file.read_text(encoding="utf-8"))
    assert len(config["gdf"]["features"]) == 1

    empty_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:28992")
    out_empty = tmp_path / "empty_gdf.html"
    nlmod.util.choose_extent(gdf=empty_gdf, filename=out_empty, open_browser=False)
    assert _extract_config(out_empty.read_text(encoding="utf-8"))["gdf"] is None


def test_choose_extent_invalid_gdf():
    with pytest.raises(TypeError, match="GeoDataFrame"):
        nlmod.util.choose_extent(gdf={"not": "a gdf"}, open_browser=False)


def test_choose_extent_inline(monkeypatch):
    IPython_display = pytest.importorskip("IPython.display")

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

    result = nlmod.util.choose_extent(
        extent=[100000, 110000, 400000, 410000],
        resolution=500,
        inline=True,
        height=720,
    )

    assert opened == []
    assert isinstance(result, IPython_display.HTML)
    assert "<iframe " in result.data
    assert "height:720px" in result.data
    assert "allow=&quot;clipboard-write&quot;" not in result.data
    assert 'allow="clipboard-write"' in result.data


def test_choose_extent_inline_without_ipython(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "IPython.display" or name.startswith("IPython"):
            raise ImportError("No module named 'IPython'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="IPython is required"):
        nlmod.util.choose_extent(inline=True)


@pytest.mark.parametrize(
    "resolution", [0, -10, float("nan"), float("inf"), True, "100"]
)
def test_choose_extent_invalid_resolution(resolution):
    with pytest.raises(ValueError, match="resolution"):
        nlmod.util.choose_extent(resolution=resolution, open_browser=False)


@pytest.mark.parametrize("background", ["unknown", 123])
def test_choose_extent_invalid_background(background):
    with pytest.raises(ValueError, match="background"):
        nlmod.util.choose_extent(background=background, open_browser=False)


@pytest.mark.parametrize(
    "extent",
    [
        123,
        [100000, 110000, 400000],
        [110000, 100000, 400000, 410000],
        [100000, 110000, 410000, 400000],
        [100000, 100000, 400000, 410000],
        [100000, float("nan"), 400000, 410000],
        [True, 110000, 400000, 410000],
    ],
)
def test_choose_extent_invalid_extent(extent):
    with pytest.raises(ValueError, match="extent"):
        nlmod.util.choose_extent(extent=extent, open_browser=False)
