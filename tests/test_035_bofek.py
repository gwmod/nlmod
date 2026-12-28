import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box

import nlmod


def test_bofek_legend():
    cmap, norm, legend = nlmod.plot.get_bofek_legend()
    assert {"label", "color"}.issubset(legend.columns)
    assert 1001 in legend.index
    assert cmap.N == len(legend)


def test_bofek_plot():
    gdf = gpd.GeoDataFrame(
        {"BOFEK2020": [1001, 1002, 999999]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
        crs="EPSG:28992",
    )
    f, ax = plt.subplots()
    nlmod.plot.bofek(gdf, ax=ax)
    # only the codes that are present in the legend are plotted and listed
    assert len(ax.get_legend().get_patches()) == 2
    plt.close(f)


def test_bofek_download(tmp_path):
    extent = [119900, 120000, 440000, 440100]
    gdf = nlmod.read.bofek.download_bofek_gdf(extent, tmp_path)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert "BOFEK2020" in gdf.columns
