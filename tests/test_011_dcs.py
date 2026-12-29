import matplotlib.pyplot as plt
import numpy as np
import util

import nlmod


def test_dcs_structured():
    ds = util.get_ds_structured()
    line = [(0, 0), (1000, 1000)]
    plt.subplots()
    dcs = nlmod.plot.DatasetCrossSection(ds, line)
    dcs.plot_layers()
    dcs.label_layers()
    dcs.plot_array(ds["kh"], alpha=0.5)
    dcs.plot_grid()
    dcs.hatch_layers(ds.layer[::2])


def test_dcs_cs_model():
    ds = util.get_ds_structured([0, 1000, 0, 100], delr=100)
    line = [(0, 0), (1000, 100)]
    plt.subplots()
    dcs = nlmod.plot.DatasetCrossSection(ds, line)
    dcs.plot_layers()
    dcs.label_layers()
    dcs.plot_array(ds["kh"], alpha=0.5)
    dcs.plot_grid()


def test_dcs_vertex():
    ds = util.get_ds_vertex()
    line = [(0, 0), (1000, 1000)]
    plt.subplots()
    dcs = nlmod.plot.DatasetCrossSection(ds, line)
    dcs.plot_layers()
    dcs.label_layers()
    dcs.plot_array(ds["kh"], alpha=0.5)
    dcs.plot_grid(vertical=False)
    dcs.hatch_layers(ds.layer[::2])


def test_cross_section_utils():
    ds = util.get_ds_vertex()
    line = [(0, 0), (1000, 1000)]
    _, ax = plt.subplots(1, 1, figsize=(10, 4))
    dcs = nlmod.plot.DatasetCrossSection(ds, line, ax=ax)
    dcs.plot_layers()
    dcs.label_layers()
    dcs.plot_array(ds["kh"], alpha=0.5)
    dcs.plot_grid(vertical=False)

    # add a map at the bottom right corner, 35 % of axes hight
    axes_bounds = nlmod.plot.plotutil.get_inset_map_bounds(
        ax=ax, extent=ds.extent, height=0.35, right=True
    )
    mapax = nlmod.plot.inset_map(ax, ds.extent, provider=None, axes_bounds=axes_bounds)
    nlmod.plot.add_xsec_line_and_labels(line, ax, mapax)

    # add a map at the top left corner, 20 % of axes width
    axes_bounds = nlmod.plot.get_inset_map_bounds(
        ax=ax,
        extent=ds.extent,
        width=0.2,
        right=False,
        bottom=False,
    )
    mapax = nlmod.plot.inset_map(ax, ds.extent, provider=None, axes_bounds=axes_bounds)
    nlmod.plot.add_xsec_line_and_labels(line, ax, mapax, buffer=1.0)


def test_dcs_disjoint_top_bot_nan():
    ds = util.get_ds_structured([0, 200, 0, 100], delr=100, delc=100, botm=[-5, -10])
    botm = ds["botm"].values.astype(float).copy()
    botm[0, 0, 1] = np.nan
    botm[1, 0, 0] = np.nan
    ds["botm"] = (ds["botm"].dims, botm)

    line = [(0, 50), (200, 50)]
    plt.subplots()
    dcs = nlmod.plot.DatasetCrossSection(ds, line)
    polygons = dcs.plot_layers()
    assert len(polygons) == 1
    assert dcs.plot_layers(only_labels=True) == []
    hatched = dcs.hatch_layers(ds.layer.values)
    assert len(hatched) == 1
