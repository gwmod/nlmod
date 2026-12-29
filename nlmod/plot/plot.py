import json
import logging
import os
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import PatchCollection
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
)
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from .. import NLMOD_DATADIR
from ..dims.grid import (
    get_affine_mod_to_world,
    get_delc,
    get_delr,
    get_extent,
    get_extent_gdf,
    modelgrid_from_ds,
)
from ..dims.layers import calculate_thickness
from ..dims.shared import get_area
from ..read import geotop, rws
from .dcs import DatasetCrossSection
from .plotutil import (
    add_background_map,
    get_figsize,
    get_map,
    get_patches,
    title_inside,
)

logger = logging.getLogger(__name__)


def surface_water(model_ds, ax=None, **kwargs):
    """Plot surface water from model dataset.

    Parameters
    ----------
    model_ds : xarray.Dataset
        Model dataset containing surface water data.
    ax : matplotlib Axes, optional
        Axes to plot on. The default is None.
    **kwargs : dict
        Additional keyword arguments passed to GeoDataFrame.plot.

    Returns
    -------
    ax : matplotlib Axes
        Axes with surface water plotted.
    """
    surf_water = rws.get_gdf_surface_water(model_ds)

    if ax is None:
        _, ax = plt.subplots()
    surf_water.plot(ax=ax, add_labels=kwargs.pop("add_labels", False), **kwargs)

    return ax


def modelgrid(ds, ax=None, rotated=False, **kwargs):
    """Plot model grid from dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Model dataset.
    ax : matplotlib Axes, optional
        Axes to plot on. The default is None.
    rotated : bool, optional
        Whether the grid is rotated. The default is False.
    **kwargs : dict
        Additional keyword arguments passed to modelgrid.plot.

    Returns
    -------
    ax : matplotlib Axes
        Axes with model grid plotted.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
        ax.set_aspect("auto")
    modelgrid = modelgrid_from_ds(ds, rotated=rotated)
    extent = None if ax.get_autoscale_on() else ax.axis()
    modelgrid.plot(ax=ax, **kwargs)
    if extent is not None:
        ax.axis(extent)

    return ax


def modelextent(ds, dx=None, ax=None, rotated=False, **kwargs):
    """Plot model extent.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset containing the data.
    dx : float, optional
        The buffer around the model extent. Default is 5% of the longest model edge.
    ax : matplotlib.axes.Axes, optional
        The axes object to plot on. If not provided, a new figure and axes will be
        created.
    rotated : bool, optional
        When True, plot the model extent in real-world coordinates for rotated grids.
        The default is False, which plots the model extent in local coordinates.
    **kwargs
        Additional keyword arguments to pass to the boundary plot.

    Returns
    -------
    ax : matplotlib.axes.Axes
        axes object
    """
    extent = xmin, xmax, ymin, ymax = get_extent(ds, rotated=rotated)
    if dx is None:
        dx = max(0.05 * (xmax - xmin), 0.05 * (ymax - ymin))
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
        ax.axis("scaled")

        ax.axis([xmin - dx, xmax + dx, ymin - dx, ymax + dx])
    gdf = get_extent_gdf(ds, rotated=rotated)
    extent = None if ax.get_autoscale_on() else ax.axis()
    gdf.boundary.plot(ax=ax, **kwargs)
    if extent is not None:
        ax.axis(extent)
    return ax


def layer_violins(
    ds,
    var,
    *,
    log_scale=False,
    colors=None,
    area_weighted=True,
    min_cells=30,
    ax=None,
):
    """Compare the distribution of a model variable across layers.

    Each layer is shown as a horizontal violin with the interquartile range (bar)
    and median (dot). Layers with fewer than `min_cells` values get min-max
    whiskers instead of a violin, and a warning is logged. Only cells with a
    thickness larger than 0 are included.

    Parameters
    ----------
    ds : xarray.Dataset
        Model dataset with a structured or vertex grid, including 'top' and 'botm'.
    var : str or xarray.DataArray
        Variable name in ds, or a DataArray on the model grid, with a layer
        dimension and spatial dimensions only. Select a time step first for
        time-dependent data. Nonfinite values are ignored, so use `where` to
        exclude cells.
    log_scale : bool, optional
        Compute the statistics on log10 values. Values <= 0 are excluded.
    colors : str, sequence or dict, optional
        One color, a color per layer (in layer order), or {layer name: color}.
        Layers missing from a dict get the default color.
    area_weighted : bool, optional
        Weigh the densities and quantiles by cell area. The default is True.
    min_cells : int, optional
        Minimum number of values needed to draw a violin. The default is 30.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. By default, create a new figure.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The first layer appears at the top. Empty layers retain their labels.
    """
    da = ds[var] if isinstance(var, str) else var
    if "layer" not in da.dims or da.sizes["layer"] == 0 or "time" in da.dims:
        raise ValueError(
            f"Expected a nonempty layer dimension and no time dimension, got {da.dims}"
        )
    da = da.where(calculate_thickness(ds) > 0)
    layers = da["layer"].values

    if colors is None or isinstance(colors, dict):
        colors = [(colors or {}).get(name, "C0") for name in layers]
    elif isinstance(colors, str):
        colors = [colors] * len(layers)

    if area_weighted:
        area = ds["area"] if "area" in ds else get_area(ds)
    else:
        area = xr.ones_like(da.isel(layer=0, drop=True), dtype=float)

    da, area = xr.broadcast(da, area)
    da = da.transpose("layer", ...)
    area = area.transpose(*da.dims)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 1 + 0.35 * len(layers)), layout="constrained")

    labels = []
    sparse_layers = []
    for i, (name, color) in enumerate(zip(layers, colors, strict=True)):
        values = da.values[i].ravel()
        finite = np.isfinite(values)
        values, weights = values[finite], area.values[i].ravel()[finite]
        excluded = ""
        if log_scale:
            positive = values > 0
            if not positive.all():
                excluded = f", {np.sum(~positive):,} ≤0 excluded"
            values, weights = np.log10(values[positive]), weights[positive]
        labels.append(f"{name} (n={values.size:,}{excluded})")

        if values.size == 0:
            continue

        order = np.argsort(values)
        values, weights = values[order], weights[order]
        cumulative = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
        q25, median, q75 = np.interp([0.25, 0.5, 0.75], cumulative, values)

        if values.size < min_cells:
            sparse_layers.append(str(name))
            ax.plot(values[[0, -1]], [i, i], "k|-", markersize=10)
        # a density estimate is impossible for a constant layer
        elif values[0] < values[-1]:
            coords = np.linspace(values[0], values[-1], 200)
            stats = {
                "coords": coords,
                "vals": gaussian_kde(values, weights=weights)(coords),
                "mean": np.average(values, weights=weights),
                "median": median,
                "min": values[0],
                "max": values[-1],
            }
            # requires matplotlib > 3.10 for orientation="horizontal"
            body = ax.violin(
                [stats],
                positions=[i],
                widths=0.85,
                showextrema=False,
                orientation="horizontal",
            )["bodies"][0]
            body.set(facecolor=color, edgecolor="0.3", alpha=0.6, linewidth=0.8)

        ax.hlines(i, q25, q75, color="k", linewidth=4)
        ax.plot(median, i, "o", mfc="w", mec="k", markersize=5, zorder=3)

    if sparse_layers:
        logger.warning(
            f"Fewer than {min_cells} values in layer(s) {', '.join(sparse_layers)}, "
            "plotting min-max whiskers instead of violins"
        )

    ax.set_yticks(range(len(layers)), labels)
    ax.set_ylim(len(layers) - 0.5, -0.5)

    if log_scale:
        # the data are log10 values, so label the ticks in the original units
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(lambda x, _: f"{10**x:.3g}")
        lo, hi = ax.get_xlim()
        decades = np.arange(np.floor(lo), np.ceil(hi))
        minor = (decades[:, None] + np.log10(np.arange(2, 10))).ravel()
        ax.set_xticks(minor[(minor > lo) & (minor < hi)], minor=True)

    units = da.attrs.get("units")
    ax.set_xlabel(f"{da.name or ''} [{units}]" if units else da.name)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    return ax


def facet_plot(
    ds,
    da,
    dim="layer",
    selection=None,
    cmap="turbo",
    rotated=True,
    figsize=(10, 10),
    layout=None,
    show_titles=True,
    show_ticks=True,
    base=10_000,
    fmt_base=1_000,
    fmt="{:.0f}",
    colorbar=True,
    **kwargs,
):
    """Plot a facet grid of maps for each layer in the dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset containing the data to be plotted. Must contain a "layer" dimension.
    da : str or xarray.DataArray
        The name of the DataArray in ds to be plotted, or the DataArray itself.
    dim : str, optional
        The dimension along which to facet the plots. Default is "layer".
    selection : list, optional
        A list of dimension names i.e. layer names or timestamps to select from the
        dataset before plotting. Default is None, which plots all layers.
    cmap : str or Colormap, optional
        The colormap to be used for the plots. Default is "turbo".
    rotated : bool, optional
        When True, plot the data in real-world coordinates for rotated grids.
        The default is True, which plots the data in local coordinates.
    figsize : tuple, optional
        The size of the figure in inches. Default is (10, 10).
    layout : str or None, optional
        Matplotlib subplot layout mode passed to get_map. The default is None,
        which avoids the overhead of constrained layout during batch rendering.
    show_titles : bool, optional
        When True, draw a title inside each facet. Default is True.
    show_ticks : bool, optional
        When True, draw axis ticks using base and fmt_base. Set to False for
        faster batch rendering. Default is True.
    base : int, optional
        The base for the axis tick formatting. Default is 1,000.
    fmt_base : int, optional
        The base for the tick labels formatting. Default is 1,000.
    fmt : str, optional
        The format string for the tick labels. Default is "{:.0f}".
    **kwargs
        Additional keyword arguments to be passed to the data_array function for
        plotting.

    Returns
    -------
    axes : numpy.ndarray
        An array of matplotlib.axes.Axes objects corresponding to each layer plotted.
    """
    if isinstance(da, str):
        da = ds[da]

    if selection is None:
        selection = da[dim].values

    nselection = len(selection)
    if nselection == 0:
        raise ValueError("selection must contain at least one value")

    ndim = np.sqrt(nselection)
    nrows = np.floor(ndim).astype(int)
    ncols = np.ceil(ndim).astype(int)
    if nrows * ncols < nselection:
        nrows += 1

    f, axes = get_map(
        get_extent(ds, rotated=rotated),
        figsize=figsize,
        nrows=nrows,
        ncols=ncols,
        sharex=True,
        sharey=True,
        base=base if show_ticks else None,
        fmt_base=fmt_base,
        fmt=fmt,
        layout=layout,
    )

    plot_ds = ds
    if "icell2d" in da.dims:
        plot_ds = get_patches(ds, rotated=rotated)

    qm = None  # please linter
    for i, isel in enumerate(selection):
        iax = axes.flat[i] if isinstance(axes, np.ndarray) else axes
        qm = data_array(
            da.loc[{dim: isel}],
            plot_ds,
            ax=iax,
            cmap=cmap,
            rotated=rotated,
            **kwargs,
        )
        if show_titles:
            if isinstance(isel, np.datetime64):
                isel = pd.Timestamp(isel)
            title_inside(f"{isel}", ax=iax)
    if isinstance(axes, np.ndarray):
        for j in range(nselection, len(axes.flat)):
            axes.flat[j].set_visible(False)
    if qm is not None and colorbar:
        cbar = f.colorbar(qm, ax=axes)
        cbar.set_label(f"{da.name} [{da.attrs.get('units', '')}]")
    return axes


def data_array(da, ds=None, ax=None, rotated=False, edgecolor=None, **kwargs):
    """Plot an xarray DataArray, using information from the model Dataset ds.

    Parameters
    ----------
    da : xarray.DataArray
        The DataArray (structured or vertex) you like to plot.
    ds : xarray.DataSet, optional
        Needed when the gridtype is vertex or rotated is True. The default is None.
    ax : matplotlib.Axes, optional
        The axes used for plotting. Set to current axes when None. The default is None.
    rotated : bool, optional
        When True, plot the data-array in real-world coordinates for rotated grids.
        The default is False, which plots the data-array in local coordinates.
    **kwargs : cit
        Kwargs are passed to PatchCollection (vertex) or pcolormesh (structured).

    Returns
    -------
    matplotlib QuadMesh or PatchCollection
        The object containing the cells.
    """
    if ax is None:
        ax = plt.gca()
    if "layer" in da.dims:
        msg = (
            "The suppplied DataArray in nlmod.plot.data_darray contains multiple "
            "layers. Please select a layer first."
        )
        raise (ValueError(msg))
    if "icell2d" in da.dims:
        if ds is None:
            raise (ValueError("Supply model dataset (ds) for grid information"))
        if isinstance(ds, list):
            patches = ds
        else:
            patches = get_patches(ds, rotated=rotated)
        if edgecolor is None:
            edgecolor = "face"
        pc = PatchCollection(patches, edgecolor=edgecolor, **kwargs)
        pc.set_array(da)
        ax.add_collection(pc)
        if ax.get_autoscale_on():
            extent = get_extent(ds, rotated=rotated)
            ax.axis(extent)
        return pc
    else:
        if ds is None:
            x = da.x
            y = da.y
            shading = "nearest"
        else:
            x = ds["x"].values
            dx = get_delr(ds)
            x = np.hstack((x - dx / 2, x[-1] + dx[-1] / 2))

            y = ds["y"].values
            dy = get_delc(ds)
            y = np.hstack((y + dy / 2, y[-1] - dy[-1] / 2))
            shading = "flat"
        if rotated:
            if ds is None:
                raise (ValueError("Supply model dataset (ds) for grid information"))
            if "angrot" in ds.attrs and ds.attrs["angrot"] != 0.0:
                affine = get_affine_mod_to_world(ds)
                x, y = affine @ np.meshgrid(x, y)
        return ax.pcolormesh(x, y, da, shading=shading, edgecolor=edgecolor, **kwargs)


def geotop_strat_in_cross_section(
    line,
    gt=None,
    ax=None,
    legend=True,
    legend_loc=None,
    strat_props=None,
    alpha=None,
    **kwargs,
):
    """Plot the stratigraphic-data of GeoTOP in a cross-section.

    Parameters
    ----------
    line : shapely.LineString
        The line along which the GeoTOP data is plotted
    gt : xr.Dataset, optional
        The voxel-dataset from GeoTOP. It is downloaded with the method
        `nlmod.read.geotop.get_geotop()` if None. The default is None.
    ax : matplotlib.Axes, optional
        The axes in which the cross-section is plotted. Will default to the current axes
        if None. The default is None.
    legend : bool, optional
        When True, add a legend to the plot with the lithology-classes. The default is
        True.
    legend_loc : None or str, optional
        The location of the legend. See matplotlib documentation. The default is None.
    strat_props : pd.DataFrame, optional
        A DataFrame containing the properties of the stratigraphic classes.
        Will call nlmod.read.geotop.get_strat_props() when None. The default is None.
    alpha : float, optional
        Opacity for plot_array function, The default is None.
    **kwargs : dict
        kwargs are passed onto DatasetCrossSection.

    Returns
    -------
    cs : DatasetCrossSection
        The instance of DatasetCrossSection that is used to plot the cross-section.
    """
    if strat_props is None:
        strat_props = geotop.get_strat_props()

    cs = geotop_var_in_cross_section(
        line,
        "strat",
        gt=gt,
        ax=ax,
        legend=legend,
        legend_loc=legend_loc,
        var_props=strat_props,
        alpha=alpha,
        label_col="code",
        **kwargs,
    )
    return cs


def geotop_lithok_in_cross_section(
    line,
    gt=None,
    ax=None,
    legend=True,
    legend_loc=None,
    lithok_props=None,
    alpha=None,
    **kwargs,
):
    """PLot the lithoclass-data of GeoTOP in a cross-section.

    Parameters
    ----------
    line : shapely.LineString
        The line along which the GeoTOP data is plotted
    gt : xr.Dataset, optional
        The voxel-dataset from GeoTOP. It is downloaded with the method
        `nlmod.read.geotop.get_geotop()` if None. The default is None.
    ax : matplotlib.Axes, optional
        The axes in which the cross-section is plotted. Will default to the current axes
        if None. The default is None.
    legend : bool, optional
        When True, add a legend to the plot with the lithology-classes. The default is
        True.
    legend_loc : None or str, optional
        The location of the legend. See matplotlib documentation. The default is None.
    lithok_props : pd.DataFrame, optional
        A DataFrame containing the properties of the lithoclasses.
        Will call nlmod.read.geotop.get_lithok_props() when None. The default is None.
    alpha : float, optional
        Opacity for plot_array function, The default is None.


    **kwargs : dict
        kwargs are passed onto DatasetCrossSection.

    Returns
    -------
    cs : DatasetCrossSection
        The instance of DatasetCrossSection that is used to plot the cross-section.
    """
    if lithok_props is None:
        lithok_props = geotop.get_lithok_props()

    cs = geotop_var_in_cross_section(
        line,
        "lithok",
        gt=gt,
        ax=ax,
        legend=legend,
        legend_loc=legend_loc,
        var_props=lithok_props,
        alpha=alpha,
        **kwargs,
    )
    return cs


def geotop_var_in_cross_section(
    line,
    var,
    gt=None,
    ax=None,
    legend=True,
    legend_loc=None,
    var_props=None,
    alpha=None,
    label_col="name",
    **kwargs,
):
    """Plot a variable (lithoclass or stratigraphy) from GeoTOP in a cross-section.

    Parameters
    ----------
    line : shapely.LineString
        The line along which the GeoTOP data is plotted
    var : str
        The variable in the GeoTOP dataset to plot in the cross-section. Can be
        'lithok' or 'strat'
    gt : xr.Dataset, optional
        The voxel-dataset from GeoTOP. It is downloaded with the method
        `nlmod.read.geotop.get_geotop()` if None. The default is None.
    ax : matplotlib.Axes, optional
        The axes in which the cross-section is plotted. Will default to the current axes
        if None. The default is None.
    legend : bool, optional
        When True, add a legend to the plot with the lithology-classes. The default is
        True.
    legend_loc : None or str, optional
        The location of the legend. See matplotlib documentation. The default is None.
    var_props : pd.DataFrame, optional
        A DataFrame containing the properties of the variable (lithoclasses or
        stratigraphy). Will call nlmod.read.geotop.get_{var}_props() when None.
        The default is None.
    alpha : float, optional
        Opacity for plot_array function, The default is None.
    label_col : str, optional
        column in the var_props dataframe to use a a label. The default is 'name'.
    **kwargs : dict
        kwargs are passed onto DatasetCrossSection.

    Returns
    -------
    cs : DatasetCrossSection
        The instance of DatasetCrossSection that is used to plot the cross-section.
    """
    if ax is None:
        ax = plt.gca()

    if gt is None:
        # download geotop
        x = [coord[0] for coord in line.coords]
        y = [coord[1] for coord in line.coords]
        extent = [min(x), max(x), min(y), max(y)]
        gt = geotop.download_geotop(extent)

    if "top" not in gt or "botm" not in gt:
        gt = geotop.add_top_and_botm(gt)

    if var_props is None:
        if var == "lithok":
            var_props = geotop.get_lithok_props()
        elif var == "strat":
            var_props = geotop.get_strat_props()
        else:
            raise ValueError(
                f"Variable {var} not recognized. Can only be 'lithok' or 'strat'."
            )

    cs = DatasetCrossSection(gt, line, layer="z", ax=ax, **kwargs)
    array, cmap, norm = _get_geotop_cmap_and_norm(gt[var], var_props)
    cs.plot_array(array, norm=norm, cmap=cmap, alpha=alpha)

    if legend:
        # make a legend with dummy handles
        _add_geotop_var_legend(
            var_props, ax, var=gt[var], label_col=label_col, loc=legend_loc
        )

    return cs


def geotop_lithok_on_map(
    gt, z=None, ax=None, legend=True, legend_loc=None, lithok_props=None, **kwargs
):
    """PLot the lithoclass-data of GeoTOP on a map.

    Parameters
    ----------
    gt : xr.Dataset or xr.DataArray
        The voxel-dataset from GeoTOP or the lithok-DataArray from GeoTOP.
    z : float, optional
        The z-value of the lithok-data to plot on the map.
    ax : matplotlib.Axes, optional
        The axes in which the array is plotted. Will default to the current axes if
        None. The default is None.
    legend : bool, optional
        When True, add a legend to the plot with the lithology-classes. The default is
        True.
    legend_loc : None or str, optional
        The location of the legend. See matplotlib documentation. The default is None.
    lithok_props : pd.DataFrame, optional
        A DataFrame containing the properties of the lithoclasses.
        Will call nlmod.read.geotop.get_lithok_props() when None. The default is None.

    **kwargs : dict
        kwargs are passed onto ax.pcolormesh.

    Returns
    -------
    qm : matplotlib.collections.QuadMesh
    """
    if ax is None:
        ax = plt.gca()
    if isinstance(gt, xr.Dataset):
        lithok = gt["lithok"]
    else:
        lithok = gt
    if "z" in lithok.dims:
        if z is None:
            raise (ValueError("Select a depth (z) in the GeoTOP data first"))
        lithok = lithok.sel(z=z, method="nearest")
    if lithok_props is None:
        lithok_props = geotop.get_lithok_props()

    array, cmap, norm = _get_geotop_cmap_and_norm(lithok, lithok_props)
    qm = ax.pcolormesh(lithok.x, lithok.y, array, norm=norm, cmap=cmap, **kwargs)
    if legend:
        # make a legend with dummy handles
        _add_geotop_var_legend(lithok_props, ax, var=lithok, loc=legend_loc)
    return qm


def _add_geotop_var_legend(var_props, ax, var=None, label_col="name", **kwargs):
    """Add a legend with lithok- or strat-data."""
    handles = []
    if var is None:
        unique_vals = var_props.index
    else:
        unique_vals = np.unique(var)
        unique_vals = unique_vals[~np.isnan(unique_vals)]
    for index in unique_vals:
        color = var_props.at[index, "color"]
        label = var_props.at[int(index), label_col]
        handles.append(Patch(facecolor=color, label=label))
    return ax.legend(handles=handles, **kwargs)


def _get_geotop_cmap_and_norm(lithok, lithok_props):
    """Get an array of lithok-values, with a corresponding colormap and norm."""
    lithok_un = np.unique(lithok)
    lithok_un = lithok_un[~np.isnan(lithok_un)]
    array = np.full(lithok.shape, np.nan)
    colors = []
    for i, ilithok in enumerate(lithok_un):
        ilithok = int(ilithok)
        array[lithok == ilithok] = i
        colors.append(lithok_props.at[ilithok, "color"])
    cmap = ListedColormap(colors)
    norm = Normalize(-0.5, np.nanmax(array) + 0.5)
    return array, cmap, norm


def get_bofek_legend():
    """Get the legend of the BOFEK2020 soil map.

    Returns
    -------
    cmap : matplotlib.colors.ListedColormap
        Colormap with one color per BOFEK cluster, in the order of `legend`.
    norm : matplotlib.colors.BoundaryNorm
        Norm that maps the position of a cluster in `legend` (0 .. n-1) to its color.
    legend : pd.DataFrame
        DataFrame indexed by the BOFEK cluster code, with columns 'label' and 'color'.
    """
    fname = os.path.join(NLMOD_DATADIR, "bofek", "bofek.json")
    with open(fname, encoding="utf-8") as fo:
        legend = pd.DataFrame(json.load(fo)).set_index("value").sort_index()
    cmap = ListedColormap(legend["color"].tolist())
    norm = BoundaryNorm(np.arange(len(legend) + 1) - 0.5, len(legend))
    return cmap, norm, legend


def bofek(gdf, ax=None, column="BOFEK2020", legend=True, legend_loc=None, **kwargs):
    """Plot a BOFEK2020 GeoDataFrame, using the official BOFEK colors.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame with BOFEK clusters, for instance from
        nlmod.read.bofek.download_bofek_gdf.
    ax : matplotlib.Axes, optional
        The axes in which the data is plotted. Will default to the current axes if
        None. The default is None.
    column : str, optional
        The column in gdf containing the BOFEK cluster codes. The default is
        "BOFEK2020".
    legend : bool, optional
        When True, add a legend with the clusters present in gdf. The default is True.
    legend_loc : None or str, optional
        The location of the legend. See matplotlib documentation. The default is None.
    **kwargs : dict
        kwargs are passed onto gdf.plot.

    Returns
    -------
    ax : matplotlib.Axes
    """
    if ax is None:
        ax = plt.gca()
    _, _, leg = get_bofek_legend()
    codes = pd.to_numeric(gdf[column], errors="coerce")
    missing = ~codes.isin(leg.index)
    if missing.any():
        logger.warning(
            "BOFEK codes not in legend, not plotted: %s",
            sorted(gdf.loc[missing, column].unique(), key=str),
        )
    colors = codes.map(leg["color"])
    known = colors.notna()
    gdf.loc[known].plot(ax=ax, color=colors[known], **kwargs)
    if legend:
        present = leg.loc[leg.index.intersection(codes.unique())]
        handles = [
            Patch(facecolor=row["color"], label=row["label"])
            for _, row in present.iterrows()
        ]
        ax.legend(handles=handles, loc=legend_loc)
    return ax


def _get_figure(ax=None, da=None, ds=None, figsize=None, rotated=False, extent=None):
    # figure
    if ax is not None:
        f = ax.figure
    else:
        if extent is None:
            if ds is None:
                extent = [
                    da.x.values.min(),
                    da.x.values.max(),
                    da.y.values.min(),
                    da.y.values.max(),
                ]
            else:
                extent = get_extent(ds, rotated=rotated)

        if figsize is None:
            figsize = get_figsize(extent)
            # try to ensure pixel size is divisible by 2
            figsize = (figsize[0], np.round(figsize[1] / 0.02, 0) * 0.02)

        base = 10 ** int(np.log10(extent[1] - extent[0])) / 2
        if base < 1000:
            fmt = "{:.1f}"
        else:
            fmt = "{:.0f}"
        f, ax = get_map(extent, base=base, figsize=figsize, layout=None, fmt=fmt)
        ax.set_aspect("equal", adjustable="box")
    return f, ax


def map_array(
    da,
    ds,
    ilay=0,
    iper=0,
    extent=None,
    ax=None,
    title="",
    xlabel="X [km RD]",
    ylabel="Y [km RD]",
    date_fmt="%Y-%m-%d",
    norm=None,
    vmin=None,
    vmax=None,
    levels=None,
    cmap="viridis",
    alpha=1.0,
    colorbar=True,
    colorbar_label="",
    plot_grid=True,
    rotated=False,
    add_to_plot=None,
    background=False,
    figsize=None,
    animate=False,
    **kwargs,
):
    """Plot a map of a data array from a model dataset.

    Parameters
    ----------
    da : str, xr.DataArray, or np.ndarray
        Data array or variable name to plot.
    ds : xarray.Dataset
        Model dataset.
    ilay : int, optional
        Layer index to plot. The default is 0.
    iper : int, optional
        Stress period index to plot. The default is 0.
    extent : tuple, optional
        Extent for the plot. The default is None.
    ax : matplotlib Axes, optional
        Axes to plot on. The default is None.
    title : str, optional
        Plot title. The default is "".
    xlabel : str, optional
        X-axis label. The default is "X [km RD]".
    ylabel : str, optional
        Y-axis label. The default is "Y [km RD]".
    date_fmt : str, optional
        Date format string. The default is "%Y-%m-%d".
    norm : matplotlib.colors.Normalize, optional
        Color normalization. The default is None.
    vmin : float, optional
        Minimum value for color scale. The default is None.
    vmax : float, optional
        Maximum value for color scale. The default is None.
    levels : list, optional
        Contour levels. The default is None.
    cmap : str, optional
        Colormap name. The default is "viridis".
    alpha : float, optional
        Transparency. The default is 1.0.
    colorbar : bool, optional
        Show colorbar. The default is True.
    colorbar_label : str, optional
        Colorbar label. The default is "".
    plot_grid : bool, optional
        Plot grid. The default is True.
    rotated : bool, optional
        Whether the grid is rotated. The default is False.
    add_to_plot : callable, optional
        Function to add additional elements to the plot. The default is None.
    background : bool, optional
        Use background. The default is False.
    figsize : tuple, optional
        Figure size. The default is None.
    animate : bool, optional
        Animate the plot. The default is False.
    **kwargs : dict
        Additional keyword arguments passed to matplotlib imshow.

    Returns
    -------
    ax : matplotlib Axes
        Axes with the array plotted.
    """
    # get data
    if isinstance(da, str):
        da = ds[da]

    # select layer
    try:
        # check if layer is a dimension
        nlay = da["layer"].shape[0] if "layer" in da.dims else -1
    except IndexError:
        nlay = 0  # only one layer
    except KeyError:
        nlay = -1  # no dim layer
    if nlay >= 1:
        layer = da["layer"].isel(layer=ilay).item()
        da = da.isel(layer=ilay)
    elif nlay < 0:
        ilay = None
    else:
        ilay = 0
        layer = da["layer"].item()

    # select time
    if "time" in da.dims:
        try:
            nper = da["time"].shape[0]
        except IndexError:
            nper = 0  # only one timestep
        except KeyError:
            nper = -1  # no dim time
        if nper >= 1:
            if da["time"].dtype.kind == "M":
                t = pd.Timestamp(da["time"].isel(time=iper).item())
            else:
                t = da["time"].isel(time=iper).item()
            da = da.isel(time=iper)
        elif nper < 0:
            iper = None
        else:
            iper = 0
            t = pd.Timestamp(ds["time"].item())
    else:
        t = None

    f, ax = _get_figure(
        ax=ax, da=da, ds=ds, figsize=figsize, rotated=rotated, extent=extent
    )

    # get normalization if vmin/vmax are passed
    if vmin is not None or vmax is not None:
        norm = Normalize(vmin=vmin, vmax=vmax)

    # plot data
    pc = data_array(
        da, ds=ds, cmap=cmap, alpha=alpha, norm=norm, ax=ax, rotated=rotated
    )

    # bgmap
    if background:
        if not rotated and "angrot" in ds.attrs and ds.attrs["angrot"] != 0.0:
            logger.warning("Background map not supported in in model coordinates")
        else:
            add_background_map(ax, map_provider="nlmaps.water", alpha=0.5)

    # add other info to plot
    if add_to_plot is not None:
        for fplot in add_to_plot:
            fplot(ax=ax)

    # plot modelgrid
    if plot_grid:
        if ds is None:
            raise ValueError("Plotting modelgrid requires model Dataset!")
        modelgrid(ds, ax=ax, lw=0.25, alpha=0.5, color="k", rotated=rotated)

    # set extent
    if extent is not None:
        ax.axis(extent)

    # axes properties
    if ilay is not None:
        title += f" (layer={layer})"
    if t is not None:
        timestr = t.strftime(date_fmt) if isinstance(t, pd.Timestamp) else f"{t:.2f}"
        title += f" (t={timestr})"
    axprops = {"xlabel": xlabel, "ylabel": ylabel, "title": title}
    ax.set(**axprops)

    # colorbar
    if colorbar:
        cbar = f.colorbar(
            pc, ax=ax, extend=kwargs.pop("extend", "neither"), fraction=0.046, pad=0.04
        )
        if levels is not None:
            cbar.set_ticks(levels)
        cbar.set_label(colorbar_label)

    if animate:
        return f, ax, pc
    else:
        return ax


def animate_map(
    da,
    ds=None,
    ilay=0,
    xlabel="X",
    ylabel="Y",
    title="",
    date_fmt="%Y-%m-%d",
    cmap="viridis",
    alpha=1.0,
    vmin=None,
    vmax=None,
    norm=None,
    levels=None,
    colorbar=True,
    colorbar_label="",
    plot_grid=True,
    rotated=False,
    background=False,
    figsize=None,
    ax=None,
    add_to_plot=None,
    save=True,
    fname=None,
):
    """Animates a map visualization using a DataArray.

    Parameters
    ----------
    da : DataArray, str
        The DataArray containing the data to be animated. If passed as a string,
        and the model dataset `ds` is also provided, the DataArray will be
        obtained from the model dataset: `da = ds[da]`.
    ds : Dataset, optional
        The model Dataset containing grid information, etc.
    ilay : int, optional
        The index of the layer to be visualized.
    xlabel : str, optional
        The label for the x-axis. Default is "X".
    ylabel : str, optional
        The label for the y-axis. Default is "Y".
    title : str, optional
        The title of the plot. Default is an empty string.
    date_fmt : str, optional
        The date format string for the title. Default is "%Y-%m-%d".
    cmap : str, optional
        The colormap to be used for the visualization. Default is "viridis".
    alpha : float, optional
        transparency, default is 1.0 (not transparent)
    vmin : float, optional
        The minimum value for the colormap normalization. Default is None.
    vmax : float, optional
        The maximum value for the colormap normalization. Default is None.
    norm : Normalize, optional
        The normalization object for the colormap. Default is None.
    levels : array-like, optional
        levels for colorbar
    colorbar : bool, optional
        Whether to show a colorbar. Default is True.
    colorbar_label : str, optional
        The label for the colorbar. Default is an empty string.
    plot_grid : bool, optional
        Whether to plot the model grid. Default is True.
    rotated : bool, optional
        Whether to plot rotated model, if applicable. Default is False.
    background : bool, optional
        Whether to add a background map. Default is False.
    figsize : tuple, optional
        figure size in inches, default is None.
    ax : Axes, optional
        The matplotlib Axes object to be used for the plot.
        If None, a new figure and Axes will be created.
    add_to_plot : list, optional
        A list of functions that accept `ax` as an argument that add
        additional elements to the plot. Default is None.
    save : bool, optional
        Whether to save the animation as an mp4 file. Default is True.
    fname : str, optional
        The filename to save the animation. Required if save is True.

    Raises
    ------
    ValueError :
        If the DataArray does not have a time dimension.
    ValueError :
        If plotting modelgrid is requested but no model Dataset is provided.

    Returns
    -------
    f : Figure
        matplotlib figure handle
    anim : FuncAnimation
        The matplotlib FuncAnimation object representing the animation.
    """
    # if da is a string and ds is provided select data array from model dataset
    if isinstance(da, str) and ds is not None:
        da = ds[da].isel(layer=ilay)
    else:
        if "layer" in da.dims:
            da = da.isel(layer=ilay)

    # check da
    if "time" not in da.dims:
        raise ValueError("DataArray needs to have time dimension!")

    # plot base image
    f, ax, pc = map_array(
        da=da,
        ds=ds,
        ilay=ilay,
        iper=0,
        ax=ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        date_fmt=date_fmt,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        levels=levels,
        cmap=cmap,
        alpha=alpha,
        colorbar=colorbar,
        colorbar_label=colorbar_label,
        plot_grid=plot_grid,
        rotated=rotated,
        add_to_plot=add_to_plot,
        background=background,
        figsize=figsize,
        animate=True,
    )
    # remove timestamp from title
    axtitle = ax.get_title()
    ax.set_title(axtitle.replace("(t=", "(tstart="))

    # add updating title
    if da.time.dtype.kind == "M":
        t = pd.Timestamp(da.time.values[0])
    else:
        t = da.time.values[0]
    title = title_inside(
        f"t = {t.strftime(date_fmt)}",
        ax,
        x=0.025,
        bbox={"facecolor": "w"},
        horizontalalignment="left",
    )

    # write update func
    def update(iper, pc, title):
        # select timestep
        da_i = da.isel(time=iper)

        # update pcolormesh
        pc.set_array(da_i.values.ravel())

        # update title
        if da.time.dtype.kind == "M":
            t = pd.Timestamp(da.time.values[iper])
        else:
            t = da.time.values[iper]
        title.set_text(f"Layer {ilay}, t = {t.strftime(date_fmt)}")

        return pc, title

    # create animation
    anim = FuncAnimation(
        f,
        partial(update, pc=pc, title=title),
        frames=da["time"].shape[0],
        blit=False,
        interval=100,
    )

    # save animation as mp4
    if save:
        if fname is None:
            raise ValueError("please specify a fname or use save=False")
        writer = FFMpegWriter(
            fps=10,
            bitrate=-1,
            extra_args=["-pix_fmt", "yuv420p"],
            codec="libx264",
        )
        anim.save(fname, writer=writer)

    return f, anim


def get_ahn_colormap(name="ahn", N=256):
    """
    Create a custom AHN colormap for elevation or similar data visualization.

    This colormap is designed to represent elevation or topographic data,
    transitioning from dark blue (lowest values) through greens and yellows
    to dark red (highest values). The color values are copied from
    https://viewer.ahn.nl/AHN5/DTM/1/6.5465/52.26738/3

    Parameters
    ----------
    name : str, default "ahn"
        Name of the colormap.
    N : int, default 256
        Number of discrete color levels in the colormap.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        A custom colormap interpolated over the defined AHN color scheme.

    Notes
    -----
    The color progression is as follows:
    dark blue → medium blue → light blue → dark green → light green →
    yellow → orange → light red → dark red
    """
    colors = np.array(
        [
            [0, 98, 177],  # dark blue
            [0, 156, 224],  # medium blue
            [115, 216, 255],  # light blue
            [128, 137, 0],  # dark green
            [164, 221, 0],  # light green: center
            [252, 220, 0],  # yellow
            [251, 158, 0],  # orange
            [211, 49, 21],  # light red
            [159, 5, 0],  # dark red
        ]
    )
    cmap = LinearSegmentedColormap.from_list(name, colors / 255, N=N)
    return cmap
