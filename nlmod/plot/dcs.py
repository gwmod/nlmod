import logging

import flopy
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.strtree import STRtree

from ..dims.grid import (
    get_affine_world_to_mod,
    get_delc,
    get_delr,
    modelgrid_from_ds,
    polygons_from_ds,
)
from ..dims.layers import get_top_nodes
from ..dims.shared import is_unstructured
from .plotutil import get_map

logger = logging.getLogger(__name__)


class DatasetCrossSection:
    """Create a cross section from a dataset.

    Assumes:
    - x and y are 1d-vectors
    - x is increasing, y is decreasing
    - the layers are ordered from the top down
    """

    def __init__(
        self,
        ds,
        line,
        ax=None,
        zmin=None,
        zmax=None,
        set_extent=True,
        top="top",
        bot="botm",
        x="x",
        y="y",
        layer="layer",
        icell2d="icell2d",
    ):
        if ax is None:
            ax = plt.gca()
        self.ax = ax

        self.ds = ds
        if isinstance(line, list):
            line = LineString(line)
        self.line = line
        self.x = x
        self.y = y
        self.is_unstructured = is_unstructured(ds)
        if self.is_unstructured:
            if isinstance(layer, str) and layer in ds:
                lay_vals = ds[layer].data
                _, first_idx = np.unique(lay_vals, return_index=True)
                self.layer = lay_vals[np.sort(first_idx)]
                self._layer_var = layer
            elif not isinstance(layer, str):
                self.layer = layer
                self._layer_var = None
            else:
                self.layer = None
                self._layer_var = None
        else:
            if isinstance(layer, str):
                layer = ds[layer].data
            self.layer = layer
            self._layer_var = None
        self.icell2d = icell2d

        if "angrot" in ds.attrs and ds.attrs["angrot"] != 0.0:
            # transform the line to model coordinates
            line = affine_transform(line, get_affine_world_to_mod(ds).to_shapely())
            self.rotated = True
        else:
            self.rotated = False

        # first determine where the cross-section crosses grid-lines
        if self.is_unstructured:
            polygons = polygons_from_ds(ds, rotated=False)
            tree = STRtree(polygons)
            cand_idx = tree.query(line, predicate="intersects")
            seg_nodes = []
            seg_s = []
            for nid in cand_idx:
                inter = polygons[int(nid)].intersection(line)
                if inter.is_empty or inter.length == 0:
                    continue
                if isinstance(inter, LineString):
                    geoms = [inter]
                elif isinstance(inter, MultiLineString):
                    geoms = list(inter.geoms)
                else:
                    geoms = [
                        g
                        for g in getattr(inter, "geoms", [])
                        if isinstance(g, LineString) and g.length > 0
                    ]
                for g in geoms:
                    s0 = line.project(Point(g.coords[0]))
                    s1 = line.project(Point(g.coords[-1]))
                    if s0 > s1:
                        s0, s1 = s1, s0
                    if s1 > s0:
                        seg_nodes.append(int(nid))
                        seg_s.append((s0, s1))
            if len(seg_nodes) == 0:
                raise ValueError("The line does not intersect with the dataset")
            seg_nodes = np.asarray(seg_nodes, dtype=int)
            seg_s = np.asarray(seg_s, dtype=float)
            order = np.lexsort((seg_nodes, seg_s[:, 0]))
            self.nodes = seg_nodes[order]
            self.s = seg_s[order]
        elif self.icell2d in ds.dims:
            # determine the cells that are crossed
            modelgrid = modelgrid_from_ds(ds, rotated=False)
            gi = flopy.utils.GridIntersect(modelgrid)
            df = gi.intersect(line, geo_dataframe=True)
            s_cell = []
            for _, row in df.iterrows():
                intersection = row["geometry"]
                if intersection.length == 0:
                    continue
                if isinstance(intersection, MultiLineString):
                    for ix in intersection.geoms:
                        s_cell.append(
                            [line.project(Point(ix.coords[0])), 1, row["cellid"]]
                        )
                        s_cell.append(
                            [line.project(Point(ix.coords[-1])), 0, row["cellid"]]
                        )
                    continue
                assert isinstance(intersection, LineString)
                s_cell.append(
                    [line.project(Point(intersection.coords[0])), 1, row["cellid"]]
                )
                s_cell.append(
                    [line.project(Point(intersection.coords[-1])), 0, row["cellid"]]
                )
            s_cell = np.array(s_cell)
            ind = np.lexsort((s_cell[:, 1], s_cell[:, 0]))
            s_cell = s_cell[ind, :]
            self.icell2ds = s_cell[::2, -1].astype(int)
            self.s = s_cell[:, 0].reshape((len(self.icell2ds), 2))
        else:
            self.xedge, self.yedge = self.get_grid_edges()
            xys = self.line_intersect_grid(line)
            self.s = np.column_stack((xys[:-1, -1], xys[1:, -1]))
            # get the row and column of the centers
            sm = self.s[:, 0] + (self.s[:, 1] - self.s[:, 0]) / 2
            self.cols = []
            self.rows = []
            for s in sm:
                x, y = line.interpolate(s).coords[0]
                if self.xedge[1] - self.xedge[0] > 0:
                    self.cols.append(np.where(x >= self.xedge[:-1])[0][-1])
                else:
                    self.cols.append(np.where(x <= self.xedge[:-1])[0][-1])
                if self.yedge[1] - self.yedge[0] > 0:
                    self.rows.append(np.where(y >= self.yedge[:-1])[0][-1])
                else:
                    self.rows.append(np.where(y <= self.yedge[:-1])[0][-1])
        self.zmin = zmin
        self.zmax = zmax
        self.top, self.bot = self.get_top_and_bot(top, bot)
        if self.zmin is None:
            self.zmin = np.nanmin(self.bot)
        if self.zmax is None:
            self.zmax = np.nanmax(self.top)
        if set_extent:
            extent = [0, self.line.length, self.zmin, self.zmax]
            self.ax.axis(extent)

    def get_grid_edges(self):
        """Get the x and y values of all gridcell edges.

        Returns
        -------
        tuple
            x and y edges of the dataset.
        """
        x = self.ds[self.x].values
        dx = get_delr(self.ds)
        x = np.hstack((x - dx / 2, x[-1] + dx[-1] / 2))

        y = self.ds[self.y].values
        dy = get_delc(self.ds)
        y = np.hstack((y + dy / 2, y[-1] - dy[-1] / 2))
        return x, y

    def coordinates_in_dataset(self, xy):
        """Check if coordinates are within the dataset extent.

        Parameters
        ----------
        xy : tuple
            x, y coordinates to check.

        Returns
        -------
        bool
            True if coordinates are within the dataset extent.
        """
        return (
            xy[0] > self.xedge.min()
            and xy[1] > self.yedge.min()
            and xy[0] < self.xedge.max()
            and xy[1] < self.yedge.max()
        )

    @staticmethod
    def add_intersections(gr_line, cs_line, points):
        """Add intersection points between grid line and cross section line.

        Parameters
        ----------
        gr_line : LineString
            Grid line.
        cs_line : LineString
            Cross section line.
        points : list
            List to which intersection points will be appended.
        """
        intersection = cs_line.intersection(gr_line)
        if intersection.geom_type == "Point":
            points.append(intersection)
        elif intersection.geom_type == "MultiPoint":
            for point in intersection.geoms:
                points.append(point)

    def line_intersect_grid(self, cs_line):
        """Find intersection points between cross section line and grid.

        Parameters
        ----------
        cs_line : LineString
            Cross section line.

        Returns
        -------
        xys : np.ndarray
            Array of x, y, distance-along-line for intersection points.
        """
        points = []
        # add the starting point
        if self.coordinates_in_dataset(cs_line.coords[0]):
            points.append(Point(cs_line.coords[0]))
        # add all intersections with yedge
        for y in self.yedge:
            gr_line = LineString(zip(self.xedge[[0, -1]], [y, y], strict=False))
            self.add_intersections(gr_line, cs_line, points)
        # add all intersections with xedge
        for x in self.xedge:
            gr_line = LineString(zip([x, x], self.yedge[[0, -1]], strict=False))
            self.add_intersections(gr_line, cs_line, points)
        # add the ending point
        if self.coordinates_in_dataset(cs_line.coords[-1]):
            points.append(Point(cs_line.coords[-1]))
        # generate ax x, y, d -array
        xys = []
        for point in points:
            xys.append([point.x, point.y, cs_line.project(point)])
        xys = np.array(xys)
        if xys.size == 0:
            raise ValueError("The line does not instersect with the dataset")
        # sort the points along the line
        xys = xys[xys[:, -1].argsort()]
        return xys

    def plot_layers(
        self,
        colors=None,
        min_label_area=np.inf,
        fontsize=None,
        only_labels=False,
        ha="center",
        **kwargs,
    ):
        """Plot layers in the cross section.

        Parameters
        ----------
        colors : list, str, pd.DataFrame, pd.Series, dict, optional
            Colors for each layer. The default is None, which uses tab20 colormap.
        min_label_area : float, optional
            Minimum area for layer labels. The default is np.inf.
        fontsize : float, optional
            Font size for labels. The default is None.
        only_labels : bool, optional
            Only plot labels, not polygons. The default is False.
        ha : str, optional
            Horizontal alignment for labels. The default is "center".
        **kwargs : dict
            Additional keyword arguments passed to matplotlib PatchCollection.

        Returns
        -------
        polygons : list
            List of matplotlib Polygon objects.
        """
        if self.is_unstructured:
            if self.layer is None or self._layer_var is None:
                raise ValueError(
                    "plot_layers requires a 'layer' coordinate/variable in an "
                    "unstructured dataset"
                )
            if colors is None:
                cmap = plt.get_cmap("tab20")
                colors = [cmap(i % cmap.N) for i in range(len(self.layer))]
            if isinstance(colors, pd.DataFrame):
                colors = colors["color"]
            if isinstance(colors, (dict, pd.Series)):
                colors = [colors[str(lay).split("_")[0]] for lay in self.layer]
            if colors == "none":
                colors = ["none"] * len(self.layer)

            node_layers = self.ds[self._layer_var].data[self.nodes]
            polygons = []
            for i, lay in enumerate(self.layer):
                idx = np.where(
                    (node_layers == lay)
                    & ~np.isnan(self.top)
                    & ~np.isnan(self.bot)
                    & (self.top > self.bot)
                    & (self.bot < self.zmax)
                    & (self.top > self.zmin)
                )[0]
                if len(idx) == 0:
                    continue
                idx = idx[np.argsort(self.s[idx, 0])]
                # Drop duplicate/overlapping segments (e.g. when the line runs
                # along a shared cell edge between two cells in the same layer)
                keep = [0]
                for pos in range(1, len(idx)):
                    if self.s[idx[pos], 1] > self.s[idx[keep[-1]], 1] + 1e-6:
                        keep.append(pos)
                idx = idx[keep]
                # Split into contiguous s-intervals
                breaks = np.where(
                    ~np.isclose(self.s[idx[1:], 0], self.s[idx[:-1], 1], atol=1e-6)
                )[0]
                starts = np.concatenate(([0], breaks + 1))
                ends = np.concatenate((breaks + 1, [len(idx)]))
                for van, tot in zip(starts, ends, strict=False):
                    sub = idx[van:tot]
                    t = self.top[sub]
                    b = self.bot[sub]
                    n = len(sub)
                    x = self.s[sub].ravel()
                    x = np.concatenate((x, x[::-1]))
                    y = np.concatenate(
                        (
                            t[sorted(list(range(n)) * 2)],
                            b[sorted(list(range(n)) * 2, reverse=True)],
                        )
                    )
                    xy = list(zip(x, y, strict=False))
                    color = colors[i]
                    pol = matplotlib.patches.Polygon(xy, facecolor=color, **kwargs)
                    if not only_labels:
                        self.ax.add_patch(pol)
                        polygons.append(pol)
                    if not np.isinf(min_label_area):
                        pols = Polygon(xy)
                        if not pols.is_valid:
                            pols = pols.buffer(0)
                        pols = [pols] if isinstance(pols, Polygon) else list(pols.geoms)
                        for p in pols:
                            if p.area > min_label_area:
                                xt = p.centroid.x
                                xp = x[: int(len(x) / 2)]
                                yp1 = np.interp(xt, xp, y[: int(len(x) / 2)])
                                yp = list(reversed(y[int(len(x) / 2) :]))
                                yp2 = np.interp(xt, xp, yp)
                                yt = np.mean([yp1, yp2])
                                ht = self.ax.text(
                                    xt,
                                    yt,
                                    self.layer[i],
                                    ha=ha,
                                    va="center",
                                    fontsize=fontsize,
                                )
                                if only_labels:
                                    polygons.append(ht)
            return polygons

        if colors is None:
            cmap = plt.get_cmap("tab20")
            colors = [cmap(i) for i in range(len(self.layer))]
        if isinstance(colors, pd.DataFrame):
            colors = colors["color"]
        if isinstance(colors, (dict, pd.Series)):
            # split on _ in case layers were split and appended with a numbered suffix
            colors = [colors[layer.split("_")[0]] for layer in self.layer]

        if colors == "none":
            colors = ["none"] * len(self.layer)

        polygons = []
        for i, _ in enumerate(self.layer):
            if np.all(np.isnan(self.bot[i]) | (self.bot[i] == self.zmax)):
                continue
            if np.all(np.isnan(self.top[i]) | (self.top[i] == self.zmin)):
                continue
            z_not_nan = np.where(~np.isnan(self.top[i]) & ~np.isnan(self.bot[i]))[0]
            if z_not_nan.size == 0:
                continue
            vans = [z_not_nan[0]]
            tots = []
            for x in np.where(np.diff(z_not_nan) > 1)[0]:
                tots.append(z_not_nan[x] + 1)
                vans.append(z_not_nan[x + 1])
            tots.append(z_not_nan[-1] + 1)
            for van, tot in zip(vans, tots, strict=False):
                t = self.top[i, van:tot]
                b = self.bot[i, van:tot]
                n = tot - van

                x = self.s[van:tot].ravel()
                x = np.concatenate((x, x[::-1]))
                y = np.concatenate(
                    (
                        t[sorted(list(range(n)) * 2)],
                        b[sorted(list(range(n)) * 2, reverse=True)],
                    )
                )
                xy = list(zip(x, y, strict=False))
                # xy = np.vstack((x, y)).T
                color = colors[i]
                pol = matplotlib.patches.Polygon(xy, facecolor=color, **kwargs)
                if not only_labels:
                    self.ax.add_patch(pol)
                    polygons.append(pol)

                if not np.isinf(min_label_area):
                    pols = Polygon(xy)
                    if not pols.is_valid:
                        pols = pols.buffer(0)
                    if isinstance(pols, Polygon):
                        pols = [pols]
                    else:
                        pols = pols.geoms
                    for pol in pols:
                        if pol.area > min_label_area:
                            xt = pol.centroid.x
                            xp = x[: int(len(x) / 2)]
                            yp1 = np.interp(xt, xp, y[: int(len(x) / 2)])
                            yp = list(reversed(y[int(len(x) / 2) :]))
                            yp2 = np.interp(xt, xp, yp)
                            yt = np.mean([yp1, yp2])
                            ht = self.ax.text(
                                xt,
                                yt,
                                self.layer[i],
                                ha=ha,
                                va="center",
                                fontsize=fontsize,
                            )
                            if only_labels:
                                polygons.append(ht)
        return polygons

    def label_layers(self, min_label_area=None):
        """Plot labels for layers in the cross section.

        Parameters
        ----------
        min_label_area : float, optional
            Minimum area for layer labels. The default is None, which uses
            line.length * 1 (layers with average thickness of 1 meter).

        Returns
        -------
        polygons : list
            List of matplotlib Text objects.
        """
        if min_label_area is None:
            # plot labels of layers with an average thickness of 1 meter
            # in entire cross-section
            min_label_area = self.line.length * 1
        return self.plot_layers(min_label_area=min_label_area, only_labels=True)

    def plot_grid(
        self,
        edgecolor="k",
        facecolor="none",
        horizontal=True,
        vertical=True,
        ilayers=None,
        **kwargs,
    ):
        """Plot grid lines in the cross section.

        Parameters
        ----------
        edgecolor : str, optional
            Edge color for grid lines. The default is "k".
        facecolor : str, optional
            Face color for grid cells. The default is "none".
        horizontal : bool, optional
            Plot horizontal grid lines. The default is True.
        vertical : bool, optional
            Plot vertical grid lines. The default is True.
        ilayers : list, optional
            List of layer indices to plot. The default is None (all layers).
        **kwargs : dict
            Additional keyword arguments passed to matplotlib Line2D.

        Returns
        -------
        lines : list
            List of matplotlib Line2D objects.
        """
        if self.is_unstructured:
            valid = (
                ~np.isnan(self.top)
                & ~np.isnan(self.bot)
                & (self.top > self.bot)
                & (self.bot < self.zmax)
                & (self.top > self.zmin)
            )
            if ilayers is not None and self._layer_var is not None:
                lay_sel = [
                    self.layer[i] if isinstance(i, (int, np.integer)) else i
                    for i in ilayers
                ]
                node_layers = self.ds[self._layer_var].data[self.nodes]
                valid &= np.isin(node_layers, lay_sel)
            if horizontal and not vertical:
                lines = []
                for k in np.where(valid)[0]:
                    lines.append(
                        [(self.s[k, 0], self.top[k]), (self.s[k, 1], self.top[k])]
                    )
                    lines.append(
                        [(self.s[k, 0], self.bot[k]), (self.s[k, 1], self.bot[k])]
                    )
                line_collection = LineCollection(lines, edgecolor=edgecolor, **kwargs)
                self.ax.add_collection(line_collection)
                return line_collection
            if vertical and not horizontal:
                raise NotImplementedError("Why would you want this!?")
            patches = [
                Rectangle(
                    (self.s[k, 0], self.bot[k]),
                    self.s[k, 1] - self.s[k, 0],
                    self.top[k] - self.bot[k],
                )
                for k in np.where(valid)[0]
            ]
            patch_collection = PatchCollection(
                patches, edgecolor=edgecolor, facecolor=facecolor, **kwargs
            )
            self.ax.add_collection(patch_collection)
            return patch_collection

        lines = []
        if ilayers is None:
            ilayers = range(self.top.shape[0])
        if horizontal and not vertical:
            for i in ilayers:
                for j in range(self.bot.shape[1]):
                    if not np.isnan(self.top[i, j]):
                        lines.append(
                            [
                                (self.s[j, 0], self.top[i, j]),
                                (self.s[j, 1], self.top[i, j]),
                            ]
                        )
                        # add vertical connection when necessary
                        if (
                            j < self.top.shape[1] - 1
                            and not np.isnan(self.top[i, j + 1])
                            and self.top[i, j] != self.top[i, j + 1]
                        ):
                            lines.append(
                                [
                                    (self.s[j + 1, 0], self.top[i, j]),
                                    (self.s[j + 1, 0], self.top[i, j + 1]),
                                ]
                            )
                    if not np.isnan(self.bot[i, j]):
                        lines.append(
                            [
                                (self.s[j, 0], self.bot[i, j]),
                                (self.s[j, 1], self.bot[i, j]),
                            ]
                        )
                        # add vertical connection when necessary
                        if (
                            j < self.top.shape[1] - 1
                            and not np.isnan(self.bot[i, j + 1])
                            and self.bot[i, j] != self.bot[i, j + 1]
                        ):
                            lines.append(
                                [
                                    (self.s[j + 1, 0], self.bot[i, j]),
                                    (self.s[j + 1, 0], self.bot[i, j + 1]),
                                ]
                            )
            line_collection = LineCollection(lines, edgecolor=edgecolor, **kwargs)
            self.ax.add_collection(line_collection)
            return line_collection
        if vertical and not horizontal:
            raise NotImplementedError("Why would you want this!?")
        patches = []
        for i in range(self.top.shape[0]):
            for j in range(self.bot.shape[1]):
                if not (np.isnan(self.top[i, j]) or np.isnan(self.bot[i, j])):
                    if self.bot[i, j] == self.zmax or self.top[i, j] == self.zmin:
                        continue
                    width = self.s[j, 1] - self.s[j, 0]
                    height = self.top[i, j] - self.bot[i, j]
                    rect = Rectangle((self.s[j, 0], self.bot[i, j]), width, height)
                    patches.append(rect)
        patch_collection = PatchCollection(
            patches, edgecolor=edgecolor, facecolor=facecolor, **kwargs
        )
        self.ax.add_collection(patch_collection)
        return patch_collection

    def plot_map_cs(
        self,
        ax=None,
        figsize=5,
        background=True,
        lw=5,
        ls="--",
        label="cross section",
        **kwargs,
    ):
        """Creates a different figure with the map of the cross section.

        Parameters
        ----------
        ax : None or matplotlib.Axes, optional
            if None a new axis object is created using nlmod.plot.get_map()
        figsize : int, optional
            size of the figure, only used if ax is None, by default 5
        background : bool, optional
            add a backgroun map, only used if ax is None, by default True
        lw : int, optional
            linewidth of the cross section, by default 10
        ls : str, optional
            linestyle of the cross section, by default "--"
        label : str, optional
            label of the cross section, by default "cross section"
        **kwargs are passed to the nlmod.plot.get_map() function. Only if ax is None

        Returns
        -------
        matplotlib Axes
            axes
        """
        if ax is None:
            _, ax = get_map(
                self.ds.extent, background=background, figsize=figsize, **kwargs
            )
        gpd.GeoDataFrame(geometry=[self.line]).plot(ax=ax, ls=ls, lw=lw, label=label)
        ax.legend()

        return ax

    def iterate_active_cells(self, zcs):
        """Iterate over the cell indices of the cells in an array.

        Iterate over the cells in an array that are visible in the cross section
        and active in the model.

        Parameters
        ----------
        zcs : np.ndarray
            2d array with dimensions (layer, distance along cross section).

        Yields
        ------
        tuple
            i, j indices of the cells that are active and visible in cross section.

        """
        for i in range(zcs.shape[0]):
            for j in range(zcs.shape[1]):
                if not (
                    np.isnan(self.top[i, j])
                    or np.isnan(self.bot[i, j])
                    or np.isnan(zcs[i, j])
                    or (self.bot[i, j] >= self.zmax)
                    or (self.top[i, j] <= self.zmin)
                ):
                    yield i, j

    def _get_rect(self, i, j, hcs=None):
        """Get a rectangle patch for a cell in the cross section.

        Parameters
        ----------
        i : int
            layer index.
        j : int
            cell index along cross section.
        hcs : np.ndarray, optional
            head array with dimensions (layer, distance along cross section), by
            default None.

        Returns
        -------
        Rectangle
            rectangle patch.
        """
        width = self.s[j, 1] - self.s[j, 0]
        top = self.top[i, j]
        if hcs is not None:
            top = max(min(top, hcs[i, j]), self.bot[i, j])
        height = top - self.bot[i, j]
        xy = (self.s[j, 0], self.bot[i, j])
        rect = Rectangle(xy, width, height)
        return rect

    def array_on_cs(self, z):
        """Select cells in an array that are in the cross section.

        Parameters
        ----------
        z : np.ndarray or xr.DataArray
            array with dimensions (layer, y, x) or (layer, cellid).

        Returns
        -------
        np.ndarray
            array with dimensions (layer, distance along cross section).
        """
        if isinstance(z, xr.DataArray):
            z = z.data

        if self.is_unstructured:
            assert len(z.shape) == 1
            assert z.shape[0] == self.ds.sizes["node"]
            return z[self.nodes]

        if self.icell2d in self.ds.dims:
            assert len(z.shape) == 2
            assert z.shape[0] == len(self.layer)
            assert z.shape[1] == len(self.ds[self.icell2d])

            return z[:, self.icell2ds]
        else:
            assert len(z.shape) == 3
            assert z.shape[0] == len(self.layer)
            assert z.shape[1] == len(self.ds[self.y])
            assert z.shape[2] == len(self.ds[self.x])

            return z[:, self.rows, self.cols]

    def plot_array(self, z, head=None, **kwargs):
        """Plot an array on the cross section.

        Parameters
        ----------
        z : np.ndarray or xr.DataArray
            Array to plot with dimensions (layer, y, x) or (layer, cellid).
        head : np.ndarray or xr.DataArray, optional
            Head array for clipping. The default is None.
        **kwargs : dict
            Additional keyword arguments passed to matplotlib pcolormesh.

        Returns
        -------
        QuadMesh
            matplotlib QuadMesh object.
        """
        zcs = self.array_on_cs(z)

        if head is not None:
            assert head.shape == z.shape
            hcs = self.array_on_cs(head)
        else:
            hcs = None

        if self.is_unstructured:
            patches = []
            array = []
            for k in range(len(self.nodes)):
                if (
                    np.isnan(self.top[k])
                    or np.isnan(self.bot[k])
                    or np.isnan(zcs[k])
                    or (self.bot[k] >= self.zmax)
                    or (self.top[k] <= self.zmin)
                ):
                    continue
                t = self.top[k]
                if hcs is not None:
                    t = max(min(t, hcs[k]), self.bot[k])
                height = t - self.bot[k]
                if height <= 0:
                    continue
                patches.append(
                    Rectangle(
                        (self.s[k, 0], self.bot[k]),
                        self.s[k, 1] - self.s[k, 0],
                        height,
                    )
                )
                array.append(zcs[k])
            patch_collection = PatchCollection(patches, **kwargs)
            patch_collection.set_array(np.array(array))
            self.ax.add_collection(patch_collection)
            return patch_collection

        patches = [
            self._get_rect(i, j, hcs=hcs) for i, j in self.iterate_active_cells(zcs)
        ]
        array = [zcs[i, j] for i, j in self.iterate_active_cells(zcs)]

        patch_collection = PatchCollection(patches, **kwargs)
        patch_collection.set_array(np.array(array))
        self.ax.add_collection(patch_collection)
        return patch_collection

    def hatch_layers(self, layers, color="k", hatch="/", **kwargs):
        """Add hatch patterns to specified layers.

        Parameters
        ----------
        layers : list
            List of layer names to hatch.
        color : str, optional
            Hatch color. The default is "k".
        hatch : str, optional
            Hatch pattern. The default is "/".
        **kwargs : dict
            Additional keyword arguments passed to matplotlib Polygon.

        Returns
        -------
        polygons : list
            List of matplotlib Polygon objects.
        """
        polygons = []
        fc = kwargs.pop("facecolor", "none")
        ec = kwargs.pop("edgecolor", "none")
        for i, lay in enumerate(self.ds.layer.values):
            if lay in layers:
                if np.all(np.isnan(self.bot[i]) | (self.bot[i] == self.zmax)):
                    continue
                if np.all(np.isnan(self.top[i]) | (self.top[i] == self.zmin)):
                    continue
                z_not_nan = np.where(~np.isnan(self.top[i]) & ~np.isnan(self.bot[i]))[0]
                if z_not_nan.size == 0:
                    continue
                vans = [z_not_nan[0]]
                tots = []
                for x in np.where(np.diff(z_not_nan) > 1)[0]:
                    tots.append(z_not_nan[x] + 1)
                    vans.append(z_not_nan[x + 1])
                tots.append(z_not_nan[-1] + 1)
                for van, tot in zip(vans, tots, strict=False):
                    t = self.top[i, van:tot]
                    b = self.bot[i, van:tot]
                    n = tot - van

                    x = self.s[van:tot].ravel()
                    x = np.concatenate((x, x[::-1]))
                    y = np.concatenate(
                        (
                            t[sorted(list(range(n)) * 2)],
                            b[sorted(list(range(n)) * 2, reverse=True)],
                        )
                    )
                    xy = list(zip(x, y, strict=False))
                    pol = matplotlib.patches.Polygon(
                        xy, facecolor=fc, edgecolor=ec, hatch=hatch, **kwargs
                    )
                    pol._hatch_color = matplotlib.colors.to_rgba(color)
                    self.ax.add_patch(pol)
                    polygons.append(pol)
        return polygons

    def plot_surface(self, z, **kwargs):
        """Plot a surface on the cross section.

        Parameters
        ----------
        z : np.ndarray or xr.DataArray
            Surface elevation array.
        **kwargs : dict
            Additional keyword arguments passed to matplotlib plot.

        Returns
        -------
        Line2D
            matplotlib Line2D object.
        """
        if isinstance(z, xr.DataArray):
            z = z.data
        # check if z has the same dimensions as ds
        if self.is_unstructured:
            assert len(z.shape) == 1
            assert z.shape[0] == self.ds.sizes["node"]
            top_nodes = set(get_top_nodes(self.ds).tolist())
            idx = np.array([k for k, n in enumerate(self.nodes) if n in top_nodes])
            idx = idx[np.argsort(self.s[idx, 0])]
            zcs = z[self.nodes[idx]]
            x = self.s[idx].ravel()
            y = zcs[sorted(list(range(len(zcs))) * 2)]
            return self.ax.plot(x, y, **kwargs)
        if self.icell2d in self.ds.dims:
            assert len(z.shape) == 1
            assert z.shape[0] == len(self.ds[self.icell2d])

            zcs = z[self.icell2ds]
        else:
            assert len(z.shape) == 2
            assert z.shape[0] == len(self.ds[self.y])
            assert z.shape[1] == len(self.ds[self.x])

            zcs = z[self.rows, self.cols]
        x = self.s.ravel()
        y = zcs[sorted(list(range(len(zcs))) * 2)]
        return self.ax.plot(x, y, **kwargs)

    def plot_wells(
        self,
        df,
        filtercolor_face="tab20",
        filter_width="1%",
        col_screen_top="screen_top",
        col_screen_bottom="screen_bottom",
        linewidth=1,
        tubecolor="k",
        filtercolor_edge="k",
        legend=False,
        legend_kwds=None,
        max_dist=None,
        sort_by_dist=True,
        filter_patch_kwargs=None,
        filter_rect_kwargs=None,
        tubeline_kwargs=None,
    ):
        """Plot filter screens in cross section from a DataFrame.

        Parameters
        ----------
        df : DataFrame, Geodataframe or ObsCollection
            Should contain the columns 'screen_top' and 'screen_bottom'.
            The index is used for the legend
            Optional columns:
            - 'x' and 'y': coordinates, required if df is DataFrame or ObsCollection for
              a GeoDataFrame the geometries should be Points.
            - 'ground_level': is used as the tube top if available, otherwise the tube
              top is the top of the cross section.
            - 'filtercolor_face': facecolor of the filter
            - 'filtercolor_edge': edgecolor of the filter
            - 'tubecolor': color of the tube
        filtercolor_face : str or None, optional
            used if df has no column 'filtercolor_face', can be a colormap, color or
            None, by default 'tab20'
        filter_width : str, float or int, optional
            width of the filter plot. Can be a percentage '2%' of the graph width or
            the actual width (dx), by default '1%'
        col_screen_top : str, optional
            name of the column in df with the screen top, by default 'screen_top'
        col_screen_bottom : str, optional
            name of the column in df with the screen bottom, by default 'screen_bottom'
        linewidth : int, optional
            linewidth used for the filter_edge and tubeline, by default 1
        tubecolor : str, optional
            used if df has no column 'tubecolor', can be a colormap, color or
            None, by default 'k'
        filtercolor_edge : str, optional
            used if df has no column 'filtercolor_edge', can be a colormap, color or
            None, by default 'k'
        legend : bool, optional
            if True a legend with the names (index of the df) is plotted, by default
            False.
        legend_kwds : dict, optional
            keyword arguments passed to ax.legend(), by default None
        max_dist : float, optional
            maximum distance of the well from the cross section line to be plotted,
            by default None
        sort_by_dist : bool, optional
            if True the values are sorted by distance along the cross section line.
        filter_patch_kwargs : None, optional
            additional keyword arguments passed to the PatchCollection of the
            filters. These keyword arguments are typically for how the rectangles
            appear in the plot.
        filter_rect_kwargs : None, optional
            additional keyword arguments passed to the Rectangle shape of the
            filters. These keyword arguments are typically for how the rectangles
            appear in the legend.
        tubeline_kwargs : None, optional
            additional keyword arguments passed to the tube line plot.
        **kwargs


        Returns
        -------
        matplotlib.collections.PatchCollection

        """
        # check screen top and bot
        if (df[col_screen_top] < df[col_screen_bottom]).any():
            logger.warning("screen top is lower than screen bottom")

        # convert x,y to geometries
        if not isinstance(df, gpd.GeoDataFrame):
            if hasattr(self.ds, "extent"):
                if (df["x"] < self.ds.extent[0]).any() or (
                    df["x"] > self.ds.extent[1]
                ).any():
                    logger.warning("well x-coordinate outside of cross section extent")
                if (df["y"] < self.ds.extent[2]).any() or (
                    df["y"] > self.ds.extent[3]
                ).any():
                    logger.warning("well y-coordinate outside of cross section extent")
            df = gpd.GeoDataFrame(
                df.copy(deep=True), geometry=gpd.points_from_xy(df["x"], df["y"])
            )
        else:
            df = df.copy(deep=True)

        # convert filter_width to numeric
        if isinstance(filter_width, str) and filter_width.endswith("%"):
            filter_width = float(filter_width[:-1]) * self.s[-1][-1] / 100
        else:
            filter_width = float(filter_width)

        # use the keyword arguments 'tubecolor', 'filtercolor_edge' & 'filtercolor_face'
        # unless the dataframe has a column with the same name
        colordic = {
            "tubecolor": tubecolor,
            "filtercolor_edge": filtercolor_edge,
            "filtercolor_face": filtercolor_face,
        }
        for parname, color in colordic.items():
            if parname not in df.columns:
                if color is None:
                    df[parname] = "None"
                elif color in plt.colormaps():
                    cmap = plt.get_cmap(color)
                    df[parname] = [
                        cmap(i)
                        for i in np.linspace(
                            0, int((len(df) - 1) * cmap.N / len(df)), len(df), dtype=int
                        )
                    ]
                else:
                    df[parname] = color

        # parse filter and tube kwargs
        if filter_patch_kwargs is None:
            filter_patch_kwargs = {}
        if filter_rect_kwargs is None:
            filter_rect_kwargs = {}
        if tubeline_kwargs is None:
            tubeline_kwargs = {}

        # get distance of point along xsec line
        df["s"] = [self.line.project(geom) for geom in df.geometry.values]

        # filter on max_dist
        if max_dist is not None:
            check_dist = df.geometry.distance(self.line) <= max_dist
            if check_dist.any():
                logger.info(
                    f"plotting {check_dist.sum()} of {len(df)} wells within "
                    f"{max_dist}m of cross section line"
                )
            df = df[check_dist]

        # sort on distance along line
        if sort_by_dist:
            df = df.sort_values("s")

        rectangles = []
        legend_handles = {}
        for name, row in df.iterrows():
            # plot tube top to start filter
            if "ground_level" in row:
                mv = row["ground_level"]
            else:
                mv = self.top[0, np.where(row["s"] < self.s[:, 1])[0][0]]

            self.ax.plot(
                [row["s"]] * 2,
                [mv, row[col_screen_top]],
                linewidth=linewidth,
                color=row["tubecolor"],
                label="",
                solid_capstyle="butt",
                **tubeline_kwargs,
            )

            # plot filter (as rectangle)
            height = row[col_screen_top] - row[col_screen_bottom]
            left = row["s"] - filter_width / 2
            bottom_left_y = row[col_screen_bottom]

            # Create the rectangle
            rect = Rectangle(
                (left, bottom_left_y),
                filter_width,
                height,
                facecolor=row["filtercolor_face"],
                edgecolor=row["filtercolor_edge"],
                label=name,
                **filter_rect_kwargs,
            )
            rectangles.append(rect)
            legend_handles[name] = rect

        # Add rectangles to plot
        patch_collection = PatchCollection(
            rectangles,
            facecolors=df["filtercolor_face"],
            edgecolors=df["filtercolor_edge"],
            **filter_patch_kwargs,
        )
        self.ax.add_collection(patch_collection)

        # add legend
        if legend:
            if legend_kwds is None:
                legend_kwds = {}
            self.ax.legend(handles=list(legend_handles.values()), **legend_kwds)

        return patch_collection

    def get_top_and_bot(self, top, bot):
        """Get top and bottom arrays for the cross section.

        Parameters
        ----------
        top : str or np.ndarray
            Top elevation data variable name or array.
        bot : str or np.ndarray
            Bottom elevation data variable name or array.

        Returns
        -------
        tuple
            (top, bot) arrays for the cross section.
        """
        # then determine the top and botm of each cell
        if isinstance(top, str):
            top = self.ds[top].data
        if isinstance(bot, str):
            bot = self.ds[bot].data
        if self.is_unstructured:
            top = top[self.nodes].copy()
            bot = bot[self.nodes].copy()
        else:
            if len(top.shape) == len(bot.shape) - 1:
                # the top is defines as the top of the model (like modflow)
                top = np.vstack([top[np.newaxis], bot[:-1]])
            if self.icell2d in self.ds.dims:
                top = top[:, self.icell2ds].copy()
                bot = bot[:, self.icell2ds].copy()
            else:
                top = top[:, self.rows, self.cols].copy()
                bot = bot[:, self.rows, self.cols].copy()
        if self.zmin is not None:
            top[top < self.zmin] = self.zmin
            bot[bot < self.zmin] = self.zmin
        if self.zmax is not None:
            top[top > self.zmax] = self.zmax
            bot[bot > self.zmax] = self.zmax
        return top, bot

    def animate(
        self,
        da,
        cmap="Spectral_r",
        norm=None,
        head=None,
        plot_title="",
        date_fmt="%Y-%m-%d",
        cbar_label=None,
        fname=None,
    ):
        """Animate a cross section.

        Parameters
        ----------
        da : DataArray
            should have dimensions structured: time, y, x or vertex: time, icell2d
        cmap : str, optional
            passed to plot_array function, by default "Spectral_r"
        norm : , optional
            norm for the colorbar of the datarray, by default None
        head : DataArray, optional
            If not given the top cell is completely filled, by default None
        plot_title : str or None, optional
            if not None a title is added which is updated with every timestep (using
            date_fmt for the date format), by default ""
        date_fmt : str, optional
            date format for plot title, by default "%Y-%m-%d"
        cbar_label : str, optional
            label for the colorbar, by default None
        fname : str or Path, optional
            filename if not None this is where the aniation is saved as mp4, by
            default None

        Returns
        -------
        matplotlib.animation.FuncAnimation
            animation object
        """
        f = self.ax.get_figure()

        if norm is None:
            vmin = np.nanmin(da)
            vmax = np.nanmax(da)
            norm = matplotlib.colors.Normalize(vmin, vmax)

        # plot first timeframe
        iper = 0
        if head is not None:
            plot_head = head
            self.pc = self.plot_array(
                da[iper].squeeze(),
                cmap=cmap,
                norm=norm,
                head=head.values[iper].squeeze(),
            )
        else:
            self.pc = self.plot_array(da[iper].squeeze(), cmap=cmap, norm=norm)
            plot_head = None

        cbar = f.colorbar(self.pc, ax=self.ax, shrink=1.0)

        if cbar_label is not None:
            cbar.set_label(cbar_label)
        elif "units" in da.attrs:
            cbar.set_label(da.units)

        if da.time.dtype.kind == "M":
            t = pd.Timestamp(da.time.values[iper]).strftime(date_fmt)
        elif da.time.dtype.kind == "O":
            t = da.time.values[iper].strftime(date_fmt)
        else:
            t = f"{da.time.values[iper]} {da.time.time_units}"

        if plot_title is None:
            self.title = None
        else:
            self.title = self.ax.set_title(f"{plot_title}, t = {t}")

        # update func
        def update(iper):
            zcs = self.array_on_cs(da[iper].squeeze())
            if plot_head is not None:
                # create new patches
                hcs = self.array_on_cs(plot_head[iper].squeeze())
                patches = [
                    self._get_rect(i, j, hcs=hcs)
                    for i, j in self.iterate_active_cells(zcs)
                ]
                array = [zcs[i, j] for i, j in self.iterate_active_cells(zcs)]
                self.pc.remove()  # remove previous patches
                self.pc = PatchCollection(patches, cmap=cmap, norm=norm)
                self.pc.set_array(np.array(array))
                self.ax.add_collection(self.pc)
            else:
                # only set new values of existing patches
                array = [zcs[i, j] for i, j in self.iterate_active_cells(zcs)]
                self.pc.set_array(np.array(array))

            # update title
            if da.time.dtype.kind == "M":
                t = pd.Timestamp(da.time.values[iper]).strftime(date_fmt)
            elif da.time.dtype.kind == "O":
                t = da.time.values[iper].strftime(date_fmt)
            else:
                t = f"{da.time.values[iper]} {da.time.time_units}"

            if self.title is not None:
                self.title.set_text(f"{plot_title}, t = {t}")

        # create animation
        anim = FuncAnimation(
            f,
            update,
            frames=da["time"].shape[0],
            blit=False,
            interval=100,
        )

        # save animation
        if fname is None:
            return anim
        else:
            # save animation as mp4
            writer = FFMpegWriter(
                fps=10,
                bitrate=-1,
                extra_args=["-pix_fmt", "yuv420p"],
                codec="libx264",
            )
            anim.save(fname, writer=writer)
            return anim
