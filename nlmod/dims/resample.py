import logging
import numbers

import numpy as np
import rasterio
import xarray as xr
from flopy.discretization.vertexgrid import VertexGrid
from scipy.interpolate import griddata
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

import nlmod

from ..util import get_da_from_da_ds
from .shared import (
    get_area,
    get_grid_type,
    is_aligned_quadtree,
    is_structured,
    is_unstructured,
    is_vertex,
)

logger = logging.getLogger(__name__)


def get_xy_mid_structured(extent, delr, delc, descending_y=True, tiny=1e-10):
    """Calculates the x and y coordinates of the cell centers of a structured grid.

    Parameters
    ----------
    extent : list, tuple or np.array
        extent (xmin, xmax, ymin, ymax)
    delr : int, float, list, tuple or array, optional
        The gridsize along columns (dx). The default is 100. meter.
    delc : None, int, float, list, tuple or array, optional
        The gridsize along rows (dy). Set to delr when None. If None delc=delr
    descending_y : bool, optional
        if True the resulting ymid array is in descending order. This is the
        default for MODFLOW models. default is True.
    tiny : float, optional
        A small value (for floating point reasons) to check if the extent is valid.
        The default is 1e-10.

    Returns
    -------
    x : np.array
        x-coordinates of the cell centers shape (ncol)
    y : np.array
        y-coordinates of the cell centers shape (nrow)
    """
    if isinstance(delr, (numbers.Number)):
        if not isinstance(delc, (numbers.Number)):
            raise TypeError("if delr is a number delc should be a number as well")

        # check if extent is valid
        if (extent[1] - extent[0]) % delr > tiny:
            raise ValueError(
                "invalid extent, the extent should contain an integer"
                " number of cells in the x-direction"
            )
        if (extent[3] - extent[2]) % delc > tiny:
            raise ValueError(
                "invalid extent, the extent should contain an integer"
                " number of cells in the y-direction"
            )

        # get cell mids
        x_mid_start = extent[0] + 0.5 * delr
        x_mid_end = extent[1] - 0.5 * delr
        y_mid_start = extent[2] + 0.5 * delc
        y_mid_end = extent[3] - 0.5 * delc

        ncol = int((extent[1] - extent[0]) / delr)
        nrow = int((extent[3] - extent[2]) / delc)

        x = np.linspace(x_mid_start, x_mid_end, ncol)
        if descending_y:
            y = np.linspace(y_mid_end, y_mid_start, nrow)
        else:
            y = np.linspace(y_mid_start, y_mid_end, nrow)
        return x, y

    elif isinstance(delr, np.ndarray) and isinstance(delc, np.ndarray):
        delr = np.asarray(delr)
        delc = np.asarray(delc)
        if (delr.ndim != 1) or (delc.ndim != 1):
            raise ValueError("expected 1d array")

        x = []
        for i, dx in enumerate(delr):
            x.append(extent[0] + dx / 2 + sum(delr[:i]))

        # you always want descending y in this case, so not using
        # the keyword argument
        y = []
        for i, dy in enumerate(delc):
            y.append(extent[3] - dy / 2 - sum(delc[:i]))

        return x, y

    else:
        raise TypeError("unexpected type for delr and/or delc")


def ds_to_structured_grid(
    ds_in,
    extent,
    delr,
    delc=None,
    xorigin=0.0,
    yorigin=0.0,
    angrot=0.0,
    method="nearest",
):
    """Resample a dataset from a structured grid to a different structured grid.

    Parameters
    ----------
    ds_in : xarray.Dataset
        dataset with dimensions (layer, y, x). y and x are from the original
        grid
    extent : list, tuple or np.array of length 4
        extent (xmin, xmax, ymin, ymax) of the desired grid.
    delr : int or float
        cell size along rows of the desired grid (dx).
    delc : int or float
        cell size along columns of the desired grid (dy).
    xorigin : int or float, optional
        lower left x coordinate of the model grid. When angrot == 0, xorigin is added to
        the first two values of extent. Otherwise it is the x-coordinate of the point
        the grid is rotated around, and xorigin is added to the Dataset-attributes.
        The default is 0.0.
    yorigin : int or float, optional
        lower left y coordinate of the model grid. When angrot == 0, yorigin is added to
        the last two values of extent. Otherwise it is the y-coordinate of the point
        the grid is rotated around, and yorigin is added to the Dataset-attributes.
        The default is 0.0.
    angrot : int or float, optinal
        the rotation of the grid in counter clockwise degrees. When angrot != 0 the grid
        is rotated, and all coordinates of the model are in model coordinates. See
        https://nlmod.readthedocs.io/en/stable/examples/11_grid_rotation.html for more
        infomation. The default is 0.0.
    method : str or dict, optional
        Method accepted by structured_da_to_ds, or a mapping from variable names
        to methods. The default for unspecified variables is "nearest".

    Returns
    -------
    ds_out : xarray.Dataset
        dataset with dimensions (layer, y, x). y and x are from the new
        grid.
    """
    assert isinstance(ds_in, xr.core.dataset.Dataset)
    assert is_structured(ds_in)
    if delc is None:
        delc = delr

    attrs = ds_in.attrs.copy()
    attrs.pop("gridtype", None)
    _set_angrot_attributes(extent, xorigin, yorigin, angrot, attrs)

    x, y = get_xy_mid_structured(attrs["extent"], delr, delc)

    if isinstance(delr, numbers.Number) and isinstance(delc, numbers.Number):
        delr = np.full_like(x, delr)
        delc = np.full_like(y, delc)

    methods = method.values() if isinstance(method, dict) else [method]
    averaging = ("average", "harmonic", rasterio.enums.Resampling.average)
    if any(m in averaging for m in methods) and (np.ptp(delr) or np.ptp(delc)):
        raise ValueError("Raster averaging requires uniform target cell sizes")

    if method in ["nearest", "linear"] and angrot == 0.0:
        ds_out = ds_in.interp(
            x=x, y=y, method=method, kwargs={"fill_value": "extrapolate"}
        )
        # Interpolating a 2D boolean mask can drop the index of the untouched
        # layer coordinate, breaking subsequent selection by layer name.
        if "layer" in ds_in.indexes and "layer" not in ds_out.indexes:
            ds_out.coords["layer"] = ds_in["layer"].variable
        ds_out.attrs = attrs
        return ds_out

    ds_out = xr.Dataset(coords={"y": y, "x": x, "layer": ds_in.layer.data}, attrs=attrs)
    for var in ds_in.data_vars:
        ds_out[var] = structured_da_to_ds(ds_in[var], ds_out, method=method)
    return ds_out


def _set_angrot_attributes(extent, xorigin, yorigin, angrot, attrs):
    """Internal method to set the properties of the grid in an attribute dictionary.

    Parameters
    ----------
    extent : list, tuple or np.array of length 4
        extent (xmin, xmax, ymin, ymax) of the desired grid.
    xorigin : int or float, optional
        lower left x coordinate of the model grid. When angrot == 0, xorigin is added to
        the first two values of extent. Otherwise it is the x-coordinate of the point
        the grid is rotated around, and xorigin is added to the Dataset-attributes.
        The default is 0.0.
    yorigin : int or float, optional
        lower left y coordinate of the model grid. When angrot == 0, yorigin is added to
        the last two values of extent. Otherwise it is the y-coordinate of the point
        the grid is rotated around, and yorigin is added to the Dataset-attributes.
        The default is 0.0.
    angrot : int or float, optinal
        the rotation of the grid in counter clockwise degrees. When angrot != 0 the grid
        is rotated, and all coordinates of the model are in model coordinates. See
        https://nlmod.readthedocs.io/en/stable/examples/11_grid_rotation.html for more
        infomation. The default is 0.0.
    attrs : dict
        Attributes of a model dataset.

    Returns
    -------
    None.
    """
    # make sure extent is a list and the original extent is not changed
    extent = list(extent)
    if angrot == 0.0:
        if xorigin != 0.0:
            extent[0] = extent[0] + xorigin
            extent[1] = extent[1] + xorigin
        if yorigin != 0.0:
            extent[2] = extent[2] + yorigin
            extent[3] = extent[3] + yorigin
        attrs["extent"] = extent
    else:
        if xorigin == 0.0:
            xorigin = extent[0]
            extent[0] = 0.0
            extent[1] = extent[1] - xorigin
        elif extent[0] != 0.0:
            raise (ValueError("Either extent[0] or xorigin needs to be 0.0"))
        if yorigin == 0.0:
            yorigin = extent[2]
            extent[2] = 0.0
            extent[3] = extent[3] - yorigin
        elif extent[2] != 0.0:
            raise (ValueError("Either extent[2] or yorigin needs to be 0.0"))
        attrs["extent"] = extent
        attrs["xorigin"] = xorigin
        attrs["yorigin"] = yorigin
        attrs["angrot"] = angrot


def fillnan_da_structured_grid(xar_in, method="nearest"):
    """Fill not-a-number values in a structured grid, DataArray.

    The nans are replaced with the interpolated values using distance_transform_edt when
    all cells have the same shape and method is nearest, otherwise the values are
    interpolated using griddata.

    Note that extrapolation is only applied if method is "nearest".

    Parameters
    ----------
    xar_in : xarray DataArray
        DataArray with nan values. DataArray should at least have dimensions x
        and y.
    method : str, optional
        method used in scipy.interpolate.griddata to resample, default is
        nearest.

    Returns
    -------
    xar_out : xarray DataArray
        DataArray without nan values. DataArray has 2 dimensions
        (y and x)
    """
    # check dimensions
    if xar_in.dims != ("y", "x"):
        raise ValueError(
            "expected dataarray with dimensions ('y' and 'x'), got dimensions -> "
            f"{xar_in.dims}"
        )

    # Create a deep copy to avoid modifying the original data
    # Using manual DataArray construction because copy(deep=True) still shares memory
    # in some xarray contexts when data is loaded from netCDF files
    xar_out = xr.DataArray(
        xar_in.values.copy(),
        coords=xar_in.coords,
        dims=xar_in.dims,
        attrs=xar_in.attrs,
    )

    if method == "nearest":
        y = xar_in.coords["y"].values
        x = xar_in.coords["x"].values
        dy = np.abs(y[1:] - y[:-1])
        dx = np.abs(x[1:] - x[:-1])

        if np.allclose(dy, dy[0]) and np.allclose(dx, dx[0]):
            sampling = None if np.isclose(dy[0], dx[0]) else (dy[0], dx[0])

            idx = distance_transform_edt(
                input=xar_in.isnull(),
                sampling=sampling,
                return_distances=False,
                return_indices=True,
            )
            xar_out.values = xar_in.values[tuple(idx)]

            return xar_out

    xg, yg = np.meshgrid(xar_in.x.values, xar_in.y.values)

    is_invalid = np.isnan(xar_in)
    points_out = np.column_stack((xg[is_invalid], yg[is_invalid]))

    # Get coordinates and values of values for griddata
    if method in ("nearest", "linear"):
        # We can cheaply isolate the neighboring cells and only pass that
        # to griddata. Spline uses thicker outline of nan areas.
        is_valid = binary_dilation(is_invalid) & ~is_invalid
    else:
        is_valid = ~is_invalid

    points_in = np.column_stack((xg[is_valid], yg[is_valid]))
    values_in = xar_in.values[is_valid]

    xar_out.values[is_invalid] = griddata(
        points_in, values_in, points_out, method=method
    )
    return xar_out


def fillnan_da_vertex_grid(xar_in, ds=None, x=None, y=None, method="nearest"):
    """Fill not-a-number values in a vertex grid, DataArray.

    Note that extrapolation is only applied if method is "nearest".

    Parameters
    ----------
    xar_in : xr.DataArray
        data array with nan values. Shape is (icell2d)
    ds : xr.Dataset
        Dataset containing grid-properties
    x : np.array, optional
        x coördinates of the cell centers shape(icell2d), if not defined use x
        from ds.
    y : np.array, optional
        y coördinates of the cell centers shape(icell2d), if not defined use y
        from ds.
    method : str, optional
        method used in scipy.interpolate.griddata to resample, default is
        nearest.

    Returns
    -------
    xar_out : xr.DataArray
        data array without nan values. Shape is (icell2d)

    Notes
    -----
    If x is provided, x will be used over ds and the x coordinate part of xar_in.
    If x is not provided, ds will be used to get the x coordinates.
    If x is not provided and "x" is not in xar_in.coords, an error will be raised.
    """
    if not is_vertex(xar_in):
        raise ValueError(
            "expected dataarray with dimensions ('icell2d'), got dimensions -> "
            f"{xar_in.dims}"
        )

    # Create a deep copy to avoid modifying the original data
    # Using manual DataArray construction because copy(deep=True) still shares memory
    # in some xarray contexts when data is loaded from netCDF files
    xar_out = xr.DataArray(
        xar_in.values.copy(),
        coords=xar_in.coords,
        dims=xar_in.dims,
        attrs=xar_in.attrs,
    )

    if x is not None:
        pass
    elif x is None and ds is not None:
        x = ds["x"].values
    elif x is None and "x" in xar_in.coords:
        x = xar_in.coords["x"].values
    else:
        raise ValueError("x or ds must be provided to get x coordinates")
    if y is not None:
        pass
    elif y is None and ds is not None:
        y = ds["y"].values
    elif y is None and "y" in xar_in.coords:
        y = xar_in.coords["y"].values
    else:
        raise ValueError("y or ds must be provided to get y coordinates")

    is_invalid = np.isnan(xar_out)
    points_out = np.column_stack((x[is_invalid], y[is_invalid]))

    if method in ("nearest", "linear") and ds is not None:
        # We can cheaply isolate the neighboring cells and only pass those
        # to griddata. Similar to for structured grids:
        # is_valid = binary_dilation(is_invalid) & ~is_invalid
        vertices = nlmod.grid.get_vertices_from_ds(ds)
        cell2d = nlmod.grid.get_cell2d_from_ds(ds)
        mg = VertexGrid(vertices=vertices, cell2d=cell2d)
        _cell_connections = mg.neighbors()
        cell_connections = {k: _cell_connections[k] for k in np.where(is_invalid)[0]}
        unicons = set().union(*cell_connections.values()) - set(cell_connections.keys())

        is_valid = np.zeros_like(xar_in, dtype=bool)
        is_valid[list(unicons)] = True
    else:
        is_valid = ~is_invalid

    points_in = np.column_stack((x[is_valid], y[is_valid]))
    values_in = xar_out.values[is_valid]

    # get value for all nan value
    xar_out.values[is_invalid] = griddata(
        points_in, values_in, points_out, method=method
    )
    return xar_out


def fillnan_da(da, ds=None, method="nearest"):
    """Fill not-a-number values in a DataArray.

    Note that extrapolation is only applied if method is "nearest".

    Parameters
    ----------
    da : xr.DataArray
        data array with nan values.
    ds : xr.Dataset, optional
        Dataset containing grid-properties. Needed when a Vertex grid is used.
    method : str, optional
        method used in scipy.interpolate.griddata to resample. The default is nearest.

    Returns
    -------
    xar_out : xr.DataArray
        data array without nan values.

    Notes
    -----
    can be slow if the xar_in is a large raster
    """
    if is_structured(da):
        return fillnan_da_structured_grid(da, method=method)
    elif is_vertex(da):
        return fillnan_da_vertex_grid(da, ds, method=method)
    else:
        raise NotImplementedError("Unsupported grid type")


def vertex_da_to_ds(da, ds, method="nearest"):
    """Resample a vertex DataArray to a model dataset.

    Parameters
    ----------
    da : xaray.DataArray
        A vertex DataArray. When the DataArray does not have 'icell2d' as a dimension,
        the original DataArray is retured. The DataArray da can contain other dimensions
        as well (for example 'layer' or time'' ).
    ds : xarray.Dataset
        The model dataset to which the DataArray needs to be resampled, with coordinates
        x and y.
    method : str, optional
        The interpolation method, see griddata. The default is "nearest".

    Returns
    -------
    xarray.DataArray
        A DataArray, with the same gridtype as ds.
    """
    if "icell2d" not in da.dims:
        return structured_da_to_ds(da, ds, method=method)
    points = np.array((da.x.data, da.y.data)).T

    if is_vertex(ds):
        if len(da.dims) == 1:
            xi = list(zip(ds.x.values, ds.y.values, strict=True))
            z = griddata(points, da.values, xi, method=method)
            coords = {"icell2d": ds.icell2d}
            return xr.DataArray(z, dims="icell2d", coords=coords)
        else:
            raise NotImplementedError(
                "Resampling from multidimensional vertex da to vertex ds not yet "
                "supported"
            )
    if is_unstructured(ds):
        if len(da.dims) == 1:
            xi = list(zip(ds.x.values, ds.y.values, strict=True))
            z = griddata(points, da.values, xi, method=method)
            coords = {"node": ds.node}
            return xr.DataArray(z, dims="node", coords=coords)
        else:
            raise NotImplementedError(
                "Resampling from multidimensional vertex da to unstructured ds not yet "
                "supported"
            )

    xg, yg = np.meshgrid(ds.x, ds.y)
    xi = np.stack((xg, yg), axis=2)

    if len(da.dims) > 1:
        # when there are more dimensions than icell2d
        z = []
        if method == "nearest":
            # generate the tree only once, to increase speed
            tree = cKDTree(points)
            _, i = tree.query(xi)
        dims = np.array(da.dims)
        dims = dims[dims != "icell2d"]

        def dim_to_regular_dim(da, dims, z):
            for dimval in da[dims[0]]:
                dat = da.loc[{dims[0]: dimval}]
                if len(dims) > 1:
                    zl = []
                    dim_to_regular_dim(dat, dims[dims != dims[0]], zl)
                else:
                    if method == "nearest":
                        zl = dat.data[i]
                    else:
                        zl = griddata(points, dat.data, xi, method=method)
                z.append(zl)

        dim_to_regular_dim(da, dims, z)
        dims = list(dims) + ["y", "x"]
        coords = dict(da.coords)
        coords["x"] = ds.x
        coords["y"] = ds.y
        for key in list(coords):
            if "icell2d" in coords[key].dims:
                coords.pop(key)
    else:
        # just use griddata
        z = griddata(points, da.data, xi, method=method)
        dims = ["y", "x"]
        coords = {"x": ds.x, "y": ds.y}
    return xr.DataArray(z, dims=dims, coords=coords)


def structured_da_to_ds(da, ds, method="average", nodata=np.nan):
    """Resample a DataArray to the coordinates of a model dataset.

    Parameters
    ----------
    da : xarray.DataArray
        The data-array to be resampled, with dimensions x and y.
    ds : xarray.Dataset
        The model dataset.
    method : str, dict or rasterio.enums.Resampling, optional
        A mapping selects a method by DataArray name and defaults to "nearest".
        The method to resample the DataArray. Possible values are "linear",
        "nearest", "harmonic" and all the values in rasterio.enums.Resampling.
        "harmonic" computes an area-weighted harmonic mean of nonnegative values.
        Missing values are ignored and a contributing zero gives zero.
        Rasterio methods can be provided as a string ('average') or an attribute of
        rasterio.enums.Resampling (rasterio.enums.Resampling.average). When
        method is 'linear' or 'nearest' da.interp() is used. Otherwise
        da.rio.reproject_match() is used. The default is "average".
    nodata : float, optional
        The nodata value in input and output. The default is np.NaN.

    Returns
    -------
    da_out : xarray.DataArray
        The resampled DataArray
    """
    if isinstance(method, dict):
        how = method.get(da.name, "nearest")
        result = structured_da_to_ds(da, ds, method=how, nodata=nodata)
        # A temporary raster CRS must not add coordinates to other variables.
        return result.drop_vars(set(result.coords) - set(ds.coords))

    if method == "harmonic":
        values = da.where(da != nodata)
        if da.rio.nodata is not None:
            values = values.where(values != da.rio.nodata)
        if (values < 0).any():
            raise ValueError("Cannot compute a harmonic mean of negative values")
        reciprocal = (1.0 / values.where(values > 0)).rio.write_nodata(np.nan)
        mean = structured_da_to_ds(reciprocal, ds, method="average")
        result = 1.0 / mean
        if (values == 0).any():
            zeros = structured_da_to_ds(
                (values == 0).astype(float), ds, method="average"
            )
            result = result.where(~(zeros > 0), 0.0)
        result.attrs = da.attrs.copy()
        return result.fillna(nodata)

    unstructured_layered = is_unstructured(ds) and "layer" in da.dims
    if unstructured_layered and "layer" not in ds.coords:
        raise ValueError(
            "Cannot resample a DataArray with a 'layer' dimension to an "
            "unstructured dataset without a 'layer' coordinate."
        )

    has_rotation = "angrot" in ds.attrs and ds.attrs["angrot"] != 0.0
    if method in ["linear", "nearest"] and not has_rotation:
        kwargs = {}
        if is_structured(ds):
            kwargs["fill_value"] = "extrapolate"

        if unstructured_layered:
            extra_dims = [d for d in da.dims if d not in ("layer", "y", "x")]
            dims = tuple(extra_dims) + ("node",)
            coords = {d: da.coords[d] for d in extra_dims if d in da.coords}
            for cname in ("node", "x", "y", "layer"):
                if cname in ds.coords:
                    coords[cname] = ds.coords[cname]
            shape = tuple(da.sizes[d] for d in extra_dims) + (ds.sizes["node"],)
            dtype = np.result_type(da.dtype, type(nodata))
            out = np.full(shape, nodata, dtype=dtype)

            da_layers = set(da["layer"].values.tolist())
            ds_layer_vals = ds["layer"].values
            for lay in np.unique(ds_layer_vals):
                lay_key = lay.item() if hasattr(lay, "item") else lay
                if lay_key not in da_layers:
                    continue
                mask = ds_layer_vals == lay
                sub_x = xr.DataArray(ds["x"].values[mask], dims=("node",))
                sub_y = xr.DataArray(ds["y"].values[mask], dims=("node",))
                da_lay = (
                    da.sel(layer=lay)
                    .interp(x=sub_x, y=sub_y, method=method, kwargs=kwargs)
                    .transpose(*dims)
                )
                out[..., mask] = da_lay.values

            return xr.DataArray(out, dims=dims, coords=coords, attrs=da.attrs)

        da_out = da.interp(x=ds.x, y=ds.y, method=method, kwargs=kwargs)

        # some stuff is added by the interp function that should not be there
        added_coords = set(da_out.coords) - set(ds.coords)
        return da_out.drop_vars(added_coords)
    if isinstance(method, rasterio.enums.Resampling):
        resampling = method
    else:
        if hasattr(rasterio.enums.Resampling, method):
            resampling = getattr(rasterio.enums.Resampling, method)
        else:
            raise ValueError(f"Unknown resample method: {method}")
    # fill crs if it is None for da or ds
    if ds.rio.crs is None and da.rio.crs is None:
        logger.info("No crs in da and ds. Assuming ds and da are both in EPSG:28992")
        ds = ds.rio.write_crs(28992)
        da = da.rio.write_crs(28992)
    elif ds.rio.crs is None:
        logger.info(f"No crs in ds. Setting crs equal to da: {da.rio.crs}")
        ds = ds.rio.write_crs(da.rio.crs)
    elif da.rio.crs is None:
        logger.info(f"No crs in da. Setting crs equal to ds: {ds.rio.crs}")
        da = da.rio.write_crs(ds.rio.crs)
    if is_structured(ds):
        # assume an average delr and delc to calculate the affine
        if "extent" in ds.attrs:
            # xmin, xmax, ymin, ymax
            dx = (ds.attrs["extent"][1] - ds.attrs["extent"][0]) / len(ds.x)
            dy = (ds.attrs["extent"][3] - ds.attrs["extent"][2]) / len(ds.y)
        else:
            raise ValueError(
                "No extent or delr and delc in ds. Cannot determine affine."
            )
        from .grid import get_affine

        da_out = da.rio.reproject(
            dst_crs=ds.rio.crs,
            shape=(len(ds.y), len(ds.x)),
            transform=get_affine(ds, sx=dx, sy=-dy),
            resampling=resampling,
            nodata=nodata,
        )
        if "x" not in da_out.coords or "y" not in da_out.coords:
            # when grid-rotation is used, there are no x and y in coords
            da_out = da_out.assign_coords(x=ds.x, y=ds.y)
    elif is_vertex(ds) or is_unstructured(ds):
        cell_dim = "icell2d" if is_vertex(ds) else "node"
        if not is_aligned_quadtree(ds):
            da_out = _resample_da_to_polygons(
                da,
                ds,
                method=resampling.name,
                nodata=nodata,
                unstructured_layered=unstructured_layered,
            )
        else:
            # Fast quadtree path: perform a reproject-match for every refinement level
            dims = list(da.dims)
            dims.remove("y")
            dims.remove("x")
            if unstructured_layered:
                dims.remove("layer")
            dims.append(cell_dim)
            da_out = get_da_from_da_ds(ds, dims=tuple(dims), data=nodata)
            from .grid import get_affine

            area_da = ds["area"] if "area" in ds else get_area(ds)
            da_layers = (
                set(da["layer"].values.tolist()) if unstructured_layered else None
            )
            for area in np.unique(area_da):
                dx = dy = np.sqrt(area)
                x, y = get_xy_mid_structured(ds.extent, dx, dy)
                mask = area_da == area

                if unstructured_layered:
                    mask_vals = mask.values
                    ds_layer_vals = ds["layer"].values
                    layers_in_area = [
                        lay
                        for lay in np.unique(ds_layer_vals[mask_vals])
                        if (lay.item() if hasattr(lay, "item") else lay) in da_layers
                    ]
                    if not layers_in_area:
                        continue
                    da_in = da.sel(layer=layers_in_area)
                else:
                    da_in = da

                da_temp = da_in.rio.reproject(
                    dst_crs=ds.rio.crs,
                    shape=(len(y), len(x)),
                    transform=get_affine(ds, sx=dx, sy=-dy),
                    resampling=resampling,
                    nodata=nodata,
                )
                if "x" not in da_temp.coords or "y" not in da_temp.coords:
                    # when grid-rotation is used, there are no x and y in coords
                    da_temp = da_temp.assign_coords(x=x, y=y)

                if unstructured_layered:
                    for lay in layers_in_area:
                        lay_mask = mask_vals & (ds_layer_vals == lay)
                        sub_x = xr.DataArray(ds["x"].values[lay_mask], dims=("node",))
                        sub_y = xr.DataArray(ds["y"].values[lay_mask], dims=("node",))
                        da_out.loc[{"node": lay_mask}] = (
                            da_temp.sel(layer=lay).sel(y=sub_y, x=sub_x).values
                        )
                else:
                    da_out.loc[{cell_dim: mask}] = da_temp.sel(
                        y=ds["y"][mask], x=ds["x"][mask]
                    )
    else:
        raise (NotImplementedError(f"Gridtype {get_grid_type(ds)} not supported"))

    # some stuff is added by the reproject_match function that should not be there
    added_coords = set(da_out.coords) - set(ds.coords)
    da_out = da_out.drop_vars(added_coords)

    if "grid_mapping" in da_out.encoding:
        del da_out.encoding["grid_mapping"]

    # remove the long_name, standard_name and units attributes of x and y coordinates
    for coord in ["x", "y"]:
        if coord not in da_out.coords:
            continue
        for name in ["long_name", "standard_name", "units", "axis"]:
            if name in da_out[coord].attrs.keys():
                del da_out[coord].attrs[name]

    return da_out


_RESAMPLING_TO_EXACTEXTRACT = {
    "average": "mean",
    "min": "min",
    "max": "max",
    "med": "median",
    "mode": "majority",
    "sum": "sum",
    "q1": "quantile(q=0.25)",
    "q3": "quantile(q=0.75)",
}


def _zonal_stats_2d(da_2d, geoms_gdf, op, nodata=np.nan):
    """Compute area-weighted zonal statistics of a 2D (y, x) DataArray over polygons."""
    vals = da_2d.values.astype(float, copy=True)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        vals[vals == nodata] = np.nan
    rio_nodata = da_2d.rio.nodata
    if rio_nodata is not None and not (
        isinstance(rio_nodata, float) and np.isnan(rio_nodata)
    ):
        vals[vals == rio_nodata] = np.nan

    try:
        from exactextract import exact_extract
        from exactextract.raster import NumPyRasterSource

        tr = da_2d.rio.transform()
        nrow, ncol = vals.shape
        xmin = float(tr.c)
        xmax = float(tr.c + ncol * tr.a)
        y0 = float(tr.f)
        y1 = float(tr.f + nrow * tr.e)
        if y1 > y0:
            # exactextract expects north-up (top row = ymax)
            vals_use = vals[::-1, :]
            ymin, ymax = y0, y1
        else:
            vals_use = vals
            ymin, ymax = y1, y0
        src = NumPyRasterSource(
            vals_use, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, nodata=np.nan
        )
        df = exact_extract(src, geoms_gdf, op, output="pandas")
        out = df.iloc[:, 0].to_numpy(dtype=float, copy=True)
    except ImportError:
        out = _zonal_stats_2d_shapely(da_2d, vals, geoms_gdf.geometry.values, op)

    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        out = np.where(np.isnan(out), nodata, out)
    return out


def _zonal_stats_2d_shapely(da_2d, vals, geoms, op):
    """Exact pixel-overlap zonal stats fallback using Shapely 2.0 (no extra deps)."""
    import shapely

    tr = da_2d.rio.transform()
    nrow, ncol = vals.shape
    dx = float(tr.a)
    dy = float(tr.e)
    x_edges = float(tr.c) + np.arange(ncol + 1) * dx
    if dy < 0:
        y_edges_asc = float(tr.f) + np.arange(nrow, -1, -1) * dy
        vals_asc = vals[::-1, :]
    else:
        y_edges_asc = float(tr.f) + np.arange(nrow + 1) * dy
        vals_asc = vals

    out = np.full(len(geoms), np.nan, dtype=float)
    for idx, poly in enumerate(geoms):
        if poly is None or poly.is_empty:
            continue
        p_xmin, p_ymin, p_xmax, p_ymax = poly.bounds
        c0 = max(0, int(np.searchsorted(x_edges, p_xmin, side="right")) - 1)
        c1 = min(ncol, int(np.searchsorted(x_edges, p_xmax, side="left")))
        r0 = max(0, int(np.searchsorted(y_edges_asc, p_ymin, side="right")) - 1)
        r1 = min(nrow, int(np.searchsorted(y_edges_asc, p_ymax, side="left")))
        if c1 <= c0 or r1 <= r0:
            continue

        sub_vals = vals_asc[r0:r1, c0:c1]
        valid = np.isfinite(sub_vals)
        if not valid.any():
            continue

        rr, cc = np.nonzero(valid)
        boxes = shapely.box(
            x_edges[c0 + cc],
            y_edges_asc[r0 + rr],
            x_edges[c0 + cc + 1],
            y_edges_asc[r0 + rr + 1],
        )
        areas = shapely.area(shapely.intersection(boxes, poly))
        pos = areas > 0
        if not pos.any():
            continue
        w = areas[pos]
        v = sub_vals[rr[pos], cc[pos]]

        if op == "mean":
            out[idx] = np.sum(v * w) / np.sum(w)
        elif op == "min":
            out[idx] = np.min(v)
        elif op == "max":
            out[idx] = np.max(v)
        elif op == "sum":
            pixel_area = abs(dx * dy)
            out[idx] = np.sum(v * (w / pixel_area))
        elif op == "median":
            order = np.argsort(v)
            v_s, w_s = v[order], w[order]
            cdf = np.cumsum(w_s) / np.sum(w_s)
            out[idx] = v_s[np.searchsorted(cdf, 0.5)]
        elif op == "majority":
            u_vals, inv = np.unique(v, return_inverse=True)
            out[idx] = u_vals[np.argmax(np.bincount(inv, weights=w))]
        else:
            raise NotImplementedError(
                f"Zonal resampling op '{op}' requires exactextract; "
                "install with `pip install exactextract`."
            )
    return out


def _resample_da_to_polygons(da, ds, method, nodata=np.nan, unstructured_layered=False):
    """Resample a structured DataArray onto arbitrary vertex/DISU cell polygons."""
    import geopandas as gpd

    from .grid import get_affine_mod_to_world, polygons_from_ds

    cell_dim = "icell2d" if is_vertex(ds) else "node"

    # Handle nearest / bilinear on rotated non-quadtree grids via world coords
    if method in ("nearest", "bilinear"):
        interp_method = "nearest" if method == "nearest" else "linear"
        affine = get_affine_mod_to_world(ds)
        xw, yw = affine @ (ds["x"].values, ds["y"].values)
        ds_world = ds.assign_coords(x=(cell_dim, xw), y=(cell_dim, yw))
        ds_world = ds_world.assign_attrs(
            {k: v for k, v in ds.attrs.items() if k != "angrot"}
        )
        return structured_da_to_ds(da, ds_world, method=interp_method, nodata=nodata)

    if method not in _RESAMPLING_TO_EXACTEXTRACT:
        raise NotImplementedError(
            f"Resampling method '{method}' is not supported for non-quadtree grids; "
            f"supported methods are {sorted(_RESAMPLING_TO_EXACTEXTRACT)}."
        )
    op = _RESAMPLING_TO_EXACTEXTRACT[method]

    # Build cell polygons in da's CRS
    polys = polygons_from_ds(ds, rotated=True)
    geoms_gdf = gpd.GeoDataFrame(geometry=polys, crs=ds.rio.crs)
    if da.rio.crs is not None and ds.rio.crs is not None and da.rio.crs != ds.rio.crs:
        geoms_gdf = geoms_gdf.to_crs(da.rio.crs)

    extra_dims = [
        d
        for d in da.dims
        if d not in ("y", "x") and not (unstructured_layered and d == "layer")
    ]
    out_dims = tuple(extra_dims) + (cell_dim,)
    da_out = get_da_from_da_ds(ds, dims=out_dims, data=nodata)

    if unstructured_layered:
        da_layers = set(da["layer"].values.tolist())
        ds_layer_vals = ds["layer"].values
        for lay in np.unique(ds_layer_vals):
            lay_key = lay.item() if hasattr(lay, "item") else lay
            if lay_key not in da_layers:
                continue
            mask = ds_layer_vals == lay
            sub_gdf = geoms_gdf.iloc[mask]
            da_lay = da.sel(layer=lay)
            if not extra_dims:
                da_out.loc[{"node": mask}] = _zonal_stats_2d(
                    da_lay, sub_gdf, op, nodata=nodata
                )
            else:
                for idx_tuple in np.ndindex(*(da.sizes[d] for d in extra_dims)):
                    sel = dict(zip(extra_dims, idx_tuple, strict=False))
                    da_out.isel(sel).loc[{"node": mask}] = _zonal_stats_2d(
                        da_lay.isel(sel), sub_gdf, op, nodata=nodata
                    )
    elif not extra_dims:
        da_out.values[:] = _zonal_stats_2d(da, geoms_gdf, op, nodata=nodata)
    else:
        for idx_tuple in np.ndindex(*(da.sizes[d] for d in extra_dims)):
            sel = dict(zip(extra_dims, idx_tuple, strict=False))
            da_out.values[idx_tuple] = _zonal_stats_2d(
                da.isel(sel), geoms_gdf, op, nodata=nodata
            )

    return da_out


def extent_to_polygon(extent):
    """Convert an extent to a shapely Polygon."""
    logger.warning(
        "nlmod.resample.extent_to_polygon is deprecated. "
        "Use nlmod.util.extent_to_polygon instead."
    )
    from ..util import extent_to_polygon

    return extent_to_polygon(extent)


def get_extent_polygon(ds, rotated=True):
    """Get the model extent, as a shapely Polygon."""
    logger.warning(
        "nlmod.resample.get_extent_polygon is deprecated. "
        "Use nlmod.grid.get_extent_polygon instead."
    )
    from .grid import get_extent_polygon

    return get_extent_polygon(ds, rotated=rotated)


def affine_transform_gdf(gdf, affine):
    """Apply an affine transformation to a geopandas GeoDataFrame."""
    logger.warning(
        "nlmod.resample.affine_transform_gdf is deprecated. "
        "Use nlmod.grid.affine_transform_gdf instead."
    )
    from .grid import affine_transform_gdf

    return affine_transform_gdf(gdf, affine)


def get_extent(ds, rotated=True):
    """Get the model extent, corrected for angrot if necessary."""
    logger.warning(
        "nlmod.resample.get_extent is deprecated. Use nlmod.grid.get_extent instead."
    )
    from .grid import get_extent

    return get_extent(ds, rotated=rotated)


def get_affine_mod_to_world(ds):
    """Get the affine-transformation from model to real-world coordinates."""
    logger.warning(
        "nlmod.resample.get_affine_mod_to_world is deprecated. "
        "Use nlmod.grid.get_affine_mod_to_world instead."
    )
    from .grid import get_affine_mod_to_world

    return get_affine_mod_to_world(ds)


def get_affine_world_to_mod(ds):
    """Get the affine-transformation from real-world to model coordinates."""
    logger.warning(
        "nlmod.resample.get_affine_world_to_mod is deprecated. "
        "Use nlmod.grid.get_affine_world_to_mod instead."
    )
    from .grid import get_affine_world_to_mod

    return get_affine_world_to_mod(ds)


def get_affine(ds, sx=None, sy=None):
    """Get the affine-transformation, from pixel to real-world coordinates."""
    logger.warning(
        "nlmod.resample.get_affine is deprecated. Use nlmod.grid.get_affine instead."
    )
    from .grid import get_affine

    return get_affine(ds, sx=sx, sy=sy)
