"""Post-processing utilities for Waterwijzer Natuur (WWN).

This module provides Python utilities to prepare ``nlmod`` groundwater model
outputs for Waterwijzer Natuur (WWN v3.10), download the official WWN software
and national 25x25 m datasets, run the WWN Fortran calculation modules
headlessly (both WATERNOOD and PROBE, Windows-only), and read the resulting
spatial rasters and summary tables into ``xarray.Dataset`` and
``pandas.DataFrame`` objects.
"""

import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from flopy.utils.get_modflow import flopy_appdata_path
from rasterio.windows import from_bounds
from scipy.interpolate import griddata

from ..dims.grid import is_structured, is_vertex
from ..dims.resample import get_xy_mid_structured
from ..dims.shared import get_area
from ..epsg28992 import EPSG_28992
from ..gwf.output import calculate_gxg, get_flow_lower_face, get_gwl_from_wet_cells
from ..util import tqdm

logger = logging.getLogger(__name__)

WWN_BASE_URL = "https://data.hoefsloot.com/waterwijzernatuur"
DEFAULT_VERSION = "310"
WWN_CELLSIZE = 25.0
WWN_NODATA = -9999

CLIMATE_SCENARIOS = ("C", "GL", "GH", "WL", "WH")
VEGETATION_STRUCTURES = ("LGN", "SHORT", "WOOD")
VALUATION_METHODS = ("GLD/100", "NRED", "DEMNAT")
WATERNOOD_MODES = ("GVGDS", "RSTS")

# National 25x25 m rasters bundled in WWN_install_<version>.zip
NATIONAL_RASTERS = {
    "Bodemkaart.asc": "bodem25.asc",
    "Bofy.asc": "bofek2012v2new.asc",
    "LGN.asc": "LGN6.asc",
    "ClimateDistricts.asc": "5Districten25m.asc",
    "Natuurgebied.asc": "nbp2013_25.asc",
    "SeepageQuality.asc": "kwelkaart_INT1U.asc",
    "Ndepositie.asc": "depo_n_201925.asc",
}

# The 33 PROBE ecotope groups (Appendix I of KWR 2026.033)
ECOTOOP_GROUPS = {
    "A11": "Aquatic/terrestrialization: nutrient-poor, acidic waters",
    "A12": "Aquatic/terrestrialization: nutrient-poor, weakly acidic waters",
    "A15": "Aquatic/terrestrialization: moderately nutrient-rich, weakly acidic waters",
    "A16": "Aquatic/terrestrialization: moderately nutrient-rich, alkaline waters",
    "A18": "Aquatic/terrestrialization: very nutrient-rich waters",
    "H21": "Wet woodland/scrub: nutrient-poor, acidic soils",
    "H22": "Wet woodland/scrub: nutrient-poor, weakly acidic soils",
    "H27": "Wet woodland/scrub: moderately nutrient-rich soils",
    "H28": "Wet woodland/scrub: very nutrient-rich soils",
    "H41": "Moist woodland/scrub: nutrient-poor, acidic soils",
    "H42": "Moist woodland/scrub: nutrient-poor, weakly acidic soils",
    "H43": "Moist woodland/scrub: nutrient-poor, alkaline soils",
    "H47": "Moist woodland/scrub: moderately nutrient-rich soils",
    "H48": "Moist woodland/scrub: very nutrient-rich soils",
    "H61": "Dry woodland/scrub: nutrient-poor, acidic soils",
    "H62": "Dry woodland/scrub: nutrient-poor, weakly acidic soils",
    "H63": "Dry woodland/scrub: nutrient-poor, alkaline soils",
    "H67": "Dry woodland/scrub: moderately nutrient-rich soils",
    "K21": "Wet short vegetation: nutrient-poor, acidic soils",
    "K22": "Wet short vegetation: nutrient-poor, weakly acidic soils",
    "K23": "Wet short vegetation: nutrient-poor, alkaline soils",
    "K27": "Wet short vegetation: moderately nutrient-rich soils",
    "K28": "Wet short vegetation: very nutrient-rich soils",
    "K41": "Moist short vegetation: nutrient-poor, acidic soils",
    "K42": "Moist short vegetation: nutrient-poor, weakly acidic soils",
    "K43": "Moist short vegetation: nutrient-poor, alkaline soils",
    "K47": "Moist short vegetation: moderately nutrient-rich soils",
    "K48": "Moist short vegetation: very nutrient-rich soils",
    "K61": "Dry short vegetation: nutrient-poor, acidic soils",
    "K62": "Dry short vegetation: nutrient-poor, weakly acidic soils",
    "K63": "Dry short vegetation: nutrient-poor, alkaline soils",
    "K67": "Dry short vegetation: moderately nutrient-rich soils",
    "K68": "Dry short vegetation: very nutrient-rich soils",
}

_PROBE_CORE_RASTERS = [
    "Transpiratiestress_TS",
    "Zuurstofstress_RS",
    "pH",
    "Nmin",
    "Pmin",
    "mF",
    "mR_pH",
    "mR_FNR",
    "mN_FNR",
    "mN_Century",
    "ProbeKlassen",
    "MaximaleKansrijkdom",
    "Natuurwaarden",
    "Doelrealisatie_Probe",
    "VegetationStructure",
    "R_ClassFinal",
    "N_ClassFinal",
]

_WATERNOOD_RASTERS = [
    "Doelrealisatie_Totaal",
    "Doelrealisatie_GVG",
    "Doelrealisatie_GLG",
    "Doelrealisatie_DS",
    "Doelrealisatie_RS",
    "Doelrealisatie_TS",
    "Doelrealisatie_Kwel",
    "Doelrealisatie_MaximaalHaalbaar",
    "Doelrealisatie_GeschaaldMaximaalHaalbaar",
    "Doelgat_GVG",
    "Doelgat_GLG",
    "Doelgat_DS",
    "Doelgat_Kwel",
    "Doelgat_Probe",
    "Droogtestress_DS",
]

_DIFFERENCE_OUTPUT_RASTERS = [
    "VeranderingNatuurwaarden",
    "dpH",
    "dNmin",
]

_DIFFERENCE_INPUT_RASTERS = [
    "dGHG",
    "dGLG",
    "dGVG",
    "dGG",
    "dSeepage",
]


def _check_windows():
    """Ensure the current operating system is Windows before running WWN binaries."""
    if not sys.platform.startswith("win"):
        raise OSError(
            "Running Waterwijzer Natuur (WWN) executables is only supported on "
            "Windows because KWR/HSS only distributes Windows (.exe) binaries. "
            "Input preparation and output reading work on all platforms."
        )


def get_wwn_dir(wwn_dir=None, version=DEFAULT_VERSION):
    """Resolve the local installation directory for Waterwijzer Natuur (WWN).

    Checks in order:

    1. Explicit ``wwn_dir`` argument.
    2. ``NLMOD_WWN_DIR`` environment variable.
    3. Default user app-data directory (``<appdata>/nlmod/wwn_<version>``).

    Parameters
    ----------
    wwn_dir : str or Path, optional
        Explicit path to a WWN installation folder.
    version : str, optional
        WWN version tag (e.g. ``"310"`` for v3.10). Default is ``"310"``.

    Returns
    -------
    Path
        Path to the WWN installation directory.
    """
    if wwn_dir is not None:
        return Path(wwn_dir)
    env_dir = os.environ.get("NLMOD_WWN_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(flopy_appdata_path).parent / "nlmod" / f"wwn_{version}"


def _is_wwn_installed(wwn_dir):
    """Return True if WWN executables, tables, and national rasters exist."""
    wwn_dir = Path(wwn_dir)
    required = [
        wwn_dir / "System" / "Exe" / "WATERSTRESS.exe",
        wwn_dir / "System" / "Exe" / "FS_WATERNOOD.exe",
        wwn_dir / "System" / "Tables" / "GTST_TS.csv",
        wwn_dir / "Netherlands" / "rasters" / "bodem25.asc",
    ]
    return all(p.exists() for p in required)


def download_wwn(
    wwn_dir=None,
    version=DEFAULT_VERSION,
    force=False,
    timeout=600,
    silent=False,
):
    """Download and extract Waterwijzer Natuur (WWN) software and national rasters.

    Downloads ``WWN_install_<version>.zip`` (~377 MB compressed, ~6.5 GB
    extracted) from the official Hoefsloot Spatial Solutions / KWR server.
    If WWN is already present in ``wwn_dir`` and ``force=False``, the download
    is skipped.

    Parameters
    ----------
    wwn_dir : str or Path, optional
        Target directory for the WWN installation. Defaults to
        :func:`get_wwn_dir`.
    version : str, optional
        WWN version number without dot (e.g. ``"310"`` for v3.10).
        Default is ``"310"``.
    force : bool, optional
        If True, re-download and overwrite an existing installation.
        Default is False.
    timeout : int or float, optional
        HTTP timeout in seconds. Default is 600.
    silent : bool, optional
        If True, disable progress bars. Default is False.

    Returns
    -------
    Path
        Path to the extracted WWN installation directory.
    """
    target = get_wwn_dir(wwn_dir=wwn_dir, version=version)
    if not force and _is_wwn_installed(target):
        logger.info(f"WWN {version} already installed at {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    url = f"{WWN_BASE_URL}/WWN_install_{version}.zip"
    logger.info(
        f"Downloading Waterwijzer Natuur {version} from {url} "
        "(~377 MB download, ~6.5 GB extracted)..."
    )

    with tempfile.NamedTemporaryFile(
        dir=target, suffix=".zip", delete=False
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(tmp_path, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=f"Downloading WWN {version}",
                    disable=silent,
                ) as pbar,
            ):
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        logger.info(f"Extracting WWN {version} to {target}...")
        with zipfile.ZipFile(tmp_path, "r") as zf:
            members = zf.infolist()
            for member in tqdm(
                members, desc=f"Extracting WWN {version}", disable=silent
            ):
                zf.extract(member, path=target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    logger.info(f"WWN {version} installed successfully at {target}")
    return target


def align_extent(extent, cellsize=WWN_CELLSIZE, snap="inward"):
    """Align an extent ``[xmin, xmax, ymin, ymax]`` to multiples of ``cellsize``.

    Waterwijzer Natuur requires 25x25 m rasters whose lower-left corner
    (``xllcorner``, ``yllcorner``) is an exact multiple of 25 m in EPSG:28992.

    Parameters
    ----------
    extent : sequence of 4 floats
        ``[xmin, xmax, ymin, ymax]`` in RD coordinates (EPSG:28992).
    cellsize : float, optional
        Grid cell size in metres. Default is 25.0.
    snap : {"inward", "outward"}, optional
        Whether to shrink the extent inward to stay strictly inside the model
        domain (``"inward"``, default) or expand outward (``"outward"``).

    Returns
    -------
    list of float
        Aligned extent ``[xmin, xmax, ymin, ymax]``.
    """
    xmin, xmax, ymin, ymax = [float(v) for v in extent]
    if snap == "inward":
        xmin_a = math.ceil(xmin / cellsize) * cellsize
        xmax_a = math.floor(xmax / cellsize) * cellsize
        ymin_a = math.ceil(ymin / cellsize) * cellsize
        ymax_a = math.floor(ymax / cellsize) * cellsize
    elif snap == "outward":
        xmin_a = math.floor(xmin / cellsize) * cellsize
        xmax_a = math.ceil(xmax / cellsize) * cellsize
        ymin_a = math.floor(ymin / cellsize) * cellsize
        ymax_a = math.ceil(ymax / cellsize) * cellsize
    else:
        raise ValueError(f"snap must be 'inward' or 'outward', got '{snap}'.")

    if xmax_a <= xmin_a or ymax_a <= ymin_a:
        raise ValueError(
            f"Aligned extent is empty for input extent {extent} with "
            f"cellsize={cellsize} and snap='{snap}'."
        )
    return [xmin_a, xmax_a, ymin_a, ymax_a]


def create_wwn_grid(extent, cellsize=WWN_CELLSIZE, snap="inward"):
    """Create an aligned 25x25 m structured xarray template for Waterwijzer Natuur.

    Parameters
    ----------
    extent : sequence of 4 floats or xr.Dataset
        ``[xmin, xmax, ymin, ymax]`` or an ``nlmod`` model dataset.
    cellsize : float, optional
        Grid cell size in metres. Default is 25.0.
    snap : {"inward", "outward"}, optional
        Alignment direction passed to :func:`align_extent`. Default is ``"inward"``.

    Returns
    -------
    xr.Dataset
        Empty structured Dataset with coordinates ``x`` and ``y`` (descending)
        and ``extent`` attribute aligned to multiples of ``cellsize``.
    """
    if isinstance(extent, xr.Dataset):
        if "extent" in extent.attrs:
            extent = extent.attrs["extent"]
        else:
            extent = [
                float(extent["x"].min()),
                float(extent["x"].max()),
                float(extent["y"].min()),
                float(extent["y"].max()),
            ]
    aligned = align_extent(extent, cellsize=cellsize, snap=snap)
    x, y = get_xy_mid_structured(aligned, cellsize, cellsize, descending_y=True)
    ds_grid = xr.Dataset(
        coords={"y": y, "x": x},
        attrs={
            "extent": aligned,
            "delr": cellsize,
            "delc": cellsize,
            "gridtype": "structured",
            "crs": EPSG_28992,
        },
    )
    return ds_grid


def resample_to_wwn_grid(
    da,
    grid_or_extent,
    ds=None,
    method="linear",
    snap="inward",
    fill_nearest_fallback=True,
):
    """Resample a structured or vertex DataArray onto a 25x25 m WWN grid.

    Parameters
    ----------
    da : xr.DataArray
        2D structured ``(y, x)`` or 1D vertex ``(icell2d,)`` DataArray.
    grid_or_extent : xr.Dataset or sequence of 4 floats
        Target WWN grid (from :func:`create_wwn_grid`) or extent.
    ds : xr.Dataset, optional
        Model dataset providing ``x`` and ``y`` coordinates when ``da`` is on a
        vertex grid.
    method : {"linear", "nearest"}, optional
        Interpolation method. Default is ``"linear"``.
    snap : {"inward", "outward"}, optional
        Used only if ``grid_or_extent`` is an extent. Default is ``"inward"``.
    fill_nearest_fallback : bool, optional
        When ``method="linear"`` produces ``NaN`` values near the boundary of
        a vertex or structured grid, fill remaining edge ``NaN`` cells using
        nearest-neighbour interpolation (only inside the convex/bounding domain).
        Default is True.

    Returns
    -------
    xr.DataArray
        Resampled DataArray with dimensions ``("y", "x")`` on the 25x25 m WWN grid.
    """
    if isinstance(grid_or_extent, xr.Dataset):
        wwn_grid = grid_or_extent
    else:
        wwn_grid = create_wwn_grid(grid_or_extent, snap=snap)

    x_out = wwn_grid["x"].values
    y_out = wwn_grid["y"].values

    if is_structured(da):
        da_in = da
        if "layer" in da_in.dims:
            da_in = da_in.isel(layer=0)
        if da_in.dims != ("y", "x"):
            da_in = da_in.transpose("y", "x")
        da_out = da_in.interp(x=x_out, y=y_out, method=method)
        if fill_nearest_fallback and method != "nearest" and da_out.isnull().any():
            da_near = da_in.interp(
                x=x_out,
                y=y_out,
                method="nearest",
                kwargs={"fill_value": "extrapolate"},
            )
            # Only fill within source bounding box
            xmin_s, xmax_s = float(da_in["x"].min()), float(da_in["x"].max())
            ymin_s, ymax_s = float(da_in["y"].min()), float(da_in["y"].max())
            dx_s = (
                abs(float(da_in["x"][1] - da_in["x"][0]))
                if da_in.sizes["x"] > 1
                else 0.0
            )
            dy_s = (
                abs(float(da_in["y"][1] - da_in["y"][0]))
                if da_in.sizes["y"] > 1
                else 0.0
            )
            in_box = (
                (da_out["x"] >= xmin_s - 0.5 * dx_s)
                & (da_out["x"] <= xmax_s + 0.5 * dx_s)
                & (da_out["y"] >= ymin_s - 0.5 * dy_s)
                & (da_out["y"] <= ymax_s + 0.5 * dy_s)
            )
            da_out = da_out.where(da_out.notnull() | ~in_box, da_near)
        da_out = xr.DataArray(
            da_out.values.astype(float),
            dims=("y", "x"),
            coords={"y": y_out, "x": x_out},
            name=da.name,
            attrs=da.attrs.copy(),
        )
        return da_out

    if is_vertex(da):
        da_in = da
        if "layer" in da_in.dims:
            da_in = da_in.isel(layer=0)
        if ds is not None:
            x_in = ds["x"].values
            y_in = ds["y"].values
        elif "x" in da_in.coords and "y" in da_in.coords:
            x_in = da_in["x"].values
            y_in = da_in["y"].values
        else:
            raise ValueError(
                "Please supply 'ds' when resampling a vertex DataArray without "
                "'x'/'y' coordinates."
            )
        vals_in = da_in.values.astype(float)
        valid = np.isfinite(vals_in)
        if not valid.any():
            arr = np.full((len(y_out), len(x_out)), np.nan, dtype=float)
        else:
            pts_in = np.column_stack([x_in[valid], y_in[valid]])
            xg, yg = np.meshgrid(x_out, y_out)
            arr = griddata(pts_in, vals_in[valid], (xg, yg), method=method)
            if fill_nearest_fallback and method != "nearest" and np.isnan(arr).any():
                arr_near = griddata(pts_in, vals_in[valid], (xg, yg), method="nearest")
                arr = np.where(np.isnan(arr), arr_near, arr)
        return xr.DataArray(
            arr.astype(float),
            dims=("y", "x"),
            coords={"y": y_out, "x": x_out},
            name=da.name,
            attrs=da.attrs.copy(),
        )

    raise ValueError(f"Unsupported DataArray dimensions for resampling: {da.dims}")


def write_asc(da, fname, nodata=WWN_NODATA, fmt=None, check_wwn_grid=True):
    """Write a 2D ``(y, x)`` DataArray to an ESRI ASCII Grid (``.asc``) file.

    Parameters
    ----------
    da : xr.DataArray
        2D DataArray with dimensions ``("y", "x")`` and uniform cell size.
    fname : str or Path
        Output ``.asc`` file path.
    nodata : int or float, optional
        NoData sentinel value written in the ASCII grid. Default is ``-9999``.
    fmt : str, optional
        Format string for values (e.g. ``"%.4f"`` or ``"%d"``). If None, uses
        ``"%d"`` for integer dtypes and ``"%.4f"`` for floating-point dtypes.
    check_wwn_grid : bool, optional
        If True, verify that cell size is 25 m and ``xllcorner``/``yllcorner``
        are multiples of 25 m. Default is True.

    Returns
    -------
    Path
        Path to the written ``.asc`` file.
    """
    if da.dims != ("y", "x"):
        da = da.transpose("y", "x")

    x = da["x"].values
    y = da["y"].values
    arr = da.values

    # Ensure y is descending (north-to-south) as required by ESRI ASCII Grid
    if len(y) > 1 and y[1] > y[0]:
        y = y[::-1]
        arr = arr[::-1, :]
    if len(x) > 1 and x[1] < x[0]:
        x = x[::-1]
        arr = arr[:, ::-1]

    nrows, ncols = arr.shape
    dx = abs(float(x[1] - x[0])) if ncols > 1 else WWN_CELLSIZE
    dy = abs(float(y[0] - y[1])) if nrows > 1 else WWN_CELLSIZE
    if not np.isclose(dx, dy, rtol=1e-6):
        raise ValueError(f"ESRI ASCII Grid requires square cells, got dx={dx}, dy={dy}")

    xllcorner = float(x[0]) - 0.5 * dx
    yllcorner = float(y[-1]) - 0.5 * dy

    if check_wwn_grid:
        if not np.isclose(dx, WWN_CELLSIZE, atol=1e-6):
            raise ValueError(
                f"WWN requires cellsize={WWN_CELLSIZE} m, got {dx} m."
            )
        if not (
            np.isclose(xllcorner % WWN_CELLSIZE, 0.0, atol=1e-6)
            or np.isclose(xllcorner % WWN_CELLSIZE, WWN_CELLSIZE, atol=1e-6)
        ) or not (
            np.isclose(yllcorner % WWN_CELLSIZE, 0.0, atol=1e-6)
            or np.isclose(yllcorner % WWN_CELLSIZE, WWN_CELLSIZE, atol=1e-6)
        ):
            raise ValueError(
                f"WWN requires xllcorner and yllcorner to be multiples of "
                f"{WWN_CELLSIZE} m, got xllcorner={xllcorner}, yllcorner={yllcorner}."
            )

    is_int = np.issubdtype(arr.dtype, np.integer)
    if fmt is None:
        fmt = "%d" if is_int else "%.4f"

    out_arr = np.where(np.isfinite(arr), arr, nodata)
    if fmt.endswith("d"):
        out_arr = np.rint(out_arr).astype(np.int64)

    fname = Path(fname)
    fname.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ncols         {ncols}\n"
        f"nrows         {nrows}\n"
        f"xllcorner     {xllcorner:.6f}\n"
        f"yllcorner     {yllcorner:.6f}\n"
        f"cellsize      {dx:.6f}\n"
        f"NODATA_value  {nodata}\n"
    )
    with open(fname, "w", encoding="ascii") as f:
        f.write(header)
        np.savetxt(f, out_arr, fmt=fmt, delimiter=" ")

    return fname


def read_asc(fname, name=None, crs=EPSG_28992):
    """Read an ESRI ASCII Grid (``.asc``) file into an ``xarray.DataArray``.

    Parameters
    ----------
    fname : str or Path
        Path to the ``.asc`` file.
    name : str, optional
        Name for the returned DataArray. Defaults to the file stem.
    crs : str, optional
        Coordinate reference system stored in attributes. Default is EPSG:28992.

    Returns
    -------
    xr.DataArray
        2D DataArray with dimensions ``("y", "x")`` and ``NaN`` for NoData.
    """
    fname = Path(fname)
    header = {}
    with open(fname, "r", encoding="latin1") as f:
        for _ in range(6):
            line = f.readline().strip()
            parts = line.split()
            if len(parts) >= 2:
                header[parts[0].lower()] = float(parts[1])
        body = f.read()

    ncols = int(header["ncols"])
    nrows = int(header["nrows"])
    cellsize = float(header["cellsize"])
    if "xllcorner" in header:
        xll = float(header["xllcorner"])
        yll = float(header["yllcorner"])
    else:
        xll = float(header["xllcenter"]) - 0.5 * cellsize
        yll = float(header["yllcenter"]) - 0.5 * cellsize
    nodata = header.get("nodata_value", WWN_NODATA)

    # Fortran executables may wrap a single raster row across multiple lines,
    # so parse whitespace-separated tokens directly rather than line-by-line.
    arr = np.fromstring(body, sep=" ", dtype=float)
    if arr.size != nrows * ncols:
        raise ValueError(
            f"Expected {nrows * ncols} values in {fname}, got {arr.size}."
        )
    arr = arr.reshape((nrows, ncols))
    # Replace declared nodata sentinel with NaN
    mask = np.isclose(arr, nodata, rtol=0.0, atol=1e-6)
    arr[mask] = np.nan

    x = xll + 0.5 * cellsize + np.arange(ncols) * cellsize
    y = yll + (nrows - 0.5) * cellsize - np.arange(nrows) * cellsize

    return xr.DataArray(
        arr,
        dims=("y", "x"),
        coords={"y": y, "x": x},
        name=name or fname.stem,
        attrs={
            "crs": crs,
            "cellsize": cellsize,
            "nodata": nodata,
            "extent": [xll, xll + ncols * cellsize, yll, yll + nrows * cellsize],
        },
    )


def _link_directory(src, dst):
    """Link ``dst`` -> ``src`` using a Windows directory junction or POSIX symlink."""
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        # Directory junctions do not require administrator privileges on Windows
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    else:
        os.symlink(src, dst, target_is_directory=True)


def setup_workspace(ws, wwn_dir=None, version=DEFAULT_VERSION):
    """Create an isolated WWN project workspace linked to a shared WWN installation.

    Creates ``Input/{Area,reference,scenario,difference}``,
    ``Output/{reference,scenario,difference}``, and ``System/{Exe,Log,Str}``
    under ``ws``. ``System/Tables`` (~628 MB) is linked to ``wwn_dir/System/Tables``
    without duplicating data, and the small ``.str`` steering files (~20 KB) are
    copied into ``ws/System/Str``.

    Parameters
    ----------
    ws : str or Path
        Project workspace directory for this WWN run.
    wwn_dir : str or Path, optional
        Path to the installed WWN directory. Resolved via :func:`get_wwn_dir`
        if None.
    version : str, optional
        WWN version tag. Default is ``"310"``.

    Returns
    -------
    Path
        Resolved path to ``ws``.
    """
    ws = Path(ws).resolve()
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)

    for sub in [
        "Input/Area",
        "Input/reference",
        "Input/scenario",
        "Input/difference",
        "Output/reference",
        "Output/scenario",
        "Output/difference",
        "System/Exe",
        "System/Log",
        "System/Str",
    ]:
        (ws / sub).mkdir(parents=True, exist_ok=True)

    # Link System/Tables and copy System/Str if WWN is installed
    tables_src = wwn_dir / "System" / "Tables"
    if tables_src.exists():
        _link_directory(tables_src, ws / "System" / "Tables")

    str_src = wwn_dir / "System" / "Str"
    if str_src.exists():
        for f in str_src.glob("*.str"):
            dst = ws / "System" / "Str" / f.name
            if not dst.exists():
                shutil.copy2(f, dst)

    return ws


def _ensure_tiled_tif(src_asc):
    """Create a compressed tiled GeoTIFF alongside a large national ``.asc`` raster.

    ESRI ASCII Grids require linear scanning from row 0 for every windowed read.
    Caching a tiled LZW-compressed GeoTIFF once reduces clipping time from ~15 s
    per national raster to <0.05 s.
    """
    src_asc = Path(src_asc)
    tif_path = src_asc.with_suffix(".tif")
    if tif_path.exists():
        return tif_path

    # Only cache large (>50 MB) .asc files to avoid unnecessary sidecars for tiny grids
    if src_asc.suffix.lower() != ".asc" or src_asc.stat().st_size < 50 * 1024 * 1024:
        return src_asc

    tmp_tif = tif_path.with_suffix(".tif.tmp")
    logger.info(
        f"Caching tiled GeoTIFF for faster clipping: {src_asc.name} -> {tif_path.name}"
    )
    try:
        with rasterio.open(src_asc) as src:
            profile = src.profile.copy()
            nodata_val = src.nodata if src.nodata is not None else WWN_NODATA
            profile.update(
                driver="GTiff",
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="lzw",
            )
            nrows, ncols = src.height, src.width
            with rasterio.open(tmp_tif, "w", **profile) as dst:
                block_h = 256
                for row_off in range(0, nrows, block_h):
                    h = min(block_h, nrows - row_off)
                    win = rasterio.windows.Window(0, row_off, ncols, h)
                    try:
                        chunk = src.read(1, window=win)
                    except rasterio.errors.RasterioIOError:
                        # Some bundled WWN ASCII rasters (e.g. nbp2013_25.asc)
                        # are truncated by a few rows at the very bottom.
                        chunk = np.full((h, ncols), nodata_val, dtype=src.dtypes[0])
                        for r_i in range(h):
                            r_win = rasterio.windows.Window(0, row_off + r_i, ncols, 1)
                            try:
                                chunk[r_i] = src.read(1, window=r_win)[0]
                            except rasterio.errors.RasterioIOError:
                                break
                    dst.write(chunk, 1, window=win)
        tmp_tif.replace(tif_path)
        return tif_path
    except Exception as exc:
        logger.warning(f"Could not create tiled GeoTIFF cache for {src_asc}: {exc}")
        if tmp_tif.exists():
            tmp_tif.unlink()
        return src_asc


def clip_national_raster(
    src_asc, extent, dst_asc, nodata=WWN_NODATA, use_tif_cache=True
):
    """Clip a national 25x25 m WWN raster to an aligned extent using windowed I/O.

    Parameters
    ----------
    src_asc : str or Path
        Path to the national 25x25 m ``.asc`` raster in ``Netherlands/rasters/``.
    extent : sequence of 4 floats
        Aligned extent ``[xmin, xmax, ymin, ymax]`` (multiples of 25 m).
    dst_asc : str or Path
        Destination ``.asc`` path.
    nodata : int, optional
        NoData value written to the output raster. Default is ``-9999``.
    use_tif_cache : bool, optional
        If True (default), lazily create a tiled GeoTIFF cache alongside large
        national ``.asc`` files so repeated clipping is nearly instantaneous.

    Returns
    -------
    Path
        Path to the clipped ``.asc`` raster.
    """
    xmin, xmax, ymin, ymax = align_extent(extent, cellsize=WWN_CELLSIZE, snap="inward")
    ncols = int(round((xmax - xmin) / WWN_CELLSIZE))
    nrows = int(round((ymax - ymin) / WWN_CELLSIZE))

    src_path = _ensure_tiled_tif(src_asc) if use_tif_cache else Path(src_asc)
    with rasterio.open(src_path) as src:
        src_nodata = src.nodata
        win = from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)
        data = src.read(
            1,
            window=win,
            out_shape=(nrows, ncols),
            boundless=True,
            fill_value=src_nodata if src_nodata is not None else nodata,
        )

    arr = data.astype(float)
    if src_nodata is not None:
        arr[np.isclose(arr, src_nodata, rtol=0.0, atol=1e-6)] = np.nan

    x, y = get_xy_mid_structured(
        [xmin, xmax, ymin, ymax], WWN_CELLSIZE, WWN_CELLSIZE, descending_y=True
    )
    da = xr.DataArray(arr, dims=("y", "x"), coords={"y": y, "x": x})
    is_int = np.issubdtype(data.dtype, np.integer)
    return write_asc(
        da,
        dst_asc,
        nodata=nodata,
        fmt="%d" if is_int else "%.4f",
        check_wwn_grid=True,
    )


def _run_wwn_exe(exe_name, ws, wwn_dir=None, version=DEFAULT_VERSION, timeout=600):
    """Execute a single WWN Fortran module inside the isolated workspace."""
    _check_windows()
    ws = Path(ws).resolve()
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)
    exe_path = wwn_dir / "System" / "Exe" / exe_name
    if not exe_path.exists():
        raise FileNotFoundError(
            f"WWN executable not found: {exe_path}. Run "
            "nlmod.postprocess.wwn.download_wwn() first."
        )

    run_cwd = ws / "System" / "Exe"
    run_cwd.mkdir(parents=True, exist_ok=True)
    logger.info(f"Running WWN module {exe_name}...")
    proc = subprocess.run(
        [str(exe_path)],
        cwd=str(run_cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"WWN module {exe_name} exited with code {proc.returncode}.\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def initialize_area(
    ws,
    extent_or_mask,
    wwn_dir=None,
    version=DEFAULT_VERSION,
    natuurgebied=None,
    custom_rasters=None,
    snap="inward",
    run_fs_waternood=True,
    timeout=300,
):
    """Initialize a WWN workspace by clipping national rasters and running FS_WATERNOOD.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    extent_or_mask : sequence of 4 floats, xr.Dataset, or xr.DataArray
        Either an extent ``[xmin, xmax, ymin, ymax]``, an ``nlmod`` model
        Dataset, or a 25x25 m ``xr.DataArray`` mask (values != NaN are active
        model cells set to 1 in ``Modelgebied.asc``).
    wwn_dir : str or Path, optional
        Path to the installed WWN directory. Resolved via :func:`get_wwn_dir`
        if None.
    version : str, optional
        WWN version tag. Default is ``"310"``.
    natuurgebied : xr.DataArray or str or Path, optional
        Optional custom nature area raster (overrides the default national
        ``nbp2013_25.asc``).
    custom_rasters : dict, optional
        Optional mapping of area raster filename (e.g. ``"LGN.asc"``) to either
        a DataArray or path to an ``.asc`` file to override the bundled
        national raster.
    snap : {"inward", "outward"}, optional
        Extent alignment mode when ``extent_or_mask`` is an extent or Dataset.
        Default is ``"inward"``.
    run_fs_waternood : bool, optional
        If True (default), execute ``FS_WATERNOOD.exe`` on Windows to derive
        the functional soil type rasters (``FS_*.asc``).
    timeout : int or float, optional
        Timeout in seconds for ``FS_WATERNOOD.exe``. Default is 300.

    Returns
    -------
    xr.DataArray
        The written ``Modelgebied.asc`` DataArray (25x25 m aligned grid).
    """
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)
    if not _is_wwn_installed(wwn_dir):
        raise FileNotFoundError(
            f"WWN installation not found at {wwn_dir}. "
            "Run nlmod.postprocess.wwn.download_wwn() first."
        )

    ws = setup_workspace(ws, wwn_dir=wwn_dir, version=version)
    area_dir = ws / "Input" / "Area"

    if isinstance(extent_or_mask, xr.DataArray):
        mask_da = extent_or_mask
        active = xr.where(mask_da.notnull() & (mask_da != 0), 1.0, np.nan)
        active.coords["x"] = mask_da["x"]
        active.coords["y"] = mask_da["y"]
        write_asc(active, area_dir / "Modelgebied.asc", fmt="%d")
        modelgebied = read_asc(area_dir / "Modelgebied.asc", name="Modelgebied")
        extent = modelgebied.attrs["extent"]
    else:
        grid = create_wwn_grid(extent_or_mask, snap=snap)
        extent = grid.attrs["extent"]
        active = xr.DataArray(
            np.ones((grid.sizes["y"], grid.sizes["x"]), dtype=int),
            dims=("y", "x"),
            coords={"y": grid["y"], "x": grid["x"]},
            name="Modelgebied",
        )
        write_asc(active, area_dir / "Modelgebied.asc", fmt="%d")
        modelgebied = read_asc(area_dir / "Modelgebied.asc", name="Modelgebied")

    overrides = dict(custom_rasters or {})
    if natuurgebied is not None:
        overrides["Natuurgebied.asc"] = natuurgebied

    nat_dir = wwn_dir / "Netherlands" / "rasters"
    for dst_name, src_name in NATIONAL_RASTERS.items():
        dst_path = area_dir / dst_name
        if dst_name in overrides:
            ov = overrides[dst_name]
            if isinstance(ov, xr.DataArray):
                write_asc(ov, dst_path, fmt="%d")
            else:
                clip_national_raster(ov, extent, dst_path)
        else:
            src_path = nat_dir / src_name
            if not src_path.exists():
                raise FileNotFoundError(f"Missing WWN national raster: {src_path}")
            logger.info(f"Clipping {src_name} -> {dst_name}")
            clip_national_raster(src_path, extent, dst_path)

    if run_fs_waternood:
        _run_wwn_exe(
            "FS_WATERNOOD.exe", ws, wwn_dir=wwn_dir, version=version, timeout=timeout
        )

    return modelgebied


def calculate_seepage_mmd(
    ds,
    gwf=None,
    fname=None,
    grb_file=None,
    layer=0,
    kstpkper=None,
):
    """Calculate mean vertical seepage flux (mm/day) at the bottom of a model layer.

    Uses :func:`nlmod.gwf.output.get_flow_lower_face` and converts the flow in
    ``m3/d`` to ``mm/d`` with the Waterwijzer Natuur sign convention:
    **positive = upward seepage (kwel)**, **negative = downward infiltration
    (wegzijging)**.

    Parameters
    ----------
    ds : xr.Dataset
        Model dataset (structured or vertex grid).
    gwf : flopy.mf6.ModflowGwf, optional
        MODFLOW 6 groundwater flow model object.
    fname : str or Path, optional
        Optional path to the cell budget file (``.cbc``).
    grb_file : str or Path, optional
        Optional path to the binary grid file (``.grb``).
    layer : int, optional
        Zero-based layer index whose lower face flux is extracted.
        Default is 0 (bottom of top model layer).
    kstpkper : tuple of 2 ints, optional
        Specific ``(kstp, kper)`` tuple to read, or None to average over all
        saved time steps. Default is None.

    Returns
    -------
    xr.DataArray
        Seepage flux in ``mm/d`` (positive = upward kwel) on the model grid.
    """
    flf = get_flow_lower_face(
        ds,
        gwf=gwf,
        fname=fname,
        grb_file=grb_file,
        kstpkper=kstpkper,
        lays=[layer],
    )
    if "layer" in flf.dims:
        flf = flf.isel(layer=0, drop=True)
    if "time" in flf.dims:
        flf = flf.mean("time")

    area = get_area(ds)
    # Sign convention difference in nlmod.gwf.output.get_flow_lower_face:
    # - structured uses flopy.get_structured_faceflows -> positive = downward
    # - vertex reads raw FLOW-JA-FACE from cell below -> positive = upward
    sign = -1.0 if is_structured(ds) else 1.0
    seepage = sign * flf / area * 1000.0
    seepage.name = "seepage"
    seepage.attrs["units"] = "mm/d"
    seepage.attrs["description"] = "Vertical seepage flux (positive = upward kwel)"
    return seepage


def prepare_hydrology(
    ws,
    ds,
    gxg=None,
    head=None,
    gg=None,
    seepage=None,
    surface_level=None,
    ahn=None,
    calc_type="Reference",
    extent=None,
    below_surfacelevel=False,
    method="linear",
    snap="inward",
    layer=0,
    seepage_layer=None,
):
    """Prepare and write the 5 WWN hydrological input rasters (25x25 m ``.asc``).

    Resamples ``GHG``, ``GLG``, ``GVG``, ``GG`` (in ``m-mv``, positive downward)
    and ``Seepage`` (in ``mm/d``, positive upward kwel) to the aligned 25x25 m
    WWN grid and writes them to ``<ws>/Input/reference/`` or
    ``<ws>/Input/scenario/``.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory. If ``Input/Area/Modelgebied.asc``
        already exists, its exact 25x25 m grid is used.
    ds : xr.Dataset
        ``nlmod`` model dataset (structured or vertex grid).
    gxg : xr.Dataset, optional
        Dataset with ``"ghg"``, ``"glg"``, and ``"gvg"`` DataArrays (from
        :func:`nlmod.gwf.output.calculate_gxg`). If None, computed from ``head``.
    head : xr.DataArray, optional
        Groundwater head time series (with ``time`` dimension). Used to compute
        ``gxg`` and ``gg`` if they are not provided directly.
    gg : xr.DataArray, optional
        Mean groundwater level (in m NAP, or m-mv if ``below_surfacelevel=True``).
        If None, computed as ``head.mean("time")`` (or the mean of GHG/GLG/GVG
        if ``head`` is also None).
    seepage : xr.DataArray or float, optional
        Seepage flux in ``mm/d`` (positive = upward kwel). If None, computed
        from the MODFLOW 6 budget file using :func:`calculate_seepage_mmd`.
    surface_level : xr.DataArray, optional
        Surface elevation (m NAP) on the model grid. Used when ``ahn`` is None
        and ``below_surfacelevel=False``; falls back to ``ds["top"]``.
    ahn : xr.DataArray, optional
        High-resolution surface elevation raster (m NAP, e.g. AHN). Resampled
        directly to the 25x25 m WWN grid before subtracting heads to compute
        depth in m-mv.
    calc_type : {"Reference", "Scenario"}, optional
        Target subfolder (``Input/reference`` or ``Input/scenario``).
        Default is ``"Reference"``.
    extent : sequence of 4 floats, optional
        Extent used if ``Modelgebied.asc`` does not yet exist in ``ws``.
        Defaults to ``ds.attrs["extent"]``.
    below_surfacelevel : bool, optional
        Set to True if ``gxg`` and ``gg`` are already expressed in m below
        surface level (m-mv). Default is False (m NAP).
    method : {"linear", "nearest"}, optional
        Resampling interpolation method. Default is ``"linear"``.
    snap : {"inward", "outward"}, optional
        Alignment mode when creating a grid from ``extent``. Default is ``"inward"``.
    layer : int, optional
        Model layer used if ``head`` or ``gxg`` has a ``layer`` dimension and
        ``head`` is not already reduced via ``get_gwl_from_wet_cells``.
        Default is 0.
    seepage_layer : int, optional
        Layer index passed to :func:`calculate_seepage_mmd` if ``seepage`` is
        None. Defaults to ``layer``.

    Returns
    -------
    xr.Dataset
        Dataset on the 25x25 m WWN grid with variables ``ghg``, ``glg``,
        ``gvg``, ``gg`` (in m-mv), and ``seepage`` (in mm/d).
    """
    ws = Path(ws)
    calc_lower = calc_type.lower()
    if calc_lower not in ("reference", "scenario"):
        raise ValueError(
            f"calc_type must be 'Reference' or 'Scenario', got '{calc_type}'."
        )

    # Determine target 25x25 m grid
    modelgebied_path = ws / "Input" / "Area" / "Modelgebied.asc"
    if modelgebied_path.exists():
        mg_da = read_asc(modelgebied_path)
        wwn_grid = xr.Dataset(
            coords={"y": mg_da["y"], "x": mg_da["x"]},
            attrs={"extent": mg_da.attrs["extent"], "gridtype": "structured"},
        )
    else:
        wwn_grid = create_wwn_grid(extent if extent is not None else ds, snap=snap)

    # Compute gxg / gg from head if needed
    gwl = None
    if head is not None:
        if "layer" in head.dims:
            gwl = get_gwl_from_wet_cells(head, botm=ds.get("botm"))
        else:
            gwl = head
    if gxg is None:
        if gwl is None:
            raise ValueError("Please provide either 'gxg' or 'head'.")
        gxg = calculate_gxg(gwl, below_surfacelevel=below_surfacelevel)
    if gg is None:
        if gwl is not None:
            gg = gwl.mean("time")
        else:
            logger.info("Estimating GG as mean of GHG, GLG, and GVG.")
            gg = (gxg["ghg"] + gxg["glg"] + gxg["gvg"]) / 3.0

    def _select_2d(da):
        if "layer" in da.dims:
            return da.isel(layer=layer, drop=True)
        return da

    ghg_25 = resample_to_wwn_grid(
        _select_2d(gxg["ghg"]), wwn_grid, ds=ds, method=method
    )
    glg_25 = resample_to_wwn_grid(
        _select_2d(gxg["glg"]), wwn_grid, ds=ds, method=method
    )
    gvg_25 = resample_to_wwn_grid(
        _select_2d(gxg["gvg"]), wwn_grid, ds=ds, method=method
    )
    gg_25 = resample_to_wwn_grid(_select_2d(gg), wwn_grid, ds=ds, method=method)

    if not below_surfacelevel:
        if ahn is not None:
            mv_25 = resample_to_wwn_grid(ahn, wwn_grid, method=method)
        else:
            mv_src = surface_level if surface_level is not None else ds["top"]
            mv_25 = resample_to_wwn_grid(mv_src, wwn_grid, ds=ds, method=method)
        ghg_25 = mv_25 - ghg_25
        glg_25 = mv_25 - glg_25
        gvg_25 = mv_25 - gvg_25
        gg_25 = mv_25 - gg_25

    if seepage is None:
        slay = layer if seepage_layer is None else seepage_layer
        seep_da = calculate_seepage_mmd(ds, layer=slay)
        seep_25 = resample_to_wwn_grid(seep_da, wwn_grid, ds=ds, method=method)
    elif isinstance(seepage, (int, float, np.number)):
        seep_25 = xr.DataArray(
            np.full((wwn_grid.sizes["y"], wwn_grid.sizes["x"]), float(seepage)),
            dims=("y", "x"),
            coords={"y": wwn_grid["y"], "x": wwn_grid["x"]},
        )
    else:
        seep_25 = resample_to_wwn_grid(
            _select_2d(seepage), wwn_grid, ds=ds, method=method
        )

    out_dir = ws / "Input" / calc_lower
    out_dir.mkdir(parents=True, exist_ok=True)
    write_asc(ghg_25, out_dir / "GHG.asc", fmt="%.4f")
    write_asc(glg_25, out_dir / "GLG.asc", fmt="%.4f")
    write_asc(gvg_25, out_dir / "GVG.asc", fmt="%.4f")
    write_asc(gg_25, out_dir / "GG.asc", fmt="%.4f")
    write_asc(seep_25, out_dir / "Seepage.asc", fmt="%.4f")

    ds_hydro = xr.Dataset(
        {
            "ghg": ghg_25.assign_attrs(units="m-mv"),
            "glg": glg_25.assign_attrs(units="m-mv"),
            "gvg": gvg_25.assign_attrs(units="m-mv"),
            "gg": gg_25.assign_attrs(units="m-mv"),
            "seepage": seep_25.assign_attrs(units="mm/d"),
        },
        attrs=wwn_grid.attrs.copy(),
    )
    return ds_hydro


def write_scenario_file(
    ws,
    calc_type="Reference",
    climate="C",
    deposition_factor=1.0,
    year=None,
    vegetation_structure="LGN",
    valuation_method="GLD/100",
    waternood_mode="GVGDS",
    seepage_threshold=0.25,
):
    """Write the WWN ``System/Scenario.txt`` control file.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    calc_type : {"Reference", "Scenario"}, optional
        Calculation type. Default is ``"Reference"``.
    climate : {"C", "GL", "GH", "WL", "WH"}, optional
        KNMI'14 climate scenario. ``"C"`` = current climate (1981-2010).
        Default is ``"C"``.
    deposition_factor : float, optional
        Atmospheric nitrogen deposition scaling factor (0.15 to 1.50).
        Default is 1.0.
    year : int, optional
        Target year: ``1995`` (for current climate ``"C"``), ``2050``, or
        ``2100``. If None, defaults to ``1995`` when ``climate=="C"`` and
        ``2050`` otherwise.
    vegetation_structure : {"LGN", "SHORT", "WOOD"}, optional
        Vegetation structure mode: ``"LGN"`` (current structure from LGN),
        ``"SHORT"`` (short grassland/pioneer potentials everywhere), or
        ``"WOOD"`` (woodland/scrub potentials everywhere). Default is ``"LGN"``.
    valuation_method : {"GLD/100", "NRED", "DEMNAT"}, optional
        Nature valuation method. Default is ``"GLD/100"``.
    waternood_mode : {"GVGDS", "RSTS"}, optional
        Testing mode for WATERNOOD: ``"GVGDS"`` (standard WATERNOOD) or
        ``"RSTS"`` (climate-robust WATERNOOD+). Default is ``"GVGDS"``.
    seepage_threshold : float, optional
        Seepage threshold in mm/d for WATERNOOD seepage evaluation.
        Default is 0.25.

    Returns
    -------
    Path
        Path to the written ``System/Scenario.txt`` file.
    """
    calc_norm = calc_type.capitalize()
    if calc_norm not in ("Reference", "Scenario"):
        raise ValueError(
            f"calc_type must be 'Reference' or 'Scenario', got '{calc_type}'."
        )
    if climate not in CLIMATE_SCENARIOS:
        raise ValueError(
            f"Invalid climate '{climate}'. Must be one of {CLIMATE_SCENARIOS}."
        )
    if not (0.15 <= float(deposition_factor) <= 1.50):
        raise ValueError(
            f"deposition_factor must be between 0.15 and 1.50, got {deposition_factor}."
        )
    if year is None:
        year = 1995 if climate == "C" else 2050
    if int(year) not in (1995, 2050, 2100):
        raise ValueError(f"year must be 1995, 2050, or 2100, got {year}.")
    if climate == "C" and int(year) != 1995:
        logger.info("Climate 'C' requires year=1995; overriding year to 1995.")
        year = 1995
    if vegetation_structure not in VEGETATION_STRUCTURES:
        raise ValueError(
            f"vegetation_structure must be one of {VEGETATION_STRUCTURES}, "
            f"got '{vegetation_structure}'."
        )
    if valuation_method not in VALUATION_METHODS:
        raise ValueError(
            f"valuation_method must be one of {VALUATION_METHODS}, "
            f"got '{valuation_method}'."
        )
    if waternood_mode not in WATERNOOD_MODES:
        raise ValueError(
            f"waternood_mode must be one of {WATERNOOD_MODES}, got '{waternood_mode}'."
        )

    scenario_path = Path(ws) / "System" / "Scenario.txt"
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "Scenario definition generated by nlmod.postprocess.wwn\n"
        "=================\n"
        "(*)\n"
        f"{calc_norm}\n"
        f"{climate}\n"
        f"{float(deposition_factor):.2f}\n"
        f"{int(year)}\n"
        f"{vegetation_structure}\n"
        f"{valuation_method}\n"
        f"{waternood_mode}\n"
        f"{float(seepage_threshold):.4f}\n"
    )
    scenario_path.write_text(content, encoding="ascii")
    return scenario_path


def run_probe(
    ws,
    calc_type="Reference",
    climate="C",
    deposition_factor=1.0,
    year=None,
    vegetation_structure="LGN",
    valuation_method="GLD/100",
    wwn_dir=None,
    version=DEFAULT_VERSION,
    run_agg=False,
    include_ecotopes=True,
    timeout=600,
):
    """Run the Waterwijzer Natuur PROBE prediction pipeline (Windows-only).

    Executes the WWN PROBE Fortran modules in sequence:
    ``Waternood_NR.exe`` -> ``WATERSTRESS.exe`` -> ``pH.exe`` ->
    ``MetaCentury.exe`` -> ``GenFNR.exe`` -> ``USEPARDENS.exe`` ->
    ``vegmap.exe`` (and optionally ``Agg2NDT.exe`` if ``run_agg=True``).

    Note that running ``calc_type="Scenario"`` requires that a
    ``calc_type="Reference"`` PROBE run has already been executed in the same
    workspace ``ws`` (because ``MetaCentury`` and ``GenFNR`` use reference
    nutrient/acidity grids to compute scenario deltas).

    Parameters
    ----------
    ws : str or Path
        Initialized WWN workspace containing ``Input/Area`` and
        ``Input/reference`` (or ``Input/scenario``).
    calc_type : {"Reference", "Scenario"}, optional
        Whether to run the reference or a scenario. Default is ``"Reference"``.
    climate : {"C", "GL", "GH", "WL", "WH"}, optional
        KNMI'14 climate scenario. Default is ``"C"``.
    deposition_factor : float, optional
        Atmospheric nitrogen deposition scaling factor (0.15 - 1.50).
        Default is 1.0.
    year : int, optional
        Target year (1995, 2050, or 2100). Default is 1995 for ``climate="C"``
        and 2050 otherwise.
    vegetation_structure : {"LGN", "SHORT", "WOOD"}, optional
        Vegetation structure mode. Default is ``"LGN"``.
    valuation_method : {"GLD/100", "NRED", "DEMNAT"}, optional
        Nature valuation method. Default is ``"GLD/100"``.
    wwn_dir : str or Path, optional
        WWN installation directory. Resolved via :func:`get_wwn_dir` if None.
    version : str, optional
        WWN version tag. Default is ``"310"``.
    run_agg : bool, optional
        If True, also run ``Agg2NDT.exe`` to compute ``Doelrealisatie_Probe.asc``
        (requires ``Input/Area/ID.asc`` and ``Input/Area/IDlegend.tab``).
        Default is False.
    include_ecotopes : bool, optional
        If True, include all 33 ecotope probability rasters in the returned
        Dataset. Default is True.
    timeout : int or float, optional
        Timeout in seconds per executable. Default is 600.

    Returns
    -------
    xr.Dataset
        Dataset with PROBE output rasters (site factors, indicator values,
        predicted vegetation classes, nature value, and ecotope probabilities).
    """
    _check_windows()
    ws = Path(ws).resolve()
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)

    if calc_type.lower() == "scenario":
        ref_check = ws / "Output" / "reference" / "mN_FNR.asc"
        if not ref_check.exists():
            raise FileNotFoundError(
                f"Reference PROBE output not found ({ref_check}). "
                "Please run run_probe(..., calc_type='Reference') before running "
                "a Scenario."
            )

    write_scenario_file(
        ws,
        calc_type=calc_type,
        climate=climate,
        deposition_factor=deposition_factor,
        year=year,
        vegetation_structure=vegetation_structure,
        valuation_method=valuation_method,
    )

    exes = [
        "Waternood_NR.exe",
        "WATERSTRESS.exe",
        "pH.exe",
        "MetaCentury.exe",
        "GenFNR.exe",
        "USEPARDENS.exe",
        "vegmap.exe",
    ]
    if run_agg:
        exes.append("Agg2NDT.exe")

    for exe in exes:
        _run_wwn_exe(exe, ws, wwn_dir=wwn_dir, version=version, timeout=timeout)

    return read_probe_output(
        ws, calc_type=calc_type, include_ecotopes=include_ecotopes
    )


def run_difference(
    ws,
    wwn_dir=None,
    version=DEFAULT_VERSION,
    include_ecotopes=True,
    timeout=600,
):
    """Run ``DeltaP.exe`` to compute differences between Reference and Scenario runs.

    Both ``calc_type="Reference"`` and ``calc_type="Scenario"`` must have been
    run with :func:`run_probe` in ``ws`` beforehand.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    wwn_dir : str or Path, optional
        WWN installation directory. Resolved via :func:`get_wwn_dir` if None.
    version : str, optional
        WWN version tag. Default is ``"310"``.
    include_ecotopes : bool, optional
        If True, include ecotope probability change rasters (``dA11``..``dH67``).
        Default is True.
    timeout : int or float, optional
        Timeout in seconds. Default is 600.

    Returns
    -------
    xr.Dataset
        Dataset with difference rasters (``VeranderingNatuurwaarden``, ``dpH``,
        ``dNmin``, ``dGHG``, ``dGLG``, ``dGVG``, ``dGG``, ``dSeepage``, and
        ecotope deltas).
    """
    _check_windows()
    ws = Path(ws).resolve()
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)
    _run_wwn_exe("DeltaP.exe", ws, wwn_dir=wwn_dir, version=version, timeout=timeout)
    return read_difference_output(ws, include_ecotopes=include_ecotopes)


def _write_nature_target_legend(legend, fname):
    """Write a WATERNOOD ``IDlegend.tab`` / CSV legend file."""
    fname = Path(fname)
    fname.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(legend, (str, Path)):
        shutil.copy2(legend, fname)
        return fname
    if isinstance(legend, dict):
        df = pd.DataFrame(
            [{"ID": int(k), "Code": str(v)} for k, v in legend.items()]
        )
    elif isinstance(legend, pd.DataFrame):
        df = legend.copy()
    else:
        raise TypeError(
            "legend must be a dict {id: code}, pd.DataFrame, or path to a CSV/tab file."
        )
    df.to_csv(fname, index=False)
    return fname


def run_waternood(
    ws,
    nature_targets,
    legend,
    calc_type="Reference",
    climate="C",
    year=None,
    mode="GVGDS",
    seepage_threshold=0.25,
    wwn_dir=None,
    version=DEFAULT_VERSION,
    timeout=600,
):
    """Run the Waterwijzer Natuur WATERNOOD target-testing module (Windows-only).

    Tests whether the groundwater regime satisfies ecological target functions
    for nature target types (beheertypen, Natura 2000 habitattypen, or
    plantengemeenschappen).

    Parameters
    ----------
    ws : str or Path
        Initialized WWN project workspace directory.
    nature_targets : xr.DataArray or str or Path
        25x25 m raster of integer nature target IDs matching ``legend`` (written
        to ``Input/Area/ID.asc``).
    legend : dict, pd.DataFrame, or str or Path
        Mapping from integer target IDs in ``nature_targets`` to WWN vegetation
        codes (e.g. ``{1: "N12.02", 2: "N14.02"}`` or ``{1: "H6410"}``), written
        to ``Input/Area/IDlegend.tab``.
    calc_type : {"Reference", "Scenario"}, optional
        Which hydrological input set to test. Default is ``"Reference"``.
    climate : {"C", "GL", "GH", "WL", "WH"}, optional
        KNMI'14 climate scenario. Default is ``"C"``.
    year : int, optional
        Target year (1995, 2050, or 2100).
    mode : {"GVGDS", "RSTS"}, optional
        ``"GVGDS"`` for standard WATERNOOD (GVG, GLG, drought stress DS) or
        ``"RSTS"`` for climate-robust WATERNOOD+ (RS, TS; runs ``WATERSTRESS.exe``
        first). Default is ``"GVGDS"``.
    seepage_threshold : float, optional
        Minimum seepage flux (mm/d) required for seepage-dependent targets.
        Default is 0.25.
    wwn_dir : str or Path, optional
        WWN installation directory. Resolved via :func:`get_wwn_dir` if None.
    version : str, optional
        WWN version tag. Default is ``"310"``.
    timeout : int or float, optional
        Timeout in seconds per executable. Default is 600.

    Returns
    -------
    xr.Dataset
        Dataset with WATERNOOD target realization (``Doelrealisatie_*``), target
        gap (``Doelgat_*``), and drought stress (``Droogtestress_DS``) rasters.
    """
    _check_windows()
    ws = Path(ws).resolve()
    wwn_dir = get_wwn_dir(wwn_dir=wwn_dir, version=version)

    area_dir = ws / "Input" / "Area"
    id_asc = area_dir / "ID.asc"
    if isinstance(nature_targets, xr.DataArray):
        write_asc(nature_targets, id_asc, fmt="%d")
    else:
        mg = read_asc(area_dir / "Modelgebied.asc")
        clip_national_raster(nature_targets, mg.attrs["extent"], id_asc)

    _write_nature_target_legend(legend, area_dir / "IDlegend.tab")

    write_scenario_file(
        ws,
        calc_type=calc_type,
        climate=climate,
        year=year,
        waternood_mode=mode,
        seepage_threshold=seepage_threshold,
    )

    if mode == "RSTS":
        _run_wwn_exe(
            "WATERSTRESS.exe", ws, wwn_dir=wwn_dir, version=version, timeout=timeout
        )

    _run_wwn_exe("WATERNOOD.exe", ws, wwn_dir=wwn_dir, version=version, timeout=timeout)
    return read_waternood_output(ws, calc_type=calc_type)


def _find_asc_case_insensitive(directory, stem):
    """Find ``<stem>.asc`` inside ``directory`` case-insensitively."""
    directory = Path(directory)
    if not directory.exists():
        return None
    target = f"{stem}.asc".lower()
    for p in directory.iterdir():
        if p.is_file() and p.name.lower() == target:
            return p
    return None


def read_probe_output(ws, calc_type="Reference", include_ecotopes=True):
    """Read PROBE output rasters from a WWN workspace into an ``xarray.Dataset``.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    calc_type : {"Reference", "Scenario"}, optional
        Output subfolder to read. Default is ``"Reference"``.
    include_ecotopes : bool, optional
        If True, also load the 33 ecotope group probability rasters
        (``A11``..``H67``). Default is True.

    Returns
    -------
    xr.Dataset
        Dataset containing the available PROBE output DataArrays.
    """
    out_dir = Path(ws) / "Output" / calc_type.lower()
    if not out_dir.exists():
        raise FileNotFoundError(f"PROBE output directory does not exist: {out_dir}")

    names = list(_PROBE_CORE_RASTERS)
    if include_ecotopes:
        names.extend(ECOTOOP_GROUPS.keys())

    data_vars = {}
    attrs = {}
    for name in names:
        fpath = _find_asc_case_insensitive(out_dir, name)
        if fpath is not None:
            da = read_asc(fpath, name=name)
            if name in ECOTOOP_GROUPS:
                da.attrs["description"] = ECOTOOP_GROUPS[name]
                da.attrs["units"] = "%"
            data_vars[name] = da
            if not attrs:
                attrs = {
                    "extent": da.attrs.get("extent"),
                    "cellsize": da.attrs.get("cellsize"),
                    "crs": da.attrs.get("crs"),
                    "calc_type": calc_type,
                }

    if not data_vars:
        raise FileNotFoundError(f"No PROBE output .asc files found in {out_dir}")

    return xr.Dataset(data_vars, attrs=attrs)


def read_waternood_output(ws, calc_type="Reference"):
    """Read WATERNOOD output rasters from a WWN workspace into an ``xarray.Dataset``.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    calc_type : {"Reference", "Scenario"}, optional
        Output subfolder to read. Default is ``"Reference"``.

    Returns
    -------
    xr.Dataset
        Dataset containing the available WATERNOOD output DataArrays.
    """
    out_dir = Path(ws) / "Output" / calc_type.lower()
    if not out_dir.exists():
        raise FileNotFoundError(f"WATERNOOD output directory does not exist: {out_dir}")

    data_vars = {}
    attrs = {}
    for name in _WATERNOOD_RASTERS:
        fpath = _find_asc_case_insensitive(out_dir, name)
        if fpath is not None:
            da = read_asc(fpath, name=name)
            data_vars[name] = da
            if not attrs:
                attrs = {
                    "extent": da.attrs.get("extent"),
                    "cellsize": da.attrs.get("cellsize"),
                    "crs": da.attrs.get("crs"),
                    "calc_type": calc_type,
                }

    if not data_vars:
        raise FileNotFoundError(f"No WATERNOOD output .asc files found in {out_dir}")

    return xr.Dataset(data_vars, attrs=attrs)


def read_difference_output(ws, include_ecotopes=True):
    """Read ``DeltaP`` difference rasters from a WWN workspace into an ``xr.Dataset``.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    include_ecotopes : bool, optional
        If True, also load ecotope probability change rasters (``dA11``..``dH67``).
        Default is True.

    Returns
    -------
    xr.Dataset
        Dataset containing difference rasters between Scenario and Reference.
    """
    ws = Path(ws)
    out_diff = ws / "Output" / "difference"
    in_diff = ws / "Input" / "difference"

    data_vars = {}
    attrs = {}

    out_names = list(_DIFFERENCE_OUTPUT_RASTERS)
    if include_ecotopes:
        out_names.extend([f"d{code}" for code in ECOTOOP_GROUPS])

    for name in out_names:
        fpath = _find_asc_case_insensitive(out_diff, name)
        if fpath is not None:
            da = read_asc(fpath, name=name)
            data_vars[name] = da
            if not attrs:
                attrs = {
                    "extent": da.attrs.get("extent"),
                    "cellsize": da.attrs.get("cellsize"),
                    "crs": da.attrs.get("crs"),
                }

    for name in _DIFFERENCE_INPUT_RASTERS:
        fpath = _find_asc_case_insensitive(in_diff, name)
        if fpath is not None:
            da = read_asc(fpath, name=name)
            data_vars[name] = da
            if not attrs:
                attrs = {
                    "extent": da.attrs.get("extent"),
                    "cellsize": da.attrs.get("cellsize"),
                    "crs": da.attrs.get("crs"),
                }

    if not data_vars:
        raise FileNotFoundError(
            f"No WWN difference .asc files found in {out_diff} or {in_diff}"
        )

    return xr.Dataset(data_vars, attrs=attrs)


def read_oppervlakten(ws, calc_type="Reference"):
    """Read the PROBE ``Oppervlakten.csv`` summary table into a ``pd.DataFrame``.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.
    calc_type : {"Reference", "Scenario"}, optional
        Output subfolder to read. Default is ``"Reference"``.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ecotope group code with conservation value, cell
        count, area (ha), and summed conservation value.
    """
    fpath = Path(ws) / "Output" / calc_type.lower() / "Oppervlakten.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"Oppervlakten.csv not found: {fpath}")

    lines = fpath.read_text(encoding="latin1").splitlines()
    # Find header or first numeric row (skip introductory comment lines)
    rows = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            try:
                nr = int(parts[0])
                code = parts[1]
                val = float(parts[2])
                ncells = int(parts[3])
                total_val = float(parts[4])
                rows.append(
                    {
                        "nr": nr,
                        "ecotoop": code,
                        "natuurwaarde": val,
                        "ncells": ncells,
                        "area_ha": ncells * (WWN_CELLSIZE**2) / 10000.0,
                        "sum_natuurwaarde": total_val,
                        "description": ECOTOOP_GROUPS.get(code, ""),
                    }
                )
            except ValueError:
                continue

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("ecotoop")
    return df


def read_kruistabel(ws):
    """Read the ``DeltaP`` transition matrix ``P_kruistabel.csv`` into a DataFrame.

    Parameters
    ----------
    ws : str or Path
        WWN project workspace directory.

    Returns
    -------
    pd.DataFrame
        Cross-tabulation DataFrame of ecotope group area changes and
        transitions between Reference and Scenario.
    """
    fpath = Path(ws) / "Output" / "difference" / "P_kruistabel.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"P_kruistabel.csv not found: {fpath}")

    lines = fpath.read_text(encoding="latin1").splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if "Before" in line and "After" in line:
            header_idx = i
            break

    if header_idx is None:
        return pd.read_csv(fpath, encoding="latin1", skipinitialspace=True)

    header = [c.strip() for c in lines[header_idx].split(",")]
    rows = []
    max_cols = len(header)
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if parts[0] in ECOTOOP_GROUPS:
            rows.append(parts)
            if len(parts) > max_cols:
                max_cols = len(parts)

    # DeltaP.exe appends an unnamed "Remain (%)" column on rows with Before > 0
    while len(header) < max_cols:
        header.append("Remain" if len(header) == max_cols - 1 else f"col_{len(header)}")

    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    df = pd.DataFrame(padded, columns=header)
    first_col = df.columns[0]
    df = df.set_index(first_col)
    df.index.name = "ecotoop"
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
