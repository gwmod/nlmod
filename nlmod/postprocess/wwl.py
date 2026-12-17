"""Post-processing utilities for Waterwijzer Landbouw (WWL).

This module provides a pure-Python interface to the official Waterwijzer Landbouw
(WWL) metamodel database REST API (v4.0.0), hosted by Wageningen Environmental
Research (https://waterwijzerlandbouw.wur.nl), as well as convenience workflows to
compute agricultural yield reductions directly on ``nlmod`` groundwater model outputs
(both parcel-level ``GeoDataFrame`` and grid-level ``xarray.Dataset`` workflows).
"""

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr

from ..dims.grid import gdf_to_grid, is_structured, is_vertex
from ..read import bofek as read_bofek
from ..util import gdf_intersection_join, tqdm, zonal_statistics

logger = logging.getLogger(__name__)

BASE_URL = "https://waterwijzerlandbouw.wur.nl"
API_BASE_URL = f"{BASE_URL}/api"
DEFAULT_VERSION = "4.0.0"

# Default economic parameters for forage crops (matching WWLtabel 5.0.0)
EURO_VEM = 0.167  # EUR / kVEM
EURO_DVE = 0.671  # EUR / kDVE

# KNMI meteorological stations supported by WWL v4.0.0 with RD (EPSG:28992) coordinates
WWL_STATIONS = {
    235: {"name": "De Kooy", "x": 114120.45, "y": 548739.43},
    260: {"name": "De Bilt", "x": 140565.15, "y": 456790.99},
    280: {"name": "Eelde", "x": 235169.22, "y": 571454.82},
    290: {"name": "Twenthe", "x": 257633.49, "y": 477183.22},
    310: {"name": "Vlissingen", "x": 30466.55, "y": 385105.15},
    380: {"name": "Maastricht", "x": 181352.35, "y": 324029.76},
}

# Supported BOFEK2020 soil cluster codes in WWL v4.0.0
VALID_SOIL_CODES = frozenset(
    list(range(1001, 1019))
    + list(range(2001, 2008))
    + list(range(3001, 3024))
    + list(range(4001, 4025))
    + list(range(5001, 5008))
)

# Guide crop information for WWL v4.0.0 (from WWLtabel 5.0.0)
CROP_INFO = pd.DataFrame(
    [
        (1, "gras (maaien)", np.nan, np.nan, "kgds ha-1", True),
        (5, "gras (beweiding)", np.nan, np.nan, "kgds ha-1", True),
        (6, "snijmais", np.nan, np.nan, "kgds ha-1", True),
        (7, "wintertarwe", 0.850, 0.190, "kgds ha-1", True),
        (8, "zomergerst", 0.850, 0.190, "kgds ha-1", True),
        (9, "consumptieaardappel", 0.215, 0.160, "kgds ha-1", True),
        (10, "zetmeelaardappel", 0.245, 0.070, "kgds ha-1", True),
        (11, "pootaardappel", 0.230, 0.300, "kgds ha-1", True),
        (12, "suikerbiet", 0.245, 0.056, "kgds ha-1", True),
        (13, "zaaiui", 0.130, 0.140, "kgds ha-1", True),
        (14, "prei", 1.000, 0.370, "kg ha-1", False),
        (15, "sla", 1.000, 0.210, "stuks ha-1", False),
        (16, "bloemkool", 1.000, 0.550, "stuks ha-1", False),
        (17, "spruitkool", 1.000, 0.400, "kg ha-1", False),
        (18, "winterpeen", 1.000, 0.160, "kg ha-1", False),
        (19, "sperzieboon", 1.000, 0.160, "kg ha-1", False),
        (20, "tulp", 1.000, 0.430, "stuks ha-1", True),
        (21, "lelie", 1.000, 0.850, "stuks ha-1", False),
        (22, "appelboom", 1.000, 0.735, "kg ha-1", True),
        (23, "laanboom", 1.000, 4570.0, "kg ha-1", True),
    ],
    columns=["crop_id", "name", "dm", "euro", "unit", "available_v4"],
).set_index("crop_id")

VALID_CROP_CODES_V4 = frozenset(CROP_INFO.index[CROP_INFO["available_v4"]])

# Climate and period mappings for WWL v4.0.0
CLIMATE_MAP = {"__": 0, "Hd": 1}
PERIOD_LIST = [str(y) for y in range(1991, 2021)] + ["1991-2020"]
PERIOD_MAP = {p: i + 1 for i, p in enumerate(PERIOD_LIST)}


def _build_brp_to_wwl():
    """Build official BRP gewascode to WWL guide crop lookup dictionary.

    Based on Appendix C.1 of the Waterwijzer Landbouw documentation
    (https://waterwijzerlandbouw.wur.nl/WWL-producten/_book/bijlage_C.html).
    """
    groups = {
        1: [
            265,
            266,
            333,
            334,
            370,
            372,
            383,
            516,
            1921,
            3501,
            3506,
            3512,
            3513,
            3516,
            3519,
            3522,
            3523,
            3805,
            3807,
        ],
        5: [331, 332, 336],
        6: [259, 316, 317, 814, 1935, 2032],
        7: [233, 235, 237, 314, 382],
        8: [234, 236, 238, 381, 666, 670, 2652, 3736],
        9: [2014],
        10: [2017, 2025],
        11: [2015, 2016],
        12: [256, 257, 2741, 2742],
        13: [262, 263, *range(1010, 1013), *range(1931, 1934)],
        14: [2749, 2750, *range(2799, 2803)],
        15: [2708, 2709, 2753, 2754, *range(2767, 2775)],
        16: [
            *range(2719, 2723),
            *range(2737, 2741),
            2745,
            2746,
            *range(2759, 2763),
            2775,
            2776,
            2789,
            2790,
            *range(2795, 2799),
        ],
        17: [2715, 2716, 2777, 2778],
        18: [1023, 1024, 1036, 2717, 2718, 2725, 2726, *range(2783, 2787)],
        19: [
            241,
            242,
            244,
            308,
            311,
            853,
            854,
            2723,
            2727,
            2747,
            2748,
            2751,
            2752,
            *range(2779, 2783),
        ],
        20: [
            970,
            971,
            976,
            977,
            982,
            983,
            985,
            986,
            994,
            995,
            999,
            1001,
            1003,
            1004,
            1007,
            1016,
            1017,
            3502,
        ],
        21: [
            964,
            965,
            967,
            968,
            973,
            974,
            979,
            980,
            988,
            989,
            991,
            992,
            997,
            998,
            1000,
            1002,
            1005,
            1006,
            2763,
        ],
        22: [*range(1077, 1080), *range(1095, 1099), 1870, 1872, 2328, 2628, 2645],
        23: [
            *range(794, 797),
            1067,
            1068,
            *range(1070, 1073),
            *range(1074, 1077),
            2626,
            2627,
        ],
    }
    lookup = {}
    for wwl_code, brp_codes in groups.items():
        for brp_code in brp_codes:
            lookup[brp_code] = wwl_code
    return lookup


# Official BRP -> WWL guide crop mapping (Appendix C.1)
BRP_TO_WWL = _build_brp_to_wwl()

# Official LGN -> WWL guide crop mapping (Appendix C.2)
LGN_TO_WWL = {
    1: 1,  # Agrarisch gras -> Gras (maaien)
    2: 6,  # Mais -> Snijmais
    3: 9,  # Aardappelen -> Consumptieaardappel
    4: 12,  # Bieten -> Suikerbiet
    5: 8,  # Granen -> Zomergerst
    6: 13,  # Overige gewassen -> Zaaiui
    9: 22,  # Boomgaarden -> Appelboom
    10: 20,  # Bloembollen -> Tulp
    61: 23,  # Boomkwekerijen -> Laanboom
    62: 22,  # Fruitkwekerijen -> Appelboom
}

# Official NHI land use -> WWL guide crop mapping (Appendix C.3)
NHI_TO_WWL = {
    1: 1,  # Gras -> Gras (maaien)
    2: 6,  # Mais -> Snijmais
    3: 9,  # Aardappelen -> Consumptieaardappel
    4: 12,  # Bieten -> Suikerbiet
    5: 8,  # Granen -> Zomergerst
    6: 13,  # Overige landbouwgewassen -> Zaaiui
    7: 23,  # Boomteelt -> Laanboom
    9: 22,  # Boomgaard -> Appelboom
    10: 20,  # Bollen -> Tulp
    21: 22,  # Fruitkwekerijen -> Appelboom
}

_UNIT_FACTORS = {
    "cm-mv": 1.0,
    "m-mv": 100.0,
    "cm+mv": -1.0,
    "m+mv": -100.0,
}

_RESULT_COLUMNS = [
    "hrvpotbio",
    "hrvpotvem",
    "hrvpotdve",
    "hrvpoteur",
    "irrig",
    "dmgtot",
    "dmgind",
    "dmgdir",
    "dmgdry",
    "dmgwet",
    "dmgeur",
]

_PI95_MAP = {
    "pi95tot": ("dmgtot_min", "dmgtot_max"),
    "pi95ind": ("dmgind_min", "dmgind_max"),
    "pi95dir": ("dmgdir_min", "dmgdir_max"),
    "pi95dry": ("dmgdry_min", "dmgdry_max"),
    "pi95wet": ("dmgwet_min", "dmgwet_max"),
}


def get_versions(timeout=30, session=None):
    """Retrieve available WWL database versions from the WUR API.

    Parameters
    ----------
    timeout : int or float, optional
        Request timeout in seconds. Default is 30.
    session : requests.Session, optional
        Optional requests session.

    Returns
    -------
    list of str
        Available database versions (e.g. ``["v4.0.0"]``).
    """
    client = session or requests
    r = client.get(f"{API_BASE_URL}/versions.php", timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        return list(data.values())
    return list(data)


def get_info(version=DEFAULT_VERSION, timeout=30, session=None):
    """Retrieve metadata and lookup tables from the WWL REST API.

    Parameters
    ----------
    version : str, optional
        WWL database version (e.g. ``"4.0.0"``). Default is ``"4.0.0"``.
    timeout : int or float, optional
        Request timeout in seconds. Default is 30.
    session : requests.Session, optional
        Optional requests session.

    Returns
    -------
    dict
        JSON dictionary containing ``"header"`` and ``"description"`` keys with
        supported ``crop``, ``irrigation``, ``soil``, ``meteo``, ``climate``,
        and ``period`` mappings.
    """
    ver = version if version.startswith("v") else f"v{version}"
    client = session or requests
    r = client.get(f"{API_BASE_URL}/{ver}/info.php", timeout=timeout)
    r.raise_for_status()
    return r.json()


def get_nearest_station(extent_or_ds):
    """Find the nearest WWL KNMI meteorological station for a model or extent.

    Parameters
    ----------
    extent_or_ds : xr.Dataset, gpd.GeoDataFrame, or sequence of 4 floats
        An ``nlmod`` model dataset, a ``GeoDataFrame``, or an extent
        ``[xmin, xmax, ymin, ymax]`` in RD coordinates (EPSG:28992).

    Returns
    -------
    int
        KNMI station code (one of 235, 260, 280, 290, 310, 380).
    """
    if isinstance(extent_or_ds, xr.Dataset):
        if "extent" in extent_or_ds.attrs:
            extent = extent_or_ds.attrs["extent"]
        else:
            extent = [
                float(extent_or_ds["x"].min()),
                float(extent_or_ds["x"].max()),
                float(extent_or_ds["y"].min()),
                float(extent_or_ds["y"].max()),
            ]
        xmid = 0.5 * (extent[0] + extent[1])
        ymid = 0.5 * (extent[2] + extent[3])
    elif isinstance(extent_or_ds, gpd.GeoDataFrame):
        xmin, ymin, xmax, ymax = extent_or_ds.total_bounds
        xmid = 0.5 * (xmin + xmax)
        ymid = 0.5 * (ymin + ymax)
    else:
        extent = list(extent_or_ds)
        if len(extent) == 2:
            xmid, ymid = float(extent[0]), float(extent[1])
        elif len(extent) == 4:
            xmid = 0.5 * (extent[0] + extent[1])
            ymid = 0.5 * (extent[2] + extent[3])
        else:
            raise ValueError(
                "extent_or_ds must be an xr.Dataset, GeoDataFrame, (x, y), "
                "or [xmin, xmax, ymin, ymax]."
            )

    best_stn = min(
        WWL_STATIONS,
        key=lambda stn: (
            (WWL_STATIONS[stn]["x"] - xmid) ** 2 + (WWL_STATIONS[stn]["y"] - ymid) ** 2
        ),
    )
    return int(best_stn)


def _compute_hrvpoteur(
    crop_ids,
    hrvpotbio,
    hrvpotvem,
    hrvpotdve,
    euro_vem=EURO_VEM,
    euro_dve=EURO_DVE,
    crop_prices=None,
):
    """Compute potential economic yield (EUR/ha) matching WWLtabel 5.0.0."""
    crop_info = CROP_INFO.copy()
    if crop_prices:
        for key, price in crop_prices.items():
            if isinstance(key, int) and key in crop_info.index:
                crop_info.loc[key, "euro"] = float(price)
            elif isinstance(key, str):
                match = crop_info.index[crop_info["name"].str.lower() == key.lower()]
                if len(match) > 0:
                    crop_info.loc[match, "euro"] = float(price)

    crop_ids = pd.Series(crop_ids).astype(int).to_numpy()
    bio = pd.to_numeric(hrvpotbio, errors="coerce").to_numpy(dtype=float)
    vem = pd.to_numeric(hrvpotvem, errors="coerce").to_numpy(dtype=float)
    dve = pd.to_numeric(hrvpotdve, errors="coerce").to_numpy(dtype=float)

    out = np.full(len(crop_ids), np.nan, dtype=float)
    for cid in np.unique(crop_ids):
        if cid not in crop_info.index:
            continue
        mask = crop_ids == cid
        euro = crop_info.loc[cid, "euro"]
        dm = crop_info.loc[cid, "dm"]
        if pd.isna(euro):
            # Forage crops (grass, silage maize)
            out[mask] = vem[mask] * euro_vem + dve[mask] * euro_dve
        else:
            out[mask] = bio[mask] / dm * euro
    return out


def _normalize_column_name(df, candidates, required=True):
    """Find the first matching column name (case-insensitive) in a DataFrame."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise ValueError(
            f"Missing required column. Expected one of {candidates}, "
            f"found {list(df.columns)}."
        )
    return None


def _parse_api_response(records, include_minmax=False):
    """Parse JSON records returned by the WWL v4.0.0 API into a DataFrame."""
    df_res = pd.DataFrame(records)

    numeric_cols = [
        "hrvpotbio",
        "hrvpotvem",
        "hrvpotdve",
        "irrig",
        "dmgtot",
        "dmgind",
        "dmgdir",
        "dmgdry",
        "dmgwet",
    ]
    out = pd.DataFrame(index=df_res.index)
    for col in numeric_cols:
        if col in df_res.columns:
            out[col] = pd.to_numeric(df_res[col], errors="coerce")
        else:
            out[col] = np.nan

    if include_minmax:
        for api_col, (col_min, col_max) in _PI95_MAP.items():
            if api_col in df_res.columns:
                vals = df_res[api_col].tolist()
                mins = []
                maxs = []
                for v in vals:
                    if isinstance(v, (list, tuple)) and len(v) == 2:
                        mins.append(pd.to_numeric(v[0], errors="coerce"))
                        maxs.append(pd.to_numeric(v[1], errors="coerce"))
                    else:
                        mins.append(np.nan)
                        maxs.append(np.nan)
                out[col_min] = np.asarray(mins, dtype=float)
                out[col_max] = np.asarray(maxs, dtype=float)
            else:
                out[col_min] = np.nan
                out[col_max] = np.nan

    return out


def query_wwl(
    df,
    version=DEFAULT_VERSION,
    climate="__",
    period="1991-2020",
    unit="m-mv",
    station=260,
    irrigatie=0,
    chunk_size=10000,
    euro_vem=EURO_VEM,
    euro_dve=EURO_DVE,
    crop_prices=None,
    include_minmax=False,
    deduplicate=True,
    round_gxg_cm=None,
    timeout=120,
    session=None,
    silent=False,
):
    """Query the Waterwijzer Landbouw (WWL) v4.0.0 REST API for a table of plots.

    This function communicates directly with the official WUR WWL database API
    (``https://waterwijzerlandbouw.wur.nl/api/v4.0.0/query-wdb.php``) without
    requiring an R installation.

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Input table with one row per plot or grid cell. Required columns (case-
        insensitive aliases supported):

        - soil: ``"bodem"`` or ``"soil_id"`` (BOFEK2020 cluster code, e.g. 3015)
        - crop: ``"wwl_gewas"``, ``"gewas"`` (numeric), or ``"crop_id"``
        - ``"ghg"``: Mean Highest Groundwater level (in ``unit``)
        - ``"glg"``: Mean Lowest Groundwater level (in ``unit``)

        Optional columns (override defaults if present):

        - ``"station"`` or ``"meteo_id"`` (KNMI station code)
        - ``"irrigatie"`` or ``"irrigation_id"`` (0 = no, 1 = yes)
    version : str, optional
        WWL database version. Currently only ``"4.0.0"`` is supported via the
        direct v4 REST API. Default is ``"4.0.0"``.
    climate : str, optional
        Climate scenario: ``"__"`` (historical 1991-2020) or ``"Hd"`` (KNMI'23
        high emissions dry 2100 scenario). Default is ``"__"``.
    period : str or int, optional
        Response period: ``"1991-2020"`` (30-year mean) or a single year
        ``"1991"`` .. ``"2020"``. Default is ``"1991-2020"``.
    unit : str, optional
        Unit of ``ghg`` and ``glg`` in ``df``. One of ``"m-mv"``, ``"m+mv"``,
        ``"cm-mv"``, or ``"cm+mv"``. Default is ``"m-mv"``.
    station : int, optional
        Default KNMI station code used when ``df`` has no ``station`` column.
        Must be one of 235, 260, 280, 290, 310, or 380. Default is 260 (De Bilt).
    irrigatie : int, optional
        Default irrigation flag (0 = no irrigation, 1 = irrigation) used when
        ``df`` has no ``irrigatie`` column. Default is 0.
    chunk_size : int, optional
        Maximum number of queries sent per HTTP POST request. Default is 10000.
    euro_vem : float, optional
        Price per kVEM in EUR for forage crops. Default is 0.167.
    euro_dve : float, optional
        Price per kDVE in EUR for forage crops. Default is 0.671.
    crop_prices : dict, optional
        Optional mapping of ``crop_id`` (int) or crop name (str) to price in EUR
        to override default economic crop prices in ``CROP_INFO``.
    include_minmax : bool, optional
        If True, also include the 95% prediction interval lower/upper bounds
        (``dmgtot_min``, ``dmgtot_max``, etc.). Default is False.
    deduplicate : bool, optional
        If True, deduplicate identical API query rows before posting and map
        results back. This can dramatically speed up large grids. Default is True.
    round_gxg_cm : int or None, optional
        If an integer (e.g. 0 or 1), round GHG and GLG (in cm-mv) to this many
        decimal places before querying (increases deduplication on large grids).
        Default is None (no rounding).
    timeout : int or float, optional
        HTTP request timeout in seconds per chunk. Default is 120.
    session : requests.Session, optional
        Optional ``requests.Session`` for connection pooling or testing.
    silent : bool, optional
        If True, suppress the progress bar. Default is False.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to ``df.index`` containing WWL output columns:
        ``hrvpotbio``, ``hrvpotvem``, ``hrvpotdve``, ``hrvpoteur``, ``irrig``,
        ``dmgtot``, ``dmgind``, ``dmgdir``, ``dmgdry``, ``dmgwet``, ``dmgeur``,
        and (if ``include_minmax=True``) the ``*_min`` / ``*_max`` columns.
        Rows with invalid or missing inputs receive ``NaN``.
    """
    ver_clean = version.lstrip("v")
    if ver_clean != "4.0.0":
        raise ValueError(
            f"Unsupported WWL database version '{version}'. "
            "The WWL v4 REST API supports version '4.0.0'."
        )

    if climate not in CLIMATE_MAP:
        raise ValueError(
            f"Invalid climate '{climate}'. Must be one of {list(CLIMATE_MAP)}."
        )
    climate_id = CLIMATE_MAP[climate]

    period_str = str(period)
    if period_str not in PERIOD_MAP:
        raise ValueError(
            f"Invalid period '{period}'. Must be '1991-2020' or a year in 1991..2020."
        )
    period_id = PERIOD_MAP[period_str]

    unit_lower = unit.lower()
    if unit_lower not in _UNIT_FACTORS:
        raise ValueError(
            f"Invalid unit '{unit}'. Must be one of {list(_UNIT_FACTORS)}."
        )
    factor = _UNIT_FACTORS[unit_lower]

    out_cols = list(_RESULT_COLUMNS)
    if include_minmax:
        for col_min, col_max in _PI95_MAP.values():
            out_cols.extend([col_min, col_max])

    result = pd.DataFrame(np.nan, index=df.index, columns=out_cols, dtype=float)
    if len(df) == 0:
        return result

    # Locate input columns
    col_soil = _normalize_column_name(df, ["bodem", "soil_id", "bofek", "BOFEK2020"])
    # Prefer wwl_gewas / crop_id over gewas because BRP has a string 'gewas' column
    col_crop = _normalize_column_name(
        df, ["wwl_gewas", "crop_id", "gewas"], required=True
    )
    if col_crop.lower() == "gewas" and not pd.api.types.is_numeric_dtype(df[col_crop]):
        # Try converting; if values are BRP crop name strings, raise a clear error
        converted = pd.to_numeric(df[col_crop], errors="coerce")
        if converted.isna().all() and df[col_crop].notna().any():
            raise ValueError(
                f"Column '{col_crop}' contains non-numeric values. "
                "Please map crops to WWL guide crop IDs first (for example using "
                "nlmod.postprocess.wwl.add_gewas_from_brp)."
            )

    col_ghg = _normalize_column_name(df, ["ghg"])
    col_glg = _normalize_column_name(df, ["glg"])
    col_stn = _normalize_column_name(df, ["station", "meteo_id"], required=False)
    col_irr = _normalize_column_name(df, ["irrigatie", "irrigation_id"], required=False)

    soil_s = pd.to_numeric(df[col_soil], errors="coerce")
    crop_s = pd.to_numeric(df[col_crop], errors="coerce")
    ghg_cm = pd.to_numeric(df[col_ghg], errors="coerce") * factor
    glg_cm = pd.to_numeric(df[col_glg], errors="coerce") * factor

    if col_stn is not None:
        stn_s = pd.to_numeric(df[col_stn], errors="coerce")
    else:
        stn_s = pd.Series(station, index=df.index, dtype=float)

    if col_irr is not None:
        irr_s = pd.to_numeric(df[col_irr], errors="coerce")
    else:
        irr_s = pd.Series(irrigatie, index=df.index, dtype=float)

    # Validate inputs (matching WWLtabel check_input logic)
    valid = (
        soil_s.notna()
        & crop_s.notna()
        & ghg_cm.notna()
        & glg_cm.notna()
        & stn_s.notna()
        & irr_s.notna()
    )

    bad_soil = valid & ~soil_s.isin(VALID_SOIL_CODES)
    if bad_soil.any():
        bad_vals = sorted(soil_s[bad_soil].dropna().astype(int).unique().tolist())[:5]
        logger.warning(
            f"Skipping {int(bad_soil.sum())} rows with unsupported BOFEK2020 soil "
            f"codes (examples: {bad_vals})."
        )
        valid &= ~bad_soil

    bad_crop = valid & ~crop_s.isin(VALID_CROP_CODES_V4)
    if bad_crop.any():
        bad_vals = sorted(crop_s[bad_crop].dropna().astype(int).unique().tolist())[:5]
        logger.warning(
            f"Skipping {int(bad_crop.sum())} rows with crop codes unsupported in "
            f"WWL v4.0.0 (examples: {bad_vals}). Supported crop codes: "
            f"{sorted(VALID_CROP_CODES_V4)}."
        )
        valid &= ~bad_crop

    bad_stn = valid & ~stn_s.isin(WWL_STATIONS)
    if bad_stn.any():
        bad_vals = sorted(stn_s[bad_stn].dropna().astype(int).unique().tolist())[:5]
        logger.warning(
            f"Skipping {int(bad_stn.sum())} rows with unsupported KNMI station codes "
            f"(examples: {bad_vals}). Supported stations: {sorted(WWL_STATIONS)}."
        )
        valid &= ~bad_stn

    bad_irr = valid & ~irr_s.isin([0, 1])
    if bad_irr.any():
        logger.warning(
            f"Skipping {int(bad_irr.sum())} rows with invalid irrigatie values "
            "(expected 0 or 1)."
        )
        valid &= ~bad_irr

    bad_order = valid & (ghg_cm > glg_cm)
    if bad_order.any():
        logger.warning(
            f"Skipping {int(bad_order.sum())} rows where GHG is deeper than GLG "
            "(GHG > GLG in cm-mv)."
        )
        valid &= ~bad_order

    if not valid.any():
        logger.warning("No valid rows left to query WWL API; returning NaN DataFrame.")
        return result

    # Clamp groundwater levels to [0, 400] cm-mv (matching WWLtabel 5.0.0)
    ghg_valid = ghg_cm[valid].clip(0.0, 400.0)
    glg_valid = glg_cm[valid].clip(0.0, 400.0)
    if round_gxg_cm is not None:
        ghg_valid = ghg_valid.round(round_gxg_cm)
        glg_valid = glg_valid.round(round_gxg_cm)

    query_df = pd.DataFrame(
        {
            "crop_id": crop_s[valid].astype(int).to_numpy(),
            "irrigation_id": irr_s[valid].astype(int).to_numpy(),
            "soil_id": soil_s[valid].astype(int).to_numpy(),
            "meteo_id": stn_s[valid].astype(int).to_numpy(),
            "climate_id": climate_id,
            "period_id": period_id,
            "ghg": ghg_valid.to_numpy(dtype=float),
            "glg": glg_valid.to_numpy(dtype=float),
        }
    )

    if deduplicate:
        unique_df = query_df.drop_duplicates().reset_index(drop=True)
        # Map each row in query_df back to unique_df index
        unique_df["_uid"] = np.arange(len(unique_df))
        merged_idx = query_df.merge(
            unique_df, on=list(query_df.columns), how="left", sort=False
        )["_uid"].to_numpy()
        send_df = unique_df.drop(columns=["_uid"])
        if len(send_df) < len(query_df):
            logger.info(
                f"Deduplicated {len(query_df)} WWL queries to {len(send_df)} unique "
                "queries."
            )
    else:
        send_df = query_df
        merged_idx = None

    url = f"{API_BASE_URL}/v{ver_clean}/query-wdb.php"
    client = session or requests.Session()
    close_session = session is None

    n_rows = len(send_df)
    n_chunks = (n_rows + chunk_size - 1) // chunk_size
    parts = []

    try:
        iterator = range(0, n_rows, chunk_size)
        if n_chunks > 1 and not silent:
            iterator = tqdm(iterator, total=n_chunks, desc="Querying WWL API")
        for start in iterator:
            chunk = send_df.iloc[start : start + chunk_size]
            payload = chunk.to_dict(orient="records")
            resp = client.post(
                url,
                data={"queries": json.dumps(payload)},
                timeout=timeout,
            )
            resp.raise_for_status()
            records = resp.json()
            if not isinstance(records, list) or len(records) != len(chunk):
                raise RuntimeError(
                    f"Unexpected WWL API response (expected {len(chunk)} records, "
                    f"got {type(records).__name__} of length "
                    f"{len(records) if isinstance(records, list) else 'N/A'})."
                )
            parts.append(_parse_api_response(records, include_minmax=include_minmax))
    finally:
        if close_session:
            client.close()

    res_unique = pd.concat(parts, ignore_index=True)

    # Compute economic potential yield (EUR/ha) and total damage (EUR/ha)
    res_unique["hrvpoteur"] = _compute_hrvpoteur(
        send_df["crop_id"],
        res_unique["hrvpotbio"],
        res_unique["hrvpotvem"],
        res_unique["hrvpotdve"],
        euro_vem=euro_vem,
        euro_dve=euro_dve,
        crop_prices=crop_prices,
    )
    res_unique["dmgeur"] = res_unique["hrvpoteur"] * res_unique["dmgtot"] / 100.0

    # Round to 2 decimals like WWLtabel
    res_unique = res_unique.round(2)

    if merged_idx is not None:
        res_valid = res_unique.iloc[merged_idx].reset_index(drop=True)
    else:
        res_valid = res_unique

    valid_positions = np.flatnonzero(valid.to_numpy())
    for col in out_cols:
        result.iloc[valid_positions, result.columns.get_loc(col)] = res_valid[
            col
        ].to_numpy()

    return result


def add_gewas_from_brp(
    brp,
    lookup=None,
    wwl_column="wwl_gewas",
    brp_column="gewascode",
    only_supported_v4=True,
):
    """Map BRP crop codes to Waterwijzer Landbouw (WWL) guide crop IDs.

    Uses the official BRP-to-WWL lookup table from Appendix C.1 of the WWL
    documentation (``BRP_TO_WWL``).

    Parameters
    ----------
    brp : gpd.GeoDataFrame or pd.DataFrame
        Table containing BRP parcels with a ``brp_column`` column.
    lookup : dict or pd.Series, optional
        Custom mapping from BRP crop code (int) to WWL guide crop ID (int).
        Defaults to ``BRP_TO_WWL``.
    wwl_column : str, optional
        Output column name to store the WWL crop IDs. Default is ``"wwl_gewas"``
        (avoiding overwriting the BRP string ``"gewas"`` column).
    brp_column : str, optional
        Name of the BRP crop code column in ``brp``. Default is ``"gewascode"``.
    only_supported_v4 : bool, optional
        If True, set WWL crop IDs that are not yet present in the WWL v4.0.0
        database (codes 14-19 and 21) to ``NaN``. Default is True.

    Returns
    -------
    gpd.GeoDataFrame or pd.DataFrame
        Copy of ``brp`` with ``wwl_column`` added.
    """
    if lookup is None:
        lookup = BRP_TO_WWL
    elif isinstance(lookup, pd.Series):
        lookup = lookup.to_dict()

    out = brp.copy()
    codes = pd.to_numeric(out[brp_column], errors="coerce")
    mapped = codes.map(lookup)
    if only_supported_v4:
        mapped = mapped.where(mapped.isin(VALID_CROP_CODES_V4))
    out[wwl_column] = mapped.astype("Int64")
    return out


def add_gewas_from_lgn(lgn, lookup=None, only_supported_v4=True):
    """Map an LGN land-use DataArray to WWL guide crop IDs.

    Uses the official LGN-to-WWL lookup table from Appendix C.2 of the WWL
    documentation (``LGN_TO_WWL``).

    Parameters
    ----------
    lgn : xr.DataArray
        DataArray containing LGN land-use codes.
    lookup : dict, optional
        Custom mapping from LGN code to WWL crop ID. Defaults to ``LGN_TO_WWL``.
    only_supported_v4 : bool, optional
        If True, only retain crop IDs supported in WWL v4.0.0. Default is True.

    Returns
    -------
    xr.DataArray
        Float DataArray of WWL guide crop IDs with ``NaN`` for non-agricultural
        or unmapped cells.
    """
    if lookup is None:
        lookup = LGN_TO_WWL

    arr = lgn.values
    out = np.full(arr.shape, np.nan, dtype=float)
    for lgn_code, wwl_code in lookup.items():
        if only_supported_v4 and wwl_code not in VALID_CROP_CODES_V4:
            continue
        out[arr == lgn_code] = float(wwl_code)

    return xr.DataArray(
        out,
        coords=lgn.coords,
        dims=lgn.dims,
        name="wwl_gewas",
        attrs={"description": "WWL guide crop code derived from LGN"},
    )


def add_bofek_to_gdf(
    gdf,
    bofek_gdf=None,
    dirname=None,
    column="bodem",
    bofek_column="BOFEK2020",
    min_total_overlap=0.0,
    silent=False,
):
    """Add dominant BOFEK2020 soil cluster code to a GeoDataFrame.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Target polygons (e.g. BRP parcels intersected with a model grid).
    bofek_gdf : gpd.GeoDataFrame, optional
        Pre-loaded BOFEK2020 GeoDataFrame (e.g. from
        ``nlmod.read.bofek.download_bofek_gdf``). If None, BOFEK2020 is
        downloaded automatically for the bounds of ``gdf``.
    dirname : str or Path, optional
        Directory for caching/unpacking BOFEK2020 when downloading. Required if
        ``bofek_gdf`` is None.
    column : str, optional
        Column name to store the BOFEK2020 code in ``gdf``. Default is ``"bodem"``.
    bofek_column : str, optional
        Source column name in ``bofek_gdf``. Default is ``"BOFEK2020"``.
    min_total_overlap : float, optional
        Minimum area overlap fraction required to assign a soil code.
        Default is 0.0.
    silent : bool, optional
        If True, suppress progress bar. Default is False.

    Returns
    -------
    gpd.GeoDataFrame
        Copy of ``gdf`` with ``column`` added.
    """
    if bofek_gdf is None:
        if dirname is None:
            raise ValueError(
                "Please supply either 'bofek_gdf' or 'dirname' to download BOFEK2020."
            )
        xmin, ymin, xmax, ymax = gdf.total_bounds
        bofek_gdf = read_bofek.download_bofek_gdf(
            [xmin, xmax, ymin, ymax], dirname=dirname
        )

    src = bofek_gdf[[bofek_column, bofek_gdf.geometry.name]].copy()
    src = src.rename(columns={bofek_column: column})
    if not src.index.is_unique:
        src = src.reset_index(drop=True)

    target = gdf.copy()
    orig_index = target.index
    if not orig_index.is_unique:
        target = target.reset_index(drop=True)
    if column in target.columns:
        target = target.drop(columns=[column])

    out = gdf_intersection_join(
        src,
        target,
        columns=[column],
        desc="Adding BOFEK2020 soil codes",
        silent=silent,
        min_total_overlap=min_total_overlap,
    )
    out.index = orig_index
    return out


def _sample_da_at_cellids(da, cellids, ds):
    """Sample a 2D structured or 1D vertex DataArray at flopy GridIntersect cellids."""
    if is_vertex(ds):
        idx = np.asarray([int(c) for c in cellids], dtype=int)
        return da.values[idx]
    if is_structured(ds):
        rows = np.asarray([int(c[0]) for c in cellids], dtype=int)
        cols = np.asarray([int(c[1]) for c in cellids], dtype=int)
        return da.values[rows, cols]
    raise ValueError(f"Unsupported gridtype: {ds.attrs.get('gridtype')}")


def _extract_gxg_2d(gxg, var, ds):
    """Extract a 2D (y, x) or 1D (icell2d) DataArray from a GxG Dataset."""
    da = gxg[var]
    if "layer" in da.dims:
        logger.info(
            f"GxG variable '{var}' has a 'layer' dimension; selecting first layer "
            f"('{da.layer.values[0]}')."
        )
        da = da.isel(layer=0)
    expected_dims = ("icell2d",) if is_vertex(ds) else ("y", "x")
    if da.dims != expected_dims:
        da = da.transpose(*expected_dims)
    return da


def add_gxg_to_gdf(
    gdf,
    ds,
    gxg,
    ahn=None,
    surface_level=None,
    surface_level_column="ahn",
    surface_level_stat="mean",
    engine="geocube",
    below_surfacelevel=False,
):
    """Add GHG and GLG (in m below surface level) to a grid-intersected GeoDataFrame.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        GeoDataFrame containing a ``"cellid"`` column (as produced by
        ``nlmod.dims.grid.gdf_to_grid``).
    ds : xr.Dataset
        Model dataset (structured or vertex grid).
    gxg : xr.Dataset
        Dataset with ``"ghg"`` and ``"glg"`` DataArrays (e.g. from
        ``nlmod.gwf.output.calculate_gxg``).
    ahn : xr.DataArray, optional
        High-resolution surface elevation raster (e.g. AHN in m NAP). When
        provided, zonal statistics (``surface_level_stat``) are computed per
        geometry and used to convert heads in m NAP to depth in m-mv.
    surface_level : xr.DataArray, optional
        Model-grid surface elevation DataArray (in m NAP) used when ``ahn`` is
        None and ``below_surfacelevel`` is False. If both ``ahn`` and
        ``surface_level`` are None, ``ds["top"]`` is used.
    surface_level_column : str, optional
        Column name used to store the derived surface elevation (m NAP).
        Default is ``"ahn"``.
    surface_level_stat : str, optional
        Zonal statistic passed to ``nlmod.util.zonal_statistics`` when ``ahn``
        is supplied. Default is ``"mean"``.
    engine : str, optional
        Zonal statistics engine (``"geocube"`` or ``"rasterstats"``).
        Default is ``"geocube"``.
    below_surfacelevel : bool, optional
        Set to True if ``gxg["ghg"]`` and ``gxg["glg"]`` are already in m below
        surface level (m-mv). Default is False (heads in m NAP).

    Returns
    -------
    gpd.GeoDataFrame
        Copy of ``gdf`` with ``"ghg"`` and ``"glg"`` columns (in m-mv), and
        ``surface_level_column`` (when ``below_surfacelevel=False``).
    """
    if "cellid" not in gdf.columns:
        raise ValueError(
            "GeoDataFrame must contain a 'cellid' column. Use "
            "nlmod.dims.grid.gdf_to_grid(gdf, ds) first."
        )

    out = gdf.copy()
    ghg_da = _extract_gxg_2d(gxg, "ghg", ds)
    glg_da = _extract_gxg_2d(gxg, "glg", ds)

    ghg_vals = _sample_da_at_cellids(ghg_da, out["cellid"], ds).astype(float)
    glg_vals = _sample_da_at_cellids(glg_da, out["cellid"], ds).astype(float)

    if below_surfacelevel:
        out["ghg"] = ghg_vals
        out["glg"] = glg_vals
    else:
        if ahn is not None:
            out = zonal_statistics(
                out,
                ahn,
                columns=surface_level_column,
                engine=engine,
                statistics=surface_level_stat,
                add_to_gdf=True,
            )
            mv = out[surface_level_column].to_numpy(dtype=float)
        else:
            if surface_level is None:
                if "top" not in ds:
                    raise ValueError(
                        "Provide 'ahn' or 'surface_level', or ensure ds['top'] exists."
                    )
                surface_level = ds["top"]
            mv = _sample_da_at_cellids(surface_level, out["cellid"], ds).astype(float)
            out[surface_level_column] = mv

        out["ghg"] = mv - ghg_vals
        out["glg"] = mv - glg_vals

    return out


def calculate_crop_damage_gdf(
    gdf,
    ds,
    gxg,
    bofek_gdf=None,
    ahn=None,
    surface_level=None,
    station=None,
    irrigatie=0,
    dirname=None,
    below_surfacelevel=False,
    surface_level_stat="mean",
    engine="geocube",
    aggregate_per_parcel=False,
    silent=False,
    **kwargs,
):
    """Calculate WWL crop yield reductions on agricultural parcels (GeoDataFrame).

    Intersects ``gdf`` (e.g. BRP parcels) with the ``nlmod`` model grid, attaches
    BOFEK2020 soil codes, surface elevation, and GHG/GLG depths (m-mv), queries
    the WWL v4.0.0 REST API, and returns the resulting GeoDataFrame.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Agricultural parcel polygons. Must contain a WWL crop code column
        (``"wwl_gewas"``, ``"crop_id"``, or numeric ``"gewas"``) or a BRP
        ``"gewascode"`` column (which is mapped automatically via
        ``add_gewas_from_brp``).
    ds : xr.Dataset
        Model dataset (structured or vertex grid).
    gxg : xr.Dataset
        Dataset containing ``"ghg"`` and ``"glg"`` DataArrays (from
        ``nlmod.gwf.output.calculate_gxg``).
    bofek_gdf : gpd.GeoDataFrame, optional
        BOFEK2020 soil polygons. If None, downloaded using ``dirname``.
    ahn : xr.DataArray, optional
        Surface elevation raster (m NAP) for parcel-level elevation statistics.
        If None, ``surface_level`` or ``ds["top"]`` is used.
    surface_level : xr.DataArray, optional
        Model-grid surface elevation (m NAP) used if ``ahn`` is None.
    station : int, optional
        KNMI station code (235, 260, 280, 290, 310, 380). If None, the nearest
        station to ``ds`` is chosen automatically.
    irrigatie : int or str, optional
        Irrigation flag (0 or 1) or column name already present in ``gdf``.
        Default is 0.
    dirname : str or Path, optional
        Directory for BOFEK2020 download if ``bofek_gdf`` is None. Defaults to
        ``ds.attrs.get("model_ws")``.
    below_surfacelevel : bool, optional
        If True, ``gxg`` values are already in m-mv. Default is False (m NAP).
    surface_level_stat : str, optional
        Zonal statistic for ``ahn``. Default is ``"mean"``.
    engine : str, optional
        Zonal statistics engine (``"geocube"`` or ``"rasterstats"``).
        Default is ``"geocube"``.
    aggregate_per_parcel : bool, optional
        If True, aggregate the cell-intersected WWL results back to the original
        parcels in ``gdf`` using area-weighted averages. Default is False
        (returns the grid-intersected polygons).
    silent : bool, optional
        If True, suppress progress bars. Default is False.
    **kwargs
        Additional keyword arguments forwarded to :func:`query_wwl` (e.g.
        ``climate``, ``period``, ``include_minmax``, ``crop_prices``).

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with WWL input and output columns (``dmgtot``, ``dmgdry``,
        ``dmgwet``, ``dmgind``, ``dmgdir``, ``irrig``, ``hrvpotbio``,
        ``hrvpoteur``, ``dmgeur``, etc.).
    """
    gdf_work = gdf.copy()

    # Auto-map BRP gewascode if no WWL crop column is present yet
    has_wwl_crop = any(
        c.lower() in ("wwl_gewas", "crop_id") for c in gdf_work.columns
    ) or (
        "gewas" in gdf_work.columns and pd.api.types.is_numeric_dtype(gdf_work["gewas"])
    )
    if not has_wwl_crop:
        if "gewascode" in gdf_work.columns:
            gdf_work = add_gewas_from_brp(gdf_work)
        else:
            raise ValueError(
                "gdf must contain a 'wwl_gewas' / 'crop_id' column (or a BRP "
                "'gewascode' column to map automatically)."
            )

    if not gdf_work.index.is_unique:
        gdf_work = gdf_work.reset_index(drop=True)

    # Preserve original parcel ID for optional aggregation
    parcel_id_col = "_nlmod_parcel_id"
    gdf_work[parcel_id_col] = gdf_work.index

    gdfg = gdf_to_grid(gdf_work, ds, silent=silent)
    if len(gdfg) == 0:
        logger.warning("No parcels intersect the model grid.")
        return gdfg.drop(columns=[parcel_id_col], errors="ignore")

    if "bodem" not in gdfg.columns:
        if dirname is None:
            dirname = ds.attrs.get("model_ws")
        gdfg = add_bofek_to_gdf(
            gdfg, bofek_gdf=bofek_gdf, dirname=dirname, silent=silent
        )

    gdfg = add_gxg_to_gdf(
        gdfg,
        ds,
        gxg,
        ahn=ahn,
        surface_level=surface_level,
        surface_level_stat=surface_level_stat,
        engine=engine,
        below_surfacelevel=below_surfacelevel,
    )

    if station is None:
        station = get_nearest_station(ds)
        logger.info(
            f"Selected nearest WWL KNMI station: {station} "
            f"({WWL_STATIONS[station]['name']})."
        )
    gdfg["station"] = int(station)

    if isinstance(irrigatie, str):
        if irrigatie not in gdfg.columns:
            raise ValueError(f"Irrigation column '{irrigatie}' not found in gdf.")
        gdfg["irrigatie"] = gdfg[irrigatie]
    elif "irrigatie" not in gdfg.columns:
        gdfg["irrigatie"] = int(irrigatie)

    res = query_wwl(gdfg, unit="m-mv", silent=silent, **kwargs)
    for col in res.columns:
        gdfg[col] = res[col].to_numpy()

    if not aggregate_per_parcel:
        return gdfg.drop(columns=[parcel_id_col], errors="ignore")

    # Area-weighted aggregation back to original parcels
    value_cols = ["ghg", "glg"] + list(res.columns)
    gdfg["_nlmod_area"] = gdfg.geometry.area.to_numpy(dtype=float)

    agg_records = {}
    for pid, grp in gdfg.groupby(parcel_id_col, sort=False):
        w = grp["_nlmod_area"].to_numpy(dtype=float)
        row_dict = {}
        for col in value_cols:
            vals = grp[col].to_numpy(dtype=float)
            ok = np.isfinite(vals) & (w > 0)
            if ok.any():
                row_dict[col] = float(np.average(vals[ok], weights=w[ok]))
            else:
                row_dict[col] = np.nan
        agg_records[pid] = row_dict

    agg_df = pd.DataFrame.from_dict(agg_records, orient="index")
    out = gdf_work.drop(columns=[parcel_id_col]).copy()
    for col in agg_df.columns:
        out[col] = agg_df[col]
    return out


def calculate_crop_damage_ds(
    ds,
    gxg,
    gewas,
    bodem,
    surface_level=None,
    station=None,
    irrigatie=0,
    below_surfacelevel=False,
    silent=False,
    **kwargs,
):
    """Calculate WWL crop yield reductions directly on a model grid Dataset.

    Supports both structured ``(y, x)`` and vertex ``(icell2d,)`` ``nlmod``
    model datasets.

    Parameters
    ----------
    ds : xr.Dataset
        Model dataset defining the spatial grid.
    gxg : xr.Dataset
        Dataset containing ``"ghg"`` and ``"glg"`` DataArrays on the same grid
        as ``ds``.
    gewas : int or xr.DataArray
        WWL guide crop ID (constant int, e.g. ``1`` for grass) or a DataArray
        on the model grid (e.g. from :func:`add_gewas_from_lgn`).
    bodem : int or xr.DataArray
        BOFEK2020 soil cluster code (constant int, e.g. ``3015``) or a DataArray
        on the model grid.
    surface_level : xr.DataArray, optional
        Surface elevation (m NAP) on the model grid. If None and
        ``below_surfacelevel`` is False, ``ds["top"]`` is used.
    station : int or xr.DataArray, optional
        KNMI station code (235, 260, 280, 290, 310, 380). If None, the nearest
        station to ``ds`` is selected automatically.
    irrigatie : int or xr.DataArray, optional
        Irrigation flag (0 or 1), either constant or DataArray on the grid.
        Default is 0.
    below_surfacelevel : bool, optional
        Set to True if ``gxg["ghg"]`` and ``gxg["glg"]`` are already in m-mv.
        Default is False (heads in m NAP).
    silent : bool, optional
        If True, suppress progress bars. Default is False.
    **kwargs
        Additional keyword arguments forwarded to :func:`query_wwl` (e.g.
        ``climate``, ``period``, ``include_minmax``, ``round_gxg_cm``).

    Returns
    -------
    xr.Dataset
        Dataset on the same spatial grid as ``ds`` containing WWL output
        DataArrays (``dmgtot``, ``dmgdry``, ``dmgwet``, ``dmgind``, ``dmgdir``,
        ``irrig``, ``hrvpotbio``, ``hrvpoteur``, ``dmgeur``, etc.) as well as
        ``ghg`` and ``glg`` (in m-mv).
    """
    ghg_da = _extract_gxg_2d(gxg, "ghg", ds)
    glg_da = _extract_gxg_2d(gxg, "glg", ds)
    shape = ghg_da.shape
    dims = ghg_da.dims
    coords = ghg_da.coords

    if below_surfacelevel:
        ghg_mv = ghg_da.values.astype(float)
        glg_mv = glg_da.values.astype(float)
    else:
        if surface_level is None:
            if "top" not in ds:
                raise ValueError(
                    "Provide 'surface_level' or ensure ds['top'] is present."
                )
            surface_level = ds["top"]
        mv = surface_level.values.astype(float)
        ghg_mv = mv - ghg_da.values.astype(float)
        glg_mv = mv - glg_da.values.astype(float)

    def _to_flat(val):
        if isinstance(val, xr.DataArray):
            return val.values.ravel()
        return np.full(ghg_mv.size, val)

    if station is None:
        station = get_nearest_station(ds)
        logger.info(
            f"Selected nearest WWL KNMI station: {station} "
            f"({WWL_STATIONS[station]['name']})."
        )

    df_in = pd.DataFrame(
        {
            "bodem": _to_flat(bodem),
            "wwl_gewas": _to_flat(gewas),
            "ghg": ghg_mv.ravel(),
            "glg": glg_mv.ravel(),
            "station": _to_flat(station),
            "irrigatie": _to_flat(irrigatie),
        }
    )

    res = query_wwl(df_in, unit="m-mv", silent=silent, **kwargs)

    ds_out = xr.Dataset(coords=coords, attrs=ds.attrs.copy())
    ds_out["ghg"] = xr.DataArray(
        ghg_mv, dims=dims, coords=coords, attrs={"units": "m-mv"}
    )
    ds_out["glg"] = xr.DataArray(
        glg_mv, dims=dims, coords=coords, attrs={"units": "m-mv"}
    )

    units_map = {
        "hrvpotbio": "kgds/ha",
        "hrvpotvem": "kVEM/ha",
        "hrvpotdve": "kDVE/ha",
        "hrvpoteur": "EUR/ha",
        "irrig": "mm",
        "dmgtot": "%",
        "dmgind": "%",
        "dmgdir": "%",
        "dmgdry": "%",
        "dmgwet": "%",
        "dmgeur": "EUR/ha",
    }
    for col in res.columns:
        arr = res[col].to_numpy(dtype=float).reshape(shape)
        attrs = {}
        base_col = col.replace("_min", "").replace("_max", "")
        if base_col in units_map:
            attrs["units"] = units_map[base_col]
        ds_out[col] = xr.DataArray(arr, dims=dims, coords=coords, attrs=attrs)

    return ds_out
