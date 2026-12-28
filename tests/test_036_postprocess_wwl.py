import json
from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

import nlmod
from nlmod.postprocess import wwl


def _make_mock_session(records_fn=None):
    """Build a mock requests.Session returning synthetic WWL v4.0.0 responses."""

    def _default_record(q):
        is_forage = q["crop_id"] < 7
        return {
            "dmgdry": 2.0,
            "dmgwet": 1.0,
            "dmgind": 0.5,
            "dmgdir": 3.0,
            "dmgtot": 3.5,
            "pi95dry": [1.0, 3.0],
            "pi95wet": [0.0, 2.0],
            "pi95ind": [0.0, 1.0],
            "pi95dir": [2.0, 4.0],
            "pi95tot": [2.5, 4.5],
            "irrig": 20.0 if q["irrigation_id"] == 1 else 0.0,
            "hrvpotbio": 15000.0,
            "hrvpotvem": 14000.0 if is_forage else "NA",
            "hrvpotdve": 1500.0 if is_forage else "NA",
        }

    fn = records_fn or _default_record
    session = MagicMock()

    def _post(url, data=None, timeout=None):
        queries = json.loads(data["queries"])
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = [fn(q) for q in queries]
        return resp

    session.post.side_effect = _post
    return session


def _make_structured_ds():
    extent = [140000.0, 140300.0, 456000.0, 456200.0]
    x = np.array([140050.0, 140150.0, 140250.0])
    y = np.array([456150.0, 456050.0])
    top = xr.DataArray(
        np.full((2, 3), 2.0),
        dims=("y", "x"),
        coords={"y": y, "x": x},
    )
    botm = xr.DataArray(
        np.full((1, 2, 3), -10.0),
        dims=("layer", "y", "x"),
        coords={"layer": ["L1"], "y": y, "x": x},
    )
    ds = xr.Dataset(
        {"top": top, "botm": botm},
        attrs={
            "extent": extent,
            "gridtype": "structured",
            "delr": 100.0,
            "delc": 100.0,
        },
    )
    return ds


def _make_vertex_ds():
    # Two 100x100m cells side-by-side
    x = np.array([140050.0, 140150.0])
    y = np.array([456050.0, 456050.0])
    xv = np.array([140000.0, 140100.0, 140200.0, 140200.0, 140100.0, 140000.0])
    yv = np.array([456100.0, 456100.0, 456100.0, 456000.0, 456000.0, 456000.0])
    icvert = np.array([[0, 1, 4, 5], [1, 2, 3, 4]])
    ds = xr.Dataset(
        {
            "x": ("icell2d", x),
            "y": ("icell2d", y),
            "xv": ("iv", xv),
            "yv": ("iv", yv),
            "icvert": (("icell2d", "icv"), icvert),
            "top": ("icell2d", np.array([2.0, 2.5])),
            "botm": (("layer", "icell2d"), np.array([[-10.0, -10.0]])),
        },
        coords={"icell2d": [0, 1], "layer": ["L1"]},
        attrs={
            "extent": [140000.0, 140200.0, 456000.0, 456100.0],
            "gridtype": "vertex",
        },
    )
    return ds


def test_get_nearest_station():
    assert wwl.get_nearest_station([140000, 141000, 456000, 457000]) == 260  # De Bilt
    assert wwl.get_nearest_station((30000, 385000)) == 310  # Vlissingen
    assert wwl.get_nearest_station((180000, 325000)) == 380  # Maastricht
    assert wwl.get_nearest_station((235000, 571000)) == 280  # Eelde
    assert wwl.get_nearest_station((257000, 477000)) == 290  # Twenthe
    assert wwl.get_nearest_station((114000, 548000)) == 235  # De Kooy

    ds = _make_structured_ds()
    assert wwl.get_nearest_station(ds) == 260

    gdf = gpd.GeoDataFrame(
        geometry=[box(180000, 324000, 181000, 325000)], crs="EPSG:28992"
    )
    assert wwl.get_nearest_station(gdf) == 380


def test_add_gewas_from_brp():
    brp = gpd.GeoDataFrame(
        {
            "gewascode": [265, 259, 2014, 2749, 99999],
            "gewas": ["Grasland", "Mais", "Aardappel", "Prei", "Onbekend"],
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(5)],
        crs="EPSG:28992",
    )
    # Default filters out code 14 (prei, not in v4.0.0 API)
    res_v4 = wwl.add_gewas_from_brp(brp)
    assert list(res_v4["gewas"]) == list(brp["gewas"])  # original string preserved
    assert res_v4["wwl_gewas"].iloc[0] == 1
    assert res_v4["wwl_gewas"].iloc[1] == 6
    assert res_v4["wwl_gewas"].iloc[2] == 9
    assert pd.isna(res_v4["wwl_gewas"].iloc[3])
    assert pd.isna(res_v4["wwl_gewas"].iloc[4])

    # With only_supported_v4=False, prei maps to 14
    res_all = wwl.add_gewas_from_brp(brp, only_supported_v4=False)
    assert res_all["wwl_gewas"].iloc[3] == 14


def test_add_gewas_from_lgn():
    lgn = xr.DataArray(
        np.array([[1, 2], [3, 16]]),
        dims=("y", "x"),
        coords={"y": [10, 0], "x": [0, 10]},
    )
    out = wwl.add_gewas_from_lgn(lgn)
    assert out.values[0, 0] == 1.0
    assert out.values[0, 1] == 6.0
    assert out.values[1, 0] == 9.0
    assert np.isnan(out.values[1, 1])


def test_query_wwl_mocked_validation_units_and_dedup():
    session = _make_mock_session()
    df = pd.DataFrame(
        {
            "bodem": [3015, 3015, 3015, 9999, 3015, 3015],
            "wwl_gewas": [1, 1, 9, 1, 1, 14],
            "ghg": [0.5, 0.5, -0.2, 0.5, 2.0, 0.5],
            "glg": [1.5, 1.5, 5.0, 1.5, 1.0, 1.5],
            "station": [260, 260, 260, 260, 260, 260],
            "irrigatie": [0, 0, 1, 0, 0, 0],
        },
        index=["a", "b", "c", "bad_soil", "ghg_gt_glg", "bad_crop"],
    )
    res = wwl.query_wwl(
        df,
        unit="m-mv",
        include_minmax=True,
        deduplicate=True,
        session=session,
        silent=True,
    )
    assert list(res.index) == list(df.index)
    # Only 2 unique valid queries should have been posted (a & b deduplicated, c unique)
    assert session.post.call_count == 1
    sent = json.loads(session.post.call_args.kwargs["data"]["queries"])
    assert len(sent) == 2
    # Row c had ghg=-0.2 m-mv and glg=5.0 m-mv -> clamped to [0, 400] cm-mv
    assert sent[1]["ghg"] == 0.0
    assert sent[1]["glg"] == 400.0

    # Forage hrvpoteur = 14000 * 0.167 + 1500 * 0.671 = 3344.5
    assert res.loc["a", "hrvpoteur"] == pytest.approx(3344.5, abs=0.01)
    assert res.loc["b", "hrvpoteur"] == pytest.approx(3344.5, abs=0.01)
    # Arable (crop 9: dm=0.215, euro=0.160) -> 15000 / 0.215 * 0.160
    assert res.loc["c", "hrvpoteur"] == pytest.approx(15000 / 0.215 * 0.160, abs=0.05)
    assert np.isnan(res.loc["c", "hrvpotvem"])
    assert res.loc["a", "dmgtot_min"] == 2.5
    assert res.loc["a", "dmgtot_max"] == 4.5

    # Invalid rows get NaN
    assert res.loc[["bad_soil", "ghg_gt_glg", "bad_crop"], "dmgtot"].isna().all()


def test_query_wwl_chunking_and_empty():
    session = _make_mock_session()
    empty = pd.DataFrame(columns=["bodem", "wwl_gewas", "ghg", "glg"])
    res_empty = wwl.query_wwl(empty, session=session)
    assert len(res_empty) == 0
    assert session.post.call_count == 0

    df = pd.DataFrame(
        {
            "bodem": [3015] * 5,
            "wwl_gewas": [1] * 5,
            "ghg": [0.2, 0.3, 0.4, 0.5, 0.6],
            "glg": [1.2, 1.3, 1.4, 1.5, 1.6],
        }
    )
    res = wwl.query_wwl(
        df, chunk_size=2, deduplicate=False, session=session, silent=True
    )
    assert len(res) == 5
    assert session.post.call_count == 3


def test_calculate_crop_damage_ds_structured_and_vertex():
    session = _make_mock_session()
    ds = _make_structured_ds()
    gxg = xr.Dataset(
        {
            "ghg": xr.DataArray(
                np.full((2, 3), 1.5), dims=("y", "x"), coords={"y": ds.y, "x": ds.x}
            ),
            "glg": xr.DataArray(
                np.full((2, 3), 0.5), dims=("y", "x"), coords={"y": ds.y, "x": ds.x}
            ),
        }
    )
    out = wwl.calculate_crop_damage_ds(
        ds, gxg, gewas=1, bodem=3015, session=session, silent=True
    )
    assert isinstance(out, xr.Dataset)
    assert out["dmgtot"].dims == ("y", "x")
    assert np.allclose(out["ghg"].values, 0.5)
    assert np.allclose(out["glg"].values, 1.5)
    assert np.allclose(out["dmgtot"].values, 3.5)

    # Vertex grid
    dsv = _make_vertex_ds()
    gxgv = xr.Dataset(
        {
            "ghg": xr.DataArray(
                [1.5, 1.8], dims=("icell2d",), coords={"icell2d": [0, 1]}
            ),
            "glg": xr.DataArray(
                [0.5, 0.8], dims=("icell2d",), coords={"icell2d": [0, 1]}
            ),
        }
    )
    outv = wwl.calculate_crop_damage_ds(
        dsv, gxgv, gewas=6, bodem=3015, session=session, silent=True
    )
    assert outv["dmgtot"].dims == ("icell2d",)
    assert np.allclose(outv["dmgtot"].values, 3.5)


def test_calculate_crop_damage_gdf():
    session = _make_mock_session()
    ds = _make_structured_ds()
    gxg = xr.Dataset(
        {
            "ghg": xr.DataArray(
                np.full((2, 3), 1.5), dims=("y", "x"), coords={"y": ds.y, "x": ds.x}
            ),
            "glg": xr.DataArray(
                np.full((2, 3), 0.5), dims=("y", "x"), coords={"y": ds.y, "x": ds.x}
            ),
        }
    )
    parcels = gpd.GeoDataFrame(
        {"gewascode": [265, 259], "gewas": ["Grasland", "Snijmais"]},
        geometry=[
            box(140020, 456020, 140180, 456180),  # spans 4 cells
            box(140210, 456010, 140290, 456090),  # 1 cell
        ],
        index=["p1", "p2"],
        crs="EPSG:28992",
    )
    bofek = gpd.GeoDataFrame(
        {"BOFEK2020": [3015]},
        geometry=[box(140000, 456000, 140300, 456200)],
        crs="EPSG:28992",
    )

    res_cells = wwl.calculate_crop_damage_gdf(
        parcels, ds, gxg, bofek_gdf=bofek, session=session, silent=True
    )
    assert len(res_cells) == 5  # 4 cells for p1 + 1 cell for p2
    assert (res_cells["dmgtot"] == 3.5).all()

    res_agg = wwl.calculate_crop_damage_gdf(
        parcels,
        ds,
        gxg,
        bofek_gdf=bofek,
        aggregate_per_parcel=True,
        session=session,
        silent=True,
    )
    assert list(res_agg.index) == ["p1", "p2"]
    assert np.allclose(res_agg["dmgtot"].values, 3.5)


def test_live_wwl_api():
    versions = wwl.get_versions()
    assert "v4.0.0" in versions
    info = wwl.get_info()
    assert info["header"]["version"] == "4.0.0"

    df = pd.DataFrame(
        {
            "bodem": [3015, 3015],
            "wwl_gewas": [1, 9],
            "ghg": [0.5, 0.6],
            "glg": [1.5, 1.6],
            "station": [260, 260],
            "irrigatie": [0, 0],
        }
    )
    res = nlmod.postprocess.wwl.query_wwl(
        df, climate="__", period="1991-2020", silent=True
    )
    assert res["dmgtot"].notna().all()
    assert (res["dmgtot"] >= 0).all()
    assert (res["hrvpoteur"] > 0).all()
