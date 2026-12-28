import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from nlmod.postprocess import wwn


def test_align_extent_and_create_wwn_grid():
    ext = [140010.0, 140290.0, 456005.0, 456220.0]
    aligned_in = wwn.align_extent(ext, snap="inward")
    assert aligned_in == [140025.0, 140275.0, 456025.0, 456200.0]

    aligned_out = wwn.align_extent(ext, snap="outward")
    assert aligned_out == [140000.0, 140300.0, 456000.0, 456225.0]

    grid = wwn.create_wwn_grid(ext, snap="inward")
    assert grid.sizes["x"] == 10
    assert grid.sizes["y"] == 7
    assert grid["x"].values[0] == 140037.5
    assert grid["y"].values[0] == 456187.5
    assert grid["y"].values[-1] == 456037.5

    with pytest.raises(ValueError, match="empty"):
        wwn.align_extent([100.0, 110.0, 200.0, 210.0], snap="inward")


def test_write_and_read_asc(tmp_path):
    grid = wwn.create_wwn_grid([140000.0, 140100.0, 456000.0, 456075.0])
    vals = np.array(
        [
            [1.25, 2.5, np.nan, 4.0],
            [0.5, 1.0, 1.5, 2.0],
            [3.0, np.nan, 3.5, 4.5],
        ]
    )
    da = xr.DataArray(vals, dims=("y", "x"), coords={"y": grid.y, "x": grid.x})
    fpath = wwn.write_asc(da, tmp_path / "test.asc")
    assert fpath.exists()

    da_read = wwn.read_asc(fpath)
    assert da_read.shape == (3, 4)
    assert np.allclose(da_read.values, vals, equal_nan=True)
    assert da_read.attrs["extent"] == [140000.0, 140100.0, 456000.0, 456075.0]

    # Non-25m grid fails validation when check_wwn_grid=True
    bad_da = xr.DataArray(
        np.ones((2, 2)),
        dims=("y", "x"),
        coords={"y": [100.0, 50.0], "x": [50.0, 100.0]},
    )
    with pytest.raises(ValueError, match="cellsize=25.0"):
        wwn.write_asc(bad_da, tmp_path / "bad.asc")

    # Unaligned origin fails validation
    bad_orig = xr.DataArray(
        np.ones((2, 2)),
        dims=("y", "x"),
        coords={"y": [456050.0, 456025.0], "x": [140020.0, 140045.0]},
    )
    with pytest.raises(ValueError, match="multiples of 25.0"):
        wwn.write_asc(bad_orig, tmp_path / "bad_orig.asc")


def test_resample_to_wwn_grid_structured_and_vertex():
    # Structured 50m grid -> 25m WWN grid
    x = np.array([140025.0, 140075.0, 140125.0])
    y = np.array([456125.0, 456075.0, 456025.0])
    da = xr.DataArray(np.full((3, 3), 1.5), dims=("y", "x"), coords={"y": y, "x": x})
    grid = wwn.create_wwn_grid([140000.0, 140150.0, 456000.0, 456150.0])
    res = wwn.resample_to_wwn_grid(da, grid)
    assert res.shape == (6, 6)
    assert np.allclose(res.values, 1.5)

    # Vertex grid -> 25m WWN grid
    xv, yv = np.meshgrid(x, y)
    dsv = xr.Dataset(
        {"x": ("icell2d", xv.ravel()), "y": ("icell2d", yv.ravel())},
        coords={"icell2d": np.arange(9)},
        attrs={"gridtype": "vertex"},
    )
    dav = xr.DataArray(
        np.full(9, 2.25), dims=("icell2d",), coords={"icell2d": np.arange(9)}
    )
    res_v = wwn.resample_to_wwn_grid(dav, grid, ds=dsv)
    assert res_v.shape == (6, 6)
    assert np.allclose(res_v.values, 2.25)


def test_write_scenario_file(tmp_path):
    p = wwn.write_scenario_file(
        tmp_path,
        calc_type="Scenario",
        climate="WH",
        deposition_factor=0.85,
        year=2050,
        vegetation_structure="LGN",
        valuation_method="GLD/100",
    )
    lines = p.read_text(encoding="ascii").splitlines()
    star_idx = lines.index("(*)")
    assert lines[star_idx + 1] == "Scenario"
    assert lines[star_idx + 2] == "WH"
    assert lines[star_idx + 3] == "0.85"
    assert lines[star_idx + 4] == "2050"
    assert lines[star_idx + 5] == "LGN"
    assert lines[star_idx + 6] == "GLD/100"

    with pytest.raises(ValueError, match="Invalid climate"):
        wwn.write_scenario_file(tmp_path, climate="INVALID")

    with pytest.raises(ValueError, match="deposition_factor"):
        wwn.write_scenario_file(tmp_path, deposition_factor=2.0)


def test_prepare_hydrology(tmp_path):
    x = np.array([140025.0, 140075.0])
    y = np.array([456075.0, 456025.0])
    ds = xr.Dataset(
        {
            "top": xr.DataArray(
                np.full((2, 2), 2.0), dims=("y", "x"), coords={"y": y, "x": x}
            )
        },
        attrs={
            "extent": [140000.0, 140100.0, 456000.0, 456100.0],
            "gridtype": "structured",
        },
    )
    gxg = xr.Dataset(
        {
            "ghg": xr.DataArray(
                np.full((2, 2), 1.7), dims=("y", "x"), coords={"y": y, "x": x}
            ),
            "glg": xr.DataArray(
                np.full((2, 2), 0.8), dims=("y", "x"), coords={"y": y, "x": x}
            ),
            "gvg": xr.DataArray(
                np.full((2, 2), 1.5), dims=("y", "x"), coords={"y": y, "x": x}
            ),
        }
    )
    gg = xr.DataArray(np.full((2, 2), 1.3), dims=("y", "x"), coords={"y": y, "x": x})
    seep = xr.DataArray(np.full((2, 2), 0.5), dims=("y", "x"), coords={"y": y, "x": x})

    hydro = wwn.prepare_hydrology(tmp_path, ds, gxg=gxg, gg=gg, seepage=seep)
    assert np.allclose(hydro["ghg"].values, 0.3)
    assert np.allclose(hydro["glg"].values, 1.2)
    assert np.allclose(hydro["gvg"].values, 0.5)
    assert np.allclose(hydro["gg"].values, 0.7)
    assert np.allclose(hydro["seepage"].values, 0.5)

    for fname in ["GHG.asc", "GLG.asc", "GVG.asc", "GG.asc", "Seepage.asc"]:
        assert (tmp_path / "Input" / "reference" / fname).exists()


def test_read_outputs_and_tables(tmp_path):
    grid = wwn.create_wwn_grid([140000.0, 140050.0, 456000.0, 456050.0])
    da = xr.DataArray(
        np.array([[10.0, 20.0], [30.0, 40.0]]),
        dims=("y", "x"),
        coords={"y": grid.y, "x": grid.x},
    )

    ref_dir = tmp_path / "Output" / "reference"
    diff_dir = tmp_path / "Output" / "difference"
    wwn.write_asc(da, ref_dir / "Natuurwaarden.asc")
    wwn.write_asc(da, ref_dir / "pH.asc")
    wwn.write_asc(da, ref_dir / "K22.asc")
    wwn.write_asc(da, ref_dir / "Doelrealisatie_Totaal.asc")
    wwn.write_asc(da, diff_dir / "VeranderingNatuurwaarden.asc")

    ds_probe = wwn.read_probe_output(tmp_path, calc_type="Reference")
    assert "Natuurwaarden" in ds_probe
    assert "pH" in ds_probe
    assert "K22" in ds_probe

    ds_wn = wwn.read_waternood_output(tmp_path, calc_type="Reference")
    assert "Doelrealisatie_Totaal" in ds_wn

    ds_diff = wwn.read_difference_output(tmp_path)
    assert "VeranderingNatuurwaarden" in ds_diff

    (ref_dir / "Oppervlakten.csv").write_text(
        "Nr,Type,Val,NCells,Sum\n"
        "20 ,K22,   75.70000     ,           16 ,        1211\n"
        "28 ,K48,   0.4000000    ,           4 ,         2\n",
        encoding="latin1",
    )
    opp = wwn.read_oppervlakten(tmp_path)
    assert opp.loc["K22", "ncells"] == 16
    assert opp.loc["K22", "area_ha"] == pytest.approx(1.0)

    (diff_dir / "P_kruistabel.csv").write_text(
        "Header info\n"
        "Type, Before, Loss, Gain, After, Change\n"
        "K22, 100, 10, 25, 115, 15\n",
        encoding="latin1",
    )
    kt = wwn.read_kruistabel(tmp_path)
    assert kt.loc["K22", "After"] == 115


def test_non_windows_guard(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(OSError, match="only supported on Windows"):
        wwn._check_windows()


@pytest.mark.slow
def test_wwn_end_to_end_if_installed(tmp_path):
    if not sys.platform.startswith("win"):
        pytest.skip("WWN executables are Windows-only")
    wwn_dir = wwn.get_wwn_dir()
    if not wwn._is_wwn_installed(wwn_dir):
        pytest.skip("WWN not installed locally")

    # Use a small 1x1 km area near De Bilt / Utrechtse Heuvelrug
    extent = [142000.0, 143000.0, 456000.0, 457000.0]
    wwn.initialize_area(tmp_path, extent, wwn_dir=wwn_dir)

    grid = wwn.create_wwn_grid(extent)
    top = xr.DataArray(
        np.full((grid.sizes["y"], grid.sizes["x"]), 2.0),
        dims=("y", "x"),
        coords={"y": grid.y, "x": grid.x},
    )
    ds = xr.Dataset({"top": top}, attrs=grid.attrs)
    gxg_ref = xr.Dataset(
        {
            "ghg": top - 0.3,
            "glg": top - 1.1,
            "gvg": top - 0.5,
        }
    )
    wwn.prepare_hydrology(
        tmp_path, ds, gxg=gxg_ref, gg=top - 0.7, seepage=0.5, calc_type="Reference"
    )
    ds_ref = wwn.run_probe(tmp_path, calc_type="Reference", wwn_dir=wwn_dir)
    assert "Natuurwaarden" in ds_ref
    assert "pH" in ds_ref
    assert np.isfinite(ds_ref["pH"].values).any()

    # Scenario with deeper groundwater table
    gxg_scn = xr.Dataset(
        {
            "ghg": top - 0.6,
            "glg": top - 1.5,
            "gvg": top - 0.9,
        }
    )
    wwn.prepare_hydrology(
        tmp_path, ds, gxg=gxg_scn, gg=top - 1.1, seepage=0.1, calc_type="Scenario"
    )
    ds_scn = wwn.run_probe(
        tmp_path, calc_type="Scenario", climate="WH", year=2050, wwn_dir=wwn_dir
    )
    assert "Natuurwaarden" in ds_scn

    ds_diff = wwn.run_difference(tmp_path, wwn_dir=wwn_dir)
    assert "VeranderingNatuurwaarden" in ds_diff
    kt = wwn.read_kruistabel(tmp_path)
    assert isinstance(kt, pd.DataFrame)
    assert len(kt) > 0

    # Also test WATERNOOD target evaluation (standard GVGDS mode)
    targets = xr.DataArray(
        np.ones((grid.sizes["y"], grid.sizes["x"]), dtype=int),
        dims=("y", "x"),
        coords={"y": grid.y, "x": grid.x},
    )
    ds_wn = wwn.run_waternood(
        tmp_path,
        nature_targets=targets,
        legend={1: "N12.02"},
        calc_type="Reference",
        wwn_dir=wwn_dir,
    )
    assert "Doelrealisatie_Totaal" in ds_wn
    assert np.isfinite(ds_wn["Doelrealisatie_Totaal"].values).any()
