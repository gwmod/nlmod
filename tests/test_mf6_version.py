import json
import sys
from pathlib import Path

import flopy
import pytest
import xarray as xr

import nlmod


def _exe_filename(name="mf6"):
    if sys.platform.startswith("win") and not name.endswith(".exe"):
        return f"{name}.exe"
    return name


@pytest.fixture
def isolated_bin(tmp_path, monkeypatch):
    """Isolate nlmod_bindir and flopy_appdata_path inside tmp_path."""
    bindir = tmp_path / "nlmod_bin"
    appdata = tmp_path / "flopy_appdata"
    monkeypatch.setattr(nlmod.util, "nlmod_bindir", bindir)
    monkeypatch.setattr(nlmod.util, "flopy_appdata_path", appdata)
    return bindir


def test_get_ds_stores_mf6_version_without_downloading(tmp_path, monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Should not resolve or download exe during get_ds")

    monkeypatch.setattr(nlmod.util, "get_exe_path", fail_if_called)
    monkeypatch.setattr(nlmod.util, "download_mfbinaries", fail_if_called)

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_ver",
        model_ws=str(tmp_path / "ws"),
        mf6_version="6.7.0",
    )

    assert "mfversion" not in ds.attrs
    assert "exe_name" not in ds.attrs
    assert ds.attrs["mf6_version"] == "6.7.0"
    assert ds.attrs["nlmod_version"] == nlmod.__version__


def test_get_ds_without_mf6_version_does_not_download_or_bake_exe_name(
    tmp_path, monkeypatch
):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Should not resolve or download exe during get_ds")

    monkeypatch.setattr(nlmod.util, "get_exe_path", fail_if_called)

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_lazy",
        model_ws=str(tmp_path / "ws"),
    )

    assert "mfversion" not in ds.attrs
    assert "exe_name" not in ds.attrs
    assert "mf6_version" not in ds.attrs
    assert ds.attrs["nlmod_version"] == nlmod.__version__


def test_get_ds_inherits_mf6_version_from_attrs(tmp_path, monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Should not resolve or download exe during get_ds")

    monkeypatch.setattr(nlmod.util, "get_exe_path", fail_if_called)

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_attr",
        model_ws=str(tmp_path / "ws"),
        attrs={"mf6_version": "6.7.0"},
    )

    assert ds.attrs["mf6_version"] == "6.7.0"
    assert "exe_name" not in ds.attrs


def test_set_ds_attrs_incompatible_args():
    ds = xr.Dataset()

    with pytest.raises(ValueError, match="exe_name"):
        nlmod.dims.base.set_ds_attrs(ds, "m", None, exe_name="mf6", mf6_version="6.7.0")

    with (
        pytest.warns(DeprecationWarning, match="version_tag"),
        pytest.raises(ValueError, match="version_tag"),
    ):
        nlmod.dims.base.set_ds_attrs(
            ds, "m", None, version_tag="18.0", mf6_version="6.7.0"
        )


def test_download_mfbinaries_versioned_dir_and_modpath_flag(isolated_bin, monkeypatch):
    bindir = isolated_bin
    calls = []
    modpath_calls = []

    def fake_get_modflow(bindir, release_id, repo):
        calls.append((Path(bindir), release_id, repo))
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    def fake_download_modpath(bindir=None, timeout=120):
        modpath_calls.append(Path(bindir))

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util, "download_modpath_provisional_exe", fake_download_modpath
    )

    # Specific version goes into nlmod/bin/{version} and skips provisional modpath
    nlmod.util.download_mfbinaries(version_tag="6.7.0", repo="modflow6")
    assert calls[-1] == (bindir / "6.7.0", "6.7.0", "modflow6")
    assert modpath_calls == []

    # Default download_mfbinaries() still goes into nlmod/bin and downloads modpath
    nlmod.util.download_mfbinaries()
    assert calls[-1] == (bindir, "latest", "executables")
    assert modpath_calls == [bindir]


def test_get_exe_path_downloads_to_version_dir_and_reuses_offline(
    isolated_bin, monkeypatch
):
    bindir = isolated_bin
    download_calls = []

    def fake_get_modflow(bindir, release_id, repo):
        download_calls.append((Path(bindir), release_id, repo))
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util, "get_release", lambda tag, repo, quiet=True: {"tag_name": tag}
    )

    exe_path = nlmod.util.get_exe_path(
        exe_name="mf6", version_tag="6.7.0", repo="modflow6"
    )
    expected = bindir / "6.7.0" / _exe_filename("mf6")
    assert Path(exe_path) == expected
    assert expected.exists()
    assert download_calls == [(bindir / "6.7.0", "6.7.0", "modflow6")]

    # Second call should find bin/6.7.0 locally without hitting get_modflow or get_release
    def fail_network(*args, **kwargs):
        raise AssertionError("Network call should not happen when version is cached")

    monkeypatch.setattr(nlmod.util, "get_modflow", fail_network)
    monkeypatch.setattr(nlmod.util, "get_release", fail_network)

    exe_path_cached = nlmod.util.get_exe_path(
        exe_name="mf6", version_tag="6.7.0", repo="modflow6"
    )
    assert Path(exe_path_cached) == expected


def test_get_exe_path_explicit_path_bindir_and_missing(isolated_bin, tmp_path):
    custom_dir = tmp_path / "custom_bin"
    custom_dir.mkdir()
    custom_exe = custom_dir / _exe_filename("mf6")
    custom_exe.write_text("custom")

    # Existing full path
    assert Path(nlmod.util.get_exe_path(str(custom_exe))) == custom_exe
    with pytest.raises(ValueError, match="Incompatible arguments"):
        nlmod.util.get_exe_path(str(custom_exe), version_tag="6.7.0")

    # Explicit bindir
    assert Path(nlmod.util.get_exe_path("mf6", bindir=custom_dir)) == custom_exe
    with pytest.raises(ValueError, match="Incompatible arguments"):
        nlmod.util.get_exe_path("mf6", bindir=custom_dir, version_tag="6.7.0")

    # Missing executable with download_if_not_found=False
    with pytest.raises(FileNotFoundError):
        nlmod.util.get_exe_path("mf6", download_if_not_found=False)


def test_get_exe_path_with_ds(isolated_bin, tmp_path, monkeypatch):
    bindir = isolated_bin
    bindir.mkdir(parents=True, exist_ok=True)
    (bindir / _exe_filename("mf6")).write_text("default")
    (bindir / _exe_filename("gridgen")).write_text("gridgen")

    ver_dir = bindir / "6.7.0"
    ver_dir.mkdir()
    (ver_dir / _exe_filename("mf6")).write_text("6.7.0")

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_ds_exe",
        model_ws=str(tmp_path / "ws"),
    )

    # Without mf6_version -> default nlmod/bin/mf6
    assert Path(nlmod.util.get_exe_path("mf6", ds=ds)) == bindir / _exe_filename("mf6")

    # With mf6_version on ds -> nlmod/bin/6.7.0/mf6
    ds.attrs["mf6_version"] = "6.7.0"
    assert Path(nlmod.util.get_exe_path("mf6", ds=ds)) == ver_dir / _exe_filename("mf6")
    assert Path(nlmod.util.get_exe_path(ds=ds)) == ver_dir / _exe_filename("mf6")

    # Non-mf6 executable ignores ds.attrs["mf6_version"]
    assert Path(nlmod.util.get_exe_path("gridgen", ds=ds)) == bindir / _exe_filename(
        "gridgen"
    )

    # Conflicting version_tag + ds.attrs["mf6_version"] raises ValueError
    with pytest.raises(ValueError, match="version_tag"):
        nlmod.util.get_exe_path("mf6", version_tag="18.0", ds=ds)


def test_get_exe_path_reuses_flopy_metadata_and_ignores_overwritten(
    isolated_bin, tmp_path, monkeypatch
):
    other_env_bin = tmp_path / "other_env_bin"
    other_env_bin.mkdir()
    (other_env_bin / _exe_filename("mf6")).write_text("from other env")

    appdata = tmp_path / "flopy_appdata"
    appdata.mkdir(parents=True, exist_ok=True)
    metadata = [
        {"release_id": "6.5.0", "repo": "modflow6", "bindir": str(other_env_bin)},
        {"release_id": "6.7.0", "repo": "modflow6", "bindir": str(other_env_bin)},
    ]
    (appdata / "get_modflow.json").write_text(json.dumps(metadata))

    # Overwritten 6.5.0 entry is ignored; latest 6.7.0 entry is reused without download
    assert nlmod.util.get_flopy_bin_directories("6.5.0", repo="modflow6") == []
    assert nlmod.util.get_flopy_bin_directories("6.7.0", repo="modflow6") == [
        other_env_bin
    ]

    def fail_download(*args, **kwargs):
        raise AssertionError("Should reuse existing binary from get_modflow.json")

    monkeypatch.setattr(nlmod.util, "get_modflow", fail_download)
    exe_path = nlmod.util.get_exe_path(
        exe_name="mf6", version_tag="6.7.0", repo="modflow6"
    )
    assert Path(exe_path) == other_env_bin / _exe_filename("mf6")


def test_sim_and_write_and_run_use_mf6_version(isolated_bin, tmp_path, monkeypatch):
    bindir = isolated_bin
    download_calls = []

    def fake_get_modflow(bindir, release_id, repo):
        download_calls.append((Path(bindir), release_id, repo))
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util, "get_release", lambda tag, repo, quiet=True: {"tag_name": tag}
    )

    ws = tmp_path / "model_ws"
    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_mf6v",
        model_ws=str(ws),
        mf6_version="6.7.0",
    )
    ds = nlmod.time.set_ds_time(
        ds, time=["2020-01-02", "2020-01-03"], start="2020-01-01"
    )
    assert download_calls == []

    # 1. nlmod.sim.sim(ds) downloads 6.7.0 to bin/6.7.0 and sets sim.exe_name
    sim = nlmod.sim.sim(ds)
    expected_670 = bindir / "6.7.0" / _exe_filename("mf6")
    assert Path(sim.exe_name) == expected_670
    assert download_calls == [(bindir / "6.7.0", "6.7.0", "modflow6")]

    # 2. Changing ds.attrs["mf6_version"] before write_and_run downloads new version
    #    and updates sim.exe_name before running
    ds.attrs["mf6_version"] = "6.6.3"
    ran_with = []

    def fake_write_simulation(self, silent=False):
        return None

    def fake_run_simulation(self, silent=False):
        ran_with.append(Path(self.exe_name))
        return True, []

    monkeypatch.setattr(
        flopy.mf6.MFSimulation, "write_simulation", fake_write_simulation
    )
    monkeypatch.setattr(flopy.mf6.MFSimulation, "run_simulation", fake_run_simulation)

    nlmod.sim.write_and_run(sim, ds, write_ds=True, silent=True)

    expected_663 = bindir / "6.6.3" / _exe_filename("mf6")
    assert Path(sim.exe_name) == expected_663
    assert ran_with == [expected_663]
    assert download_calls == [
        (bindir / "6.7.0", "6.7.0", "modflow6"),
        (bindir / "6.6.3", "6.6.3", "modflow6"),
    ]

    # Verify mf6_version survived round-trip to NetCDF
    with xr.open_dataset(ws / "test_mf6v.nc") as ds_disk:
        assert ds_disk.attrs["mf6_version"] == "6.6.3"


def test_get_exe_path_latest_resolves_to_version_subdir(isolated_bin, monkeypatch):
    bindir = isolated_bin
    download_calls = []

    def fake_get_modflow(bindir, release_id, repo):
        download_calls.append((Path(bindir), release_id, repo))
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util,
        "get_release",
        lambda tag, repo, quiet=True: {"tag_name": "6.7.0"},
    )

    exe_path = nlmod.util.get_exe_path(
        exe_name="mf6", version_tag="latest", repo="modflow6"
    )
    assert Path(exe_path) == bindir / "6.7.0" / _exe_filename("mf6")
    assert download_calls == [(bindir / "6.7.0", "6.7.0", "modflow6")]


def test_sim_overrides_and_conflicts(isolated_bin, tmp_path, monkeypatch):
    bindir = isolated_bin

    def fake_get_modflow(bindir, release_id, repo):
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util, "get_release", lambda tag, repo, quiet=True: {"tag_name": tag}
    )

    # Pre-populate default nlmod/bin/mf6 so sim() without mf6_version doesn't download
    bindir.mkdir(parents=True, exist_ok=True)
    (bindir / _exe_filename("mf6")).write_text("default")

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_ovr",
        model_ws=str(tmp_path / "ws"),
    )
    assert "exe_name" not in ds.attrs
    sim_default = nlmod.sim.sim(ds)
    assert Path(sim_default.exe_name) == bindir / _exe_filename("mf6")

    # Setting mf6_version on ds overrides a pre-existing ds.attrs["exe_name"] in sim()
    ds.attrs["exe_name"] = str(bindir / _exe_filename("mf6"))
    ds.attrs["mf6_version"] = "6.7.0"
    sim = nlmod.sim.sim(ds)
    assert Path(sim.exe_name) == bindir / "6.7.0" / _exe_filename("mf6")

    # Explicit custom exe_name in sim() is respected by both sim() and write_and_run()
    custom_dir = tmp_path / "custom_bin"
    custom_dir.mkdir()
    custom_exe = custom_dir / _exe_filename("mf6")
    custom_exe.write_text("custom")

    sim_custom = nlmod.sim.sim(ds, exe_name=str(custom_exe))
    assert Path(sim_custom.exe_name) == custom_exe

    ran_with = []
    monkeypatch.setattr(
        flopy.mf6.MFSimulation, "write_simulation", lambda self, silent=False: None
    )
    monkeypatch.setattr(
        flopy.mf6.MFSimulation,
        "run_simulation",
        lambda self, silent=False: (ran_with.append(Path(self.exe_name)) or True, []),
    )
    nlmod.sim.write_and_run(sim_custom, ds, write_ds=False, silent=True)
    assert ran_with == [custom_exe]

    with (
        pytest.warns(DeprecationWarning, match="version_tag"),
        pytest.raises(ValueError, match="version_tag"),
    ):
        nlmod.sim.sim(ds, version_tag="18.0")


def test_write_and_run_persists_nlmod_version_without_mf6_version(
    isolated_bin, tmp_path, monkeypatch
):
    bindir = isolated_bin
    bindir.mkdir(parents=True, exist_ok=True)
    (bindir / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(
        flopy.mf6.MFSimulation, "write_simulation", lambda self, silent=False: None
    )
    monkeypatch.setattr(
        flopy.mf6.MFSimulation,
        "run_simulation",
        lambda self, silent=False: (True, []),
    )

    ws = tmp_path / "model_ws"
    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_prov",
        model_ws=str(ws),
    )
    ds = nlmod.time.set_ds_time(
        ds, time=["2020-01-02", "2020-01-03"], start="2020-01-01"
    )
    sim = nlmod.sim.sim(ds)
    nlmod.sim.write_and_run(sim, ds, write_ds=True, silent=True)

    assert "mfversion" not in ds.attrs
    assert "mf6_version" not in ds.attrs
    assert ds.attrs["nlmod_version"] == nlmod.__version__

    with xr.open_dataset(ws / "test_prov.nc") as ds_disk:
        assert "mfversion" not in ds_disk.attrs
        assert "mf6_version" not in ds_disk.attrs
        assert ds_disk.attrs["nlmod_version"] == nlmod.__version__
