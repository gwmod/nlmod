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
    return bindir, appdata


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

    assert ds.attrs["mfversion"] == "mf6"
    assert ds.attrs["mf6_version"] == "6.7.0"
    assert ds.attrs["exe_name"] == "mf6"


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
    assert ds.attrs["exe_name"] == "mf6"


def test_set_ds_attrs_incompatible_args():
    ds = xr.Dataset()

    with pytest.raises(ValueError, match="exe_name"):
        nlmod.dims.base.set_ds_attrs(ds, "m", None, exe_name="mf6", mf6_version="6.7.0")

    with pytest.raises(ValueError, match="version_tag"):
        nlmod.dims.base.set_ds_attrs(
            ds, "m", None, version_tag="18.0", mf6_version="6.7.0"
        )

    with pytest.raises(ValueError, match="mfversion='mf6'"):
        nlmod.dims.base.set_ds_attrs(
            ds, "m", None, mfversion="mf2005", mf6_version="6.7.0"
        )


def test_download_mfbinaries_versioned_dir_and_modpath_flag(isolated_bin, monkeypatch):
    bindir, appdata = isolated_bin
    calls = []
    modpath_calls = []

    def fake_get_modflow(bindir, release_id, repo):
        calls.append((Path(bindir), release_id, repo))
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    def fake_get_release(tag, repo, quiet=True):
        return {"tag_name": tag}

    def fake_download_modpath(bindir=None, timeout=120):
        modpath_calls.append(Path(bindir))

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(nlmod.util, "get_release", fake_get_release)
    monkeypatch.setattr(
        nlmod.util, "download_modpath_provisional_exe", fake_download_modpath
    )

    # Specific version goes into nlmod/bin/{version} and skips provisional modpath
    nlmod.util.download_mfbinaries(version_tag="6.7.0", repo="modflow6")
    assert calls[-1] == (bindir / "6.7.0", "6.7.0", "modflow6")
    assert modpath_calls == []
    assert (appdata / "get_modflow.json").exists()

    # Default download_mfbinaries() still goes into nlmod/bin and downloads modpath
    nlmod.util.download_mfbinaries()
    assert calls[-1] == (bindir, "latest", "modflow6")
    assert modpath_calls == [bindir]


def test_get_exe_path_downloads_to_version_dir_and_reuses_offline(
    isolated_bin, monkeypatch
):
    bindir, _ = isolated_bin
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


def test_get_flopy_bin_directories_ignores_overwritten_bindir(
    isolated_bin, monkeypatch
):
    bindir, appdata = isolated_bin
    bindir.mkdir(parents=True, exist_ok=True)
    appdata.mkdir(parents=True, exist_ok=True)

    # Simulate nlmod/bin first having 6.5.0, then overwritten with 6.6.0
    metadata = [
        {"release_id": "6.5.0", "repo": "modflow6", "bindir": str(bindir)},
        {"release_id": "6.6.0", "repo": "modflow6", "bindir": str(bindir)},
    ]
    (appdata / "get_modflow.json").write_text(json.dumps(metadata))

    assert nlmod.util.get_flopy_bin_directories("6.5.0", repo="modflow6") == []
    assert nlmod.util.get_flopy_bin_directories("6.6.0", repo="modflow6") == [bindir]


def test_sim_and_write_and_run_use_mf6_version(isolated_bin, tmp_path, monkeypatch):
    bindir, _ = isolated_bin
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
    bindir, _ = isolated_bin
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


def test_sim_explicit_mf6_version_and_conflicts(isolated_bin, tmp_path, monkeypatch):
    bindir, _ = isolated_bin

    def fake_get_modflow(bindir, release_id, repo):
        Path(bindir).mkdir(parents=True, exist_ok=True)
        (Path(bindir) / _exe_filename("mf6")).write_text("dummy")

    monkeypatch.setattr(nlmod.util, "get_modflow", fake_get_modflow)
    monkeypatch.setattr(
        nlmod.util, "get_release", lambda tag, repo, quiet=True: {"tag_name": tag}
    )

    # Pre-populate default nlmod/bin/mf6 so get_ds without mf6_version doesn't download
    bindir.mkdir(parents=True, exist_ok=True)
    (bindir / _exe_filename("mf6")).write_text("default")

    ds = nlmod.get_ds(
        [0, 200, 0, 200],
        delr=100.0,
        model_name="test_ovr",
        model_ws=str(tmp_path / "ws"),
    )
    assert Path(ds.attrs["exe_name"]) == bindir / _exe_filename("mf6")

    # Setting mf6_version on ds overrides pre-existing ds.attrs["exe_name"] in sim()
    ds.attrs["mf6_version"] = "6.7.0"
    sim = nlmod.sim.sim(ds)
    assert Path(sim.exe_name) == bindir / "6.7.0" / _exe_filename("mf6")

    with pytest.raises(ValueError, match="exe_name"):
        nlmod.sim.sim(ds, exe_name="mf6", mf6_version="6.7.0")

    with pytest.raises(ValueError, match="version_tag"):
        nlmod.sim.sim(ds, version_tag="18.0", mf6_version="6.7.0")
