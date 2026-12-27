import flopy
import pandas as pd
import pytest
import xarray as xr

import nlmod


def test_cnc_skips_inactive_cells(tmp_path, caplog):
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim)
    gwt = flopy.mf6.ModflowGwt(sim)
    ds = xr.Dataset(
        {
            "top": (("y", "x"), [[0.0, 0.0]]),
            "botm": (("layer", "y", "x"), [[[-1.0, -1.0]]]),
            "active_domain": (("y", "x"), [[False, True]]),
            "northsea": (("y", "x"), [[1, 0]]),
        },
        coords={"layer": [0]},
    )
    flopy.mf6.ModflowGwtdis(
        gwt, nrow=1, ncol=2, idomain=nlmod.layers.get_idomain(ds).values
    )
    mask = (ds["northsea"] == 1).expand_dims(layer=ds.layer)
    conc = xr.full_like(ds["botm"], 18.0)

    assert nlmod.gwt.cnc(ds, gwt, mask, conc) is None
    assert gwt.get_package("cnc") is None
    assert any(
        r.levelname == "WARNING" and "No CNC package added" in r.message
        for r in caplog.records
    )

    cnc = nlmod.gwt.cnc(ds, gwt, ~mask, conc)
    assert cnc.stress_period_data.get_data(0)["cellid"][0] == (0, 0, 1)


@pytest.mark.parametrize(("x", "top"), [(2.0, 0.0), (0.5, -2.0)])
def test_wel_skips_wells_outside_grid_or_layers(tmp_path, caplog, x, top):
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim, nper=2, perioddata=[(1.0, 1, 1.0)] * 2)
    gwf = flopy.mf6.ModflowGwf(sim)
    flopy.mf6.ModflowGwfdis(gwf, nrow=1, ncol=1, top=0.0, botm=-1.0)
    flopy.mf6.ModflowGwfnpf(gwf)
    # An existing package with records only in a later period must survive.
    late = flopy.mf6.ModflowGwfwel(
        gwf, pname="late", stress_period_data={0: [], 1: [((0, 0, 0), -1.0)]}
    )
    wells = pd.DataFrame(
        {"x": [x], "y": [0.5], "top": [top], "botm": [top - 1.0], "Q": [-1.0]}
    )

    assert nlmod.gwf.wells.wel_from_df(wells, gwf, pname="empty") is None
    assert gwf.get_package("empty") is None
    assert any(
        r.levelname == "WARNING" and "No WEL package added" in r.message
        for r in caplog.records
    )
    assert gwf.get_package("late") is late
    assert len(late.stress_period_data.get_data(1)) == 1
