"""Data on another timestep than the model's is refused before windows or export."""

import json

import pandas as pd
import pytest
import torch

from neurotemplate.common.data_utils import check_timestep, get_data, load_split
from neurotemplate.metrics.control import energy_metrics, hours_per_step
from test_export import MAPPING, export, make_cfg, split
from test_get_data import write_csv


def test_the_models_timestep_passes_and_another_is_refused_with_both():
    check_timestep(300.0, 12.0, "here")
    with pytest.raises(ValueError, match=r"here: rows are 900 s apart.*trained on 300 s"):
        check_timestep(900.0, 12.0, "here")


def test_a_microsecond_off_shows_in_the_message():
    with pytest.raises(ValueError, match=r"rows are 300.000001 s apart.*trained on 300 s"):
        check_timestep(300.000001, 12.0, "here")


@pytest.mark.parametrize("seconds", [0.5, 0.1, 1.5, 7.2])
def test_fractional_second_grids_match_their_own_cadence(seconds):
    check_timestep(seconds, 3600.0 / seconds, "here")
    with pytest.raises(ValueError):
        check_timestep(seconds + 1e-3, 3600.0 / seconds, "here")


def test_one_bad_file_among_good_ones_is_named(tmp_path):
    good = write_csv(tmp_path, "5min", name="good.csv")
    bad = write_csv(tmp_path, "15min", name="bad.csv")
    with pytest.raises(ValueError, match=r"run abc, --data\[1\] \(.*bad.csv\): rows are 900 s"):
        load_split([good, bad], "--data", 12.0, "abc")


def test_shifted_dates_on_the_right_grid_load(tmp_path):
    path = tmp_path / "shifted.csv"
    pd.DataFrame({"timestamp": pd.date_range("2031-02-03 00:02:30", periods=10, freq="5min"),
                  "value": range(10)}).to_csv(path, index=False)
    dfs, freq = load_split([str(path)], "test", 12.0, "abc")
    assert freq == 300.0 and len(dfs[0]) == 10


def test_a_constant_kilowatt_for_twelve_five_minute_steps_is_one_kilowatt_hour(tmp_path):
    frame, _ = get_data(write_csv(tmp_path, "5min", n=13))
    t = torch.tensor(frame["sec_elapsed"].to_numpy(), dtype=torch.float32).view(1, -1, 1)
    energy = energy_metrics(torch.ones(1, 12), hours_per_step(t))
    assert energy.total_energy == pytest.approx(1.0)


def test_export_refuses_a_timestep_argument_against_the_model(tmp_path):
    with pytest.raises(ValueError, match="timestep_seconds: rows are 900 s"):
        export(tmp_path, make_cfg(), MAPPING, timestep_seconds=900.0)
    assert not (tmp_path / "pkg").exists()


def test_export_refuses_a_frame_on_another_grid(tmp_path, monkeypatch):
    frame, stats = split(MAPPING)
    frame.index = pd.date_range("2025-07-01", periods=len(frame), freq="15min")
    monkeypatch.setattr("test_export.split", lambda mapping: (frame, stats))
    with pytest.raises(ValueError, match="the frame: rows are 900 s"):
        export(tmp_path, make_cfg(), MAPPING)
    assert not (tmp_path / "pkg").exists()


def test_the_package_states_the_models_timestep(tmp_path):
    export(tmp_path, make_cfg(), MAPPING, timestep_seconds=None)
    spec = json.loads((tmp_path / "pkg" / "model" / "model.json").read_text())
    assert spec["timestep_seconds"] == 300.0
