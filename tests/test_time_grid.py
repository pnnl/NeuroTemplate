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
        check_timestep(300.000001, 12.0, "here", timestep_tolerance_seconds=0)


@pytest.mark.parametrize("seconds", [0.5, 0.1, 1.5, 7.2])
def test_fractional_second_grids_match_their_own_cadence(seconds):
    check_timestep(seconds, 3600.0 / seconds, "here")
    with pytest.raises(ValueError):
        check_timestep(seconds + 1e-3, 3600.0 / seconds, "here", timestep_tolerance_seconds=0)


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


def test_jitter_preserves_recorded_times_and_uses_one_step_across_files(tmp_path):
    path = tmp_path / "jitter.csv"
    index = pd.Timestamp("2025-02-01") + pd.to_timedelta([0, 300, 590, 900, 1200], unit="s")
    pd.DataFrame({"timestamp": index, "value": range(5)}).to_csv(path, index=False)
    slow = write_csv(tmp_path, "310s")
    frames, step = load_split([str(path), slow], "train")
    assert step == 300
    assert frames[0].index.equals(index)
    assert frames[0]["sec_elapsed"].tolist() == [0, 300, 590, 900, 1200]
    assert load_split([slow, str(path)], "test", 12.0)[1] == 300
    with pytest.raises(ValueError, match="not evenly spaced"):
        get_data(str(path), timestep_tolerance_seconds=9)


def test_one_bad_interval_cannot_hide_in_the_average(tmp_path):
    path = tmp_path / "bad.csv"
    index = pd.Timestamp("2025-02-01") + pd.to_timedelta([0, 300, 611, 900, 1200], unit="s")
    pd.DataFrame({"timestamp": index, "value": range(5)}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="run abc.*bad.csv.*311 s apart, expected 300 s"):
        load_split([str(path)], "test", 12.0, "abc")
    assert load_split([str(path)], "test", 12.0, timestep_tolerance_seconds=11)[1] == 300


@pytest.mark.parametrize("tolerance", [-1, float("nan"), float("inf")])
def test_tolerance_must_be_finite_and_nonnegative(tolerance):
    with pytest.raises(ValueError, match="timestep_tolerance_seconds"):
        check_timestep(300, 12, "here", tolerance)


def test_export_accepts_jitter_and_keeps_the_model_step(tmp_path, monkeypatch):
    frame, stats = split(MAPPING)
    frame.index = frame.index + pd.to_timedelta([0, 10] * (len(frame) // 2), unit="s")
    monkeypatch.setattr("test_export.split", lambda mapping: (frame, stats))
    with pytest.raises(ValueError, match="the frame: rows are 310 s"):
        export(tmp_path, make_cfg(), MAPPING, timestep_tolerance_seconds=0)
    with pytest.raises(ValueError, match="timestep_seconds: rows are 311 s"):
        export(tmp_path, make_cfg(), MAPPING, timestep_seconds=311)
    export(tmp_path, make_cfg(), MAPPING, timestep_seconds=310)
    spec = json.loads((tmp_path / "pkg" / "model" / "model.json").read_text())
    assert spec["timestep_seconds"] == 300


@pytest.mark.parametrize("offset", [0, -1])
def test_tolerance_never_allows_duplicate_or_reversed_times(tmp_path, offset):
    path = tmp_path / "order.csv"
    times = pd.Timestamp("2025-02-01") + pd.to_timedelta([0, 300, 300 + offset], unit="s")
    pd.DataFrame({"timestamp": times, "value": range(3)}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="strictly increasing"):
        get_data(str(path), timestep_tolerance_seconds=600)
