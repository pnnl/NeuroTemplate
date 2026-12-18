"""Every column a run reads must hold finite float32 numbers, checked before any
statistic or tensor (`data_utils.check_complete`), on every path that reads data."""

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neurotemplate.common.data_utils import check_complete, load_split
from neurotemplate.control.windows import load_control_splits
from neurotemplate.export.dynamics import _round_trip
from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.modeling.load import evaluate_trained
from neurotemplate.modeling.pipeline import prepare_data
from control_fixtures import (
    ZONE, make_control_cfg, make_nm_mapping, make_raw_df, make_reference_df,
    write_data_file, write_splits,
)

ZONE_ERROR = re.escape(f"column {ZONE!r}")
BAD = [np.nan, np.inf, -np.inf, "warm", 1e39]   # 1e39 is finite, but not as float32


def _plant_with(value) -> pd.DataFrame:
    plant = make_raw_df().astype({ZONE: object})
    plant.iloc[2, plant.columns.get_loc(ZONE)] = value
    return plant


def _record(tmp_path, plant: pd.DataFrame, name: str = "plant.csv"):
    path = tmp_path / name
    plant.drop(columns="sec_elapsed").rename_axis("timestamp").to_csv(path)
    return path


@pytest.mark.parametrize("value", BAD)
def test_the_error_names_the_split_file_row_and_column(tmp_path, value):
    clean, dirty = _record(tmp_path, make_raw_df(), "a.csv"), _record(tmp_path, _plant_with(value), "b.csv")
    frames, _ = load_split([str(clean), str(dirty)], "train")
    with pytest.raises(ValueError) as error:
        check_complete(frames, [ZONE], "train")
    message = str(error.value)
    assert "train[1]" in message and "b.csv" in message
    assert repr(ZONE) in message and "data row 3 " in message


def test_an_unused_dirty_column_and_values_near_the_float32_limit_pass():
    frame = pd.DataFrame({"Zone": [3.4e38, -3.4e38, 0.0], "Notes": ["x", np.inf, np.nan]})
    check_complete([frame], ["Zone"], "train")


@pytest.mark.parametrize("value", BAD)
def test_model_training_refuses_before_statistics(tmp_path, value):
    cfg = ModelingConfig()
    cfg.data_file = str(write_data_file(tmp_path, _record(tmp_path, _plant_with(value))))
    with pytest.raises(ValueError, match=ZONE_ERROR):
        prepare_data(cfg, SimpleNamespace())


@pytest.mark.parametrize("value", BAD)
def test_evaluation_refuses(tmp_path, value):
    path = _record(tmp_path, _plant_with(value))
    with pytest.raises(ValueError, match=ZONE_ERROR):
        evaluate_trained(ModelingConfig(), None, [str(path)], {}, make_nm_mapping(), None, None)


@pytest.mark.parametrize("value", BAD)
def test_control_refuses(tmp_path, value):
    plant = _plant_with(value)
    cfg = make_control_cfg()
    write_splits(cfg, tmp_path, plant, [make_reference_df(make_raw_df())])
    with pytest.raises(ValueError, match=ZONE_ERROR):
        load_control_splits(cfg, make_nm_mapping())


@pytest.mark.parametrize("value", BAD)
def test_export_refuses(value):
    nm = make_nm_mapping()
    with pytest.raises(ValueError, match=ZONE_ERROR):
        _round_trip(_plant_with(value), nm["Y"] + nm["U"] + nm["D"])


def test_a_bad_value_in_a_draw_names_the_draw(tmp_path):
    plant = make_raw_df()
    reference = make_reference_df(plant)
    draw = reference.copy()
    draw.iloc[2, 0] = np.inf
    cfg = make_control_cfg()
    write_splits(cfg, tmp_path, plant, [reference, draw])
    with pytest.raises(ValueError, match=r"train\[1\] .*draw_1\.csv: column") as error:
        load_control_splits(cfg, make_nm_mapping())
    assert "plant.csv" not in str(error.value)


def test_a_true_false_column_the_run_reads_is_refused_and_an_unused_one_is_not(tmp_path):
    plant = make_raw_df()
    plant[ZONE] = [i % 2 == 0 for i in range(len(plant))]
    cfg = ModelingConfig()
    cfg.data_file = str(write_data_file(tmp_path, _record(tmp_path, plant)))
    with pytest.raises(ValueError, match=ZONE_ERROR + r" holds True/False.*1/0") as error:
        prepare_data(cfg, SimpleNamespace())
    message = str(error.value)
    assert "train[0]" in message and "plant.csv" in message
    assert "all data rows" in message and f"data row 1 ({plant.index[0]})" in message
    check_complete([pd.DataFrame({"Zone": [1.0, 2.0], "Flag": [True, False]})], ["Zone"], "train")
