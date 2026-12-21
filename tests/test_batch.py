"""CPU batches through real training, hooks, tracking and reporting."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from neurotemplate.batch import run_batch
from neurotemplate.modeling.config import ModelingConfig
from control_fixtures import make_control_cfg, make_raw_df, make_reference_df, write_splits

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def configs(root):
    location = f"sqlite:///{root / 'mlflow.db'}"
    control = make_control_cfg(device="cpu", location=location, progress="silent",
                               plot=False, user_hooks_path=str(FIXTURES / "nt_control.py"))
    plant = make_raw_df(n_rows=160)
    write_splits(control, root, plant, [make_reference_df(plant)])
    model = ModelingConfig(
        model="mlp", data_file=control.data_file, past="15m", log2_hidden_size=2,
        num_layers=1, iters=4, horizon="20m", test_horizon="100m", test_stride="2h",
        batch_size=8, norm_type="z_score", progress="silent", device="cpu",
        location=location, plot=False, user_hooks_path=str(FIXTURES / "nt_model.py"))
    return model, control


def test_model_and_control_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, control = configs(tmp_path)
    models = run_batch([("first", replace(model, seed=1)), ("second", model)],
                       2, tmp_path / "models")
    assert all(row["status"] == "complete" for row in models), models
    controls = [(str(i), replace(control, sysid_run_id=row["run_id"]))
                for i, row in enumerate(models)]
    controls.append(("broken", replace(control, sysid_run_id="missing")))
    policies = run_batch(controls, 2, tmp_path / "controls")
    assert policies[-1]["status"] == "failed" and policies[-1]["error"]
    assert len({r["run_id"] for r in models + policies[:2]}) == 4
    for model_row, policy in zip(models, policies):
        assert policy["plant"] == model_row["run_id"]
        for row, report in [(model_row, "reportcard.md"), (policy, "control_reportcard.md")]:
            assert row["status"] == "complete"
            assert row["units"].keys() == row["metrics"].keys()
            assert (Path(row["artifacts"].removeprefix("file://")) / report).exists()
    assert json.loads(Path("controls/summary.json").read_text())["runs"] == policies


def test_batch_rejects_gpu(tmp_path):
    with pytest.raises(ValueError, match="cpu"):
        run_batch([("model", ModelingConfig(device="cuda"))], 2, tmp_path / "out")
