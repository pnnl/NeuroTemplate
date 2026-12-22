"""The Python entry points chain the way the CLI commands do.

A surrogate `train_model` trains is the `sysid_run_id` a `train_control` run
loads, both runs reload by the ids they return, and `evaluate_run` scores
the surrogate as its training run did — one real MLflow store, one tiny run
each. The CLIs are thin wrappers over these calls, so this is also the
wiring `nt model train`, `nt model load` and `nt control train` depend on.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import yaml

from neurotemplate.common.config import load_config
from neurotemplate.control.cli.gap import gap_report
from neurotemplate.control.load import load_trained_policy
from neurotemplate.control.train import train_control
from neurotemplate.common.data_utils import get_data
from neurotemplate.export import cli as export_cli
from neurotemplate.export.dynamics import export_model
from neurotemplate.modeling.cli import load as load_cli
from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.load import evaluate_run, load_trained_dynamics
from neurotemplate.modeling.train import train_model
from control_fixtures import (
    make_control_cfg, make_nm_mapping, make_raw_df, make_reference_df, write_data_file,
    write_splits,
)
from model_fixtures import uniform_past

FIXTURES = Path(__file__).parent / "fixtures"

# Every split reads the same plant file.
pytestmark = pytest.mark.filterwarnings("ignore:.*timestamps from training")


@pytest.fixture(autouse=True)
def _restore_tracking_uri():
    previous = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(previous)
    for name in list(sys.modules):
        if name.startswith(("nt_model_", "nt_control_")):
            del sys.modules[name]


#: A model of the user's own, appended to the fixture hooks: stateful, in
#: physical units, behind the contract as written (`modeling.contract`).
USER_MODEL = """

import torch
import torch.nn as nn


class EwmaZone(nn.Module):
    \"\"\"next y = last y + rate * (memory - last y) + gain(u, d), the memory
    an EWMA of y carried as rollout state.\"\"\"

    def __init__(self, ny, nu, nd):
        super().__init__()
        self.rate = nn.Parameter(torch.full((ny,), 0.1))
        self.gain = nn.Linear(nu + nd, ny)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.memory = None

    def rollout_state(self):
        return self.memory

    def set_rollout_state(self, state):
        self.memory = state

    def forward(self, y, u, d):
        last = y[:, -1]
        memory = y.mean(dim=1) if self.memory is None else self.memory
        self.memory = 0.9 * memory + 0.1 * last
        return last + self.rate * (memory - last) + self.gain(torch.cat([u[:, -1], d[:, -1]], -1))


def custom_models():
    return {"ewma_zone": lambda cfg, nm, stats: EwmaZone(len(nm["Y"]), len(nm["U"]), len(nm["D"]))}


def output_heads(nm_mapping, norm_stats):
    return HeadStack([RegressionHead() for _ in nm_mapping["Y"]], nm_mapping["Y"])
"""


def _surrogate_then_policy(tmp_path, model: str, hooks_path: Path):
    """Train a surrogate and a policy on it through the Python entry points,
    as `nt model train` and `nt control train` do; return both runs."""
    location = f"sqlite:///{tmp_path / 'mlflow.db'}"
    plant = make_raw_df(n_rows=160)
    plant_path = tmp_path / "plant.csv"
    plant.drop(columns="sec_elapsed").rename_axis("timestamp").to_csv(plant_path)

    # A JSON object is a YAML flow mapping.
    past = json.dumps(uniform_past(make_nm_mapping(), 4), ensure_ascii=False)
    config_path = tmp_path / "modeling.yaml"
    config_path.write_text(f"""
data_file: {write_data_file(tmp_path, plant_path)}
user_hooks_path: {hooks_path}
model: {model}
past: {past}
log2_hidden_size: 2
num_layers: 1
iters: 50
horizon: 20m
test_horizon: 100m
test_stride: 2h
batch_size: 8
norm_type: z_score
plot: false
progress: silent
device: cpu
""")
    model_cfg = load_config(config_path, ModelingConfig, {
        "iters": 4, "location": location, "savedir": str(tmp_path / "model"),
    })
    as_loaded = replace(model_cfg)
    model_run = train_model(model_cfg, config_path=str(config_path))
    assert model_cfg == as_loaded   # the run resolves device, seed, name on a copy

    control_cfg = make_control_cfg(
        sysid_run_id=model_run.run_id, location=location,
        savedir=str(tmp_path / "control"), progress="silent", plot=False,
        user_hooks_path=str(FIXTURES / "nt_control.py"),
    )
    write_splits(control_cfg, tmp_path, plant, [make_reference_df(plant)])
    return model_run, train_control(control_cfg), plant_path


def test_a_trained_surrogate_feeds_a_policy_run_and_both_reload(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)   # MLflow's default artifact root is ./mlruns
    model_run, policy_run, plant_path = _surrogate_then_policy(
        tmp_path, "mlp", FIXTURES / "nt_model.py")

    dyn_sys, sysid_cfg, nm, stats = load_trained_dynamics(model_run.run_id)
    assert sysid_cfg.iters == 4
    assert [m.name for m in model_run.test_results.metrics] == nm["Y"]

    # Scored again from its id on its own test split, the run reports what
    # training reported: the run's own scaling, the topology it trained.
    rescored = evaluate_run(model_run.run_id, [str(plant_path)])
    assert [m.rmse for m in rescored.metrics] == pytest.approx(
        [m.rmse for m in model_run.test_results.metrics])

    _, _, cfg, reloaded_sysid_cfg, _, _ = load_trained_policy(policy_run.run_id)
    assert cfg.sysid_run_id == model_run.run_id
    assert reloaded_sysid_cfg.model == "mlp"
    assert 0.0 <= policy_run.results.comfort_violation_rate <= 1.0

    # Historical signs still evaluate on reload.
    signs = tmp_path / "old_signs.json"
    signs.write_text(json.dumps({nm["Y"][0]: {nm["U"][0]: -1}}))
    legacy = replace(sysid_cfg, grad_path=str(signs))
    monkeypatch.setattr(load_cli, "load_trained_dynamics", lambda **kw: (dyn_sys, legacy, nm, stats))
    output = tmp_path / "legacy"
    monkeypatch.setattr(sys, "argv", ["load", "--run_id", model_run.run_id, "--data",
                                      str(plant_path), "--plot_dir", str(output), "--no_synth"])
    load_cli.main()
    assert "Grad Penalty (raw): N/A" not in capsys.readouterr().out
    scores = (output / "stats.dat").read_text()
    assert "rmse " in scores and "grad_penalty_raw" in scores
    assert (output / "reportcard.md").is_file()

    # The best plan runs on demand, from the finished run.
    plan, _ = gap_report(policy_run.run_id, starts=2)
    assert plan.starts == 2 and plan.plan.total <= plan.policy.total


def test_a_model_of_your_own_trains_reloads_controls_and_exports(tmp_path, monkeypatch):
    """Registered in the hooks file, a stateful physical-units model gets the
    whole backend: training, reload from the run's own hooks copy, a policy
    trained against it, and an export that agrees with it."""
    monkeypatch.chdir(tmp_path)
    hooks_path = tmp_path / "nt_model.py"
    hooks_path.write_text((FIXTURES / "nt_model.py").read_text() + USER_MODEL)
    model_run, policy_run, plant_path = _surrogate_then_policy(tmp_path, "ewma_zone", hooks_path)

    hooks_path.unlink()   # reloading reads the run's own copy
    dyn_sys, sysid_cfg, nm, norm_stats = load_trained_dynamics(model_run.run_id)
    assert type(contract_model(dyn_sys)).__name__ == "EwmaZone"
    rescored = evaluate_run(model_run.run_id, [str(plant_path)], physics_checks=False)
    assert [m.rmse for m in rescored.metrics] == pytest.approx(
        [m.rmse for m in model_run.test_results.metrics])
    assert 0.0 <= policy_run.results.comfort_violation_rate <= 1.0

    frame, timestep = get_data(str(plant_path))
    exported = export_model(
        dyn_sys=dyn_sys, cfg=sysid_cfg, nm_mapping=nm, norm_stats=norm_stats,
        frame=frame, timestep_seconds=timestep, run_id=model_run.run_id,
        out_dir=tmp_path / "pkg", exporter="legacy")
    assert exported.state_width == len(nm["Y"])


def test_every_path_refuses_data_on_another_timestep(tmp_path, monkeypatch):
    """Trained at 300 s, scoring, controller training and both exports stop on
    900 s files, every split replaced or only one, before anything runs or is written."""
    monkeypatch.chdir(tmp_path)
    model_run, policy_run, plant_path = _surrogate_then_policy(
        tmp_path, "mlp", FIXTURES / "nt_model.py")
    jitter = tmp_path / "jitter.csv"
    frame = pd.read_csv(plant_path, parse_dates=["timestamp"])
    frame.loc[8, "timestamp"] += pd.Timedelta(seconds=10)
    frame.to_csv(jitter, index=False)
    evaluate_run(model_run.run_id, [str(jitter)])
    with pytest.raises(ValueError, match="310 s apart"):
        evaluate_run(model_run.run_id, [str(jitter)], timestep_tolerance_seconds=1)
    monkeypatch.setattr(sys, "argv", ["nt", "--run_id", model_run.run_id,
                                      "--data", str(jitter), "--out", str(tmp_path / "strict"),
                                      "--timestep_tolerance_seconds", "0"])
    with pytest.raises(ValueError, match="310 s apart"):
        export_cli.model_main()

    coarse = tmp_path / "coarse.csv"
    pd.read_csv(plant_path, index_col="timestamp").iloc[::3].to_csv(coarse)
    wrong = "rows are 900 s apart, expected 300 s"

    def data_file(name, train, dev, test):
        path = tmp_path / name
        nm = make_nm_mapping()
        path.write_text(yaml.safe_dump({
            "train": str(train), "dev": str(dev), "test": str(test),
            "columns": {role: nm[role] for role in ("Y", "U", "D", "R")}}, allow_unicode=True),
            encoding="utf-8")
        return str(path)

    for paths in ([str(coarse)], [str(plant_path), str(coarse)]):
        with pytest.raises(ValueError, match=f"run {model_run.run_id}, .*{wrong}"):
            evaluate_run(model_run.run_id, paths)

    location = f"sqlite:///{tmp_path / 'mlflow.db'}"
    for splits in ((coarse, coarse, coarse), (plant_path, coarse, plant_path)):
        cfg = make_control_cfg(
            sysid_run_id=model_run.run_id, location=location,
            savedir=str(tmp_path / "control"), progress="silent", plot=False,
            user_hooks_path=str(FIXTURES / "nt_control.py"),
            data_file=data_file("wrong.yaml", *splits))
        with pytest.raises(ValueError, match=wrong):
            train_control(cfg)

    out = tmp_path / "pkg"
    monkeypatch.setattr(sys, "argv", ["nt", "--run_id", model_run.run_id,
                                      "--data", str(coarse), "--out", str(out)])
    with pytest.raises(ValueError, match=wrong):
        export_cli.model_main()

    # The policy run reads the data.yaml it logged: point its test split at 900 s.
    data_file("data.yaml", plant_path, plant_path, coarse)
    monkeypatch.setattr(sys, "argv", ["nt", "--run_id", policy_run.run_id, "--out", str(out)])
    with pytest.raises(ValueError, match=wrong):
        export_cli.policy_main()
    assert not out.exists()


def test_compare_trained_runs_on_explicit_data(tmp_path, monkeypatch):
    from neurotemplate.modeling.cli.compare import publish
    from neurotemplate.modeling.load import resolve_artifacts_dir

    monkeypatch.chdir(tmp_path)
    first, policy, path = _surrogate_then_policy(tmp_path, "mlp", FIXTURES / "nt_model.py")
    results = resolve_artifacts_dir(None, policy.run_id) / "results"
    model_results = resolve_artifacts_dir(None, first.run_id) / "results"
    commands = json.loads((model_results / "command_response.json").read_text())
    assert commands["steps"] == 12
    assert "Delay after command" in (model_results / "command_response.html").read_text()
    assert not (results / "command_response.json").exists()
    references = json.loads((results / "control_metrics.json").read_text())["reference_response"]
    assert (results / "reference_response.html").exists()
    for probes in [commands["response"], references["0"]]:
        assert probes
        for sides in probes.values():
            for side in ("up", "down"):
                assert sides[side]["supported"] + sides[side]["unsupported"] > 0
    # The control fixture rewrites plant.csv with extra reference columns.
    make_raw_df(160).drop(columns="sec_elapsed").rename_axis("timestamp").to_csv(path)
    write_data_file(tmp_path, path)
    cfg = load_config(tmp_path / "modeling.yaml", ModelingConfig, {
        "iters": 2, "location": mlflow.get_tracking_uri(), "spinup": "30m",
        "savedir": str(tmp_path / "second"),
    })
    second = train_model(cfg, config_path=str(tmp_path / "modeling.yaml"))
    path.rename(tmp_path / "moved.csv")
    ids = [first.run_id, second.run_id]
    test = tmp_path / "new.csv"
    make_raw_df(582).drop(columns="sec_elapsed").to_csv(test)
    from neurotemplate.modeling.compare import compare_runs
    rows, _, _, settings = compare_runs(ids, [test])
    assert settings["stride_steps"] == settings["horizon_steps"] == 288
    assert rows.window.nunique() == 2 and rows.lead.max() == 288

    run = publish(ids, [test, tmp_path / "moved.csv"], horizon="1h", stride="30m")
    folder = resolve_artifacts_dir(None, run) / "comparison"
    assert {p.name for p in (folder / "data").iterdir()} == {
        "forecasts.csv", "metrics.csv", "summary.csv", "windows.csv"}
    rows = pd.read_csv(folder / "data/forecasts.csv")
    assert set(rows.run) == set(ids)
    assert rows.groupby(["file", "run"]).origin.nunique().tolist() == [95, 95, 24, 24]
    assert rows.origin.iloc[0] == str(make_raw_df().index[5])
    assert rows.groupby(["run", "output", "window"]).size().eq(12).all()
    assert "30m" in (folder / "summary.html").read_text()
    assert "Forecast origin" in (folder / "trajectories.html").read_text()
    assert "Absolute bias" in (folder / "forecast_errors.html").read_text()
    assert "mae" in pd.read_csv(folder / "data/metrics.csv")
    assert mlflow.get_run(run).data.params["stride_steps"] == "6"
