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
    # A new run-summary metric can arrive before a unit is registered.
    hook = tmp_path / "extra.py"
    hook.write_text((FIXTURES / "nt_model.py").read_text() + """
from neurotemplate.modeling import train
original = train.run_summary_metrics
train.run_summary_metrics = lambda result: dict(original(result), test_mae=0.75)
""")
    first = replace(model, seed=1, user_hooks_path=str(hook))
    second = replace(model, model="nssm", predicts="value", seed=2)
    models = run_batch([("first", first), ("second", second)],
                       2, tmp_path / "models")
    assert all(row["status"] == "complete" for row in models), models
    from mlflow import MlflowClient
    client = MlflowClient(tracking_uri=model.location)
    assert client.get_run(models[0]["run_id"]).info.status == "FINISHED"
    assert models[0]["metrics"]["test_mae"] == 0.75
    assert models[0]["units"]["test_mae"] is None
    assert "test_mae" not in models[1]["metrics"]
    controls = [(str(i), replace(control, sysid_run_id=row["run_id"]))
                for i, row in enumerate(models)]
    controls.append(("0", replace(controls[0][1], seed=11)))
    controls.append(("broken", replace(control, sysid_run_id="missing")))
    policies = run_batch(controls, 2, tmp_path / "controls")
    assert policies[-1]["status"] == "failed" and policies[-1]["error"]
    assert len({r["run_id"] for r in models + policies[:2]}) == 4
    for model_row, policy, model_cfg in zip(models, policies, (first, second)):
        assert policy["plant"] == model_row["run_id"]
        for row, report in [(model_row, "reportcard.md"), (policy, "control_reportcard.md")]:
            assert row["status"] == "complete"
            assert row["units"].keys() == row["metrics"].keys()
            artifacts = Path(row["artifacts"].removeprefix("file://"))
            assert (artifacts / report).exists()
            snapshot, cfg = (("nt_model.py", model_cfg) if row is model_row
                             else ("nt_control.py", control))
            assert (artifacts / snapshot).read_text() == Path(cfg.user_hooks_path).read_text()
    summary = json.loads(Path("controls/summary.json").read_text())
    assert summary["runs"] == policies
    group, = summary["aggregates"]
    assert group["plant"] == models[0]["run_id"]
    assert group["completed"] == group["total"] == 2
    assert group["metrics"]["control_violation_rate"]["count"] == 2


def test_batch_rejects_gpu(tmp_path):
    with pytest.raises(ValueError, match="cpu"):
        run_batch([("model", ModelingConfig(device="cuda"))], 2, tmp_path / "out")


def test_random_batch_seed_matches_standalone(tmp_path, monkeypatch):
    from neurotemplate.modeling.train import train_model

    monkeypatch.chdir(tmp_path)
    model, _ = configs(tmp_path)
    run, = run_batch([("fixture", model)], 1, tmp_path / "pool")
    assert run["seed"] >= 0
    serial = train_model(replace(model, seed=run["seed"]))
    assert run["metrics"]["test_rmse"] == serial.test_results.normalized_rmse


def test_interruption_joins_workers_and_preserves_completed_jobs(tmp_path, monkeypatch):
    import multiprocessing
    from neurotemplate import batch

    monkeypatch.chdir(tmp_path)
    cfg, _ = configs(tmp_path)
    launch = batch._launch

    def interrupt(pipe, job, row):
        launch(pipe, job, row)
        if job.path == "second":
            raise KeyboardInterrupt

    monkeypatch.setattr(batch, "_launch", interrupt)
    children = set(multiprocessing.active_children())
    with pytest.raises(KeyboardInterrupt):
        run_batch([("first", cfg), ("second", cfg)], 1, tmp_path / "out")
    runs = json.loads(Path("out/summary.json").read_text())["runs"]
    assert [r["status"] for r in runs] == ["complete", "incomplete"]
    assert set(multiprocessing.active_children()) <= children


def test_duplicate_seeds_rejected_before_launch(tmp_path):
    cfg = ModelingConfig(seed=10)
    with pytest.raises(ValueError, match="Duplicate seed 10"):
        run_batch([("a", cfg), ("./a", cfg)], 4, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cli_seed_replay_records_identical_draws_and_evaluation(tmp_path, monkeypatch):
    import yaml
    from neurotemplate.cli import main

    monkeypatch.chdir(tmp_path)
    cfg, _ = configs(tmp_path)
    hook = tmp_path / "record.py"
    hook.write_text("""
from neurotemplate.common.sampler import WindowSampler
from neurotemplate.modeling import pipeline

draw = WindowSampler.draw_starts
windows = pipeline.get_sw_dict_multi

def record_draw(self):
    result = draw(self)
    print("draw", result.tolist())
    return result

def record_windows(*args, **kwargs):
    data = windows(*args, **kwargs)
    print("origins", data["source_idx"].tolist(), data["t"][:, 0].tolist())
    return data

WindowSampler.draw_starts = record_draw
pipeline.get_sw_dict_multi = record_windows
""")
    cfg.user_hooks_path = str(hook)
    Path("fixture.yaml").write_text(yaml.safe_dump(cfg.asdict()))

    def launch(workers):
        out = Path(str(workers))
        main(["model", "batch", "--configs", "fixture.yaml", "--seeds", "5,17",
              "--workers", str(workers), "--output", str(out)])
        summary = json.loads((out / "summary.json").read_text())
        rows = summary["runs"]
        group, = summary["aggregates"]
        assert group["seeds"] == [5, 17]
        assert group["status"] == "complete"
        assert group["metrics"]["test_rmse"]["median"] == sum(
            r["metrics"]["test_rmse"] for r in rows) / 2
        assert any(k.startswith("rmse/") for k in group["metrics"])
        assert "2/2 runs complete" in (out / "summary.md").read_text()
        assert [r["seed"] for r in rows] == [5, 17]
        assert len({r["run_id"] for r in rows}) == 2
        for row in rows:
            artifacts = Path(row["artifacts"].removeprefix("file://"))
            assert (artifacts / "best_model_state_dict.pth").is_file()
            assert (artifacts / "reportcard.md").is_file()
        records = [[line for line in Path(m["log"]).read_text().splitlines()
                    if line.startswith(("draw ", "origins "))] for m in rows]
        assert records[0] and records[0] != records[1]
        assert [s for s in records[0] if s.startswith("origins ")] == [
            s for s in records[1] if s.startswith("origins ")]
        return records, [r["metrics"] for r in rows], group

    assert launch(1) == launch(2)


def test_worker_exit_and_out_of_order_completion(tmp_path, monkeypatch):
    """Hold the first fit until the second fit completes, then lose a worker."""
    monkeypatch.chdir(tmp_path)
    cfg, _ = configs(tmp_path)
    hook = tmp_path / "order.py"
    hook.write_text("""
import json
import os
from pathlib import Path
import time

def block_mapping(mapping, cfg):
    if cfg.seed == 30:
        os._exit(17)
    if Path(cfg.savedir).parent.name == "0":
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            runs = json.loads(Path("pool/summary.json").read_text())["runs"]
            if runs[1]["status"] == "complete":
                return None
            time.sleep(.05)
        raise RuntimeError("second seed never ran concurrently")
""")
    model = replace(cfg, user_hooks_path=str(hook))
    runs = run_batch([("model", replace(model, seed=s)) for s in [10, 20, 30, 40]],
                     2, tmp_path / "pool")
    assert [r["status"] for r in runs] == ["complete", "complete", "failed", "complete"]
    assert "code 17" in runs[2]["error"]
    group, = json.loads(Path("pool/summary.json").read_text())["aggregates"]
    assert group["completed"] == 3 and group["status"] == "incomplete"
    assert group["metrics"]["test_rmse"]["count"] == 3
    assert "3/4 runs complete" in Path("pool/summary.md").read_text()


def test_automatic_thread_budget(tmp_path, monkeypatch):
    from neurotemplate.batch import _expand
    monkeypatch.setattr("os.cpu_count", lambda: 12)
    cfg = ModelingConfig(threads=None)
    jobs, runs = _expand([("a", cfg), ("b", replace(cfg, threads=2))], tmp_path, 4)
    assert [j.cfg.threads for j in jobs] == [3, 2]
    assert [r["threads"] for r in runs] == [3, 2]
    jobs, _ = _expand([("a", cfg)], tmp_path, 24)
    assert jobs[0].cfg.threads == 1


def test_summary_separates_configs_and_counts_available_metrics():
    from neurotemplate.metrics.seed_summary import aggregate_seeds, render_summary

    def run(config, seed, value):
        return dict(config=config, seed=seed, plant=None, status="complete",
                    metrics={"tau_slow/room": value, "physics/decay | room": value},
                    units={"tau_slow/room": "h"}, physics_passed={"physics/decay | room": seed == 1})

    groups = aggregate_seeds([run("a", 1, 2), run("b", 1, 10), run("a", 2, 4),
                              run("b", 2, None), run("single", 1, 0)])
    first, second = groups
    assert first["metrics"]["tau_slow/room"] == dict(min=2, median=3, max=4, unit="h", count=2)
    assert first["metrics"]["physics/decay | room"]["passed"] == 1
    assert second["metrics"]["tau_slow/room"]["count"] == 1
    assert second["metrics"]["tau_slow/room"]["median"] == 10
    assert r"decay \| room" in render_summary(groups)
