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
    assert json.loads(Path("controls/summary.json").read_text())["runs"] == policies


def test_batch_rejects_gpu(tmp_path):
    with pytest.raises(ValueError, match="cpu"):
        run_batch([("model", ModelingConfig(device="cuda"))], 2, tmp_path / "out")


def test_shared_pool_matches_serial_ensemble(tmp_path, monkeypatch):
    from dataclasses import asdict
    from neurotemplate.modeling.train import train_model

    monkeypatch.chdir(tmp_path)
    model, _ = configs(tmp_path)
    cfg = replace(model, ensemble_seeds=3, seed=-1, ensemble_workers=3)
    runs = run_batch([("first", cfg), ("second", replace(cfg, seed=2))], 2, tmp_path / "pool")
    assert all(r["status"] == "complete" for r in runs), runs
    assert len({m["pid"] for r in runs for m in r["members"]}) == 2
    seed = runs[0]["seed"]
    assert [m["seed"] for m in runs[0]["members"]] == list(range(seed, seed + 3))
    serial = train_model(replace(cfg, seed=seed, ensemble_workers=1))
    assert runs[0]["spread"] == asdict(serial.ensemble)
    assert runs[0]["metrics"]["test_rmse"] == serial.test_results.normalized_rmse
    parallel = train_model(replace(cfg, seed=seed, ensemble_workers=2))
    assert parallel.ensemble == serial.ensemble
    assert parallel.test_results.metrics == serial.test_results.metrics
    report = Path(runs[0]["artifacts"].removeprefix("file://")) / "reportcard.md"
    from neurotemplate.common.tracking import artifact_file
    serial_card = artifact_file(serial.run_id, "reportcard.md").read_text()
    heading = "## Seed ensemble spread"
    assert "Across **3** seeds" in report.read_text()
    assert report.read_text().split(heading)[1] == serial_card.split(heading)[1]


def test_member_failure_one_worker_preserves_independent_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg, _ = configs(tmp_path)
    hook = tmp_path / "fault.py"
    hook.write_text("""
def block_mapping(mapping, cfg):
    if not cfg.savedir.endswith("scratch"):
        raise ValueError("member failed")
""")
    broken = replace(cfg, seed=42, ensemble_seeds=2, user_hooks_path=str(hook))
    failed, good = run_batch([("broken", broken), ("good", cfg)], 1, tmp_path / "out")
    assert failed["status"] == "failed" and "seed 43: ValueError: member failed" in failed["error"]
    assert "spread" not in failed
    assert not (Path(failed["artifacts"].removeprefix("file://")) / "reportcard.md").exists()
    assert good["status"] == "complete"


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


def test_expansion_and_overlap(tmp_path, capsys):
    from neurotemplate.batch import _expand
    cfg = ModelingConfig(ensemble_seeds=8, seed=10)
    jobs, _ = _expand([("a", cfg), ("a", replace(cfg, seed=17))], tmp_path, 4)
    assert len(jobs) == 16
    assert "overlapping seed 17" in capsys.readouterr().out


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
        main(["model", "batch", "--configs", "fixture.yaml", "--seeds", "5",
              "--set", "ensemble_seeds=2", "--workers", str(workers), "--output", str(out)])
        row = json.loads((out / "summary.json").read_text())["runs"][0]
        records = [[line for line in Path(m["log"]).read_text().splitlines()
                    if line.startswith(("draw ", "origins "))] for m in row["members"]]
        assert records[0] and records[0] != records[1]
        assert [s for s in records[0] if s.startswith("origins ")] == [
            s for s in records[1] if s.startswith("origins ")]
        return records, row["metrics"], row["spread"]

    assert launch(1) == launch(2)


def test_worker_exit_and_late_primary(tmp_path, monkeypatch):
    """Hold the primary until the second fit completes, then lose a worker."""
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
            members = json.loads(Path("pool/summary.json").read_text())["runs"][0]["members"]
            if members[1]["status"] == "complete":
                return None
            time.sleep(.05)
        raise RuntimeError("extra member never ran concurrently")
""")
    model = replace(cfg, user_hooks_path=str(hook))
    runs = run_batch([("late", replace(model, seed=10, ensemble_seeds=2)),
                      ("crash", replace(model, seed=30)),
                      ("remaining", replace(model, seed=40))], 2, tmp_path / "pool")
    assert [r["status"] for r in runs] == ["complete", "failed", "complete"]
    assert runs[0]["spread"]["n_seeds"] == 2
    assert "code 17" in runs[1]["error"]


def test_automatic_thread_budget(tmp_path, monkeypatch):
    from neurotemplate.batch import _expand
    monkeypatch.setattr("os.cpu_count", lambda: 12)
    cfg = ModelingConfig(threads=None, ensemble_seeds=3)
    jobs, runs = _expand([("a", cfg), ("b", replace(cfg, threads=2))], tmp_path, 4)
    assert [j.cfg.threads for j in jobs] == [3, 3, 3, 2, 2, 2]
    assert [r["threads"] for r in runs] == [3, 2]
    jobs, _ = _expand([("a", cfg)], tmp_path, 24)
    assert jobs[0].cfg.threads == 1


def test_primary_failure_cancels_pending_members(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from neurotemplate.modeling import train
    monkeypatch.chdir(tmp_path)
    model, _ = configs(tmp_path)
    executor = Mock()
    monkeypatch.setattr(train, "ProcessPoolExecutor", executor)
    monkeypatch.setattr(train, "train_and_evaluate", Mock(side_effect=ValueError("primary")))
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    threads = Mock()
    monkeypatch.setattr(train, "set_threads", threads)
    with pytest.raises(ValueError, match="primary"):
        train.train_model(replace(model, threads=None, ensemble_seeds=5, ensemble_workers=2))
    threads.assert_called_once_with(2)
    pool = executor.return_value
    assert pool.submit.call_count == 4
    assert all(call.args[1].threads == 2 for call in pool.submit.call_args_list)
    pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
