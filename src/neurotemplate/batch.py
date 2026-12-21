"""CPU batch commands. Only the parent expands work and writes the summary."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import secrets
import signal
import time
import traceback

from neurotemplate.common.config import (
    CONTROL_CONFIG_DIR, MODEL_CONFIG_DIR, load_config, parse_set_args, resolve_config_path,
    worker_threads,
)
from neurotemplate.control.config import ControlConfig
from neurotemplate.metrics.seed_summary import aggregate_seeds, render_summary
from neurotemplate.modeling.config import ModelingConfig


@dataclass
class Job:
    path: str
    cfg: ModelingConfig | ControlConfig
    directory: Path


def _train(job, on_start):
    from neurotemplate.common.tracking import load_mlflow
    from neurotemplate.metrics.card import RESULTS_DIR
    from neurotemplate.metrics.run_summary import RUN_SUMMARY_NAME

    cfg = job.cfg
    if isinstance(cfg, ModelingConfig):
        from neurotemplate.common.data_file import check_roles
        from neurotemplate.modeling.train import train_model
        check_roles(cfg.data_file)
        result = train_model(cfg, job.path, on_start=on_start)
        units = {"test_rmse": "normalized", "worst_channel_skill": "dimensionless"}
    else:
        from neurotemplate.control.train import train_control
        result = train_control(cfg, job.path, on_start=on_start)
        units = {"control_violation_rate": "fraction", "control_mean_abs_du": "command units"}

    mlflow = load_mlflow()
    uri = f"runs:/{result.run_id}"
    metrics = mlflow.artifacts.load_dict(f"{uri}/{RUN_SUMMARY_NAME}")["metrics"]
    passed = {}
    if isinstance(cfg, ModelingConfig):
        for channel in result.test_results.metrics:
            key = f"rmse/{channel.name}"
            metrics[key] = channel.rmse
            units[key] = "channel units"
        for check in result.test_results.physics or []:
            key = f"physics/{check.key}"
            metrics[key] = check.value
            passed[key] = bool(check.passed)
        arch = mlflow.artifacts.load_dict(f"{uri}/{RESULTS_DIR}/architecture.json")
        for block in arch["blocks"].values():
            if block.get("network_time_constants_h"):
                key = f"tau_slow/{block['zone']}"
                metrics[key] = max(block["network_time_constants_h"])
                units[key] = "h"

    return dict(metrics={k: float(v) if v is not None and math.isfinite(v) else None
                         for k, v in metrics.items()},
                units={name: units.get(name) for name in metrics}, physics_passed=passed)


def _worker(pipe):
    # Only the dispatcher handles Ctrl-C, including marking unfinished jobs.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.pop("MLFLOW_RUN_ID", None)

    def opened(info):
        pipe.send(dict(run_id=info.run_id, artifacts=info.artifact_uri))

    while (job := pipe.recv()) is not None:
        with (job.directory / "train.log").open("w", buffering=1) as log, \
                redirect_stdout(log), redirect_stderr(log):
            try:
                outcome = dict(status="complete", **_train(job, opened))
            except (Exception, SystemExit) as exc:
                traceback.print_exc()
                outcome = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
            pipe.send(dict(pid=os.getpid(), **outcome))


def _dispatch(jobs, rows, workers, publish):
    """One pipe per process so an abrupt exit loses only its current job."""
    ctx = mp.get_context("spawn")
    pending = ((job, row) for job, row in zip(jobs, rows) if row["status"] == "pending")
    active = {}
    try:
        while True:
            while len(active) < workers:
                pair = next(pending, None)
                if pair is None:
                    break
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_worker, args=(child,))
                process.start()
                child.close()
                active[parent] = (process, *pair)
                _launch(parent, *pair)
            if not active:
                return
            for pipe in wait(active):
                proc, job, row = active[pipe]
                try:
                    row.update(pipe.recv())
                    if row["status"] == "running":
                        publish()
                        continue
                except (EOFError, ConnectionError):
                    proc.join()
                    row.update(status="failed", error=f"Worker exited with code {proc.exitcode}")
                row["elapsed_s"] = time.monotonic() - row.pop("started")
                publish()
                pair = next(pending, None) if proc.is_alive() else None
                if pair:
                    active[pipe] = (proc, *pair)
                    _launch(pipe, *pair)
                else:
                    if proc.is_alive():
                        pipe.send(None)
                    proc.join()
                    pipe.close()
                    del active[pipe]
    finally:
        for pipe, (proc, _, _) in active.items():
            proc.terminate()
            proc.join()
            pipe.close()


def _launch(pipe, job, row):
    row.update(status="running", started=time.monotonic())
    pipe.send(job)


def _expand(configs, root, workers):
    jobs, runs, seen = [], [], set()
    labels = {}
    for path, cfg in configs:
        if cfg.device is not None and str(cfg.device) != "cpu":
            raise ValueError("Batch training requires device=cpu")
        seed = secrets.randbelow(2**31) if cfg.seed == -1 else cfg.seed
        cfg = replace(cfg, seed=seed, device="cpu", threads=worker_threads(cfg.threads, workers))
        cfg.validate()
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Each seed must be -1 or an unsigned 32-bit integer")
        path = labels.setdefault(Path(path).resolve(), str(path))
        key = path, seed
        if key in seen:
            raise ValueError(f"Duplicate seed {seed} for {path}")
        seen.add(key)
        directory = root / str(len(jobs))
        jobs.append(Job(path, replace(cfg, savedir=str(directory / "scratch")), directory))
        runs.append(dict(config=path, seed=seed, threads=cfg.threads,
                         plant=getattr(cfg, "sysid_run_id", None), status="pending",
                         log=str(directory / "train.log")))
        print(f"{path} seed={seed}")
    return jobs, runs


def run_batch(configs, workers, root):
    if workers < 1:
        raise ValueError("--workers must be positive")
    jobs, runs = _expand(configs, root, workers)
    print(f"{len(jobs)} fits, up to {workers} workers. Summary: {root / 'summary.json'}",
          flush=True)
    if root.exists():
        raise ValueError(f"Batch output already exists: {root}")
    root.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        job.directory.mkdir()

    def publish(*, final=False):
        tmp = root / "summary.tmp"
        summary = dict(workers=workers, runs=runs)
        if final:
            summary["aggregates"] = aggregate_seeds(runs)
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        tmp.replace(root / "summary.json")
        if final and summary["aggregates"]:
            report = root / "summary.md"
            report.write_text(render_summary(summary["aggregates"]), encoding="utf-8")
            print(f"Multi-seed report: {report}")

    publish()
    try:
        # Serialize migrations and first experiment creation on a fresh SQLite store.
        from neurotemplate.common.tracking import load_mlflow
        mlflow = load_mlflow()
        for location, exp in dict.fromkeys((j.cfg.location, j.cfg.exp) for j in jobs):
            try:
                client = mlflow.MlflowClient(tracking_uri=location)
                if client.get_experiment_by_name(exp) is None:
                    client.create_experiment(exp)
            except Exception as exc:
                for job, run in zip(jobs, runs):
                    if (job.cfg.location, job.cfg.exp) == (location, exp):
                        run.update(status="failed", error=f"Tracking setup: {exc}", elapsed_s=0)
        _dispatch(jobs, runs, workers, publish)
    finally:
        for run in runs:
            if run["status"] in ("pending", "running"):
                now = time.monotonic()
                run.update(status="incomplete", error="Batch stopped before completion",
                           elapsed_s=now - run.pop("started", now))
        publish(final=True)
        for run, job in zip(runs, jobs):
            if run["status"] != "complete" and "run_id" in run:
                client = mlflow.MlflowClient(tracking_uri=job.cfg.location)
                client.set_terminated(run["run_id"], "FAILED")
    return runs


def _main(cls, config_dir):
    parser = argparse.ArgumentParser(description="Train independent CPU runs.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--seeds", required=True, help="Comma-separated seeds")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--output", type=Path, help="New directory for summary.json and logs")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    overrides = parse_set_args(args.set)
    configs = []
    for name in args.configs:
        path = resolve_config_path(name, None, config_dir)
        cfg = load_config(path, cls, overrides)
        configs.extend((path, replace(cfg, seed=seed)) for seed in seeds)
    root = args.output or Path(f"batch-{secrets.token_hex(5)}")
    rows = run_batch(configs, args.workers, root)
    if any(row["status"] != "complete" for row in rows):
        raise SystemExit(f"Batch failed. See {root / 'summary.json'}")


def model_batch():
    _main(ModelingConfig, MODEL_CONFIG_DIR)


def control_batch():
    _main(ControlConfig, CONTROL_CONFIG_DIR)
