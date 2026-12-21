"""
One tracked sys-id training run, start to finish — `nt model train` without
the command line:

    from neurotemplate.common.config import load_config
    from neurotemplate.modeling.config import ModelingConfig
    from neurotemplate.modeling.train import train_model

    cfg = load_config("model_configs/modeling.yaml", ModelingConfig,
                      {"iters": 4})
    run = train_model(cfg)
    run.run_id, run.test_results.metrics

Data prep is pipeline.prepare_data; training, eval, plotting and the
reportcard are pipeline.train_and_evaluate. This file owns the MLflow run
around them.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import multiprocessing
import tempfile
from typing import Optional

from neurotemplate._typing import beartype

from neurotemplate.metrics.run_summary import write_run_summary
from neurotemplate.common.config import worker_threads
from neurotemplate.common.tracking import tracked_run
from neurotemplate.hooks import MODELING_SNAPSHOT, load_modeling_hooks, snapshot_hooks
from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.modeling.dynamics import block_families, family_lines
from neurotemplate.modeling.experiment import resolve_device, set_seeds, set_threads
from neurotemplate.modeling.pipeline import (
    TrainedModel, fit_member, prepare_data, run_summary_metrics, train_and_evaluate,
)

#: Loss terms echoed to stdout at each evaluation, and the substrings of the metric
#: keys logged to MLflow.
STDOUT_METRICS = ["train_loss", "train_ref_loss", "train_grad_penalty", "dev_loss"]
LOGGED_METRICS = ["train_loss", "dev_loss", "ref_loss", "grad_penalty", "time",
                  "rmse"]


def train_member(cfg, index):
    """Rebuild hooks inside the spawned process, including local Python classes."""
    cfg.device = resolve_device("cpu")
    set_threads(cfg.threads)
    set_seeds(cfg.seed)
    with tempfile.TemporaryDirectory() as scratch:
        cfg.savedir = scratch
        data = prepare_data(cfg, load_modeling_hooks(cfg))
        return fit_member(cfg, index, data)


@beartype
def train_model(cfg: ModelingConfig,
                config_path: Optional[str] = None, *, on_start=None,
                deferred_report=None) -> TrainedModel:
    """Train, evaluate and log one model as its own MLflow run.

    `cfg` comes from `load_config` or is built in code; it is validated
    here and not modified: the run resolves its device, seed and run name
    on a copy.
    `config_path` is the file `cfg` came from, recorded in the run summary;
    None for a config built in code.
    """
    cfg = deepcopy(cfg)
    cfg.validate()
    workers = min(cfg.ensemble_workers, cfg.ensemble_seeds)
    parallel = deferred_report is None and workers > 1
    if parallel:
        if cfg.device is not None and str(cfg.device) != "cpu":
            raise ValueError("Parallel ensembles require device=cpu")
        cfg.device = "cpu"
        cfg.threads = worker_threads(cfg.threads, workers)
    cfg.device = resolve_device(cfg.device)
    set_threads(cfg.threads)
    cfg.seed = set_seeds(cfg.seed)
    if parallel and cfg.progress != "silent":
        print(f"Ensemble seeds {list(range(cfg.seed, cfg.seed + cfg.ensemble_seeds))}, "
              f"up to {workers} CPU workers, {cfg.threads} threads each")
    hooks = load_modeling_hooks(cfg)

    original = deepcopy(cfg) if parallel else None
    data = prepare_data(cfg, hooks)
    families = block_families(cfg, data.nm_mapping, data.block_spec)
    if data.block_spec and cfg.progress != "silent":
        print("Blocks:\n" + "\n".join(family_lines(cfg, data.nm_mapping, data.block_spec)))

    names = dict.fromkeys(family.upper() for _, family, _ in families)
    cfg.run = " + ".join(names) + " " + cfg.run

    with ExitStack() as stack:
        logger = stack.enter_context(tracked_run(
            cfg, stdout=STDOUT_METRICS, logout=LOGGED_METRICS,
            defer_completion=deferred_report is not None))
        futures = None
        if parallel:
            # The calling process fits the primary and counts against the cap.
            pool = ProcessPoolExecutor(workers - 1, mp_context=multiprocessing.get_context("spawn"))
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
            futures = [pool.submit(train_member, original, i)
                       for i in range(1, cfg.ensemble_seeds)]
        if on_start is not None:
            on_start(logger.run.info)
        snapshot_hooks(hooks, MODELING_SNAPSHOT, logger)
        result = train_and_evaluate(cfg, logger=logger, member_futures=futures,
                                    deferred_report=deferred_report, **vars(data))
        write_run_summary(
            logger, stage="model", config_path=config_path, cfg=cfg,
            metrics=run_summary_metrics(result.test_results),
            mapping=data.nm_mapping,
        )
    return result
