"""The training loop's budget and schedule (`common.fit`)."""

import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from neurotemplate.common.data_utils import compute_norm_stats
from neurotemplate.common.fit import EVALUATIONS, FINAL_SHARE, _score_dev, fit, schedule
from neurotemplate.common.progress import Progress
from neurotemplate.common.sampler import fixed_batches
from neurotemplate.control.closed_loop import build_closed_loop, build_control_loss, build_problem
from neurotemplate.control.policy import build_policy
from neurotemplate.control.windows import build_loaders
from neurotemplate.modeling.experiment import build_trainer
from control_fixtures import full_setup
from fake_logger import FakeLogger
from model_fixtures import trainable_cfg


class Scripted(torch.nn.Module):
    """One weight to train; the dev losses it reports are given in advance."""

    def __init__(self, devs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.devs = iter(devs)

    def forward(self, batch):
        if self.training:
            return {"train_loss": 3.0 * self.weight ** 2}
        return {"dev_loss": torch.tensor(next(self.devs))}


def test_fit_runs_its_budget_on_the_schedule_and_keeps_the_best_dev():
    share = schedule(100)
    assert share(0) == pytest.approx(1 / 5)       # ramps over 5% of the steps
    assert share(4) == pytest.approx(1.0)         # to the peak
    assert share(99) == pytest.approx(FINAL_SHARE, abs=1e-3)

    # One evaluation per step at this budget; the best is the one kept, not the last.
    devs = [3.0, 2.0, 0.5] + [1.0] * (EVALUATIONS - 3)
    problem = Scripted(devs)
    optimizer = torch.optim.Adam(problem.parameters(), lr=0.1)
    fitted = fit(problem, optimizer, itertools.repeat({}), [{"x": torch.zeros(1)}],
                 iters=EVALUATIONS,
                 device="cpu", progress=Progress("silent"))
    assert fitted.best_dev == 0.5
    assert torch.equal(problem.weight.detach(), fitted.best_state["weight"])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * schedule(EVALUATIONS)(EVALUATIONS))


class Failing(torch.nn.Module):
    """One weight; the training loss turns bad at `bad_step`, as `kind` says. Records
    the weight each training step sees, so the last entry is the weight before it."""

    def __init__(self, bad_step: int, kind: str, devs=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.bad_step, self.kind, self.seen = bad_step, kind, []
        self.devs = iter(devs or [])

    def forward(self, batch):
        if not self.training:
            return {"dev_loss": torch.tensor(next(self.devs, 1.0))}
        self.seen.append(self.weight.detach().clone())
        loss = 3.0 * self.weight ** 2
        if len(self.seen) == self.bad_step:
            loss = loss * torch.nan if self.kind == "nan" else _InfiniteGradient.apply(loss)
        return {"train_loss": loss}


class _InfiniteGradient(torch.autograd.Function):
    """Identity forward, infinite gradient back: a finite loss with an infinite gradient."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * torch.inf


def test_a_nan_first_loss_stops_with_the_same_exception():
    problem = Failing(bad_step=1, kind="nan")
    with pytest.raises(RuntimeError, match="training loss is nan at step 1"):
        fit(problem, torch.optim.Adam(problem.parameters()), itertools.repeat({}), [{"x": torch.zeros(1)}],
            iters=EVALUATIONS, device="cpu", progress=Progress("silent"))


@pytest.mark.parametrize("kind, stage", [("nan", "training loss"), ("inf", "gradient norm")])
def test_a_nonfinite_step_stops_before_the_update(kind, stage):
    problem = Failing(bad_step=3, kind=kind)
    optimizer = torch.optim.Adam(problem.parameters(), lr=0.1)
    with pytest.raises(RuntimeError, match=f"{stage} is .* at step 3.*learning rate"):
        fit(problem, optimizer, itertools.repeat({}), [{"x": torch.zeros(1)}], iters=EVALUATIONS,
            device="cpu", progress=Progress("silent"))
    before, after = problem.seen[-1], problem.weight.detach()
    assert torch.isfinite(after) and torch.equal(after, before)
    assert not torch.equal(after, problem.seen[0])    # the two good steps were taken


def test_a_negative_infinite_dev_loss_is_never_the_best():
    devs = [2.0, float("-inf"), 0.5] + [1.0] * (EVALUATIONS - 3)
    problem = Scripted(devs)
    fitted = fit(problem, torch.optim.Adam(problem.parameters(), lr=0.1),
                 itertools.repeat({}), [{"x": torch.zeros(1)}], iters=EVALUATIONS, device="cpu",
                 progress=Progress("silent"))
    assert fitted.best_dev == 0.5

    progress = Progress("silent")
    progress.start(9)
    progress.update(1, 1.0, float("-inf"))
    with pytest.raises(RuntimeError, match="No finite dev loss"):
        progress.finish()


class TwoCheckpoints(torch.nn.Module):
    """Scores each dev window from the batch: `a` at the first evaluation, `b` at the second."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.steps = 0
        self.first = None   # the weights the first evaluation scored

    def forward(self, batch):
        if self.training:
            self.steps += 1
            return {"train_loss": 3.0 * self.weight ** 2}
        if self.steps == 1:
            self.first = self.weight.detach().clone()
        losses = batch["a"] if self.steps == 1 else batch["b"]
        return {"dev_loss": losses.mean()}


def _fit_two_checkpoints(a, b, batch_size, logger=None):
    problem = TwoCheckpoints()
    optimizer = torch.optim.Adam(problem.parameters(), lr=0.1)
    dev = fixed_batches({"a": torch.tensor(a), "b": torch.tensor(b)}, batch_size, "dev")
    fitted = fit(problem, optimizer, itertools.repeat({}), dev, iters=2, device="cpu",
                 progress=Progress("silent"), logger=logger)
    return problem, fitted, problem.first


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8])
def test_every_dev_window_counts_once_whatever_the_batch_size(batch_size):
    # Losses 0, 0, 9 score 3 and beat a rival scoring 4 everywhere; equal batch
    # means used to score them 4.5 at batch size 2.
    logger = FakeLogger()
    problem, fitted, first = _fit_two_checkpoints([0.0, 0.0, 9.0], [4.0, 4.0, 4.0],
                                                  batch_size, logger)
    assert fitted.best_dev == pytest.approx(3.0)
    assert torch.equal(fitted.best_state["weight"], first)
    assert torch.equal(problem.weight.detach(), first)
    assert logger.metrics["mean_dev_loss"].item() == pytest.approx(4.0)   # the last evaluation
    assert logger.metrics["dev_loss"].item() == pytest.approx(4.0)


def test_a_worst_last_batch_is_logged_and_selected_by_the_full_dev_mean():
    # The short tail holds the worst loss; the second checkpoint has the lower full mean.
    logger = FakeLogger()
    problem, fitted, first = _fit_two_checkpoints([1.0, 1.0, 1.0], [0.0, 0.0, 2.0], 2, logger)
    assert fitted.best_dev == pytest.approx(2 / 3)
    assert logger.metrics["mean_dev_loss"].item() == pytest.approx(fitted.best_dev)
    assert not torch.equal(fitted.best_state["weight"], first)
    assert torch.equal(problem.weight.detach(), fitted.best_state["weight"])


def _concatenated(batches):
    keys = [k for k in batches[0] if isinstance(batches[0][k], torch.Tensor)]
    return [{**{k: torch.cat([b[k] for b in batches]) for k in keys}, "name": "dev"}]


def _windows(batch):
    return next(v for v in batch.values() if isinstance(v, torch.Tensor)).shape[0]


def _assert_batching_does_not_change_the_score(problem, batches):
    assert len(batches) > 1 and _windows(batches[-1]) < _windows(batches[0])   # a short tail
    split = _score_dev(problem, batches, "cpu")["dev_loss"]
    whole = _score_dev(problem, _concatenated(batches), "cpu")["dev_loss"]
    assert split.item() == pytest.approx(whole.item(), rel=1e-5)


def _frame(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(n)
    return pd.DataFrame({
        "y0": rng.normal(20.0, 2.0, n), "u0": rng.uniform(0.0, 1.0, n),
        "d0": rng.normal(15.0, 5.0, n), "sec_elapsed": np.arange(n) * 300.0,
    })


def test_the_model_dev_score_matches_one_concatenated_evaluation(tmp_path):
    nm = {"Y": ["y0"], "U": ["u0"], "D": ["d0"], "t": ["sec_elapsed"]}
    cfg = trainable_cfg(tmp_path, nm, batch_size=3, dev_stride="5m")
    dev = [_frame(40), _frame(27)]
    problem, _, _, batches = build_trainer(
        cfg=cfg, train_dfs=dev, dev_dfs=dev, nm_mapping=nm, grad_masks={},
        norm_stats=compute_norm_stats(dev[0], norm_type=cfg.norm_type))
    _assert_batching_does_not_change_the_score(problem, batches)


def test_the_policy_dev_score_matches_one_concatenated_evaluation():
    s = full_setup(batch_size=3)
    cfg, sysid_cfg, nm = s["cfg"], s["sysid_cfg"], s["nm"]
    policy = build_policy(cfg, sysid_cfg, nm, s["norm_stats"])
    problem = build_problem(build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg),
                            build_control_loss(cfg, sysid_cfg, nm))
    frames = [s["frame"], s["frame"].iloc[:60]]
    _, batches = build_loaders(cfg, sysid_cfg, nm, frames, frames)
    _assert_batching_does_not_change_the_score(problem, batches)
