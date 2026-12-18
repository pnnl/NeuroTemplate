"""The training loop's budget and schedule (`common.fit`)."""

import itertools

import pytest
import torch

from neurotemplate.common.fit import EVALUATIONS, FINAL_SHARE, NonfiniteUpdate, fit, schedule
from neurotemplate.common.progress import Progress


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
    fitted = fit(problem, optimizer, itertools.repeat({}), [{}], iters=EVALUATIONS,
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
    with pytest.raises(NonfiniteUpdate, match="training loss is nan at step 1"):
        fit(Failing(bad_step=1, kind="nan"), torch.optim.Adam([torch.nn.Parameter(
            torch.tensor(1.0))]), itertools.repeat({}), [{}], iters=EVALUATIONS,
            device="cpu", progress=Progress("silent"))


@pytest.mark.parametrize("kind, stage", [("nan", "training loss"), ("inf", "gradient norm")])
def test_a_nonfinite_step_stops_before_the_update(kind, stage):
    problem = Failing(bad_step=3, kind=kind)
    optimizer = torch.optim.Adam(problem.parameters(), lr=0.1)
    with pytest.raises(NonfiniteUpdate, match=f"{stage} is .* at step 3.*learning rate"):
        fit(problem, optimizer, itertools.repeat({}), [{}], iters=EVALUATIONS,
            device="cpu", progress=Progress("silent"))
    before, after = problem.seen[-1], problem.weight.detach()
    assert torch.isfinite(after) and torch.equal(after, before)
    assert not torch.equal(after, problem.seen[0])    # the two good steps were taken


def test_a_negative_infinite_dev_loss_is_never_the_best():
    devs = [2.0, float("-inf"), 0.5] + [1.0] * (EVALUATIONS - 3)
    problem = Scripted(devs)
    fitted = fit(problem, torch.optim.Adam(problem.parameters(), lr=0.1),
                 itertools.repeat({}), [{}], iters=EVALUATIONS, device="cpu",
                 progress=Progress("silent"))
    assert fitted.best_dev == 0.5

    progress = Progress("silent")
    progress.start(9)
    progress.update(1, 1.0, float("-inf"))
    with pytest.raises(RuntimeError, match="No finite dev loss"):
        progress.finish()
