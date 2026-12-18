"""The planners' solve (`control.solver`): what each window's status says, and that a
window with no finite objective never passes for a plan."""
import pytest
import torch

from neurotemplate.control.solver import FAILED, MAX_ITERS, PATIENCE, SharePlan, solve


def _plan(start):
    start = torch.as_tensor(start, dtype=torch.float32).reshape(-1, 1, 1)
    return SharePlan(torch.zeros(1), torch.ones(1), start)


def _solve(plan, objective, patience=2, max_iters=10):
    return solve(plan, objective, lr=0.05, rtol=1e-3, patience=patience, max_iters=max_iters)


def test_a_window_that_never_scores_finitely_fails_instead_of_converging():
    """The reproduction: start 0.3, always NaN, patience 2, limit 10."""
    plan = _plan([0.3])
    result = _solve(plan, lambda: plan.share.sum((1, 2)) * torch.nan)
    assert result.status == [FAILED] and not result.converged
    assert torch.isinf(result.best).all() and result.failed.all()


def test_one_nan_window_leaves_its_batch_mate_as_solved_alone():
    target = torch.tensor([0.8, 0.8])

    def objective(plan, nan_window):
        def value():
            v = ((plan.share[:, :, 0] - target[:len(plan.share), None]) ** 2).sum(1)
            return v if nan_window is None else torch.where(
                torch.arange(len(v)) == nan_window, torch.nan, v)
        return value

    alone = _plan([0.3])
    solo = _solve(alone, objective(alone, None), patience=5, max_iters=200)
    both = _plan([0.3, 0.3])
    batch = _solve(both, objective(both, 1), patience=5, max_iters=200)
    assert batch.status == [solo.status[0], FAILED] and not batch.converged
    assert torch.equal(batch.best[0], solo.best[0])
    assert torch.equal(both.share[0], alone.share[0])


def test_status_and_best_agree_on_divergence_a_plateau_and_the_budget():
    calls = {"n": 0}

    def diverging():                     # finite twice, then NaN for good
        calls["n"] += 1
        value = (plan.share.sum((1, 2)) - 2.0) ** 2
        return value if calls["n"] <= 2 else value * torch.nan

    plan = _plan([0.3])
    result = _solve(plan, diverging)
    assert result.status == [PATIENCE] and result.diverged.tolist() == [True]
    assert torch.isfinite(result.best).all()

    plan = _plan([0.3])
    result = _solve(plan, lambda: plan.share.sum((1, 2)) * 0 + 4.0)
    assert result.status == [PATIENCE] and result.best.tolist() == [4.0]
    assert result.diverged.tolist() == [False] and result.converged

    plan = _plan([0.3])
    result = _solve(plan, lambda: (plan.share.sum((1, 2)) - 2.0) ** 2, max_iters=3)
    assert result.status == [MAX_ITERS] and result.steps == 3 and not result.converged
    assert result.best.item() == pytest.approx((plan.share.item() - 2.0) ** 2)
