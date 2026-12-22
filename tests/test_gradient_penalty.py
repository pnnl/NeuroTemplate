"""The sampled gradient sign penalty scores each declared sign against its own
(output, input) pair and nothing else, summed over the history_steps lags, and
averaged over the declared pairs only."""

import torch

from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.modeling.gradient_sampling import SampledGradientPenalty


class _Linear(torch.nn.Module):
    """y_next = sum_k W[k] @ u_k over a two-step window (oldest first), so
    d(y_i)/d(u_j) at lag k = W[k, i, j] exactly. A [ny, nu] weight acts on
    the newest step only."""

    def __init__(self, weights: torch.Tensor):
        super().__init__()
        if weights.dim() == 2:
            weights = torch.stack([torch.zeros_like(weights), weights])
        self.w = weights
        self.history_steps, self.ny, self.nu = weights.shape
        self.nd, self.hinges = 1, None

    def sign_step(self, y, u, d):
        return torch.einsum("kij,bkj->bi", self.w, u)


def _penalty(weights: torch.Tensor, mask: torch.Tensor) -> float:
    cfg = ModelingConfig()
    from model_fixtures import unit_stats
    model = _Linear(weights)
    mapping = {"Y": [f"y{i}" for i in range(model.ny)],
               "U": [f"u{i}" for i in range(model.nu)], "D": ["d"]}
    penalty = SampledGradientPenalty(model, {"U": mask}, 8, "cpu", cfg, mapping, unit_stats(mapping))
    return float(penalty.compute())


def _mask(ny: int, nu: int, entries: dict) -> torch.Tensor:
    mask = torch.zeros(1, 1, ny, nu, dtype=torch.int8)
    for (i, j), sign in entries.items():
        mask[0, 0, i, j] = sign
    return mask


def test_a_single_input_column_constrains_only_its_declared_output():
    # One U column, two outputs; only output 0 has a declared sign (+1), and
    # it is obeyed. Output 1 responds negatively, which nothing forbids.
    weights = torch.tensor([[2.0], [-3.0]])
    assert _penalty(weights, _mask(2, 1, {(0, 0): 1})) == 0.0


def test_a_negative_older_lag_is_allowed_when_the_sum_obeys_the_sign():
    # Older lag -1, newest +3: the sustained response is +2, which obeys +1.
    weights = torch.tensor([[[-1.0]], [[3.0]]])
    assert _penalty(weights, _mask(1, 1, {(0, 0): 1})) == 0.0


def test_a_sum_over_lags_that_violates_the_sign_is_penalised():
    # Newest lag alone obeys +1, but the older lag drags the sum negative.
    weights = torch.tensor([[[-3.0]], [[1.0]]])
    assert _penalty(weights, _mask(1, 1, {(0, 0): 1})) > 0.0


def test_physical_bounds_and_setpoint_signs():
    from model_fixtures import unit_stats
    from neurotemplate.modeling.hinge import Hinges
    import pytest

    mapping = {"Y": ["T"], "U": ["heat", "low", "high"], "D": ["sun", "fixed"]}
    stats = unit_stats(mapping)
    stats["T"].update(min=20, max=25)
    stats["heat"].update(min=0, max=10, stretch=10, norm_type="min_max")
    stats["low"].update(min=19, max=24)
    stats["high"].update(min=21, max=26)
    stats["sun"].update(min=0, max=500, shift=250, stretch=100, norm_type="z_score")
    stats["fixed"].update(min=3, max=3, stretch=3, norm_type="abs_max")
    cfg = ModelingConfig(grad_bounds={"heat": [1, 9], "high": [["low", 1], 30], "low": [15, 25]})
    weights = torch.tensor([[-2., -100., 100.]], requires_grad=True)
    model = _Linear(weights)
    model.hinges = Hinges({"low": {"map": "relu", "target": "T"}}, mapping, stats)
    def penalty(j):
        return SampledGradientPenalty(model, {"U": _mask(1, 3, {(0, j): 1})},
                                      256, "cpu", cfg, mapping, stats)
    assert penalty(1).compute().item() == 100
    assert penalty(2).compute().item() == 0
    check = penalty(0)
    torch.manual_seed(7)
    y, u, d = check._sample()
    torch.manual_seed(7)
    assert torch.equal(y, check._sample()[0])
    assert 20 <= y.min() < 21 and 24 < y.max() <= 25
    assert u[..., 1].min() < 16 and u[..., 2].max() > 29
    assert (u[..., 2] >= u[..., 1] + 1).all() and u[..., 2].max() <= 30
    assert .1 <= u[..., 0].min() and u[..., 0].max() <= .9
    assert (d[..., 1] == 1).all() and d[..., 0].abs().max() <= 2.5
    assert ((y[:, 0, 0] > 24) & (u[:, 0, 0] < .3)).any()
    cfg.grad_bounds = {"high": [["low", 4], ["low", 4]], "low": ["T", "T"], "T": ["sun", "sun"]}
    y2, u2, d2 = penalty(0)._sample()
    torch.testing.assert_close((y2[..., 0] - 250) / 100, d2[..., 0])
    torch.testing.assert_close(u2[..., 2], y2[..., 0] + 4)
    for invalid in ({"low": ["high", 30], "high": ["low", 25]},
                    {"low": ["missing", 30]}, {"low": ["T", 10]}, {"low": [2, 1]}):
        cfg.grad_bounds = invalid
        with pytest.raises(ValueError, match="grad_bounds"):
            penalty(0)._sample()
    loss = check.compute()
    assert loss.item() == 2
    assert torch.equal(torch.autograd.grad(loss, weights)[0], torch.tensor([[-1., 0., 0.]]))


def test_penalty_restores_state_on_failure():
    import pytest
    from model_fixtures import unit_stats

    class Broken(_Linear):
        state = "warm"

        def rollout_state(self):
            return self.state

        def set_rollout_state(self, state):
            self.state = state

        def sign_step(self, *args):
            assert self.state is None
            raise RuntimeError("failed step")

    model = Broken(torch.ones(1, 1))
    mapping = {"Y": ["y"], "U": ["u"], "D": ["d"]}
    penalty = SampledGradientPenalty(model, {"U": _mask(1, 1, {(0, 0): 1})},
                                     8, "cpu", ModelingConfig(), mapping, unit_stats(mapping))
    with pytest.raises(RuntimeError, match="failed step"):
        penalty.compute()
    assert model.state == "warm"
