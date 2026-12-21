"""Raw commands are shared, appended demand belongs to its consumer."""

import json

import pytest
import torch

from model_fixtures import model_cfg, unit_stats
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.dynamics import describe_dynamics, get_dynamics, make_reset_init
from neurotemplate.modeling.gradient_sampling import SampledGradientPenalty
from neurotemplate.modeling.load import _load_dyn_sys

MAPPING = {"Y": ["room", "heat", "power"], "U": ["low", "high", "flow"], "D": ["out"]}
BLOCKS = {
    "zone": {"Y": ["room"]},
    "equipment": {"Y": ["heat", "power"], "reads": ["room"], "inputs": {
        "low": {"map": "relu", "target": "room", "keep": True},
        "high": {"map": "nrelu", "target": "room", "keep": True},
    }},
}


def test_shared_setpoints_lags_feedback_reset_and_reload(tmp_path):
    cfg = model_cfg(model="gru", past="5m")
    stats = unit_stats(MAPPING)
    stats["room"].update(min=15, max=30, shift=20, stretch=5)
    stats["low"].update(min=18, max=25, shift=10, stretch=2)
    stats["high"].update(min=20, max=28, shift=22, stretch=3)
    system = get_dynamics(cfg, MAPPING, stats, block_spec=BLOCKS)
    model = contract_model(system)
    arch = describe_dynamics(system, cfg)
    assert arch["nu"] == 3
    assert arch["blocks"]["equipment"]["u_width"] == 5
    received = []
    for core in model.core.cores:
        core.register_forward_pre_hook(lambda _, args: received.append(args[1]))
    y = torch.tensor([[[18., 0., 0.], [27., 0., 0.]]])
    u = torch.tensor([[[20., 24., 1.], [21., 23., 0.]]])
    d = torch.zeros(1, 2, 1)
    initial = model(y, u, d)
    raw, expanded = received
    torch.testing.assert_close(raw, model.normalize("U", u))
    torch.testing.assert_close(expanded[..., :3], raw)
    torch.testing.assert_close(expanded[..., 3:], torch.tensor([[[.2, 0.], [0., .4]]]))
    model(torch.cat([y[:, 1:], initial[:, None]], 1), u, d)
    torch.testing.assert_close(received[-1][:, -1, 3], (21 - initial[:, 0]).relu() / 10)
    make_reset_init(model)({})
    torch.testing.assert_close(model(y, u, d), initial)
    path = tmp_path / "weights.pth"
    torch.save({"nodes.0." + k: v for k, v in system.state_dict().items()}, path)
    saved = json.loads(json.dumps(BLOCKS))
    saved["equipment"]["inputs"] = dict(reversed(saved["equipment"]["inputs"].items()))
    reloaded = _load_dyn_sys(cfg, MAPPING, None, saved, stats, path)
    torch.testing.assert_close(contract_model(reloaded)(y, u, d), initial)


def test_added_slots_have_no_sign_and_require_declared_dependencies():
    cfg = model_cfg(model="mlp")
    stats = unit_stats(MAPPING)
    bad = {**BLOCKS, "equipment": {**BLOCKS["equipment"], "reads": []}}
    with pytest.raises(ValueError, match="reads"):
        get_dynamics(cfg, MAPPING, stats, block_spec=bad)
    model = contract_model(get_dynamics(cfg, MAPPING, stats, block_spec=BLOCKS))
    mask = torch.zeros(1, 1, 3, 3)
    mask[0, 0, 1, 2] = 1
    penalty = SampledGradientPenalty(model, {"U": mask}, 4, "cpu", cfg, MAPPING, stats)
    assert torch.isfinite(penalty.compute(torch.zeros(1, 1, 3)))
    mask[0, 0, 1, 0] = 1
    with pytest.raises(ValueError, match="Remove setpoint"):
        SampledGradientPenalty(model, {"U": mask}, 4, "cpu", cfg, MAPPING, stats)


def test_training_and_load_use_recorded_setpoint_pairs_in_physical_units(tmp_path):
    import pandas as pd
    from model_fixtures import trainable_cfg
    from neurotemplate.modeling.cli.load import _eval_grad_penalty
    from neurotemplate.modeling.experiment import build_trainer

    mapping = {**MAPPING, "t": ["sec_elapsed"]}
    stats = unit_stats(mapping)
    stats["room"].update(min=15, max=30, shift=20, stretch=5)
    stats["low"].update(min=19, max=21, shift=18, stretch=2)
    stats["high"].update(min=23, max=25, shift=22, stretch=3)
    frame = pd.DataFrame({"low": [19., 20., 21.] * 20})
    frame["high"] = frame["low"] + 4
    frame["sec_elapsed"] = frame.index * 300.
    frame["room"] = 22.
    frame["heat"] = frame["flow"] = frame["out"] = frame["power"] = 0.
    cfg = trainable_cfg(tmp_path, mapping, grad_gain=1., grad_n_samples=16)
    masks = {"U": torch.zeros(1, 1, 3, 3)}
    masks["U"][0, 0, 0, 2] = 1
    problem, _, batches, _ = build_trainer(cfg, [frame], [frame], mapping, masks, stats,
                                           block_spec=BLOCKS)
    system = problem.nodes[0]
    observed = []

    def check_pairs(hinges, args):
        if len(args[1]) == cfg.grad_n_samples:
            sp = args[1][..., :2] * hinges.u_stretch + hinges.u_shift
            assert set(sp[..., 0].flatten().tolist()) <= {19., 20., 21.}
            torch.testing.assert_close(sp[..., 1] - sp[..., 0], torch.full_like(sp[..., 0], 4.))
            observed.append(True)

    contract_model(system).hinges.register_forward_pre_hook(check_pairs)
    out = problem(next(batches))
    assert torch.isfinite(out["train_grad_penalty"])
    out["train_loss"].backward()
    assert len(observed) == 1
    assert _eval_grad_penalty(system, cfg, masks, mapping, stats, [frame]) >= 0
    assert len(observed) == 2
