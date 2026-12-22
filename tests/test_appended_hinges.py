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
        "low": {"name": "Demand", "map": "relu", "minus": "room", "replace": False},
        "high": {"map": "nrelu", "minus": "room", "replace": False},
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


def test_independent_hinges_on_shared_command(tmp_path):
    from neurotemplate.common.data_utils import get_grad_masks
    from neurotemplate.modeling.hinge import gradient_mapping

    cfg = model_cfg(model="mlp")
    stats = unit_stats(MAPPING)
    bad = {**BLOCKS, "equipment": {**BLOCKS["equipment"], "reads": []}}
    with pytest.raises(ValueError, match="reads"):
        get_dynamics(cfg, MAPPING, stats, block_spec=bad)
    blocks = {**BLOCKS, "zone": {"Y": ["room"], "inputs": {
        "low": {"minus": "room", "map": "nrelu"}}}}
    model = contract_model(get_dynamics(cfg, MAPPING, stats, block_spec=blocks))
    received = []
    for core in model.core.cores:
        core.register_forward_pre_hook(lambda _, args: received.append(args[1]))
    model(torch.tensor([[[.95, 0., 0.]]]), torch.tensor([[[.25, .9, 0.]]]), torch.zeros(1, 1, 1))
    assert received[0][0, -1, 0].item() == pytest.approx(.35)
    assert received[1][0, -1, 0] == .25
    assert received[1][0, -1, 3] == 0
    signs = tmp_path / "signs.json"
    signs.write_text(json.dumps({"room": {"zone.low": -1}, "heat": {"Demand": 1, "low": 1}}))
    masks = get_grad_masks(str(signs), gradient_mapping(MAPPING, model.hinges.declared))
    penalty = SampledGradientPenalty(model, masks, 4, "cpu", cfg, MAPPING, stats)
    assert penalty.n_constrained == 3
    class Zone(torch.nn.Module):
        def forward(self, y, u, d):
            return 2 * u[:, -1, :1]

    class Equipment(torch.nn.Module):
        def forward(self, y, u, d):
            return torch.stack([-3 * u[:, -1, 0] - 4 * u[:, -1, 3], u[:, -1, 4]], dim=1)

    model.core.cores = torch.nn.ModuleList([Zone(), Equipment()])
    assert penalty.compute().item() == (2 + 3 + 4) / 3


def test_training_and_evaluation_share_named_features_and_bounds(tmp_path):
    import pandas as pd
    from model_fixtures import trainable_cfg
    from neurotemplate.common.data_utils import get_grad_masks
    from neurotemplate.modeling.cli.load import _eval_grad_penalty
    from neurotemplate.modeling.experiment import build_trainer
    from neurotemplate.modeling.hinge import gradient_mapping, hinge_declarations

    mapping = {**MAPPING, "t": ["sec_elapsed"]}
    stats = unit_stats(mapping)
    frame = pd.DataFrame(0., index=range(60), columns=sum(mapping.values(), []))
    frame["sec_elapsed"] = frame.index * 300.
    cfg = trainable_cfg(tmp_path, mapping, grad_gain=1., grad_n_samples=16,
                        grad_bounds={"high": [["low", 1], 3]})
    signs = tmp_path / "signs.json"
    signs.write_text(json.dumps({"heat": {"Demand": 1, "low": -1}}))
    declared = hinge_declarations({"equipment": BLOCKS["equipment"]["inputs"]}, mapping)
    masks = get_grad_masks(str(signs), gradient_mapping(mapping, declared))
    problem, _, batches, _ = build_trainer(cfg, [frame], [frame], mapping, masks, stats,
                                           block_spec=BLOCKS)
    batch = next(batches)
    torch.manual_seed(12)
    out = problem(batch)
    out["train_loss"].backward()
    torch.manual_seed(12)
    score = _eval_grad_penalty(problem.nodes[0], cfg, masks, mapping, stats)
    assert score == pytest.approx(out["train_grad_penalty"].item())
