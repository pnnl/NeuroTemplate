"""Trained five-minute NSSM, complete trajectories and one optimizer step."""
from copy import deepcopy

import pandas as pd
import pytest
import torch
from torch import nn

from neurotemplate.common.data_utils import compute_norm_stats
from neurotemplate.export.dynamics import export_model
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.dynamics import get_dynamics
from neurotemplate.modeling.experiment import fit_dynamics, set_seeds
from neurotemplate.modeling.known_inputs import prepare_steps
from neurotemplate.nm.system import SystemPreview
from model_fixtures import NM_MAPPING, synthetic_df, model_cfg, trainable_cfg, unit_stats


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    cfg = trainable_cfg(tmp_path_factory.mktemp("fit"), NM_MAPPING, model="nssm",
                        predicts="value", horizon="1h", batch_size=32, iters=10,
                        num_layers=2, log2_hidden_size=5)
    set_seeds(cfg.seed)
    df = synthetic_df(400)
    stats = compute_norm_stats(df, norm_type=cfg.norm_type)
    system, _ = fit_dynamics(cfg, [df], [df], NM_MAPPING, {}, stats)
    return cfg, system, stats


def _update(system, data, batched):
    system = deepcopy(system)
    inputs = {key: tensor.clone().requires_grad_() for key, tensor in data.items()}
    optimizer = torch.optim.Adam(system.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    output = system(inputs) if batched else SystemPreview.forward(system, inputs)
    output["yn"].square().mean().backward()
    gradients = {name: t.grad for name, t in system.named_parameters()}
    gradients.update({key: inputs[key].grad for key in ("yn", "U", "D")})
    optimizer.step()
    return output, gradients, system.state_dict()


@pytest.mark.parametrize("hours", [1, 8, 24])
def test_trained_trajectories_gradients_and_update(trained, hours):
    cfg, system, _ = trained
    n = hours * 12
    frame = synthetic_df(n + cfg.history_steps + 8)
    data = {key: torch.tensor(frame[names].values, dtype=torch.float32)
            .unfold(0, n + cfg.history_steps - 1, 1).transpose(1, 2)
            for key, names in NM_MAPPING.items() if key in ("Y", "U", "D")}
    data["yn"] = data["Y"][:, :cfg.history_steps]
    assert prepare_steps(system, data, n) is not None
    ref, old_grads, old_params = _update(system, data, False)
    out, grads, params = _update(system, data, True)
    assert out["yn"].shape[1] == n + cfg.history_steps
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=0)
    assert all(g is not None for g in grads.values())
    torch.testing.assert_close(grads, old_grads, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(params, old_params, atol=1e-6, rtol=1e-5)


def test_export_trained_nssm(trained, tmp_path):
    cfg, system, stats = trained
    frame = synthetic_df(80)
    frame.index = pd.date_range("2025-01-01", periods=len(frame), freq="5min")
    result = export_model(dyn_sys=system, cfg=cfg, nm_mapping=NM_MAPPING, norm_stats=stats,
                          frame=frame, timestep_seconds=300, run_id="test", out_dir=tmp_path / "pkg",
                          exporter="legacy")
    assert result.agreement is not None and result.steps_verified > 0


def test_multiblock_unequal_histories_and_fallbacks():
    nm = {"Y": ["a", "b"], "U": ["x", "y"], "D": ["d"], "t": ["sec_elapsed"]}
    cfg = model_cfg(model="nssm", predicts="value",
                    past={"a": "5m", "b": "10m", "x": "5m", "y": 0, "d": "10m"})
    spec = {"second": {"Y": ["b"], "U": ["y"], "D": []},
            "first": {"Y": ["a"], "U": ["x"]}}
    system = get_dynamics(cfg, nm, unit_stats(nm), block_spec=spec)
    data = {k: torch.randn(4, 12, len(nm[k])) for k in ("Y", "U", "D")}
    data["yn"] = data["Y"][:, :3]
    assert prepare_steps(system, data, 10) is not None
    out = system(data)
    torch.testing.assert_close(out, SystemPreview.forward(system, data), atol=1e-5, rtol=0)
    system.output_keys.append("U")
    assert prepare_steps(system, data, 10) is None
    system.output_keys.remove("U")
    contract_model(system).core.cores[0].maps[1] = nn.Dropout()
    assert prepare_steps(system, data, 10) is None
    spec["first"]["inputs"] = {"x": {"target": "a", "map": "relu"}}
    hinged = get_dynamics(cfg, nm, unit_stats(nm), block_spec=spec)
    assert prepare_steps(hinged, data, 10) is None
    out = hinged(data)
    torch.testing.assert_close(out, SystemPreview.forward(hinged, data), atol=0, rtol=0)


@pytest.mark.parametrize("model", ["lssm", "gru", "mlp"])
def test_other_families_retain_stepwise_execution(model):
    cfg = model_cfg(model=model, past="10m")
    system = get_dynamics(cfg, NM_MAPPING, unit_stats(NM_MAPPING))
    data = {key: torch.rand(4, 12, 1) for key in ("Y", "U", "D")}
    data["yn"] = data["Y"][:, :3]
    assert prepare_steps(system, data, 10) is None
    out = system(data)
    torch.testing.assert_close(out, SystemPreview.forward(system, data), atol=0, rtol=0)


def test_plain_nssm_batches_input_networks_automatically(trained, monkeypatch):
    from unittest.mock import Mock
    _, system, _ = trained
    core = contract_model(system).core.cores[0]
    for net in core.maps:
        monkeypatch.setattr(net, "forward", Mock(wraps=net.forward))
    data = {key: torch.rand(2, 15, 1) for key in ("Y", "U", "D")}
    data["yn"] = data["Y"][:, :4]
    system(data)
    assert [net.forward.call_count for net in core.maps] == [12, 1, 1]
