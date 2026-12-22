"""Local numerical slopes are independent of the autograd path."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from neurotemplate.metrics.sensitivity import command_response, numerical_sensitivity
from neurotemplate.modeling.hinge import soft_clamp_min


def test_one_sided_thresholds_and_unsupported_probes():
    x = torch.tensor([[0.], [-1.], [1.]])
    result = numerical_sensitivity(lambda u: soft_clamp_min(u)[:, None], x,
                                   -torch.ones_like(x), torch.ones_like(x), ["sp"], ["heat"])
    # At zero only the upward probe activates, at -1 both are inactive.
    assert result["sp"]["up"]["by_delay"]["heat"] == pytest.approx([.5], abs=1e-5)
    assert result["sp"]["down"]["unsupported"] == 1
    assert result["sp"]["down"]["by_delay"]["heat"] == pytest.approx([.5], abs=1e-5)


class Delayed(torch.nn.Module):
    def forward(self, y, u, d):
        value = u[:, -2, 0].detach() + d[:, -1, 0]
        return torch.stack([value, -value], 1)


def test_detached_delay_opposing_outputs_tail_and_file_boundaries():
    system = SimpleNamespace(nodes=[SimpleNamespace(callable=SimpleNamespace(
        model=Delayed(), history_steps=2))])
    mapping = {"Y": ["a", "b"], "U": ["sp"], "D": ["d"]}
    frame = pd.DataFrame(dict(a=0., b=0., sp=1., d=0.), index=range(511))
    tail = frame.iloc[:2].copy()
    tail.iloc[-1, 2] = 2.
    report = command_response(system, [frame, tail], mapping, "cpu", outputs=mapping["Y"],
                              steps=3, bounds={}, norm_stats={"sp": {"min": 0., "max": 2.}})
    assert report["windows_per_file"] == [255, 1]
    up = report["response"]["sp"]["up"]
    assert up["unsupported"] == 1
    assert up["by_delay"] == {"a": [0., 1., 0.], "b": [0., -1., 0.]}


def test_probe_respects_dependent_command_and_uses_only_present_data():
    class Model(torch.nn.Module):
        def forward(self, y, u, d):
            assert (u[:, -1, 1] >= u[:, -1, 0] + 1).all()
            assert (d == 0).all()
            return y[:, -1] + u[:, -1, :1]

    system = SimpleNamespace(nodes=[SimpleNamespace(callable=SimpleNamespace(
        model=Model(), history_steps=1))])
    mapping = {"Y": ["a"], "U": ["low", "high"], "D": ["d"]}
    frame = pd.DataFrame(dict(a=[0., 100.], low=1., high=2., d=[0., 100.], limit=3.))
    report = command_response(system, [frame], mapping, "cpu", outputs=["a"], steps=2,
                              windows=1, bounds={"high": [["low", 1], "limit"]},
                              norm_stats={c: {"min": 0., "max": 3.} for c in mapping["U"]})
    assert report["response"]["low"]["up"]["unsupported"] == 1
    assert report["response"]["low"]["down"]["by_delay"]["a"] == [1., 1.]


def test_inactive_hinge_has_a_training_gradient_but_no_numerical_response():
    from model_fixtures import unit_stats
    from neurotemplate.metrics.sensitivity import command_sensitivity
    from neurotemplate.modeling.hinge import Hinges
    from neurotemplate.modeling.stepper import Stepper

    class Cooling(torch.nn.Module):
        def forward(self, y, u, d):
            return -u[:, -1]

    mapping = {"Y": ["room"], "U": ["sp"], "D": ["out"]}
    stats = unit_stats(mapping)
    stats["room"].update(min=20, max=26)
    stats["sp"].update(min=20, max=26)
    hinge = Hinges({"sp": {"map": "nrelu", "target": "room"}}, mapping, stats)
    model = Stepper(Cooling(), mapping, stats, 1, hinges=hinge)
    system = SimpleNamespace(nodes=[SimpleNamespace(callable=SimpleNamespace(
        model=model, history_steps=1))])
    frame = pd.DataFrame({"room": [21.], "sp": [24.], "out": [15.]})
    device = torch.device("cpu")
    assert command_sensitivity(system, [frame], mapping, device)[0].zero_share == 0
    for room, expected in [(21., 0.), (25., 1 / 6)]:
        response = command_response(system, [frame.assign(room=room)], mapping, device,
                                    outputs=["room"], steps=3, bounds={}, norm_stats=stats)
        for side in ("up", "down"):
            slopes = response["response"]["sp"][side]["by_delay"]["room"]
            assert slopes[0] == pytest.approx(expected, abs=2e-5)
            if expected == 0:
                assert slopes == [0., 0., 0.]
