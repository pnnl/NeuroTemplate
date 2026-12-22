from types import SimpleNamespace

import pytest
import torch

from neurotemplate.control.reference import reference_response
from neurotemplate.metrics.interactive import response_html


def test_preview_response_uses_current_command_and_fixed_history():
    policy = SimpleNamespace(input_keys=["R"], input_map={"R": {"past": 1, "future": 2}},
                             callable=lambda r: 2 * r[:, 1:2] - r[:, 3:4])
    refs = torch.tensor([[0., 1., 2., 3.], [4., 3., 2., 1.]])
    result = reference_response(policy, [([refs], None)],
                                SimpleNamespace(r_columns=["setpoint"], bands=[]), ["heat"])
    for k, slope in enumerate([2., 0., -1.]):
        for side in ["up", "down"]:
            probe = result[str(k)]["setpoint"][side]
            assert probe["supported"] == 2
            assert probe["by_delay"]["heat"] == pytest.approx([slope], abs=1e-5)
    html = response_html(result, ["heat"], 12, preview=True)
    assert "Reference preview (minutes)" in html
    assert "[0.0, 5.0, 10.0]" in html


def test_crossing_probe_is_excluded_but_real_crossing_still_raises():
    from neurotemplate.control.policy import _PerStepBounds
    from torch import nn

    net = _PerStepBounds(nn.Linear(2, 1), ["u"], {"u": ["low", ["high", -.5]]},
                         ["u"], torch.zeros(1), torch.ones(1),
                         {"low": (0, 0, 2, 0), "high": (0, 0, 2, 1)})
    policy = SimpleNamespace(input_keys=["R"], input_map={"R": {"past": 0, "future": 0}},
                             callable=net)
    refs = torch.tensor([[1., 1.5], [2., 4.]])
    result = reference_response(policy, [([refs], None)],
                                SimpleNamespace(r_columns=["low", "high"], bands=[]), ["u"])
    assert result["0"]["low"]["up"]["unsupported"] == 2
    assert net.steps_taken == 0
    with pytest.raises(ValueError, match="crosses"):
        net(torch.tensor([[1.01, 1.5]]))
