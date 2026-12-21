from types import SimpleNamespace

import pytest
import torch

from neurotemplate.control.reference import reference_response, plot_response


def test_preview_response_uses_current_command_and_fixed_history(tmp_path):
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
    plot_response(result, tmp_path / "response.png")
    assert (tmp_path / "response.png").is_file()
