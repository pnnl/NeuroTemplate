"""Open-loop NSSM evaluation. All precomputed tensors live for one forward pass."""
import torch
from torch import nn

from neurotemplate.modeling.contract import Windowed
from neurotemplate.modeling.dynamics import Blocks
from neurotemplate.modeling.families import LagWindow, Separable
from neurotemplate.modeling.stepper import Scaler, Stepper
from neurotemplate.nm.blocks import MLP


def prepare_steps(system, data, steps):
    """Return a recurrent step only for the built-in open-loop topology.

    A controller or upstream node can produce future inputs. A hinge can
    change a command using the current prediction. Keep those paths and any
    nonstandard or stateful input network on the ordinary node loop.
    """
    if steps < 2 or len(system.nodes) != 1 or system.output_keys != ["yn"]:
        return None
    node = system.nodes[0]
    if node.input_keys != ["yn", "U", "D"] or type(node.callable) is not Windowed:
        return None
    model = node.callable.model
    if type(model) is not Stepper or type(model.core) is not Blocks or model.hinges is not None:
        return None
    blocks = model.core
    if type(model.scale) is not Scaler or any(blocks._driven):
        return None
    if any(family != "nssm" for family in blocks.families):
        return None
    allowed = (Blocks, Separable, LagWindow, MLP, nn.ModuleList, nn.Linear, nn.ReLU, nn.Identity)
    if any(type(m) not in allowed for m in blocks.modules()):
        return None
    if any(m._forward_hooks or m._forward_pre_hooks for m in system.modules()):
        return None

    rows = model.history_steps
    if system.start_iter != rows - 1 or data["yn"].shape[1] != rows:
        return None
    for key in node.input_keys:
        spec = node.input_map.get(key)
        if not spec or spec["past"] != rows - 1 or spec["future"] != 0:
            return None
    end = rows - 1 + steps
    if any(key in system.output_keys or data[key].shape[1] < end for key in ("U", "D")):
        return None

    # Normalize before unfolding, so overlapping windows share the same
    # transform. Each LagWindow still selects its own per-column history.
    batch = data["yn"].shape[0]
    known = [[] for _ in blocks.cores]
    for index, key in enumerate(("U", "D"), 1):
        values = model.normalize(key, data[key][:, :end])
        for i, core in enumerate(blocks.cores):
            window = core.windows[index]
            if not window.cells:
                continue
            selected = values.index_select(2, getattr(blocks, f"_{key.lower()}{i}"))
            windows = selected.unfold(1, rows, 1).transpose(2, 3)
            contribution = core.maps[index](window(windows.flatten(0, 1)))
            known[i].append(contribution.reshape(batch, steps, -1).unbind(1))

    def advance(history, step):
        y = model.normalize("Y", torch.stack(history[-rows:], dim=1))
        outputs = []
        for i, core in enumerate(blocks.cores):
            y_in = y.index_select(2, getattr(blocks, f"_y{i}"))
            z = core.maps[0](core.windows[0](y_in))
            # Preserve (fy + fu) + fd, including when one input is absent.
            for contribution in known[i]:
                z = z + contribution[step]
            outputs.append(z)
        z = torch.cat(outputs, dim=-1).index_select(1, blocks._to_y_order)
        return model.output(model.with_residual(z, y))

    return advance
