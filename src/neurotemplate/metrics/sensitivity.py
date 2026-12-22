"""Autograd connectivity and numerical command response are separate checks."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from neurotemplate._typing import beartype
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.contract import stateful_blocks


@dataclass(frozen=True)
class CommandSensitivity:
    column: str
    zero_share: float   # of the sampled windows with zero autograd derivative


def _recorded_windows(frames, nm_mapping, history_steps, count, device):
    totals = [max(0, len(frame) - history_steps + 1) for frame in frames]
    if not sum(totals) or count < 1:
        raise ValueError("Command sensitivity needs at least one complete window")
    indices = np.linspace(0, sum(totals) - 1, min(count, sum(totals)), dtype=int)
    ends = np.cumsum(totals)
    picked = [(i, j - (ends[i] - totals[i])) for j, i in
              zip(indices, np.searchsorted(ends, indices, side="right"))]
    windows = []
    for key in "YUD":
        arrays = [frame[nm_mapping[key]].to_numpy(dtype=np.float32) for frame in frames]
        windows.append(torch.as_tensor(np.stack([arrays[i][j:j + history_steps]
                                                 for i, j in picked]), device=device))
    return windows, picked


@beartype
def command_sensitivity(dyn_sys, frames: list, nm_mapping: dict[str, list[str]],
                        device: torch.device, windows: int = 256) -> list[CommandSensitivity]:
    """Per U column, the share of recorded windows where no output's next
    value moves with any row of that column. Raises when no output has a
    gradient path to U at all."""
    # A cold copy: each window seeds its own state, and the run's model keeps its own.
    model = copy.deepcopy(contract_model(dyn_sys)).eval()
    for block in stateful_blocks(model):
        block.set_rollout_state(None)
    history_steps = dyn_sys.nodes[0].callable.history_steps
    (y, u, d), _ = _recorded_windows(frames, nm_mapping, history_steps, windows, device)
    u.requires_grad_(True)

    # |∂y_next[k]/∂u| summed over outputs and window rows: [windows, nu]. One
    # backward per output, so outputs of opposite sign cannot cancel.
    magnitude = torch.zeros(u.shape[0], u.shape[2], device=device)
    connected = False
    with torch.enable_grad():
        y_next = model(y, u, d)
        if y_next.requires_grad:
            for k in range(y_next.shape[1]):
                grad, = torch.autograd.grad(y_next[:, k].sum(), u, retain_graph=True,
                                            allow_unused=True)
                if grad is not None:
                    connected = True
                    magnitude += grad.abs().sum(dim=1)
    if not connected:
        raise ValueError(
            f"The surrogate's outputs have no gradient path to its commands "
            f"{nm_mapping['U']}: something in model {type(model).__name__} leaves "
            "the autograd graph (numpy, .item(), .detach(), an integer op such as "
            "argmax). A policy trains, and MPC plans, through that gradient, so "
            "gradient-based planning cannot use this path.")
    zero = (magnitude == 0).float().mean(dim=0)
    return [CommandSensitivity(column, float(share))
            for column, share in zip(nm_mapping["U"], zero)]


@torch.no_grad()
def numerical_sensitivity(evaluate, current, lower, upper, inputs, outputs, feasible=None):
    """One-sided mean slopes in physical units, indexed by input, side and output.

    evaluate([batch, inputs]) returns [batch, delays, outputs] from the same
    initial state each time. Keep both sides to expose deadbands and kinks.
    """
    base = evaluate(current)
    result = {}
    valid = ((current >= lower) & (current <= upper)).all(dim=1)
    for j, name in enumerate(inputs):
        result[name] = {}
        x = current[:, j]
        step = .01 * (upper[:, j] - lower[:, j])
        for side, limit, direction in (("up", upper[:, j], 1), ("down", lower[:, j], -1)):
            probe = current.clone()
            probe[:, j] += direction * torch.minimum(step, direction * (limit - x))
            delta = probe[:, j] - x
            ok = valid & (direction * delta > 0)
            if feasible is not None:
                ok &= feasible(probe)
            probe[~ok] = current[~ok]
            change = evaluate(probe) - base
            slopes = change[ok] / delta[ok, None, None]
            slopes = slopes[torch.isfinite(slopes).all(dim=(1, 2))]
            result[name][side] = {
                "supported": len(slopes), "unsupported": len(x) - len(slopes),
                "by_delay": dict(zip(outputs, slopes.mean(0).T.tolist())) if len(slopes) else {},
            }
    return result


def command_response(dyn_sys, frames, nm_mapping, device, *, outputs, steps,
                     bounds, norm_stats, windows=256):
    """Pulse only the present command. Hold subsequent commands and disturbances
    at their pre-probe values and feed back only predictions."""
    from neurotemplate.control.policy import _bound_side

    model = copy.deepcopy(contract_model(dyn_sys)).eval()
    stateful = stateful_blocks(model)
    h = dyn_sys.nodes[0].callable.history_steps
    (y, u, d), picked = _recorded_windows(frames, nm_mapping, h, windows, device)
    indices = [nm_mapping["Y"].index(c) for c in outputs]
    commands = nm_mapping["U"]

    def evaluate(current):
        for block in stateful:
            block.set_rollout_state(None)
        yw, dw = y, d
        uw = torch.cat([u[:, :-1], current[:, None]], 1)
        predictions = []
        for _ in range(steps):
            prediction = model(yw, uw, dw)
            predictions.append(prediction[:, indices])
            yw = torch.cat([yw[:, 1:], prediction[:, None]], 1)
            uw = torch.cat([uw[:, 1:], u[:, -1:]], 1)
            dw = torch.cat([dw[:, 1:], d[:, -1:]], 1)
        return torch.stack(predictions, 1)

    # Moving limits read only present rows. Recheck dependent commands when
    # perturbing a command that also supplies another command's limit.
    present = {}
    def side(raw, current):
        source, offset = _bound_side(raw)
        if source is None:
            return current.new_full((len(current),), offset)
        if source in commands:
            return current[:, commands.index(source)] + offset
        if source not in present:
            present[source] = current.new_tensor([frames[i][source].iloc[j + h - 1]
                                                  for i, j in picked])
        return present[source] + offset

    pairs = [bounds.get(c, (norm_stats[c]["min"], norm_stats[c]["max"])) for c in commands]

    def limits(current):
        return [torch.stack([side(raw, current) for raw in group], 1) for group in zip(*pairs)]

    def feasible(current):
        low, high = limits(current)
        return ((current >= low) & (current <= high)).all(1)

    current = u[:, -1]
    return {
        "windows_per_file": np.bincount([i for i, _ in picked], minlength=len(frames)).tolist(),
        "steps": steps,
        "response": numerical_sensitivity(evaluate, current, *limits(current),
                                          commands, outputs, feasible),
    }
