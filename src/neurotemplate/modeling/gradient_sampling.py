"""Physical sign constraints for sustained shifts of a single history column."""

from math import isfinite

import torch
import torch.nn as nn
from torch import relu

from neurotemplate.common.bounds import bound_order, bound_side, validate_bounds
from neurotemplate.modeling.contract import stateful_blocks
from neurotemplate.modeling.stepper import Scaler


class _ContractSigns(nn.Module):
    """A model with no `sign_step`: its contract call, in normalised units."""

    def __init__(self, model, nm_mapping, norm_stats, history_steps):
        super().__init__()
        self.model = model
        self.scale = Scaler(nm_mapping, norm_stats)
        self.history_steps = history_steps
        self.ny, self.nu, self.nd = (len(nm_mapping[key]) for key in ("Y", "U", "D"))
        self.hinges = None

    def _physical(self, x, key):
        key = key.lower()
        return x * getattr(self.scale, f"{key}_stretch") + getattr(self.scale, f"{key}_shift")

    def sign_step(self, y, u, d):
        y_next = self.model(self._physical(y, "Y"), self._physical(u, "U"),
                            self._physical(d, "D"))
        return self.scale.normalize("Y", y_next)


class SampledGradientPenalty:
    """Score only declared partials of the next pre-activation output.

    Hold all other histories and computed demand features fixed. As in the
    original sign files, a sign applies to shifting every lag together.
    """

    def __init__(self, model, grad_mapping, n_samples, device, cfg, nm_mapping, norm_stats):
        if not hasattr(model, "sign_step"):
            model = _ContractSigns(model, nm_mapping, norm_stats, cfg.history_steps).to(device)
        if not grad_mapping:
            raise ValueError(
                "SampledGradientPenalty requires a non-empty grad_mapping. "
                "If you don't want gradient penalties, set grad_gain=0."
            )
        widths = {"Y": model.ny, "U": model.nu, "D": model.nd}
        if model.hinges is not None:
            widths["U"] += len(model.hinges.appended)
        for key, mask in grad_mapping.items():
            if key == "U" and mask.shape[-1] == model.nu:
                mask = torch.nn.functional.pad(mask, (0, widths["U"] - model.nu))
                grad_mapping = {**grad_mapping, "U": mask}
            if tuple(mask.shape[-2:]) != (model.ny, widths[key]):
                raise ValueError(
                    f"grad_mapping[{key!r}] has shape {tuple(mask.shape)}; the "
                    f"model expects (..., {model.ny}, {widths[key]})."
                )

        self.model = model
        # [ny, nx] float sign matrices, on the device the Jacobians land on.
        self.signs = {key: mask[0, 0].to(device=device, dtype=torch.float32)
                      for key, mask in grad_mapping.items()}
        self.n_samples = n_samples
        self.n_constrained = max(
            sum(int((m != 0).sum()) for m in self.signs.values()), 1)
        self.device = device
        validate_bounds(cfg.grad_bounds, "grad_bounds")
        columns = [c for k in "YUD" for c in nm_mapping[k]]
        self.widths = [len(nm_mapping[k]) for k in "YUD"]
        unknown = cfg.grad_bounds.keys() - set(columns)
        if unknown:
            raise ValueError(f"Unknown grad_bounds columns: {sorted(unknown)}")
        self.moving = {}
        ranges = []
        for column in columns:
            stats = norm_stats[column]
            pair = cfg.grad_bounds.get(column, [stats["min"], stats["max"]])
            sides = [bound_side(raw) for raw in pair]
            for name, offset in sides:
                if (name is not None and name not in columns) or not isfinite(offset):
                    raise ValueError(f"Invalid grad_bounds for {column!r}: {pair}")
            if any(name is not None for name, _ in sides):
                self.moving[column] = pair
                lo, hi = 0., 1.
            else:
                lo, hi = pair
                if lo > hi:
                    raise ValueError(f"Invalid grad_bounds for {column!r}: {pair}")
            ranges.append([lo, hi, stats["shift"], stats["stretch"]])
        self.ranges = torch.tensor(ranges, device=device, dtype=torch.float32).T
        self.order = bound_order(self.moving, columns, "grad_bounds")
        self.index = {name: i for i, name in enumerate(columns)}
        # Only the outputs a sign is declared on need differentiating.
        self.outputs = sorted({i for m in self.signs.values()
                               for i in (m != 0).any(dim=1).nonzero().squeeze(1).tolist()})
        self.stateful = stateful_blocks(model)

    def _sample(self):
        lo, hi, shift, stretch = self.ranges
        values = lo + torch.rand(self.n_samples, len(lo), device=self.device) * (hi - lo)

        def resolve(raw):
            name, offset = bound_side(raw)
            return offset if name is None else values[:, self.index[name]] + offset

        # Each dependent column starts as a uniform draw on [0, 1].
        for column in self.order:
            lower, upper = map(resolve, self.moving[column])
            if (lower > upper).any():
                raise ValueError(f"Crossed grad_bounds for {column!r}: {self.moving[column]}")
            j = self.index[column]
            values[:, j] = lower + values[:, j] * (upper - lower)
        window = ((values - shift) / stretch)[:, None].repeat(1, self.model.history_steps, 1)
        return window.split(self.widths, dim=-1)

    def compute(self):
        y, u, d = self._sample()
        if self.model.hinges is not None:
            u = self.model.hinges(y, u)
        inputs = {"Y": y, "U": u, "D": d}
        leaves = {key: inputs[key].detach().requires_grad_(True) for key in self.signs}
        windows = [leaves.get(key, inputs[key]) for key in ("Y", "U", "D")]

        # From cold, and leaving the rollout's state as it found it.
        saved = [block.rollout_state() for block in self.stateful]
        try:
            for block in self.stateful:
                block.set_rollout_state(None)
            return self._score(windows, leaves)
        finally:
            for block, state in zip(self.stateful, saved):
                block.set_rollout_state(state)

    def _score(self, windows, leaves):
        # cuDNN's fused kernels have no second derivative.
        with torch.backends.cudnn.flags(enabled=False):
            out = self.model.sign_step(*windows)
            total = torch.tensor(0.0, device=self.device)
            for i in self.outputs:
                grads = torch.autograd.grad(out[:, i].sum(), list(leaves.values()),
                                            create_graph=True, retain_graph=True,
                                            allow_unused=True)
                for key, grad in zip(leaves, grads):
                    if grad is None:     # an input this output does not read
                        continue
                    # Shift this column throughout the history, all else fixed.
                    total = total + relu(-grad.sum(dim=1) * self.signs[key][i]).sum()
        return total / (self.n_samples * self.n_constrained)
