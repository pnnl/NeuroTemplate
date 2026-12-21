"""Physical sign constraints for sustained shifts of a single history column."""

from math import isfinite

import torch
import torch.nn as nn
from torch import relu

from neurotemplate.modeling.contract import stateful_blocks
from neurotemplate.modeling.stepper import Scaler
from neurotemplate.modeling.thermal import Thermostat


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


class SetpointSignError(ValueError):
    """A legacy sign that must be removed before training."""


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
        for key, mask in grad_mapping.items():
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
        setpoints = set(cfg.grad_setpoints)
        if model.hinges is not None:
            setpoints.update(model.hinges.declared)
        for module in model.modules():
            if isinstance(module, Thermostat):
                setpoints.update(module.setpoints)
        commands = nm_mapping["U"]
        unknown = setpoints.difference(commands)
        if unknown:
            raise ValueError(f"Unknown U setpoints: {sorted(unknown)}")
        self.fixed = [i for i, c in enumerate(commands) if c in setpoints]
        self.bounded = [j for j, i in enumerate(self.fixed) if commands[i] in cfg.grad_bounds]
        for i in self.fixed:
            if "U" in self.signs and self.signs["U"][:, i].any():
                raise SetpointSignError(
                    f"Remove setpoint {commands[i]!r} from grad_path. "
                    "Neither setpoints nor thermostat hinges have a physical sign.")
        unknown = cfg.grad_bounds.keys() - {c for k in "YUD" for c in nm_mapping[k]}
        if unknown:
            raise ValueError(f"Unknown grad_bounds columns: {sorted(unknown)}")
        self.ranges = {}
        for key in "YUD":
            limits = []
            for column in nm_mapping[key]:
                stats = norm_stats[column]
                lo, hi = cfg.grad_bounds.get(column, (stats["min"], stats["max"]))
                if not isfinite(lo) or not isfinite(hi) or lo > hi:
                    raise ValueError(f"Invalid grad_bounds for {column!r}")
                if stats["min"] == stats["max"]:
                    if not lo <= stats["min"] <= hi:
                        raise ValueError(f"Constant {column!r} lies outside grad_bounds")
                    lo = hi = stats["min"]
                limits.append([lo, hi, stats["shift"], stats["stretch"]])
            self.ranges[key] = torch.tensor(limits, device=device, dtype=torch.float32).reshape(-1, 4).T
        # Only the outputs a sign is declared on need differentiating.
        self.outputs = sorted({i for m in self.signs.values()
                               for i in (m != 0).any(dim=1).nonzero().squeeze(1).tolist()})
        self.stateful = stateful_blocks(model)

    def _sample(self, key, reference=None):
        lo, hi, shift, stretch = self.ranges[key]
        values = lo + torch.rand(self.n_samples, len(lo), device=self.device) * (hi - lo)
        h = self.model.history_steps
        window = values[:, None].repeat(1, h, 1)
        if key == "U" and self.fixed:
            if reference is None or reference.size(1) < h:
                raise ValueError("Setpoints require a recorded U history in physical units")
            # Draw whole rows of paired commands, never independent setpoints.
            context = reference.detach()[:, :h, self.fixed].to(self.device)
            valid = torch.isfinite(context).all(dim=(1, 2))
            for j in self.bounded:
                i = self.fixed[j]
                valid &= ((context[..., j] >= lo[i]) & (context[..., j] <= hi[i])).all(dim=1)
            context = context[valid]
            if not len(context):
                raise ValueError("No feasible recorded setpoint history for grad_bounds")
            rows = torch.randint(len(context), (self.n_samples,), device=self.device)
            window[:, :, self.fixed] = context[rows]
        return (window - shift) / stretch

    def compute(self, reference=None):
        y = self._sample("Y")
        u = self._sample("U", reference)
        d = self._sample("D")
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
                    if key == "U":
                        grad = grad[..., :self.model.nu]  # added demand has no sign
                    # Shift this column throughout the history, all else fixed.
                    total = total + relu(-grad.sum(dim=1) * self.signs[key][i]).sum()
        return total / (self.n_samples * self.n_constrained)
