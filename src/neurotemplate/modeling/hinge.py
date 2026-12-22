"""Block-local demand features computed in physical units before scaling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Each map, as the sign on `column - target`.
MAP_SIGNS = {"relu": 1, "nrelu": -1}


def straight_through(soft: torch.Tensor, hard: torch.Tensor) -> torch.Tensor:
    """`hard` in the forward pass, `soft`'s gradient in the backward pass."""
    return soft + (hard - soft).detach()


def soft_clamp_min(x: torch.Tensor) -> torch.Tensor:
    """`relu(x)` forward; softplus's derivative `sigmoid(x)` backward.

    A bare relu hands anything parked on the inactive side exactly zero gradient
    toward the active side. The forward is right, the plant's dead zone is real, but a
    controller that can never learn to leave it is not, so the backward is softened.
    """
    return straight_through(F.softplus(x), F.relu(x))


def hinge_scale(column: str, sign: int, setpoint: dict, zone: dict) -> float:
    """The widest error the recorded ranges permit, which maps every in-range pair to
    about [0, 1]."""
    scale = zone["max"] - setpoint["min"] if sign < 0 else setpoint["max"] - zone["min"]
    if scale <= 0:
        raise ValueError(
            f"the hinge on {column!r} is never active on the recorded ranges (setpoint "
            f"[{setpoint['min']}, {setpoint['max']}], zone [{zone['min']}, {zone['max']}]); "
            "it would be 0 everywhere.")
    return float(scale)


def hinge_declarations(inputs_by_block, mapping):
    """Stable feature order shared by training, reload and the sign file."""
    declared = {}
    used = {c for key in "YUD" for c in mapping[key]}
    for block, inputs in inputs_by_block.items():
        for source, entry in inputs.items():
            # Saved target declarations replaced the command for every consumer.
            local = "minus" in entry or entry.get("keep", False)
            name = entry.get("name", f"{block}.{source}" if local else source)
            if name in declared or (local and name in used):
                raise ValueError(f"Duplicate hinge name {name!r} in {block!r}")
            declared[name] = dict(entry, source=source, block=block, local=local,
                                  target=entry.get("minus", entry.get("target")))
    return dict(sorted(declared.items()))


def gradient_mapping(mapping, declared):
    """Include internal demand slots only in the gradient sign mapping."""
    extra = [name for name, entry in declared.items() if entry.get("local")]
    return {**mapping, "U": [*mapping["U"], *extra]}


class Hinges(nn.Module):
    """Compute all features once. Each block selects its own demand slots."""

    def __init__(self, declared: dict, nm_mapping: dict[str, list[str]], norm_stats: dict):
        super().__init__()
        self.declared = {
            name: dict(entry, source=entry.get("source", name),
                       target=entry.get("minus", entry.get("target")))
            for name, entry in declared.items()
        }
        self.appended = [name for name, e in declared.items() if e.get("local", e.get("keep", False))]
        self.keep = [name in self.appended for name in declared]
        self.pairs = [(nm_mapping["U"].index(entry["source"]), nm_mapping["Y"].index(entry["target"]))
                      for entry in self.declared.values()]
        self.signs = [MAP_SIGNS[entry["map"]] for entry in declared.values()]
        rows = [(norm_stats[e["source"]], norm_stats[e["target"]], e["source"], MAP_SIGNS[e["map"]])
                for e in self.declared.values()]
        for name, values in (
                ("u_shift", [u["shift"] for u, *_ in rows]),
                ("u_stretch", [u["stretch"] for u, *_ in rows]),
                ("z_shift", [z["shift"] for _, z, *_ in rows]),
                ("z_stretch", [z["stretch"] for _, z, *_ in rows]),
                ("scale", [hinge_scale(c, s, u, z) for u, z, c, s in rows])):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32), persistent=False)

    def forward(self, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """`[batch, rows, ny], [batch, rows, nu] -> [batch, rows, nu + appended]`: step `t` of U
        pairs with step `t` of Y."""
        out = list(u.unbind(-1))
        for i, ((j, k), sign) in enumerate(zip(self.pairs, self.signs)):
            setpoint = u[..., j] * self.u_stretch[i] + self.u_shift[i]
            zone = y[..., k] * self.z_stretch[i] + self.z_shift[i]
            error = soft_clamp_min(sign * (setpoint - zone)) / self.scale[i]
            if self.keep[i]:
                out.append(error)
            else:
                out[j] = error
        return torch.stack(out, dim=-1)

    def describe(self) -> dict[str, dict]:
        return {column: {**entry, "scale": round(float(self.scale[i]), 4)}
                for i, (column, entry) in enumerate(self.declared.items())}
