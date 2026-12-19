"""
Closed-loop assembly + DPC objective.

    SystemPreview([policy_node, frozen_dyn_node])

At rollout step i: the policy writes U[i]; the frozen dynamics consumes a
U/D/yn window ending at i, so it applies that fresh command, and writes
yn[i+1] (fed back). With start_iter = Hmax-1 and explicit nsteps = P,
predicted yn occupies indices [Hmax : Hmax+P], aligned with the reference
columns' slice [Hmax : Hmax+P], and the commands that produced it occupy
[Hmax-1 : Hmax-1+P]. `windows.scored_steps` is that alignment, in one place.

A stateful surrogate needs its hidden state cleared between batches, which is
all init_func does here — it warms itself from the same H_sys-wide window a
stateless surrogate reads, so the two enter the rollout on equal footing.
"""

from __future__ import annotations


import torch
import torch.nn as nn

from neurotemplate.common.data_utils import parse_column_unit
from neurotemplate.nm.system import SystemPreview
from neurotemplate.nm.problem import Problem
from neurotemplate.nm.loss import Loss, PenaltyLoss

from neurotemplate.control.losses import (
    POWER, LossTerm, apply_map, check_command_history, check_difference_horizon,
    differences_from_applied, resolve_objective, window_power_mean,
)
from neurotemplate.control.windows import horizons, power_inputs, scored_series
from neurotemplate.modeling.dynamics import make_reset_init
from neurotemplate.modeling.rollout import WindowedSystem
from neurotemplate.hooks import load_control_hooks

from neurotemplate._typing import beartype


class ForecastSystem(WindowedSystem):
    """A WindowedSystem whose forecast keys are trimmed to the rollout after it runs.

    D, t and R arrive `forecast_tail` rows longer than the rollout so the policy's
    preview reads real rows to the end (see `windows`). Every loss, metric and plot
    slices them with `scored_steps`, which counts from the end of the key, so they
    are cut back to yn's length here, once.
    """

    def forward(self, input_dict):
        out = super().forward(input_dict)
        end = out["yn"].shape[1]
        for key in ("D", "t", "R"):
            if key in out:
                out[key] = out[key][:, :end]
        return out


@beartype
def build_closed_loop(dyn_node, policy_node, cfg, sysid_cfg) -> SystemPreview:
    """Policy + frozen dynamics, rolled out over `cfg.horizon`."""
    _, _, hmax = horizons(cfg, sysid_cfg)

    return ForecastSystem(
        [policy_node, dyn_node],
        name="closed_loop",
        nstep_key="D",
        nsteps=cfg.horizon_steps,
        start_iter=hmax - 1,
        # Stateful surrogates and controllers (MPC's last plan) only: clear
        # the state so it cannot leak between batches. None for stateless ones.
        init_func=make_reset_init(nn.ModuleList([dyn_node.callable, policy_node.callable])),
    )


@beartype
def power_term(cfg, nm_mapping: dict[str, list[str]]):
    """The per-step power signal as a plain callable, or None when no hook says what it
    is: `power_metric`, or else the sum of the `power_channels` the surrogate predicts.

    Signature is `(yn, U, D) -> [batch, time]` over the *scored horizon*
    slices, physical units. Shared with `metrics.objective` so the shape check
    sweeps exactly the quantity the loss minimizes, not a re-derivation of it.
    """
    hooks = load_control_hooks(cfg)
    if hasattr(hooks, "power_metric"):
        return lambda yn, u, d: hooks.power_metric(yn, u, d, nm_mapping)
    channels = power_channels(hooks, nm_mapping)
    if not channels:
        return None
    check_power_unit(cfg.power_unit, channels)
    indices = [nm_mapping["Y"].index(c) for c in channels]
    return lambda yn, u, d: sum(yn[:, :, i] for i in indices)


def check_power_unit(power_unit, channels: list[str]) -> None:
    """Refuse a sum of meters in different units, or meters whose names state a unit
    other than the declared `power_unit`: the library converts nothing silently."""
    units = {c: parse_column_unit(c) for c in channels}
    stated = {u for u in units.values() if u is not None}
    if len(stated) > 1:
        raise ValueError(f"power_channels sum meters in different units {units}: convert "
                         "them to one unit in your prep script.")
    if power_unit is not None and stated and stated != {power_unit}:
        raise ValueError(f"power_unit is {power_unit!r}, but the power channels' names "
                         f"say {units}.")


def power_channels(hooks, nm_mapping: dict[str, list[str]]) -> list[str]:
    """The Y columns that meter power, in plot order; none without the hook."""
    return hooks.power_channels(nm_mapping) if hasattr(hooks, "power_channels") else []


@beartype
def build_control_loss(
    cfg,
    sysid_cfg,
    nm_mapping: dict[str, list[str]],
) -> PenaltyLoss:
    """One scalar term per entry of `cfg.losses`, scaled by its gain: the
    batch mean of `build_window_objective`'s terms.

    Each term reads the scored horizon of the rollout — the P steps after the
    warm-up, with U read one index earlier (see `windows.scored_steps`) —
    and is reduced by `losses.window_power_mean`, so a gain tuned at P=48 means the
    same thing at P=288. Every series is in physical units.

    Every term that names `power` evaluates the same `power_metric` hook on
    the same slices, so a cost cannot price a different power signal than the
    energy term measures. Naming `power` without the hook implemented fails
    here rather than substituting a proxy.

    Nothing here checks that a gain suits the magnitude of what it multiplies
    — that is `metrics.objective`, run once on a real batch before training,
    because it takes a forward pass to know.
    """
    objective, keys, term_value = _term_values(cfg, sysid_cfg, nm_mapping)

    def term_loss(term: LossTerm):
        def loss(*tensors):
            return term_value(term, dict(zip(keys, tensors))).mean()
        return loss

    return PenaltyLoss(
        [Loss(keys, term_loss(term), weight=term.gain, name=term.key)
         for term in objective.terms],
        constraints=[],
    )


@beartype
def build_window_objective(cfg, sysid_cfg, nm_mapping: dict[str, list[str]]):
    """The run's objective per window, `rollout -> [batch]`: each term's
    window power mean times its gain, summed. Its batch mean is
    `build_control_loss`'s total. A planner needs it per window: each window
    is its own problem, and stops and keeps its best on its own."""
    objective, keys, term_value = _term_values(cfg, sysid_cfg, nm_mapping)

    def window_objective(data: dict) -> torch.Tensor:
        return sum(term.gain * term_value(term, data) for term in objective.terms)
    return window_objective


def build_term_values(cfg, sysid_cfg, nm_mapping: dict[str, list[str]]):
    """`rollout -> {term name: [batch]}`, each term's window value before its gain:
    what the report prints beside the bill, on the same rollout."""
    objective, _, term_value = _term_values(cfg, sysid_cfg, nm_mapping)
    return lambda data: {term.name: term_value(term, data) for term in objective.terms}


def _term_values(cfg, sysid_cfg, nm_mapping: dict[str, list[str]]):
    """(objective, the rollout keys it reads, `term_value(term, data) ->
    [batch]`, one term's power mean per window, before its gain)."""
    objective = resolve_objective(cfg, nm_mapping)
    _, _, hmax = horizons(cfg, sysid_cfg)
    keys = ["yn", "U", "D"] + (["R"] if objective.r_columns else [])
    if not cfg.policy_window:
        check_command_history(objective, cfg)
    check_difference_horizon(objective, cfg.horizon_steps, "horizon")
    if cfg.test_horizon is not None:
        check_difference_horizon(objective, cfg.test_horizon_steps, "test horizon")

    power = power_term(cfg, nm_mapping)
    if objective.reads_power and power is None:
        names = [t.name for t in objective.terms
                 if POWER in (t.column, t.target)]
        raise NotImplementedError(
            f"losses {names} read `{POWER}`, and nothing says what it is: define "
            "`power_channels` in nt_control.py, or `power_metric` for a proxy "
            "(`nt docs power_channels`)."
        )

    def series(name: str, data: dict, held: bool, lead: int = 0) -> torch.Tensor:
        """`name` over the scored horizon, [batch, P + lead]."""
        if name == POWER:
            return power(*power_inputs(data, hmax))
        return scored_series(objective, name, data, hmax, nm_mapping, held, lead)

    def term_value(term: LossTerm, data: dict) -> torch.Tensor:
        steps = data["yn"].shape[1] - hmax
        if data["U"].shape[1] != hmax - 1 + steps:
            raise ValueError(f"the rollout holds {data['U'].shape[1]} commands; its "
                             f"{hmax - 1} applied and {steps} scored need "
                             f"{hmax - 1 + steps}.")
        # A band is read at the end of the step, like the output it bounds; any other
        # D or reference column is held over the step (`windows.scored_steps`).
        held = term.target is None or objective.roles[term.target] != "Y"
        lead = int(differences_from_applied(term, objective))
        h = series(term.column, data, held, lead)
        if term.target is not None:
            h = h - series(term.target, data, held)
        h = apply_map(h, term.map)
        if h.shape[1] == 0:
            raise ValueError(f"losses[{term.name!r}] is a `first_difference` over one step, "
                             "which has no difference: only a plain command is "
                             "differenced against the last one applied.")
        weight = None
        if term.weight is not None:
            weight = series(term.weight, data, held=True)
            if term.map == "first_difference" and not lead:
                weight = weight[:, 1:]
        if term.signed:
            h = h * objective.kw_per_unit
        return window_power_mean(h, term.norm, weight, term.signed)

    return objective, keys, term_value


@beartype
def build_problem(cl_system: SystemPreview, loss: PenaltyLoss) -> Problem:
    return Problem([cl_system], loss)
