"""
The plan both planners optimise (`control.plan`, `control.mpc`), and how.

A plan is a free command per step, held as its share of the actuation range,
[batch, steps, nu] in [0, 1]. Adam steps the share, and every step is
clamped back into the box: projected gradient. (Held as σ(z) instead, a
command at a bound sits where σ' is ~0, so a step barely moves it even when
the gradient pulls it off: that read as converged.)

Each window of the batch is its own problem. The objective is summed over
windows for the gradient, so a window's steps do not depend on its
batch-mates (Adam's epsilon sees the gradient's scale), and each window
stops on its own, as early stopping does: once `patience` steps pass
without its objective improving by more than `rtol` of it. A stopped window
holds its best plan while the rest go on; the solve ends when every window
has stopped, or at `max_iters`. Every window ends at the best plan it saw.

Only a finite objective scores a plan: a NaN or infinite one neither improves
nor resets patience. A window that never scored finitely has failed (`FAILED`):
its plan is the unscored start, and no command may be issued from it. A window
whose objective went nonfinite after a finite one keeps that earlier plan, and
`diverged` says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn


class SharePlan(nn.Module):
    """One command per rollout step, `umin + share · (umax − umin)`.

    The closed loop calls it once per step, with the policy's windows, which
    it does not read; `step` counts the calls and is reset before a rollout.
    """

    def __init__(self, umin: torch.Tensor, umax: torch.Tensor, share: torch.Tensor):
        super().__init__()
        self.register_buffer("umin", umin)
        self.register_buffer("umax", umax)
        self.share = nn.Parameter(share.detach().clamp(0, 1).clone())   # [b, steps, nu]
        self.step = 0

    def forward(self, *windows: torch.Tensor) -> torch.Tensor:
        k = min(self.step, self.share.shape[1] - 1)
        self.step += 1
        return self.umin + self.share[:, k] * (self.umax - self.umin)


def share_of(u: torch.Tensor, umin: torch.Tensor, umax: torch.Tensor) -> torch.Tensor:
    """Commands as their share of the actuation range, in [0, 1]."""
    return ((u - umin) / (umax - umin).clamp_min(1e-9)).clamp(0, 1)


PATIENCE, MAX_ITERS, FAILED = "patience", "max_iters", "failed"


@dataclass(frozen=True)
class Solve:
    steps: int              # Adam steps taken
    status: list[str]       # per window: PATIENCE, MAX_ITERS or FAILED (no finite objective)
    best: torch.Tensor      # each window's best finite objective, inf when FAILED, [batch]
    diverged: torch.Tensor  # per window: kept an earlier plan after a nonfinite objective

    @property
    def converged(self) -> bool:
        """Every window stopped on patience with a finite plan, before max_iters."""
        return all(s == PATIENCE for s in self.status)

    @property
    def failed(self) -> torch.Tensor:
        """Per window, [batch] bool: no plan scored finitely."""
        return torch.tensor([s == FAILED for s in self.status], device=self.best.device)


def window_status(best: torch.Tensor, stopped: torch.Tensor) -> list[str]:
    """Each window's status from its best objective and whether patience stopped it."""
    return [FAILED if not math.isfinite(b) else PATIENCE if halted else MAX_ITERS
            for b, halted in zip(best.tolist(), stopped.tolist())]


def solve(plan: SharePlan, window_objective: Callable[[], torch.Tensor], lr: float,
          rtol: float, patience: int, max_iters: int) -> Solve:
    """Optimise `plan` in place; see the module docstring. `window_objective`
    rolls the plan out and returns its objective per window, [batch]."""
    share = plan.share
    n = share.shape[0]
    optimizer = torch.optim.Adam([share], lr=lr)
    inf = torch.full((n,), torch.inf, device=share.device)
    best, reference = inf.clone(), inf.clone()   # best seen; last real improvement
    best_share = share.detach().clone()
    wait = torch.zeros(n, dtype=torch.long, device=share.device)
    stopped = torch.zeros(n, dtype=torch.bool, device=share.device)
    finite = torch.ones(n, dtype=torch.bool, device=share.device)
    steps = 0
    while True:
        plan.step = 0
        values = window_objective()
        with torch.no_grad():
            v = values.detach()
            finite = torch.where(stopped, finite, torch.isfinite(v))
            better = ~stopped & finite & (v < best)
            best = torch.where(better, v, best)
            best_share[better] = share[better]
            improved = ~stopped & finite & (torch.isinf(reference)
                                            | (v < reference - rtol * reference.abs()))
            reference = torch.where(improved, v, reference)
            wait = torch.where(improved, torch.zeros_like(wait), wait + 1)
            stopped |= wait >= patience
        if stopped.all() or steps == max_iters:
            break
        optimizer.zero_grad()
        values.sum().backward()   # windows share no weights: a NaN stays in its own rows
        optimizer.step()
        steps += 1
        with torch.no_grad():
            share.clamp_(0, 1)
            share[stopped] = best_share[stopped]
    with torch.no_grad():
        share.copy_(best_share)
    return Solve(steps=steps, status=window_status(best, stopped), best=best,
                 diverged=~finite & torch.isfinite(best))
