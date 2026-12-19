"""
The training loop, for a model and a policy alike.

A fixed budget of `iters` steps, as in the amortized-weights paper's protocol:

  - **Schedule.** Every parameter group's rate ramps linearly from about zero to its
    peak over the first `RAMP` of the steps, then follows a cosine down to
    `FINAL_SHARE` of that peak. A group with its own peak (`physical_lr`) follows the
    same curve.
  - **Clip.** The loss is divided by its magnitude on the first batch, so it starts at
    ±1 whatever its units, and the gradient norm is clipped at `CLIP`. Adam is
    scale-invariant, so the division changes only what the clip means.
  - **Dev.** `EVALUATIONS` times, evenly spaced and at the last step, the dev set is
    scored and the best weights so far are kept. Training ends with them loaded.
    Every window counts once, however the dev set splits into batches.
  - **Finite.** A nonfinite training loss or gradient stops the run before the
    weights are updated (`RuntimeError`); a nonfinite dev loss, -inf included,
    never becomes the best.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import torch

from neurotemplate.common.progress import Progress

#: Share of the steps the rate ramps up over.
RAMP = 0.05
#: Where the cosine ends, as a share of the peak: the paper's 5e-3 to 5e-5.
FINAL_SHARE = 0.01
#: Gradient-norm clip, on the loss divided by its first-batch value.
CLIP = 1.0
#: How many times a run scores the dev set.
EVALUATIONS = 20


def _check_finite(value: float, what: str, step: int) -> None:
    if math.isfinite(value):
        return
    raise RuntimeError(
        f"The {what} is {value} at step {step}; training stopped before the update, so "
        "the weights are those of the step before. For a network, lower the learning "
        "rate (`lr`). For a thermal model, check its parameters' boxes and priors: a "
        "capacity or resistance near zero, or a box far off the data, blows a rollout up.")


@dataclass
class Fitted:
    best_state: dict
    best_dev: float


def move_to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def schedule(iters: int) -> Callable[[int], float]:
    """The rate at step `i` (0-based) as a share of the peak: a linear ramp, then a
    cosine from 1 to `FINAL_SHARE`."""
    ramp = max(int(RAMP * iters), 1)

    def share(i: int) -> float:
        if i < ramp:
            return (i + 1) / ramp
        progress = (i - ramp) / max(iters - ramp, 1)
        return FINAL_SHARE + (1 - FINAL_SHARE) * 0.5 * (1 + math.cos(math.pi * progress))
    return share


def _window_count(batch: dict) -> int:
    """How many windows `batch` holds: the batch dimension, counted once."""
    return next(v for v in batch.values() if isinstance(v, torch.Tensor)).shape[0]


def _score_dev(problem, dev_batches: Iterable[dict], device) -> dict:
    """Every scalar dev output, averaged over all dev windows (each batch's mean
    weighted by its window count), with `dev_loss` copied as `mean_dev_loss`."""
    problem.eval()
    totals, windows = {}, 0
    with torch.no_grad():
        for batch in dev_batches:
            output = problem(move_to_device(batch, device))
            n = _window_count(batch)
            windows += n
            for key, value in output.items():
                if isinstance(value, torch.Tensor) and value.dim() == 0:
                    totals[key] = totals.get(key, 0.0) + value * n
    means = {key: total / windows for key, total in totals.items()}
    means["mean_dev_loss"] = means["dev_loss"]
    return means


def _loss_scale(loss: torch.Tensor) -> float:
    """The magnitude of the first batch's training loss, which every step's loss is
    divided by; 1 for a zero loss. Positive, so the division never flips descent: a
    signed bill can start negative, and a zone in its band at zero cost."""
    scale = loss.item()
    if not math.isfinite(scale):
        raise RuntimeError(
            f"The training loss on the first batch is {scale}, before any step. Training "
            "divides by it so that one clip and one rate fit every project, which needs a "
            "finite loss; a non-finite one comes from a rollout that blows up or reads a "
            "missing value.")
    return abs(scale) or 1.0


def fit(problem, optimizer, train_batches: Iterator[dict], dev_batches: Iterable[dict], *,
        iters: int, device, progress: Progress, logger=None) -> Fitted:
    """Train `problem` for `iters` steps, leaving its best weights loaded."""
    if logger is not None:
        logger.log_weights(problem)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(iters))
    eval_every = max(iters // EVALUATIONS, 1)
    best_dev, best_state = float("inf"), deepcopy(problem.state_dict())
    scale = None
    losses = []
    progress.start(iters)
    for step in range(1, iters + 1):
        problem.train()
        output = problem(move_to_device(next(train_batches), device))
        loss = output["train_loss"]
        _check_finite(loss.item(), "training loss", step)
        if scale is None:
            scale = _loss_scale(loss)
        optimizer.zero_grad()
        (loss / scale).backward()
        norm = torch.nn.utils.clip_grad_norm_(problem.parameters(), CLIP)
        _check_finite(norm.item(), "gradient norm", step)
        optimizer.step()
        scheduler.step()
        if step == 1:
            progress.first_step()
        # Detached: a held loss holds its whole graph.
        output = {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in output.items()}
        losses.append(output["train_loss"])
        if step % eval_every and step != iters:
            continue

        output["mean_train_loss"] = torch.mean(torch.stack(losses))
        losses = []
        output = {**output, **_score_dev(problem, dev_batches, device)}
        dev = output["mean_dev_loss"].item()
        if math.isfinite(dev) and dev < best_dev:
            best_dev, best_state = dev, deepcopy(problem.state_dict())
        if logger is not None:
            logger.log_metrics(output, step=step)
        progress.update(step, output["mean_train_loss"].item(), dev)
    progress.finish()
    problem.load_state_dict(best_state)
    return Fitted(best_state, best_dev)

