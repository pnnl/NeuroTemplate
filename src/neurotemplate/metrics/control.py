"""
Closed-loop control metrics in physical units.

Four groups, kept separate because they answer different questions and have
different units:

  - ComfortMetrics — per controlled channel: how often, how badly, and in
    which direction the comfort band was violated.
  - EnergyMetrics  — how much power the closed loop drew, and what the peaks
    looked like.
  - ActuationMetrics — per control input: how hard it worked and how much of
    the evaluation it spent pinned at a bound.
  - JumpResponse   — whether the loop actually reacted when the reference band
    moved, which the pooled comfort numbers cannot see.

The last two exist because pooled comfort scores are silent about behaviour:
a controller that pins one of its two actuators at a bound most of the time
can score *better* on violation rate than one that does not.

Neither carries a verdict on its own. Time on a bound is not evidence of a
fault — a setpoint held at its least-aggressive limit while nothing is demanded
of it produces exactly the same number as one that is stuck. What separates
those two is whether the loop moved when the reference band asked it to, which
is what JumpResponse measures. Read them together.

Everything here is a pure function over already-denormalized tensors. The
pipeline does the denormalization and the hook calls; this module only does
arithmetic, so the numbers are cheap to test against hand-computed cases.

Energy and weighted energy use the supplied values and elapsed hours.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import torch

from neurotemplate._typing import beartype


@dataclass
class ComfortMetrics:
    """Comfort-band performance for one controlled channel, in physical units.

    On which number to *tune*: prefer `mean_exceedance` or `rms_exceedance`.
    Both average over all steps, so they keep shrinking as a controller moves
    further inside the band, whereas `violation_rate` is a threshold count that
    saturates. When these metrics are computed against a surrogate rather than
    the real plant, that difference decides the outcome: measured over nine
    controllers spanning 2.5–52.2% true violation, argmin of surrogate
    `violation_rate` selected one 30 points worse than the best available,
    while argmin of either exceedance metric selected the true optimum.

    `violation_rate` remains the right *acceptance* criterion against the plant
    — it is what a building operator asks about — and `mean_violation` is the
    worst of the four to tune on, because averaging over violating steps only
    makes a permanently-but-barely-out-of-band controller look good.
    """
    name: str
    violation_rate: float   # fraction of (window, step) pairs outside the band
    frac_below: float       # too cold and too hot are different failures, so
    frac_above: float       # they are reported separately, not just summed
    mean_violation: float   # mean excursion over violating steps only (0 if none)
    mean_exceedance: float  # mean excursion over ALL steps — tune on this
    rms_exceedance: float   # root-mean-square excursion, the training loss's own
    max_violation: float    # worst single excursion
    degree_hours: float     # mean over windows of ∫|excursion| dt, in unit·h


@dataclass
class EnergyMetrics:
    """Closed-loop power/energy, in the native units of `power_metric`."""
    mean_power: float        # mean instantaneous power
    total_energy: float      # mean over windows of ∫power dt, in power·h
    peak_power: float        # worst instantaneous draw anywhere
    mean_window_peak: float  # mean of per-window maxima — demand-charge proxy
    # Mean over windows of ∫w·power dt, per weight column a power term carries
    # (a tariff, a carbon series). Always signed, in w·power·h.
    weighted_energy: dict[str, float] = field(default_factory=dict)
    min_power: float = 0.0       # lowest instant: below 0 is an export, or an
    frac_negative: float = 0.0   # import-only meter predicted negative this often


# A command within this share of the actuation range of a bound counts as
# sitting on that bound, and a step of at least this share counts as the
# controller having moved. Bound methods like `sigmoid_scale` never reach a
# limit exactly, so an exact comparison would report no saturation ever.
SATURATION_TOL = 0.01


@dataclass
class ActuationMetrics:
    """What one control input did over the evaluation, in physical units.

    `frac_at_min` / `frac_at_max` are the cheapest diagnostic in this module.
    They say how much of the evaluation each control spent against a limit,
    which no comfort statistic reports — but they do not say whether that was
    wrong. Pair them with `JumpResponse` before concluding anything.
    """
    name: str
    mean_value: float      # mean commanded value
    mean_abs_du: Optional[float]   # mean |Δ| between consecutive commands; None: one
                                   # command and no earlier one to move from
    frac_at_min: float     # share of steps on the lower limit in force at that step
    frac_at_max: float     # share of steps on the upper limit in force at that step
    frac_saturated: float  # share on *either* limit, forced steps excluded
    u_min: float           # the fixed range, for context
    u_max: float
    frac_forced: float = 0.0       # share of steps whose limits meet: no choice was left
    frac_beyond_data: float = 0.0  # share of commands outside the training record's range


@dataclass
class JumpResponse:
    """The loop's answer to reference-band step changes, one demand direction.

    A band jump that leaves the controlled channel outside the new band is a
    request the controller either answers or ignores. Pooled violation rates
    cannot tell those apart — a policy can score well by sitting still
    somewhere lucky — so each jump is scored on three separate things:

      actuated — some control moved on the same step as the jump
      closed   — the channel then moved in the demanded direction
      resolved — the channel was inside the band by the end of the segment

    `mean_du` breaks the reaction down per control input, which is what names
    the actuator that is not pulling its weight.
    """
    name: str                   # controlled channel
    direction: str              # "rise" (channel below band) or "fall" (above)
    n_jumps: int
    frac_actuated: float
    frac_closed: float
    frac_resolved: float
    mean_move: float            # mean signed channel movement over the segment
    mean_span: float            # mean steps scored per jump, i.e. the horizon
    mean_du: dict[str, float]   # mean signed Δcommand per control input


@beartype
def hours_per_step(t: torch.Tensor) -> float:
    """Timestep length in hours, from the `t` channel (seconds elapsed since
    the file's first row).

    `t` is [batch, time, 1]; the grid is uniform, so one difference is enough.
    """
    if t.shape[1] < 2:
        raise ValueError(
            f"Need at least 2 timesteps to infer dt; got {t.shape[1]}"
        )
    dt_s = float(t[0, 1, 0] - t[0, 0, 0])
    if dt_s <= 0:
        raise ValueError(f"Non-increasing time channel: dt = {dt_s} s")
    return dt_s / 3600.0


@beartype
def comfort_metrics(
    y: torch.Tensor,
    ymin: torch.Tensor,
    ymax: torch.Tensor,
    channel_names: list[str],
    step_hours: float,
) -> list[ComfortMetrics]:
    """
    Args:
        y:     [batch, time, n_ctrl] controlled channels in physical units.
        ymin:  [batch, time, n_ctrl] comfort lower band, same units.
        ymax:  [batch, time, n_ctrl] comfort upper band, same units.
        channel_names: names for the n_ctrl axis.
        step_hours: rollout timestep in hours (see `hours_per_step`).

    Returns:
        One ComfortMetrics per channel, in the order of channel_names.
    """
    if not (y.shape == ymin.shape == ymax.shape):
        raise ValueError(
            f"Shape mismatch: y {tuple(y.shape)}, ymin {tuple(ymin.shape)}, "
            f"ymax {tuple(ymax.shape)}"
        )
    if y.ndim != 3:
        raise ValueError(f"Expected 3D [batch, time, n_ctrl]; got {y.ndim}D")
    if len(channel_names) != y.shape[-1]:
        raise ValueError(
            f"channel_names has {len(channel_names)} entries but tensors have "
            f"n_ctrl={y.shape[-1]}"
        )

    y = y.detach().cpu()
    below = (ymin.detach().cpu() - y).clamp_min(0.0)   # >0 when too cold
    above = (y - ymax.detach().cpu()).clamp_min(0.0)   # >0 when too hot

    results = []
    for i, name in enumerate(channel_names):
        lo, hi = below[:, :, i], above[:, :, i]
        excursion = lo + hi           # only one side can be non-zero at a time
        valid = bool(torch.isfinite(excursion).all())
        violating = excursion > 0

        n_violating = int(violating.sum())
        mean_violation = (
            float(excursion[violating].mean()) if n_violating else 0.0
        )

        results.append(ComfortMetrics(
            name=name,
            violation_rate=float(violating.float().mean()) if valid else math.nan,
            frac_below=float((lo > 0).float().mean()) if valid else math.nan,
            frac_above=float((hi > 0).float().mean()) if valid else math.nan,
            mean_violation=mean_violation if valid else math.nan,
            mean_exceedance=float(excursion.mean()),
            rms_exceedance=float(excursion.pow(2).mean().sqrt()),
            max_violation=float(excursion.max()),
            # Sum over time for each window, then average across windows: the
            # per-window integral is what a building operator recognizes.
            degree_hours=float(excursion.sum(dim=1).mean()) * step_hours,
        ))

    return results


@beartype
def energy_metrics(power: torch.Tensor, step_hours: float,
                   weights: Optional[dict[str, torch.Tensor]] = None) -> EnergyMetrics:
    """
    Args:
        power: [batch, time] instantaneous power per rollout window.
        step_hours: rollout timestep in hours.
        weights: {column: [batch, time]} per-step weights in physical units
            (a tariff), co-indexed with `power`.

    Peak conventions, both reported because they answer different questions:
    `peak_power` is the worst instant anywhere in the evaluation, while
    `mean_window_peak` is the typical per-window peak — closer to what a
    demand charge bills against. Neither applies rolling-average smoothing;
    that is a tariff detail and belongs in the use case.
    """
    if power.ndim != 2:
        raise ValueError(f"Expected 2D [batch, time] power; got {power.ndim}D")
    weights = weights or {}
    for name, weight in weights.items():
        if weight.shape != power.shape:
            raise ValueError(
                f"weight {name!r} {tuple(weight.shape)} must be co-indexed with "
                f"power {tuple(power.shape)} — same windows, same steps."
            )

    power = power.detach().cpu()
    window_peaks = power.max(dim=1).values
    weighted = {name: float((power * weight.detach().cpu()).sum(dim=1).mean()) * step_hours
                for name, weight in weights.items()}

    return EnergyMetrics(
        mean_power=float(power.mean()),
        total_energy=float(power.sum(dim=1).mean()) * step_hours,
        peak_power=float(power.max()),
        mean_window_peak=float(window_peaks.mean()),
        weighted_energy=weighted,
        min_power=float(power.min()),
        frac_negative=float((power < 0).float().mean()),
    )


@beartype
def actuation_metrics(
    u: torch.Tensor,
    u_names: list[str],
    low: torch.Tensor,
    high: torch.Tensor,
    u_min: torch.Tensor,
    u_max: torch.Tensor,
    data_min: torch.Tensor,
    data_max: torch.Tensor,
    previous: Optional[torch.Tensor] = None,
) -> list[ActuationMetrics]:
    """
    Args:
        u:      [batch, time, nu] commanded controls in physical units.
        u_names: names for the nu axis.
        low/high: the limits in force at each step, shaped like `u`
            (`policy.command_limits`).
        u_min/u_max: the fixed range, one per control, for context.
        data_min/data_max: each control's range in the training record.
        previous: [batch, 1, nu] the command applied before `u`, which the first move
            is measured from; None: moves within `u` only. Bound shares read `u` alone.

    Returns:
        One ActuationMetrics per control, in the order of u_names.
    """
    if u.ndim != 3:
        raise ValueError(f"Expected 3D [batch, time, nu] controls; got {u.ndim}D")
    if len(u_names) != u.shape[-1]:
        raise ValueError(
            f"u_names has {len(u_names)} entries but the control tensor has "
            f"nu={u.shape[-1]}"
        )
    for name, x in (("u_min", u_min), ("u_max", u_max), ("data_min", data_min),
                    ("data_max", data_max)):
        if x.shape != (len(u_names),):
            raise ValueError(f"{name} must have one entry per control ({len(u_names)}); "
                             f"got {tuple(x.shape)}")
    if low.shape != u.shape or high.shape != u.shape:
        raise ValueError(f"low/high must be shaped like u {tuple(u.shape)}; "
                         f"got {tuple(low.shape)} and {tuple(high.shape)}")

    u, low, high = (x.detach().cpu() for x in (u, low, high))
    u_min, u_max, data_min, data_max = (
        x.detach().cpu() for x in (u_min, u_max, data_min, data_max))
    moves = u if previous is None else torch.cat([previous.detach().cpu(), u], dim=1)
    du = (moves[:, 1:, :] - moves[:, :-1, :]).abs()

    results = []
    for j, name in enumerate(u_names):
        uj, lo, hi = u[:, :, j], low[:, :, j], high[:, :, j]
        # Limits that meet leave one command: forced, not a choice to sit at a bound.
        forced = hi == lo
        hit = SATURATION_TOL * (hi - lo)      # 1% of the range in force at that step
        at_min = ~forced & (uj <= lo + hit)
        at_max = ~forced & (uj >= hi - hit)
        beyond = (uj < data_min[j]) | (uj > data_max[j])
        results.append(ActuationMetrics(
            name=name,
            mean_value=float(uj.mean()),
            mean_abs_du=float(du[:, :, j].mean()) if du.shape[1] else None,
            frac_at_min=float(at_min.float().mean()),
            frac_at_max=float(at_max.float().mean()),
            frac_saturated=float((at_min | at_max).float().mean()),
            u_min=float(u_min[j]),
            u_max=float(u_max[j]),
            frac_forced=float(forced.float().mean()),
            frac_beyond_data=float(beyond.float().mean()),
        ))
    return results


def _band_jumps(lo: torch.Tensor, hi: torch.Tensor) -> list[int]:
    """Steps at which the band moved, for one (window, channel) pair.

    Read off the band itself, so a sampled band, an occupancy schedule and a
    recorded setpoint are audited the same way.

    A band that changes at *every* step — a continuously varying reference
    rather than a piecewise-constant one — leaves no segment to score, and
    `response_audit` then reports nothing rather than reporting noise.
    """
    changed = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    return (changed.nonzero().flatten() + 1).tolist()


@beartype
def response_audit(
    y: torch.Tensor,
    ymin: torch.Tensor,
    ymax: torch.Tensor,
    u: torch.Tensor,
    channel_names: list[str],
    u_names: list[str],
    u_min: torch.Tensor,
    u_max: torch.Tensor,
) -> list[JumpResponse]:
    """Score every reference-band step change that left the channel out of band.

    Args:
        y/ymin/ymax: [batch, time, n_ctrl] controlled channel and its band, in
            physical units.
        u:      [batch, time, nu] commanded controls in physical units.
        u_min/u_max: actuation bounds in physical units, used to size the step
            that counts as the controller having reacted.

    Each jump is scored over the segment that follows it — up to the next jump,
    or the end of the window. That keeps the horizon parameter-free: the
    question is whether the loop answered the request before the request
    changed again.

    Returns one JumpResponse per (channel, direction) that had at least one
    such jump, so an empty list means the band never moved the channel out of
    its own band and there was nothing to audit.
    """
    if not (y.shape == ymin.shape == ymax.shape):
        raise ValueError(
            f"Shape mismatch: y {tuple(y.shape)}, ymin {tuple(ymin.shape)}, "
            f"ymax {tuple(ymax.shape)}"
        )
    if y.ndim != 3 or u.ndim != 3:
        raise ValueError("Expected 3D [batch, time, n] tensors")
    if y.shape[:2] != u.shape[:2]:
        raise ValueError(
            f"y and u must share batch/time; got {tuple(y.shape[:2])} vs "
            f"{tuple(u.shape[:2])}"
        )
    if len(channel_names) != y.shape[-1] or len(u_names) != u.shape[-1]:
        raise ValueError(
            f"Name lists must match tensor widths: {len(channel_names)} vs "
            f"n_ctrl={y.shape[-1]}, {len(u_names)} vs nu={u.shape[-1]}"
        )

    y, ymin, ymax, u = (t.detach().cpu() for t in (y, ymin, ymax, u))
    du_tol = SATURATION_TOL * (u_max.detach().cpu() - u_min.detach().cpu())
    n_windows, n_steps, _ = y.shape

    # (channel, direction) -> list of per-jump records.
    hits: dict[tuple[str, str], list[dict]] = {}
    for w in range(n_windows):
        for c, name in enumerate(channel_names):
            lo, hi = ymin[w, :, c], ymax[w, :, c]
            jumps = _band_jumps(lo, hi)
            for n, i in enumerate(jumps):
                end = jumps[n + 1] - 1 if n + 1 < len(jumps) else n_steps - 1
                if end <= i:
                    continue
                y_at, y_end = float(y[w, i, c]), float(y[w, end, c])
                lo_i, hi_i = float(lo[i]), float(hi[i])
                if lo_i <= y_at <= hi_i:
                    continue  # the jump asked for nothing
                direction = "rise" if y_at < lo_i else "fall"
                sign = 1.0 if direction == "rise" else -1.0
                du = u[w, i, :] - u[w, i - 1, :]
                # A one-sided band has no width to scale by; any move the
                # right way counts.
                width = hi_i - lo_i
                move_tol = SATURATION_TOL * width if math.isfinite(width) else 0.0
                hits.setdefault((name, direction), []).append({
                    "actuated": bool((du.abs() > du_tol).any()),
                    "closed": sign * (y_end - y_at) > move_tol,
                    "resolved": (float(ymin[w, end, c]) <= y_end
                                 <= float(ymax[w, end, c])),
                    "move": y_end - y_at,
                    "span": float(end - i),
                    "du": du,
                })

    def mean_of(rows: list[dict], key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows)

    results = []
    for name in channel_names:                 # stable, name-then-direction order
        for direction in ("rise", "fall"):
            rows = hits.get((name, direction))
            if not rows:
                continue
            mean_du = torch.stack([r["du"] for r in rows]).mean(dim=0)
            results.append(JumpResponse(
                name=name,
                direction=direction,
                n_jumps=len(rows),
                frac_actuated=mean_of(rows, "actuated"),
                frac_closed=mean_of(rows, "closed"),
                frac_resolved=mean_of(rows, "resolved"),
                mean_move=mean_of(rows, "move"),
                mean_span=mean_of(rows, "span"),
                mean_du={n: float(mean_du[j]) for j, n in enumerate(u_names)},
            ))
    return results


@beartype
def comfort_to_dict(metrics: list[ComfortMetrics]) -> dict:
    """JSON-serializable comfort metrics (for MLflow / disk)."""
    return {m.name: {k: v for k, v in asdict(m).items() if k != "name"}
            for m in metrics}


@beartype
def actuation_to_dict(metrics: list[ActuationMetrics]) -> dict:
    """JSON-serializable actuation metrics (for MLflow / disk)."""
    return {m.name: {k: v for k, v in asdict(m).items() if k != "name"}
            for m in metrics}


@beartype
def response_to_dict(responses: list[JumpResponse]) -> dict:
    """JSON-serializable band-jump audit (for MLflow / disk)."""
    return {f"{r.name} | {r.direction}": {k: v for k, v in asdict(r).items()
                                          if k not in ("name", "direction")}
            for r in responses}
