"""
Per-run control reportcard: the verdicts on one controller, short enough to read.

The control-side counterpart of metrics/model_card.py, on the same rules:
exceptions rather than inventories, each check explained once, the full
output of every instrument in the run's `results/` folder.

Sections (in order):

  Verdict      — comfort, band-jump response, and a warning for each check
                 that fired (a dead power gradient, a command the surrogate
                 ignores, MPC solves at the cap)
  Controller   — family, size, window and bounds, identical entries grouped;
                 the surrogate is described on its own run's card
  Objective    — the loss table with each term's share before and after
                 training, the power diagnostic, and the objective's notes
  Comfort      — per regulated channel, worst first when there are many;
                 energy and effort on one line each
  Actuation    — per command, or only the ones parked or idle when there are
                 many
  Band jumps   — did the loop react when the reference moved
  Hyperparameters — one line

Only the ignored band jump is a verdict on the controller. Time at a bound is reported, not judged: a setpoint parked at its
least-aggressive limit while nothing is asked of it is correct control.

`render_gap_report` is the card `nt control gap` writes: the controller beside the
best open-loop plan.
"""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Optional

from neurotemplate.metrics.card import RESULTS_DIR, _names, _section
from neurotemplate.control.losses import Objective, resolve_objective
from neurotemplate.metrics.control import SATURATION_TOL
from neurotemplate.metrics.objective import ObjectiveBalance, PowerDiagnostics
from neurotemplate.control.windows import horizons
from neurotemplate.metrics.sensitivity import CommandSensitivity
from neurotemplate.metrics.model_card import MAX_ROWS, WORST_ROWS

from neurotemplate._typing import beartype

#: A band-jump request neither actuated nor answered this often is "largely ignored".
IGNORED_BELOW = 0.5
#: A command whose surrogate gradient is zero this often cannot be learned.
INSENSITIVE_AT = 0.5
#: Below this share of power steps passing no gradient, the clamp is not worth a line.
DEAD_POWER_AT = 0.01


def _header(name: str, timestamp: str, cfg, eval_time_s: float,
            best_dev_loss: Optional[float], train_time_s: Optional[float]) -> str:
    parts = [timestamp, f"sys-id run `{cfg.sysid_run_id}` (its reportcard describes "
             "the surrogate)"]
    if cfg.policy == "mpc":
        parts.append("MPC: nothing trained")
    if best_dev_loss is not None:
        parts.append(f"dev loss {best_dev_loss:.4g}")
    if train_time_s is not None:
        parts.append(f"trained {train_time_s:.0f} s")
    parts.append(f"evaluation {eval_time_s:.2f} s")
    return f"# Control reportcard: {name}\n\n" + " · ".join(parts) + "\n"


# ── Verdict ───────────────────────────────────────────────────────


def _verdict_section(results, balance: Optional[ObjectiveBalance],
                     trained: Optional[ObjectiveBalance],
                     power: Optional[PowerDiagnostics],
                     sensitivity: Optional[list[CommandSensitivity]], arch: dict) -> str:
    if isfinite(results.comfort_violation_rate):
        worst = max(results.comfort, key=lambda m: m.mean_exceedance)
        lines = [f"- **Comfort:** {results.comfort_violation_rate * 100:.1f}% of steps outside "
                 f"the band, mean exceedance {results.comfort_mean_exceedance:.4g} over "
                 f"{len(results.comfort)} regulated channel(s); worst `{worst.name}` "
                 f"{worst.mean_exceedance:.4g}."]
    else:
        lines = ["- **Comfort unavailable** because a command or comfort outcome was nonfinite."]
    if results.response:
        jumps = sum(r.n_jumps for r in results.response)

        def share(attr: str) -> float:
            return sum(getattr(r, attr) * r.n_jumps for r in results.response) / jumps
        lines.append(f"- **Band jumps:** {jumps} requests; actuated on "
                     f"{share('frac_actuated') * 100:.0f}%, moved the right way on "
                     f"{share('frac_closed') * 100:.0f}%, back in band on "
                     f"{share('frac_resolved') * 100:.0f}%.")
        # A controller that acted ahead of the jump need not move on its step, so
        # a request counts as ignored only if the channel did not answer it either.
        ignored = [r for r in results.response
                   if r.frac_actuated < IGNORED_BELOW and r.frac_closed < IGNORED_BELOW]
        if ignored:
            lines.append("- ⚠️ Requests largely ignored: " + _names(
                [f"{r.name} / {r.direction} ({r.frac_actuated * 100:.0f}% actuated, "
                 f"{r.frac_closed * 100:.0f}% moved the right way)"
                 for r in ignored], quote=False) + " (Band jumps).")
    else:
        lines.append("- **Band jumps:** none left a channel outside its band, so the "
                     "response is untested; a test reference whose band steps tests it.")
    if power is not None and power.frac_dead > DEAD_POWER_AT:
        lines.append(f"- ⚠️ No gradient through power on {power.frac_dead * 100:.0f}% of "
                     "scored steps: a clamp on the power path (Objective).")
    for s in sensitivity or []:
        if s.zero_share >= INSENSITIVE_AT:
            lines.append(f"- ⚠️ The surrogate ignores `{s.column}` on "
                         f"{s.zero_share * 100:.0f}% of recorded windows: its gradient is "
                         "zero there, so no controller can learn or plan it.")
    if arch.get("solves"):
        capped = sum(n >= arch["max_iters"] for n in arch["solves"]) / len(arch["solves"])
        if capped > 0:
            lines.append(f"- ⚠️ {capped * 100:.0f}% of MPC solves stopped at "
                         f"the solver's `max_iters` ({arch['max_iters']}) rather than converging.")
    if arch.get("failed_windows"):
        lines.append(f"- ⚠️ {arch['failed_windows']} MPC window solve(s) found no finite "
                     "objective: no command was issued there (NaN), so those windows' "
                     "scores are NaN from that step.")
    if arch.get("diverged_windows"):
        lines.append(f"- {arch['diverged_windows']} MPC window solve(s) went nonfinite and "
                     "commanded an earlier finite plan.")
    lines.append(f"\nEvery instrument's full output is in `{RESULTS_DIR}/` beside this card.")
    return _section("Verdict", "\n".join(lines))


# ── Controller ────────────────────────────────────────────────────


def _grouped(entries: dict[str, str]) -> list[str]:
    """{column: description} as one line per distinct description."""
    groups: dict[str, list[str]] = {}
    for column, text in entries.items():
        groups.setdefault(text, []).append(column)
    return [f"  - {text}: {_names(cols)}" for text, cols in groups.items()]


def _bounds_lines(arch: dict) -> list[str]:
    lines = ["- Command range:"] + _grouped({
        col: f"[{lo:.4g}, {hi:.4g}]"
        for col, lo, hi in zip(arch["u_cols"], arch["umin_phys"], arch["umax_phys"])})
    if arch.get("control_bounds"):
        lines += ["- `control_bounds` (a name moves per step):"] + _grouped({
            col: f"[{low}, {high}]" for col, (low, high) in arch["control_bounds"].items()})
    return lines


def _controller_section(arch: dict) -> str:
    inputs = ", ".join(f"`{key}`" for key in arch["inputs"])
    if arch["family"] == "mpc":
        lines = [
            f"- `mpc`: at every step, Adam plans {arch['horizon']} steps through the "
            f"surrogate (lr {arch['lr']:g} of each range, patience {arch['patience']}, "
            f"rtol {arch['rtol']:g}, cap {arch['max_iters']}) and commands the first; "
            f"reads {inputs}",
        ]
        if arch.get("solves"):
            steps = sorted(arch["solves"])
            lines.append(f"- {len(steps)} solves on the test windows; Adam steps median "
                         f"{steps[len(steps) // 2]}, max {steps[-1]}")
        return _section("Controller", "\n".join(lines + _bounds_lines(arch)))
    hsizes = arch["hsizes"] or "none (one affine map)"
    lines = [
        f"- `{arch['family']}` ({arch['nonlin']}, `{arch['bound_method']}`), hidden "
        f"{hsizes}, {arch['param_count']:,} params; {arch['insize']} inputs over {inputs}, "
        f"{arch['outsize']} outputs",
        "- Window, steps before / after now (a U column's ends at the last command):",
        *_grouped({col: f"past {e['past']}" + (f", future {e['future']}" if "future" in e else "")
                   + (f" every {e['stride']}" if "stride" in e else "")
                   for col, e in arch["window"].items()}),
    ]
    return _section("Controller", "\n".join(lines + _bounds_lines(arch)))


# ── Objective ─────────────────────────────────────────────────────


def _or_na(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def _objective_section(cfg, sysid_cfg, objective: Objective,
                       balance: Optional[ObjectiveBalance],
                       trained: Optional[ObjectiveBalance],
                       power: Optional[PowerDiagnostics],
                       notes: Optional[list[str]], trains: bool, results=None) -> str:
    """Objective weights do not port across datasets; the shares say what the
    controller was really asked to minimise, whatever the weights suggest."""
    h_sys, h_ctrl, _ = horizons(cfg, sysid_cfg)
    before = {} if balance is None else {t.name.removesuffix("_loss"): t for t in balance.terms}
    after = {} if trained is None else {t.name.removesuffix("_loss"): t for t in trained.terms}
    when = "before training" if trains else "through the controller"
    body = [
        f"Window rows including the current row: model {h_sys}, policy {h_ctrl}. Horizon {cfg.horizon}, "
        f"test horizon {cfg.test_horizon}. Regulated: {_names(objective.regulated)}. "
        "Each term is `gain · power-mean(map(operand))` per window, in physical units; "
        f"its share of the objective is measured on one batch {when}"
        + (" and after." if trained is not None else ".")
        + " The test value is the term's mean window value on the test rollout, before "
        "its gain, the same rollout the comfort and energy figures are taken on.\n",
        "| Term | Operand | Map | Norm | Weight | Gain | Test value | Share"
        + (" | Trained |" if trained is not None else " |"),
        "|---|---|---|---:|---|---:|---:|---:|" + ("---:|" if trained is not None else ""),
    ]
    for t in objective.terms:
        operand = f"`{t.column}`" + ("" if t.target is None else f" − `{t.target}`")
        map_ = "signed" if t.signed else t.map or "—"
        value = results.terms.get(t.name) if results is not None else None
        row = (f"| {t.name} | {operand} | {map_} | {t.norm:g} | "
               f"{'—' if t.weight is None else f'`{t.weight}`'} | {t.gain:g} | "
               f"{_or_na(value)} | ")
        row += f"{before[t.name].share * 100:.0f}% |" if t.name in before else "— |"
        if trained is not None:
            row += f" {after[t.name].share * 100:.0f}% |" if t.name in after else " — |"
        body.append(row)
    if power is not None:
        body.append(f"\n- Power reads exactly zero on {power.frac_zero * 100:.1f}% of scored "
                    f"steps and passes no gradient on {power.frac_dead * 100:.1f}%. Zero is "
                    "fine (equipment off); no gradient is a clamp on the power path — a "
                    "negative power head, or `relu`/`clamp_min` in `power_metric` — and "
                    "starves a cost term of exactly the cheap hours. `soft_clamp_min` "
                    "keeps the zero and passes gradient.")
    body += [f"- {n}" for n in notes or []]
    return _section("Objective", "\n".join(body))


# ── Comfort ───────────────────────────────────────────────────────


def _comfort_section(results) -> str:
    rows = sorted(results.comfort, key=lambda m: -m.mean_exceedance)
    shown = rows if len(rows) <= MAX_ROWS else rows[:WORST_ROWS]
    body = ["Mean exceedance is over all steps (tune on it); violation is the share "
            "of steps outside the band (accept on it). Physical units.\n"]
    if len(shown) < len(rows):
        body[0] += (f"The {len(shown)} worst of {len(rows)} channels; all are in "
                    f"`{RESULTS_DIR}/control_metrics.json`.\n")
    body += ["| Channel | Mean exceedance | Violation | Below | Above | Max excursion | "
             "Degree-hours |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in shown:
        if not isfinite(m.violation_rate):
            body.append(f"| `{m.name}` | unavailable | — | — | — | — | — |")
            continue
        body.append(f"| `{m.name}` | {m.mean_exceedance:.4g} | {m.violation_rate * 100:.1f}% | "
                    f"{m.frac_below * 100:.1f}% | {m.frac_above * 100:.1f}% | "
                    f"{m.max_violation:.4g} | {m.degree_hours:.4g} |")
    effort = ("n/a (one command and no earlier one to move from)"
              if results.mean_abs_du is None else f"{results.mean_abs_du:.4g}")
    body.append(f"\n- Effort: mean |ΔU| {effort} over every command.")
    e = results.energy
    if e is None:
        body.append("- Energy unavailable (no power signal).")
    else:
        body.append(f"- Mean power {e.mean_power:.4g} · peak {e.peak_power:.4g} · "
                    f"mean window peak {e.mean_window_peak:.4g} · "
                    f"energy per window {e.total_energy:.4g} (power × hours).")
        body.append(f"- Power below zero on {e.frac_negative * 100:.1f}% of steps, "
                    f"minimum {e.min_power:.4g}.")
        for name, value in e.weighted_energy.items():
            body.append(f"- Weighted energy for `{name}` averages {value:.4g} per window "
                        "(sum of weight × signed power × step hours, before gain).")
    return _section("Comfort", "\n".join(body))


def render_gap_report(plan, run_id: str) -> str:
    """The controller beside the best open-loop plan on the same windows
    (`control.plan`): a bar for any controller on this surrogate. Both rows score the
    windows the plan retained."""
    results = plan.policy_results
    names = [term.name for term in plan.policy.terms]
    by_name = [{term.name: term.value for term in balance.terms}
               for balance in (plan.policy, plan.plan)]
    cost = {} if results.energy is None else results.energy.weighted_energy
    plan_cost = {} if plan.results.energy is None else plan.results.energy.weighted_energy
    head = (["", "Objective"] + [n.removesuffix("_loss") for n in names]
            + ["Violation", "Mean exceedance"] + [f"∫`{w}`·power" for w in cost])
    rows = []
    for label, values, scored, weighted in (("Controller", by_name[0], results, cost),
                                            ("Best plan", by_name[1], plan.results, plan_cost)):
        rows.append([label, f"{sum(values.values()):.4g}"]
                    + [f"{values[n]:.4g}" for n in names]
                    + [f"{scored.comfort_violation_rate * 100:.1f}%",
                       f"{scored.comfort_mean_exceedance:.4g}"]
                    + [f"{weighted[w]:.4g}" for w in cost])
    kept = len(plan.out["source_idx"])
    notes = [f"Both rows score the same {kept} of {plan.windows} windows."]
    if plan.controller_failed:
        notes.append(f"The controller issued nonfinite commands or scored a nonfinite "
                     f"objective in {plan.controller_failed} window(s), excluded from both rows.")
    if plan.failed:
        notes.append(f"**{plan.failed} window(s) scored no finite objective from any start** "
                     "and are left out of both rows.")
    if plan.failed_starts:
        notes.append(f"{plan.failed_starts} of {plan.starts * plan.windows} starts never "
                     "scored finitely.")
    notes.append("Every winning plan stopped on patience." if not plan.capped else
                 f"**{plan.capped} winning plan(s) stopped at the solver's `max_iters` "
                 f"({plan.max_iters}) before patience**, so the bar may be understated.")
    if plan.diverged:
        notes.append(f"{plan.diverged} winning plan(s) went nonfinite and kept an earlier "
                     "finite plan.")
    body = [
        f"The best plan is a free command per step through the same surrogate, bounds "
        f"and objective, knowing every step ahead ({plan.time_s:.0f} s, {plan.starts} "
        f"start(s), {plan.steps} Adam steps). What it cannot do either, the surrogate does "
        "not make pay.\n",
        "- " + "\n- ".join(notes) + "\n",
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
    ] + ["| " + " | ".join(row) + " |" for row in rows]
    summary = (f"The best plan on the surrogate scores {plan.gap * 100:.0f}% below the controller."
               if plan.policy.total else "Percentage gap unavailable because the controller objective is zero.")
    return f"# Controller gap: {run_id}\n\n{summary}\n\n" + "\n".join(body) + "\n"


# ── Actuation ─────────────────────────────────────────────────────


def _actuation_section(results) -> str:
    """Per-command effort and time at a bound, without a verdict: read it
    with the band jumps, which tell "parked because nothing was asked" from
    "did not answer"."""
    body = [f"\"At a bound\" is within {SATURATION_TOL:.0%} of the range of the limit in "
            "force at that step; \"forced\" is a step whose limits meet. "
            "Time there is a fact, not a fault.\n"]
    acts = results.actuation
    if len(acts) <= MAX_ROWS:
        body += ["| Command | Bounds | Mean | Mean \\|Δu\\| | At lower | At upper | Forced |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        body += [f"| `{a.name}` | [{a.u_min:.4g}, {a.u_max:.4g}] | {a.mean_value:.4g} | "
                 f"{_or_na(a.mean_abs_du)} | {a.frac_at_min * 100:.0f}% | "
                 f"{a.frac_at_max * 100:.0f}% | {a.frac_forced * 100:.0f}% |" for a in acts]
    else:
        parked = [f"{a.name} {a.frac_saturated * 100:.0f}%" for a in acts
                  if a.frac_saturated > 0.5]
        idle = [a.name for a in acts
                if a.mean_abs_du is not None
                and a.mean_abs_du < SATURATION_TOL * (a.u_max - a.u_min)]
        body.append(f"- {len(acts)} commands; per command in "
                    f"`{RESULTS_DIR}/control_metrics.json`.")
        body.append("- At a bound more than half the time: "
                    + (_names(parked, quote=False) if parked else "none"))
        body.append(f"- Moving less than {SATURATION_TOL:.0%} of their range per step: "
                    + (_names(idle) if idle else "none"))
    beyond = [f"{a.name} {a.frac_beyond_data * 100:.1f}%" for a in acts if a.frac_beyond_data]
    if beyond:
        body.append("- Commanded outside the training record's range: "
                    + _names(beyond, quote=False))
    return _section("Actuation", "\n".join(body))


# ── Band jumps ────────────────────────────────────────────────────


def _response_section(results) -> Optional[str]:
    """Pooled violation ranked two real controllers backwards once: 16.6% vs
    17.9%, and the better-scoring one reacted to none of the band jumps that
    demanded cooling. This is the audit that tells them apart."""
    if not results.response:
        return None
    rows = sorted(results.response, key=lambda r: r.frac_actuated)
    shown = rows if len(rows) <= MAX_ROWS else rows[:WORST_ROWS]
    body = ["Each band step that left a channel outside the new band, scored until the "
            "next one: did a command move on that step, did the channel then move the "
            "demanded way, and was it back in band by the end.\n"]
    if len(shown) < len(rows):
        body[0] += f"The {len(shown)} least actuated of {len(rows)}.\n"
    body += ["| Channel | Demand | Jumps | Actuated | Right way | Back in band | "
             "Largest Δ command |", "|---|---|---:|---:|---:|---:|---|"]
    for r in shown:
        name, du = max(r.mean_du.items(), key=lambda kv: abs(kv[1]))
        body.append(f"| `{r.name}` | {r.direction} | {r.n_jumps} | "
                    f"{r.frac_actuated * 100:.0f}% | {r.frac_closed * 100:.0f}% | "
                    f"{r.frac_resolved * 100:.0f}% | `{name}` {du:+.3g} |")
    return _section("Band jumps", "\n".join(body))


def _hyperparameters_line(cfg) -> str:
    return _section("Hyperparameters", (
        f"lr {cfg.lr} · batch {cfg.batch_size} · {cfg.iters} steps · "
        f"test stride {cfg.test_stride} · seed {cfg.seed}"))


@beartype
def render_control_reportcard(
    cfg,
    sysid_cfg,
    arch: dict,
    nm_mapping: dict[str, list[str]],
    results,
    *,
    balance: Optional[ObjectiveBalance] = None,
    trained_balance: Optional[ObjectiveBalance] = None,
    power: Optional[PowerDiagnostics] = None,
    objective_notes: Optional[list[str]] = None,
    sensitivity: Optional[list[CommandSensitivity]] = None,
    run_name: Optional[str] = None,
    timestamp: Optional[str] = None,
    best_dev_loss: Optional[float] = None,
    train_time_s: Optional[float] = None,
) -> str:
    """
    Render the markdown reportcard for one control run.

    Args:
        arch:        Output of control.policy.describe_policy(...).
        results:     ControlResults for the controller.
        balance:     Optional objective.ObjectiveBalance from the pre-training
                     forward pass; `trained_balance` the same batch after.
        power:       Optional objective.power_diagnostics(...).
        objective_notes: Optional objective.objective_notes(...) prose.
        sensitivity: Optional metrics.sensitivity.command_sensitivity(...): per
                     command, how often the surrogate does not move with it.

    Returns:
        Markdown string. The caller writes it to disk and logs it.
    """
    name = run_name if run_name is not None else cfg.run
    ts = timestamp if timestamp is not None else datetime.now().isoformat(
        timespec="seconds"
    )
    trains = cfg.policy != "mpc"
    parts = [
        _header(name, ts, cfg, results.eval_time_s, best_dev_loss, train_time_s),
        _verdict_section(results, balance, trained_balance, power, sensitivity, arch),
        _controller_section(arch),
        _objective_section(cfg, sysid_cfg, resolve_objective(cfg, nm_mapping), balance,
                           trained_balance, power, objective_notes, trains, results),
        _comfort_section(results),
    ]
    parts.append(_actuation_section(results))
    response = _response_section(results)
    if response is not None:
        parts.append(response)
    parts.append(_hyperparameters_line(cfg))
    return "\n".join(parts)
