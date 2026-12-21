"""
Shared orchestration for the sysid pipeline.

Public surface (functions that earn their keep by composing multiple
non-trivial steps):

  - evaluate_and_plot(...)  — rollout + per-channel metrics + plotting
  - prepare_data(...)       — everything computed from the data before a model
  - render_reportcard(...)  — describe_dynamics + render
  - write_reportcard(...)   — disk + MLflow
  - log_test_results(...)   — flatten metrics into MLflow log_metrics
  - train_and_evaluate(...) — one full training run (`nt model train`)

`synth_cfg` is computed once at the entry point (via nt_model.synth_cfg)
and passed to the evaluation path. None means "physics checks disabled for
this run" — the single fact, not a re-check at every callsite. Training never
sees it: the scenarios are assertions on the trained surrogate, not a loss.

`train_and_evaluate` also owns the seed-ensemble loop (`cfg.ensemble_seeds`):
every number this module produces is otherwise a single seed's draw, and this
is the one place that both trains a final model and produces the reportcard,
so it is the DRY home for turning several draws into a reported spread. See
ModelingConfig.ensemble_seeds and model_card.EnsembleSpread.
"""

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter as tic
from typing import Optional

import numpy as np
import torch
from pandas import DataFrame

from neurotemplate._typing import beartype

from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.common.data_file import MODEL_ROLES, load_data_file, nm_mapping as read_roles
from neurotemplate.common.data_utils import (
    check_complete,
    compute_norm_stats,
    get_data_splits,
    get_grad_masks,
    get_sw_dict_multi,
    pool_dfs,
    to_df,
    warn_degenerate_columns,
)
from neurotemplate.modeling.experiment import fit_dynamics, set_seeds
from neurotemplate.modeling.heads import HeadStack, RegressionHead
from neurotemplate.metrics.keys import MetricLog
from neurotemplate.metrics.rollout import (
    ChannelMetrics,
    RolloutStability,
    error_slopes,
    metrics_to_dict,
    per_channel_metrics,
    rollout_stability,
    skill,
    stability_to_dict,
)
from neurotemplate.metrics.card import RESULTS_DIR, write_reportcard as _write_reportcard
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.dynamics import describe_dynamics, fill_spinup
from neurotemplate.modeling.plotting import plot_predictions, plot_synthetic
from neurotemplate.metrics.model_card import (
    EnsembleSpread,
    render_reportcard as _render_reportcard,
    spread_stats,
)
from neurotemplate.metrics.whiteness import Whiteness, record_whiteness, whiteness_to_dict
from neurotemplate.metrics.physics import (
    ReadoutSummary,
    ScenarioOutcome,
    ScenarioResult,
    SynthSpec,
    build_scenarios,
    checks_to_dict,
    readouts_to_dict,
    run_scenarios,
)


# ── Block spec resolution ────────────────────────────────────────


def resolve_nm_mapping(cfg: ModelingConfig, df: DataFrame) -> dict[str, list[str]]:
    """The run's column roles, from `data.yaml`, checked against this record."""
    mapping = read_roles(load_data_file(cfg.data_file), list(df.columns))
    # Controller references can change independently of the frozen model.
    return {key: mapping[key] for key in (*MODEL_ROLES, "t")}


def resolve_block_spec(hooks, nm_mapping: dict[str, list[str]], cfg: ModelingConfig):
    """Call the hooks module's optional `block_mapping`, or None if it has none."""
    if hasattr(hooks, "block_mapping"):
        return hooks.block_mapping(nm_mapping, cfg)
    return None


@dataclass
class PreparedData:
    """What a training run computes from the data once, before any model.

    Field names are `train_and_evaluate`'s keyword arguments, so a prepared
    run is handed over as `train_and_evaluate(cfg, logger=..., **vars(data))`.
    """
    train_dfs: list[DataFrame]
    dev_dfs: list[DataFrame]
    test_dfs: list[DataFrame]
    freq_s: float
    nm_mapping: dict[str, list[str]]
    block_spec: Optional[dict[str, dict]]
    norm_stats: dict
    grad_masks: dict
    synth_cfg: Optional[SynthSpec]
    head_stack: HeadStack


def prepare_data(cfg: ModelingConfig, hooks) -> PreparedData:
    """Load the three splits, map them, fit the norm stats, build the heads.

    The splits stay in physical units: a model normalises for itself (see
    `contract`). Norm stats are fitted on all training files pooled, so each
    column's range is the union of the training data; windowing stays per
    file.
    Sets `cfg.steps_per_hour` from the data's own sampling frequency — before
    the hooks see `cfg`, since `block_mapping` may read it.
    """
    train_raws, dev_raws, test_raws, freq_s = get_data_splits(cfg)
    cfg.steps_per_hour = 3600.0 / freq_s
    # Column roles only need the schema, and get_data_splits has already
    # checked every file carries the same columns.
    nm_mapping = resolve_nm_mapping(cfg, train_raws[0])
    for name, dfs in (("train", train_raws), ("dev", dev_raws), ("test", test_raws)):
        check_complete(dfs, [c for role in MODEL_ROLES for c in nm_mapping[role]], name)
    block_spec = resolve_block_spec(hooks, nm_mapping, cfg)
    fill_spinup(cfg, nm_mapping, block_spec)
    cfg.fill_windows(min(len(df) for df in test_raws))
    cfg.check_windows()

    norm_config = getattr(hooks, "column_norm_config", lambda nm: {})
    norm_stats = compute_norm_stats(
        df=pool_dfs(train_raws), norm_type=cfg.norm_type,
        column_overrides=norm_config(nm_mapping),
    )
    warn_degenerate_columns(norm_stats, nm_mapping)
    synth_cfg = None
    if hasattr(hooks, "synth_cfg"):
        synth_cfg = hooks.synth_cfg(nm_mapping, norm_stats)
    if synth_cfg is not None:
        # Before the first step, not after the last: the checks run once
        # training is over, and `build_scenarios` re-validates on reload.
        synth_cfg.validate(nm_mapping)
    return PreparedData(
        train_dfs=train_raws,
        dev_dfs=dev_raws,
        test_dfs=test_raws,
        freq_s=freq_s,
        nm_mapping=nm_mapping,
        block_spec=block_spec,
        norm_stats=norm_stats,
        grad_masks=get_grad_masks(grad_path=cfg.grad_path, nm_mapping=nm_mapping),
        synth_cfg=synth_cfg,
        head_stack=(hooks.output_heads(nm_mapping, norm_stats) if hasattr(hooks, "output_heads")
                    else HeadStack([RegressionHead() for _ in nm_mapping["Y"]], nm_mapping["Y"])),
    )


# ── Result type ──────────────────────────────────────────────────


@dataclass
class TestResults:
    """Bundle of test-time outputs. Tensors stay internal to evaluate_and_plot."""
    metrics: list[ChannelMetrics]
    stability: list[RolloutStability]  # rollout shape, to catch ramping models
    normalized_rmse: float  # RMSE over every channel, each normalised by its stats
    test_time_s: float
    # Physics assertions on the thermal states. None when the use case opted
    # out of synth_cfg.
    physics: Optional[list[ScenarioResult]] = None
    # Rollout length the scenarios ran for, so the reportcard can state it.
    physics_steps: Optional[int] = None
    # Order statistics for the Y channels that are not thermal states. These
    # carry no verdict — see physics.ReadoutSummary.
    readouts: Optional[list[ReadoutSummary]] = None
    # The same metrics for persistence — hold the last seeded state for the
    # whole window — as the bar a surrogate has to clear.
    persistence: list[ChannelMetrics] = field(default_factory=list)
    # Whiteness of the one-step-ahead residuals, per continuous Y channel.
    whiteness: list[Whiteness] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)


@dataclass
class TrainedModel:
    """One finished training run: its MLflow id and what it produced."""
    run_id: str
    dyn_sys: object
    best_dev_loss: Optional[float]     # None at lr: 0, which trains nothing
    train_time_s: Optional[float]
    test_results: TestResults
    # None unless cfg.ensemble_seeds > 1.
    ensemble: Optional[EnsembleSpread]


# ── Test eval + plotting (one operation) ────────────────────────


@torch.no_grad()
def calibrate_trends(cfg, dyn_sys, dev_dfs, nm_mapping, freq_s, stability):
    """Use only development windows on the test grid for each channel's limit."""
    h = cfg.history_steps
    steps = h + cfg.test_horizon_steps
    frames = [df for df in dev_dfs if len(df) >= steps]
    if not frames or not stability:
        return
    data = get_sw_dict_multi(frames, cfg, nm_mapping, steps, cfg.test_stride_steps)
    data.pop("source_idx")
    out = dyn_sys(data)
    slopes = error_slopes(out["yn"][:, h:-1], out["Y"][:, h:], freq_s)
    for channel, limit in zip(stability, slopes.abs().amax(0).tolist()):
        if math.isfinite(limit):
            channel.dev_trend_limit = limit


@beartype
def evaluate_and_plot(
    cfg: ModelingConfig,
    dyn_sys,
    test_dfs: list[DataFrame],
    nm_mapping: dict[str, list[str]],
    norm_stats: dict,
    synth_cfg: Optional[SynthSpec],
    freq_s: float,
    plot_run_dir: Optional[Path],
    logger=None,
    grad_masks: Optional[dict] = None,
) -> TestResults:
    """
    Roll the model out on the test split, compute per-channel metrics,
    and (if cfg.plot) drop prediction + synth plots in plot_run_dir, which
    may be None only when cfg.plot is off.

    The raw rollout tensors do not escape this function — anything a
    caller needs ends up in TestResults or in the on-disk plots.

    `test_dfs` is always a list (length >= 1). Windows from every file
    are pooled into one rollout and the resulting per-channel metrics
    are pooled too; `_plot_predictions` routes each batch's plot to its
    originating df via `source_idx`.

    `synth_cfg=None` disables the synth subsystem (no plots, no eval).
    """
    if cfg.plot and plot_run_dir is None:
        raise ValueError("cfg.plot is on but no plot_run_dir was given.")
    test_data = get_sw_dict_multi(
        dfs=test_dfs, cfg=cfg, nm_mapping=nm_mapping,
        steps=cfg.history_steps + cfg.test_horizon_steps, stride=cfg.test_stride_steps,
    )
    # source_idx is bookkeeping for the per-batch plot router only — the
    # surrogate Node doesn't expect it among its inputs.
    source_idx = test_data.pop("source_idx")

    t0 = tic()
    with torch.no_grad():
        test_out = dyn_sys(test_data)
    test_time_s = tic() - t0

    # System output prepends the initial condition; slice past the history_steps
    # history when comparing to ground truth.
    pred = test_out["yn"][:, cfg.history_steps:-1, :]
    true = test_out["Y"][:, cfg.history_steps:, :]
    metrics = per_channel_metrics(pred, true, nm_mapping["Y"])
    if logger is not None:
        from neurotemplate.modeling.evaluation import save_evaluation
        save_evaluation(logger, cfg, test_dfs, nm_mapping["Y"], pred.cpu().numpy())
    # RMSE alone cannot see a model that has stopped responding to its inputs
    # and is emitting a ramp; compare the rollout's shape to the truth's too.
    unavailable = []
    stability = []
    if pred.shape[1] >= 2:
        stability = rollout_stability(pred, true, nm_mapping["Y"], freq_s)
    else:
        unavailable.append("Rollout shape unavailable (1 target per window, need 2).")

    # Persistence sees exactly what the rollout sees at its start — the
    # seeded history — and holds the last of it. Same span, same units.
    persist = test_out["Y"][:, cfg.history_steps - 1:cfg.history_steps, :].expand_as(true)
    persistence = per_channel_metrics(persist, true, nm_mapping["Y"])

    # One unitless headline number: pooling channels is only meaningful
    # with each scaled by its stats, as the training loss scales them.
    stretch = torch.tensor([norm_stats[c]["stretch"] for c in nm_mapping["Y"]],
                           dtype=pred.dtype, device=pred.device)
    normalized_rmse = ((pred - true) / stretch).pow(2).mean().sqrt().item()

    residuals = one_step_residuals(cfg, dyn_sys, test_dfs, nm_mapping)
    white = []
    for i, name in enumerate(nm_mapping["Y"]):
        records = {key: values[:, i] for key, values in residuals.items()}
        result, files = record_whiteness(records, name, freq_s)
        if result is not None:
            white.append(result)
        for key, info in files.items():
            if "reason" in info:
                unavailable.append(f"Whiteness unavailable for {name}, file {key} "
                                   f"(n={info['n']}), {info['reason']}.")

    # Physics assertions on synthetic states the recorded data never visits.
    # The verdicts are the point; the figures are for when one surprises you.
    outcome = _run_physics_checks(
        cfg, dyn_sys, nm_mapping, norm_stats, synth_cfg, freq_s,
        plot_run_dir, logger, grad_masks,
    )

    if cfg.plot:
        _plot_predictions(
            cfg, test_out, test_dfs, source_idx, nm_mapping, norm_stats,
            plot_run_dir, logger,
        )

    return TestResults(
        metrics=metrics,
        stability=stability,
        normalized_rmse=normalized_rmse,
        test_time_s=test_time_s,
        physics=None if outcome is None else outcome.verdicts,
        physics_steps=None if outcome is None else synth_steps(cfg, freq_s),
        readouts=None if outcome is None else outcome.readouts,
        persistence=persistence,
        whiteness=white, unavailable=unavailable,
    )


#: Windows per forward pass of the one-step residual sweep.
_ONE_STEP_BATCH = 4096


def one_step_residuals(cfg, dyn_sys, test_dfs: list[DataFrame],
                       nm_mapping: dict[str, list[str]]) -> dict:
    """One-step errors keyed by test file index, in physical units."""
    data = get_sw_dict_multi(dfs=test_dfs, cfg=cfg, nm_mapping=nm_mapping,
                             steps=cfg.history_steps + 1, stride=1)
    source = data.pop("source_idx").cpu().numpy()
    n = data["Y"].shape[0]
    errors = []
    with torch.no_grad():
        for start in range(0, n, _ONE_STEP_BATCH):
            out = dyn_sys({k: v[start:start + _ONE_STEP_BATCH] for k, v in data.items()})
            h = cfg.history_steps
            errors.append((out["yn"][:, h, :] - out["Y"][:, h, :]).cpu().numpy())
    pooled = np.concatenate(errors)
    return {frame.attrs.get("path") or str(i): pooled[source == i]
            for i, frame in enumerate(test_dfs)}


def trained_heads(dyn_sys, norm_stats: dict) -> Optional[HeadStack]:
    """The trained model's head stack in physical units, or None without heads."""
    head_stack = getattr(contract_model(dyn_sys), "head_stack", None)
    return None if head_stack is None else head_stack.physical(norm_stats)


def _plot_predictions(
    cfg, test_out, test_dfs, source_idx, nm_mapping, norm_stats,
    plot_run_dir, logger,
):
    """Per-batch prediction plots, routed back to each window's source df.

    `source_idx[batch]` is the originating df index in `test_dfs`. Each
    prediction window's `sec_elapsed` is anchored to its source df's
    start timestamp inside `plot_predictions`, so cross-file pooling
    would misalign the time axis if we used a single concatenated df.
    """
    src = source_idx.detach().cpu().tolist()
    for batch in range(test_out["yn"].shape[0]):
        pred_dict = {
            "Y": test_out["yn"][batch, :-1, :].detach().cpu().numpy(),
            "t": test_out["t"][batch].detach().cpu().numpy(),
        }
        df_pred = to_df(data=pred_dict, nm_mapping=nm_mapping)
        plot_predictions(
            cfg=cfg,
            df_true=test_dfs[src[batch]], df_pred=df_pred,
            run_dir=str(plot_run_dir),
            logger=logger,
        )


@beartype
def synth_steps(cfg: ModelingConfig, freq_s: float) -> int:
    """Scenario horizon in steps, from `cfg.synth_hours` and the data's own dt.

    The sampling frequency is already on hand wherever the scenarios run, so
    the horizon can be specified in hours instead of an unlabelled step count.
    Floored at 2 steps, which is the least a rollout can measure anything over.
    """
    if freq_s <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {freq_s}")
    return max(2, round(cfg.synth_hours * 3600.0 / freq_s))


def _run_physics_checks(
    cfg, dyn_sys, nm_mapping, norm_stats, synth_cfg, freq_s,
    plot_run_dir, logger, grad_masks=None,
) -> Optional[ScenarioOutcome]:
    """Assert the four physics scenarios; plot their traces if plotting is on.

    Returns None when the use case opted out (`synth_cfg` hook returns None).
    """
    dyn_sys.eval()
    scenarios = build_scenarios(
        system=dyn_sys,
        nm_mapping=nm_mapping,
        norm_stats=norm_stats,
        synth_cfg=synth_cfg,
        history_steps=cfg.history_steps,
        n_scenarios=cfg.synth_n_scenarios,
        n_steps=synth_steps(cfg, freq_s),
        device=cfg.device,
        grad_masks=grad_masks,
    )
    if scenarios is None:
        return None

    outcome = run_scenarios(scenarios)

    if cfg.plot:
        synth_dir = plot_run_dir / "synthetic"
        plot_synthetic(
            [s.trace(cfg.synth_n_plot) for s in scenarios],
            run_dir=str(synth_dir), norm_stats=norm_stats,
            freq_s=freq_s, n_plot=cfg.synth_n_plot,
        )
        if logger is not None:
            logger.log_artifact(synth_dir, artifact_path="plots")

    return outcome


# ── Reportcard ──────────────────────────────────────────────────


@beartype
def render_reportcard(
    cfg: ModelingConfig,
    dyn_sys,
    test_results: TestResults,
    norm_stats: dict,
    nm_mapping: dict[str, list[str]],
    *,
    head_stack: Optional[HeadStack] = None,
    test_dfs: Optional[list[DataFrame]] = None,
    run_name: Optional[str] = None,
    best_dev_loss: Optional[float] = None,
    train_time_s: Optional[float] = None,
    split_sizes: Optional[dict[str, dict[str, int]]] = None,
    ensemble: Optional[EnsembleSpread] = None,
) -> str:
    """
    Render the markdown reportcard for one run.

    `norm_stats` feeds the per-column normalization labels in the Data
    section. `test_dfs` feeds the bounded-channel coverage check, against
    `head_stack`'s bounds; both are in physical units. Multi-file splits are
    concatenated for the coverage check only.

    `ensemble` is the optional cfg.ensemble_seeds > 1 spread (see
    train_and_evaluate); None renders no extra section.
    """
    arch = describe_dynamics(dyn_sys, cfg)
    test_df_for_coverage = None if test_dfs is None else pool_dfs(test_dfs)
    return _render_reportcard(
        cfg=cfg,
        arch=arch,
        test_metrics=test_results.metrics,
        stability=test_results.stability,
        physics=test_results.physics,
        physics_steps=test_results.physics_steps,
        whiteness=test_results.whiteness, unavailable=test_results.unavailable,
        persistence=test_results.persistence,
        ensemble=ensemble,
        nm_mapping=nm_mapping,
        head_stack=head_stack,
        norm_stats=norm_stats,
        test_df=test_df_for_coverage,
        run_name=run_name,
        best_dev_loss=best_dev_loss,
        train_time_s=train_time_s,
        test_time_s=test_results.test_time_s,
        split_sizes=split_sizes,
    )


def write_reportcard(
    markdown: str,
    out_dir: Path,
    logger=None,
) -> Path:
    """Write the sysid reportcard to <out_dir>/reportcard.md and to MLflow."""
    return _write_reportcard(markdown, out_dir, "reportcard.md", logger=logger)


# ── MLflow metric logging ───────────────────────────────────────


def log_test_results(
    logger,
    test_results: TestResults,
    nm_mapping: dict[str, list[str]],
) -> None:
    """Flatten per-channel metrics into MLflow-safe metric keys, and log each
    instrument's full output under `results/`."""
    if logger is None:
        return

    persistence_rmse = {m.name: m.rmse for m in test_results.persistence}
    flat = {"test_rmse": test_results.normalized_rmse,
            "test_normalized_rmse": test_results.normalized_rmse}
    rows = MetricLog()
    for m in test_results.metrics:
        baseline = persistence_rmse[m.name]
        rows.add("test_", m.name, "Y", "_rmse", m.rmse, "physical")
        rows.add("persistence_", m.name, "Y", "_rmse", baseline, "physical")
        score = skill(m.rmse, baseline)
        rows.add("test_", m.name, "Y", "_skill", None if math.isnan(score) else score, "1")
    for st in test_results.stability:
        rows.add("test_", st.name, "Y", "_error_trend_per_hour", st.error_trend_per_hour,
                 "physical/hour")
    for w in test_results.whiteness:
        rows.add("test_", w.name, "Y", "_white", float(w.white), "1")
    if test_results.physics is not None:
        # One gate number to sort a leaderboard by, plus per-(scenario, channel)
        # detail — so a channel someone does not care about can be excluded from
        # a comparison rather than quietly moving the aggregate.
        flat["physics_checks_passed"] = float(
            sum(r.passed for r in test_results.physics)
        )
        flat["physics_checks_total"] = float(len(test_results.physics))
        for r in test_results.physics:
            rows.add("physics_", r.channel, "physics", "", r.value, "scenario", scenario=r.name)
            rows.add("physics_", r.channel, "physics", "_passed", float(r.passed), "1",
                     scenario=r.name)

    mapping = {}
    logger.log_metrics(rows.allocate(flat, mapping))
    logger.log_dict(mapping, name=f"{RESULTS_DIR}/metric_keys.json")
    results = {
        "unavailable.json": {"diagnostics": test_results.unavailable},
        "test_metrics.json": metrics_to_dict(test_results.metrics),
        "persistence_metrics.json": metrics_to_dict(test_results.persistence),
        "rollout_stability.json": stability_to_dict(test_results.stability),
        "whiteness.json": whiteness_to_dict(test_results.whiteness),
    }
    if test_results.physics is not None:
        results["physics_checks.json"] = checks_to_dict(test_results.physics)
    if test_results.readouts:
        results["readout_channels.json"] = readouts_to_dict(test_results.readouts)
    for name, data in results.items():
        logger.log_dict(data, name=f"{RESULTS_DIR}/{name}")


@beartype
def run_summary_metrics(test_results: TestResults) -> dict[str, float]:
    """The headline numbers a submission audit checks, for run_summary.json.

    `worst_channel_skill` is the lowest per-channel skill against
    persistence, so it is the weakest channel rather than an average that
    can hide one.
    """
    persistence_rmse = {m.name: m.rmse for m in test_results.persistence}
    skills = [skill(m.rmse, persistence_rmse[m.name]) for m in test_results.metrics]
    valid = [x for x in skills if not math.isnan(x)]
    return {
        "test_rmse": test_results.normalized_rmse,
        "test_normalized_rmse": test_results.normalized_rmse,
        **({"worst_channel_skill": min(valid)} if valid else {}),
    }


# ── Seed ensemble ─────────────────────────────────────────────────
#
# `cfg.ensemble_seeds > 1` reruns train + evaluate at cfg.seed + 1 ..
# cfg.seed + ensemble_seeds - 1 (the primary, seed + 0, is trained by
# train_and_evaluate itself) and reduces the per-seed results to an
# EnsembleSpread. No block, family, or hook ever sees a seed — this loop
# is the only place one is threaded: member i reseeds the global RNG and
# trains on a config copy at seed + i, which seeds its batch sampler.


def _tau_slow_by_channel(arch: dict) -> dict[str, float]:
    """Flatten describe_dynamics's nested block info to {zone: slowest time
    constant}.

    Only rc_network blocks carry time constants, so every other family is simply
    absent from the result.
    """
    return {info["zone"]: max(info["network_time_constants_h"])
            for info in arch["blocks"].values() if "network_time_constants_h" in info}


def _build_ensemble_spread(
    n_seeds: int,
    per_seed_metrics: list[list[ChannelMetrics]],
    per_seed_physics: list[Optional[list[ScenarioResult]]],
    per_seed_tau_slow: list[dict[str, float]],
) -> EnsembleSpread:
    """Group each metric's per-seed values under its channel/key and reduce
    with `spread_stats`. Every list argument has one entry per seed, in the
    same order (primary first)."""
    rmse: dict[str, list[float]] = {}
    for metrics in per_seed_metrics:
        for m in metrics:
            rmse.setdefault(m.name, []).append(m.rmse)

    physics: dict[str, list[float]] = {}
    physics_passed: dict[str, int] = {}
    for results in per_seed_physics:
        for r in (results or []):
            physics.setdefault(r.key, []).append(r.value)
            physics_passed[r.key] = physics_passed.get(r.key, 0) + int(r.passed)

    tau_slow: dict[str, list[float]] = {}
    for taus in per_seed_tau_slow:
        for channel, value in taus.items():
            tau_slow.setdefault(channel, []).append(value)

    return EnsembleSpread(
        n_seeds=n_seeds,
        rmse={k: spread_stats(v) for k, v in rmse.items()},
        physics={k: spread_stats(v) for k, v in physics.items()},
        tau_slow={k: spread_stats(v) for k, v in tau_slow.items()},
        physics_passed=physics_passed,
    )


def _run_ensemble_members(
    cfg: ModelingConfig,
    *,
    train_dfs: list[DataFrame],
    dev_dfs: list[DataFrame],
    test_dfs: list[DataFrame],
    nm_mapping: dict[str, list[str]],
    norm_stats: dict,
    grad_masks: dict,
    synth_cfg: Optional[SynthSpec],
    freq_s: float,
    head_stack: Optional[HeadStack],
    block_spec: Optional[dict[str, dict]],
    plot_run_dir: Path,
    primary_dyn_sys,
    primary_test_results: TestResults,
) -> EnsembleSpread:
    """Train `cfg.ensemble_seeds - 1` more models (seeds cfg.seed + 1 ..
    cfg.seed + ensemble_seeds - 1), score each through the same evaluation
    path as the primary, and return the spread across the whole ensemble
    (primary included).

    Quiet and unplotted: only the primary model's weights, plots, and MLflow
    artifacts are kept (see ModelingConfig.ensemble_seeds) — these extra
    members exist purely to widen the spread this function returns.
    """
    quiet_cfg = replace(cfg, plot=False, progress="silent")

    per_seed_metrics = [primary_test_results.metrics]
    per_seed_physics = [primary_test_results.physics]
    per_seed_tau_slow = [_tau_slow_by_channel(describe_dynamics(primary_dyn_sys, cfg))]

    for i in range(1, cfg.ensemble_seeds):
        if cfg.progress != "silent":
            print(f"Training ensemble member {i + 1}/{cfg.ensemble_seeds} "
                  f"(seed={cfg.seed + i})...")
        # The member's own seed reaches its batch sampler too, not just the global RNG.
        set_seeds(cfg.seed + i)
        dyn_sys, _ = fit_dynamics(
            replace(quiet_cfg, seed=cfg.seed + i),
            train_dfs=train_dfs, dev_dfs=dev_dfs,
            nm_mapping=nm_mapping, grad_masks=grad_masks, norm_stats=norm_stats,
            head_stack=head_stack, block_spec=block_spec, logger=None,
        )
        test_results = evaluate_and_plot(
            cfg=quiet_cfg, dyn_sys=dyn_sys, test_dfs=test_dfs,
            nm_mapping=nm_mapping, norm_stats=norm_stats,
            synth_cfg=synth_cfg, freq_s=freq_s,
            plot_run_dir=plot_run_dir, logger=None, grad_masks=grad_masks,
        )
        per_seed_metrics.append(test_results.metrics)
        per_seed_physics.append(test_results.physics)
        per_seed_tau_slow.append(_tau_slow_by_channel(describe_dynamics(dyn_sys, cfg)))

    return _build_ensemble_spread(
        cfg.ensemble_seeds, per_seed_metrics, per_seed_physics, per_seed_tau_slow,
    )


# ── Single full training run ──────────────────────────────────────


@beartype
def train_and_evaluate(
    cfg: ModelingConfig,
    *,
    train_dfs: list[DataFrame],
    dev_dfs: list[DataFrame],
    test_dfs: list[DataFrame],
    nm_mapping: dict[str, list[str]],
    norm_stats: dict,
    grad_masks: dict,
    synth_cfg: Optional[SynthSpec],
    freq_s: float,
    logger,
    head_stack: Optional[HeadStack] = None,
    block_spec: Optional[dict[str, dict]] = None,
) -> TrainedModel:
    """
    Train one model, evaluate it, plot, and write the reportcard.

    When `cfg.ensemble_seeds > 1`, this also trains that many more models at
    cfg.seed + 1 .. cfg.seed + ensemble_seeds - 1 (see `_run_ensemble_members`)
    and reports the spread across all of them. The primary run (this one, at
    cfg.seed + 0) stays the one whose weights are logged, whose plots are
    written, and whose reportcard is rendered — the ensemble adds error bars
    around that one artifact, it does not change what artifact you get.

    Returns the run as a `TrainedModel`, its id read off `logger`.
    """
    train_t0 = tic()
    # Reseed here rather than trust the caller to have left the RNG at
    # cfg.seed: the ensemble loop below reseeds at cfg.seed + i for i > 0,
    # and the primary (i = 0) needs the same explicit contract rather than
    # an implicit "whatever the caller last seeded". A random seed (-1) is
    # resolved once, here, so every member derives from the same base.
    cfg = replace(cfg, seed=set_seeds(cfg.seed))
    logger.log_dict({"base_seed": cfg.seed,
                     "member_seeds": [cfg.seed + i for i in range(cfg.ensemble_seeds)]},
                    name="seeds.json")
    dyn_sys, best_dev_loss = fit_dynamics(
        cfg,
        train_dfs=train_dfs, dev_dfs=dev_dfs,
        nm_mapping=nm_mapping, grad_masks=grad_masks, norm_stats=norm_stats,
        head_stack=head_stack, block_spec=block_spec, logger=logger,
    )
    # At lr: 0 nothing trained, so neither number exists.
    train_time_s = None if best_dev_loss is None else tic() - train_t0

    metrics_to_log = {} if best_dev_loss is None else {
        "best_dev_loss": best_dev_loss,
        "train_time": train_time_s,
    }
    logger.log_metrics(metrics_to_log)
    logger.log_dict(norm_stats, name="norm_stats.json")
    logger.log_dict(nm_mapping, name="nm_mapping.json")
    # Persist the block split so `nt model load` rebuilds the same topology
    # even if the hooks file has moved on.
    if block_spec:
        logger.log_dict(block_spec, name="block_spec.json")
    if grad_masks:
        logger.log_dict(grad_masks, name="grad_mask.json")
    # Persist head config so load_model can rebuild the exact head topology
    # used at training time, independent of nt_model.py drift.
    if head_stack is not None:
        logger.log_dict(head_stack.to_config(), name="head_config.json")

    plot_run_dir = Path(cfg.savedir) / "plots"
    test_results = evaluate_and_plot(
        cfg=cfg, dyn_sys=dyn_sys,
        test_dfs=test_dfs,
        nm_mapping=nm_mapping, norm_stats=norm_stats,
        synth_cfg=synth_cfg, freq_s=freq_s,
        plot_run_dir=plot_run_dir, logger=logger,
        grad_masks=grad_masks,
    )
    calibrate_trends(cfg, dyn_sys, dev_dfs, nm_mapping, freq_s, test_results.stability)
    log_test_results(logger, test_results, nm_mapping)

    ensemble = None
    if cfg.ensemble_seeds > 1:
        ensemble = _run_ensemble_members(
            cfg,
            train_dfs=train_dfs, dev_dfs=dev_dfs, test_dfs=test_dfs,
            nm_mapping=nm_mapping, norm_stats=norm_stats, grad_masks=grad_masks,
            synth_cfg=synth_cfg, freq_s=freq_s, head_stack=head_stack,
            block_spec=block_spec, plot_run_dir=plot_run_dir,
            primary_dyn_sys=dyn_sys, primary_test_results=test_results,
        )

    logger.log_dict(describe_dynamics(dyn_sys, cfg), name=f"{RESULTS_DIR}/architecture.json")

    md = render_reportcard(
        cfg=cfg, dyn_sys=dyn_sys, test_results=test_results,
        norm_stats=norm_stats, nm_mapping=nm_mapping,
        head_stack=head_stack,
        test_dfs=test_dfs,
        run_name=cfg.run,
        best_dev_loss=best_dev_loss,
        train_time_s=train_time_s,
        split_sizes={
            name: {"rows": sum(len(d) for d in dfs), "files": len(dfs)}
            for name, dfs in (("train", train_dfs), ("dev", dev_dfs), ("test", test_dfs))
        },
        ensemble=ensemble,
    )
    write_reportcard(md, Path(cfg.savedir), logger=logger)

    return TrainedModel(
        run_id=logger.run.info.run_id,
        dyn_sys=dyn_sys,
        best_dev_loss=best_dev_loss,
        train_time_s=train_time_s,
        test_results=test_results,
        ensemble=ensemble,
    )
