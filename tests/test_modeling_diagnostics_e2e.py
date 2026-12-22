"""Check the diagnostic channels and verify evaluation leaves model weights untouched."""

import torch

from neurotemplate.modeling.pipeline import evaluate_and_plot
from control_fixtures import (
    make_frozen_dynamics, make_nm_mapping, make_norm_stats, make_raw_df,
    make_sysid_cfg,
)
import nt_model as hooks


def test_the_checks_do_not_disturb_the_surrogate(tmp_path):
    nm = make_nm_mapping()
    raw = make_raw_df(n_rows=120)
    norm_stats = make_norm_stats(raw)
    cfg = make_sysid_cfg()
    cfg.test_horizon, cfg.test_stride = "100m", "2h"
    cfg.synth_n_scenarios, cfg.synth_hours = 4, 0.5
    cfg.plot, cfg.progress = False, "silent"
    dyn_sys, _ = make_frozen_dynamics(cfg, nm, norm_stats)
    before = [p.clone() for p in dyn_sys.parameters()]

    results = evaluate_and_plot(
        cfg=cfg, dyn_sys=dyn_sys, test_dfs=[raw],
        nm_mapping=nm, norm_stats=norm_stats,
        synth_cfg=hooks.synth_cfg(nm, norm_stats),
        freq_s=300.0, plot_run_dir=tmp_path,
    )

    assert {r.channel for r in results.physics} == {nm["Y"][0]}
    assert results.readouts and all(r.name != nm["Y"][0] for r in results.readouts)
    for p, p0 in zip(dyn_sys.parameters(), before):
        assert torch.equal(p, p0)
        assert p.grad is None


def test_one_target_retains_accuracy_and_explains_missing_shape():
    from neurotemplate.modeling.pipeline import render_reportcard
    nm, cfg = make_nm_mapping(), make_sysid_cfg()
    raw = make_raw_df(n_rows=120)
    stats = make_norm_stats(raw)
    cfg.test_horizon = cfg.test_stride = "5m"
    cfg.plot = False
    system, _ = make_frozen_dynamics(cfg, nm, stats)
    frames = [raw.iloc[:cfg.history_steps + 1]]
    result = evaluate_and_plot(cfg=cfg, dyn_sys=system, test_dfs=frames,
                               nm_mapping=nm, norm_stats=stats, synth_cfg=None,
                               freq_s=300., plot_run_dir=None)
    assert result.metrics[0].n_samples == 1
    card = render_reportcard(cfg=cfg, dyn_sys=system, test_results=result,
                             nm_mapping=nm, norm_stats=stats, test_dfs=frames)
    assert "Rollout shape unavailable" in card and "n=1" in card


def test_residual_ids_follow_paths_when_files_move():
    from neurotemplate.modeling.pipeline import one_step_residuals
    nm, cfg = make_nm_mapping(), make_sysid_cfg()
    frames = [make_raw_df(seed=seed) for seed in (1, 2)]
    for frame, path in zip(frames, ["a.csv", "b.csv"]):
        frame.attrs["path"] = path
    system, _ = make_frozen_dynamics(cfg, nm, make_norm_stats(frames[0]))
    first = one_step_residuals(cfg, system, frames, nm)
    second = one_step_residuals(cfg, system, frames[::-1], nm)
    assert first.keys() == second.keys() == {"a.csv", "b.csv"}
    for key in first:
        assert (first[key] == second[key]).all()
