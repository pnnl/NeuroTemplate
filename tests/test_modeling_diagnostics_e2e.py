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
