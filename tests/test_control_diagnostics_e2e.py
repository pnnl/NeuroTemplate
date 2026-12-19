"""Check that closed-loop scores include band jumps and tariff-weighted energy."""

from neurotemplate.control.closed_loop import build_closed_loop
from neurotemplate.control.pipeline import evaluate_closed_loop
from neurotemplate.control.policy import build_policy
from control_fixtures import (
    BAND_GAINS, BAND_LOSSES, POWER_LOSSES, TARIFF, TARIFF_SCALE, full_setup,
)


def test_closed_loop_scores_band_jumps_and_tariff():
    s = full_setup(losses={**BAND_LOSSES, "cost": POWER_LOSSES["cost"]},
                   gains={**BAND_GAINS, "cost": 1.0},
                   reference_scale={TARIFF: TARIFF_SCALE})
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    policy = build_policy(cfg, sysid_cfg, nm, ns)
    cl = build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg)
    results, _ = evaluate_closed_loop(cfg, sysid_cfg, cl, [s["frame"]], nm, ns)
    assert set(results.energy.weighted_energy) == {TARIFF}
    assert results.response
    for r in results.response:
        assert r.n_jumps > 0
        assert 0.0 <= r.frac_actuated <= 1.0
        assert r.mean_span >= 1
