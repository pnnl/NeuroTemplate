"""Planning through the surrogate: the best open-loop plan, no worse than the
policy it starts from, and MPC, which re-plans at every step. Both inside the
bounds a policy is held to."""

import math

import pytest
import torch

from neurotemplate.control.closed_loop import build_closed_loop, build_control_loss
from neurotemplate.control.controller import build_controller
from neurotemplate.control.losses import resolve_objective
from neurotemplate.control.pipeline import evaluate_closed_loop, evaluation_windows
from neurotemplate.control.plan import plan_on_surrogate
from neurotemplate.control.policy import build_policy
from neurotemplate.control.windows import horizons, scored_steps
from control_fixtures import HIGH, LOW, SETPT, full_setup, make_nm_mapping, make_tracking_plant
from model_fixtures import steps


def test_the_plan_improves_on_the_policy_inside_its_bounds():
    torch.manual_seed(0)   # the fixture surrogate's weights
    s = full_setup(control_bounds={SETPT: [LOW, [HIGH, -0.5]]}, solver={"max_iters": 100},
                   test_horizon=steps(26), test_stride=steps(30))
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    policy = build_policy(cfg, sysid_cfg, nm, ns)
    cl = build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg)
    torch.manual_seed(0)

    _, out = evaluate_closed_loop(cfg, sysid_cfg, cl, [s["frame"]], nm, ns)
    plan = plan_on_surrogate(cfg, sysid_cfg, cl, policy, [s["frame"]], out, nm, ns)

    assert plan.plan.total < plan.policy.total
    assert 0 < plan.gap < 1
    assert plan.converged and plan.starts == 4
    # The plan's commands obey control_bounds at every step, as the policy's do.
    _, _, hmax = horizons(cfg, sysid_cfg)
    r = resolve_objective(cfg, nm).r_columns
    u = plan.out["U"][:, scored_steps("U", hmax), 0]
    low, high = (plan.out["R"][:, hmax - 1:hmax - 1 + u.shape[1], r.index(c)] for c in (LOW, HIGH))
    assert (u >= low - 1e-4).all() and (u <= high - 0.5 + 1e-4).all()


def test_mpc_beats_an_untrained_policy_inside_its_bounds_and_starts_each_rollout_cold():
    future = {c: 4 for c in (LOW, HIGH, *make_nm_mapping()["D"])}
    s = full_setup(control_bounds={SETPT: [LOW, [HIGH, -0.5]]}, future=future,
                   solver={"max_iters": 200})
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    _, plant = make_tracking_plant(sysid_cfg, nm)   # a zone that follows its setpoint
    data, _ = evaluation_windows(cfg, sysid_cfg, [s["frame"]], nm)
    loss = build_control_loss(cfg, sysid_cfg, nm)

    def objective(policy):
        cl = build_closed_loop(plant, policy, cfg, sysid_cfg)
        cl.nsteps = cfg.test_horizon_steps
        with torch.no_grad():
            out = cl(dict(data))
        return float(loss(out)["loss"]), out, cl

    torch.manual_seed(0)
    untrained, _, _ = objective(build_policy(cfg, sysid_cfg, nm, ns))
    cfg.policy, cfg.horizon = "mpc", steps(4)
    mpc = build_controller(cfg, sysid_cfg, nm, ns, plant)
    planned, out, cl = objective(mpc)
    assert planned < untrained
    # Every solve stopped on patience, before the cap.
    assert max(mpc.callable.solves) < cfg.solver["max_iters"]

    _, _, hmax = horizons(cfg, sysid_cfg)
    r = resolve_objective(cfg, nm).r_columns
    u = out["U"][:, scored_steps("U", hmax), 0]
    low, high = (out["R"][:, hmax - 1:hmax - 1 + u.shape[1], r.index(c)] for c in (LOW, HIGH))
    assert (u >= low - 1e-4).all() and (u <= high - 0.5 + 1e-4).all()

    # The last plan is rollout state: a second rollout on the same windows
    # starts cold and commands the same.
    with torch.no_grad():
        again = cl(dict(data))
    assert torch.allclose(again["U"], out["U"])


def test_mpc_refuses_a_band_that_crosses_its_bound_instead_of_commanding():
    future = {c: 4 for c in (LOW, HIGH, *make_nm_mapping()["D"])}
    s = full_setup(control_bounds={SETPT: [LOW, [HIGH, -3.0]]}, future=future,
                   policy="mpc", horizon=steps(4), solver={"max_iters": 5})
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    _, plant = make_tracking_plant(sysid_cfg, nm)
    data, _ = evaluation_windows(cfg, sysid_cfg, [s["frame"]], nm)
    cl = build_closed_loop(plant, build_controller(cfg, sysid_cfg, nm, ns, plant), cfg, sysid_cfg)
    with pytest.raises(ValueError, match="crosses at step 0"):
        cl(dict(data))


def test_an_mpc_window_with_no_finite_objective_issues_no_command():
    """One window's objective is NaN at every solve: its command is NaN, never its
    unscored start, and its batch-mates command what they would alone."""
    future = {c: 4 for c in (LOW, HIGH, *make_nm_mapping()["D"])}
    s = full_setup(future=future, policy="mpc", horizon=steps(4), solver={"max_iters": 20})
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    _, plant = make_tracking_plant(sysid_cfg, nm)
    data, _ = evaluation_windows(cfg, sysid_cfg, [s["frame"]], nm)
    data = {key: x[:2] for key, x in data.items()}
    _, _, hmax = horizons(cfg, sysid_cfg)

    def first_commands(poison):
        mpc = build_controller(cfg, sysid_cfg, nm, ns, plant)
        if poison:
            objective = mpc.callable.objective
            mpc.callable.objective = lambda out: torch.where(
                torch.arange(len(out["yn"])) == 1, torch.nan, objective(out))
        cl = build_closed_loop(plant, mpc, cfg, sysid_cfg)
        cl.nsteps = 1
        with torch.no_grad():
            return cl(dict(data))["U"][:, hmax - 1], mpc.callable

    clean, _ = first_commands(False)
    poisoned, mpc = first_commands(True)
    assert torch.isnan(poisoned[1]).all() and mpc.failed == 1
    assert torch.equal(poisoned[0], clean[0])


@pytest.mark.parametrize("failure", ["plan", "controller", "both"])
def test_the_gap_scores_both_rows_on_the_windows_the_plan_kept(monkeypatch, failure):
    """A window no start scores finitely is left out of the controller's row too, and
    the card says how many windows each row covers and how the winners stopped."""
    import neurotemplate.control.plan as plan_module
    from neurotemplate.control.pipeline import score_rollout
    from neurotemplate.metrics.control_card import render_gap_report

    torch.manual_seed(0)
    s = full_setup(control_bounds={SETPT: [LOW, [HIGH, -0.5]]},
                   solver={"max_iters": 10, "patience": 2},
                   test_horizon=steps(26), test_stride=steps(30))
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    cl = build_closed_loop(s["dyn_node"], build_policy(cfg, sysid_cfg, nm, ns), cfg, sysid_cfg)
    _, out = evaluate_closed_loop(cfg, sysid_cfg, cl, [s["frame"]], nm, ns)
    windows = len(out["yn"])
    assert windows == 2

    real = plan_module.build_window_objective

    def poisoned(*args):
        objective = real(*args)

        def value(o):
            role = "controller" if o is out else "plan"
            if failure not in (role, "both"):
                return objective(o)
            return torch.where(torch.arange(len(o["yn"])) % windows == 0,
                               torch.nan, objective(o))
        return value

    monkeypatch.setattr(plan_module, "build_window_objective", poisoned)
    plan = plan_on_surrogate(cfg, sysid_cfg, cl, cl.nodes[0], [s["frame"]], out, nm, ns)

    assert plan.windows == 2
    assert plan.controller_failed == int(failure != "plan")
    assert plan.failed == int(failure != "controller")
    assert plan.failed_starts == plan.failed * plan.starts
    kept = {k: v[1:] for k, v in out.items() if torch.is_tensor(v)}
    alone = score_rollout(cfg, sysid_cfg, kept, nm, ns, eval_time_s=0.0)
    assert plan.policy_results.comfort_mean_exceedance == alone.comfort_mean_exceedance
    card = render_gap_report(plan, "run")
    assert "same 1 of 2 windows" in card
    assert ("left out of both rows" in card) == bool(plan.failed)
    assert ("stopped on patience" in card) == (plan.capped == 0)
    assert "(10) before patience" in card or plan.capped == 0


@pytest.mark.parametrize("fail_all", [False, True])
def test_random_starts_cannot_rescue_a_failed_controller(fail_all):
    from neurotemplate.metrics.control_card import render_gap_report

    future = {c: 4 for c in (LOW, HIGH, *make_nm_mapping()["D"])}
    s = full_setup(future=future, policy="mpc", horizon=steps(4),
                   solver={"max_iters": 5, "patience": 2},
                   test_horizon=steps(26), test_stride=steps(30))
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    _, plant = make_tracking_plant(sysid_cfg, nm)
    mpc = build_controller(cfg, sysid_cfg, nm, ns, plant)
    objective = mpc.callable.objective
    failed = torch.tensor([True, fail_all])
    mpc.callable.objective = lambda o: torch.where(failed, torch.nan, objective(o))
    cl = build_closed_loop(plant, mpc, cfg, sysid_cfg)
    results, out = evaluate_closed_loop(cfg, sysid_cfg, cl, [s["frame"]], nm, ns)
    assert mpc.callable.failed == int(failed.sum()) * cfg.test_horizon_steps
    assert mpc.callable.diverged == 0
    assert math.isnan(results.comfort_violation_rate)
    assert all(math.isnan(m.violation_rate) for m in results.comfort)

    args = cfg, sysid_cfg, cl, mpc, [s["frame"]], out, nm, ns
    if fail_all:
        with pytest.raises(RuntimeError, match="2 controller failures, 0 plan failures"):
            plan_on_surrogate(*args)
        return

    plan = plan_on_surrogate(*args)
    assert (plan.controller_failed, plan.failed) == (1, 0)
    assert math.isfinite(plan.policy.total)
    card = render_gap_report(plan, "run")
    assert "same 1 of 2 windows" in card and "excluded from both rows" in card
    assert "nan%" not in card
