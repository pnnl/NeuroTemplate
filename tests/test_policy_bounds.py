"""control_bounds: the one way to bound a command, a fixed range or one read per step."""
import pandas as pd
import pytest
import torch

from neurotemplate.control.closed_loop import build_closed_loop
from neurotemplate.control.losses import resolve_objective
from neurotemplate.control.pipeline import score_rollout
from neurotemplate.control.policy import (
    InfeasibleBounds, _per_step_bounds, build_policy, check_schedules, control_box,
)
from neurotemplate.metrics.control import SATURATION_TOL, actuation_metrics
from neurotemplate.control.windows import build_window_dict, horizons
from control_fixtures import SETPT, full_setup

LOW, HIGH = "Comfort Low [°C]", "Comfort High [°C]"


def _rollout(**overrides):
    s = full_setup(**overrides)
    cfg, sysid_cfg = s["cfg"], s["sysid_cfg"]
    policy = build_policy(cfg, sysid_cfg, s["nm"], s["norm_stats"])
    net = policy.callable
    while not hasattr(net, "linear"):
        net = net.base
    with torch.no_grad():
        net.linear[-1].bias.normal_(0, 5)          # push the commands around the box
    windows = build_window_dict(s["frame"], cfg, sysid_cfg, s["nm"],
                                P=cfg.horizon_steps, stride=cfg.history_steps)
    out = build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg)(windows)
    return s, out


def test_a_bounded_setpoint_stays_inside_the_band_at_every_step():
    s, out = _rollout(control_bounds={SETPT: [LOW, HIGH]})
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    nm = s["nm"]
    u = out["U"][:, hmax - 1:, nm["U"].index(SETPT)]
    r_columns = resolve_objective(s["cfg"], nm).r_columns
    # The command at U[i] was chosen from the signals at step i, the band's
    # included (see windows.scored_steps), so both are read from hmax - 1.
    low = out["R"][:, hmax - 1:, r_columns.index(LOW)]
    high = out["R"][:, hmax - 1:, r_columns.index(HIGH)]
    steps = min(u.shape[1], low.shape[1])
    assert (u[:, :steps] >= low[:, :steps] - 1e-4).all()
    assert (u[:, :steps] <= high[:, :steps] + 1e-4).all()


def test_a_bound_reads_a_column_the_policy_is_handed():
    s = full_setup(control_bounds={SETPT: ["Elsewhere [°C]", HIGH]},
                   reference_scale={"Elsewhere [°C]": 1.0},
                   policy_window={"Zone Air Temperature [°C]": {"past": "5m"},
                                  HIGH: {"past": 0, "future": 0}})
    with pytest.raises(ValueError, match="list them in policy_window"):
        build_policy(s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"])


def test_a_column_not_listed_takes_its_recorded_range_and_a_number_replaces_it():
    s = full_setup()
    umin, umax = control_box(s["cfg"], s["nm"], s["norm_stats"], "cpu")
    stats = s["norm_stats"][SETPT]
    assert umin.item() == pytest.approx(stats["min"]) and umax.item() == pytest.approx(stats["max"])
    s = full_setup(control_bounds={SETPT: [22.0, 26.0]})
    umin, umax = control_box(s["cfg"], s["nm"], s["norm_stats"], "cpu")
    assert (umin.item(), umax.item()) == (22.0, 26.0)


def test_a_fixed_range_holds_the_commands_and_needs_no_per_step_map():
    s, out = _rollout(control_bounds={SETPT: [24.0, 25.0]})
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    u = out["U"][:, hmax - 1:, 0]
    assert (u >= 24.0 - 1e-4).all() and (u <= 25.0 + 1e-4).all()


def test_a_bound_may_sit_a_margin_inside_a_band_edge():
    """[column, offset]: the command stays at least the margin under the band's
    ceiling, so equipment that starts past its setpoint does not overshoot."""
    s, out = _rollout(control_bounds={SETPT: [LOW, [HIGH, -0.5]]})
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    nm = s["nm"]
    u = out["U"][:, hmax - 1:, nm["U"].index(SETPT)]
    r_columns = resolve_objective(s["cfg"], nm).r_columns
    high = out["R"][:, hmax - 1:, r_columns.index(HIGH)]
    steps = min(u.shape[1], high.shape[1])
    assert (u[:, :steps] <= high[:, :steps] - 0.5 + 1e-4).all()


def _ordered(bounds, u):
    """`_per_step_bounds` over two commands in °C on a stub
    policy that emits `u`; returns the bounded commands."""
    heat, cool = "Heat [°C]", "Cool [°C]"
    nm = {"U": [heat, cool], "D": []}
    base = lambda *args: u                      # noqa: E731
    net = _per_step_bounds(base, bounds, nm, ["yn"], {}, [],
                           torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0]))
    return net(torch.zeros(1)), heat, cool


def test_a_command_bounded_by_another_stays_ordered_whatever_the_declaration_order():
    """Cooling at least 1 °C above heating at every step, with the two declared
    either way round: the bounds are mapped in the order they read each other."""
    u = torch.rand(256, 2)
    for bounds in ({"Heat [°C]": [15.0, 22.0], "Cool [°C]": [["Heat [°C]", 1.0], 30.0]},
                   {"Cool [°C]": [["Heat [°C]", 1.0], 30.0], "Heat [°C]": [15.0, 22.0]}):
        out, _, _ = _ordered(bounds, u)
        assert (out[:, 1] >= out[:, 0] + 1.0 - 1e-5).all()
        assert (out[:, 0] >= 15.0 - 1e-5).all() and (out[:, 0] <= 22.0 + 1e-5).all()


def test_bounds_that_read_each_other_in_a_cycle_are_refused():
    with pytest.raises(ValueError, match="cycle"):
        _ordered({"Heat [°C]": [15.0, "Cool [°C]"], "Cool [°C]": ["Heat [°C]", 30.0]},
                 torch.rand(4, 2))


# ── Crossed and equal limits (ticket 06) ─────────────────────────

def _referenced(bounds, low, high, u):
    """`_per_step_bounds` over one command in [0, 1] reading the band `low`/`high` from
    the R window; returns (net, the R window)."""
    nm = {"U": [SETPT], "D": []}
    net = _per_step_bounds(lambda *args: u, bounds, nm, ["R"], {"R": {"past": 0}},
                           [LOW, HIGH], torch.tensor([0.0]), torch.tensor([1.0]))
    r = torch.stack([torch.as_tensor(low).expand(len(u)),
                     torch.as_tensor(high).expand(len(u))], dim=-1).float()
    return net, r


@pytest.mark.parametrize("bounds", [
    {SETPT: [LOW, 25.0]},               # the floor moves above a fixed ceiling
    {SETPT: [26.0, HIGH]},              # the ceiling moves below a fixed floor
    {SETPT: [[LOW, 1.0], HIGH]},        # an offset pushes the floor past the ceiling
], ids=["moving low", "moving high", "offset"])
def test_a_crossing_raises_instead_of_issuing_either_side(bounds):
    net, r = _referenced(bounds, 25.0, 25.0, torch.rand(4, 1))
    r[:, 0] = 26.0 if bounds[SETPT][0] == LOW else 25.0
    with pytest.raises(InfeasibleBounds, match=r"window\(s\) \[0, 1, 2, 3\]: low 26 > high 25"):
        net(r)


@pytest.mark.parametrize("bounds", [
    {"Heat [°C]": [15.0, 24.0], "Cool [°C]": [["Heat [°C]", 2.0], 25.0]},
    {"Cool [°C]": [["Heat [°C]", 2.0], 25.0], "Heat [°C]": [15.0, 24.0]},
], ids=["heat first", "cool first"])
def test_a_chained_command_that_crosses_raises_whatever_the_declaration_order(bounds):
    """Cooling at least 2 °C above heating under a 25 °C ceiling: heating at 24
    asks for cooling at 26, which used to be issued."""
    u = torch.tensor([[0.0, 0.5], [1.0, 0.5]])          # heating at 15, then at 24
    with pytest.raises(InfeasibleBounds, match=r"Cool.*window\(s\) \[1\]: low 26 > high 25"):
        _ordered(bounds, u)


def test_equal_sides_force_the_command_and_invert_finitely():
    u = torch.rand(8, 1)
    net, r = _referenced({SETPT: [LOW, HIGH]}, 24.0, 24.0, u)
    out = net(r)
    assert torch.equal(out, torch.full_like(out, 24.0))
    base = net.base_of(out, r)
    assert torch.isfinite(base).all()
    assert torch.equal(net(r), out)     # any base command gives the one command left


def test_a_feasible_command_survives_the_inverse_then_the_map():
    u = torch.linspace(0, 1, 11)[:, None]
    net, r = _referenced({SETPT: [LOW, HIGH]}, 21.0, 23.0, u)
    commands = net(r)
    assert torch.allclose(net.base_of(commands, r), u, atol=1e-6)
    net2, _ = _referenced({SETPT: [LOW, HIGH]}, 21.0, 23.0, net.base_of(commands, r))
    assert torch.allclose(net2(r), commands, atol=1e-5)


def test_a_rollout_whose_band_crosses_its_bound_fails_visibly():
    """A ceiling 3 °C under the band's top crosses its floor on every band narrower than
    3 °C: the closed loop, as trained and evaluated, stops there."""
    with pytest.raises(InfeasibleBounds, match="crosses at step 0"):
        _rollout(control_bounds={SETPT: [LOW, [HIGH, -3.0]]})


def _frame(low, high):
    return pd.DataFrame({LOW: low, HIGH: high},
                        index=pd.date_range("2024-08-02 06:35", periods=len(low), freq="5min"))


def test_a_schedule_that_crosses_is_refused_before_training():
    s = full_setup()
    cfg, nm, ns = s["cfg"], s["nm"], s["norm_stats"]
    cfg.control_bounds = {SETPT: [LOW, HIGH]}
    check_schedules(cfg, nm, ns, {"train": [_frame([22.0, 23.0], [24.0, 24.0])]})
    with pytest.raises(InfeasibleBounds, match=r"dev file 0 at 2024-08-02 06:40.*low 26 > high 25"):
        check_schedules(cfg, nm, ns, {"dev": [_frame([22.0, 26.0], [24.0, 25.0])]})


def test_a_chain_is_refused_before_training_only_when_it_must_cross():
    s = full_setup()
    nm = {**s["nm"], "U": ["Heat [°C]", "Cool [°C]"]}
    stats = {**s["norm_stats"], "Heat [°C]": {"min": 15.0, "max": 30.0},
             "Cool [°C]": {"min": 15.0, "max": 30.0}}
    cfg = s["cfg"]
    frame = _frame([22.0], [24.0])
    # Heating up to 24 may push cooling past 25; whether it does is the controller's,
    # so that is refused at run time, not here.
    cfg.control_bounds = {"Heat [°C]": [15.0, 24.0], "Cool [°C]": [["Heat [°C]", 2.0], 25.0]}
    check_schedules(cfg, nm, stats, {"train": [frame]})
    # Heating at least at the band's floor, 24, always asks cooling for 26.
    cfg.control_bounds = {"Heat [°C]": [[LOW, 2.0], 30.0], "Cool [°C]": [["Heat [°C]", 2.0], 25.0]}
    with pytest.raises(InfeasibleBounds, match="'Cool"):
        check_schedules(cfg, nm, stats, {"train": [frame]})


def test_saturation_counts_the_limits_in_force_not_the_training_range():
    u = torch.tensor([21.0, 22.0, 23.0]).reshape(1, 3, 1)
    low, high = torch.full_like(u, 21.0), torch.full_like(u, 23.0)
    box = torch.tensor([15.0]), torch.tensor([30.0])
    [a] = actuation_metrics(u, [SETPT], low, high, *box, *box)
    assert (a.frac_at_min, a.frac_at_max, a.frac_forced) == pytest.approx((1 / 3, 1 / 3, 0.0))
    [forced] = actuation_metrics(u, [SETPT], u.clone(), u.clone(), *box, *box)
    assert (forced.frac_forced, forced.frac_saturated) == (1.0, 0.0)
    [beyond] = actuation_metrics(u, [SETPT], low, high, *box,
                                 torch.tensor([15.0]), torch.tensor([22.0]))
    assert beyond.frac_beyond_data == pytest.approx(1 / 3)
    # A narrow band is not forced, and a hit is 1% of the width in force.
    narrow = torch.tensor([21.0, 21.1, 21.2]).reshape(1, 3, 1)
    [a] = actuation_metrics(narrow, [SETPT], torch.full_like(narrow, 21.0),
                            torch.full_like(narrow, 21.2), *box, *box)
    assert (a.frac_at_min, a.frac_at_max, a.frac_forced) == pytest.approx((1 / 3, 1 / 3, 0.0))
    # An excursion past the record is counted however small.
    [tiny] = actuation_metrics(u, [SETPT], low, high, *box,
                               torch.tensor([15.0]), torch.tensor([22.99]))
    assert tiny.frac_beyond_data == pytest.approx(1 / 3)


def test_distinct_float32_limits_still_allow_a_choice():
    u = torch.linspace(21.0, 21.0001, 3).reshape(1, 3, 1)
    box = torch.tensor([15.0]), torch.tensor([30.0])
    [a] = actuation_metrics(u, [SETPT], torch.full_like(u, 21.0),
                            torch.full_like(u, 21.0001), *box, *box)
    assert (a.frac_at_min, a.frac_at_max, a.frac_forced) == pytest.approx((1 / 3, 1 / 3, 0))


def test_a_traced_graph_returns_nan_for_a_crossed_command(monkeypatch):
    """A trace cannot raise, so an exported graph run without runtime.py issues NaN, not
    a command on either side."""
    import neurotemplate.control.policy as policy_module
    monkeypatch.setattr(policy_module, "_tracing", lambda: True)
    net, r = _referenced({SETPT: [LOW, 25.0]}, 26.0, 25.0, torch.full((2, 1), 0.3))
    r[1, 0] = 24.0
    out = net(r)
    assert torch.isnan(out[0]).all() and out[1].item() == pytest.approx(24.3)


def test_two_equal_numbers_fix_the_command():
    s, out = _rollout(control_bounds={SETPT: [24.0, 24.0]})
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    assert torch.allclose(out["U"][:, hmax - 1:, 0], torch.tensor(24.0))
    umin, umax = control_box(s["cfg"], s["nm"], s["norm_stats"], "cpu")
    assert (umin.item(), umax.item()) == (24.0, 24.0)
    with pytest.raises(ValueError, match="leaves no range"):
        s = full_setup(control_bounds={SETPT: [25.0, 24.0]})
        control_box(s["cfg"], s["nm"], s["norm_stats"], "cpu")


def test_the_reportcard_counts_saturation_against_the_band_read_per_step():
    s, out = _rollout(control_bounds={SETPT: [LOW, HIGH]})
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    _, _, hmax = horizons(cfg, sysid_cfg)
    j = resolve_objective(cfg, nm).r_columns.index(LOW)
    [a] = score_rollout(cfg, sysid_cfg, out, nm, ns, eval_time_s=0.0).actuation
    u = out["U"][:, hmax - 1:, 0]
    floor = out["R"][:, hmax - 1:hmax - 1 + u.shape[1], j]
    tol = SATURATION_TOL * (a.u_max - a.u_min)
    assert a.frac_at_min == pytest.approx(float((u <= floor + tol).float().mean()))
