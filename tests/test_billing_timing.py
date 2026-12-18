"""Tickets 05, 07 and 12: when a price applies, the sign and unit of a bill, and the
first move's cost, checked against hand sums in training, the report and the
exported planner.

Each test hands a rolled-out dict it can price by hand to the training loss
(`build_control_loss`), the reportcard's energy (`score_rollout`) and the exported
runtime's objective (`_Planner._objective`, its rollout stubbed with the same
outputs). Rows: scored step k runs from row hmax - 1 + k to hmax + k.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from neurotemplate.common.fit import _loss_scale
from neurotemplate.control.closed_loop import build_control_loss
from neurotemplate.control.losses import resolve_objective
from neurotemplate.control.pipeline import score_rollout
from neurotemplate.control.windows import horizons
from neurotemplate.export.runtime import _Planner
from control_fixtures import (
    BAND_GAINS, BAND_LOSSES, DIST, DX_P, FAN_P, LOW, SETPT, TARIFF, ZONE, full_setup,
)

B = 1                                   # one window
PRICE_D = DIST[1]                       # a disturbance column used as a price

METERS = f'''
def power_channels(nm_mapping):
    return [{FAN_P!r}, {DX_P!r}]
'''
#: Power read off the outdoor temperature: a hook that needs D at the right row.
D_POWER = METERS + f'''
def power_metric(yn, U, D, nm_mapping):
    return yn[:, :, nm_mapping["Y"].index({FAN_P!r})] + D[:, :, 0]
'''


def _setup(tmp_path, hooks=METERS, losses=None, gains=None, **overrides):
    path = tmp_path / "hooks_under_test.py"
    path.write_text(hooks)
    losses = losses or {"cost": {"column": "power", "norm": 1, "weight": TARIFF}}
    return full_setup(losses={**BAND_LOSSES, **losses},
                      gains={**{k: 0.0 for k in BAND_GAINS}, **(gains or {"cost": 1.0})},
                      user_hooks_path=str(path),
                      **{"reference_scale": {TARIFF: 1.0} if TARIFF in str(losses) else {},
                         **overrides})


def _data(s, tariff=None, fan=None, dx=None, u=None, d_price=None, outdoor=None):
    """A rollout dict: every argument is a function of the row, or None for zeros."""
    cfg, nm = s["cfg"], s["nm"]
    _, _, hmax = horizons(cfg, s["sysid_cfg"])
    W = hmax + cfg.horizon_steps
    rows = torch.arange(W, dtype=torch.float32)

    def col(f):
        return torch.zeros(W) if f is None else torch.tensor([float(f(int(r))) for r in rows])
    yn = torch.zeros(B, W, len(nm["Y"]))
    yn[..., nm["Y"].index(ZONE)] = 24.5                       # inside the band
    yn[..., nm["Y"].index(FAN_P)] = col(fan)
    yn[..., nm["Y"].index(DX_P)] = col(dx)
    D = torch.zeros(B, W, len(nm["D"]))
    D[..., 0], D[..., nm["D"].index(PRICE_D)] = col(outdoor), col(d_price)
    r_columns = resolve_objective(cfg, nm).r_columns
    R = torch.zeros(B, W, len(r_columns))
    for name, value in (("Comfort Low [°C]", 24.0), ("Comfort High [°C]", 25.0)):
        R[..., r_columns.index(name)] = value
    if TARIFF in r_columns:
        R[..., r_columns.index(TARIFF)] = col(tariff)
    U = torch.zeros(B, W - 1, 1) + (0 if u is None else col(u)[:W - 1, None])
    t = (rows * 300.0)[None, :, None].expand(B, W, 1).clone()
    return {"yn": yn, "U": U, "D": D, "R": R, "t": t}, hmax


def _training(s, data, term="cost"):
    return float(build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])(data)[f"{term}_loss"])


def _report(s, data):
    return score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0).energy


def _runtime(s, data, hmax):
    """The exported planner's objective on `data`'s own commands and outputs."""
    from neurotemplate.export.policy import _mpc_block
    from neurotemplate.hooks import load_control_hooks
    cfg, nm = s["cfg"], s["nm"]
    P = cfg.horizon_steps
    objective = resolve_objective(cfg, nm)
    mpc = SimpleNamespace(horizon=P, lr=0.1, rtol=0.0, patience=1, max_iters=1, hmax=hmax,
                          umin=torch.tensor([0.0]), umax=torch.tensor([1.0]))
    planner = object.__new__(_Planner)
    planner.torch, planner.horizon, planner.hmax = torch, P, hmax
    block = _mpc_block(mpc, cfg, nm)
    planner.terms, planner.bounds = block["terms"], []
    planner.version, planner.kw_per_unit = block["objective_version"], block["kw_per_unit"]
    planner.umin, planner.umax = mpc.umin, mpc.umax
    hooks = load_control_hooks(cfg)
    if hasattr(hooks, "power_metric"):
        planner.power = lambda y, u, d: hooks.power_metric(y, u, d, nm)
    else:
        idx = [nm["Y"].index(c) for c in hooks.power_channels(nm)]
        planner.power = lambda y, u, d: sum(y[..., i] for i in idx)
    columns = {"y": nm["Y"], "u": nm["U"], "d": nm["D"], "r": objective.r_columns}
    planner.where = {c: (role, i) for role, cs in columns.items() for i, c in enumerate(cs)}
    planner._rollout = lambda u, y, applied, d: data["yn"][:, hmax:hmax + P]
    share = data["U"][:, hmax - 1:hmax - 1 + P]              # umin 0, umax 1
    return float(planner._objective(share, data["yn"][:, :hmax], data["U"][:, :hmax - 1],
                                    data["D"], data["R"])[0])


# ── 05: a price applies over the step that starts at its row ─────────────


@pytest.mark.parametrize("version", [2, 1])
def test_a_single_load_pays_its_own_steps_price_in_every_path(tmp_path, version):
    """A price changing every step and one load per scored step, including the first
    and last: version 2 charges row hmax-1+k, version 1 (legacy) row hmax+k."""
    s = _setup(tmp_path, objective_version=version)
    P = s["cfg"].horizon_steps
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    for k in range(P):
        data, _ = _data(s, tariff=lambda r: 0.1 * (r + 1),
                           fan=lambda r, k=k: 1000.0 if r == hmax + k else 0.0)
        price = 0.1 * (hmax + k - (version == 2) + 1)
        assert _training(s, data) == pytest.approx(1000.0 * price / P, rel=1e-5)
        assert _runtime(s, data, hmax) == pytest.approx(1000.0 * price / P, rel=1e-5)
        report = _report(s, data)
        assert report.weighted_energy[TARIFF] == pytest.approx(1000.0 * price / 12, rel=1e-5)


def test_the_table_boundaries_of_ticket_05(tmp_path):
    """Peak 0.48 from the row the peak starts: the load in the step before it is cheap,
    and the load in the last peak step is not."""
    s = _setup(tmp_path)
    P = s["cfg"].horizon_steps
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    start, end = hmax + 1, hmax + 4                      # peak rows [start, end)

    def tariff(r):
        return 0.48 if start <= r < end else 0.12
    for step_row, true_price in ((start - 1, 0.12), (start, 0.48), (end - 1, 0.48), (end, 0.12)):
        data, _ = _data(s, tariff=tariff, fan=lambda r: 1000.0 if r == step_row + 1 else 0.0)
        assert _training(s, data) == pytest.approx(1000.0 * true_price / P, rel=1e-5)


def test_a_disturbance_price_and_a_disturbance_power_hook_read_the_held_row(tmp_path):
    s = _setup(tmp_path, hooks=D_POWER,
               losses={"cost": {"column": "power", "norm": 1, "weight": PRICE_D}})
    P = s["cfg"].horizon_steps
    data, hmax = _data(s, d_price=lambda r: r + 1.0, outdoor=lambda r: 10.0 * r,
                       fan=lambda r: 100.0)
    steps = range(hmax - 1, hmax - 1 + P)                # held rows
    expected = sum((100.0 + 10.0 * r) * (r + 1.0) for r in steps) / P
    assert _training(s, data) == pytest.approx(expected, rel=1e-5)
    assert _runtime(s, data, hmax) == pytest.approx(expected, rel=1e-5)


def test_a_one_step_horizon_sums_one_sample(tmp_path):
    s = _setup(tmp_path, horizon="5m")
    assert s["cfg"].horizon_steps == 1
    data, hmax = _data(s, tariff=lambda r: r + 1.0, fan=lambda r: 10.0 * r)
    expected = 10.0 * hmax * hmax                         # meter row hmax, price row hmax-1
    assert _training(s, data) == pytest.approx(expected, rel=1e-5)
    assert _runtime(s, data, hmax) == pytest.approx(expected, rel=1e-5)
    assert _report(s, data).weighted_energy[TARIFF] == pytest.approx(expected / 12, rel=1e-5)


@pytest.mark.parametrize("term", ["comfort_upper", "cost"])
def test_bands_and_a_constant_price_score_the_same_in_both_versions(tmp_path, term):
    values = []
    for version in (1, 2):
        s = _setup(tmp_path, gains={"cost": 1.0, "comfort_upper": 1.0},
                   objective_version=version)
        data, hmax = _data(s, tariff=lambda r: 0.2, fan=lambda r: 100.0 * r)
        data["yn"][:, hmax:, s["nm"]["Y"].index(ZONE)] = torch.linspace(24, 27, 6)
        values.append(_training(s, data, term))
    assert values[0] == pytest.approx(values[1], rel=1e-6) and values[0] > 0


# ── 07: signed net billing and units ─────────────────────────────────────

SIGNED = {"cost": {"column": "power", "norm": 1, "weight": TARIFF, "signed": True}}


@pytest.mark.parametrize("watts", [1000.0, -1000.0])
def test_one_kw_for_an_hour_bills_twenty_cents_and_an_export_earns_them(tmp_path, watts):
    """1,000 W over twelve 5-minute steps at $0.20/kWh: training's rate times the
    hour, the report's bill and the planner's rate all give ±$0.20."""
    s = _setup(tmp_path, losses=SIGNED, power_unit="W", horizon="1h")
    data, hmax = _data(s, tariff=lambda r: 0.20, fan=lambda r: watts)
    hours = s["cfg"].horizon_steps / 12
    assert _training(s, data) * hours == pytest.approx(watts / 5000, rel=1e-5)
    assert _runtime(s, data, hmax) * hours == pytest.approx(watts / 5000, rel=1e-5)
    energy = _report(s, data)
    assert energy.bill[TARIFF] == pytest.approx(watts / 5000, rel=1e-5)
    assert energy.frac_negative == (1.0 if watts < 0 else 0.0)
    assert energy.min_power == pytest.approx(watts)


def test_a_magnitude_cost_keeps_its_legacy_value_on_an_export(tmp_path):
    s = _setup(tmp_path, power_unit="W", horizon="1h")
    data, hmax = _data(s, tariff=lambda r: 0.20, fan=lambda r: -1000.0)
    assert _training(s, data) == pytest.approx(200.0, rel=1e-5)        # |P|·price, W
    assert _report(s, data).bill[TARIFF] == pytest.approx(-0.20, rel=1e-5)


def test_opposing_meters_and_a_negative_tariff(tmp_path):
    """Fan imports 1000 W, DX exports 1500 W: net -500 W. A negative price turns the
    export into a cost."""
    s = _setup(tmp_path, losses=SIGNED, power_unit="W")
    data, hmax = _data(s, tariff=lambda r: -0.10, fan=lambda r: 1000.0, dx=lambda r: -1500.0)
    assert _training(s, data) == pytest.approx(0.05, rel=1e-5)
    assert _runtime(s, data, hmax) == pytest.approx(0.05, rel=1e-5)


def test_the_signed_bill_descends_toward_more_export(tmp_path):
    s = _setup(tmp_path, losses=SIGNED, power_unit="W")
    data, _ = _data(s, tariff=lambda r: 0.20, fan=lambda r: 500.0)
    data["yn"].requires_grad_(True)
    loss = build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])(data)["cost_loss"]
    grad, = torch.autograd.grad(loss, data["yn"])
    fan = grad[..., s["nm"]["Y"].index(FAN_P)]
    assert torch.isfinite(grad).all() and (fan >= 0).all() and fan.sum() > 0


@pytest.mark.parametrize("first_loss, scale", [(0.0, 1.0), (-0.3, 0.3), (2.0, 2.0)])
def test_the_loss_scale_is_positive_for_a_zero_or_negative_first_loss(first_loss, scale):
    assert _loss_scale(torch.tensor(first_loss)) == pytest.approx(scale)


def test_a_non_finite_first_loss_still_stops_training():
    with pytest.raises(RuntimeError, match="finite"):
        _loss_scale(torch.tensor(math.nan))


@pytest.mark.parametrize("entry, match", [
    ({"column": "power", "norm": 2, "weight": TARIFF, "signed": True}, "net billing"),
    ({"column": "power", "norm": 1, "signed": True}, "net billing"),
    ({"column": ZONE, "norm": 1, "weight": TARIFF, "signed": True}, "net billing"),
])
def test_unsupported_signed_terms_are_refused(tmp_path, entry, match):
    with pytest.raises(ValueError, match=match):
        _setup(tmp_path, losses={"cost": entry}, power_unit="W")


def test_signed_billing_needs_a_declared_unit(tmp_path):
    with pytest.raises(ValueError, match="power_unit"):
        _setup(tmp_path, losses=SIGNED)


@pytest.mark.parametrize("unit, hooks, match", [
    ("kW", METERS, "names say"),
    ("BTU", METERS, "power_unit must be"),
    ("W", f"def power_channels(nm):\n    return [{FAN_P!r}, 'Z']\n", None),
])
def test_ambiguous_units_are_refused(tmp_path, unit, hooks, match):
    from neurotemplate.control.closed_loop import check_power_unit
    if match is None:   # one meter states W, one states nothing: W is consistent
        check_power_unit(unit, [FAN_P, "Z"])
        with pytest.raises(ValueError, match="different units"):
            check_power_unit(unit, [FAN_P, "Battery [kW]"])
        return
    with pytest.raises(ValueError, match=match):
        s = _setup(tmp_path, hooks=hooks, power_unit=unit)
        build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])


# ── 12: the first move is charged against the last command applied ───────

MOVES = {"du": {"column": SETPT, "map": "first_difference", "norm": 1}}


def test_the_first_move_is_charged_in_training_and_planning(tmp_path):
    """Previous command 0, then 1 every step: differences [1, 0, ...]."""
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0})
    P = s["cfg"].horizon_steps
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    data, _ = _data(s, u=lambda r: 1.0 if r >= hmax - 1 else 0.0)
    assert _training(s, data, "du") == pytest.approx(1.0 / P)
    assert _runtime(s, data, hmax) == pytest.approx(1.0 / P)


def test_two_commands_give_half_and_one_command_gives_one(tmp_path):
    for horizon, expected in (("10m", 0.5), ("5m", 1.0)):
        s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon=horizon)
        _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
        data, _ = _data(s, u=lambda r: 1.0 if r >= hmax - 1 else 0.0)
        assert _training(s, data, "du") == pytest.approx(expected)
        assert _runtime(s, data, hmax) == pytest.approx(expected)


def test_a_weighted_difference_takes_each_moves_own_weight(tmp_path):
    s = _setup(tmp_path, losses={"du": {**MOVES["du"], "weight": TARIFF}}, gains={"du": 1.0},
               horizon="10m")
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    data, _ = _data(s, tariff=lambda r: r + 1.0,
                    u=lambda r: {hmax - 1: 1.0, hmax: 3.0}.get(r, 0.0))
    # moves 0->1 at row hmax-1 (weight hmax), 1->3 at row hmax (weight hmax+1)
    expected = (1.0 * hmax + 2.0 * (hmax + 1)) / 2
    assert _training(s, data, "du") == pytest.approx(expected)
    assert _runtime(s, data, hmax) == pytest.approx(expected)


def test_a_legacy_run_scores_the_within_window_difference(tmp_path):
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon="10m", objective_version=1)
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    data, _ = _data(s, u=lambda r: 1.0 if r >= hmax - 1 else 0.0)
    assert _training(s, data, "du") == 0.0
    assert _runtime(s, data, hmax) == 0.0


def test_a_legacy_one_step_difference_is_refused_not_nan(tmp_path):
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon="5m", objective_version=1)
    with pytest.raises(ValueError, match="has no difference"):
        build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])


def test_version_2_keeps_a_command_of_history_even_when_nothing_else_needs_it():
    from control_fixtures import make_control_cfg, make_sysid_cfg
    sysid = make_sysid_cfg(history_steps=1)
    for version, losses, hmax in ((2, MOVES, 2), (1, MOVES, 1), (2, {}, 1)):
        cfg = make_control_cfg(losses={**BAND_LOSSES, **losses} if losses else
                               {k: v for k, v in BAND_LOSSES.items() if k != "du"},
                               gains={k: 1.0 for k in ("comfort_lower", "comfort_upper",
                                                      *losses)},
                               objective_version=version, policy_window={})
        assert horizons(cfg, sysid)[2] == hmax


def test_the_runtime_refuses_a_planner_without_the_last_command():
    with pytest.raises(ValueError, match="hmax must be at least 2"):
        _check_runtime({"objective_version": 2, "hmax": 1, "horizon": 4})
    with pytest.raises(ValueError, match="one-step horizon"):
        _check_runtime({"objective_version": 1, "hmax": 4, "horizon": 1})


def _check_runtime(m):
    """`_Planner.__init__`'s checks, on a spec that never reaches its model files."""
    spec = {"u_columns": [SETPT],
            "mpc": {"lr": 0.1, "rtol": 0.0, "patience": 1, "max_iters": 1, "umin": [0.0],
                    "umax": [1.0], "control_bounds": [], "power": False,
                    "terms": [{"name": "du", "column": m.pop("column", SETPT),
                               "map": "first_difference", "target": m.pop("target", None)}], **m}}
    from pathlib import Path
    _Planner(Path("/nonexistent/policy"), spec)


def test_the_runtime_refuses_a_one_step_difference_of_anything_but_a_command():
    with pytest.raises(ValueError, match="one-step"):
        _check_runtime({"objective_version": 2, "hmax": 4, "horizon": 1, "column": "power"})


# ── Review round: tariff basis, history, one-step reports, term values, plots ──

MWH = "Tariff [$/MWh]"


def test_a_signed_bill_against_a_tariff_not_per_kwh_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not per kWh"):
        _setup(tmp_path, losses={"cost": {**SIGNED["cost"], "weight": MWH}},
               power_unit="W", reference_scale={MWH: 1.0})
    s = _setup(tmp_path, losses=SIGNED, power_unit="W")          # the $/kWh control
    assert s["cfg"].power_unit == "W"


def test_a_rollout_missing_its_applied_command_is_refused(tmp_path):
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon="10m")
    data, _ = _data(s, u=lambda r: 1.0)
    data["U"] = data["U"][:, 1:]
    with pytest.raises(ValueError, match="commands"):
        _training(s, data, "du")


def test_the_runtime_refuses_a_short_command_history(tmp_path):
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon="10m")
    data, hmax = _data(s)
    planner = object.__new__(_Planner)
    planner.torch, planner.hmax = torch, hmax
    feed = {"y": data["yn"][:, :hmax].numpy(), "d": data["D"].numpy(),
            "u_history": data["U"][:, 1:hmax - 1].numpy()}
    with pytest.raises(ValueError, match="u_history"):
        planner.plan(feed, None)


def test_a_power_difference_stays_within_the_window(tmp_path):
    """Only a command is differenced from the last one applied: power over two steps
    gives one difference in training and the planner; over one step it is refused."""
    losses = {"dp": {"column": "power", "map": "first_difference", "norm": 1}}
    s = _setup(tmp_path, losses=losses, gains={"dp": 1.0}, horizon="10m")
    data, hmax = _data(s, fan=lambda r: 100.0 * r)
    assert _training(s, data, "dp") == pytest.approx(100.0)
    assert _runtime(s, data, hmax) == pytest.approx(100.0)
    s = _setup(tmp_path, losses=losses, gains={"dp": 1.0}, horizon="5m")
    with pytest.raises(ValueError, match="has no difference"):
        build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])


def _reference_trace(tmp_path, version):
    """Astra's trace: previous U 0.25, then U [1, 0.5]; meters [1000, -2000] W; start
    prices [0.10, 0.40] $/kWh and an end sentinel 0.20."""
    s = _setup(tmp_path, losses={**SIGNED, **MOVES}, gains={"cost": 1.0, "du": 1.0},
               power_unit="W", horizon="10m", objective_version=version)
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    tariff = {hmax - 1: 0.10, hmax: 0.40, hmax + 1: 0.20}
    meters = {hmax: 1000.0, hmax + 1: -2000.0}
    commands = {hmax - 2: 0.25, hmax - 1: 1.0, hmax: 0.5}
    data, _ = _data(s, tariff=lambda r: tariff.get(r, 0.0), fan=lambda r: meters.get(r, 0.0),
                    u=lambda r: commands.get(r, 0.0))
    return s, data, hmax


def test_the_reference_trace_under_version_2(tmp_path):
    s, data, hmax = _reference_trace(tmp_path, 2)
    assert _training(s, data) == pytest.approx(-0.35, rel=1e-5)
    assert _training(s, data, "du") == pytest.approx(0.625, rel=1e-5)
    assert _runtime(s, data, hmax) == pytest.approx(0.275, rel=1e-5)
    results = score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0)
    assert results.energy.bill[TARIFF] == pytest.approx(-0.70 / 12, rel=1e-5)
    assert results.terms["cost"] * 2 / 12 == pytest.approx(results.energy.bill[TARIFF])
    assert results.terms["du"] == pytest.approx(0.625, rel=1e-5)
    assert results.mean_abs_du == pytest.approx(0.625, rel=1e-5)   # first move counted


def test_the_reference_trace_under_version_1(tmp_path):
    s, data, hmax = _reference_trace(tmp_path, 1)
    assert _training(s, data) == pytest.approx(0.0, abs=1e-6)
    assert _training(s, data, "du") == pytest.approx(0.5, rel=1e-5)
    assert _runtime(s, data, hmax) == pytest.approx(0.5, rel=1e-5)
    results = score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0)
    assert results.mean_abs_du == pytest.approx(0.5, rel=1e-5)    # within the window


def _plot(s, data, tmp_path):
    import pandas as pd
    from neurotemplate.control.pipeline import plot_closed_loop
    out = {**data, "source_idx": torch.zeros(B, dtype=torch.long)}
    plot_closed_loop(s["cfg"], s["sysid_cfg"], out, s["nm"], s["norm_stats"],
                     tmp_path / "plots", origins=[pd.Timestamp("2024-08-02 06:35")])
    csv, = (tmp_path / "plots").rglob("*.csv")
    return pd.read_csv(csv)


def test_a_one_step_rollout_reports_and_plots(tmp_path):
    s = _setup(tmp_path, losses=MOVES, gains={"du": 1.0}, horizon="5m", test_horizon="5m")
    _, _, hmax = horizons(s["cfg"], s["sysid_cfg"])
    data, _ = _data(s, u=lambda r: 1.0 if r >= hmax - 1 else 0.25, fan=lambda r: 10.0)
    results = score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0)
    assert results.mean_abs_du == pytest.approx(0.75)
    assert results.actuation[0].mean_abs_du == pytest.approx(0.75)
    assert len(_plot(s, data, tmp_path)) == 1


def test_one_command_with_nothing_before_it_reports_no_effort(tmp_path):
    s = full_setup(losses={k: v for k, v in BAND_LOSSES.items() if k != "du"},
                   gains={"comfort_lower": 1.0, "comfort_upper": 1.0}, horizon="5m",
                   objective_version=1)
    data, _ = _data(s)
    results = score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0)
    assert results.mean_abs_du is None and results.actuation[0].mean_abs_du is None


def test_a_hook_only_power_is_plotted_with_its_unit(tmp_path):
    hooks = "def power_metric(yn, U, D, nm_mapping):\n    return yn[:, :, 0] * 0 - 1000.0\n"
    s = _setup(tmp_path, hooks=hooks, power_unit="W")
    data, _ = _data(s, tariff=lambda r: 0.2)
    frame = _plot(s, data, tmp_path)
    assert (frame["power (power_metric) [W]"] == -1000.0).all()


def test_only_compatible_weights_produce_bills(tmp_path):
    losses = {name: {"column": "power", "norm": 1, "weight": weight}
              for name, weight in (("cost", TARIFF), ("other", MWH))}
    s = _setup(tmp_path, losses=losses, gains={"cost": 1.0, "other": 1.0},
               power_unit="W", horizon="10m", reference_scale={TARIFF: 1.0, MWH: 1.0})
    data, _ = _data(s, fan=lambda r: 1000.0, tariff=lambda r: 0.20)
    columns = resolve_objective(s["cfg"], s["nm"]).r_columns
    data["R"][..., columns.index(MWH)] = 200.0
    with pytest.warns(UserWarning, match="MWh"):
        energy = _report(s, data)
    assert energy.bill == pytest.approx({TARIFF: 0.20 / 6})
    assert energy.weighted_energy[MWH] == pytest.approx(200_000 / 6)
    assert _training(s, data, "other") == pytest.approx(200_000)


@pytest.mark.parametrize("target", ["power", ZONE])
def test_difference_of_a_tracking_error_stays_within_the_window(tmp_path, target):
    losses = {"du": {**MOVES["du"], "target": target}}
    s = _setup(tmp_path, losses=losses, gains={"du": 1.0}, horizon="10m")
    data, h = _data(s, fan=lambda r: 3.0 * r)
    data["U"][:, h, 0] = 1.0
    expected = 2.0 if target == "power" else 1.0  # |ΔU − Δtarget|
    assert _training(s, data, "du") == pytest.approx(expected)
    assert _runtime(s, data, h) == pytest.approx(expected)
    s["cfg"].horizon = "5m"
    with pytest.raises(ValueError, match="has no difference"):
        build_control_loss(s["cfg"], s["sysid_cfg"], s["nm"])
    with pytest.raises(ValueError, match="one-step"):
        _check_runtime({"objective_version": 2, "hmax": 4, "horizon": 1, "target": target})


def test_term_metrics_without_a_meter(tmp_path):
    from neurotemplate.control.pipeline import _flat_control_metrics
    s = _setup(tmp_path, hooks="", losses=MOVES, gains={"du": 1.0})
    data, _ = _data(s, u=float)
    results = score_rollout(s["cfg"], s["sysid_cfg"], data, s["nm"], s["norm_stats"], 0.0)
    assert results.energy is None
    assert _flat_control_metrics(results)["control_du_term"] == pytest.approx(1.0)


@pytest.mark.parametrize("role", ["weight", "cap"])
def test_band_edge_used_at_both_ends_of_a_step(tmp_path, role):
    term = ({"column": "power", "weight": LOW, "norm": 1} if role == "weight" else
            {"column": LOW, "target": "power", "map": "nrelu", "norm": 1})
    s = _setup(tmp_path, losses={"cost": term}, horizon="10m")
    data, h = _data(s)
    columns = resolve_objective(s["cfg"], s["nm"]).r_columns
    data["R"][0, h - 1:, columns.index(LOW)] = torch.tensor([21.0, 22.0, 23.0])
    frame = _plot(s, data, tmp_path)
    assert frame[f"{ZONE} lower"].tolist() == [22.0, 23.0]
    assert frame[f"{LOW} (start-held)"].tolist() == [21.0, 22.0]
